"""Replay recorded per-expert LoRA dispatch shapes through the rank-padding probe on one GPU.

Input: the per-rank npz files written by SkyRL's patch_record_expert_lora_splits
(SKYRL_RECORD_EXPERT_SPLITS) during a real training step. Uses the training-forward calls (autograd on)
of one trainer rank. For each logical rank, it times forward+backward (output, dX, dA, dB) of the
per-expert loop (`reference`, a stand-in for Bridge's loop) and of zero-padded grouped_mm (`padded`)
on a stratified sample of real calls. It then extrapolates to all recorded calls.

The profiler trace of the same step gives Bridge's actual time; this isolates the adapter math.

Usage: python -I replay_rank_padding.py <record_dir> --rank 6 [--trainer-rank 0] [--sample 96] [--out f.json]
"""

import argparse
import glob
import json
import os
import statistics
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_rank_padding import PROJECTIONS, forward_backward, padded, reference, time_cuda  # noqa: E402


def load_calls(record_dir, trainer_rank):
    files = sorted(glob.glob(os.path.join(record_dir, f"rank{trainer_rank:04d}_part*.npz")))
    if not files:
        raise SystemExit(f"no records for rank {trainer_rank} in {record_dir}")
    calls = []
    for f in files:
        d = np.load(f)
        for name, grad, grouped, rank, splits in zip(d["names"], d["grad"], d["grouped"], d["rank"], d["splits"]):
            if not grad:
                continue
            proj = "fc1" if "fc1" in str(name) else "fc2" if "fc2" in str(name) else None
            if proj:
                calls.append((proj, [int(s) for s in splits], int(grouped), int(rank)))
    return calls


def main():
    p = argparse.ArgumentParser()
    p.add_argument("record_dir")
    p.add_argument("--rank", type=int, default=6)
    p.add_argument("--trainer-rank", type=int, default=0)
    p.add_argument("--sample", type=int, default=96, help="calls per projection to time")
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    calls = load_calls(args.record_dir, args.trainer_rank)
    device = torch.device("cuda")
    report = {"record_dir": args.record_dir, "logical_rank": args.rank, "trainer_rank": args.trainer_rank,
              "recorded_training_calls": len(calls),
              "recorded_rank_and_grouped": sorted({(c[3], c[2]) for c in calls})}
    for proj in ("fc1", "fc2"):
        pc = [c for c in calls if c[0] == proj]
        if not pc:
            continue
        idx = np.linspace(0, len(pc) - 1, num=min(args.sample, len(pc))).round().astype(int)
        din, dout = PROJECTIONS[proj]
        loop_ms, pad_ms, max_rel = [], [], 0.0
        for i in idx:
            sizes = pc[i][1]
            torch.manual_seed(int(i))
            x = torch.randn((sum(sizes), din), dtype=torch.bfloat16, device=device)
            a = torch.randn((len(sizes), args.rank, din), dtype=torch.bfloat16, device=device) / din**0.5
            b = torch.randn((len(sizes), dout, args.rank), dtype=torch.bfloat16, device=device) / args.rank**0.5
            factors = tuple(t.requires_grad_() for t in (x, a, b))
            up = torch.randn((sum(sizes), dout), dtype=torch.bfloat16, device=device)
            scale = 32 / args.rank
            if sum(sizes) == 0:
                continue
            gold = forward_backward(reference, factors, sizes, scale, up)
            got = forward_backward(padded, factors, sizes, scale, up)
            for g, f in zip(gold, got):
                g64, f64 = g.double(), f.double()
                max_rel = max(max_rel, ((g64 - f64).norm() / g64.norm().clamp_min(1e-12)).item())
            loop_ms.append(time_cuda(lambda: forward_backward(reference, factors, sizes, scale, up), args.iterations))
            pad_ms.append(time_cuda(lambda: forward_backward(padded, factors, sizes, scale, up), args.iterations))
        n_all = len(pc)
        rows = [sum(c[1]) for c in pc]
        empty = [sum(1 for s in c[1] if s == 0) / len(c[1]) for c in pc]
        report[proj] = {
            "calls_recorded": n_all,
            "rows_per_call_median": statistics.median(rows),
            "empty_expert_fraction_mean": float(np.mean(empty)),
            "loop_ms_median": statistics.median(loop_ms), "loop_ms_p95": float(np.percentile(loop_ms, 95)),
            "padded_ms_median": statistics.median(pad_ms), "padded_ms_p95": float(np.percentile(pad_ms, 95)),
            "loop_ms_total_extrapolated": float(np.mean(loop_ms) * n_all),
            "padded_ms_total_extrapolated": float(np.mean(pad_ms) * n_all),
            "speedup_total": float(np.mean(loop_ms) / np.mean(pad_ms)),
            "max_relative_l2_error_bf16": max_rel,
        }
        print(proj, json.dumps(report[proj], indent=1), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
