"""Collect results for all runs: eval curves (from SkyRL eval dumps) and per-step training
metrics (from offline wandb files). Writes results/summary.json, results/*.csv and plots.

Usage (container): uv run --no-sync --extra megatron python scripts/analyze.py
"""

import csv
import glob
import json
import os
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path("/mnt/work/dev_patel/lora_research")
RUNS = ROOT / "runs"
OUT = Path("/home/dev_patel/lora_research/results")
NAME_RE = re.compile(r"^(?P<model>olmoe|qwen30b|dapo)_(?P<arm>shared|perexp|outer)_r(?P<rank>\d+n?)(?:_a(?P<alpha>\d+))?(?:_lr(?P<lr>[0-9.e-]+))?_s(?P<seed>\d+)$")
ARM_LABEL = {"shared": "shared", "perexp": "per-expert (norm)", "outer": "shared-outer"}


def eval_curve(run_dir):
    out = {}
    for f in glob.glob(str(run_dir / "exports/dumped_evals/global_step_*_evals/aggregated_results.jsonl")):
        step = int(re.search(r"global_step_(\d+)_evals", f).group(1))
        m = json.loads(open(f).readline())
        # DAPO/AIME rewards are +-1, so accuracy is mean_positive_reward; GSM8K rewards are 0/1 (avg_score).
        key = "mean_positive_reward" if any(k.startswith("eval/dapo_heldout") for k in m) else "avg_score"
        acc = m.get(f"eval/all/{key}")
        out[step] = {"acc": acc, **m}
    return dict(sorted(out.items()))


def _scan_wandb_log(path):
    """Yield raw record payloads from a .wandb file (LevelDB-style log; wandb>=0.30 has no Python reader).

    Layout: 7-byte header (b':W&B', u16 magic, u8 version), then 32 KiB blocks of chunks, each with a
    7-byte header (u32 crc, u16 length, u8 type: 1=FULL 2=FIRST 3=MIDDLE 4=LAST).
    """
    import struct

    block = 32768
    with open(path, "rb") as fh:
        data = fh.read()
    pos, buf = 7, b""
    while pos + 7 <= len(data):
        left = block - (pos % block)
        if left < 7:  # block trailer padding
            pos += left
            continue
        _crc, length, typ = struct.unpack("<IHB", data[pos:pos + 7])
        pos += 7
        chunk = data[pos:pos + length]
        pos += length
        if typ == 0 and length == 0:
            continue
        if typ == 1:
            yield chunk
        elif typ == 2:
            buf = chunk
        elif typ == 3:
            buf += chunk
        elif typ == 4:
            yield buf + chunk
            buf = b""


def wandb_history(run_dir):
    """Parse offline .wandb file(s) into {step: {metric: value}}."""
    try:
        from wandb.proto import wandb_internal_pb2
    except Exception:
        return {}
    hist = defaultdict(dict)
    for f in glob.glob(str(run_dir / "wandb/*run-*/run-*.wandb")):
        for data in _scan_wandb_log(f):
            rec = wandb_internal_pb2.Record()
            try:
                rec.ParseFromString(data)
            except Exception:
                continue
            if rec.WhichOneof("record_type") != "history":
                continue
            row = {}
            for item in rec.history.item:
                key = item.key or "/".join(item.nested_key)
                try:
                    row[key] = json.loads(item.value_json)
                except Exception:
                    pass
            step = row.get("_step", rec.history.step.num if rec.history.HasField("step") else None)
            if step is not None:
                hist[int(step)].update(row)
    return dict(sorted(hist.items()))


def main():
    OUT.mkdir(exist_ok=True)
    runs = {}
    stopped = RUNS / "_gsm8k_sweep_stopped"  # GSM8K LR sweep, stopped early by request (kept as an appendix)
    for d in sorted(list(RUNS.iterdir()) + (list(stopped.iterdir()) if stopped.exists() else [])):
        m = NAME_RE.match(d.name)
        if not d.is_dir() or not m:
            continue
        ev = eval_curve(d)
        hist = wandb_history(d)
        status = ("done" if (d / "DONE").exists() else "failed" if (d / "FAILED").exists()
                  else "stopped" if d.parent == stopped else "running")
        per_ds = {s: {k.split("/")[1]: v[k] for k in v if k.count("/") == 2 and k.endswith("mean_positive_reward")
                      and not k.startswith("eval/all")} for s, v in ev.items()}
        runs[d.name] = dict(**m.groupdict(), status=status, eval={s: v["acc"] for s, v in ev.items()}, eval_ds=per_ds,
                            eval_full={s: v for s, v in ev.items()}, hist=hist)

    # eval table
    with open(OUT / "eval_curves.csv", "w") as f:
        w = csv.writer(f)
        steps = sorted({s for r in runs.values() for s in r["eval"]})
        w.writerow(["run", "model", "arm", "rank", "lr", "seed", "status"] + [f"step{s}" for s in steps])
        for n, r in runs.items():
            w.writerow([n, r["model"], r["arm"], r["rank"], r["lr"], r["seed"], r["status"]] +
                       [("" if r["eval"].get(s) is None else f"{100 * r['eval'][s]:.2f}") for s in steps])

    # per-step training metrics of interest
    keys = sorted({k for r in runs.values() for row in r["hist"].values() for k, v in row.items()
                   if not k.startswith("_") and isinstance(v, (int, float))})
    with open(OUT / "train_metrics.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["run", "step"] + keys)
        for n, r in runs.items():
            for s, row in r["hist"].items():
                w.writerow([n, s] + [row.get(k, "") for k in keys])

    summary = {n: {k: v for k, v in r.items() if k not in ("hist", "eval_full")} for n, r in runs.items()}
    for n, r in runs.items():
        summary[n]["train_keys"] = sorted({k for row in r["hist"].values() for k in row})[:400]
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
    print(f"{len(runs)} runs -> {OUT}")
    for n, r in runs.items():
        print(f"{n:42s} {r['status']:8s} " + " ".join(f"{s}:{100 * a:.1f}" for s, a in r["eval"].items() if a is not None))


if __name__ == "__main__":
    main()
