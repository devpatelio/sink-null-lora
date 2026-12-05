"""Runtime check for the weights-only resume fix (docs/OVERNIGHT_2026-12-02.md, 13:4x review finding).

Usage: python check_weights_only_resume.py <run> <source_run> <source_step> [step]
Compares rank-0 adapter snapshots on the LoRA B matrices (linear_out):
  * load:   run step 0 vs source step <source_step>  (should be ~0: the loaded weights are the source weights)
  * keep:   ||B_step|| / ||B_0||                        (the bug sends B back to ~0 after one step, so this ratio collapses)
  * drift:  ||B_step - B_0|| / ||B_0||                  (vs the source run's own drift over the same number of steps)
"""
import sys

import torch

RUNS = "/mnt/work/dev_patel/lora_research/runs"


def B(run, step):
    d = torch.load(f"{RUNS}/{run}/exports/adapter_snapshots/step_{step:05d}/rank_0000.pt", map_location="cpu", weights_only=False)
    return torch.cat([v.float().flatten() for k, v in sorted(d["tensors"].items()) if "linear_out" in k])


def main():
    run, src, src_step = sys.argv[1], sys.argv[2], int(sys.argv[3])
    step = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    b0, bs, bsrc = B(run, 0), B(run, step), B(src, src_step)
    ref = (B(src, src_step) - B(src, src_step - step)).norm() / B(src, src_step - step).norm()
    out = {
        "load_rel_diff": float((b0 - bsrc).norm() / bsrc.norm()),
        "keep_ratio": float(bs.norm() / b0.norm()),
        "drift": float((bs - b0).norm() / b0.norm()),
        "source_drift_same_steps": float(ref),
    }
    ok = out["load_rel_diff"] < 1e-2 and 0.5 < out["keep_ratio"] < 2 and out["drift"] < 3 * max(ref, 0.05)
    print(out, "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
