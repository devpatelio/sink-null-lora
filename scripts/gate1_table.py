"""Gate-1 pilot table: step-30 dev accuracy (eval reward → acc), pass@4/AIME if logged, logprob gap, KL, verify NLL."""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import wandb_history  # noqa: E402

RUNS = Path("/mnt/work/dev_patel/lora_research/runs")
OUT = Path("/home/dev_patel/lora_research/results/offline_diag")
ROWS = [("gate_top64_r48_a90_s42", "gated top64 α90"), ("gate_top64_r48_a125_s42", "gated top64 α125"),
        ("gate_minu_r48_a90_s42", "gated min(u,1) α90"), ("e4_shared_r48_a90_s42", "U-90 s42"),
        ("e4_shared_r48_a90_s7", "U-90 s7"), ("e4_shared_r48_a32_s42", "U-32 s42"), ("e4_shared_r48_a32_s7", "U-32 s7"),
        ("e2_perexp_r48n_a32_s42", "P (per-expert r6) s42")]


def kl_lookup(run):
    out = {}
    for f in sorted(OUT.glob("kl_*.json")):
        d = json.load(open(f))
        for k, v in d.items():
            if k.split("|")[0] == f"{run}:30":
                out[k] = {s: v[s]["kl_ab"] for s in v}
    return out


def main():
    res = {}
    for run, label in ROWS:
        h = wandb_history(RUNS / run)
        ev = {s: r for s, r in h.items() if any(k.startswith("eval/") for k in r)}
        last = ev.get(30) or (ev[max(ev)] if ev else {})
        accs = {k: v for k, v in last.items() if k.startswith("eval/") and isinstance(v, (int, float))}
        gaps = [h[s].get("policy/rollout_train_logprobs_abs_diff_mean") for s in sorted(h) if
                isinstance(h[s].get("policy/rollout_train_logprobs_abs_diff_mean"), (int, float))]
        v = OUT / f"verify_{run}_s30.json"
        vg = sorted(OUT.glob(f"verify_{run}_s30_gated-*.json"))
        vf = vg[0] if vg else (v if v.exists() else None)
        res[run] = {"label": label, "eval_step30": accs, "logprob_gap_mean": float(np.mean(gaps)) if gaps else None,
                    "logprob_gap_n": len(gaps), "kl": kl_lookup(run), "verify": json.load(open(vf)) if vf else None}
    json.dump(res, open(OUT / "gate1_table.json", "w"), indent=1)
    for run, r in res.items():
        keys = {k: round(v, 4) for k, v in r["eval_step30"].items() if "dapo_heldout" in k or "aime" in k.lower()}
        print(run, r["label"], "| gap", r["logprob_gap_mean"], "| kl", {k: {s: round(x, 5) for s, x in v.items()} for k, v in r["kl"].items()},
              "| verify", r["verify"] and {k: r["verify"][k] for k in ("base", "adapted")}, "|", keys)


if __name__ == "__main__":
    main()
