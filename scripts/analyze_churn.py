"""Intra-RL problem churn on DAPO held-out 500 (mean@4 dumps at steps 0/10/20/30). No GPUs.
solved(t): per-problem acc >= 0.5. unrecovered_loss(t) = P(acc_30 == 0 | solved(t)); soft = P(acc_30 < 0.5 | solved(t)).
Noise floor: the same metric between two independent evals of identical weights (U-90 s42 step 30: in-run mean@4 vs
eval-only mean@8 rerun), i.e. what pure sampling noise produces with zero forgetting."""
import json, sys
import numpy as np
sys.path.insert(0, "/home/dev_patel/lora_research/scripts")
import analyze_stagec as A

RUNS = {"U-90 s42": "e4_shared_r48_a90_s42", "U-90 s7": "e4_shared_r48_a90_s7", "costx2 s42": "gate_costx2_r48_a90_s42",
        "costx2 s7": "gate_costx2_r48_a90_s7", "P s42": "e2_perexp_r48n_a32_s42", "top64 a125 s42": "gate_top64_r48_a125_s42"}


def churn(pt, p30):
    k = sorted(set(pt) & set(p30))
    a, b = np.array([pt[x] for x in k]), np.array([p30[x] for x in k])
    s = a >= 0.5
    return {"n_solved": int(s.sum()), "unrecovered": float((b[s] == 0).mean()), "soft": float((b[s] < 0.5).mean())}


def main():
    out = {}
    for name, run in RUNS.items():
        ev = {s: A.per_problem(run, s, "dapo_heldout") for s in (10, 20, 30)}
        if any(v is None for v in ev.values()):
            continue
        out[name] = {f"t{t}": churn(ev[t], ev[30]) for t in (10, 20)}
    a = A.per_problem("e4_shared_r48_a90_s42", 30, "dapo_heldout")
    b = A.per_problem("evalonly_full_e4s42s30", 0, "dapo_heldout")
    out["noise_floor (same weights)"] = {"t30": churn(a, b)}
    json.dump(out, open("/home/dev_patel/lora_research/results/offline_diag/churn.json", "w"), indent=1)
    for k, v in out.items():
        print(f"{k:28s}" + "  ".join(f"{t}: n={c['n_solved']} unrec={100*c['unrecovered']:.1f}% soft={100*c['soft']:.1f}%" for t, c in v.items()))


if __name__ == "__main__":
    main()
