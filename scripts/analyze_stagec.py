"""Stage C analysis: sequential math -> code RL (docs/OVERNIGHT_2026-12-02.md).

For each seqcode run:
  * paired per-problem accuracy (mean@8) on DAPO held-out 500 and LCB test 279: step 0 (math weights, before code RL)
    vs steps 10/20/30, with a 95% bootstrap CI over problems
  * code-RL training reward per step from route_stats (feasibility: is reward away from 0?)
  * routing overlap: per-layer top-M hot sets on code-RL rollouts vs on math-RL rollouts (source math run)
Pre-registered go rule (ungated shared arm): a paired math drop >= 3 pts means GO for the continual-RL centerpiece;
a drop < 2 pts or positive transfer means use the single fallback (sql), which is not auto-run; 2-3 pts is ambiguous.
"""
import glob, json, os, sys
from collections import defaultdict

import numpy as np

RUNS = "/mnt/work/dev_patel/lora_research/runs"
OUT = "/home/dev_patel/lora_research/results/stagec"
ARMS = {"seqcode_u90_s42": "e4_shared_r48_a90_s42", "seqcode_P_s42": "e2_perexp_r48n_a32_s42"}


def per_problem(run, step, source):
    f = f"{RUNS}/{run}/exports/dumped_evals/global_step_{step}_evals/{source}.jsonl"
    if not os.path.exists(f):
        return None
    acc = defaultdict(list)
    for l in open(f):
        d = json.loads(l)
        acc[d["input_prompt"]].append(float(d["score"]) > 0)
    return {p: float(np.mean(v)) for p, v in acc.items()}


def paired(before, after, n_boot=10000, seed=0):
    keys = sorted(set(before) & set(after))
    d = np.array([after[k] - before[k] for k in keys])
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return {"n": len(keys), "before": float(np.mean([before[k] for k in keys])), "after": float(np.mean([after[k] for k in keys])),
            "delta": float(d.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}


def route(run, steps):
    c = 0
    for s in steps:
        f = f"{RUNS}/{run}/exports/route_stats/step_{s:05d}.npz"
        if os.path.exists(f):
            c = c + np.load(f)["counts"].sum(0).astype(np.float64)
    return None if np.isscalar(c) else c / c.sum(1, keepdims=True)


def train_reward(run):
    out = {}
    for f in sorted(glob.glob(f"{RUNS}/{run}/exports/route_stats/step_*.npz")):
        s = int(os.path.basename(f)[5:10])
        out[s] = float(np.load(f)["reward"].mean())
    return out


def overlap(pa, pb, M):
    ta = np.argsort(-pa, 1)[:, :M]
    tb = np.argsort(-pb, 1)[:, :M]
    ov = np.array([len(set(a) & set(b)) / M for a, b in zip(ta, tb)])
    mass = np.array([pb[l, ta[l]].sum() for l in range(pa.shape[0])])  # code routing mass inside the math-hot set
    return {"topM_overlap_mean": float(ov.mean()), "topM_overlap_min": float(ov.min()), "topM_overlap_max": float(ov.max()),
            "random_expectation": M / pa.shape[1], "code_mass_in_math_hot_mean": float(mass.mean())}


def main():
    os.makedirs(OUT, exist_ok=True)
    rep = {}
    for run, src in ARMS.items():
        if not os.path.isdir(f"{RUNS}/{run}"):
            continue
        r = {"source_math_run": src, "train_reward": train_reward(run), "paired": {}}
        for source in ("dapo_heldout", "livecodebench"):
            b = per_problem(run, 0, source)
            if b is None:
                continue
            r["paired"][source] = {}
            for step in (10, 20, 30):
                a = per_problem(run, step, source)
                if a is None and step == 30:  # paused run: final eval done separately, eval-only from its step-30 ckpt
                    a = per_problem(f"{run}_eval30", 0, source)
                if a is not None:
                    r["paired"][source][step] = paired(b, a)
        pm = {"early": route(src, range(1, 6)), "late": route(src, range(26, 31))}
        pc = {"early": route(run, range(1, 6)), "late": route(run, range(26, 31))}
        r["routing_overlap"] = {f"math_{km}_vs_code_{kc}_M{M}": overlap(pm[km], pc[kc], M)
                                for km in pm for kc in pc for M in (32, 64)
                                if pm[km] is not None and pc[kc] is not None}
        m30 = r["paired"].get("dapo_heldout", {}).get(30)
        if m30 is not None:
            d = -100 * m30["delta"]
            r["go_rule"] = ("GO (math drop >= 3 pts)" if d >= 3 else "FALLBACK (drop < 2 pts or positive transfer)" if d < 2
                            else "AMBIGUOUS (2-3 pts)") + f": paired drop {d:.2f} pts [{-100 * m30['hi']:.2f}, {-100 * m30['lo']:.2f}]"
        rep[run] = r
    json.dump(rep, open(f"{OUT}/stagec_report.json", "w"), indent=1)
    lines = ["# Stage C: sequential math -> code RL", ""]
    for run, r in rep.items():
        lines += [f"## {run} (from {r['source_math_run']})", "",
                  "Code-RL train reward by step: " + ", ".join(f"{s}:{v:.3f}" for s, v in sorted(r["train_reward"].items())), ""]
        for source, per in r["paired"].items():
            for step, p in sorted(per.items()):
                lines.append(f"- {source} step 0 -> {step}: {100 * p['before']:.1f} -> {100 * p['after']:.1f} "
                             f"(Δ {100 * p['delta']:+.2f} pts, 95% CI [{100 * p['lo']:+.2f}, {100 * p['hi']:+.2f}], n={p['n']})")
        lines += ["", "Routing overlap (per-layer top-M hot sets, math-RL rollouts vs code-RL rollouts):"]
        for k, v in r["routing_overlap"].items():
            lines.append(f"- {k}: overlap {v['topM_overlap_mean']:.2f} (min {v['topM_overlap_min']:.2f}, max {v['topM_overlap_max']:.2f}; "
                         f"random {v['random_expectation']:.2f}); code mass in math-hot set {v['code_mass_in_math_hot_mean']:.2f}")
        if "go_rule" in r:
            lines += ["", f"**Pre-registered go rule:** {r['go_rule']}"]
        lines.append("")
    open(f"{OUT}/stagec_report.md", "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
