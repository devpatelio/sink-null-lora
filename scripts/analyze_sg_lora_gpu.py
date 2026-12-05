"""Paired-bootstrap analysis & pre-registered verdict checker for GPU SG-LoRA experiments.

Reads outputs from:
  - Exp 1 & 2 (Qwen3-30B-A3B): `results/downstream/*.json.samples.jsonl` + `results/gates/sg_qwen_gpu/profile_summary.json`
  - OLMoE stage 1 (Addendum A): `results/sg_lora_gpu/stage1/{arm}_s{seed}.json` -> H-match verdicts

Prints exact point estimates, 95% paired bootstrap CIs (10,000 resamples), and PASS/FAIL verdicts
against `docs/superpowers/specs/2026-12-04-sg-lora-gpu.md`.
"""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def paired_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42):
    """Mean(a - b) and 95% percentile bootstrap CI over paired items (axis 0)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    idx = np.random.default_rng(seed).integers(len(diff), size=(n_boot, len(diff)))
    lo, hi = np.quantile(diff[idx].mean(1), [0.025, 0.975])
    return float(diff.mean()), [float(lo), float(hi)]


def paired_kl_ci(rows_a: list[dict], rows_b: list[dict], key: str = "kl_sum", n_boot: int = 10000, seed: int = 42):
    """Per-token weighted KL difference and 95% paired bootstrap CI over sequences."""
    toks = np.array([r["tokens"] for r in rows_a], dtype=np.float64)
    toks_b = np.array([r["tokens"] for r in rows_b], dtype=np.float64)
    assert np.array_equal(toks, toks_b)
    da = np.array([r[key] for r in rows_a], dtype=np.float64)
    db = np.array([r[key] for r in rows_b], dtype=np.float64)
    diff = da - db
    pt = float(diff.sum() / toks.sum())
    idx = np.random.default_rng(seed).integers(len(diff), size=(n_boot, len(diff)))
    lo, hi = np.quantile(diff[idx].sum(1) / toks[idx].sum(1), [0.025, 0.975])
    return pt, [float(lo), float(hi)]


def load_lmeval_samples(path: Path, metric: str = "acc") -> dict[tuple[str, int], float]:
    out = {}
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            if metric in row:
                out[(row["task"], int(row["doc_id"]))] = float(row[metric])
    return out


def analyze_qwen_mmlu(downstream_dir: Path, seed: int = 42):
    tags = {
        "base": "base",
        "unmasked": f"r768a256_s{seed}",
        "se3": f"r768a256se3post_s{seed}",
        "se3_online": f"r768a256se3online_s{seed}",
        "sg_base_hard": f"r768a256_sgbasehard_s{seed}",
        "sg_base_hard_t1000": f"r768a256_sgbasehardt1000_s{seed}",
        "sg_base_soft": f"r768a256_sgbasesoft_s{seed}",
        "sg_learned_hard": f"r768a256_sglearnedhard_s{seed}",
        "sg_learned_hard_t1000": f"r768a256_sglearnedhardt1000_s{seed}",
        "sg_learned_soft": f"r768a256_sglearnedsoft_s{seed}",
        "activation": f"r768a256_sgact_s{seed}",
        "random": f"r768a256_sgrand_s{seed}",
        "uniform_soft": f"r768a256_sgunifsoft_s{seed}",
        "shrink_025": f"r768a256_shrink025_s{seed}",
        "shrink_050": f"r768a256_shrink050_s{seed}",
        "shrink_075": f"r768a256_shrink075_s{seed}",
        "sg_online": f"r768a256_sgbasehard_online_s{seed}",
    }
    loaded = {}
    for k, stem in tags.items():
        p = downstream_dir / f"{stem}.json.samples.jsonl"
        if p.exists():
            samples = load_lmeval_samples(p, "acc")
            if samples:
                loaded[k] = samples
    if len(loaded) < 2:
        return None
    keys = sorted(set.intersection(*(set(v) for v in loaded.values())))
    if not keys:
        return None
    vecs = {k: np.array([v[item] for item in keys]) * 100.0 for k, v in loaded.items()}
    res = {"n": len(keys), "scores": {k: float(v.mean()) for k, v in vecs.items()}, "deltas": {}, "verdicts": {}}

    def cmp(label, a, b):
        if a in vecs and b in vecs:
            pt, ci = paired_ci(vecs[a], vecs[b])
            res["deltas"][label] = {"pt": pt, "ci": ci}
            return pt, ci
        return None

    cmp("unmasked - base", "unmasked", "base")
    for arm in (
        "se3",
        "sg_base_hard",
        "sg_base_hard_t1000",
        "sg_base_soft",
        "sg_learned_hard",
        "sg_learned_hard_t1000",
        "sg_learned_soft",
        "activation",
        "random",
        "uniform_soft",
        "shrink_025",
        "shrink_050",
        "shrink_075",
        "sg_online",
        "se3_online",
    ):
        cmp(f"{arm} - unmasked", arm, "unmasked")
        cmp(f"{arm} - base", arm, "base")
    for pair in (
        ("sg_learned_hard", "se3"),
        ("sg_base_hard", "se3"),
        ("sg_base_hard", "random"),
        ("sg_base_hard", "uniform_soft"),
        ("sg_base_hard", "activation"),
        ("sg_learned_hard", "activation"),
        ("sg_base_soft", "sg_base_hard"),
        ("sg_learned_soft", "sg_learned_hard"),
        ("sg_online", "se3_online"),
    ):
        cmp(f"{pair[0]} - {pair[1]}", pair[0], pair[1])

    # Pre-registered rules Q1-Q3
    d = res["deltas"]
    if "sg_base_hard - unmasked" in d and "sg_learned_hard - unmasked" in d:
        res["verdicts"]["Q1_recovery"] = (
            "PASS" if (d["sg_base_hard - unmasked"]["ci"][0] > 0 and d["sg_learned_hard - unmasked"]["ci"][0] > 0) else "FAIL"
        )
    if "sg_learned_hard - se3" in d and "sg_learned_hard - base" in d:
        res["verdicts"]["Q2_parity_se3_base"] = (
            "PASS" if (d["sg_learned_hard - se3"]["ci"][0] >= -0.35 and d["sg_learned_hard - base"]["ci"][1] >= 0) else "FAIL"
        )
    if "sg_base_hard - random" in d and "sg_base_hard - uniform_soft" in d:
        res["verdicts"]["Q3_specificity"] = (
            "PASS" if (d["sg_base_hard - random"]["ci"][0] > 0 and d["sg_base_hard - uniform_soft"]["ci"][0] > 0) else "FAIL"
        )
    return res


RET_METRICS = ("mmlu_optlik", "mmlu_free", "arc_optlik")  # primary retention = mmlu_optlik (spec Addendum A)
FAMILIES = {  # (task, retention) curves that SG is compared against at matched task accuracy
    "preventive": {"lower_lr": ["lr_quarter", "lr_half", "full"], "smaller_adapter": ["rank1", "rank2", "rank4", "full"]},
    "posthoc": {"shrink": ["post_shrink_0.25", "post_shrink_0.5", "post_shrink_0.75", "full"]},
}
SG_ARMS = {"preventive": ["sg_hard", "sg_hard_t1000", "sg_soft"], "posthoc": ["post_repair_hard", "post_base_hard"]}
POINT_BASELINES = {"preventive": ["activation", "random"], "posthoc": ["post_activation", "post_random"]}


def _boot_means(mat: np.ndarray, idx_chunks):
    """mat: [seeds, items] 0/1 -> item vector averaged over seeds; returns point (pct) and bootstrap means (pct)."""
    v = mat.mean(0)
    return float(v.mean() * 100), np.concatenate([v[ix].mean(1) for ix in idx_chunks]) * 100


def _interp(x_sg, xs, ys):
    """Retention of a family at task accuracy x_sg (linear, no extrapolation -> nan). xs, ys: [points] or [points, B]."""
    xs, ys = np.atleast_2d(np.asarray(xs).T).T, np.atleast_2d(np.asarray(ys).T).T
    x_sg = np.atleast_1d(x_sg)
    out = np.full(x_sg.shape, np.nan)
    for j in range(len(x_sg)):
        o = np.argsort(xs[:, j])
        x, y = xs[o, j], ys[o, j]
        if x[0] <= x_sg[j] <= x[-1]:
            out[j] = np.interp(x_sg[j], x, y)
    return out


def analyze_olmoe_stage1(stage1_dir: Path, seeds=(42, 7, 13), n_boot: int = 10000, seed: int = 42):
    """H-match (spec Addendum A), pooled over seeds and per seed."""
    runs = {}
    for f in stage1_dir.glob("*_s*.json"):
        if f.name.endswith(".adapter.pt"):
            continue
        r = json.loads(f.read_text())
        runs.setdefault(r["arm"], {})[r["seed"]] = r["eval"]
    if "full" not in runs:
        return None
    base = next(iter(runs.get("base", {}).values()), None)
    rng = np.random.default_rng(seed)
    result = {"arms_present": {a: sorted(v) for a, v in runs.items()}, "pooled": {}, "per_seed": {}}

    def summarize(seed_set, label):
        have = {a: [runs[a][s] for s in seed_set] for a in runs if a != "base" and all(s in runs[a] for s in seed_set)}
        if base is not None:
            have["base"] = [base] * len(seed_set)
        n_task = len(next(iter(have.values()))[0]["gsm8k_em"]["correct"])
        n_ret = {m: len(next(iter(have.values()))[0][m]["correct"]) for m in RET_METRICS}
        chunk = 500
        idx_task = [rng.integers(n_task, size=(min(chunk, n_boot - i), n_task)) for i in range(0, n_boot, chunk)]
        idx_ret = {m: [rng.integers(n_ret[m], size=(min(chunk, n_boot - i), n_ret[m])) for i in range(0, n_boot, chunk)]
                   for m in RET_METRICS}
        task = {a: _boot_means(np.array([e["gsm8k_em"]["correct"] for e in ev]), idx_task) for a, ev in have.items()}
        ret = {m: {a: _boot_means(np.array([e[m]["correct"] for e in ev]), idx_ret[m]) for a, ev in have.items()}
               for m in RET_METRICS}
        ci = lambda b: [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]
        out = {"points": {a: {"task": task[a][0], **{m: ret[m][a][0] for m in RET_METRICS}} for a in have}, "hmatch": {}, "point_baselines": {}}
        for a in have:
            if a != "base":
                out["points"][a].update({f"kl_{d}": float(np.mean([e[f"kl_{d}"]["kl_fwd"] for e in have[a]])) for d in ("wiki", "code")})
        if "base" in have:
            out["stress_test_final"] = {
                "task_gain": [task["full"][0] - task["base"][0], ci(task["full"][1] - task["base"][1])],
                **{f"{m}_change": [ret[m]["full"][0] - ret[m]["base"][0], ci(ret[m]["full"][1] - ret[m]["base"][1])] for m in RET_METRICS},
            }
            st = out["stress_test_final"]
            out["format_only_loss"] = bool(st["mmlu_free_change"][1][1] < 0 and st["mmlu_optlik_change"][1][1] >= 0)
        for mode in ("preventive", "posthoc"):
            for sg in SG_ARMS[mode]:
                if sg not in have:
                    continue
                for fam, members in FAMILIES[mode].items():
                    if not all(m_ in have for m_ in members):
                        continue
                    for m in RET_METRICS:
                        pt_curve = _interp(task[sg][0], [task[x][0] for x in members], [ret[m][x][0] for x in members])[0]
                        bs_curve = _interp(task[sg][1], [task[x][1] for x in members], [ret[m][x][1] for x in members])
                        d_pt = ret[m][sg][0] - pt_curve
                        d_bs = ret[m][sg][1] - bs_curve
                        entry = {"delta": None if np.isnan(d_pt) else float(d_pt), "nan_frac": float(np.isnan(d_bs).mean()),
                                 "sg_task": task[sg][0], "family_task_range": [min(task[x][0] for x in members), max(task[x][0] for x in members)]}
                        if np.isnan(d_pt):
                            entry["verdict"] = "UNINFORMATIVE (SG task accuracy outside family range)"
                        else:
                            entry["ci"] = ci(d_bs)
                            entry["verdict"] = "PASS" if entry["ci"][0] > 0 else "FAIL"
                        out["hmatch"][f"{mode}:{sg} vs {fam} [{m}]"] = entry
                for pb in POINT_BASELINES[mode]:
                    if pb not in have:
                        continue
                    for m in RET_METRICS:
                        dr, dt = ret[m][sg][1] - ret[m][pb][1], task[sg][1] - task[pb][1]
                        e = {"d_retention": [ret[m][sg][0] - ret[m][pb][0], ci(dr)], "d_task": [task[sg][0] - task[pb][0], ci(dt)]}
                        e["verdict"] = "PASS" if (e["d_retention"][1][0] > 0 and e["d_task"][1][0] > -2) else "FAIL"
                        out["point_baselines"][f"{mode}:{sg} vs {pb} [{m}]"] = e
        if label == "pooled":
            result["pooled"] = out
        else:
            result["per_seed"][label] = out

    summarize(tuple(seeds), "pooled")
    for s_ in seeds:
        summarize((s_,), f"s{s_}")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--downstream", type=Path, default=ROOT / "results/downstream")
    p.add_argument("--olmoe_dir", type=Path, default=ROOT / "results/sg_lora_gpu/stage1")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    summary = {
        "qwen_s42": analyze_qwen_mmlu(args.downstream, seed=42),
        "qwen_s7": analyze_qwen_mmlu(args.downstream, seed=7),
        "olmoe_stage1": analyze_olmoe_stage1(args.olmoe_dir) if args.olmoe_dir.exists() else None,
    }
    text = json.dumps(summary, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
