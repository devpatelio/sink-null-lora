"""Summarize paired SG-LoRA pilots. Bootstrap intervals resample evaluation examples, conditional on each checkpoint."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sg_lora import gates

OUT = Path(__file__).resolve().parents[1] / "results/sg_lora"


def read(name):
    return json.loads((OUT / name).read_text())


def point(rows, metric):
    return sum(r[metric] for r in rows) / sum(r["tokens"] for r in rows)


def paired(rows, ref, metric):
    assert len(rows) == len(ref) and all(
        a["tokens"] == b["tokens"] for a, b in zip(rows, ref)
    )
    idx = np.random.default_rng(42).integers(len(rows), size=(10000, len(rows)))
    diff = np.array([x[metric] - y[metric] for x, y in zip(rows, ref)])
    tokens = np.array([r["tokens"] for r in rows])
    return np.quantile(diff[idx].sum(1) / tokens[idx].sum(1), [0.025, 0.975]).tolist()


def measurements(arms, task):
    return {
        name: {
            d: {
                "per_token": point(rows, "logp_gain_sum" if d == task else "kl_sum"),
                "delta_vs_full_ci": paired(
                    rows, arms["full"][d], "logp_gain_sum" if d == task else "kl_sum"
                ),
            }
            for d, rows in domains.items()
        }
        for name, domains in arms.items()
    }


def agreement(a, b):
    mask_a = gates(a, 100, 0.01)["hard"] == 0
    mask_b = gates(b, 100, 0.01)["hard"] == 0
    return {
        "n_a": int(mask_a.sum()),
        "n_b": int(mask_b.sum()),
        "shared": int((mask_a & mask_b).sum()),
        "jaccard": float((mask_a & mask_b).sum() / max((mask_a | mask_b).sum(), 1)),
        "median_layer_spearman": float(
            np.median([spearmanr(x, y).statistic for x, y in zip(a, b)])
        ),
    }


def summarize():
    arms = {}
    for file, prefix in (
        ("qwen-transfer.json", "legacy_"),
        ("qwen-profile-eval.json", ""),
        ("qwen-controls.json", "control_"),
    ):
        for domain, variants in read(file).items():
            for key, rows in variants.items():
                assert len(rows) == 8
                arms.setdefault("full" if key == "full" else prefix + key, {})[
                    domain
                ] = rows
    q = measurements(arms, "correct_math_prefix")
    o = measurements(read("olmoe-sft.json") | read("olmoe-sft-controls.json"), "gsm8k")
    rl = read("olmoe-grpo.json")
    ctrl = read("olmoe-grpo-controls.json")
    assert (
        ctrl["validation_ids"] == rl["validation_ids"]
        and ctrl["base_logp"] == rl["base_logp"]
    )
    rl["arms"].update(ctrl["arms"])
    labs = np.array(rl["labels"])
    arc = {}
    full_correct = np.argmax(rl["arms"]["full"]["validation_logp"], axis=1) == labs
    sample = np.random.default_rng(42).integers(len(labs), size=(10000, len(labs)))
    for k, lp in [
        ("base", rl["base_logp"]),
        *((k, v["validation_logp"]) for k, v in rl["arms"].items()),
    ]:
        lp = np.array(lp)
        arc[k] = {
            "correct": int((lp.argmax(1) == labs).sum()),
            "paired_accuracy_delta_ci": np.quantile(
                ((lp.argmax(1) == labs).astype(float) - full_correct)[sample].mean(1),
                [0.025, 0.975],
            ).tolist(),
            "gold_logp": float(lp[np.arange(len(labs)), labs].mean()),
        }
        if k != "base":
            v = rl["arms"][k]
            arc[k].update(
                active_groups=sum(v["active_groups"]),
                **{d: point(rows, "kl_sum") for d, rows in v["drift"].items()},
            )
    m = read("qwen-mmlu-pilot.json")
    files = ["qwen-mmlu-controls.json"]
    for key in ("hard", "soft"):
        if key not in m[0]:
            files.append(f"qwen-mmlu-{key}.json")
    for file in files:
        extra = read(file)
        assert len(extra) == len(m) == 114
        for row, control in zip(m, extra):
            assert (row["subject"], row["index"], row["answer"]) == (
                control["subject"],
                control["index"],
                control["answer"],
            )
            row.update(control)
    mmlu = {}
    for key in ["base", "full", "hard", "soft", "se3", "activation", "uniform_soft"]:
        pred = np.array([np.argmax(row[key]) for row in m])
        full = np.array([np.argmax(row["full"]) for row in m])
        labels = np.array([row["answer"] for row in m])
        mmlu[key] = {
            "correct": int((pred == labels).sum()),
            "gained_vs_full": int(((pred == labels) & (full != labels)).sum()),
            "lost_vs_full": int(((pred != labels) & (full == labels)).sum()),
        }
    grad = {
        k: np.load(OUT / f"qwen-{k}-scores.npz")["grads"] for k in ("base", "learned")
    }
    learned = grad["learned"]
    diagnostics = {
        "qwen_" + k + "_even_vs_odd": agreement(
            (g[::2] ** 2).mean(0), (g[1::2] ** 2).mean(0)
        )
        for k, g in grad.items()
    }
    diagnostics["qwen_random_vs_learned_disjoint"] = agreement(
        (grad["base"][::2] ** 2).mean(0), (learned[1::2] ** 2).mean(0)
    )
    diagnostics["qwen_curvature"] = {}
    for name in ("full", "base-hard", "base-soft", "learned-hard", "learned-soft"):
        phi = 1 if name == "full" else np.load(OUT / f"qwen-{name}.npz")["phi"]
        g = learned * phi
        diagnostics["qwen_curvature"][name] = {
            "full_quadratic": float((g.sum((1, 2)) ** 2).mean() / (2 * 63)),
            "diagonal": float((g**2).sum((1, 2)).mean() / (2 * 63)),
        }
    for key in ("probe", "learned"):
        d = np.load(OUT / f"olmoe-{key}.npz")
        diagnostics["olmoe_" + key + "_even_vs_odd"] = agreement(d["F_a"], d["F_b"])
    return {
        "qwen": q,
        "olmoe_sft": o,
        "olmoe_grpo": arc,
        "qwen_mmlu": mmlu,
        "diagnostics": diagnostics,
    }


if __name__ == "__main__":
    (OUT / "summary.json").write_text(json.dumps(summarize(), indent=2) + "\n")
