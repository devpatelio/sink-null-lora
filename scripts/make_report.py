"""Plots + markdown tables from results/ (produced by analyze.py).

Colors follow the entity (arm), validated with the dataviz palette checker:
shared=#257de0 (blue), per-expert=#f47230 (orange), shared-outer=#00b894 (aqua).
Contrast vs white is < 3:1 for orange/aqua, so every plot is direct-labeled, uses distinct
markers as secondary encoding, and every number also appears in a table.

Usage (container): uv run --no-sync --extra megatron python scripts/make_report.py
"""

import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RES = Path("/home/dev_patel/lora_research/results")
ARMS = ["shared", "perexp", "outer"]
COLOR = {"shared": "#257de0", "perexp": "#f47230", "outer": "#00b894"}
MARK = {"shared": "o", "perexp": "s", "outer": "^"}
LABEL = {"shared": "shared", "perexp": "per-expert", "outer": "shared-outer"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlecolor": TEXT,
    "axes.titlesize": 11, "legend.frameon": False, "figure.dpi": 130,
})


def load():
    s = json.loads((RES / "summary.json").read_text())
    for r in s.values():
        r["eval"] = {int(k): v for k, v in r["eval"].items() if v is not None}
    tm = pd.read_csv(RES / "train_metrics.csv") if (RES / "train_metrics.csv").exists() else None
    return s, tm


def place_end_labels(ax, items, gap_frac=0.07):
    """items: [(y, x, text)]. Labels at the line ends, pushed apart to a minimum vertical gap (data units)."""
    lo, hi = ax.get_ylim()
    gap = gap_frac * (hi - lo)
    placed = []
    for y, x, text in sorted(items):
        yy = y if not placed or y - placed[-1] >= gap else placed[-1] + gap
        placed.append(yy)
        ax.annotate(text, (x, yy), xytext=(6, 0), textcoords="offset points", color=TEXT, fontsize=8.5, va="center",
                    annotation_clip=False)


def direct_label(ax, xs, ys, arm, dy=0.0):
    if xs:
        ax.annotate(f"{LABEL[arm]} {ys[-1]:.1f}", (xs[-1], ys[-1]), xytext=(6, dy), textcoords="offset points",
                    color=TEXT, fontsize=8.5, va="center")


def plot_curves(ax, runs, title):
    """runs: {arm: [run dicts]} -> mean line, min-max band if >1 seed."""
    ends = []
    for arm in ARMS:
        rs = runs.get(arm, [])
        if not rs:
            continue
        steps = sorted(set.intersection(*[set(r["eval"]) for r in rs]))
        if not steps:
            continue
        vals = [[100 * r["eval"][st] for r in rs] for st in steps]
        mean = [statistics.mean(v) for v in vals]
        ax.plot(steps, mean, color=COLOR[arm], lw=2, marker=MARK[arm], ms=5, label=LABEL[arm],
                markeredgecolor="white", markeredgewidth=1.5)
        if len(rs) > 1:
            ax.fill_between(steps, [min(v) for v in vals], [max(v) for v in vals], color=COLOR[arm], alpha=0.15, lw=0)
        ends.append((mean[-1], steps, mean, arm))
    # spread direct labels vertically so they don't collide
    ends.sort()
    last = None
    for y, xs, ys, arm in ends:
        dy = 0 if last is None or y - last > 1.2 else 9
        direct_label(ax, xs, ys, arm, dy)
        last = y
    ax.set_title(title, loc="left")
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("GSM8K test acc. (%, greedy)")
    ax.margins(x=0.18)


def group(s, model, lr=None, seeds=None, ablation=False):
    """Main runs have alpha=32 (no _a suffix); ablation=True selects the scale-matched runs."""
    g = defaultdict(list)
    for n, r in s.items():
        if r["model"] != model or not r["eval"]:
            continue
        if bool(r.get("alpha")) != ablation:
            continue
        if lr is not None and float(r["lr"]) != float(lr):
            continue
        if seeds is not None and int(r["seed"]) not in seeds:
            continue
        g[r["arm"]].append(r)
    return g


def table(s, model, lr=None, seeds=None, ablation=False):
    g = group(s, model, lr, seeds, ablation)
    rows = ["| arm | runs (seeds) | step 0 | step 50 | final step | final acc | RL gain | best acc (step) |",
            "|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        rs = g.get(arm, [])
        if not rs:
            continue
        def m(step):
            v = [100 * r["eval"][step] for r in rs if step in r["eval"]]
            if not v:
                return "–"
            return f"{statistics.mean(v):.1f}" + (f" ± {statistics.stdev(v):.1f}" if len(v) > 1 else "")
        last = min(max(r["eval"]) for r in rs)
        fin = [100 * r["eval"][last] for r in rs]
        g0 = [100 * (r["eval"][last] - r["eval"][0]) for r in rs if 0 in r["eval"]]
        best = max(((100 * statistics.mean(r["eval"][st] for r in rs if st in r["eval"]), st)
                    for st in sorted(set.intersection(*[set(r["eval"]) for r in rs]))))
        rows.append(f"| {LABEL[arm]} | {len(rs)} ({','.join(sorted(str(r['seed']) for r in rs))}) | {m(0)} | {m(50)} | {last} | "
                    f"{statistics.mean(fin):.1f}" + (f" ± {statistics.stdev(fin):.1f}" if len(fin) > 1 else "") +
                    f" | {statistics.mean(g0):+.1f} | {best[0]:.1f} ({best[1]}) |")
    return "\n".join(rows)


def train_reward_plot(s, tm, model, lr, seeds, path, title):
    if tm is None or "reward/avg_raw_reward" not in tm:
        return False
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    g = group(s, model, lr, seeds)
    for arm in ARMS:
        names = [n for n, r in s.items() if r in g.get(arm, [])]
        d = tm[tm.run.isin(names)][["run", "step", "reward/avg_raw_reward"]].dropna()
        if d.empty:
            continue
        piv = d.pivot_table(index="step", columns="run", values="reward/avg_raw_reward").sort_index()
        y = (100 * piv.mean(axis=1)).rolling(5, min_periods=1).mean()
        ax.plot(y.index, y.values, color=COLOR[arm], lw=2, label=LABEL[arm])
        direct_label(ax, list(y.index), list(y.values), arm)
    ax.set_title(title, loc="left")
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("train reward (%, 5-step mean)")
    ax.margins(x=0.18)
    ax.set_xlim(left=0)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def dapo_curves(ax, s, ds, title):
    g = defaultdict(list)
    for r in s.values():
        if r["model"] == "dapo" and r.get("eval_ds") and r.get("alpha") is None:
            g[r["arm"]].append(r)
    ends = []
    for arm in ARMS:
        rs = g.get(arm, [])
        if not rs:
            continue
        steps = sorted(set.intersection(*[{int(k) for k, v in r["eval_ds"].items() if ds in v} for r in rs]))
        if not steps:
            continue
        vals = [[100 * r["eval_ds"][str(st)][ds] for r in rs] for st in steps]
        mean = [statistics.mean(v) for v in vals]
        lab = LABEL[arm] + (f" (n={len(rs)})" if len(rs) > 1 else "")
        ax.plot(steps, mean, color=COLOR[arm], lw=2, marker=MARK[arm], ms=5, label=lab, markeredgecolor="white", markeredgewidth=1.5)
        if len(rs) > 1:
            ax.fill_between(steps, [min(v) for v in vals], [max(v) for v in vals], color=COLOR[arm], alpha=0.15, lw=0)
        ends.append((mean[-1], steps, mean, arm))
    place_end_labels(ax, [(y, xs[-1], f"{LABEL[arm]} {y:.1f}") for y, xs, ys, arm in ends])
    ax.set_title(title, loc="left")
    ax.set_xlabel("DAPO step")
    ax.set_ylabel("accuracy (%, mean@4, T=1.0, top-p 0.7)")
    ax.set_xlim(-2, 76)


def dapo_scale_plot(s, path):
    """One panel per arm: alpha=32 (seed mean, min-max band) vs alpha/r=1, held-out DAPO."""
    arms = [a for a in ARMS if any(r["model"] == "dapo" and r["arm"] == a and r.get("alpha") for r in s.values())]
    if not arms:
        return False
    fig, axes = plt.subplots(1, len(arms), figsize=(4.0 * len(arms), 3.5), sharey=True)
    axes = list(np.atleast_1d(axes))
    for ax, arm in zip(axes, arms):
        ends = []
        for cond, ls, alpha_ok in (("α 32", "-", lambda a: a is None), ("α/r = 1", "--", lambda a: a is not None)):
            rs = [r for r in s.values() if r["model"] == "dapo" and r["arm"] == arm and alpha_ok(r.get("alpha")) and r.get("eval_ds")]
            if not rs:
                continue
            steps = sorted(set.intersection(*[{int(k) for k, v in r["eval_ds"].items() if "dapo_heldout" in v} for r in rs]))
            vals = [[100 * r["eval_ds"][str(t)]["dapo_heldout"] for r in rs] for t in steps]
            mean = [statistics.mean(v) for v in vals]
            lab = cond + (f" (n={len(rs)})" if len(rs) > 1 else "") + ("" if cond == "α 32" else f", α={rs[0]['alpha']}")
            ax.plot(steps, mean, color=COLOR[arm], lw=2, ls=ls, marker=MARK[arm], ms=5, markeredgecolor="white",
                    markeredgewidth=1.5, label=lab, alpha=1.0 if ls == "-" else 0.85)
            if len(rs) > 1:
                ax.fill_between(steps, [min(v) for v in vals], [max(v) for v in vals], color=COLOR[arm], alpha=0.15, lw=0)
            ends.append((mean[-1], steps[-1], cond))
        place_end_labels(ax, [(y, x, f"{cond} {y:.1f}") for y, x, cond in ends])
        ax.set_title(LABEL[arm], loc="left")
        ax.set_xlabel("DAPO step")
        ax.set_xlim(-2, 84)
        ax.legend(loc="lower right", fontsize=8)
    axes[0].set_ylabel("held-out DAPO accuracy (%, mean@4)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def dapo_table(s):
    rows = ["| run | arm | α | seed | held-out DAPO: step 0 → 10 → 20 → 30 → last | AIME-24: step 0 → 10 → 20 → 30 → last |", "|---|---|---|---|---|---|"]
    for n, r in sorted(s.items()):
        if r["model"] != "dapo" or not r.get("eval_ds"):
            continue
        ev = {int(k): v for k, v in r["eval_ds"].items()}
        last = max(ev)
        def seq(ds):
            pts = [st for st in (0, 10, 20, 30) if st in ev and st != last] + [last]
            return " → ".join(f"{100 * ev[st].get(ds, float('nan')):.1f}" for st in pts) + f" (step {last})"
        rows.append(f"| {n} | {LABEL[r['arm']]} | {r.get('alpha') or 32} | {r['seed']} | {seq('dapo_heldout')} | {seq('math_dapo')} |")
    return "\n".join(rows)


def main():
    s, tm = load()
    out = []
    if any(r["model"] == "dapo" and r.get("eval_ds") for r in s.values()):
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=False)
        dapo_curves(axes[0], s, "dapo_heldout", "Held-out DAPO-Math (500 problems)")
        dapo_curves(axes[1], s, "math_dapo", "AIME-2024 (30 problems)")
        axes[0].legend(loc="upper left", fontsize=8.5)
        fig.tight_layout()
        fig.savefig(RES / "dapo_eval.png")
        plt.close(fig)
        out.append("## DAPO-Math · Qwen3-30B-A3B-Base · experts-only LoRA, equal params, alpha 32, lr 1e-4\n\n"
                   "![](results/dapo_eval.png)\n\n" + dapo_table(s) + "\n")
        names = [n for n, r in s.items() if r["model"] == "dapo" and r.get("alpha") is None]
        if tm is not None and "reward/avg_raw_reward" in tm:
            fig, ax = plt.subplots(figsize=(6.4, 3.6))
            ends = []
            for arm in ARMS:
                an = [n for n in names if s[n]["arm"] == arm]
                d = tm[tm.run.isin(an)][["run", "step", "reward/avg_raw_reward"]].dropna()
                if d.empty:
                    continue
                piv = d.pivot_table(index="step", columns="run", values="reward/avg_raw_reward").sort_index()
                # +-1 rewards (minus overlong penalty) -> accuracy-like scale: (r+1)/2
                y = (100 * (piv.mean(axis=1) + 1) / 2).rolling(5, min_periods=1).mean()
                ax.plot(y.index, y.values, color=COLOR[arm], lw=2, label=LABEL[arm] + (f" (n={piv.shape[1]})" if piv.shape[1] > 1 else ""))
                ends.append((y.values[-1], list(y.index), list(y.values), arm))
            place_end_labels(ax, [(yv, xs[-1], f"{LABEL[arm]} {yv:.1f}") for yv, xs, ys, arm in ends])
            ax.set_title("Train reward, (r+1)/2, 5-step mean", loc="left")
            ax.set_xlabel("DAPO step")
            ax.set_ylabel("%")
            ax.set_xlim(0, 78)
            ax.legend(loc="upper left", fontsize=8.5)
            fig.tight_layout()
            fig.savefig(RES / "dapo_train_reward.png")
            plt.close(fig)
            out.append("![](results/dapo_train_reward.png)\n")
        if dapo_scale_plot(s, RES / "dapo_scale_matched.png"):
            out.append("![](results/dapo_scale_matched.png)\n")
    # 1. OLMoE LR sweep: small multiples, one panel per LR (seed 42)
    lrs = sorted({float(r["lr"]) for r in s.values() if r["model"] == "olmoe" and not r.get("alpha") and r.get("lr")})
    if lrs:
        fig, axes = plt.subplots(1, len(lrs), figsize=(4.6 * len(lrs), 3.8), sharey=True, sharex=True)
        axes = [axes] if len(lrs) == 1 else axes
        for ax, lr in zip(axes, lrs):
            plot_curves(ax, group(s, "olmoe", lr, {42}), f"OLMoE-1B-7B · lr {lr:.0e}")
            ax.set_xlim(-3, 125)
        axes[0].legend(loc="lower right", fontsize=8.5)
        fig.tight_layout()
        fig.savefig(RES / "olmoe_lr_sweep.png")
        plt.close(fig)
        out.append("## OLMoE LR sweep (seed 42)\n\n![](results/olmoe_lr_sweep.png)\n")
        for lr in lrs:
            out.append(f"**lr {lr:.0e}**\n\n" + table(s, "olmoe", lr, {42}) + "\n")
    # 2. Seeds at the common LR (any lr with >1 seed)
    seeded = defaultdict(set)
    for r in s.values():
        if r["model"] == "olmoe" and not r.get("alpha"):
            seeded[float(r["lr"])].add(int(r["seed"]))
    for lr, sd in seeded.items():
        if len(sd) > 1:
            fig, ax = plt.subplots(figsize=(6.4, 3.8))
            plot_curves(ax, group(s, "olmoe", lr), f"OLMoE-1B-7B · lr {lr:g} · mean & range over seeds {sorted(sd)}")
            ax.legend(loc="lower right", fontsize=8.5)
            fig.tight_layout()
            fig.savefig(RES / f"olmoe_seeds_lr{lr:g}.png")
            plt.close(fig)
            out.append(f"## OLMoE, lr {lr:g}, {len(sd)} seeds\n\n![](results/olmoe_seeds_lr{lr:g}.png)\n\n" + table(s, "olmoe", lr) + "\n")
            if train_reward_plot(s, tm, "olmoe", lr, None, RES / f"olmoe_train_reward_lr{lr:g}.png",
                                 f"OLMoE train reward · lr {lr:g} · mean over seeds"):
                out.append(f"![](results/olmoe_train_reward_lr{lr:g}.png)\n")
    # 2b. scale-matched ablation (alpha = effective rank -> alpha/r = 1), vs the alpha=32 runs at the same lr/seed
    abl = [r for r in s.values() if r.get("alpha") and r["eval"] and r["model"] == "olmoe"]
    if abl:
        lr = float(abl[0]["lr"])
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
        plot_curves(axes[0], group(s, "olmoe", lr, {42}), f"alpha = 32 (scale 0.07 / 4.6 / 2.0) · lr {lr:.0e}")
        plot_curves(axes[1], group(s, "olmoe", lr, {42}, ablation=True), f"alpha = rank (scale 1 for all arms) · lr {lr:.0e}")
        axes[0].legend(loc="lower right", fontsize=8.5)
        fig.tight_layout()
        fig.savefig(RES / "olmoe_scale_matched.png")
        plt.close(fig)
        out.append(f"## OLMoE scale-matched ablation (seed 42, lr {lr:.0e})\n\n![](results/olmoe_scale_matched.png)\n\n"
                   + table(s, "olmoe", lr, {42}, ablation=True) + "\n")
    # 3. Qwen3-30B-A3B
    if any(r["model"] == "qwen30b" and r["eval"] for r in s.values()):
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        plot_curves(ax, group(s, "qwen30b"), "Qwen3-30B-A3B · experts-only LoRA · 235.9M params")
        ax.legend(loc="lower right", fontsize=8.5)
        fig.tight_layout()
        fig.savefig(RES / "qwen30b.png")
        plt.close(fig)
        out.append("## Qwen3-30B-A3B\n\n![](results/qwen30b.png)\n\n" + table(s, "qwen30b") + "\n")
        lr = next(float(r["lr"]) for r in s.values() if r["model"] == "qwen30b")
        if train_reward_plot(s, tm, "qwen30b", lr, None, RES / "qwen30b_train_reward.png", "Qwen3-30B-A3B train reward"):
            out.append("![](results/qwen30b_train_reward.png)\n")
    (RES / "report_sections.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
