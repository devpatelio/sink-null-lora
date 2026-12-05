"""Poster figures from docs/figures/figdata.json (made by figures_compute.py). Host python3 + matplotlib.
  python3 scripts/figures_plot.py   ->  docs/figures/f{1..5}_*.{png,svg}
Colors follow the variant everywhere (validated reference palette, first three slots + neutral gray):
  ungated / reference = gray, gated during training (the method) = blue, post-hoc mask = orange, Sink-Null = aqua."""
import json

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

D = "/home/dev_patel/lora_research/docs/figures"
d = json.load(open(f"{D}/figdata.json"))
TXT, TXT2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
C = {"ungated": "#9c9c9c", "gated during training": "#257de0", "post-hoc mask": "#f47230", "post-hoc Sink-Null": "#00b894"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "text.color": TXT, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "font.family": "DejaVu Sans"})


def save(fig, name):
    fig.savefig(f"{D}/{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{D}/{name}.svg", bbox_inches="tight")
    fig.savefig(f"{D}/{name}.pdf", bbox_inches="tight")  # vector, for the LaTeX report
    plt.close(fig)


def whisker(ax, y, v, color, label=None, size=7):
    pt, lo, hi = v
    ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
    ax.plot([pt], [y], "o", ms=size, color=color, mec=SURF, mew=2, zorder=3, label=label)


# ---------------------------------------------------------------- F1: forgetting and recovery vs base
f1 = d["f1_mmlu_vs_base"]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
order = ["ungated", "post-hoc mask", "gated during training"]
y, ticks, labels, seen = 0, [], [], set()
for run, vs in f1.items():
    for v in order:
        if v in vs:
            whisker(ax, -y, vs[v], C[v], label=None if v in seen else v)
            ax.text(vs[v][2] + 0.04, -y, f"{vs[v][0]:+.2f}", va="center", fontsize=8.5, color=TXT)
            seen.add(v)
            y += 1
    ticks.append(-(y - len([v for v in order if v in vs]) / 2 - 0.5))
    labels.append(run)
    y += 0.8
ax.axvline(0, color=TXT2, lw=1, ls="--", zorder=1)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: "0\n(base)" if abs(v) < 1e-9 else f"{v:+.2f}"))
ax.set_yticks(ticks, labels)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("Δ MMLU vs base model (points, 95% CI; n = 14,042)")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.set_title("Forgetting appears in 2 of 3 large-step RL runs; gating the 3 super experts removes it", loc="left")
ax.legend(frameon=False, loc="lower left", fontsize=8.5, handletextpad=0.3)
save(fig, "f1_forgetting_recovery")

# ---------------------------------------------------------------- F2: token-0 dissociation
f2 = d["f2_dissociation"]
labs = ["all tokens", "token 0 only", "all but token 0"]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
for ax, key, title in ((axes[0], "mmlu", "MMLU recovery"), (axes[1], "wiki_kl", "WikiText KL reduction")):
    for i, lab in enumerate(labs):
        v = f2[lab][key]
        pt = v[0] if isinstance(v, list) else v
        ax.barh(-i, pt, height=0.55, color=C["gated during training"], edgecolor=SURF, linewidth=2)
        if isinstance(v, list) and lab != "all tokens":
            ax.plot([v[1], v[2]], [-i, -i], color=TXT, lw=1.2)
        ax.text(max(pt, 0) + 4 if not isinstance(v, list) or lab == "all tokens" else max(v[2], 0) + 4, -i,
                f"{pt:.0f}%", va="center", fontsize=9, color=TXT)
    ax.axvline(0, color=TXT2, lw=1)
    ax.set_xlim(-45, 135)
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("% of the all-token effect")
axes[0].set_yticks([0, -1, -2], labs)
axes[0].tick_params(axis="y", length=0)
fig.suptitle("Where the 3 super experts are gated: the effect lives at token 0 (the attention sink)",
             x=0.01, ha="left", fontweight="bold", fontsize=11, y=1.08)
save(fig, "f2_sink_dissociation")

# ---------------------------------------------------------------- F3: sink alignment of the adapter update
f3 = d["f3_sink_alignment"]
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=True, gridspec_kw={"width_ratios": [2, 1.15]})
ax = axes[0]
layers = ["L1", "L2", "L3"]
groups = [("ungated · s42", "gated · s42"), ("ungated · s7", "gated · s7")]
x0 = 0
xt, xl = [], []
for gi, (u, g) in enumerate(groups):
    for li, L in enumerate(layers):
        xu, xg = x0 + li, x0 + li + 0.38
        ax.bar(xu, f3["qwen"][u][L], width=0.36, color=C["ungated"], edgecolor=SURF, linewidth=2,
               label="ungated" if gi == li == 0 else None)
        ax.bar(xg, f3["qwen"][g][L], width=0.36, color=C["gated during training"], edgecolor=SURF, linewidth=2,
               label="gated during training" if gi == li == 0 else None)
        ax.text(xu, f3["qwen"][u][L] * 1.15, f"{f3['qwen'][u][L]:.0f}%", ha="center", fontsize=7.5)
        xt.append(x0 + li + 0.19)
        xl.append(f"{L}\nseed {u.split('s')[-1]}" if li == 1 else L)
    x0 += 3.6
ax.axhline(f3["qwen_chance"], color=TXT2, ls="--", lw=1)
ax.text(x0 - 0.5, f3["qwen_chance"] * 1.3, "chance", ha="right", fontsize=8, color=TXT2)
ax.set_xticks(xt, xl)
ax.set_title("Qwen3-30B-A3B (RL)", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2)
ax = axes[1]
for si, s in enumerate(("42", "7", "13")):
    for li, L in enumerate(layers):
        v = max(f3["olmoe"][f"ungated · s{s}"][L], 1e-4)
        ax.bar(li + (si - 1) * 0.27, v, width=0.25, color=C["ungated"], edgecolor=SURF, linewidth=1.5)
ax.axhline(f3["olmoe_chance"], color=TXT2, ls="--", lw=1)
ax.text(2.45, f3["olmoe_chance"] * 1.3, "chance", ha="right", fontsize=8, color=TXT2)
ax.set_xticks(range(3), layers)
ax.set_title("OLMoE-1B-7B (SFT), ungated", loc="left", fontsize=10)
ax.text(1, 300, "bars per layer: seeds 42 · 7 · 13", ha="center", fontsize=8, color=TXT2)
for a in axes:
    a.set_yscale("log")
    a.set_ylim(1e-4, 1000)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
axes[0].set_ylabel("share of fc2 update on the\nsink direction (%, log)")
fig.suptitle("Without the gate, RL spends 19–33% of the early-layer update on the sink direction (Qwen only)",
             x=0.01, ha="left", fontweight="bold", fontsize=11, y=1.04)
save(fig, "f3_sink_alignment")

# ---------------------------------------------------------------- F4: detector output
f4 = d["f4_detector"]
fig, axes = plt.subplots(2, 1, figsize=(7.6, 4.6))
for ax, (model, v) in zip(axes, f4.items()):
    ex = v["experts"]
    for i, e in enumerate(ex):
        col = C["gated during training"] if e["flag"] else "#d4d4d4"
        ax.bar(i, e["amax"], width=0.7, color=col, edgecolor=SURF, linewidth=2, hatch="///" if e["late"] else None)
    ax.axhline(v["threshold"], color=TXT2, ls="--", lw=1)
    ax.text(len(ex) - 0.5, v["threshold"] * 1.08, "10% of top (cutoff)", ha="right", fontsize=8, color=TXT2)
    ax.set_xticks(range(len(ex)), [e["label"] for e in ex], rotation=60, fontsize=7.5)
    ax.set_title(f"{model}: top token-0 experts (layer,expert)", loc="left", fontsize=10)
    ax.set_ylabel("median token-0 peak\n|expert output|")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
from matplotlib.patches import Patch  # noqa: E402
axes[0].legend(handles=[Patch(color=C["gated during training"], label="detected sink expert"),
                        Patch(facecolor="#d4d4d4", label="below cutoff"),
                        Patch(facecolor="#d4d4d4", hatch="///", label="late layer (≥ 0.75·depth), excluded")],
               frameon=False, fontsize=8, loc="upper right")
fig.suptitle("Data-free detector: token ids fed at position 0; flags the experts that build the sink",
             x=0.01, ha="left", fontweight="bold", fontsize=11, y=1.01)
fig.tight_layout()
save(fig, "f4_detector")

# ---------------------------------------------------------------- F5: method vs post-hoc
f5 = d["f5_method_vs_posthoc"]
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=True)
variants = ["post-hoc mask", "post-hoc Sink-Null", "gated during training"]
for ax, key, title in ((axes[0], "mmlu", "MMLU (n = 14,042)"), (axes[1], "math", "DAPO math (n = 500)")):
    y = 0
    for seed in ("seed 42", "seed 7"):
        for v in variants:
            if v in f5[key][seed]:
                whisker(ax, -y, f5[key][seed][v], C[v], label=v if seed == "seed 42" and key == "math" else None)
                pt = f5[key][seed][v][0]
                ax.text(f5[key][seed][v][2] + (0.04 if key == "mmlu" else 0.2), -y, f"{pt:+.2f}", va="center", fontsize=8)
            elif key == "mmlu":
                ax.text(0.05, -y, "not run (seed 7 did not forget)", va="center", fontsize=8, color=TXT2, style="italic")
            y += 1
        y += 0.6
    ax.axvline(0, color=TXT2, lw=1, ls="--")
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel("Δ vs ungated (points, 95% CI)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
axes[0].set_yticks([-1, -4.6], ["seed 42", "seed 7"])
axes[0].tick_params(axis="y", length=0)
fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, fontsize=8.5, loc="lower center", ncol=3,
           bbox_to_anchor=(0.5, -0.16))
fig.suptitle("Post-hoc removal has an unpredictable math cost; gating during training was never negative", x=0.01, ha="left",
             fontweight="bold", fontsize=11, y=1.04)
fig.text(0.01, -0.2, "Math: post-hoc = mean@8 eval of the same checkpoint; gated during training = mean@4 at step 30 "
         "vs the ungated run. Seed 7 did not forget, so its MMLU deltas are near 0. Not shown: the α362 checkpoint gained +2.85 math under the post-hoc mask.", fontsize=7.5, color=TXT2)
save(fig, "f5_method_vs_posthoc")
print("ok")
