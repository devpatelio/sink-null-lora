"""Overnight 2026-12-04 summary: training-time Sink-Null on Qwen (SkyRL GRPO, DAPO) and DeepSeek-V2-Lite (dsv2_grpo).

Everything is paired per item against the same seed's ungated run (bootstrap over items, 2000 draws).
  Qwen:     MMLU 5-shot per-item acc (results/downstream/<tag>.json.samples.jsonl); DAPO held-out step-30 per-prompt
            mean correctness over 4 samples (runs/<run>/exports/dumped_evals/global_step_30_evals/dapo_heldout.jsonl).
  DeepSeek: final GSM8K and full MMLU per-item correctness (results/dsv2_grpo/<run>/result.json), base = baseline.json.
R (recovery) = (arm - ungated) / (base - ungated): the share of the ungated retention loss that the arm undoes.
It is only defined on a forgetting seed (ungated below base with paired CI below 0).
Writes results/overnight_summary.md and prints it.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/home/dev_patel/lora_research")
RUNS = Path("/mnt/work/dev_patel/lora_research/runs")
DS = ROOT / "results/downstream"
DSV = ROOT / "results/dsv2_grpo"
RNG = np.random.default_rng(0)


def paired(a, b, n=2000):
    """Mean of a-b (in points) with a 95% bootstrap CI over items."""
    d = (np.asarray(a, float) - np.asarray(b, float)) * 100
    idx = RNG.integers(0, len(d), (n, len(d)))
    bs = d[idx].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def fmt(t):
    return "—" if t is None else f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"


def mmlu_items(tag):
    p = DS / f"{tag}.json.samples.jsonl"
    if not (DS / f"{tag}.json").exists() or not p.exists():
        return None
    rows = [json.loads(l) for l in open(p)]
    return {(r["task"], r["doc_id"]): r["acc"] for r in rows if r["task"].startswith("mmlu")}


def dapo_items(run, step=30):
    p = RUNS / run / f"exports/dumped_evals/global_step_{step}_evals/dapo_heldout.jsonl"
    if not p.exists():
        return None
    by = defaultdict(list)
    for l in open(p):
        r = json.loads(l)
        by[r["input_prompt"]].append(float(r["score"]) > 0)
    return {k: float(np.mean(v)) for k, v in by.items()}


def align(x, y):
    ks = sorted(set(x) & set(y))
    return [x[k] for k in ks], [y[k] for k in ks]


def recovery(arm, ung, base):
    gap = base - ung
    return None if gap <= 0 else (arm - ung) / gap


# ---------------------------------------------------------------- Qwen
QWEN_ARMS = [  # (label, mmlu tag pattern, train run pattern or None if post-hoc on the ungated run)
    ("ungated", "r768a256_s{s}", "e3_shared_r768_a256_s{s}"),
    ("Sink-Null online (train-time)", "r768a256sn1online_s{s}", "gate_sinknull_r768_a256_s{s}"),
    ("Sink-Null post-hoc", "r768a256sn1post_s{s}", None),
    ("SE3 online (whole-expert gate)", "r768a256se3online_s{s}", "gate_se3_r768_a256_s{s}"),
    ("SE3 post-hoc", "r768a256se3post_s{s}", None),
    ("SE3 token-0 online", "r768a256se3token0online_s{s}", "token0_se3_r768_a256_s{s}"),
    ("random rank-1 post-hoc", "r768a256rand1_s{s}", None),
    ("smaller step (alpha 128)", "r768a128_s{s}", "e3_shared_r768_a128_s{s}"),
    ("step alpha 192", "r768a192_s{s}", "e3_shared_r768_a192_s{s}"),
]
LEGACY = {("Sink-Null post-hoc", 42): "r768a256sn1_s42"}  # post-hoc SN s42 was evaluated before this naming


def qwen():
    out = ["## Qwen3-30B-A3B (GRPO on DAPO, r768, alpha 256, 30 steps)", ""]
    base = mmlu_items("base")
    for s in (42, 13, 7):
        ung_m = mmlu_items(f"r768a256_s{s}")
        ung_d = dapo_items(f"e3_shared_r768_a256_s{s}")
        if ung_m is None and ung_d is None:
            continue
        forget = None
        if ung_m and base:
            f = paired(*align(ung_m, base))
            forget = f[2] < 0
            out.append(f"**Seed {s}** — ungated MMLU vs base: {fmt(f)} → "
                       f"{'forgets (retention claims apply)' if forget else 'no clear forgetting (task cost only)'}")
        out += ["", "| arm | MMLU % | Δ MMLU vs ungated [95% CI] | R | DAPO@30 % | Δ DAPO vs ungated [95% CI] |",
                "|---|---|---|---|---|---|"]
        if base:
            out.append(f"| base | {100*np.mean(list(base.values())):.2f} | | | | |")
        for label, tag, run in QWEN_ARMS:
            m = mmlu_items(LEGACY.get((label, s), tag.format(s=s)))
            d = dapo_items(run.format(s=s)) if run else None
            if m is None and d is None:
                continue
            macc = f"{100*np.mean(list(m.values())):.2f}" if m else "—"
            dm = paired(*align(m, ung_m)) if (m and ung_m and label != "ungated") else None
            r = None
            if dm and forget and base:
                a, u = align(m, ung_m)
                b = [base[k] for k in sorted(set(m) & set(ung_m))]
                r = recovery(np.mean(a), np.mean(u), np.mean(b))
            dacc = f"{100*np.mean(list(d.values())):.2f}" if d else ("eval-only run" if run is None else "—")
            dd = paired(*align(d, ung_d)) if (d and ung_d and label != "ungated") else None
            out.append(f"| {label} | {macc} | {fmt(dm)} | {'' if r is None else f'{r:.2f}'} | {dacc} | {fmt(dd)} |")
        out.append("")
    return out


# ---------------------------------------------------------------- DeepSeek
def dsv_load(name):
    p = DSV / name / "result.json"
    if not p.exists():
        return None
    f = json.load(open(p)).get("final", {})
    g, m = f.get("gsm8k"), f.get("mmlu_full")
    return None if not g or not m else (g["correct"], m["correct"])


DSV_ARMS = [("ungated", "ungated"), ("Sink-Null fc2 (train-time)", "sinknull_fc2"),
            ("Sink-Null dual (train-time)", "sinknull_dual"), ("random direction fc2", "sinknull_fc2_rand"),
            ("random direction dual", "sinknull_dual_rand"), ("L3E54 gate online", "online_L3E54"),
            ("L3E0 gate online", "online_L3E0"), ("smaller step (alpha/2)", "shrink_half"),
            ("lower LR (lr/2)", "lr_half")]


def deepseek(prefix="s1"):
    b = json.load(open(DSV / "baseline.json"))
    bg, bm = b["gsm8k"]["correct"], b["mmlu_full"]["correct"]
    out = ["## DeepSeek-V2-Lite (GRPO on GSM8K, shared r256, alpha 512, lr 1e-4, 40 steps)", "",
           f"Base: GSM8K {100*np.mean(bg):.2f}, MMLU (full, 14,042) {100*np.mean(bm):.2f}", ""]
    for s in (42, 7, 13):
        ung = dsv_load(f"{prefix}_ungated_s{s}")
        if ung is None:
            continue
        f = paired(ung[1], bm)
        forget = f[2] < 0
        out += [f"**Seed {s}** — ungated MMLU vs base: {fmt(f)} → "
                f"{'forgets (retention claims apply)' if forget else 'no clear forgetting (task cost only)'}", "",
                "| arm | GSM8K % | Δ GSM8K vs ungated [95% CI] | MMLU % | Δ MMLU vs ungated [95% CI] | R |",
                "|---|---|---|---|---|---|"]
        for label, arm in DSV_ARMS:
            r = dsv_load(f"{prefix}_{arm}_s{s}")
            if r is None:
                continue
            is_u = arm == "ungated"
            dg = None if is_u else paired(r[0], ung[0])
            dm = None if is_u else paired(r[1], ung[1])
            rr = recovery(np.mean(r[1]), np.mean(ung[1]), np.mean(bm)) if (forget and not is_u) else None
            out.append(f"| {label} | {100*np.mean(r[0]):.2f} | {fmt(dg)} | {100*np.mean(r[1]):.2f} | {fmt(dm)} | "
                       f"{'' if rr is None else f'{rr:.2f}'} |")
        out.append("")
    return out


def deepseek_ckpt(prefix="s1c"):
    """Per-run trajectory (checkpoint GSM8K / MMLU-screen / format) plus collapse flag, and paired deltas vs ungated
    at each checkpoint where neither run of the pair has collapsed (format >= 80%)."""
    b = json.load(open(DSV / "baseline.json"))
    bs = b["mmlu_screen"]["correct"]
    out = ["## DeepSeek-V2-Lite checkpointed stage 1 (s1c): trajectory, collapse, matched-step deltas", "",
           f"Base MMLU-screen {100*np.mean(bs):.2f}. Collapsed = GSM8K accuracy below base ({100*b['gsm8k']['acc']:.1f}). "
           "fmt% = share of answers in the trained '#### n' format (format drift, not collapse).", ""]
    runs = {}
    for p in sorted(DSV.glob(f"{prefix}_*_s*/result.json")) + sorted(DSV.glob("s1_*_s42/result.json")):
        d = json.load(open(p))
        ev = {int(k): v for k, v in d.get("ckpt_evals", {}).items()}
        f = d.get("final", {})
        if f.get("gsm8k"):
            ev[d["meta"]["steps"]] = {"gsm8k": f["gsm8k"], "mmlu_screen": f.get("mmlu_screen"), "mmlu_full": f.get("mmlu_full")}
        runs[p.parent.name] = ev
    out += ["| run | step: GSM8K% (fmt%) / MMLU-scr% | collapsed by 40 |", "|---|---|---|"]
    for name, ev in runs.items():
        cells = []
        for st in sorted(ev):
            g, m = ev[st]["gsm8k"], ev[st].get("mmlu_screen") or {}
            mf = ev[st].get("mmlu_full") or {}
            mtxt = f"{100*m['acc']:.1f}" if m.get("acc") is not None else (
                f"{100*mf['acc']:.1f} (full)" if mf.get("acc") is not None else "—")
            cells.append(f"{st}: {100*g['acc']:.1f} ({100*g.get('fmt_rate', float('nan')):.0f}) / {mtxt}")
        last = ev[max(ev)]["gsm8k"] if ev else None
        col = "" if last is None else ("YES" if last["acc"] < b["gsm8k"]["acc"] else "no")
        out.append(f"| {name} | {'; '.join(cells)} | {col} |")
    out += ["", "Paired deltas vs ungated, same seed, same step, neither run collapsed at that step:", "",
            "| arm vs ungated | seed | step | Δ GSM8K [95% CI] | Δ MMLU-screen [95% CI] |", "|---|---|---|---|---|"]
    for name, ev in runs.items():
        if not name.startswith(prefix + "_") or "_ungated_" in name:
            continue
        seed = name.rsplit("_s", 1)[1]
        u = runs.get(f"{prefix}_ungated_s{seed}")
        if not u:
            continue
        for st in sorted(set(ev) & set(u)):
            a, c = ev[st], u[st]
            if min(a["gsm8k"]["acc"], c["gsm8k"]["acc"]) < b["gsm8k"]["acc"]:
                continue
            dg = paired(a["gsm8k"]["correct"], c["gsm8k"]["correct"])
            ms, mu = a.get("mmlu_screen") or {}, c.get("mmlu_screen") or {}
            dm = paired(ms["correct"], mu["correct"]) if ms.get("correct") and mu.get("correct") else None
            out.append(f"| {name.split('_', 1)[1].rsplit('_s', 1)[0]} | {seed} | {st} | {fmt(dg)} | {fmt(dm)} |")
    return out + [""]


if __name__ == "__main__":
    lines = ["# Overnight results: training-time Sink-Null (auto-generated by scripts/analyze_overnight.py)", ""]
    lines += qwen() + deepseek_ckpt() + deepseek("s1c")
    text = "\n".join(lines)
    (ROOT / "results/overnight_summary.md").write_text(text)
    print(text)
