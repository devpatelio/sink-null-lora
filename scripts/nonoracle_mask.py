"""Non-oracle Fisher masks (pre-registration: docs/superpowers/specs/2026-12-02-sensitivity-probe.md, last section).

Compares top-2-per-layer Fisher hubs from non-oracle WikiText-only scores (zero-shot random probe, step-5 adapters) with the
oracle hubs (posthoc_costx2 gate: U-90 s42 step 30, wiki+code) and the step-30 wiki-only hubs; writes a gate per candidate.
Usage: python nonoracle_mask.py
"""
import json
import os

import numpy as np

OUT = "/home/dev_patel/lora_research/results/offline_diag"
GATES = "/home/dev_patel/lora_research/results/gates"
CANDIDATES = {
    "rand": "sens_e4_shared_r48_a90_s42_s30_fisher_wiki_randprobe0.npz",
    "s5": "sens_e4_shared_r48_a90_s42_s5_fisher_wiki.npz",
    "s5x": "sens_e4_shared_r48_a90_s7_s5_fisher_wiki.npz",
}
ORACLE_GATE = f"{GATES}/posthoc_costx2_e4shared_s42_s30.npz"
WIKI30 = "sens_e4_shared_r48_a90_s42_s30_fisher_wiki.npz"
K = 2


def excl_mask(F, k=K):
    """phi = 1 everywhere except the k highest-F experts per layer (phi = 0)."""
    order = np.argsort(-F, axis=1, kind="stable")[:, :k]
    m = np.ones(F.shape, np.float32)
    np.put_along_axis(m, order, 0.0, axis=1)
    return m


def topk_overlap(a, b, k=K):
    ta = np.argsort(-a, axis=1, kind="stable")[:, :k]
    tb = np.argsort(-b, axis=1, kind="stable")[:, :k]
    return np.array([len(set(x) & set(y)) for x, y in zip(ta, tb)])


def hubs_score_from_gate(phi):
    """A score whose top-k per layer are exactly the gate's excluded (phi = 0) experts."""
    return (phi == 0).astype(np.float64)


def wiki_F(path, half=None):
    d = np.load(f"{OUT}/{path}")
    return d[f"Fwiki_{half}"] if half else d["Fwiki_a"] + d["Fwiki_b"]


def main():
    oracle = hubs_score_from_gate(np.load(ORACLE_GATE)["phi"])
    w30 = wiki_F(WIKI30)
    rep = {"chance": K * K / oracle.shape[1],
           "wiki30_vs_oracle": float(topk_overlap(w30, oracle).mean()),
           "wiki30_split_half": float(topk_overlap(wiki_F(WIKI30, "a"), wiki_F(WIKI30, "b")).mean())}
    for name, f in CANDIDATES.items():
        if not os.path.exists(f"{OUT}/{f}"):
            rep[name] = "missing"
            continue
        F = wiki_F(f)
        ov = topk_overlap(F, oracle)
        rep[name] = {"vs_oracle_mean": float(ov.mean()), "vs_oracle_min": int(ov.min()),
                     "vs_oracle_layers_full": int((ov == K).sum()), "vs_wiki30_mean": float(topk_overlap(F, w30).mean()),
                     "split_half": float(topk_overlap(wiki_F(f, "a"), wiki_F(f, "b")).mean()),
                     "oracle_in_top4": float(topk_overlap(F, oracle, k=4).mean())}
        np.savez(f"{GATES}/nonoracle_{name}_wikix2.npz", phi=excl_mask(F))
    names = [n for n in CANDIDATES if isinstance(rep.get(n), dict)]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rep[f"{a}_vs_{b}"] = float(topk_overlap(wiki_F(CANDIDATES[a]), wiki_F(CANDIDATES[b])).mean())
    json.dump(rep, open(f"{OUT}/nonoracle_mask_overlap.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
