"""Grouping gate (CPU): do task-agnostic expert groupings keep math experts apart from WikiText/code experts?

For a grouping of the 128 experts into G groups per layer, a grouped adapter trained on math moves every expert in a group
whose group gets math traffic. Sort groups by math share and add them one by one; at each point record
math coverage (share of math assignments on adapted experts) vs. WikiText / code exposure (share of their assignments that
hit adapted experts). Report exposure at fixed math coverage (interpolated), averaged over layers. Lower = groups are
domain-pure. Per-expert (G=128) is the finest possible curve; random grouping is the no-information control.

Groupings: random | EP-contiguous blocks | k-means on base router weight rows (task-agnostic, zero data) |
co-activation of experts across training samples (math rollouts, steps 1-5) | oracle (sorted by p_math; upper bound).
"""
import glob, json, sys
import numpy as np
from safetensors import safe_open

O = "/home/dev_patel/lora_research/results/offline_diag"
RUNS = "/mnt/work/dev_patel/lora_research/runs"
HF = "/mnt/work/dev_patel/lora_research/hf/hub/models--Qwen--Qwen3-30B-A3B-Base/snapshots"
d = np.load(f"{O}/routing_base.npz")
P = {k: d[n] / d[n].sum(1, keepdims=True) for k, n in (("math", "math"), ("wiki", "wikitext103"), ("code", "code"))}
L, E = P["math"].shape
rng = np.random.default_rng(0)

# router weights
W = {}
for f in glob.glob(f"{HF}/*/*.safetensors"):
    with safe_open(f, "pt") as sf:
        for k in sf.keys():
            if k.endswith("mlp.gate.weight"):
                W[int(k.split("layers.")[1].split(".")[0])] = sf.get_tensor(k).float().numpy()
assert len(W) == L, len(W)

# co-activation (math training rollouts, steps 1-5): correlation of per-sample expert counts
C = np.concatenate([np.load(f"{RUNS}/e2_perexp_r48n_a32_s42/exports/route_stats/step_{s:05d}.npz")["counts"].astype(np.float32)
                    for s in range(1, 6)], 0)  # [samples, L, E]


def balanced_kmeans(X, G, iters=50):
    """Spherical k-means with equal-size groups (E/G each) via greedy assignment, so groups map to fixed-size GEMMs."""
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    n, cap = X.shape[0], X.shape[0] // G
    cent = X[rng.choice(n, G, replace=False)]
    for _ in range(iters):
        S = X @ cent.T
        lab = -np.ones(n, int); cnt = np.zeros(G, int)
        for idx in np.argsort(-S, axis=None):
            i, g = divmod(idx, G)
            if lab[i] < 0 and cnt[g] < cap:
                lab[i] = g; cnt[g] += 1
        new = np.stack([X[lab == g].mean(0) for g in range(G)])
        new /= np.linalg.norm(new, axis=1, keepdims=True) + 1e-8
        if np.allclose(new, cent):
            break
        cent = new
    return lab


def groupings(l, G):
    cap = E // G
    out = {"random": rng.permutation(np.repeat(np.arange(G), cap)),
           "EP-contiguous": np.repeat(np.arange(G), cap),
           "router k-means": balanced_kmeans(W[l], G)}
    x = C[:, l, :]
    corr = np.corrcoef((x / (x.sum(1, keepdims=True) + 1e-8)).T)
    out["co-activation"] = balanced_kmeans(np.nan_to_num(corr), G)
    o = np.empty(E, int); o[np.argsort(-P["math"][l])] = np.repeat(np.arange(G), cap)
    out["oracle (p_math sorted)"] = o
    return out


def curve(l, lab, G):
    m = np.array([P["math"][l][lab == g].sum() for g in range(G)])
    w = np.array([P["wiki"][l][lab == g].sum() for g in range(G)])
    c = np.array([P["code"][l][lab == g].sum() for g in range(G)])
    o = np.argsort(-m)
    return np.concatenate([[0], np.cumsum(m[o])]), np.concatenate([[0], np.cumsum(w[o])]), np.concatenate([[0], np.cumsum(c[o])])


targets = (0.5, 0.6, 0.75)
res = {}
print(f"exposure of WikiText / code at fixed math coverage (mean over {L} layers); per-expert = G=128 bound")
for G in (4, 8, 16, 32, 128):
    print(f"\n== G = {G} (group size {E // G})")
    acc = {}
    for l in range(L):
        gs = groupings(l, G) if G < 128 else {"per-expert": np.arange(E)}
        for name, lab in gs.items():
            mc, wc, cc = curve(l, lab, G)
            a = acc.setdefault(name, {t: [[], []] for t in targets})
            for t in targets:
                a[t][0].append(np.interp(t, mc, wc)); a[t][1].append(np.interp(t, mc, cc))
    for name, a in acc.items():
        row = "  ".join(f"math {t:.2f}: wiki {np.mean(a[t][0]):.3f} code {np.mean(a[t][1]):.3f}" for t in targets)
        print(f"  {name:<24s} {row}")
        res[f"G{G}|{name}"] = {str(t): [float(np.mean(a[t][0])), float(np.mean(a[t][1]))] for t in targets}
json.dump(res, open(f"{O}/group_purity.json", "w"), indent=1)
