"""Routing-overlap gate for specificity-gated sparse MoE-LoRA (CPU, numpy only).

Inputs:
  results/offline_diag/routing_base.npz  base-model routing counts [48, 128] for math (DAPO responses), wikitext, code
  runs/<run>/exports/route_stats/step_*.npz  training-time routing counts (per-sample [512, 48, 128])
For each layer, choose M experts by a rule, then report (averaged over layers):
  math coverage  = share of math top-k assignments landing on the chosen experts (higher = better)
  wiki exposure  = same for WikiText (in-sample for rules that use p_wiki)
  code exposure  = same for code (held out: no rule uses it)
Rules: random, top p_math (ESFT/MoE-Sieve-style raw load), p_math - lam * p_wiki, p_math / (p_wiki + eps).
Moving-target check: selection from training steps 1-5 routing, coverage measured on steps 26-30 routing.
"""
import glob, json, sys
import numpy as np

O = "/home/dev_patel/lora_research/results/offline_diag"
RUNS = "/mnt/work/dev_patel/lora_research/runs"
TRAIN_RUN = sys.argv[1] if len(sys.argv) > 1 else "e2_perexp_r48n_a32_s42"

d = np.load(f"{O}/routing_base.npz")
norm = lambda c: c / c.sum(1, keepdims=True)
P = {"math": norm(d["math"]), "wikitext": norm(d["wikitext103"]), "code": norm(d["code"])}
L, E = P["math"].shape


def train_p(steps):
    c = sum(np.load(f"{RUNS}/{TRAIN_RUN}/exports/route_stats/step_{s:05d}.npz")["counts"].sum(0).astype(np.float64) for s in steps)
    return norm(c)


P["math_train_early"] = train_p(range(1, 6))
P["math_train_late"] = train_p(range(26, 31))


def gini(p):
    x = np.sort(p); n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def js(p, q):
    m = 0.5 * (p + q)
    kl = lambda a, b: np.sum(a * np.log((a + 1e-12) / (b + 1e-12)))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


print("== Domain routing profiles (mean over 48 layers)")
for a, b in [("math", "wikitext"), ("math", "code"), ("wikitext", "code"), ("math", "math_train_early"),
             ("math_train_early", "math_train_late")]:
    print(f"  {a:>17s} vs {b:<17s} JS={np.mean([js(P[a][l], P[b][l]) for l in range(L)]):.3f} "
          f"spearman={np.mean([spearman(P[a][l], P[b][l]) for l in range(L)]):.3f}")
for k in P:
    print(f"  gini {k:<17s} {np.mean([gini(P[k][l]) for l in range(L)]):.3f}")


def select(score, M):
    return np.argsort(-score, axis=1)[:, :M]


def cov(p, S):
    return float(np.mean([p[l, S[l]].sum() for l in range(L)]))


def rules(pm, pw):
    r = {"top p_math (raw load)": pm}
    for lam in (0.5, 1.0, 2.0):
        r[f"p_math - {lam} p_wiki"] = pm - lam * pw
    r["p_math / (p_wiki+1/E)"] = pm / (pw + 1.0 / E)
    return r


res = {}
for src, pm_sel, pm_eval in [("base routing (select+eval on base math)", P["math"], P["math"]),
                             ("train steps 1-5 -> eval on steps 26-30", P["math_train_early"], P["math_train_late"])]:
    print(f"\n== {src}")
    print(f"  {'M':>3s} {'rule':<26s} {'math cov':>9s} {'wiki exp':>9s} {'code exp (held out)':>20s}")
    for M in (16, 32, 64):
        rng = np.random.default_rng(0)
        rs = np.stack([rng.permutation(E)[:M] for _ in range(L)])
        rows = [("random", rs)] + [(n, select(s, M)) for n, s in rules(pm_sel, P["wikitext"]).items()]
        for n, S in rows:
            mc, we, ce = cov(pm_eval, S), cov(P["wikitext"], S), cov(P["code"], S)
            res[f"{src}|{M}|{n}"] = dict(math=mc, wiki=we, code=ce)
            print(f"  {M:>3d} {n:<26s} {mc:9.3f} {we:9.3f} {ce:20.3f}")
json.dump(res, open(f"{O}/routing_overlap.json", "w"), indent=1)
