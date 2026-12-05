"""Sensitivity probe (Tiers 1 and 3): does routing load pick the right experts to gate, or do utility/Fisher do better?

Pre-registration: docs/superpowers/specs/2026-12-02-sensitivity-probe.md.

Every routed expert's (shared) LoRA delta is multiplied by a per-expert gate phi[layer, e]:
  * grad mode: phi is a float32 leaf tensor per layer, so autograd gives d(objective)/d(phi_e) for all 6,144 experts at once
  * list mode: phi is a python list (0 skips the expert's delta entirely), for fast no-grad ablation sweeps

Subcommands (run inside the container, see run_sensitivity_probe.sh):
  score-grpo    U1/U0 (GRPO-surrogate gradient at phi=1 / phi=0), NLL gradients, token counts; split halves a/b
  score-fisher  model-sampled diagonal Fisher on phi at phi=0 for --domain wiki|code; split halves a/b
  ablate        evaluate a slice (--part/--nparts) of the gate configs on the eval split; per-sample arrays
  report        merge, retention/KL metrics with paired bootstrap CIs, split-half reliability, pre-registered verdict
"""
import argparse, glob, json, os, random, sys, time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offline_lora_diag as D  # noqa: E402

OUT = D.OUT
BUDGETS = (32, 64, 96, 112)
FAMILIES = ("load", "util_norm", "attr", "cost", "ratio", "random", "mass")


# --------------------------------------------------------------------------------------------- gated forward
def _gated_delta(x, fac, e, c, probe=None, U=None):
    """LoRA delta of expert e with gate c on the rank-r intermediate: s * B (c * (A x)).
    c: python float, 0-d tensor (expert gate) or [r] tensor (rank-wise gate, Delta W_e = s * B diag(c) A).
    probe: optional fp32 zeros [E, out, r]; its .grad is d(objective)/dB restricted to expert e's tokens."""
    B, A, s = fac
    i = e if B.shape[0] > 1 else 0
    j = e if A.shape[0] > 1 else 0
    if U is not None:  # Sink-Null: LoRA input projected off U (offline_lora_diag.project_input)
        x = D.project_input(x, U)
    z = F.linear(x, A[j])
    if isinstance(c, torch.Tensor):
        z = (z.to(torch.promote_types(z.dtype, torch.float32)) * c).to(x.dtype)
    elif c != 1.0:
        z = z * c
    d = s * F.linear(z, B[i])
    if probe is not None:
        d = d + (s * F.linear(z.to(probe.dtype), probe[e])).to(d.dtype)
    return d


def probe_forward(self, hidden_states, top_k_index, top_k_weights):
    """Qwen3MoeExperts.forward + shared/per-expert LoRA gated per expert (or per expert and rank component) by
    self._phi_t (tensor rows, grad mode) or self._phi_l (python floats / device rows, no-grad sweeps).
    Optional: per-expert B-gradient probes self._bprobe {"fc1", "fc2"}; routed-token counts into self._count."""
    final = torch.zeros_like(hidden_states)
    with torch.no_grad():
        mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
    lora, pt, pl, bp = self._lora, self._phi_t, self._phi_l, self._bprobe
    cnt, cm = self._count, self._count_mask
    for e in hit:
        e = int(e[0])
        pos, tok = torch.where(mask[e])
        if cnt is not None:
            cnt[e] += cm[tok].sum() if cm is not None else len(tok)
        c = None
        if lora is not None:
            c = pt[e] if pt is not None else (pl[e] if pl is not None else 1.0)
            scope = getattr(self, "_scope", None)
            if scope is not None and D.proj_of(self, e, "fc1") is not None:
                raise NotImplementedError("Sink-Null projection does not combine with token scopes")
            if scope is not None and (isinstance(c, torch.Tensor) or c != 1.0):
                if isinstance(c, torch.Tensor):
                    raise NotImplementedError("token scopes support scalar per-expert gates only")
                c = D.scoped_coef(c, scope, tok)  # gate on scoped tokens, full adapter elsewhere
            elif not isinstance(c, torch.Tensor) and c == 0.0:
                c = None
        x = hidden_states[tok]
        gu = F.linear(x, self.gate_up_proj[e])
        if c is not None:
            gu = gu + _gated_delta(x, lora["fc1"], e, c, bp and bp["fc1"], D.proj_of(self, e, "fc1")).to(gu.dtype)
        gate, up = gu.chunk(2, dim=-1)
        h = self.act_fn(gate) * up
        y = F.linear(h, self.down_proj[e])
        if c is not None:
            y = y + _gated_delta(h, lora["fc2"], e, c, bp and bp["fc2"], D.proj_of(self, e, "fc2")).to(y.dtype)
        y = y * top_k_weights[tok, pos, None]
        final.index_add_(0, tok, y.to(final.dtype))
    return final


def install(model):
    import types
    experts = []
    for layer in model.model.layers:
        ex = layer.mlp.experts
        ex.forward = types.MethodType(probe_forward, ex)
        ex._lora = ex._phi_t = ex._phi_l = ex._count = ex._count_mask = ex._bprobe = None
        ex._scope = None
        ex._proj = None
        experts.append(ex)
    return experts


def _list_rows(rows, device):
    """Gate rows for no-grad mode: float per expert ([E]) or, rank-wise ([E, r]), 0.0 / 1.0 for uniform rows else a
    device tensor."""
    rows = np.asarray(rows, dtype=np.float32)
    if rows.ndim == 1:
        return [float(v) for v in rows]
    out = []
    for r in rows:
        if (r == r[0]).all():
            out.append(float(r[0]))
        else:
            out.append(torch.tensor(r, device=device))
    return out


def set_state(experts, lora=None, phi_t=None, phi_l=None, count=None, count_mask=None, bprobe=None):
    for L, ex in enumerate(experts):
        ex._lora = None if lora is None else lora[L]
        ex._phi_t = None if phi_t is None else phi_t[L]
        ex._phi_l = None if phi_l is None else _list_rows(phi_l[L], ex.gate_up_proj.device)
        ex._count = None if count is None else count[L]
        ex._count_mask = None if count_mask is None else count_mask.to(ex.gate_up_proj.device)
        ex._bprobe = None if bprobe is None else bprobe.get(L)


def phi_leaves(experts, value, rank=None):
    """Gate leaves per layer: [E] (expert) or [E, rank] (rank-wise)."""
    shape = lambda ex: (ex.num_experts,) if rank is None else (ex.num_experts, rank)
    return [torch.full(shape(ex), float(value), device=ex.gate_up_proj.device, dtype=torch.float32,
                       requires_grad=True) for ex in experts]


def lora_rank(experts):
    lo = experts[0]._lora
    return None if lo is None else lo["fc1"][1].shape[1]


def make_bprobes(experts, layers):
    """Zero fp32 probes [E, out, r] for fc1 and fc2 at the given layers (requires grad)."""
    out = {}
    for L in layers:
        ex = experts[L]
        dev = ex.gate_up_proj.device
        out[L] = {p: torch.zeros(ex.num_experts, ex._lora[p][0].shape[1], ex._lora[p][0].shape[2], device=dev,
                                 dtype=torch.float32, requires_grad=True) for p in ("fc1", "fc2")}
    return out


def _stack(gs):
    return torch.stack([g.detach().float().cpu() for g in gs]).numpy().astype(np.float64)


# --------------------------------------------------------------------------------------------- per-token math
def token_logprobs(logits, tgt):
    """log p(tgt) per position; logits [B, T, V] (any dtype), tgt [B, T]. fp32, differentiable."""
    lf = logits.float()
    return lf.gather(-1, tgt[..., None])[..., 0] - torch.logsumexp(lf, -1)


@torch.no_grad()
def kl_rows(base_logits, logits, m, chunk=512):
    """Per-row sum over masked positions of KL(adapted || base)."""
    out = torch.zeros(base_logits.shape[0], dtype=torch.float64)
    for i in range(0, base_logits.shape[1], chunk):
        sl = slice(i, i + chunk)
        lb = torch.log_softmax(base_logits[:, sl].float(), -1)
        la = torch.log_softmax(logits[:, sl].float(), -1)
        out += ((la.exp() * (la - lb)).sum(-1) * m[:, sl].float()).sum(1).double().cpu()
    return out


# --------------------------------------------------------------------------------------------- scoring
def grpo_grads(model, experts, samples, pad_id, phi_value, bs, count=False, probe_layers=(), log=None):
    """samples: [(ids, lab, adv)]. Gradients w.r.t. rank-wise gates phi [L, E, r] (all = phi_value) of
      S_util = (1/N) sum_i adv_i * tokenmean_t lp_it   (on-policy GRPO surrogate)
      S_lp   = sum_{i,t} lp_it                         (own-response log-likelihood)
    The expert-level gradient is the sum over r. Optional: routed-token counts [L, E] and per-expert B gradients at
    probe_layers ({L: {"fc1"|"fc2": [E, out, r]}} for each objective)."""
    dev = D.first_device(model)
    N = len(samples)
    r = lora_rank(experts)
    gu = gn = None
    cnt = [torch.zeros(ex.num_experts, device=ex.gate_up_proj.device, dtype=torch.float64) for ex in experts] if count else None
    bacc = {k: {L: {p: None for p in ("fc1", "fc2")} for L in probe_layers} for k in ("util", "lp")}
    lora = [ex._lora for ex in experts]
    t0 = time.time()
    for bi in range(0, N, bs):
        b = samples[bi:bi + bs]
        ids, att, lab = D.pad([(x, m) for x, m, _ in b], pad_id)
        adv = torch.tensor([a for _, _, a in b], dtype=torch.float32)
        phis = phi_leaves(experts, phi_value, rank=r)
        probes = make_bprobes(experts, probe_layers) if probe_layers else None
        set_state(experts, lora=lora, phi_t=phis, count=cnt, count_mask=att.reshape(-1).bool() if count else None,
                  bprobe=probes)
        logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits[:, :-1]
        lp = token_logprobs(logits, ids[:, 1:].to(logits.device))
        m = lab[:, 1:].to(lp.device).float()
        tm = (lp * m).sum(1) / m.sum(1).clamp(min=1)
        s_util = (adv.to(tm.device) * tm).sum() / N
        s_lp = (lp * m).sum()
        plist = [probes[L][p] for L in probe_layers for p in ("fc1", "fc2")] if probes else []
        for key, obj, keep in (("util", s_util, True), ("lp", s_lp, False)):
            gs = torch.autograd.grad(obj, phis + plist, retain_graph=keep)
            a = _stack(gs[:len(phis)])
            if key == "util":
                gu = a if gu is None else gu + a
            else:
                gn = a if gn is None else gn + a
            for (L, p), g in zip([(L, p) for L in probe_layers for p in ("fc1", "fc2")], gs[len(phis):]):
                g = g.detach().cpu()
                bacc[key][L][p] = g if bacc[key][L][p] is None else bacc[key][L][p] + g
        del logits, lp, phis, probes, plist
        if log and (bi // bs) % 10 == 0:
            log(f"grpo phi={phi_value} {bi + len(b)}/{N} samples {time.time() - t0:.0f}s")
    set_state(experts, lora=lora)
    out = {"util": gu, "lp": gn}
    if count:
        out["count"] = torch.stack([c.cpu() for c in cnt]).numpy()
    if probe_layers:
        out["bgrad"] = bacc
    return out


def fisher_diag(model, experts, seqs, seed=0, log=None):
    """Model-sampled diagonal Fisher of the gates at phi=0, expert-level and rank-wise: sums over sequences of squared
    per-sequence gradients of sum_t log p(y_t), with y_t ~ p(.|x_<t) drawn independently at every position
    (teacher-forced on x). seqs: [(ids, mask)], one at a time. The expert gradient is the sum of its r rank gradients.
    Returns {"F": [L,E], "F_rank": [L,E,r], "gsum": [L,E] (~0 in expectation), "tokens": int}."""
    dev = D.first_device(model)
    gen = None
    r = lora_rank(experts)
    lora = [ex._lora for ex in experts]
    Fm = Fr = gs = None
    ntok = 0
    t0 = time.time()
    for i, (x, msk) in enumerate(seqs):
        phis = phi_leaves(experts, 0.0, rank=r)
        set_state(experts, lora=lora, phi_t=phis)
        logits = model(input_ids=x[None].to(dev)).logits[:, :-1]
        with torch.no_grad():
            if gen is None:
                gen = torch.Generator(device=logits.device).manual_seed(seed)
            probs = torch.softmax(logits.float(), -1)[0]
            y = torch.multinomial(probs, 1, generator=gen)[:, 0][None]
        lp = token_logprobs(logits, y.to(logits.device))
        m = msk[None, 1:].to(lp.device).float()
        gr = _stack(torch.autograd.grad((lp * m).sum(), phis))
        g = gr.sum(-1)
        Fm = g * g if Fm is None else Fm + g * g
        Fr = gr * gr if Fr is None else Fr + gr * gr
        gs = g if gs is None else gs + g
        ntok += int(m.sum().item())
        del logits, lp, phis, probs
        if log and i % 16 == 0:
            log(f"fisher {i + 1}/{len(seqs)} seqs {time.time() - t0:.0f}s")
    set_state(experts, lora=lora)
    return {"F": Fm, "F_rank": Fr, "gsum": gs, "tokens": ntok}


# --------------------------------------------------------------------------------------------- gate families
def topm_mask(score, M):
    """Per layer keep the M highest-scoring experts (phi=1), others 0. score [L, E]."""
    order = np.argsort(-score, axis=1, kind="stable")
    m = np.zeros_like(score, dtype=np.float32)
    np.put_along_axis(m, order[:, :M], 1.0, axis=1)
    return m


def mass_counts(load, tau):
    """Per layer: smallest number of experts (by load, descending) whose cumulative share reaches tau."""
    s = -np.sort(-(load / load.sum(1, keepdims=True)), axis=1)
    c = np.cumsum(s, axis=1)
    return np.minimum((c < tau - 1e-12).sum(1) + 1, load.shape[1])


def mass_mask(load, M):
    """Tier 3: per-layer cumulative-mass gate with tau calibrated so the mean kept count is closest to M."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if mass_counts(load, mid).mean() < M:
            lo = mid
        else:
            hi = mid
    best = min((lo, hi), key=lambda t: abs(mass_counts(load, t).mean() - M))
    k = mass_counts(load, best)
    order = np.argsort(-load, axis=1, kind="stable")
    m = np.zeros_like(load, dtype=np.float32)
    for L in range(load.shape[0]):
        m[L, order[L, :k[L]]] = 1.0
    return m, float(best), k


def family_scores(sc):
    """Scores (higher = keep) for every ranking family from the probe outputs. sc: dict of [L, E] arrays."""
    E = sc["load"].shape[1]
    U1 = sc["U1a"] + sc["U1b"]
    U0 = sc["U0a"] + sc["U0b"]
    attr = 0.5 * (U0 + U1)
    n = sc["count"]
    util_norm = np.where(n > 0, U1 / np.maximum(n, 1), -np.inf)
    Fw, Fc = sc["Fwiki_a"] + sc["Fwiki_b"], sc["Fcode_a"] + sc["Fcode_b"]
    cost = Fw / Fw.sum() + Fc / Fc.sum()
    eps = 0.01 * np.median(cost[cost > 0]) if (cost > 0).any() else 1e-12
    rng = np.random.default_rng(0)
    return {"load": sc["load"], "util_norm": util_norm, "attr": attr, "cost": -cost, "ratio": attr / (cost + eps),
            "random": rng.random(sc["load"].shape), "_cost": cost, "_attr": attr, "_U1": U1, "_E": E}


def build_configs(sc):
    fs = family_scores(sc)
    cfg, meta = {"full": np.ones_like(sc["load"], dtype=np.float32)}, {}
    for fam in FAMILIES:
        for M in BUDGETS:
            if fam == "mass":
                m, tau, k = mass_mask(sc["load"], M)
                meta[f"mass_M{M}"] = {"tau": tau, "kept_mean": float(k.mean()), "kept_min": int(k.min()), "kept_max": int(k.max())}
            else:
                m = topm_mask(fs[fam], M)
            cfg[f"{fam}_M{M}"] = m
    return cfg, meta


# --------------------------------------------------------------------------------------------- statistics
def spearman(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    ra, rb = a[ok].argsort().argsort().astype(float), b[ok].argsort().argsort().astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


def math_metrics(adv, lpsum, ntok, base, full, c, idx=None):
    """Surrogate and NLL retention of config c relative to full, on samples idx (bootstrap resample)."""
    if idx is None:
        idx = np.arange(len(adv))
    a, n = adv[idx], ntok[idx]
    tm = lambda k: lpsum[k][idx] / n
    s = lambda k: float((a * (tm(k) - tm(base))).mean())
    d = lambda k: float((lpsum[k][idx] - lpsum[base][idx]).sum())
    return s(c) / s(full), d(c) / d(full)


def off_metrics(kl, tok, c, idx=None):
    if idx is None:
        idx = np.arange(len(tok))
    return float(kl[c][idx].sum() / tok[idx].sum())


def _win(v):
    """Tier-1 win rule on a paired delta dict (vs a reference): not significantly worse on R_s or K_rel, and
    significantly better on at least one."""
    if not v:
        return False
    r, k = v["R_s"], v["K_rel"]
    return bool((r["hi"] > 0 and k["lo"] < 0) and (r["lo"] > 0 or k["hi"] < 0))


def evaluate(ab, configs, n_boot=2000, seed=0, pairs=None):
    """ab: merged ablation arrays. Returns per-config metrics with 95% bootstrap CIs and paired deltas vs load_M."""
    rng = np.random.default_rng(seed)
    mth, off = ab["math"], ab["off"]
    Nm = len(mth["adv"])
    doms = sorted(off)
    boots_m = [rng.integers(0, Nm, Nm) for _ in range(n_boot)]
    boots_o = {d: [rng.integers(0, len(off[d]["tok"]), len(off[d]["tok"])) for _ in range(n_boot)] for d in doms}

    def point(c, bi=None):
        im = None if bi is None else boots_m[bi]
        rs, rn = math_metrics(mth["adv"], mth["lp"], mth["ntok"], "base", "full", c, im)
        ks = {}
        for d in doms:
            io = None if bi is None else boots_o[d][bi]
            ks[d] = off_metrics(off[d]["kl"], off[d]["tok"], c, io) / off_metrics(off[d]["kl"], off[d]["tok"], "full", io)
        return np.array([rs, rn, np.mean(list(ks.values()))] + [ks[d] for d in doms])

    names = ["R_s", "R_nll", "K_rel"] + [f"K_{d}_rel" for d in doms]
    res = {}
    B = {c: np.stack([point(c, b) for b in range(n_boot)]) for c in configs if c != "full"}
    for c in configs:
        if c == "full":
            continue
        p = point(c)
        lo, hi = np.percentile(B[c], [2.5, 97.5], axis=0)
        res[c] = {k: {"v": float(p[i]), "lo": float(lo[i]), "hi": float(hi[i])} for i, k in enumerate(names)}
        res[c]["K_abs"] = {d: off_metrics(off[d]["kl"], off[d]["tok"], c) for d in doms}
        fam, _, M = c.rpartition("_M")
        if pairs is None and fam != "load" and f"load_M{M}" in B:
            dlt = B[c] - B[f"load_M{M}"]
            dp = p - point(f"load_M{M}")
            dlo, dhi = np.percentile(dlt, [2.5, 97.5], axis=0)
            res[c]["vs_load"] = {k: {"v": float(dp[i]), "lo": float(dlo[i]), "hi": float(dhi[i])} for i, k in enumerate(names)}
    for c, ref in pairs or []:
        dlt = B[c] - B[ref]
        dp = point(c) - point(ref)
        dlo, dhi = np.percentile(dlt, [2.5, 97.5], axis=0)
        res[c][f"vs_{ref}"] = {k: {"v": float(dp[i]), "lo": float(dlo[i]), "hi": float(dhi[i])} for i, k in enumerate(names)}
    return res


def verdict(res, reliab):
    """Pre-registered rule (spec §Pre-registered decision)."""
    out = {}
    for fam in FAMILIES:
        if fam in ("load", "random"):
            continue
        wins = []
        for M in (32, 64, 96):
            v = res.get(f"{fam}_M{M}", {}).get("vs_load")
            if not v:
                continue
            wins.append(_win(v))
        rel = reliab.get(fam)
        noise = rel is not None and rel < 0.3
        out[fam] = {"wins_at_32_64_96": wins, "beats_load": (sum(wins) >= 2) and not noise,
                    "split_half_spearman": rel, "declared_noise": noise}
    return out


# --------------------------------------------------------------------------------------------- data
def math_split(run, step, max_len, tok):
    rows = D.read_dump(run, step)
    groups = D.grpo_samples(rows, 10 ** 9, seed=0)  # non-degenerate groups, shuffled with seed 0
    enc = lambda g: [(*D.encode_pr(tok, r["prompt"], r["response"], max_len), float(a)) for r, a in g]
    score_g, eval_g = groups[:112], groups[112:]
    return ([s for g in score_g[0::2] for s in enc(g)], [s for g in score_g[1::2] for s in enc(g)],
            [s for g in eval_g for s in enc(g)])


def off_split(name):
    X = torch.load(sorted(glob.glob(f"{D.OFFDOMAIN}/{name}_*.pt"))[0])
    seq = lambda x: (x, torch.ones(len(x), dtype=torch.bool))
    return [seq(x) for x in X[:64]], [seq(x) for x in X[64:128]], [seq(x) for x in X[128:256]]


DOMAINS = {"wiki": "wikitext103_test", "code": "code_python"}


def tag_of(a):
    return f"{a.run}_s{a.step}"


def load_split_model(devices):
    """Like offline_lora_diag.load_model, but balanced across GPUs so backward has activation headroom on each."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(D.MODEL)
    kw = dict(dtype=torch.bfloat16)
    if len(devices) == 1:
        kw["device_map"] = {"": devices[0]}
    else:
        n = len(devices)
        per = 60 / n + 2  # ~57 GiB of weights spread evenly, the rest of each 80 GiB card left for activations / logits
        kw["device_map"] = "auto"
        kw["max_memory"] = {int(d.split(":")[1]): f"{per:.0f}GiB" for d in devices}
    model = AutoModelForCausalLM.from_pretrained(D.MODEL, **kw)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def random_probe(lora, seed):
    """Zero-shot probe: same shapes, scales and Frobenius norms as `lora`, seeded random directions (no training signal).
    With a shared adapter every expert sees the same delta W, so the expert ranking of the Fisher depends only on each
    expert's own tokens (inputs and output gradients), not on the probe's scale."""
    g = torch.Generator().manual_seed(seed)
    is_dict = isinstance(lora, dict)  # D.load_adapter returns {layer: {...}}; adapter_to_layers returns a list
    keys = sorted(lora) if is_dict else range(len(lora))
    out = {} if is_dict else []
    for key in keys:
        layer = lora[key]
        d = {}
        for p, (B, A, s) in layer.items():
            Bn = torch.randn(B.shape, generator=g, dtype=torch.float32)
            An = torch.randn(A.shape, generator=g, dtype=torch.float32)
            Bn = (Bn * (B.float().norm() / Bn.norm())).to(B.dtype)
            An = (An * (A.float().norm() / An.norm())).to(A.dtype)
            d[p] = (Bn.to(B.device), An.to(A.device), s)
        if is_dict:
            out[key] = d
        else:
            out.append(d)
    return out


def setup(a):
    model, tok = load_split_model(a.devices)
    experts = install(model)
    ad = D.load_adapter(a.run, a.step)
    if getattr(a, "random_probe", -1) >= 0:
        ad = random_probe(ad, a.random_probe)
    lora = D.adapter_to_layers(ad, experts)
    set_state(experts, lora=lora)
    return model, tok, experts, lora


def logger(name):
    def log(msg):
        print(f"[{name}] {time.strftime('%H:%M:%S')} {msg}", flush=True)
    return log


# --------------------------------------------------------------------------------------------- commands
PROBE_LAYERS = (0, 12, 24, 36, 47)
BGRAD_DIR = f"{D.LORA_ROOT}/sens_bgrad"


def cmd_score_grpo(a):
    log = logger("score-grpo")
    model, tok, experts, lora = setup(a)
    ha, hb, _ = math_split(a.run, a.step, a.max_len, tok)
    halves = {"a": ha[:a.limit or None], "b": hb[:a.limit or None]}
    log(f"scoring samples: a={len(ha)} b={len(hb)}; this process: halves {a.half}")
    out = {}
    os.makedirs(BGRAD_DIR, exist_ok=True)
    for h in a.half.split(","):
        S = halves[h]
        g1 = grpo_grads(model, experts, S, tok.pad_token_id, 1.0, a.bs, count=True, probe_layers=PROBE_LAYERS, log=log)
        torch.save(g1.pop("bgrad"), f"{BGRAD_DIR}/{tag_of(a)}_{h}{a.suffix}.pt")
        g0 = grpo_grads(model, experts, S, tok.pad_token_id, 0.0, a.bs, log=log)
        for k, g in (("U1", g1["util"]), ("U0", g0["util"]), ("LP1", g1["lp"]), ("LP0", g0["lp"])):
            out[f"{k}{h}"] = g.sum(-1)
            out[f"{k}{h}_rank"] = g
        out[f"count{h}"] = g1["count"]
    np.savez(f"{OUT}/sens_{tag_of(a)}_grpo_{a.half.replace(',', '')}{a.suffix}.npz", **out)
    log("done")


def cmd_score_fisher(a):
    log = logger(f"score-fisher-{a.domain}")
    model, tok, experts, lora = setup(a)
    for dom in a.domain.split(","):
        fa, fb, _ = off_split(DOMAINS[dom])
        out = {}
        for h, S in (("a", fa), ("b", fb)):
            r = fisher_diag(model, experts, S[:a.limit or None], seed={"a": 0, "b": 1}[h], log=log)
            out.update({f"F{dom}_{h}": r["F"], f"F{dom}_{h}_rank": r["F_rank"], f"G{dom}_{h}": r["gsum"],
                        f"T{dom}_{h}": np.array(r["tokens"])})
        np.savez(f"{OUT}/sens_{tag_of(a)}_fisher_{dom}{a.suffix}.npz", **out)
        log(f"{dom} done")


def load_grpo(t):
    g = {}
    for f in sorted(glob.glob(f"{OUT}/sens_{t}_grpo_*.npz")):
        if "smoke" not in f:
            g.update(dict(np.load(f)))
    return g


def load_scores(a):
    t = tag_of(a)
    g = load_grpo(t)
    fw = dict(np.load(f"{OUT}/sens_{t}_fisher_wiki.npz"))
    fc = dict(np.load(f"{OUT}/sens_{t}_fisher_code.npz"))
    sc = {k: g[k] for k in ("U1a", "U1b", "U0a", "U0b", "LP1a", "LP1b", "LP0a", "LP0b")}
    sc["count"] = g["counta"] + g["countb"]
    sc.update({"Fwiki_a": fw["Fwiki_a"], "Fwiki_b": fw["Fwiki_b"], "Fcode_a": fc["Fcode_a"], "Fcode_b": fc["Fcode_b"],
               "Twiki": int(fw["Twiki_a"]) + int(fw["Twiki_b"]), "Tcode": int(fc["Tcode_a"]) + int(fc["Tcode_b"])})
    sc["load"] = D.train_load(a.load_run or a.run, range(1, 6))
    return sc


@torch.no_grad()
def run_ablation(a, configs, mine, outpath, log):
    """Evaluate gate configs `mine` (plus base) on the eval split; save per-sample arrays to outpath."""
    model, tok, experts, lora = setup(a)
    dev = D.first_device(model)
    _, _, ev = math_split(a.run, a.step, a.max_len, tok)
    out = {"math_adv": np.array([s[2] for s in ev]), "math_ntok": np.array([int(s[1][1:].sum()) for s in ev])}
    lp = {c: [] for c in ["base"] + mine}
    t0 = time.time()
    for bi in range(0, len(ev), a.bs):
        ids, att, lab = D.pad([(x, m) for x, m, _ in ev[bi:bi + a.bs]], tok.pad_token_id)
        ids, att = ids.to(dev), att.to(dev)
        for c in ["base"] + mine:
            set_state(experts, lora=None if c == "base" else lora, phi_l=None if c == "base" else configs[c])
            logits = model(input_ids=ids, attention_mask=att).logits[:, :-1]
            l = token_logprobs(logits, ids[:, 1:].to(logits.device))
            lp[c].append((l * lab[:, 1:].to(l.device)).sum(1).double().cpu())
            del logits, l
        if (bi // a.bs) % 10 == 0:
            log(f"math {bi + a.bs}/{len(ev)} {time.time() - t0:.0f}s")
    for c in lp:
        out[f"math_lp|{c}"] = torch.cat(lp[c]).numpy()
    for dom, name in DOMAINS.items():
        _, _, ev_o = off_split(name)
        kl = {c: [] for c in mine}
        toks = []
        for bi in range(0, len(ev_o), a.bs):
            ids, att, lab = D.pad(ev_o[bi:bi + a.bs], tok.pad_token_id)
            ids, att = ids.to(dev), att.to(dev)
            set_state(experts, lora=None)
            lb = model(input_ids=ids, attention_mask=att).logits[:, :-1]
            m = lab[:, 1:].to(lb.device)
            toks.append(m.sum(1).cpu())
            for c in mine:
                set_state(experts, lora=lora, phi_l=configs[c])
                la = model(input_ids=ids, attention_mask=att).logits[:, :-1]
                kl[c].append(kl_rows(lb, la.to(lb.device), m))
                del la
            del lb
            if (bi // a.bs) % 8 == 0:
                log(f"{dom} {bi + a.bs}/{len(ev_o)} {time.time() - t0:.0f}s")
        out[f"{dom}_tok"] = torch.cat(toks).numpy()
        for c in mine:
            out[f"{dom}_kl|{c}"] = torch.cat(kl[c]).numpy()
    np.savez(outpath, **out)
    log("done")


def _my_slice(configs, part, nparts):
    mine = sorted(configs)[part::nparts]
    return mine if "full" in mine else ["full"] + mine


def cmd_ablate(a):
    log = logger(f"ablate-{a.part}/{a.nparts}")
    configs, _ = build_configs(load_scores(a))
    mine = _my_slice(configs, a.part, a.nparts)
    log(f"configs: {mine}")
    run_ablation(a, configs, mine, f"{OUT}/sens_{tag_of(a)}_ablate_p{a.part}of{a.nparts}.npz", log)


# --------------------------------------------------------------------------------------------- tier 2
RANK_KEEP = {0.25: 32, 0.5: 64, 0.75: 96}  # kept update-norm fraction -> the matching expert-level M


def rank_gram(ad):
    """Per layer G [r, r] = sum_{fc1, fc2} s^2 (B^T B o A A^T) of a shared adapter, so that for a rank mask m_e the
    squared Frobenius norm of s * B diag(m_e) A (fc1 + fc2) is m_e^T G m_e."""
    out = []
    for L in sorted(ad):
        g = 0
        for p in ("fc1", "fc2"):
            B, A, sc = ad[L][p]
            assert B.shape[0] == 1 and A.shape[0] == 1, "rank_gram expects a shared adapter"
            B, A = B[0].double(), A[0].double()
            g = g + sc * sc * (B.T @ B) * (A @ A.T)
        out.append(g.numpy())
    return np.stack(out)


def rank_budget_mask(score, G, keep):
    """Greedy: add (e, k) in descending score until sum_e m_e^T G m_e >= keep * E * 1^T G 1. score [E, r]."""
    E, r = score.shape
    target = keep * E * G.sum()
    m = np.zeros((E, r))
    cur = 0.0
    for idx in np.argsort(-score.ravel(), kind="stable"):
        if cur >= target:
            break
        e, k = divmod(int(idx), r)
        cur += 2 * m[e] @ G[:, k] + G[k, k]
        m[e, k] = 1.0
    return m.astype(np.float32)


def kept_fraction(mask, G):
    """mask [L, E] (expert) or [L, E, r]; returns per-layer kept update-norm fraction."""
    L, E = mask.shape[:2]
    m = mask if mask.ndim == 3 else np.repeat(mask[..., None], G.shape[-1], -1)
    return np.array([np.einsum("ek,kj,ej->", m[l], G[l], m[l]) / (E * G[l].sum()) for l in range(L)])


def rank_scores(t):
    g = load_grpo(t)
    fw = dict(np.load(f"{OUT}/sens_{t}_fisher_wiki.npz"))
    fc = dict(np.load(f"{OUT}/sens_{t}_fisher_code.npz"))
    attr = 0.5 * (g["U1a_rank"] + g["U1b_rank"] + g["U0a_rank"] + g["U0b_rank"])
    Fw = fw["Fwiki_a_rank"] + fw["Fwiki_b_rank"]
    Fc = fc["Fcode_a_rank"] + fc["Fcode_b_rank"]
    cost = Fw / Fw.sum() + Fc / Fc.sum()
    eps = 0.01 * np.median(cost[cost > 0]) if (cost > 0).any() else 1e-12
    rel = spearman(g["U1a_rank"] + g["U0a_rank"], g["U1b_rank"] + g["U0b_rank"])
    return {"rank_attr": attr, "rank_ratio": attr / (cost + eps)}, rel


def build_configs_t2(a):
    t = tag_of(a)
    G = rank_gram(D.load_adapter(a.run, a.step))
    sc, _ = rank_scores(t)
    cfg = {"full": np.ones(G.shape[:1] + (128,), dtype=np.float32)}
    meta = {}
    for fam, S_ in sc.items():
        for keep in RANK_KEEP:
            m = np.stack([rank_budget_mask(S_[l], G[l], keep) for l in range(G.shape[0])])
            name = f"{fam}_K{int(keep * 100)}"
            cfg[name] = m
            kf = kept_fraction(m, G)
            meta[name] = {"kept_norm_mean": float(kf.mean()), "kept_entries": float(m.mean())}
    return cfg, meta, G


def cmd_ablate2(a):
    log = logger(f"ablate2-{a.part}/{a.nparts}")
    configs, meta, _ = build_configs_t2(a)
    log(f"meta: {json.dumps(meta)}")
    mine = _my_slice(configs, a.part, a.nparts)
    log(f"configs: {mine}")
    run_ablation(a, configs, mine, f"{OUT}/sens_{tag_of(a)}_ablate2_p{a.part}of{a.nparts}.npz", log)


def bspace_alignment(t, suffix=""):
    """Gram summaries of per-expert B gradients (fc1 + fc2 concatenated) across split halves, per layer/objective."""
    ga = torch.load(f"{BGRAD_DIR}/{t}_a{suffix}.pt")
    gb = torch.load(f"{BGRAD_DIR}/{t}_b{suffix}.pt")
    out = {}
    for obj in ga:
        out[obj] = {}
        for L in ga[obj]:
            A_ = torch.cat([ga[obj][L][p].flatten(1) for p in ("fc1", "fc2")], 1).double()
            B_ = torch.cat([gb[obj][L][p].flatten(1) for p in ("fc1", "fc2")], 1).double()
            out[obj][int(L)] = gram_block(A_, B_)
    return out


def gram_block(A_, B_):
    """A_, B_ [E, D]: per-expert gradients from halves a and b."""
    K = A_ @ B_.T
    act = (A_.norm(dim=1) > 0) & (B_.norm(dim=1) > 0)
    d = torch.diag(K)
    res = D.gram_summary(K.cpu()) if int(act.sum()) > 2 else {}
    res["self_consistency_frac_pos"] = float((d[act] > 0).double().mean()) if int(act.sum()) else None
    res["n_active"] = int(act.sum())
    # cosine of the halves' summed (shared) gradient: is the aggregate direction itself reproducible?
    sa, sb = A_.sum(0), B_.sum(0)
    res["aggregate_cos_ab"] = float(sa @ sb / (sa.norm() * sb.norm() + 1e-30))
    return res


def dspace_alignment(t):
    g = load_grpo(t)
    out = {}
    for obj, key in (("util", "U1"), ("lp", "LP1")):
        A_, B_ = torch.tensor(g[f"{key}a_rank"]), torch.tensor(g[f"{key}b_rank"])
        out[obj] = {int(L): gram_block(A_[L], B_[L]) for L in range(A_.shape[0])}
    return out


def cmd_report2(a):
    t = tag_of(a)
    configs1, _ = build_configs(load_scores(a))
    configs2, meta2, G = build_configs_t2(a)
    ab = merge_ablations(t)
    ab2 = merge_ablations(t, kind="ablate2")
    for k in ("lp",):
        ab["math"][k].update({c: v for c, v in ab2["math"][k].items() if c not in ab["math"][k]})
    for d in DOMAINS:
        ab["off"][d]["kl"].update({c: v for c, v in ab2["off"][d]["kl"].items() if c not in ab["off"][d]["kl"]})
    t1 = json.load(open(f"{OUT}/sens_{t}_report.json"))["configs"]
    pairs = []
    best = {}
    for keep, M in RANK_KEEP.items():
        load_k = t1[f"load_M{M}"]["K_rel"]["v"]
        cands = [f for f in ("util_norm", "attr", "cost", "ratio", "mass") if t1[f"{f}_M{M}"]["K_rel"]["v"] <= load_k]
        best[M] = max(cands, key=lambda f: t1[f"{f}_M{M}"]["R_s"]["v"]) if cands else "load"
        for fam in ("rank_attr", "rank_ratio"):
            c = f"{fam}_K{int(keep * 100)}"
            pairs += [(c, f"load_M{M}"), (c, f"{best[M]}_M{M}")]
    names = sorted(set([c for c, _ in pairs] + [r for _, r in pairs] + ["full"]))
    res = evaluate(ab, names, n_boot=a.n_boot, pairs=pairs)
    _, rel = rank_scores(t)
    ver = {}
    for fam in ("rank_attr", "rank_ratio"):
        wins = []
        for keep, M in RANK_KEEP.items():
            c = f"{fam}_K{int(keep * 100)}"
            w = [_win(res[c].get(f"vs_{ref}")) for ref in (f"load_M{M}", f"{best[M]}_M{M}")]
            wins.append(all(w))
        ver[fam] = {"wins_at_K25_50_75": wins, "beats_expert_level": sum(wins) >= 2 and rel >= 0.3,
                    "split_half_spearman_rank_attr": rel}
    align = {"bspace": bspace_alignment(t), "dspace": dspace_alignment(t)}
    rep = {"tag": t, "verdict": ver, "best_expert_family_per_M": best, "meta": meta2, "configs": res, "alignment": align}
    json.dump(rep, open(f"{OUT}/sens_{t}_report2.json", "w"), indent=1)
    fmt = lambda x: f"{x['v']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]"
    lines = [f"# Sensitivity probe Tier 2: {t}", "", f"Rank-attribution split-half Spearman: {rel:.3f}",
             f"Best expert-level family per M (K_rel <= load): {best}", "",
             "| config | kept norm | R_s | K_rel | ΔR_s vs load | ΔK_rel vs load | ΔR_s vs best | ΔK_rel vs best |", "|---|---|---|---|---|---|---|---|"]
    for keep, M in RANK_KEEP.items():
        for fam in ("rank_attr", "rank_ratio"):
            c = f"{fam}_K{int(keep * 100)}"
            r = res[c]
            vl, vb = r[f"vs_load_M{M}"], r[f"vs_{best[M]}_M{M}"]
            lines.append(f"| {c} | {meta2[c]['kept_norm_mean']:.3f} | {fmt(r['R_s'])} | {fmt(r['K_rel'])} | {fmt(vl['R_s'])} | "
                         f"{fmt(vl['K_rel'])} | {fmt(vb['R_s'])} | {fmt(vb['K_rel'])} |")
    lines += ["", "## Alignment (split halves; B-space = per-expert dL/dB at probe layers, d-space = rank-gate gradients)", "",
              "| space | objective | layer | self-consistency (frac experts <G_a,G_b> > 0) | n active | share_ratio | cos median | cos p10/p90 | frac neg | aggregate cos(a,b) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for space in ("bspace", "dspace"):
        for obj, per in align[space].items():
            Ls = sorted(per) if space == "bspace" else [l for l in PROBE_LAYERS if l in per]
            for L in Ls:
                x = per[L]
                lines.append(f"| {space} | {obj} | {L} | {x['self_consistency_frac_pos']:.2f} | {x['n_active']} | "
                             f"{x.get('share_ratio', float('nan')):.2f} | {x.get('cos_median', float('nan')):.3f} | "
                             f"{x.get('cos_p10', float('nan')):.3f}/{x.get('cos_p90', float('nan')):.3f} | "
                             f"{x.get('cos_frac_neg', float('nan')):.2f} | {x['aggregate_cos_ab']:.3f} |")
    lines += ["", "## Pre-registered verdict (Tier 2)", "```", json.dumps(ver, indent=1), "```"]
    open(f"{OUT}/sens_{t}_report2.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def merge_ablations(tag, kind="ablate"):
    files = sorted(glob.glob(f"{OUT}/sens_{tag}_{kind}_p*of*.npz"))
    assert files, "no ablation parts"
    mth = {"lp": {}}
    off = {d: {"kl": {}} for d in DOMAINS}
    for f in files:
        z = dict(np.load(f))
        mth["adv"], mth["ntok"] = z["math_adv"], z["math_ntok"]
        for k, v in z.items():
            if k.startswith("math_lp|"):
                mth["lp"][k.split("|")[1]] = v
            for d in DOMAINS:
                if k == f"{d}_tok":
                    off[d]["tok"] = v
                elif k.startswith(f"{d}_kl|"):
                    off[d]["kl"][k.split("|")[1]] = v
    return {"math": mth, "off": off}


def reliability(sc):
    """Pooled split-half Spearman (a vs b) of each score family that is estimated from data."""
    na = sc.get("counta"); nb = sc.get("countb")
    r = {"attr": spearman(sc["U1a"] + sc["U0a"], sc["U1b"] + sc["U0b"]),
         "cost": spearman(sc["Fwiki_a"] / sc["Fwiki_a"].sum() + sc["Fcode_a"] / sc["Fcode_a"].sum(),
                          sc["Fwiki_b"] / sc["Fwiki_b"].sum() + sc["Fcode_b"] / sc["Fcode_b"].sum())}
    if na is not None:
        r["util_norm"] = spearman(sc["U1a"] / np.maximum(na, 1), sc["U1b"] / np.maximum(nb, 1))
    r["ratio"] = min(r["attr"], r["cost"])  # a ratio is no more reliable than its least reliable part
    return r


def cmd_report(a):
    t = tag_of(a)
    sc = load_scores(a)
    g = load_grpo(t)
    sc["counta"], sc["countb"] = g["counta"], g["countb"]
    configs, meta = build_configs(sc)
    ab = merge_ablations(t)
    missing = [c for c in configs if c not in ab["math"]["lp"]]
    assert not missing, f"configs missing from ablation parts: {missing}"
    res = evaluate(ab, configs, n_boot=a.n_boot)
    rel = reliability(sc)
    fs = family_scores(sc)
    with_load = {f: float(np.nanmedian([spearman(fs[f][L], sc["load"][L]) for L in range(sc["load"].shape[0])]))
                 for f in ("util_norm", "attr", "cost", "ratio")}
    full_abs = {d: off_metrics(ab["off"][d]["kl"], ab["off"][d]["tok"], "full") for d in DOMAINS}
    pred = {d: float((sc[f"F{d}_a"] + sc[f"F{d}_b"]).sum() / (2 * sc[f"T{d}"])) for d in DOMAINS}
    rep = {"tag": t, "verdict": verdict(res, rel), "split_half_spearman": rel, "median_layer_spearman_with_load": with_load,
           "full_adapter_kl": full_abs, "fisher_predicted_full_kl": pred, "mass_meta": meta, "configs": res,
           "n_eval_math": int(len(ab["math"]["adv"])), "n_eval_off": {d: int(len(ab["off"][d]["tok"])) for d in DOMAINS}}
    json.dump(rep, open(f"{OUT}/sens_{t}_report.json", "w"), indent=1)
    lines = [f"# Sensitivity probe report: {t}", "",
             f"Split-half Spearman: {json.dumps({k: round(v, 3) for k, v in rel.items()})}",
             f"Median per-layer Spearman with load: {json.dumps({k: round(v, 3) for k, v in with_load.items()})}",
             f"Full-adapter KL measured {json.dumps({k: round(v, 5) for k, v in full_abs.items()})} vs Fisher-diagonal "
             f"prediction {json.dumps({k: round(v, 5) for k, v in pred.items()})}", "",
             "| config | R_s (surrogate retention) | R_nll | K_rel | wiki KL | code KL | ΔR_s vs load | ΔK_rel vs load |",
             "|---|---|---|---|---|---|---|---|"]
    fmt = lambda x: f"{x['v']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]"
    for M in BUDGETS:
        for fam in FAMILIES:
            c = f"{fam}_M{M}"
            r = res[c]
            vs = r.get("vs_load")
            lines.append(f"| {c} | {fmt(r['R_s'])} | {fmt(r['R_nll'])} | {fmt(r['K_rel'])} | {r['K_abs']['wiki']:.5f} | "
                         f"{r['K_abs']['code']:.5f} | {fmt(vs['R_s']) if vs else '—'} | {fmt(vs['K_rel']) if vs else '—'} |")
    lines += ["", "## Pre-registered verdict", "```", json.dumps(rep["verdict"], indent=1), "```"]
    open(f"{OUT}/sens_{t}_report.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


# --------------------------------------------------------------------------------------------- tier 1b (exploratory)
T1B_H1_PAIRS = [(f"load64_costx{k}", f"load64_randx{k}") for k in (4, 8, 16)]
T1B_H2_PAIRS = [("costx4", "load_M96"), ("costx8", "load_M96"), ("load64_costx8", "load_M64"), ("load64_costx16", "load_M64")]
T1B_MARGIN = 0.03


def build_configs_1b(sc, seed=1):
    """Tier-1b gates (spec addendum): Fisher-cost exclusion, size-matched random controls, single-domain cost, load refs."""
    fs = family_scores(sc)
    cost = fs["_cost"]
    L, E = cost.shape
    Fw, Fc = sc["Fwiki_a"] + sc["Fwiki_b"], sc["Fcode_a"] + sc["Fcode_b"]
    rng = np.random.default_rng(seed)
    load64 = topm_mask(sc["load"], 64).astype(bool)
    cfg = {"full": np.ones((L, E), dtype=np.float32)}
    for k in (2, 4, 8, 16):
        cfg[f"costx{k}"] = topm_mask(-cost, E - k)
    for k in (4, 8, 16):
        c = load64 & ~topm_mask(cost, k).astype(bool)
        r = load64.copy()
        for l in range(L):
            n = int(load64[l].sum() - c[l].sum())
            r[l, rng.choice(np.flatnonzero(load64[l]), n, replace=False)] = False
        cfg[f"load64_costx{k}"], cfg[f"load64_randx{k}"] = c.astype(np.float32), r.astype(np.float32)
    cfg["randx16"] = topm_mask(rng.random((L, E)), E - 16)
    cfg["costwikix16"] = topm_mask(-Fw, E - 16)
    cfg["costcodex16"] = topm_mask(-Fc, E - 16)
    for M in (32, 64, 96):
        cfg[f"load_M{M}"] = topm_mask(sc["load"], M)
    return cfg


def _t1b_pass(v):
    return bool(v["K_rel"]["hi"] < 0 and v["R_nll"]["lo"] > -T1B_MARGIN)


def verdict_1b(res):
    h1 = [_t1b_pass(res[c][f"vs_{r}"]) for c, r in T1B_H1_PAIRS]
    h2 = [_t1b_pass(res[c][f"vs_{r}"]) for c, r in T1B_H2_PAIRS]
    w, c = res["costwikix16"], res["costcodex16"]
    h3 = bool(w["K_code_rel"]["v"] <= 1.5 * c["K_code_rel"]["v"] and c["K_wiki_rel"]["v"] <= 1.5 * w["K_wiki_rel"]["v"])
    H1, H2 = sum(h1) >= 2, sum(h2) >= 2
    out = ("H1 and H2: Fisher-excluded gate earns an online pilot (propose, do not launch)" if H1 and H2 else
           "H1 only: Fisher finds drift experts, tradeoff not better than load" if H1 else
           "H2 without H1: better tradeoff but not beyond the size-matched control (check)" if H2 else
           "Neither: the cost advantage is just removing experts")
    return {"H1": {"pairs": T1B_H1_PAIRS, "pass": h1, "holds": H1}, "H2": {"pairs": T1B_H2_PAIRS, "pass": h2, "holds": H2},
            "H3": {"holds": h3}, "outcome": out}


def cmd_ablate1b(a):
    log = logger(f"ablate1b-{a.part}/{a.nparts}")
    configs = build_configs_1b(load_scores(a))
    mine = _my_slice(configs, a.part, a.nparts)
    log(f"configs: {mine}")
    run_ablation(a, configs, mine, f"{OUT}/sens_{tag_of(a)}_ablate1b_p{a.part}of{a.nparts}.npz", log)


def cmd_report1b(a):
    t = tag_of(a)
    configs = build_configs_1b(load_scores(a))
    ab = merge_ablations(t, kind="ablate1b")
    missing = [c for c in configs if c not in ab["math"]["lp"]]
    assert not missing, f"configs missing from ablation parts: {missing}"
    res = evaluate(ab, configs, n_boot=a.n_boot, pairs=T1B_H1_PAIRS + T1B_H2_PAIRS)
    v = verdict_1b(res)
    json.dump({"tag": t, "verdict": v, "configs": res}, open(f"{OUT}/sens_{t}_report1b.json", "w"), indent=1)
    fmt = lambda x: f"{x['v']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]"
    lines = [f"# Tier 1b (exploratory, pre-registered addendum): {t}", "",
             "| config | R_nll | K_rel | K_wiki_rel | K_code_rel | R_s |", "|---|---|---|---|---|---|"]
    for c in sorted(res):
        r = res[c]
        lines.append(f"| {c} | {fmt(r['R_nll'])} | {fmt(r['K_rel'])} | {r['K_wiki_rel']['v']:.3f} | {r['K_code_rel']['v']:.3f} | {fmt(r['R_s'])} |")
    lines += ["", "| pair | ΔR_nll | ΔK_rel | pass |", "|---|---|---|---|"]
    for (c, ref), ok in zip(T1B_H1_PAIRS + T1B_H2_PAIRS, v["H1"]["pass"] + v["H2"]["pass"]):
        d = res[c][f"vs_{ref}"]
        lines.append(f"| {c} vs {ref} | {fmt(d['R_nll'])} | {fmt(d['K_rel'])} | {ok} |")
    lines += ["", "## Verdict", "```", json.dumps(v, indent=1), "```"]
    open(f"{OUT}/sens_{t}_report1b.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("score-grpo", "score-fisher", "ablate", "report", "ablate2", "report2", "ablate1b", "report1b"):
        p = sp.add_parser(name)
        p.add_argument("--run", default="e4_shared_r48_a90_s42"); p.add_argument("--step", type=int, default=30)
        p.add_argument("--load_run", default=None); p.add_argument("--max_len", type=int, default=2048)
        p.add_argument("--bs", type=int, default=4)
        p.add_argument("--devices", default="cuda:0", type=lambda s: s.split(","))
        p.add_argument("--limit", type=int, default=0, help="smoke test: first N items per half")
        p.add_argument("--suffix", default="", help="output file suffix (e.g. _smoke)")
        if name == "score-fisher":
            p.add_argument("--domain", default="wiki,code")
            p.add_argument("--random_probe", type=int, default=-1,
                           help="seed >= 0: replace the adapter with a random-direction probe of the same norms (zero-shot mask)")
        if name == "score-grpo":
            p.add_argument("--half", default="a,b")
        if name in ("ablate", "ablate2", "ablate1b"):
            p.add_argument("--part", type=int, default=0); p.add_argument("--nparts", type=int, default=1)
        if name in ("report", "report2", "report1b"):
            p.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    {"score-grpo": cmd_score_grpo, "score-fisher": cmd_score_fisher, "ablate": cmd_ablate, "report": cmd_report,
     "ablate2": cmd_ablate2, "report2": cmd_report2,
     "ablate1b": cmd_ablate1b, "report1b": cmd_report1b}[a.cmd](a)


if __name__ == "__main__":
    main()
