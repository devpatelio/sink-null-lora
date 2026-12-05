"""Sink-Null subspace fit (spec: sensitivity-probe.md, "Sink-Null projection"). Data-free: every token id is fed to the
BASE model as a one-token sequence (at position 0 a causal model's state depends only on the token id), and for each
super expert (L, e) we record the token-0 inputs the router sends to e:
  fc1 input x1 = hidden state entering the experts [H];  fc2 input x2 = act(gate) * up of expert e [I].
U_k = top-k right singular vectors of the uncentered input matrix (fp32), per (expert, fc). If fewer than MIN_ROUTED ids
route to e, all ids are used (logged). Writes gate npz files (phi = 1 everywhere + proj_*; read by
offline_lora_diag.load_sinkproj and the SkyRL export patch) for each k, the matching random-subspace controls, and a
JSON of diagnostics (routed counts, spectra, captured energy, coverage of the real MMLU / DAPO first tokens).

Run inside skyrl-lora (training venv), 1 GPU:
  uv run --no-sync --extra megatron python -u scripts/sink_subspace.py --ks 1,4,16 --devices cuda:0
"""
import argparse, json, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MIN_ROUTED = 32
GATE_SE3 = "/home/dev_patel/lora_research/results/gates/superexperts3.npz"
OUT_DIR = "/home/dev_patel/lora_research/results/gates/sinknull"


class _Stop(Exception):
    pass


@torch.no_grad()
def token0_inputs(model, keys, token_ids, batch=4096):
    """{(L, e): {"token_ids", "x1", "x2" (routed ids only), "x1_all", "x2_all", "n_routed"}} as fp32 numpy arrays."""
    keys = sorted(keys)
    layers = sorted({L for L, _ in keys})
    acc = {k: {"ids": [], "x1": [], "x2": [], "x1_all": [], "x2_all": [], "routed": []} for k in keys}
    cur = {}
    hooks = []

    def make(L):
        def pre(mod, args):
            hs, top_idx = args[0], args[1]
            for (l, e) in keys:
                if l != L:
                    continue
                x1 = hs.float()
                gu = x1 @ mod.gate_up_proj[e].float().T
                g, u = gu.chunk(2, dim=-1)
                x2 = mod.act_fn(g) * u
                routed = (top_idx == e).any(-1)
                a = acc[(l, e)]
                a["x1_all"].append(x1.cpu()); a["x2_all"].append(x2.cpu()); a["routed"].append(routed.cpu())
                a["ids"].append(cur["ids"])
            if L == layers[-1]:
                raise _Stop
        return pre

    for L in layers:
        hooks.append(model.model.layers[L].mlp.experts.register_forward_pre_hook(make(L)))
    dev = next(model.parameters()).device
    try:
        for i in range(0, len(token_ids), batch):
            ids = torch.tensor(token_ids[i:i + batch], dtype=torch.long)
            cur["ids"] = ids
            try:
                model.model(input_ids=ids[:, None].to(dev), use_cache=False)
            except _Stop:
                pass
    finally:
        for h in hooks:
            h.remove()
    out = {}
    for k, a in acc.items():
        ids = torch.cat(a["ids"]).numpy()
        r = torch.cat(a["routed"]).numpy()
        x1a, x2a = torch.cat(a["x1_all"]).numpy(), torch.cat(a["x2_all"]).numpy()
        out[k] = {"token_ids": ids[r], "x1": x1a[r], "x2": x2a[r], "x1_all": x1a, "x2_all": x2a,
                  "all_ids": ids, "n_routed": int(r.sum())}
    return out


@torch.no_grad()
def sweep_all(model, token_ids, batch=4096):
    """Token-0 sweep over every layer: routed_frac [L, E] = share of token ids the router sends to (L, e) at position 0;
    amax [L, E] = median over those ids of max_j |y_j|, y = expert e's output (before the routing weight); NaN if none."""
    layers = model.model.layers
    n_layers, n_exp = len(layers), layers[0].mlp.experts.num_experts
    counts = np.zeros((n_layers, n_exp))
    peaks = [[[] for _ in range(n_exp)] for _ in range(n_layers)]
    hooks = []

    def make(L):
        def pre(mod, args):
            hs, top_idx = args[0], args[1]
            for e in top_idx.unique().tolist():
                tok = (top_idx == e).any(-1).nonzero().squeeze(-1)
                x = hs[tok].float()
                g, u = (x @ mod.gate_up_proj[e].float().T).chunk(2, dim=-1)
                y = (mod.act_fn(g) * u) @ mod.down_proj[e].float().T
                counts[L, e] += len(tok)
                peaks[L][e].append(y.abs().amax(-1).cpu())
        return pre

    for L, layer in enumerate(layers):
        hooks.append(layer.mlp.experts.register_forward_pre_hook(make(L)))
    dev = next(model.parameters()).device
    try:
        for i in range(0, len(token_ids), batch):
            ids = torch.tensor(token_ids[i:i + batch], dtype=torch.long)
            model.model(input_ids=ids[:, None].to(dev), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    amax = np.full((n_layers, n_exp), np.nan)
    for L in range(n_layers):
        for e in range(n_exp):
            if peaks[L][e]:
                amax[L, e] = float(torch.cat(peaks[L][e]).median())
    return {"routed_frac": counts / len(token_ids), "amax": amax}


def detect(rec, min_route=0.5, rel=0.1, max_layer_frac=None):
    """Sink experts (pre-registered rule): routed at position 0 for >= min_route of token ids, AND median token-0 peak
    output >= rel * the largest such peak among those experts. max_layer_frac (amendment 05:07, the Super Experts
    paper's cutoff): only layers L < max_layer_frac * n_layers are candidates. Sorted (layer, expert) list."""
    rf, am = rec["routed_frac"], rec["amax"]
    cand = (rf >= min_route) & np.isfinite(am)
    if max_layer_frac is not None:
        cand &= (np.arange(rf.shape[0]) < max_layer_frac * rf.shape[0])[:, None]
    if not cand.any():
        return []
    top = am[cand].max()
    return [tuple(map(int, x)) for x in np.argwhere(cand & (am >= rel * top))]


def top_subspace(X, k):
    """Top-k right singular vectors of X [n, d] (uncentered), as orthonormal columns [d, k] (fp32)."""
    X = torch.as_tensor(np.asarray(X), dtype=torch.float64)
    _, _, Vh = torch.linalg.svd(X, full_matrices=False)
    return Vh[:k].T.contiguous().float().numpy()


def spectrum(X, n=32):
    s = torch.linalg.svdvals(torch.as_tensor(np.asarray(X), dtype=torch.float64)).numpy()
    return (s[:n] ** 2 / (s ** 2).sum()).tolist()


def captured(U, X):
    """Fraction of ||X||_F^2 inside span(U)."""
    X = np.asarray(X, dtype=np.float64)
    return float(((X @ U) ** 2).sum() / (X ** 2).sum())


def random_like(U, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for key in sorted(U):
        out[key] = {}
        for fc in ("fc1", "fc2"):
            d, k = U[key][fc].shape
            q, _ = np.linalg.qr(rng.standard_normal((d, k)))
            out[key][fc] = q[:, :k].astype(np.float32)
    return out


def write_gate(path, U, n_layers, n_experts, meta=None):
    keys = sorted(U)
    np.savez(path, phi=np.ones((n_layers, n_experts), np.float32), proj_index=np.array(keys, np.int64),
             proj_fc1=np.stack([U[k]["fc1"] for k in keys]).astype(np.float32),
             proj_fc2=np.stack([U[k]["fc2"] for k in keys]).astype(np.float32),
             meta=np.array(json.dumps(meta or {})))


def first_token_ids(tok):
    """The real first token of the evaluated prompts: MMLU (lm-eval description line) and DAPO held-out prompts."""
    import offline_lora_diag as D
    mmlu = tok("The following are multiple choice questions (with answers) about abstract algebra.\n\n",
               add_special_tokens=True)["input_ids"][0]
    rows = D.read_dump("e3_shared_r768_a256_s42", 30)
    dapo = sorted({tok(r["prompt"], add_special_tokens=True)["input_ids"][0] for r in rows})
    return {"mmlu": [int(mmlu)], "dapo": [int(t) for t in dapo]}


OLMOE_FIRST = {"mmlu": "The following is a multiple choice question about abstract algebra.",
               "gsm8k": "Question: Janet has 3 apples.\nAnswer:"}


def load_any(name, device, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map={"": device})
    model.eval().requires_grad_(False)
    return model, AutoTokenizer.from_pretrained(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", default=GATE_SE3, help="experts = positions where phi == 0 (ignored with --detect)")
    ap.add_argument("--detect", action="store_true", help="find sink experts with the pre-registered rule instead")
    ap.add_argument("--model", default=None, help="HF model id (default: Qwen3-30B-A3B-Base via offline_lora_diag)")
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--n_ids", type=int, default=0, help="detection sweep on a seeded random subset of ids (0 = all)")
    ap.add_argument("--min_route", type=float, default=0.5); ap.add_argument("--rel", type=float, default=0.1)
    ap.add_argument("--max_layer_frac", type=float, default=0.75, help="amendment 05:07 (Super Experts paper cutoff)")
    ap.add_argument("--ks", default="1,4,16")
    ap.add_argument("--devices", default="cuda:0")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--out_dir", default=OUT_DIR)
    a = ap.parse_args()
    import offline_lora_diag as D
    ks = [int(k) for k in a.ks.split(",")]
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()
    if a.model:
        model, tok = load_any(a.model, a.device, getattr(torch, a.dtype))
    else:
        model, tok, _ = D.load_model(a.devices.split(","))
    ids = list(range(len(tok)))
    n_layers, n_experts = len(model.model.layers), model.model.layers[0].mlp.experts.num_experts
    if a.detect:
        sub = ids if not a.n_ids else sorted(np.random.default_rng(0).choice(ids, a.n_ids, replace=False).tolist())
        rec = sweep_all(model, sub, a.batch)
        keys = detect(rec, a.min_route, a.rel, a.max_layer_frac)
        rf, am = rec["routed_frac"], rec["amax"]
        cand = np.argwhere(rf >= a.min_route)
        ranked = sorted(((float(am[L, e]), int(L), int(e), float(rf[L, e])) for L, e in cand), reverse=True)
        json.dump({"model": a.model or D.MODEL, "n_ids": len(sub), "rule": {"min_route": a.min_route, "rel": a.rel, "max_layer_frac": a.max_layer_frac},
                   "detected": [list(k) for k in keys], "n_token0_experts": len(cand),
                   "top_token0_experts": [{"amax": x, "layer": L, "expert": e, "routed_frac": r} for x, L, e, r in ranked[:30]]},
                  open(f"{a.out_dir}/detect.json", "w"), indent=1)
        phi0 = np.ones((n_layers, n_experts), np.float32)
        for L, e in keys:
            phi0[L, e] = 0.0
        np.savez(f"{a.out_dir}/mask.npz", phi=phi0)
        print(f"[detect] {len(cand)} token-0 experts; detected {keys}; top: {ranked[:6]} ({time.time() - t0:.0f}s)", flush=True)
        src = "detect"
    else:
        from make_moe_lora_gate import load_gate
        keys = [tuple(map(int, x)) for x in np.argwhere(load_gate(a.gate) == 0)]
        src = a.gate
    if not keys:
        print("[fit] no experts; nothing to fit", flush=True)
        return
    print(f"[fit] experts={keys} token ids={len(ids)} load {time.time() - t0:.0f}s", flush=True)
    rec = token0_inputs(model, keys, ids, a.batch)
    if a.model and "olmoe" in a.model.lower():
        first = {k: [tok(t, add_special_tokens=False)["input_ids"][0]] for k, t in OLMOE_FIRST.items()}
    elif a.model:
        first = {}
    else:
        first = first_token_ids(tok)
    diag = {"experts": [list(k) for k in keys], "n_token_ids": len(ids), "first_tokens": first, "per_expert": {}}
    Ufull = {}
    for key in keys:
        r = rec[key]
        fallback = r["n_routed"] < MIN_ROUTED
        X1, X2 = (r["x1_all"], r["x2_all"]) if fallback else (r["x1"], r["x2"])
        Ufull[key] = {"fc1": top_subspace(X1, max(ks)), "fc2": top_subspace(X2, max(ks))}
        pos = {t: i for i, t in enumerate(r["all_ids"].tolist())}
        d = {"n_routed": r["n_routed"], "fallback_all_ids": fallback,
             "spectrum_fc1": spectrum(X1), "spectrum_fc2": spectrum(X2), "k": {}}
        for k in ks:
            U1, U2 = Ufull[key]["fc1"][:, :k], Ufull[key]["fc2"][:, :k]
            cov = {}
            for name, tids in first.items():
                rows = [pos[t] for t in tids]
                cov[name] = {"fc1": captured(U1, r["x1_all"][rows]), "fc2": captured(U2, r["x2_all"][rows]),
                             "routed_frac": float(np.isin(tids, r["token_ids"]).mean())}
            d["k"][k] = {"captured_fc1": captured(U1, X1), "captured_fc2": captured(U2, X2), "coverage": cov}
        diag["per_expert"][f"{key[0]},{key[1]}"] = d
        print(f"[fit] {key}: routed {r['n_routed']}/{len(ids)} fallback={fallback} "
              + " ".join(f"k{k}: cap {d['k'][k]['captured_fc1']:.3f}/{d['k'][k]['captured_fc2']:.3f} cov "
                         + ",".join(f"{n}={c['fc1']:.2f}/{c['fc2']:.2f}" for n, c in d['k'][k]['coverage'].items())
                         for k in ks), flush=True)
    for k in ks:
        U = {key: {fc: Ufull[key][fc][:, :k].copy() for fc in ("fc1", "fc2")} for key in keys}
        write_gate(f"{a.out_dir}/sinknull_k{k}.npz", U, n_layers, n_experts, {"k": k, "kind": "sinknull", "src": src})
        write_gate(f"{a.out_dir}/random_k{k}.npz", random_like(U, seed=0), n_layers, n_experts,
                   {"k": k, "kind": "random", "seed": 0, "src": src})
    json.dump(diag, open(f"{a.out_dir}/fit_diagnostics.json", "w"), indent=1)
    print(f"[fit] wrote {a.out_dir} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
