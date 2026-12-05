"""Cross-model sink-concentration screen (data-free, CPU-friendly). Every token id in a seeded random subset is fed to the
BASE model as a one-token sequence (position 0). Per layer we record, at token 0:
  - for every routed expert e: routed_frac (share of ids sent to e) and the median over those ids of max_j |y_j|,
    y = expert e's output before the routing weight (same quantity as sink_subspace.sweep_all);
  - the shared-expert output peak (DeepSeek-style models) and the dense-MLP output peak (non-MoE layers);
  - the residual-stream peak max_j |h_j| after the layer (massive activations).
Then applies the pre-registered detection rule from sink_subspace.detect and writes one JSON per model.

  python scripts/sink_screen.py --model deepseek-ai/DeepSeek-V2-Lite --out results/gates/sink_screen/dsv2lite.json
"""
import argparse, json, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sink_subspace import detect


@torch.no_grad()
def screen(model, token_ids, batch):
    layers = model.model.layers
    n_layers = len(layers)
    moe = [hasattr(layer.mlp, "experts") for layer in layers]
    n_exp = next(layer.mlp.experts.num_experts for layer, m in zip(layers, moe) if m)
    counts = np.zeros((n_layers, n_exp))
    peaks = [[[] for _ in range(n_exp)] for _ in range(n_layers)]
    shared, dense, resid = ([[] for _ in range(n_layers)] for _ in range(3))
    hooks = []

    def expert_pre(L):
        def pre(mod, args):
            hs, top_idx = args[0], args[1]
            for e in top_idx.unique().tolist():
                tok = (top_idx == e).any(-1).nonzero().squeeze(-1)
                x = hs[tok].float()
                g, u = (x @ mod.gate_up_proj[e].float().T).chunk(2, dim=-1)
                y = (mod.act_fn(g) * u) @ mod.down_proj[e].float().T
                counts[L, e] += len(tok)
                peaks[L][e].append(y.abs().amax(-1))
        return pre

    def out_peak(store, L):
        def post(mod, args, out):
            o = out[0] if isinstance(out, tuple) else out
            store[L].append(o.float().abs().reshape(-1, o.shape[-1]).amax(-1))
        return post

    for L, layer in enumerate(layers):
        if moe[L]:
            hooks.append(layer.mlp.experts.register_forward_pre_hook(expert_pre(L)))
            if getattr(layer.mlp, "shared_experts", None) is not None:
                hooks.append(layer.mlp.shared_experts.register_forward_hook(out_peak(shared, L)))
        else:
            hooks.append(layer.mlp.register_forward_hook(out_peak(dense, L)))
        hooks.append(layer.register_forward_hook(out_peak(resid, L)))
    try:
        for i in range(0, len(token_ids), batch):
            ids = torch.tensor(token_ids[i:i + batch], dtype=torch.long)
            model.model(input_ids=ids[:, None], use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    amax = np.full((n_layers, n_exp), np.nan)
    for L in range(n_layers):
        for e in range(n_exp):
            if peaks[L][e]:
                amax[L, e] = float(torch.cat(peaks[L][e]).median())
    med = lambda xs: float(torch.cat(xs).median()) if xs else None
    return {"routed_frac": counts / len(token_ids), "amax": amax, "moe": moe,
            "shared_peak": [med(s) for s in shared], "dense_peak": [med(d) for d in dense],
            "resid_peak": [med(r) for r in resid]}


def summarize(rec, max_layer_frac):
    rf, am = rec["routed_frac"], rec["amax"]
    n_layers = rf.shape[0]
    early = np.arange(n_layers) < max_layer_frac * n_layers
    finite = np.isfinite(am)
    per_layer = []
    for L in range(n_layers):
        if not rec["moe"][L]:
            per_layer.append({"layer": L, "moe": False, "dense_peak": rec["dense_peak"][L], "resid_peak": rec["resid_peak"][L]})
            continue
        row = np.where(finite[L], am[L], -np.inf)
        order = np.argsort(-row)
        top, second = row[order[0]], row[order[1]]
        per_layer.append({"layer": L, "moe": True, "top_expert": int(order[0]), "top_peak": float(top),
                          "top_routed_frac": float(rf[L, order[0]]), "ratio_to_runner_up": float(top / max(second, 1e-9)),
                          "median_peak": float(np.median(am[L][finite[L]])), "shared_peak": rec["shared_peak"][L],
                          "resid_peak": rec["resid_peak"][L]})
    sink = (rf >= 0.5) & finite & early[:, None]
    all_med = float(np.nanmedian(am[early]))
    top_sink = float(am[sink].max()) if sink.any() else None
    return {"per_layer": per_layer, "median_expert_peak_early": all_med,
            "top_sink_peak": top_sink, "concentration": (top_sink / all_med) if top_sink else None,
            "n_token0_experts_early": int(sink.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_ids", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--max_layer_frac", type=float, default=0.75)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": "cpu"}).eval()
    tok = AutoTokenizer.from_pretrained(a.model)
    ids = sorted(np.random.default_rng(0).choice(len(tok), min(a.n_ids, len(tok)), replace=False).tolist())
    rec = screen(model, ids, a.batch)
    detected = detect(rec, 0.5, 0.1, a.max_layer_frac)
    summ = summarize(rec, a.max_layer_frac)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"model": a.model, "n_ids": len(ids), "detected": [list(k) for k in detected], **summ,
               "seconds": round(time.time() - t0)}, open(a.out, "w"), indent=1)
    print(f"[screen] {a.model}: detected={detected} concentration={summ['concentration']} "
          f"top_sink_peak={summ['top_sink_peak']} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
