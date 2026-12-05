"""GPU Fisher + activation/routing profiler for SG-LoRA (Qwen3-30B-A3B and OLMoE-1B-7B).

Uses the pre-registered disjoint WikiText-103 calibration splits A = X[:64], B = X[64:128]
(leaving X[128:256] strictly held out for KL eval) to build SkyRL/lmeval-compatible `.npz` gates
(`phi`: float32 [L, E]) plus matched-sparsity controls and reliability/curvature diagnostics.

Example (Qwen3-30B-A3B, 2 H100s, ~2 min):
  CUDA_VISIBLE_DEVICES=0,1 uv run --no-sync --extra megatron python -u scripts/sg_lora_gpu_profile.py \
    --model Qwen/Qwen3-30B-A3B-Base --devices cuda:0,cuda:1 --rank 48 \
    --adapter_run e3_shared_r768_a256_s42 --adapter_step 30 \
    --out results/gates/sg_qwen_gpu

Example (OLMoE-1B-7B, 1 H100, ~30 s):
  CUDA_VISIBLE_DEVICES=0 uv run --no-sync --extra megatron python -u scripts/sg_lora_gpu_profile.py \
    --model allenai/OLMoE-1B-7B-0125-Instruct --devices cuda:0 --rank 8 \
    --out results/gates/sg_olmoe_gpu
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offline_lora_diag as D  # noqa: E402
import sensitivity_probe as S  # noqa: E402
from sg_lora import gates  # noqa: E402
from sg_lora_profile import unit_probe  # noqa: E402


def score_multidevice(model, experts, adapter, seqs, seed: int = 42):
    """Multi-GPU-safe score gradient estimator: samples from base at phi=0 on logits.device."""
    in_dev = D.first_device(model)
    gen = None
    rows = []
    for i, ids in enumerate(seqs):
        phis = S.phi_leaves(experts, 0.0)
        S.set_state(experts, lora=adapter, phi_t=phis)
        logits = model(ids[None].to(in_dev), use_cache=False).logits[:, :-1].float()
        if gen is None:
            gen = torch.Generator(device=logits.device).manual_seed(seed)
        with torch.no_grad():
            sample = torch.multinomial(logits[0].softmax(-1), 1, generator=gen).T
        rows.append(
            S._stack(torch.autograd.grad(S.token_logprobs(logits, sample).sum(), phis))
        )
        if (i + 1) % 16 == 0 or (i + 1) == len(seqs):
            print(f"[sg_profile]   scored {i + 1}/{len(seqs)} seqs", flush=True)
    S.set_state(experts)
    return np.stack(rows)


def top_mask(scores: np.ndarray, k: int) -> np.ndarray:
    mask = np.ones(scores.shape, dtype=np.float32)
    if k > 0:
        mask.flat[np.argsort(-scores, axis=None, kind="stable")[:k]] = 0.0
    return mask


def super_expert_rule(act: np.ndarray, include_frac: float = 0.75, quantile: float = 99.5, times: int = 10) -> np.ndarray:
    """Published Super Experts selection (Su et al. 2025; github ZunhaiSu/Super-Experts-Profilling, eval_utils.py
    _super_experts_analysis + _identify_super_experts): population = layers with index < round(include_frac * L);
    select a > P_quantile(population) AND a > max(population) // times, with a = max |down_proj output| per expert."""
    act = np.asarray(act, dtype=np.float64)
    include = round(act.shape[0] * include_frac)
    pop = act[:include]
    sel = (pop > np.percentile(pop, quantile)) & (pop > np.max(pop) // times)
    mask = np.ones(act.shape, dtype=np.float32)
    mask[:include][sel] = 0.0
    return mask


def agreement(a: np.ndarray, b: np.ndarray, tau: float, strength: float) -> dict:
    ma = gates(a, tau, strength)["hard"] == 0
    mb = gates(b, tau, strength)["hard"] == 0
    inter = int((ma & mb).sum())
    union = int((ma | mb).sum())
    sp = [spearmanr(x, y).statistic for x, y in zip(a, b)]
    sp = [float(v) for v in sp if np.isfinite(v)]
    return {
        "n_a": int(ma.sum()),
        "n_b": int(mb.sum()),
        "shared": inter,
        "jaccard": float(inter / max(union, 1)),
        "median_layer_spearman": float(np.median(sp)) if sp else float("nan"),
    }


def load_model_and_tokenizer(model_name: str, devices: list[str]):
    tok = AutoTokenizer.from_pretrained(model_name)
    kw = dict(dtype=torch.bfloat16)
    if len(devices) == 1:
        kw["device_map"] = {"": devices[0]}
    else:
        n = len(devices)
        per = 60 / n + 2
        kw["device_map"] = "auto"
        kw["max_memory"] = {int(d.split(":")[1]): f"{per:.0f}GiB" for d in devices}
    model = AutoModelForCausalLM.from_pretrained(model_name, **kw)
    model.eval().requires_grad_(False)
    return model, tok


def load_calibration_halves(model_name: str, tok, length: int, n_per_half: int):
    """Load disjoint calibration halves A (X[:64]) and B (X[64:128]) from WikiText-103."""
    fa, fb, _ = S.off_split(S.DOMAINS["wiki"])
    fa = fa[:n_per_half]
    fb = fb[:n_per_half]
    if model_name == D.MODEL:
        return [x[:length] for x, _ in fa], [x[:length] for x, _ in fb]
    src_tok = AutoTokenizer.from_pretrained(D.MODEL)

    def convert(rows):
        out = []
        for x, _ in rows:
            text = src_tok.decode(x[: max(length * 2, 512)], skip_special_tokens=True)
            ids = torch.tensor(tok.encode(text, add_special_tokens=False)[:length])
            if len(ids) >= 2:
                out.append(ids)
        return out

    return convert(fa), convert(fb)


@torch.no_grad()
def profile_activation_and_routing(model, experts, seqs: list[torch.Tensor]):
    """Record per-expert max |down_proj(y)| and routed token counts on the exact calibration seqs."""
    num_layers = len(experts)
    num_experts = experts[0].num_experts
    activations = np.zeros((num_layers, num_experts), dtype=np.float32)
    counts = np.zeros((num_layers, num_experts), dtype=np.float64)
    dev = D.first_device(model)

    def make_hook(layer_idx: int):
        def hook(ex, args):
            x, indices, _weights = args
            for e in indices.unique().tolist():
                tokens, _ = torch.where(indices == e)
                gate, up = F.linear(x[tokens], ex.gate_up_proj[e]).chunk(2, -1)
                y = F.linear(ex.act_fn(gate) * up, ex.down_proj[e])
                val = float(y.abs().max().item())
                if val > activations[layer_idx, e]:
                    activations[layer_idx, e] = val
                counts[layer_idx, e] += int(len(tokens))

        return hook

    S.set_state(experts)
    handles = [ex.register_forward_pre_hook(make_hook(i)) for i, ex in enumerate(experts)]
    try:
        for ids in seqs:
            model.model(ids[None].to(dev), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return activations, counts


def build_controls(base_hard: np.ndarray, base_soft: np.ndarray, act: np.ndarray, counts: np.ndarray, seed: int = 42):
    k = int((base_hard == 0).sum())
    rng = np.random.default_rng(seed)
    return {
        "activation": super_expert_rule(act),  # published rule (primary activation baseline)
        "activation_topk": top_mask(act, k),  # matched-k global top-k (secondary)
        "routing": top_mask(counts, k),
        "random": np.stack([rng.permutation(row) for row in base_hard]).astype(np.float32),
        "uniform_soft": np.full_like(base_soft, float(base_soft.mean()), dtype=np.float32),
        "permuted_soft": np.stack([rng.permutation(row) for row in base_soft]).astype(np.float32),
        # Post-hoc uniform shrink family (Addendum A H-match baseline)
        "shrink_025": np.full_like(base_soft, 0.25, dtype=np.float32),
        "shrink_050": np.full_like(base_soft, 0.50, dtype=np.float32),
        "shrink_075": np.full_like(base_soft, 0.75, dtype=np.float32),
    }


def save_gate(path: Path, phi: np.ndarray, **meta):
    np.savez(path, phi=phi.astype(np.float32), **meta)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=D.MODEL)
    p.add_argument("--devices", default="cuda:0", type=lambda s: [x for x in s.split(",") if x])
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--length", type=int, default=256)
    p.add_argument("--n_per_half", type=int, default=64, help="sequences per half (max 64 -> 128 total)")
    p.add_argument("--tau", type=float, default=100.0)
    p.add_argument("--strength", type=float, default=0.01)
    p.add_argument("--probe_seed", type=int, default=7)
    p.add_argument("--adapter_run", default=None, help="optional trained Qwen run for post-hoc learned-direction profile")
    p.add_argument("--adapter_step", type=int, default=30)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"[sg_profile] loading {args.model} on {args.devices}", flush=True)
    model, tok = load_model_and_tokenizer(args.model, args.devices)
    experts = S.install(model)
    half_a, half_b = load_calibration_halves(args.model, tok, args.length, args.n_per_half)
    all_seqs = half_a + half_b
    ntok_a = sum(len(x) - 1 for x in half_a)
    ntok_b = sum(len(x) - 1 for x in half_b)
    print(f"[sg_profile] calibration: {len(half_a)}+{len(half_b)} seqs ({ntok_a}+{ntok_b} tokens)", flush=True)

    # 1. Zero-shot random probe Fisher on split A and split B
    probe = unit_probe(experts, args.rank, args.probe_seed)
    g_base_a = score_multidevice(model, experts, probe, half_a, seed=42)
    g_base_b = score_multidevice(model, experts, probe, half_b, seed=43)
    f_base_a = np.square(g_base_a).sum(0) / ntok_a
    f_base_b = np.square(g_base_b).sum(0) / ntok_b
    f_base = (np.square(g_base_a).sum(0) + np.square(g_base_b).sum(0)) / (ntok_a + ntok_b)
    base_gates = gates(f_base, args.tau, args.strength)
    save_gate(args.out / "base_hard.npz", base_gates["hard"], rule="sg_base_hard", tau=args.tau)
    save_gate(args.out / "base_soft.npz", base_gates["soft"], rule="sg_base_soft", strength=args.strength)
    t1000 = gates(f_base, 1000.0, args.strength)["hard"]  # pre-registered secondary threshold (Addendum A)
    save_gate(args.out / "base_hard_t1000.npz", t1000, rule="sg_base_hard", tau=1000.0)
    np.savez_compressed(
        args.out / "base_scores.npz",
        F=f_base,
        F_a=f_base_a,
        F_b=f_base_b,
        grads_a=g_base_a.astype(np.float32),
        grads_b=g_base_b.astype(np.float32),
        ntok_a=ntok_a,
        ntok_b=ntok_b,
    )
    print(f"[sg_profile] base done ({time.time() - t0:.1f}s): hard zeros={int((base_gates['hard'] == 0).sum())}", flush=True)

    # 2. Matched-sparsity activation, routing, random, uniform controls on the exact same tokens
    act, counts = profile_activation_and_routing(model, experts, all_seqs)
    np.savez_compressed(args.out / "activation_routing.npz", max_output=act, assignments=counts)
    controls = build_controls(base_gates["hard"], base_gates["soft"], act, counts, seed=42)
    for name, phi in controls.items():
        save_gate(args.out / f"{name}.npz", phi, rule=name)
    print(f"[sg_profile] controls done ({time.time() - t0:.1f}s)", flush=True)

    summary = {
        "model": args.model,
        "rank": args.rank,
        "tau": args.tau,
        "strength": args.strength,
        "n_seqs_a": len(half_a),
        "n_seqs_b": len(half_b),
        "ntok_a": ntok_a,
        "ntok_b": ntok_b,
        "shape": list(base_gates["hard"].shape),
        "base_hard_zeros": int((base_gates["hard"] == 0).sum()),
        "base_hard_coords": np.argwhere(base_gates["hard"] == 0).tolist(),
        "base_soft_mean": float(base_gates["soft"].mean()),
        "base_soft_min": float(base_gates["soft"].min()),
        "base_hard_t1000_zeros": int((t1000 == 0).sum()),
        "base_hard_t1000_coords": np.argwhere(t1000 == 0).tolist(),
        "activation_coords": np.argwhere(controls["activation"] == 0).tolist(),
        "activation_topk_coords": np.argwhere(controls["activation_topk"] == 0).tolist(),
        "base_halfA_vs_halfB": agreement(f_base_a, f_base_b, args.tau, args.strength),
        "base_hard_vs_activation": {
            "shared": int(((base_gates["hard"] == 0) & (controls["activation"] == 0)).sum()),
            "jaccard": float(
                ((base_gates["hard"] == 0) & (controls["activation"] == 0)).sum()
                / max(((base_gates["hard"] == 0) | (controls["activation"] == 0)).sum(), 1)
            ),
        },
    }
    if args.model == D.MODEL:
        se3 = [(1, 68), (2, 92), (3, 82)]
        summary["se3_check"] = {
            "base_hard": [[l, e, float(base_gates["hard"][l, e])] for l, e in se3],
            "base_soft": [[l, e, float(base_gates["soft"][l, e])] for l, e in se3],
            "activation": [[l, e, float(controls["activation"][l, e])] for l, e in se3],
        }

    # 3. Optional learned-adapter profile (post-hoc repair + curvature check)
    if args.adapter_run:
        learned = D.adapter_to_layers(D.load_adapter(args.adapter_run, args.adapter_step), experts)
        g_lrn_a = score_multidevice(model, experts, learned, half_a, seed=42)
        g_lrn_b = score_multidevice(model, experts, learned, half_b, seed=43)
        f_lrn_a = np.square(g_lrn_a).sum(0) / ntok_a
        f_lrn_b = np.square(g_lrn_b).sum(0) / ntok_b
        f_lrn = (np.square(g_lrn_a).sum(0) + np.square(g_lrn_b).sum(0)) / (ntok_a + ntok_b)
        lrn_gates = gates(f_lrn, args.tau, args.strength)
        lrn_t1000 = gates(f_lrn, 1000.0, args.strength)["hard"]
        save_gate(args.out / "learned_hard.npz", lrn_gates["hard"], rule="sg_learned_hard", tau=args.tau)
        save_gate(args.out / "learned_hard_t1000.npz", lrn_t1000, rule="sg_learned_hard", tau=1000.0)
        save_gate(args.out / "learned_soft.npz", lrn_gates["soft"], rule="sg_learned_soft", strength=args.strength)
        np.savez_compressed(
            args.out / "learned_scores.npz",
            F=f_lrn,
            F_a=f_lrn_a,
            F_b=f_lrn_b,
            grads_a=g_lrn_a.astype(np.float32),
            grads_b=g_lrn_b.astype(np.float32),
            ntok_a=ntok_a,
            ntok_b=ntok_b,
        )
        g_all = np.concatenate([g_lrn_a, g_lrn_b], axis=0)
        mean_tok = (ntok_a + ntok_b) / len(all_seqs)
        curv = {}
        for name, phi in (
            ("full", np.ones_like(lrn_gates["hard"])),
            ("base_hard", base_gates["hard"]),
            ("base_soft", base_gates["soft"]),
            ("learned_hard", lrn_gates["hard"]),
            ("learned_soft", lrn_gates["soft"]),
            ("activation", controls["activation"]),
        ):
            gp = g_all * phi[None]
            curv[name] = {
                "full_quadratic": float((gp.sum((1, 2)) ** 2).mean() / (2 * mean_tok)),
                "diagonal": float((gp**2).sum((1, 2)).mean() / (2 * mean_tok)),
            }
        summary.update(
            adapter_run=args.adapter_run,
            adapter_step=args.adapter_step,
            learned_hard_zeros=int((lrn_gates["hard"] == 0).sum()),
            learned_soft_mean=float(lrn_gates["soft"].mean()),
            learned_halfA_vs_halfB=agreement(f_lrn_a, f_lrn_b, args.tau, args.strength),
            random_vs_learned_disjoint=agreement(f_base_a, f_lrn_b, args.tau, args.strength),
            curvature=curv,
        )
        if args.model == D.MODEL:
            se3 = [(1, 68), (2, 92), (3, 82)]
            summary["se3_check"]["learned_hard"] = [[l, e, float(lrn_gates["hard"][l, e])] for l, e in se3]
            summary["se3_check"]["learned_soft"] = [[l, e, float(lrn_gates["soft"][l, e])] for l, e in se3]
        print(f"[sg_profile] learned done ({time.time() - t0:.1f}s): zeros={summary['learned_hard_zeros']}", flush=True)

    summary["seconds"] = round(time.time() - t0, 1)
    (args.out / "profile_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[sg_profile] wrote {args.out / 'profile_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
