"""Profile a frozen HF MoE on plain text and export hard/soft SkyRL gates.

Supports the packed gate_up_proj/down_proj expert layout used by Qwen3-MoE and OLMoE.
Each nonempty line of the calibration file is one sequence. No adapter is required.
"""

import argparse
from itertools import islice
from pathlib import Path

import numpy as np
import sensitivity_probe as S
import torch
from sg_lora import gates
from transformers import AutoModelForCausalLM, AutoTokenizer


def unit_probe(experts, rank, seed):
    gen = torch.Generator().manual_seed(seed)
    layers = []
    for ex in experts:
        layer = {}
        for key, w in (("fc1", ex.gate_up_proj), ("fc2", ex.down_proj)):
            _, out_dim, in_dim = w.shape
            a = torch.randn(1, rank, in_dim, generator=gen) / in_dim**0.5
            b = torch.randn(1, out_dim, rank, generator=gen)
            b /= ((a @ a.mT) * (b.mT @ b)).sum().sqrt()
            layer[key] = (b.to(w), a.to(w), 1.0)
        layers.append(layer)
    return layers


def score(model, experts, adapter, seqs, seed=42):
    """Return one summed score gradient per sequence. Labels sampled from the base at phi=0."""
    device = S.D.first_device(model)
    gen = torch.Generator(device=device).manual_seed(seed)
    rows = []
    for ids in seqs:
        phis = S.phi_leaves(experts, 0.0)
        S.set_state(experts, lora=adapter, phi_t=phis)
        logits = model(ids[None].to(device), use_cache=False).logits[:, :-1].float()
        with torch.no_grad():
            sample = torch.multinomial(logits[0].softmax(-1), 1, generator=gen).T
        rows.append(
            S._stack(torch.autograd.grad(S.token_logprobs(logits, sample).sum(), phis))
        )
    S.set_state(experts)
    return np.stack(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("corpus", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--sequences", type=int, default=128)
    p.add_argument("--length", type=int, default=256)
    p.add_argument("--tau", type=float, default=100)
    p.add_argument("--strength", type=float, default=0.01)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if args.rank < 1 or args.length < 2 or args.sequences < 2:
        p.error("Need a positive rank, at least two tokens, and at least two sequences")
    tok = AutoTokenizer.from_pretrained(args.model)
    with args.corpus.open() as file:
        encoded = (
            torch.tensor(
                tok.encode(line.strip(), add_special_tokens=False)[: args.length]
            )
            for line in file
            if line.strip()
        )
        seqs = list(islice((x for x in encoded if len(x) >= 2), args.sequences))
    if len(seqs) < 2:
        p.error("Calibration file has fewer than two usable sequences")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": args.device}
    )
    model.eval().requires_grad_(False)
    for layer in model.model.layers:
        ex = getattr(getattr(layer, "mlp", None), "experts", None)
        if not all(
            hasattr(ex, k)
            for k in ("gate_up_proj", "down_proj", "num_experts", "act_fn")
        ):
            p.error(
                "This profiler requires packed routed gate/up and down expert weights in every layer"
            )
    experts = S.install(model)
    grad = score(model, experts, unit_probe(experts, args.rank, args.seed), seqs)
    fisher = np.square(grad).sum(0) / sum(len(x) - 1 for x in seqs)
    variants = gates(fisher, args.tau, args.strength)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "profile.npz", fisher=fisher, gradients=grad)
    for key, value in variants.items():
        np.savez(args.out / f"{key}.npz", phi=value)


if __name__ == "__main__":
    main()
