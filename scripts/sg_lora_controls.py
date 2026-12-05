"""Measure max expert output and routing on the same calibration texts as the fresh Qwen Fisher."""

import numpy as np
import torch
from sg_lora_pilot import OUT, RUN, D, S, evaluate
from torch.nn import functional as F


@torch.no_grad()
def profile(model, experts, rows):
    activations = torch.zeros(len(experts), experts[0].num_experts)
    counts = torch.zeros_like(activations)

    def measure(layer):
        def hook(ex, args):
            x, indices, _weights = args
            for e in indices.unique().tolist():
                tokens, _ = torch.where(indices == e)
                gate, up = F.linear(x[tokens], ex.gate_up_proj[e]).chunk(2, -1)
                y = F.linear(ex.act_fn(gate) * up, ex.down_proj[e])
                activations[layer, e] = max(activations[layer, e], y.abs().max())
                counts[layer, e] += len(tokens)

        return hook

    handles = [ex.register_forward_pre_hook(measure(i)) for i, ex in enumerate(experts)]
    try:
        for x, _ in rows:
            model.model(x[:64][None], use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return activations.numpy(), counts.numpy()


def top_mask(score, k):
    mask = np.ones(score.shape, dtype=np.float32)
    mask.flat[np.argsort(-score, axis=None, kind="stable")[:k]] = 0.0
    return mask


def main():
    torch.set_num_threads(12)
    hard = np.load(OUT / "qwen-base-hard.npz")["phi"]
    soft = np.load(OUT / "qwen-base-soft.npz")["phi"]
    model, tok = S.load_split_model(["cpu"])
    experts = S.install(model)
    act, route = profile(model, experts, S.off_split(S.DOMAINS["wiki"])[0][:16])
    np.savez(OUT / "qwen-activation-routing.npz", max_output=act, assignments=route)
    rng = np.random.default_rng(42)
    k = int((hard == 0).sum())
    variants = {
        "activation": top_mask(act, k),
        "routing": top_mask(route, k),
        "random": np.stack([rng.permutation(row) for row in hard]),
        "permuted_soft": np.stack([rng.permutation(row) for row in soft]),
        "uniform_soft": np.full_like(soft, soft.mean()),
    }
    adapter = D.adapter_to_layers(D.load_adapter(RUN, 30), experts)
    evaluate(model, tok, experts, adapter, variants, OUT / "qwen-controls.json")


if __name__ == "__main__":
    main()
