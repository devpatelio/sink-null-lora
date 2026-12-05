"""Compare base-only and learned-direction Fisher masks on the same rank-768 checkpoint."""

import numpy as np
import sensitivity_probe as S
import torch
from sg_lora import gates
from sg_lora_pilot import OUT, RUN, D
from sg_lora_profile import score, unit_probe


def main():
    torch.set_num_threads(12)
    OUT.mkdir(parents=True, exist_ok=True)
    model, tok = S.load_split_model(["cpu"])
    experts = S.install(model)
    learned = D.adapter_to_layers(D.load_adapter(RUN, 30), experts)
    probe = unit_probe(experts, rank=48, seed=7)
    calibration = S.off_split(S.DOMAINS["wiki"])[0][:16]
    variants = {}
    for name, adapter in (("base", probe), ("learned", learned)):
        grads = score(model, experts, adapter, [x[:64] for x, _ in calibration])
        np.savez_compressed(OUT / f"qwen-{name}-scores.npz", grads=grads)
        for key, phi in gates(np.square(grads).mean(0), 100, 0.01).items():
            variants[f"{name}_{key}"] = phi
            np.savez(OUT / f"qwen-{name}-{key}.npz", phi=phi)
        print("profile", name, flush=True)
    from sg_lora_pilot import evaluate

    evaluate(model, tok, experts, learned, variants, OUT / "qwen-profile-eval.json")


if __name__ == "__main__":
    main()
