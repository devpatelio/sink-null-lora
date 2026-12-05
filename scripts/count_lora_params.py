"""Empirically count trainable LoRA params for each MoE-LoRA layout.

Builds the real Megatron-Bridge model (1 transformer layer, random init, 1 GPU),
applies SkyRL's LoRA class with the same kwargs SkyRL's ``configure_lora`` uses,
and counts trainable parameters per layer; totals are scaled by the real depth.
Used to pick ranks that put every arm on the same parameter budget.

Usage (inside the skyrl-lora container, from the SkyRL worktree):
  uv run --no-sync --extra megatron torchrun --nproc_per_node 1 \
      ../scripts/count_lora_params.py --model <hf_path> --arm shared:256 --arm per_expert_norm:32 ...
"""

import argparse
import json
import os

import torch
import torch.distributed as dist
from megatron.bridge import AutoBridge
from megatron.core import parallel_state as mpu
from megatron.core import tensor_parallel

from skyrl.backends.skyrl_train.distributed.megatron.lora_import import SkyRLLoRA

# arm name -> (share_expert_adapters, experts_shared_outer_loras, normalize_moe_lora)
ARMS = {
    "shared": (True, False, False),
    "per_expert_norm": (False, False, True),
    "per_expert": (False, False, False),
    "shared_outer": (True, True, False),
}


def build_one_layer_model(model_path):
    bridge = AutoBridge.from_hf_pretrained(model_path, trust_remote_code=True)
    provider = bridge.to_megatron_provider(load_weights=False)
    real_layers = provider.num_layers
    provider.num_layers = 1
    provider.tensor_model_parallel_size = 1
    provider.pipeline_model_parallel_size = 1
    provider.expert_model_parallel_size = 1
    provider.expert_tensor_parallel_size = 1
    provider.sequence_parallel = False
    provider.gradient_accumulation_fusion = False  # SkyRL default (no apex)
    provider.finalize()
    return provider, real_layers


def count(provider, arm, rank, alpha, targets):
    share, outer, norm = ARMS[arm]
    lora = SkyRLLoRA(
        target_modules=targets,
        dim=rank,
        alpha=alpha,
        dropout=0.0,
        lora_A_init_method="kaiming",
        lora_B_init_method="zero",
        exclude_modules=[],
        lora_dtype=torch.bfloat16,
        experts_shared_outer_loras=outer,
        normalize_moe_lora=norm,
        share_expert_adapters=share,
        sequence_parallel_input_regather=False,
        module_dims={},
    )
    provider.register_pre_wrap_hook(lambda m: lora(m, training=True))
    chunks = provider.provide_distributed_model(wrap_with_ddp=False, bf16=True)
    provider._pre_wrap_hooks.clear() if hasattr(provider, "_pre_wrap_hooks") else None
    per_layer, shapes = 0, {}
    for chunk in chunks:
        for name, p in chunk.named_parameters():
            if p.requires_grad:
                per_layer += p.numel()
                key = name.split("layers.0.")[-1]
                shapes[key] = list(p.shape)
    del chunks
    torch.cuda.empty_cache()
    return per_layer, shapes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", action="append", required=True, help="name:rank, e.g. shared:256")
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--targets", default="linear_fc1,linear_fc2")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    mpu.initialize_model_parallel(1, 1)
    tensor_parallel.model_parallel_cuda_manual_seed(0)

    provider, real_layers = build_one_layer_model(args.model)
    results = []
    for spec in args.arm:
        arm, rank = spec.split(":")
        # Fresh provider each time so pre-wrap hooks don't stack.
        provider, real_layers = build_one_layer_model(args.model)
        per_layer, shapes = count(provider, arm, int(rank), args.alpha, args.targets.split(","))
        total = per_layer * real_layers
        res = dict(arm=arm, rank=int(rank), per_layer=per_layer, layers=real_layers, total=total, shapes=shapes)
        results.append(res)
        print(f"[count] {arm:16s} rank={rank:>4s} per_layer={per_layer:,} total={total:,} ({total/1e6:.2f}M)")
        for k, v in shapes.items():
            print(f"          {k}: {v}")
    if args.out:
        json.dump(results, open(args.out, "w"), indent=2)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
