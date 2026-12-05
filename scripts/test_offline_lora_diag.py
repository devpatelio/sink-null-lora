"""CPU unit tests for offline_lora_diag.py on a tiny random Qwen3-MoE (no GPU, no 30B load).

1. Patched experts forward with no LoRA == original HF forward.
2. Patched forward with LoRA == original forward on weights merged as W_e += scale * B_e @ A_e (per-expert and shared).
3. Probe gradient dL/dD_e equals autograd dL/dW_e of the merged base weights (common coordinates).
4. load_adapter on a real snapshot (per_expert, per_expert_norm, shared, shared_outer) gives sane shapes / scales.
"""
import copy, sys, types
import torch
sys.path.insert(0, "/home/dev_patel/lora_research/scripts")
import offline_lora_diag as D
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

torch.manual_seed(0)
cfg = Qwen3MoeConfig(vocab_size=64, hidden_size=32, intermediate_size=48, moe_intermediate_size=12, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_experts=8, num_experts_per_tok=2,
                     norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[])
ref = Qwen3MoeForCausalLM(cfg).float().eval()
for n, p in ref.named_parameters():
    if "experts" in n:
        torch.nn.init.normal_(p, std=0.2)
ids = torch.randint(0, 64, (2, 10))
E, H, I = 8, 32, 12


def patched(model):
    m = copy.deepcopy(model)
    exs = []
    for layer in m.model.layers:
        ex = layer.mlp.experts
        ex.forward = types.MethodType(D.lora_experts_forward, ex)
        ex._lora, ex._probe = None, None
        exs.append(ex)
    return m, exs


def make_lora(shared, r=3):
    def fac(out, inn):
        e = 1 if shared else E
        return (torch.randn(e, out, r) * 0.3, torch.randn(e, r, inn) * 0.3, 0.7)
    return {"fc1": fac(2 * I, H), "fc2": fac(H, I)}


def merged(model, lora_layers):
    m = copy.deepcopy(model)
    with torch.no_grad():
        for L, layer in enumerate(m.model.layers):
            for p, w in (("fc1", layer.mlp.experts.gate_up_proj), ("fc2", layer.mlp.experts.down_proj)):
                B, A, s = lora_layers[L][p]
                w += s * torch.matmul(B, A)  # broadcasts over the expert axis for shared
    return m


with torch.no_grad():
    y0 = ref(ids).logits
pm, exs = patched(ref)
with torch.no_grad():
    y1 = pm(ids).logits
print("1. no-LoRA patched vs HF:", (y0 - y1).abs().max().item())
assert torch.allclose(y0, y1, atol=1e-5)

for shared in (False, True):
    ll = [make_lora(shared) for _ in range(2)]
    D.set_lora(exs, ll)
    with torch.no_grad():
        ya = pm(ids).logits
        ym = merged(ref, ll)(ids).logits
    print(f"2. LoRA ({'shared' if shared else 'per-expert'}) unmerged vs merged:", (ya - ym).abs().max().item(),
          " | change vs base:", (ya - y0).abs().max().item())
    assert torch.allclose(ya, ym, atol=1e-4)

# 3. probe gradients == dL/dW of merged model
ll = [make_lora(True) for _ in range(2)]
D.set_lora(exs, ll)
probes = []
for ex in exs:
    ex._probe = {"fc1": torch.zeros(E, 2 * I, H, requires_grad=True), "fc2": torch.zeros(E, H, I, requires_grad=True)}
    probes.append(ex._probe)
loss = pm(ids).logits.logsumexp(-1).mean()
loss.backward()
mm = merged(ref, ll)
for p in mm.parameters():
    p.requires_grad_(False)
ws = []
for layer in mm.model.layers:
    for w in (layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj):
        w.requires_grad_(True); ws.append(w)
mm(ids).logits.logsumexp(-1).mean().backward()
err = max((probes[L][p].grad - w.grad).abs().max().item()
          for L in range(2) for p, w in zip(("fc1", "fc2"), (mm.model.layers[L].mlp.experts.gate_up_proj, mm.model.layers[L].mlp.experts.down_proj)))
print("3. probe grad vs dL/dW_merged max abs err:", err)
assert err < 1e-5

# 4. real snapshots
for run, step in [("e4_perexp_r48_a32_s42", 10), ("e2_perexp_r48n_a32_s42", 10), ("e4_shared_r48_a90_s42", 10),
                  ("e3_outer_r16_a52_s42", 10)]:
    ad = D.load_adapter(run, step)
    print("4.", run, "layers:", len(ad), D.adapter_summary(ad))
    assert len(ad) == 48
# 5. per-expert phi: ones == plain LoRA, zeros == base, mask == merged with masked experts
for ex in exs: ex._probe = None
ll = [make_lora(False) for _ in range(2)]
D.set_lora(exs, ll)
with torch.no_grad():
    y_plain = pm(ids).logits
    D.set_phi(exs, [[1.0] * E for _ in range(2)]); y1 = pm(ids).logits
    D.set_phi(exs, [[0.0] * E for _ in range(2)]); yz = pm(ids).logits
    mask = [[1.0 if e < 4 else 0.0 for e in range(E)] for _ in range(2)]
    D.set_phi(exs, mask); ymk = pm(ids).logits
    llm = [{p: (B * torch.tensor(mask[L])[:, None, None], A, s) for p, (B, A, s) in ll[L].items()} for L in range(2)]
    ymm = merged(ref, llm)(ids).logits
D.set_phi(exs, None)
print("5. phi ones vs plain:", (y1 - y_plain).abs().max().item(), "| phi zeros vs base:", (yz - y0).abs().max().item(),
      "| mask vs merged-masked:", (ymk - ymm).abs().max().item())
assert torch.allclose(y1, y_plain, atol=1e-6) and torch.allclose(yz, y0, atol=1e-5) and torch.allclose(ymk, ymm, atol=1e-4)
print("ALL OK")
