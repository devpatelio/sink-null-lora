"""Relative change the adapter makes to each super expert's sink neuron at token 0.

fc1 side: delta_g / g0 and delta_u / u0 for the sink neuron's gate and up pre-activations on the token-0 input direction.
fc2 side: ||dW_down[:, n]|| / ||W_down[:, n]||, the relative change of what the sink neuron writes to the residual.
"""
import sys
import numpy as np
import torch

sys.path.insert(0, "/home/dev_patel/lora_research/scripts")
sys.path.insert(0, "/home/dev_patel/lora_research/scripts")
import offline_lora_diag as D
from oplora_diag import Weights

W = Weights("Qwen--Qwen3-30B-A3B-Base")
z = np.load("/home/dev_patel/lora_research/results/gates/sinknull/sinknull_k1.npz")
SE = []
for (L, e), u1, u2 in zip(z["proj_index"].tolist(), z["proj_fc1"], z["proj_fc2"]):
    n = int(np.argmax(u2[:, 0] ** 2))
    Wx = W.expert(L, e)
    I = Wx["fc1"].shape[0] // 2
    x0 = torch.tensor(u1[:, 0])
    g0, up0 = float(Wx["fc1"][n] @ x0), float(Wx["fc1"][I + n] @ x0)
    SE.append((L, e, n, I, x0, g0, up0, Wx["fc2"][:, n].norm().item()))
    print(f"L{L}E{e} sink neuron {n}: g0={g0:+.3f} u0={up0:+.3f} |W_down[:,n]|={SE[-1][-1]:.3f}")

runs = {"ungated_s42_FORGETS": "e3_shared_r768_a256_s42", "ungated_s7": "e3_shared_r768_a256_s7",
        "onlineSE3_s42": "gate_se3_r768_a256_s42", "onlineSE3_s7": "gate_se3_r768_a256_s7",
        "U90_r48_s42": "e4_shared_r48_a90_s42", "U90_r48_s7": "e4_shared_r48_a90_s7",
        "r768_a362_s42_FORGETS": "e3_shared_r768_a362_s42"}
print("per SE: dg/g0, du/u0 (token-0 pre-activation change), |dW_down col| / |W_down col|")
for name, run in runs.items():
    ad = D.load_adapter(run, 30)
    cells = []
    for L, e, n, I, x0, g0, up0, wn in SE:
        B1, A1, s1 = ad[L]["fc1"]
        B2, A2, s2 = ad[L]["fc2"]
        row_g = s1 * (B1[0, n].float() @ A1[0].float())
        row_u = s1 * (B1[0, I + n].float() @ A1[0].float())
        col = s2 * (B2[0].float() @ A2[0, :, n].float())
        cells.append(f"L{L}: {float(row_g @ x0) / g0:+.3f} {float(row_u @ x0) / up0:+.3f} {col.norm().item() / wn:.3f}")
    print(f"{name:22s} " + " | ".join(cells))
