"""Does the shared adapter write into the SE sink channel through fc1's output (the path OPLoRA's left projection blocks)?"""
import sys
import numpy as np
import torch

sys.path.insert(0, "/home/dev_patel/lora_research/scripts")
import offline_lora_diag as D

z = np.load("/home/dev_patel/lora_research/results/gates/sinknull/sinknull_k1.npz")
SE = {int(L): (int(e), torch.tensor(u2[:, 0])) for (L, e), u2 in zip(z["proj_index"].tolist(), z["proj_fc2"])}
for L, (e, u) in SE.items():
    a = (u ** 2).numpy()
    top = np.argsort(-a)[:3]
    print(f"L{L}E{e} u2: top channels {top.tolist()} energy {a[top].round(3).tolist()} (one-hot would be 1.0)")

runs = {"ungated_s42_FORGETS": "e3_shared_r768_a256_s42", "ungated_s7": "e3_shared_r768_a256_s7",
        "onlineSE3_s42": "gate_se3_r768_a256_s42", "onlineSE3_s7": "gate_se3_r768_a256_s7",
        "U90_r48": "e4_shared_r48_a90_s42"}
print("ratio to chance (1/I) of the fc1 update's energy along the sink channel u2; gate half / up half")
for name, run in runs.items():
    ad = D.load_adapter(run, 30)
    row = []
    for L, (e, u) in SE.items():
        B, A, s = ad[L]["fc1"]
        dW = s * (B[0].float() @ A[0].float())
        I = dW.shape[0] // 2
        out = []
        for half in (dW[:I], dW[I:]):
            share = float(((u @ half) ** 2).sum() / (half ** 2).sum())
            out.append(share * I)
        row.append(f"L{L}: {out[0]:7.1f}x / {out[1]:7.1f}x")
    print(f"{name:22s} " + " | ".join(row))
