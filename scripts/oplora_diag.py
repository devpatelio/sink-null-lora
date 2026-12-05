"""OPLoRA-style diagnostics on existing MoE-LoRA adapters (CPU only).

1. Sink direction vs. frozen-weight spectrum for the sink experts (Qwen SE3, OLMoE detected set).
2. rho_k (OPLoRA eq. 5) on the output side (U_k of W0) and the input side (V_k of W0), plus the share of ||dW||^2 that
   the double-sided OPLoRA projection P_L dW P_R would remove, against the chance level for a random dW.
"""
import glob, json, sys
import numpy as np
import torch
from safetensors import safe_open

torch.set_num_threads(96)
sys.path.insert(0, "/home/dev_patel/lora_research/scripts")
HUB = "/mnt/work/dev_patel/lora_research/hf/hub"
KS = (1, 16, 128)
OUT = {}


class Weights:
    def __init__(self, repo):
        snap = glob.glob(f"{HUB}/models--{repo}/snapshots/*/")[0]
        self.idx = json.load(open(snap + "model.safetensors.index.json"))["weight_map"]
        self.snap = snap

    def get(self, name):
        with safe_open(self.snap + self.idx[name], "pt") as f:
            return f.get_tensor(name).float()

    def expert(self, L, e):
        p = f"model.layers.{L}.mlp.experts.{e}."
        fc1 = torch.cat([self.get(p + "gate_proj.weight"), self.get(p + "up_proj.weight")], 0)
        return {"fc1": fc1, "fc2": self.get(p + "down_proj.weight")}


def svd(W):
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    return U, S, Vh.T


def sink_vs_spectrum(W, npz, tag):
    z = np.load(npz)
    rows = []
    for (L, e), u1, u2 in zip(z["proj_index"].tolist(), z["proj_fc1"], z["proj_fc2"]):
        Wx = W.expert(L, e)
        row = {"layer": L, "expert": e}
        for fc, u in (("fc1", u1[:, 0]), ("fc2", u2[:, 0])):
            U, S, V = svd(Wx[fc])
            u = torch.tensor(u, dtype=torch.float32)
            c = (V.T @ u) ** 2  # energy of the sink direction on each right singular vector
            row[fc] = {
                "sigma_top3": [round(float(s), 3) for s in S[:3]],
                "sigma_median": round(float(S.median()), 4),
                "sink_energy_in_top_k": {k: round(float(c[:k].sum()), 4) for k in KS},
                "best_singular_index": int(c.argmax()), "best_share": round(float(c.max()), 4),
                "gain_W_u_over_sigma1": round(float((Wx[fc] @ u).norm() / S[0]), 4),
                "chance_top_k": {k: round(k / len(u), 5) for k in KS},
            }
        rows.append(row)
    OUT[f"sink_vs_spectrum_{tag}"] = rows


def rho(dW, U, V, k):
    tot = float((dW ** 2).sum())
    Uk, Vk = U[:, :k], V[:, :k]
    left = float(((Uk.T @ dW) ** 2).sum()) / tot
    right = float(((dW @ Vk) ** 2).sum()) / tot
    P = dW - Uk @ (Uk.T @ dW)
    P = P - (P @ Vk) @ Vk.T
    removed = 1.0 - float((P ** 2).sum()) / tot
    m, n = dW.shape
    chance_removed = 1 - (1 - k / m) * (1 - k / n)
    return left, right, removed, k / m, k / n, chance_removed


def adapter_rho(W, adapters, layers, experts_of, tag):
    """adapters: {name: {layer: {fc: (B [E|1,out,r], A [E|1,r,in], s)}}}"""
    res = {}
    for L in layers:
        for e in experts_of(L):
            Wx = W.expert(L, e)
            dec = {fc: svd(Wx[fc]) for fc in ("fc1", "fc2")}
            for name, ad in adapters.items():
                for fc in ("fc1", "fc2"):
                    B, A, s = ad[L][fc]
                    i = e if B.shape[0] > 1 else 0
                    j = e if A.shape[0] > 1 else 0
                    dW = s * (B[i].float() @ A[j].float())
                    U, S, V = dec[fc]
                    for k in KS:
                        res.setdefault((name, fc, k), []).append((L, e) + rho(dW, U, V, k))
    summ = {}
    for (name, fc, k), v in res.items():
        a = np.array([x[2:] for x in v])
        summ[f"{name}|{fc}|k{k}"] = {
            "rho_left_mean": round(float(a[:, 0].mean()), 4), "rho_right_mean": round(float(a[:, 1].mean()), 4),
            "removed_mean": round(float(a[:, 2].mean()), 4), "removed_max": round(float(a[:, 2].max()), 4),
            "chance_left": round(float(a[0, 3]), 5), "chance_right": round(float(a[0, 4]), 5),
            "chance_removed": round(float(a[0, 5]), 5),
            "top_removed": [(int(x[0]), int(x[1]), round(float(x[4]), 4)) for x in sorted(v, key=lambda t: -t[4])[:4]],
        }
    OUT[f"rho_{tag}"] = summ


def qwen():
    import offline_lora_diag as D
    W = Weights("Qwen--Qwen3-30B-A3B-Base")
    sink_vs_spectrum(W, "/home/dev_patel/lora_research/results/gates/sinknull/sinknull_k1.npz", "qwen")
    runs = {"ungated_s42_FORGETS": "e3_shared_r768_a256_s42", "ungated_s7": "e3_shared_r768_a256_s7",
            "onlineSE3_s42": "gate_se3_r768_a256_s42", "U90_r48": "e4_shared_r48_a90_s42",
            "P_perexpert": "e2_perexp_r48n_a32_s42"}
    ads = {k: D.load_adapter(r, 30) for k, r in runs.items()}
    se = {1: [68], 2: [92], 3: [82]}
    rng = np.random.default_rng(0)
    sample = {L: sorted(set(se.get(L, [])) | set(rng.choice(128, 12, replace=False).tolist())) for L in (1, 2, 3, 24, 47)}
    adapter_rho(W, ads, [1, 2, 3, 24, 47], lambda L: sample[L], "qwen")
    sub = {k: v for k, v in ads.items()}
    adapter_rho(W, sub, [1, 2, 3], lambda L: se[L], "qwen_SE3_only")


def olmoe():
    W = Weights("allenai--OLMoE-1B-7B-0125")
    sink_vs_spectrum(W, "/home/dev_patel/lora_research/results/gates/sinknull_detect_olmoe/sinknull_k1.npz", "olmoe")
    d = "/home/dev_patel/lora_research/results/sg_lora_gpu/stage1/"
    ads = {}
    for arm in ("full", "lr_quarter", "rank1", "sg_hard"):
        for s in (42, 7):
            lst = torch.load(f"{d}{arm}_s{s}.adapter.pt", map_location="cpu", weights_only=False)
            ads[f"{arm}_s{s}"] = {L: lay for L, lay in enumerate(lst)}
    rng = np.random.default_rng(0)
    sample = {L: sorted(rng.choice(64, 16, replace=False).tolist()) for L in (1, 2, 6, 9, 15)}
    sample[2] = sorted(set(sample[2]) | {30})
    adapter_rho(W, ads, [1, 2, 6, 9, 15], lambda L: sample[L], "olmoe")


if __name__ == "__main__":
    which = sys.argv[1]
    {"qwen": qwen, "olmoe": olmoe}[which]()
    json.dump(OUT, open(f"/home/dev_patel/lora_research/results/offline_diag/oplora_diag_{which}.json", "w"), indent=1, default=str)
    print(json.dumps(OUT, indent=1, default=str))
