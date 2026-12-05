"""Sink-direction dose-response on Qwen3-30B-A3B shared r768 adapters (CPU only).

For every run and adapter snapshot, on the three super experts' layers (from the Sink-Null basis
results/gates/sinknull/sinknull_k1.npz), with dW = scale * B @ A of the raw shared adapter:
  align_fc{1,2} = ||dW u||^2 / ||dW||_F^2   (share of the update on the SE's token-0 input direction u; chance = 1/in_dim)
  write_fc{1,2} = ||dW u||                  (absolute change of the SE's output per unit token-0 input along u)
  top1_fc2      = sigma_1^2 / sum sigma^2   (rank-1 energy of dW_fc2)
plus total_norm = sqrt(sum over all layers and fc1/fc2 of ||dW||_F^2). At step 30 these are joined with full MMLU
(results/downstream/<tag>.json, base 81.01). Gated runs report the raw shared adapter: its effective delta on the
gated experts is zero (SE3) or orthogonal to u (Sink-Null) by construction.
Output: results/offline_diag/sink_dose_response.{json,md}.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offline_lora_diag as D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASIS = ROOT / "results/gates/sinknull/sinknull_k1.npz"
DS = ROOT / "results/downstream"
OUT = ROOT / "results/offline_diag/sink_dose_response"
BASE_MMLU = 81.01

# run -> (family, alpha, seed, MMLU tag or None)
RUNS = {
    "e3_shared_r768_a128_s42": ("ungated", 128, 42, "r768a128_s42"),
    "e3_shared_r768_a128_s13": ("ungated", 128, 13, "r768a128_s13"),
    "e3_shared_r768_a192_s42": ("ungated", 192, 42, "r768a192_s42"),
    "e3_shared_r768_a192_s13": ("ungated", 192, 13, "r768a192_s13"),
    "e3_shared_r768_a256_s42": ("ungated", 256, 42, "r768a256_s42"),
    "e3_shared_r768_a256_s13": ("ungated", 256, 13, "r768a256_s13"),
    "e3_shared_r768_a256_s7": ("ungated", 256, 7, "r768a256_s7"),
    "e3_shared_r768_a256_s42_rep": ("ungated", 256, 42, "r768a256_s42rep"),
    "e3_shared_r768_a362_s42": ("ungated", 362, 42, "r768a362_s42"),
    "e3_shared_r768_a362_s13": ("ungated", 362, 13, "r768a362_s13"),
    "gate_sinknull_r768_a128_s42": ("sinknull_online", 128, 42, "r768a128sn1online_s42"),
    "gate_sinknull_r768_a128_s13": ("sinknull_online", 128, 13, "r768a128sn1online_s13"),
    "gate_sinknull_r768_a362_s42": ("sinknull_online", 362, 42, "r768a362sn1online_s42"),
    "gate_sinknull_r768_a362_s13": ("sinknull_online", 362, 13, "r768a362sn1online_s13"),
    "gate_sinknull_r768_a256_s42": ("sinknull_online", 256, 42, "r768a256sn1online_s42"),
    "gate_sinknull_r768_a256_s13": ("sinknull_online", 256, 13, "r768a256sn1online_s13"),
    "gate_sinknull_r768_a256_s7": ("sinknull_online", 256, 7, "r768a256sn1online_s7"),
    "gate_sinkrand_r768_a256_s42": ("rand_online", 256, 42, "r768a256rand1online_s42"),
    "gate_sinkrand_r768_a256_s13": ("rand_online", 256, 13, "r768a256rand1online_s13"),
    "gate_se3_r768_a256_s42": ("se3_online", 256, 42, "r768a256se3online_s42"),
    "gate_se3_r768_a256_s7": ("se3_online", 256, 7, "r768a256se3online_s7"),
    "token0_se3_r768_a256_s42": ("token0_online", 256, 42, "r768a256se3token0online_s42"),
    "token0_se3_r768_a256_s7": ("token0_online", 256, 7, "r768a256se3token0online_s7"),
}
STEPS = (5, 10, 15, 20, 25, 30)


def fro2(B, A):
    """||B @ A||_F^2 without forming the product (B [out, r], A [r, in])."""
    return float(torch.trace((B.T @ B) @ (A @ A.T)))


def measure(ad, basis):
    rec = {}
    for (L, e), U in basis.items():
        layer = ad[L]
        for fc in ("fc1", "fc2"):
            B, A, s = layer[fc]
            dW = s * (B[0].double() @ A[0].double())
            u = torch.from_numpy(U[fc][:, 0]).double()
            w = float((dW @ u).norm())
            tot = float((dW ** 2).sum())
            rec[f"L{L}_align_{fc}"] = w * w / tot if tot > 0 else 0.0
            rec[f"L{L}_write_{fc}"] = w
            if fc == "fc2":
                sv = torch.linalg.svdvals(dW)
                rec[f"L{L}_top1_fc2"] = float(sv[0] ** 2 / (sv ** 2).sum()) if tot > 0 else 0.0
    rec["sink_write_fc2"] = math.sqrt(sum(rec[f"L{L}_write_fc2"] ** 2 for L, _ in basis))
    rec["sink_write_fc1"] = math.sqrt(sum(rec[f"L{L}_write_fc1"] ** 2 for L, _ in basis))
    rec["total_norm"] = math.sqrt(sum(fro2(B[0].double(), A[0].double()) * s * s
                                      for layer in ad.values() for B, A, s in layer.values()))
    return rec


def mmlu(tag):
    f = DS / f"{tag}.json"
    if not tag or not f.exists():
        return None
    return 100 * json.loads(f.read_text())["results"]["mmlu"]["acc,none"]


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    basis = D.load_sinkproj(str(BASIS))
    snaps = Path(D.RUNS)
    rows = {}
    for run, (fam, alpha, seed, tag) in RUNS.items():
        avail = [s for s in STEPS if (snaps / run / "exports/adapter_snapshots" / f"step_{s:05d}").is_dir()]
        if not avail:
            continue
        traj = {}
        for s in avail:
            traj[s] = measure(D.load_adapter(run, s), basis)
            print(f"{run} step {s}: align_fc2 L1/L2/L3 = "
                  + " / ".join(f"{traj[s][f'L{L}_align_fc2']:.3f}" for L, _ in sorted(basis)), flush=True)
        acc = mmlu(tag) if 30 in traj else None
        rows[run] = {"family": fam, "alpha": alpha, "seed": seed, "mmlu": acc,
                     "d_mmlu_base": None if acc is None else acc - BASE_MMLU, "traj": traj}

    ung = [r for r in rows.values() if r["family"] == "ungated" and r["mmlu"] is not None]
    stats = {}
    if len(ung) >= 4:
        y = np.array([-r["d_mmlu_base"] for r in ung])  # MMLU loss vs base
        for key in ("sink_write_fc2", "sink_write_fc1", "total_norm", "L2_align_fc2"):
            x = np.array([r["traj"][30][key] for r in ung])
            stats[key] = {"spearman": spearman(x, y), "pearson": float(np.corrcoef(x, y)[0, 1])}
        X = np.column_stack([np.ones(len(ung)), [r["traj"][30]["total_norm"] for r in ung]])
        res_y = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        xs = np.array([r["traj"][30]["sink_write_fc2"] for r in ung])
        res_x = xs - X @ np.linalg.lstsq(X, xs, rcond=None)[0]
        stats["partial_sink_write_fc2_given_total_norm"] = float(np.corrcoef(res_x, res_y)[0, 1])
        stats["n"] = len(ung)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.with_suffix(".json").write_text(json.dumps({"basis": str(BASIS), "base_mmlu": BASE_MMLU, "rows": rows,
                                                    "stats_ungated_step30": stats}, indent=1))
    Ls = [L for L, _ in sorted(basis)]
    lines = ["# Sink-direction dose-response (step 30; raw shared adapter; auto-generated by scripts/sink_dose_response.py)",
             "", f"Chance alignment: fc2 1/{basis[sorted(basis)[0]]['fc2'].shape[0]}, "
             f"fc1 1/{basis[sorted(basis)[0]]['fc1'].shape[0]}. MMLU base {BASE_MMLU}.", "",
             "| run | family | α | seed | MMLU − base | align fc2 L" + "/".join(map(str, Ls)) + " (%) | top1 fc2 (%) "
             "| sink write fc2 | sink write fc1 | total ‖ΔW‖ |", "|---|---|---|---|---|---|---|---|---|---|"]
    for run, r in rows.items():
        t = r["traj"].get(30)
        if t is None:
            continue
        d = "—" if r["d_mmlu_base"] is None else f"{r['d_mmlu_base']:+.2f}"
        lines.append(f"| {run} | {r['family']} | {r['alpha']} | {r['seed']} | {d} | "
                     + " / ".join(f"{100 * t[f'L{L}_align_fc2']:.1f}" for L in Ls) + " | "
                     + " / ".join(f"{100 * t[f'L{L}_top1_fc2']:.0f}" for L in Ls)
                     + f" | {t['sink_write_fc2']:.3f} | {t['sink_write_fc1']:.3f} | {t['total_norm']:.1f} |")
    if stats:
        lines += ["", f"Ungated runs with MMLU (n = {stats['n']}), correlation with MMLU loss vs base:", ""]
        for k, v in stats.items():
            if isinstance(v, dict):
                lines.append(f"- {k}: Spearman {v['spearman']:+.2f}, Pearson {v['pearson']:+.2f}")
        lines.append(f"- partial(sink_write_fc2, MMLU loss | total_norm): "
                     f"{stats['partial_sink_write_fc2_given_total_norm']:+.2f}")
    lines += ["", "Trajectory of L2 fc2 alignment (%) by step:", "",
              "| run | " + " | ".join(f"s{s}" for s in STEPS) + " |", "|---|" + "---|" * len(STEPS)]
    for run, r in rows.items():
        lines.append(f"| {run} | " + " | ".join(
            f"{100 * r['traj'][s]['L2_align_fc2']:.1f}" if s in r["traj"] else "" for s in STEPS) + " |")
    OUT.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
