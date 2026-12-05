"""Compute every number the poster figures plot, from the raw per-item results; writes docs/figures/figdata.json.
Run in the lm-eval venv (needs torch for adapter SVDs):
  /mnt/work/dev_patel/lora_research/venv/lmeval/bin/python scripts/figures_compute.py
Plots: python3 scripts/figures_plot.py (host python with matplotlib)."""
import json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offline_lora_diag as D  # noqa: E402
from analyze_stagec import per_problem, paired  # noqa: E402

ROOT = "/home/dev_patel/lora_research"
DS = f"{ROOT}/results/downstream"
OUT = f"{ROOT}/docs/figures/figdata.json"
rng = np.random.default_rng(0)
B = 10000


def mmlu(name):
    return {(r["task"], r["doc_id"]): r["acc"] for r in map(json.loads, open(f"{DS}/{name}.json.samples.jsonl"))
            if r["task"].startswith("mmlu")}


BASE = mmlu("base")
KEYS = sorted(BASE)
IDX = rng.integers(0, len(KEYS), (B, len(KEYS)))


def arr(name):
    d = mmlu(name)
    assert len(d) == len(KEYS), name
    return np.array([d[k] for k in KEYS], float)


def ci(d):
    bs = d[IDX].mean(1)
    return [100 * d.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)]


b = np.array([BASE[k] for k in KEYS], float)
out = {}

# F1: Delta MMLU vs base, per run and variant
runs = {"α256 · seed 42": ("r768a256_s42", "r768a256se3post_s42", "r768a256se3online_s42"),
        "α362 · seed 42": ("r768a362_s42", "r768a362se3post_s42", None),
        "α256 · seed 7": ("r768a256_s7", "r768a256se3post_s7", "r768a256se3online_s7")}
f1 = {}
for run, (u, p, o) in runs.items():
    f1[run] = {"ungated": ci(arr(u) - b), "post-hoc mask": ci(arr(p) - b)}
    if o:
        f1[run]["gated during training"] = ci(arr(o) - b)
out["f1_mmlu_vs_base"] = f1

# F2: dissociation (share of whole-expert recovery), MMLU with CI, wiki KL point
U, A = arr("r768a256_s42"), arr("r768a256se3post_s42")
f2 = {}
for lab, name in (("all tokens", None), ("token 0 only", "r768a256se3pos0_s42"), ("all but token 0", "r768a256se3posgt0_s42")):
    X = A if name is None else arr(name)
    r = (X - U).mean() / (A - U).mean()
    rb = (X - U)[IDX].mean(1) / (A - U)[IDX].mean(1)
    f2[lab] = {"mmlu": [100 * r, 100 * np.percentile(rb, 2.5), 100 * np.percentile(rb, 97.5)]}
kl = {"ungated": 0.09467, "all tokens": 0.02412, "token 0 only": 0.02799, "all but token 0": 0.09075}
for lab in f2:
    f2[lab]["wiki_kl"] = 100 * (kl["ungated"] - kl[lab]) / (kl["ungated"] - kl["all tokens"])
out["f2_dissociation"] = f2


# F3: sink alignment of fc2 Delta W
def align(adapter_layers, U, layers):
    res = {}
    for L in layers:
        Bm, Am, _ = adapter_layers[L]["fc2"]
        M = Bm[0].float() @ Am[0].float()
        res[L] = max(float((M @ torch.as_tensor(u)).norm() ** 2 / (M ** 2).sum()) for u in U[L])
    return res


Uq = {}
for (L, e), v in D.load_sinkproj(f"{ROOT}/results/gates/sinknull/sinknull_k1.npz").items():
    Uq.setdefault(L, []).append(v["fc2"][:, 0])
f3 = {"qwen": {}, "olmoe": {}}
for lab, run in (("ungated · s42", "e3_shared_r768_a256_s42"), ("gated · s42", "gate_se3_r768_a256_s42"),
                 ("ungated · s7", "e3_shared_r768_a256_s7"), ("gated · s7", "gate_se3_r768_a256_s7")):
    f3["qwen"][lab] = {f"L{L}": 100 * v for L, v in align(D.load_adapter(run, 30), Uq, (1, 2, 3)).items()}
f3["qwen_chance"] = 100 / 768
Uo = {}
for (L, e), v in D.load_sinkproj(f"{ROOT}/results/gates/sinknull_detect_olmoe/sinknull_k1.npz").items():
    Uo.setdefault(L, []).append(v["fc2"][:, 0])
S1 = f"{ROOT}/results/sg_lora_gpu/stage1"
for s in (42, 7, 13):
    ad = torch.load(f"{S1}/full_s{s}.adapter.pt", map_location="cpu")
    f3["olmoe"][f"ungated · s{s}"] = {f"L{L}": 100 * v for L, v in align(ad, Uo, (1, 2, 3)).items()}
f3["olmoe_chance"] = 100 / ad[0]["fc2"][1].shape[-1]
out["f3_sink_alignment"] = f3

# F4: detector peaks (top-30 token-0 experts per model)
f4 = {}
for model, d, nl in (("Qwen3-30B-A3B", "sinknull_detect_qwen", 48), ("OLMoE-1B-7B", "sinknull_detect_olmoe", 16)):
    j = json.load(open(f"{ROOT}/results/gates/{d}/detect.json"))
    top = j["top_token0_experts"]
    cand = [t for t in top if t["layer"] < 0.75 * nl]
    thr = 0.1 * max(t["amax"] for t in cand)
    f4[model] = {"experts": [{"label": f"{t['layer']},{t['expert']}", "amax": t["amax"], "late": t["layer"] >= 0.75 * nl,
                              "flag": (t["layer"] < 0.75 * nl and t["amax"] >= thr)} for t in top[:20]],
                 "threshold": thr}
out["f4_detector"] = f4

# F5: method vs post-hoc, Delta vs ungated (MMLU; DAPO math)
f5 = {"mmlu": {}, "math": {}}
for s, u, p, o in ((42, "r768a256_s42", "r768a256se3post_s42", "r768a256se3online_s42"),
                   (7, "r768a256_s7", "r768a256se3post_s7", "r768a256se3online_s7")):
    Ua = arr(u)
    f5["mmlu"][f"seed {s}"] = {"post-hoc mask": ci(arr(p) - Ua), "gated during training": ci(arr(o) - Ua)}
    sn = f"r768a256sn1_s{s}"
    if os.path.exists(f"{DS}/{sn}.json"):  # the final JSON is written only when the run completes
        f5["mmlu"][f"seed {s}"]["post-hoc Sink-Null"] = ci(arr(sn) - Ua)
for s in (42, 7):
    full = per_problem(f"evalonly_full_r768a256s{s}s30", 0, "dapo_heldout")
    row = {}
    for lab, run in (("post-hoc mask", f"evalonly_se3_r768a256s{s}s30"), ("post-hoc Sink-Null", f"evalonly_sn1_r768a256s{s}s30")):
        d = paired(full, per_problem(run, 0, "dapo_heldout"))
        row[lab] = [100 * d["delta"], 100 * d["lo"], 100 * d["hi"]]
    f5["math"][f"seed {s}"] = row
# online vs ungated: DAPO held-out mean@4 at step 30 (training-time evals of the two runs; RESULTS.md (b) sections)
f5["math"]["seed 42"]["gated during training"] = [1.25, -1.30, 3.80]
f5["math"]["seed 7"]["gated during training"] = [0.65, -1.55, 2.90]
f5["math_note"] = "post-hoc: mean@8 eval-only on the same checkpoint; gated during training: mean@4 at step 30 vs the ungated run"
out["f5_method_vs_posthoc"] = f5

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(out, open(OUT, "w"), indent=1)
print("wrote", OUT)
