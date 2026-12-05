"""Post-hoc gate accuracy check (experiments_gate_evalonly.json): paired per-problem mean@8 on DAPO held-out 500 and AIME24,
each gate vs the ungated adapter (same checkpoint, same seed). Exploratory (Tier 1b follow-up)."""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_stagec import per_problem, paired  # noqa: E402

OUT = "/home/dev_patel/lora_research/results/offline_diag/evalonly_gates.json"
REF = "evalonly_full_e4s42s30"
rep = {}
D = f"/mnt/work/dev_patel/lora_research/runs/{REF}/exports/dumped_evals/global_step_0_evals"
SRCS = [os.path.basename(f)[:-6] for f in glob.glob(f"{D}/*.jsonl") if "aggregated" not in f]
for g in ("costx2", "costx4", "top32"):
    run = f"evalonly_{g}_e4s42s30"
    for src in SRCS:
        b, a = per_problem(REF, 0, src), per_problem(run, 0, src)
        if b and a:
            rep[f"{g}|{src}"] = paired(b, a)
for src in SRCS:
    b = per_problem(REF, 0, src)
    if b:
        rep[f"full|{src}"] = {"acc": sum(b.values()) / len(b), "n": len(b)}
json.dump(rep, open(OUT, "w"), indent=1)
for k, v in rep.items():
    print(k, {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()})
