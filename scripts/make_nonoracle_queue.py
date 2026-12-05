"""Write experiments_nonoracle.json (pre-registration: last section of docs/superpowers/specs/2026-12-02-sensitivity-probe.md).
Usage: python make_nonoracle_queue.py <pre-registered mask: rand|s5> [extra exploratory masks at α125 ...]
Order: P s7 first (mask-independent; makes P 2-seed), then non-oracle gate α125 s42/s7, then α90 s42/s7. 4 GPUs each."""
import json
import sys

name = sys.argv[1]
gate = f"/home/dev_patel/lora_research/results/gates/nonoracle_{name}_wikix2.npz"
base = {"script": "/home/dev_patel/lora_research/scripts/run_dapo_arm.sh", "rank": 48, "lr": 0.0001, "ngpus": 4,
        "steps": 30, "eval_interval": 10, "extra": "generator.inference_engine.enable_return_routed_experts=true",
        "ckpt_interval": 5, "resume_mode": "latest"}
jobs = [dict(base, name="e2_perexp_r48n_a32_s7", arm="per_expert_norm", alpha=32, seed=7,
             env={"SKYRL_ADAPTER_SNAPSHOT_INTERVAL": "5"})]
def gated(mask, alpha, seed):
    g = f"/home/dev_patel/lora_research/results/gates/nonoracle_{mask}_wikix2.npz"
    return dict(base, name=f"gate_{mask}x2_r48_a{alpha}_s{seed}", arm="shared", alpha=alpha, seed=seed,
                env={"SKYRL_ADAPTER_SNAPSHOT_INTERVAL": "5", "SKYRL_MOE_LORA_GATE": g})


extra = sys.argv[2:]  # exploratory extra masks run at α125 only (not pre-registered), e.g. rand
jobs += [gated(name, 125, s) for s in (42, 7)]
jobs += [gated(m, 125, s) for m in extra for s in (42, 7)]
jobs += [gated(name, 90, s) for s in (42, 7)]
out = {"_comment": f"2026-12-03 non-oracle wiki-only Fisher gate ({name}) at α125/α90 x seeds 42/7 + P s7 (2nd P seed).",
       "phases": [{"name": "nonoracle", "jobs": jobs}]}
json.dump(out, open("/home/dev_patel/lora_research/scripts/experiments_nonoracle.json", "w"), indent=1)
print([j["name"] for j in jobs])
