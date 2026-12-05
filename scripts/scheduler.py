"""GPU-packing job queue for the MoE-LoRA diagnostics.

Runs inside the skyrl-lora container. Jobs attach to the shared Ray head (scripts/ray_up.sh),
so the scheduler only has to keep sum(ngpus of running jobs) <= TOTAL_GPUS.

Phases (from experiments.json) run in order; a phase starts when every job of the previous
phase has finished. A phase may use "lr": "BEST_COMMON_LR:<phase>" which is resolved after
<phase> finishes to the LR whose arms have the highest mean final eval accuracy.

Idempotent: a job whose runs/<name>/DONE exists is skipped, so the scheduler can be restarted.
Usage: python scheduler.py experiments.json
"""

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/mnt/work/dev_patel/lora_research")
RUNS = ROOT / "runs"
RUN_ARM = "/home/dev_patel/lora_research/scripts/run_arm.sh"
TOTAL_GPUS = int(os.environ.get("TOTAL_GPUS", 8))
MAX_ATTEMPTS = 2


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(RUNS / "scheduler.log", "a") as f:
        f.write(line + "\n")


def eval_curve(name):
    """{step: accuracy} from SkyRL's dumped eval aggregates."""
    d = RUNS / name / "exports" / "dumped_evals"
    out = {}
    if not d.exists():
        return out
    for sub in d.glob("global_step_*_evals"):
        step = int(sub.name.split("_")[2])
        f = sub / "aggregated_results.jsonl"
        if f.exists():
            m = json.loads(f.read_text().splitlines()[0])
            acc = next((v for k, v in m.items() if k.endswith("avg_score")), None)
            if acc is None:
                acc = next((v for k, v in m.items() if "pass_at_1" in k or "mean_reward" in k), None)
            out[step] = acc
    return dict(sorted(out.items()))


def final_acc(name, last_n=2):
    c = [v for v in eval_curve(name).values() if v is not None]
    return statistics.mean(c[-last_n:]) if c else None


def resolve_lr(spec, done_jobs):
    if not str(spec).startswith("BEST_COMMON_LR:"):
        return spec
    phase = spec.split(":", 1)[1]
    by_lr = {}
    for j in done_jobs:
        if j["phase"] == phase:
            a = final_acc(j["name"])
            if a is not None:
                by_lr.setdefault(j["lr"], []).append(a)
    if not by_lr:
        raise RuntimeError(f"no results to resolve {spec}")
    scores = {lr: statistics.mean(v) for lr, v in by_lr.items()}
    best = max(scores, key=scores.get)
    log(f"resolved {spec}: per-LR mean final acc {scores} -> {best}")
    return best


def launch(job, slot):
    out = RUNS / job["name"]
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(
        MODEL=job.get("model", ""), ARM=job["arm"], RANK=str(job["rank"]), LR=str(job["lr"]),
        SEED=str(job["seed"]), NGPUS=str(job["ngpus"]), RUN_NAME=job["name"],
        STEPS=str(job.get("steps", 100)), WANDB_RUN_GROUP=job["phase"],
        EXTRA=job.get("extra", ""),
        ALPHA=str(job.get("alpha", 32)),
        TRAIN_BS=str(job.get("train_bs", 32)), MINI_BS=str(job.get("mini_bs", 16)),
        WARMUP=str(job.get("warmup", 5)), EPOCHS=str(job.get("epochs", 1)),
        EVAL_INTERVAL=str(job.get("eval_interval", 10)),
        # Unique vLLM port window per concurrently running job (above Ray's 10002-19999 worker range).
        SKYRL_VLLM_START_PORT=str(21000 + 1000 * slot),
    )
    env.update(job.get("env", {}))  # per-job overrides, e.g. SKYRL_DIR / VENV for the PR #1884 rerun
    logf = open(RUNS / f"{job['name']}.log", "a")
    p = subprocess.Popen(["bash", job.get("script", RUN_ARM)], env=env, stdout=logf, stderr=subprocess.STDOUT)
    log(f"START {job['name']} ({job['ngpus']} GPU, lr={job['lr']}, slot={slot}, pid={p.pid})")
    return p


def main(cfg_path):
    cfg = json.loads(Path(cfg_path).read_text())
    done_jobs = []
    for phase in cfg["phases"]:
        jobs = []
        for j in phase["jobs"]:
            j = dict(j, phase=phase["name"])
            j["lr"] = resolve_lr(j["lr"], done_jobs)
            j["name"] = j["name"].format(lr=j["lr"])
            jobs.append(j)
        log(f"=== phase {phase['name']}: {len(jobs)} jobs")
        pending = [j for j in jobs if not (RUNS / j["name"] / "DONE").exists()]
        for j in jobs:
            if j not in pending:
                log(f"SKIP {j['name']} (DONE)")
        running = {}  # name -> (proc, job, slot)
        attempts = {}
        while pending or running:
            used = sum(j["ngpus"] for _, j, _ in running.values())
            for j in list(pending):
                if used + j["ngpus"] <= TOTAL_GPUS:
                    attempts[j["name"]] = attempts.get(j["name"], 0) + 1
                    busy = {sl for _, _, sl in running.values()}
                    slot = min(set(range(TOTAL_GPUS)) - busy)
                    running[j["name"]] = (launch(j, slot), j, slot)
                    pending.remove(j)
                    used += j["ngpus"]
                    time.sleep(20)  # stagger startups (model load / vLLM init contention)
            for name, (p, j, _) in list(running.items()):
                rc = p.poll()
                if rc is None:
                    continue
                del running[name]
                acc = final_acc(name)
                if rc == 0:
                    (RUNS / name / "DONE").write_text(json.dumps(eval_curve(name)))
                    log(f"DONE {name} rc=0 evals={eval_curve(name)}")
                elif attempts[name] < MAX_ATTEMPTS:
                    log(f"FAIL {name} rc={rc}; retrying (attempt {attempts[name] + 1})")
                    pending.insert(0, j)
                else:
                    (RUNS / name / "FAILED").write_text(str(rc))
                    log(f"FAILED {name} rc={rc} after {attempts[name]} attempts (final acc {acc})")
            time.sleep(15)
        done_jobs.extend(jobs)
    log("=== all phases finished")


if __name__ == "__main__":
    main(sys.argv[1])
