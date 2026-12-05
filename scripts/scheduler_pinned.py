"""GPU-pinned job queue: each job gets specific GPU ids and its own private local Ray instance.

Unlike scheduler.py, jobs do NOT attach to a shared Ray head. Each job runs with
CUDA_VISIBLE_DEVICES=<its GPUs> and RAY_ADDRESS=local (set in run_dapo_arm.sh via JOB_LOCAL_RAY=1).
This means:
  * jobs from different venvs/checkouts can share the node (Ray workers inherit the job's venv), and
  * a job can start as soon as any GPUs free up, including GPUs released by processes this scheduler
    did not start (--hold GPU_IDS:PID waits for PID to exit before using those GPUs).

Phases from the config run in order. Within a phase, jobs are packed onto free GPUs in listed order
(first fit, never skipping ahead of a job that doesn't fit). A job with "requires": <path> waits until that file exists. A job with runs/<name>/DONE is skipped.

Usage: python scheduler_pinned.py experiments.json [--hold 0,1,2,3:164957] [--hold 4,5,6,7:181934]
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scheduler import RUNS, MAX_ATTEMPTS, eval_curve, final_acc, log  # noqa: E402

TOTAL_GPUS = int(os.environ.get("TOTAL_GPUS", 8))
# Restrict the scheduler to a subset of GPUs, e.g. ALLOWED_GPUS=4,5,6,7 (others are left untouched).
ALLOWED_GPUS = [int(g) for g in os.environ.get("ALLOWED_GPUS", ",".join(map(str, range(TOTAL_GPUS)))).split(",")]
STAGGER_S = int(os.environ.get("STAGGER_S", 90))  # avoid startup port races (vLLM router prometheus port)
PORT_BASE = 21000
FIRST_SLOT = int(os.environ.get("FIRST_SLOT", 2))  # vLLM port windows 21000/22000 belong to jobs started by the old scheduler


def pid_alive(pid: int) -> bool:
    # A zombie counts as dead: the container's PID 1 (sleep infinity) never reaps orphans, and kill(pid, 0)
    # succeeds on zombies.
    try:
        with open(f"/proc/{pid}/stat") as f:
            if f.read().rsplit(")", 1)[1].split()[0] == "Z":
                return False
    except FileNotFoundError:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def launch(job, gpus, slot):
    out = RUNS / job["name"]
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(
        MODEL=job.get("model", ""), ARM=job["arm"], RANK=str(job["rank"]), LR=str(job["lr"]),
        SEED=str(job["seed"]), NGPUS=str(job["ngpus"]), RUN_NAME=job["name"],
        STEPS=str(job.get("steps", 100)), WANDB_RUN_GROUP=job["phase"],
        EXTRA=job.get("extra", ""), ALPHA=str(job.get("alpha", 32)),
        TRAIN_BS=str(job.get("train_bs", 32)), MINI_BS=str(job.get("mini_bs", 16)),
        WARMUP=str(job.get("warmup", 5)), EPOCHS=str(job.get("epochs", 1)),
        EVAL_INTERVAL=str(job.get("eval_interval", 10)),
        CKPT_INTERVAL=str(job.get("ckpt_interval", -1)), RESUME_MODE=str(job.get("resume_mode", "null")),
        SKYRL_VLLM_START_PORT=str(PORT_BASE + 1000 * slot),
        CUDA_VISIBLE_DEVICES=",".join(str(g) for g in gpus),
        JOB_LOCAL_RAY="1",
    )
    env.update(job.get("env", {}))
    logf = open(RUNS / f"{job['name']}.log", "a")
    p = subprocess.Popen(["bash", job["script"]], env=env, stdout=logf, stderr=subprocess.STDOUT)
    log(f"START {job['name']} gpus={gpus} slot={slot} pid={p.pid}")
    return p


def main(cfg_path, holds):
    cfg = json.loads(Path(cfg_path).read_text())
    held = {}  # pid -> set(gpus) not ours to use until pid exits
    for pid, gpus in holds:
        held[pid] = set(gpus)
        log(f"HOLD gpus={sorted(gpus)} until pid {pid} exits")
    for phase in cfg["phases"]:
        jobs = [dict(j, phase=phase["name"]) for j in phase["jobs"]]
        log(f"=== phase {phase['name']}: {len(jobs)} jobs (pinned scheduler)")
        pending = [j for j in jobs if not (RUNS / j["name"] / "DONE").exists()]
        for j in jobs:
            if j not in pending:
                log(f"SKIP {j['name']} (DONE)")
        running = {}  # name -> (proc, job, gpus, slot)
        attempts = {}
        while pending or running:
            for pid in [p for p in held if not pid_alive(p)]:
                log(f"RELEASE gpus={sorted(held[pid])} (pid {pid} exited)")
                del held[pid]
            busy = set().union(*held.values()) if held else set()
            for _, _, g, _ in running.values():
                busy |= set(g)
            free = [g for g in ALLOWED_GPUS if g not in busy]
            gate = pending[0].get("requires") if pending else None
            gate_ok = gate is None or Path(gate).exists()
            if pending and gate_ok and len(free) >= pending[0]["ngpus"]:
                j = pending.pop(0)
                n = j["ngpus"]
                gpus = free[:n]
                used_slots = {s for *_, s in running.values()}
                slot = min(s for s in range(FIRST_SLOT, FIRST_SLOT + TOTAL_GPUS + 1) if s not in used_slots)
                attempts[j["name"]] = attempts.get(j["name"], 0) + 1
                running[j["name"]] = (launch(j, gpus, slot), j, gpus, slot)
                time.sleep(STAGGER_S)
                continue
            for name, (p, j, _, _) in list(running.items()):
                rc = p.poll()
                if rc is None:
                    continue
                del running[name]
                if rc == 0:
                    (RUNS / name / "DONE").write_text(json.dumps(eval_curve(name)))
                    log(f"DONE {name} rc=0 evals={eval_curve(name)}")
                elif attempts[name] < MAX_ATTEMPTS:
                    log(f"FAIL {name} rc={rc}; retrying (attempt {attempts[name] + 1})")
                    pending.insert(0, j)
                else:
                    (RUNS / name / "FAILED").write_text(str(rc))
                    log(f"FAILED {name} rc={rc} after {attempts[name]} attempts (final acc {final_acc(name)})")
            time.sleep(15)
    log("=== all phases finished (pinned scheduler)")


if __name__ == "__main__":
    args = sys.argv[1:]
    cfg_path = args[0]
    holds = []
    for i, a in enumerate(args):
        if a == "--hold":
            gpus, pid = args[i + 1].split(":")
            holds.append((int(pid), [int(g) for g in gpus.split(",")]))
    main(cfg_path, holds)
