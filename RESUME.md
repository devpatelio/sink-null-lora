# RESUME: how to pick up this project and launch new runs

> **Updated 2026-12-03.** For the project narrative and current state, read docs/PROJECT_STORY.md. For the
> overnight log and rulings, read docs/OVERNIGHT_2026-12-02.md. This file stays the reference for environment, launch
> and stop/resume procedures. Current job state: runs/scheduler.log and scripts/experiments_nonoracle.json.


Read this first if you're a new agent or starting a fresh session. It covers how to run things on this node
and what has already gone wrong. For the research itself, see [`README.md`](README.md) (scope + experiment
plan E0–E7), [`RESULTS.md`](RESULTS.md), [`DESIGN_dynamic_groups.md`](DESIGN_dynamic_groups.md) and
[`RESEARCH_PROPOSAL.md`](RESEARCH_PROPOSAL.md).

_Last updated 2026-12-01 03:40 UTC._

---

## 1. Layout

| what | where |
|---|---|
| Project docs, scripts, patches | `/home/dev_patel/lora_research/` (root disk is ~98% full: put nothing big here) |
| Everything heavy (venvs, HF cache, data, runs, checkpoints) | `$LORA_ROOT = /mnt/work/dev_patel/lora_research/` |
| SkyRL main worktree (branch `lora-moe-diag`, base `38f9fc6c`) | `/home/dev_patel/lora_research/SkyRL` |
| SkyRL PR #1884 head worktree (`d45a7eb8`) | `$LORA_ROOT/src/SkyRL-pr1884` |
| Megatron-Bridge clone, for reading code across revisions | `$LORA_ROOT/src/Megatron-Bridge` |
| venvs | `$LORA_ROOT/venv/skyrl-megatron` (main: Bridge 7171584b, vLLM 0.33, torch 2.14), `$LORA_ROOT/venv/skyrl-megatron-pr1884` (Bridge 8e7077c6, vLLM 0.30, torch 2.13) |
| Data | `$LORA_ROOT/data/dapo/{dapo-train,dapo-heldout500,aime-2024-eval}.parquet` |
| Model | `$HF_HOME/hub/models--Qwen--Qwen3-30B-A3B-Base` |
| Runs | `$LORA_ROOT/runs/<name>/` plus `$LORA_ROOT/runs/<name>.log`. The queue log is `$LORA_ROOT/runs/scheduler.log` |

**Local SkyRL changes are NOT committed.** They're also saved as patches so a fresh checkout can be restored:
- `patches/skyrl_main_38f9fc6c.patch`. Apply it with `git apply` on SkyRL `38f9fc6c`. Contents:
  - route stats;
  - adapter snapshots;
  - the expert-split recorder;
  - W&B / port / env-var forwarding to Ray;
  - relaxed validation for routes without replay.
- `patches/skyrl_pr1884_d45a7eb8.patch`. Port and W&B forwarding only.

## 2. Environment (every command)

Everything runs inside the docker container `skyrl-lora`. The host's glibc 2.31 is too old for the wheels.

```bash
sudo docker exec skyrl-lora bash -c 'source /home/dev_patel/lora_research/env.sh; cd /home/dev_patel/lora_research/SkyRL; uv run --no-sync --extra megatron python ...'
```

- `env.sh` sets the caches, `UV_PROJECT_ENVIRONMENT`, `CUDA_HOME`, the forward-compat libcuda, `HOME`, `TMPDIR`, the Ray tmp
  dir, `VLLM_ALLREDUCE_USE_FLASHINFER=0` and `ulimit -c 0`. Each of these is there for a reason; see the memory notes.
- Always use `uv run --no-sync`. A plain `uv sync` would rebuild the venv.
- Container PIDs differ from host PIDs. `nvidia-smi --query-compute-apps` shows **host** PIDs.
- W&B: entity `devpatelio`, project `moe_lora_dapo_math`. The key is in `.wandb_key`.

## 3. Launching runs

**One run:** `scripts/run_dapo_arm.sh`, DAPO-Math, Qwen3-30B-A3B-Base, experts-only LoRA.

- **Required env:** `ARM` (`shared | per_expert_norm | per_expert | shared_outer`), `RANK`, `SEED`, `NGPUS`, `RUN_NAME`.
- **Optional env (defaults are the original runs' settings):**

  | group | variables (default) |
  |---|---|
  | training | `STEPS` (60), `LR` (1e-4), `ALPHA` (32), `TRAIN_BS` (32), `MINI_BS` (16), `WARMUP` (5), `EPOCHS` (1), `EVAL_INTERVAL` (10) |
  | checkpoints | `CKPT_INTERVAL` (-1 = off), `RESUME_MODE` (null), `MAX_CKPTS` (1) |
  | other | `EXTRA` (extra hydra overrides), `PROJECT` |
  | alternate checkout | `SKYRL_DIR` and `VENV`, e.g. for the PR #1884 worktree |
  | set by the scheduler | `JOB_LOCAL_RAY=1` (private Ray), `CUDA_VISIBLE_DEVICES` |

- **Fixed regime:** 32 prompts × 16 samples, max response 4096 tokens, EP = `NGPUS`, vLLM TP = `NGPUS`,
  `merge_lora=true`, held-out-500 + AIME mean@4 eval.
- **Parameter budget:** shared r768 = per-expert-norm r48 (6 per expert) ≈ 235.9M; shared-outer r16 = 229.6M.
  Count with `scripts/count_lora_params.py`.

**The queue:** `scripts/scheduler_pinned.py <config.json> [--hold GPUS:PID ...]`. Run it inside the container,
detached, with `nohup`.

- **GPU pinning:** each job gets `CUDA_VISIBLE_DEVICES` and its own private local Ray instance. There's no shared Ray head.
- **Packing:** jobs pack in listed order (first fit, no skipping ahead).
- **Job fields:** `ngpus`, `steps`, `alpha`, `lr`, `seed`, `eval_interval`, `ckpt_interval`, `resume_mode`, `extra`,
  `env: {}` and `requires` (a gate file that must exist before the job starts).
- **Restarts and failures:** jobs with `runs/<name>/DONE` are skipped, so restarting is safe. A failed job is retried
  once.
- **Holds:** `--hold 0,1,2,3:<pid>` keeps those GPUs reserved until that PID exits (zombies count as exited).
- **Restrict GPUs** with `ALLOWED_GPUS=4,5,6,7`.
- Use 4 GPUs per run for comparability with all results so far. 2-GPU runs have never been tested.

**Optional logging (all off by default):**

| what | how | output |
|---|---|---|
| Routing load per step (counts per sample per layer and expert, reward, GRPO advantage, prompt group). Routes are logged, then dropped; there is **no** router replay | `EXTRA="generator.inference_engine.enable_return_routed_experts=true"` | `exports/route_stats/step_*.npz` and `routing/*` in W&B |
| LoRA tensors every N steps (+ step 0), per rank | `env SKYRL_ADAPTER_SNAPSHOT_INTERVAL=N` | `exports/adapter_snapshots/step_*/rank_*.pt`. About 0.5–4 GB per snapshot step |
| Per-call expert row counts and dispatch path (grouped vs per-expert loop) | `env SKYRL_RECORD_EXPERT_SPLITS=<dir>` | `<dir>/rank*_part*.npz`, flushed at each snapshot |
| Checkpoints | `ckpt_interval: 5`, `resume_mode: "latest"` | `ckpt/`. About 3–4 GB for the 236M arms, 25 GB for per-expert r48 (1.9B) |

## 4. Stop / resume (tested 2026-12-01)

1. **Kill the scheduler first,** with `kill -9` on its python PID and then its uv parent. Otherwise it retries the jobs
   you kill.
2. **Stop each job:** `scripts/stop_job.sh <job root pid> <gpu list>`. This sends SIGTERM to the process tree, waits
   45 s, sends SIGKILL to survivors, then waits until those GPUs have no processes. Never run `ray stop`: it is
   node-wide and kills every job.
3. **Resume:** relaunch `scheduler_pinned.py` with the same config. Jobs that aren't DONE restart and log
   `Resuming from global_step: N`. You lose at most `ckpt_interval` steps plus about 5 min of startup.

If a chain or orchestrator bash script is running, kill **it** before its scheduler. Otherwise it moves on to its next
command (some old chains ran `ray_up.sh`, which does `ray stop --force`).

## 5. Things that broke before (each cost a run)

- **Ray workers take their venv from whoever started Ray.** Never attach a job from another venv to someone else's Ray
  head. The pinned scheduler (private Ray per job) avoids this.
- **Port race:** two jobs starting together can both grab the vLLM router's Prometheus port 29000. The scheduler
  staggers launches by 90 s.
- **Routes without replay:** `enable_return_routed_experts` without router replay used to fail config validation.
  It's patched locally.
- **Short runs:** a run needs more than `WARMUP` (5) optimizer updates in total (steps × 2 at these batch sizes).
  Otherwise Megatron raises `lr_warmup_steps < lr_decay_steps`.
- **Profiler memory:** `torch.profiler` on 4 Megatron ranks writes about 30 GB of JSON per rank. The host-RAM spike made
  Ray's memory monitor kill workers of **other** jobs on the node. Profile 1 rank, or use `export_type=stacks`.
- **Zombies:** the container's PID 1 (`sleep infinity`) never reaps orphans, so killed jobs become zombies.
  `kill -0` succeeds on zombies; check the `Z` state instead.
- **Multiples of 8:** rank-6 per-expert LoRA (r48 normalized) **always** uses Bridge's per-expert Python loop, because
  bf16 `grouped_mm` needs every dimension to be a multiple of 8. Padded grouped_mm is about 12–13× faster per call
  (`results/rank6_padding_replay.md`). Shared-outer rank must be a multiple of 8.
- **Scale confound:** under Adam the update size scales as **α/√r**, not α/r. This was verified to within 0.3% on
  snapshots (RESULTS.md, "Update 2026-12-01"). With α fixed, shared r768 takes an 11× smaller step than per-expert r6.
  Match α/√r when comparing layouts. Don't compare raw ΔW_e across independently initialized experts: the random A_e
  makes them orthogonal by construction.
- **Ray tmp:** the Ray tmp dir is `/tmp/r` (a symlink into `$LORA_ROOT/ray-tmp`) because Unix socket paths must be
  under 107 chars.
- **Old version-check runs:** they attached to a shared Ray head started by `scripts/ray_up.sh`. That head (PR venv,
  port 6390) may still be up and idle; leave it alone.

## 6. State at last update

- **Done:**
  - 9 DAPO runs on main (RESULTS.md).
  - PR #1884 per-expert (60 steps) and PR #1884 shared (re-run; it resumed from a checkpoint after an OOM kill).
  - Smoke test plus stop/resume test.
  - Rank-6 capture and replay.
- **Queue (PAUSED by the user, 2026-12-01; resume only when told):** `scripts/experiments_q8d.json`. It has 10 runs ×
  30 steps on 4 GPUs each, with route stats, snapshots every 5 steps and checkpoints every 5 steps.
  - **Done:** e2_perexp.
  - **Resume from checkpoint:** e2_shared r768 α32 (at step 10).
  - **Not started:**
    - E3: shared r768 α362 and α256.
    - E4: per_expert r48 and shared r48, α32, seeds 42 and 7.
    - Matched controls: shared r48 α90 and shared_outer r16 α52.
  - **Removed:** e3 α128. Its step-5 checkpoint is still on disk.
  - The pre-change config is backed up at `$LORA_ROOT/runs/experiments_q8d.backup_pre_rslora.json`.
  - **Expected time:** two runs at a time, about 1.3 h each, so roughly 6–7 h for the whole queue.
- **Early findings** (E2 per-expert, one run, plus snapshot/route checks in `RESULTS.md`):
  - The PR #1884 code does not flip the layout ordering (`50.35%` per-expert vs `43.45%` shared at step 60).
  - Routing load is heavily skewed (Gini `0.540`; top 20% of experts carry `53.6%` of tokens) and drifts with the router frozen: per-layer total variation `0.21` vs `0.05` step-to-step noise; experts below `0.1×` mean load grow from `9–10%` to `25–27%`. Early-vs-late Spearman correlation is `0.909` (steps 1–5 vs 26–30).
  - `corr(load, |advantage|-weighted load) = 0.9887` (min `0.9838` across all 48 layers), so advantage weighting is not a distinct allocation signal from raw load on this task. 28–41% of samples have zero GRPO advantage.
- **Agreed plan:** finish the paused `experiments_q8d.json` gate (E2–E4 + `α/√r ≈ 13` matched controls), then **pause** and branch on the outcome before writing Bridge kernels or dynamic allocators:
  - **Case 1 (capacity cliff):** if `shared r48 α90` (`14.75M`) ties the `236M` arms, `236M` DAPO is above the RL capacity cliff → move to a tight-budget DAPO regime starting around **`~40M` params** (`r=1`/expert is `39.3M`) before testing allocation or grouping.
  - **Case 2 (outer-only sharing):** if `per_expert r6` beats `shared r768 α256/362` and `shared_outer r16 α52` matches `per_expert` → outer-only sharing explains the gap; pursue factor-aware / heterogeneous `shared_outer` (with `α/√r` per-tier scaling) + padded `grouped_mm`, and skip full-matrix grouping.
  - **Case 3 (private wins both):** if `per_expert r6` beats both `shared` and `shared_outer` at matched `α/√r` → integrate padded rank-6 `grouped_mm` into Bridge and run the **D1 common-coordinate gradient probe** on the saved E4 `shared_r48` checkpoints before building any grouping kernel.

## 7. Analysis helpers

- `scripts/analyze.py` and `scripts/make_report.py`: eval/train curves → `results/`.
- Eval curves: `runs/<name>/exports/dumped_evals/global_step_*_evals/aggregated_results.jsonl`. The key metric is
  `eval/dapo_heldout/mean_positive_reward`. AIME (30 problems) is too noisy to rank arms on.
- `scripts/replay_rank_padding.py` and `scripts/probe_rank_padding.py`: rank-padding kernel benchmarks.
