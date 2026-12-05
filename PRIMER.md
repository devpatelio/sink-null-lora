# MoE-LoRA layouts under a fixed parameter budget — DAPO-math GRPO diagnostics

This directory holds (1) a high-level primer on the pieces you need to reason about
*where* LoRA capacity should go inside a Mixture-of-Experts model during RL, and
(2) a set of small, reproducible diagnostic runs (Megatron + SkyRL, DAPO/GRPO on DAPO-Math-17k
with Qwen3-30B-A3B-Base) that compare the three static layouts Megatron-Bridge offers today. These runs are the
baseline that any **dynamic, budget-aware allocation** method has to beat.

- Results and analysis: [`RESULTS.md`](RESULTS.md) (all 4 DAPO runs complete)
- W&B: [`devpatelio/moe_lora_dapo_math`](https://wandb.ai/devpatelio/moe_lora_dapo_math) (main), [`devpatelio/moe_lora_gsm8k_diag`](https://wandb.ai/devpatelio/moe_lora_gsm8k_diag) (stopped GSM8K pilot)
- Code: `scripts/` (launchers, param counter, scheduler), SkyRL worktree in `SkyRL/` (upstream `main` @ `38f9fc6c`)

---

## 1. Background

### 1.1 Mixture-of-Experts (MoE) MLPs

In an MoE transformer, each layer's MLP is replaced by `E` independent "expert" MLPs plus a
router. For each token, the router picks the top-`k` experts and the MLP output is the
gate-weighted sum of those `k` experts' outputs.

```
              ┌──────── router: softmax(W_r x) → top-k ───────┐
 token x ───► │  expert 1   expert 2   ...   expert E          │ ──► Σ_i g_i · expert_i(x)
              └─ only k of E experts run for this token ───────┘
```

Each expert is a gated MLP with two weight matrices that Megatron calls:

| Megatron name | HF name            | shape (in → out)          | role |
|---------------|--------------------|---------------------------|------|
| `linear_fc1`  | `gate_proj`+`up_proj` (fused) | `d_model → 2·d_ff`  | "outer" input side |
| `linear_fc2`  | `down_proj`        | `d_ff → d_model`          | "outer" output side |

Models used here:

| model | total / active | layers | experts `E` | top-`k` | `d_model` | expert `d_ff` |
|---|---|---|---|---|---|---|
| OLMoE-1B-7B-0125-Instruct | 7B / 1.3B | 16 | 64 | 8 | 2048 | 1024 |
| Qwen3-30B-A3B | 30B / 3B | 48 | 128 | 8 | 2048 | 768 |

Key consequence: **each expert sees only ≈ k/E of the tokens** (1/8 for OLMoE, 1/16 for
Qwen3-30B-A3B, before load imbalance). Anything trained per expert gets a fraction of the signal.

### 1.2 LoRA

LoRA freezes a weight `W ∈ R^{out×in}` and learns a low-rank update:

```
W' = W + (α / r) · B A        A ∈ R^{r×in} (lora_A, "in"),  B ∈ R^{out×r} (lora_B, "out")
```

- `B` is zero-initialized, so training starts exactly at the base model.
- Trainable params per adapted matrix: `r · (in + out)`.
- `α / r` is the scaling. We hold **α = 32 fixed** across all runs (the "LoRA Without
  Regret" convention). With the `1/r` factor the optimal learning rate is roughly
  rank-independent, which is what makes a fixed-LR comparison across very different
  ranks reasonable. We still sweep LR as a check, because the layouts below differ in
  effective scale by up to 64×.

Thinking Machines' "LoRA Without Regret" found that for **RL** even very low rank is
enough on dense models, because an RL episode carries only O(1) bits of signal per
episode. Whether that holds for adapters split across MoE experts is an open question,
and it is what these diagnostics probe.

### 1.3 Three ways to put LoRA on MoE experts (Megatron-Bridge knobs)

All three are set through SkyRL config and map 1:1 to `megatron.bridge.peft.lora.LoRA(...)`:

| layout | SkyRL flags | what is trained (per layer) |
|---|---|---|
| **Shared** | `lora.share_expert_adapters=true` (default) | **one** `A,B` pair for fc1 and one for fc2, used by *every* expert |
| **Per-expert** | `lora.share_expert_adapters=false` (+ `normalize_moe_lora=true` to use rank `r/k`) | a separate `A_e,B_e` per expert |
| **Shared-outer** | `megatron_config.lora_config.experts_shared_outer_loras=true` | fc1 `A` and fc2 `B` shared; fc1 `B_e` and fc2 `A_e` per expert |

```
            fc1 (d → 2·d_ff)                         fc2 (d_ff → d)
Shared:     x ─A─► r ─B─► Δ   (same for all e)       h ─A─► r ─B─► Δ   (same for all e)
Per-expert: x ─A_e─► r ─B_e─► Δ                      h ─A_e─► r ─B_e─► Δ
Shared-out: x ─A (shared)─► r ─B_e─► Δ               h ─A_e─► r ─B (shared)─► Δ
```

The "outer" matrices touch `d_model` (the residual stream, which all experts share). The
"inner" ones touch the expert's own `d_ff` space. Shared-outer is the contract SGLang
serves natively (`experts_shared_outer_loras`). It was added to SkyRL in
[NovaSky-AI/SkyRL#1884](https://github.com/NovaSky-AI/SkyRL/pull/1884).

`normalize_moe_lora=true` just sets the expert rank to `rank // top_k`. Since a token
passes through `k` experts, the per-token rank then matches a dense model of rank `rank`.
It changes rank only, not layout: `per_expert` at rank 4 and `per_expert_norm` at rank 32
build bit-identical modules (verified with `scripts/count_lora_params.py`).

**Expert parallelism (EP) does not change the parameter count.** At the pinned
Megatron-Bridge rev (`c4067f50`), shared expert adapters (and the shared side of
shared-outer) are tagged `expert_parallel_replicated`: they are broadcast from EP rank 0
at init, and their gradients are all-reduced across EP every step
(`finalize_model_grads_with_expert_adapter_sync`, which SkyRL installs). A "shared"
adapter is therefore truly global even at EP=8. (SkyRL's config docstring "shared
across local experts" describes the vLLM export, which replicates it per expert.)

### 1.4 Equal-parameter budgets

Per layer, with `D = d_model`, `F = d_ff`, `E` experts:

| layout | params / layer |
|---|---|
| shared, rank `r` | `r·(D + 2F) + r·(F + D)` = `r·(2D + 3F)` |
| per-expert, rank `e` | `E · e·(2D + 3F)` |
| shared-outer, rank `s` | `s·2D` (shared) `+ E · s·3F` (per expert) |

So **shared rank = E × per-expert rank** gives exactly the same count. The ranks below were
verified empirically by instantiating the real Bridge modules
(`scripts/count_lora_params.py`, outputs in `/mnt/work/dev_patel/lora_research/budgets/`):

| model | shared | per-expert (normalized) | shared-outer |
|---|---|---|---|
| Qwen3-30B-A3B (48 L, E=128) | r=768 → **235.93M** | r=48 → 6/expert → **235.93M** | r=16 → **229.64M** |
| OLMoE-1B-7B (16 L, E=64) | r=448 → **51.38M** | r=56 → 7/expert → **51.38M** | r=16 → **51.38M** |

**Constraint:** the shared-outer rank must be a **multiple of 8** in bf16. Its per-expert side
runs through `torch._grouped_mm`, which needs 16-byte-aligned strides. A first OLMoE budget with
shared-outer r=9 crashed with `strides should be multiple of 16 bytes`. The OLMoE budget was
therefore chosen so that all three arms are *exactly* equal with shared-outer r=16.
(Per-expert uses TE's grouped GEMM and runs fine at rank 7.)

The Qwen3 row reproduces the preliminary DAPO-math comparison from the SkyRL#1884 thread
(shared r768 > per-expert r48 > shared-outer r16 at step 50/100).

### 1.5 Why layouts might differ under RL (the hypotheses being tested)

1. **Rank per token.** A token passes through the full rank-`r` shared adapter in each of its
   `k` experts (same subspace). With per-expert adapters it reaches `k` different rank-`e`
   adapters, so effective per-token rank is at most `k·e`.
2. **Signal per adapter.** A shared adapter gets gradient from every routed token. A
   per-expert adapter gets ≈ `k/E` of them, so its gradient is noisier. GRPO gradients are
   already high-variance.
3. **Scale (a confound to keep in mind).** With α fixed at 32, `α/r` differs by arm: on
   Qwen3-30B-A3B it is 0.042 for shared r768, 2.0 for shared-outer r16, and 5.33 for
   per-expert (rank 6 per expert), a 128× spread in how hard each unit of `B·A` pushes. Under
   Adam the `1/r` parametrization largely, but not entirely, absorbs this. At one fixed LR, a
   gap between arms can therefore reflect scale as well as layout. A scale-matched run
   (α = rank, so α/r = 1 for every arm) is the natural follow-up
   (`scripts/experiments_ablation.json` has an OLMoE version).

### 1.6 GRPO (what the RL loop does)

For each prompt we sample `G = 8` completions. Reward is 1 if the extracted `#### <answer>`
matches the reference, else 0. Each completion's advantage is `(R_i − mean_G R) / std_G R`.
The policy gradient is the PPO-clip objective on those advantages (one update epoch, so it
is near on-policy). There is no KL penalty and no critic. A prompt whose group is all-correct
or all-wrong contributes zero gradient, so learning signal concentrates on prompts the model
sometimes solves.

### 1.7 Where this leads (dynamic allocation)

The static layouts are the corners of a design space: *all budget shared ↔ all budget per
expert*. The proposed method moves budget between a shared head and per-expert heads during
training based on RL signal. The diagnostics here establish (a) how far apart the corners
are on a cheap, well-known benchmark, (b) how sensitive that ordering is to LR and seed, and
(c) per-expert routing load, which is the natural input to an allocation rule.

---

## 2. Main experiment: DAPO-math (Qwen3-30B-A3B-Base)

This is the setting of the preliminary comparison in the SkyRL#1884 thread: DAPO-Math-17k,
Qwen3-30B-A3B-Base, LoRA on the expert MLPs only, about 236M params per arm.
Launcher: `scripts/run_dapo_arm.sh`. Queue: `scripts/experiments_dapo.json`.

| | |
|---|---|
| model | Qwen3-30B-A3B-**Base** (step-0 accuracy ≈ 0 on AIME, ≈ 8% on DAPO problems, so there is lots of headroom) |
| recipe | SkyRL `examples/train/megatron/run_megatron_dapo_qwen3_30b_a3b_lora.sh` (the DAPO recipe), scaled to one node |
| algorithm | DAPO: GRPO advantages (std-normalized), dual-clip PPO with clip-higher (ε 0.2 / 0.28, c = 10), token-mean loss, soft overlong penalty + overlong filtering, token-level TIS (cap 2), no KL |
| rollouts | 32 prompts × 16 samples / step (recipe: 512 × 16), T = 1.0, max 4096 new tokens (recipe 8192), overlong buffer 1024 |
| optimizer | Adam, **lr 1e-4 for every arm** (no sweep), 5 warmup steps, wd 0.1, grad-clip 1.0, 2 mini-batches / step |
| LoRA | expert `linear_fc1`/`linear_fc2` only; **α = 32 for every arm**; A kaiming, B zero; `merge_lora=true` |
| arms (equal params) | shared r768 (235.9M) · per-expert r48 → 6/expert (235.9M) · shared-outer r16 (229.6M) |
| eval, every 10 steps | **500 held-out DAPO-Math problems** (removed from training, `dapo_heldout`) and **AIME-2024** (30 problems, `math_dapo`, the metric in the #1884 chart). Both mean@4 at T = 1.0, top-p 0.7 (recipe eval sampling) |
| length | 60 steps (the #1884 curves separate by about step 20–35) |
| parallelism | 4 GPUs per run (EP=4, vLLM TP=4), two runs at a time |

The 500-problem held-out split is there because AIME-2024 alone is too noisy to rank arms:
one problem is worth 3.3 points. The split is fixed (`random_state=0`) and disjoint from training.

**Why lr 1e-4.** You asked to skip the LR sweep. 1e-4 is the LR at which all three layouts
trained stably at α = 32 in the GSM8K pilot. (At 3e-4, per-expert degraded; at 3e-5, shared
was slow to start.)

| run | arm | seed | GPUs |
|---|---|---|---|
| `dapo_shared_r768_s42` | shared | 42 | 4 |
| `dapo_perexp_r48n_s42` | per-expert (normalized) | 42 | 4 |
| `dapo_outer_r16_s42` | shared-outer | 42 | 4 |
| `dapo_shared_r768_s7` | shared | 7 | 4 (spare slot: run-to-run variance) |

Measured: about 127 s/step (shared) and 182 s/step (per-expert) on 4 GPUs. A full eval
(2,120 generations) takes about 170 s at step 0 and grows as responses lengthen.
Step 0: held-out DAPO 7.7% mean@4 / 23% pass@4, AIME-2024 0%.

**Result (9 runs, incl. 2 seeds per arm and α/r = 1 controls):**
- At α 32, per-expert and shared-outer beat shared on held-out DAPO at step 60
  (52.3 / 49.8 / 45.5, 2-seed means).
- Matching α/r = 1 doesn't make shared win: it overshoots at α 768 and reaches 34.1.
- In this regime, speed tracks effective step size more than layout.
- See [`RESULTS.md`](RESULTS.md).

## 2b. GSM8K pilot (stopped early)

The first pilot ran GRPO on GSM8K with OLMoE-1B-7B (equal budget 51.38M: shared r448 /
per-expert r56 → 7 / shared-outer r16) as a 3-arm × 3-LR sweep. It was stopped about halfway
because **GSM8K saturates too fast to separate layouts**. Every arm went from 36.8% to about
75–77% within 10–20 steps (mostly learning the `####` answer format) and then plateaued, with
inter-arm gaps (~1 pt) close to the eval noise floor. Its partial curves are kept in
`runs/_gsm8k_sweep_stopped/` and appear in the appendix of `RESULTS.md`. Launcher:
`scripts/run_arm.sh`.

## 3. Reproducing

Host is Debian 11 (glibc 2.31), which is too old for the vLLM 0.33 / torch 2.14 cu130
wheels. Everything therefore runs in a thin Ubuntu 24.04 container (`docker/Dockerfile`)
with the host's CUDA 13 forward-compat `libcuda` mounted in. All caches, venv, data, models
and run outputs live on `/mnt/work/dev_patel/lora_research` (the root disk is ~98% full).

```bash
# one-time
sudo docker build -t skyrl-lora:v1 docker/
sudo docker run -d --name skyrl-lora --gpus all --network host --ipc host --shm-size=64g \
  --ulimit memlock=-1 --ulimit nofile=1048576:1048576 \
  -v /mnt/work/dev_patel/lora_research:/mnt/work/dev_patel/lora_research \
  -v /home/dev_patel/lora_research:/home/dev_patel/lora_research \
  -v /home/dev_patel/SkyRL/.git:/home/dev_patel/SkyRL/.git \
  -v /usr/local/cuda-13.0/compat:/usr/local/cuda-compat:ro \
  skyrl-lora:v1 sleep infinity
sudo docker exec skyrl-lora bash -lc 'source ~/lora_research/env.sh; cd ~/lora_research/SkyRL && uv sync --extra megatron'

# shared Ray head (all jobs attach to it)
sudo docker exec skyrl-lora bash /home/dev_patel/lora_research/scripts/ray_up.sh

# a single DAPO run (4 GPUs)
sudo docker exec skyrl-lora bash -c 'ARM=shared RANK=768 SEED=42 NGPUS=4 RUN_NAME=test \
  bash /home/dev_patel/lora_research/scripts/run_dapo_arm.sh'

# the whole DAPO queue (scripts/experiments_dapo.json); packs jobs onto free GPUs
sudo docker exec -d skyrl-lora bash -c 'source ~/lora_research/env.sh; cd ~/lora_research/SkyRL; \
  uv run --no-sync --extra megatron python -u ~/lora_research/scripts/scheduler.py \
  ~/lora_research/scripts/experiments_dapo.json'

# data: DAPO-Math-17k + AIME-2024 (SkyRL's cleaning script), then a fixed 500-problem held-out split
#   -> $LORA_ROOT/data/dapo/{dapo-train,dapo-heldout500,aime-2024-eval}.parquet
```

The W&B key is read from `.wandb_key` (mode 600, never committed). New DAPO runs log online
(entity `devpatelio`). Runs started before a working key was available logged offline and were
uploaded with `wandb sync` (live-synced while running), under the same run IDs. To upload any offline run later:

```bash
sudo docker exec skyrl-lora bash -c 'source ~/lora_research/env.sh; cd ~/lora_research/SkyRL; \
  uv run --no-sync --extra megatron wandb sync -e devpatelio -p moe_lora_dapo_math <run>/wandb/offline-run-*'
```

Results without W&B: `scripts/analyze.py` (eval dumps + a small reader for offline `.wandb`
files) and then `scripts/make_report.py` produce `results/*.csv`, `results/*.png`, and the
tables in `RESULTS.md`.

### Node-specific workarounds (all in `env.sh` / `scripts/`)

| symptom | fix |
|---|---|
| wheels need glibc ≥ 2.35 | Ubuntu 24.04 container |
| cu130 torch on the 550 driver | mount `/usr/local/cuda-13.0/compat` (libcuda 580) first on `LD_LIBRARY_PATH` |
| vLLM at TP>1: `Could not find nvcc` | `CUDA_HOME` = symlinked layout over the venv's `nvidia/cu13` wheel |
| FlashInfer all-reduce JIT: CCCL header mismatch | `VLLM_ALLREDUCE_USE_FLASHINFER=0` (+ `fuse_allreduce_rms=false`) |
| concurrent jobs share vLLM port 8000 | per-job `SKYRL_VLLM_START_PORT` (scheduler slot × 1000 + 21000) |
| driver env vars don't reach jobs on a shared Ray cluster | small SkyRL patch forwarding `WANDB_*` and `SKYRL_VLLM_START_PORT` (`SkyRL/skyrl/train/utils/utils.py`, uncommitted on branch `lora-moe-diag`) |
