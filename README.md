# Where should LoRA capacity go in an MoE model during RL?

Shared vs. per-expert LoRA for MoE models trained with GRPO (Qwen3-30B-A3B-Base, DAPO-Math, Megatron + SkyRL).

- Current proposal on faster small-rank training and budgeted expert-rank allocation · [editable proposal](RESEARCH_PROPOSAL.md) · [PDF](RESEARCH_PROPOSAL.pdf)
- Group-size sweeps and the E4 checkpoint grouping experiment · [methodology](GROUPING_EXPERIMENTS.md)
- Background (MoE, LoRA layouts, budgets, GRPO) and how to reproduce: [`PRIMER.md`](PRIMER.md)
- **New agent / fresh session: start with [`RESUME.md`](RESUME.md)** (environment, launching, stop/resume, known pitfalls)
- Full numbers and analysis: [`RESULTS.md`](RESULTS.md)
- Dependency revisions and local changes: [`patches/README.md`](patches/README.md)
- W&B: [`devpatelio/moe_lora_dapo_math`](https://wandb.ai/devpatelio/moe_lora_dapo_math)

---

## 1. What we've done

### Setup

- **Model and data.** Qwen3-30B-A3B-Base has 48 layers, 128 experts, top-8 routing, so each expert
  sees about 1/16 of tokens. Training uses DAPO-Math-17k with a fixed held-out set of 500 problems,
  plus AIME-2024. The metric is held-out mean@4.
- **What gets LoRA.** Experts only (`linear_fc1`, `linear_fc2`), with the backbone and router frozen.
- **Equal budget.** Three Megatron-Bridge layouts at about 236M parameters each, matching the
  SkyRL PR #1884 thread exactly:

  | layout | what is shared | rank | params |
  |---|---|---|---|
  | **shared** | one adapter for all 128 experts | 768 | 235.9M |
  | **per-expert** (normalized) | nothing; one adapter per expert | 48 → 6 per expert | 235.9M |
  | **shared-outer** | fc1 `A` and fc2 `B` shared; inner factors per expert | 16 | 229.6M |

- **Training regime.**
  - lr 1e-4; 32 prompts × 16 samples per step, so 2 optimizer updates per step.
  - 60 steps, max response 4096 tokens.
  - 4 GPUs per run (TP 1, EP 4).

### Results (held-out mean@4, %)

| arm | α | step 10 | step 30 | step 60 | seeds @60 |
|---|---|---|---|---|---|
| per-expert | 32 | 35.4 | 46.4 | **52.3** | 54.4 / 50.2 |
| shared-outer | 32 | 28.6 | 44.1 | 49.8 | 51.5 / 48.0 |
| shared | 32 | 13.1 | 34.7 | 45.6 | 45.1 / 46.0 |
| shared-outer | = r (16) | 20.2 | 40.6 | 48.0 | 1 seed |
| per-expert | = r (6) | 13.9 | 40.9 | 46.6 | 1 seed |
| shared | = r (768) | 23.8 | 26.4 | 34.1 | 1 seed |

Step 0 is about 7.8% for every arm.

![](results/dapo_eval.png)

### What we learned

1. **In our regime the ordering is per-expert > shared-outer > shared.** This is the reverse of the
   chart in the PR #1884 thread (shared > per-expert > shared-outer, AIME, 100 steps, unstated config).
2. **The ordering tracks each arm's effective step size more than its layout.**
   - Shared at α 32 has α/r = 0.04 and starts very slowly (13% at step 10).
   - Raising its α to 768 overshoots: responses get short and entropy stays stuck near 0.6.
   - Shared has not been run at an intermediate α (about 100–300), which is likely its best setting.
3. **Seed noise is about ±2 points at step 60** (per-expert: 54.4 vs 50.2).
   - Gaps under about 4 points need 3 or more seeds.
   - AIME has only 30 problems, which is too noisy to rank arms, so we rank on held-out 500.
4. **Ruled out as causes of the mismatch with the chart:**
   - **Parameter counts:** they match the thread.
   - **Flags:** checked in each run's resolved config.
   - **α under normalization:** Bridge divides the rank by top-k and leaves α alone.
   - **Weight sync to vLLM:** the train-vs-rollout logprob gap is 0.01–0.02 in every arm and does
     not grow.
   - **The shared-adapter gradient bug:** before SkyRL #2270 (2026-09-24), the shared-outer factor's
     gradient was over-scaled by the expert-data-parallel size. That size is 1 in our runs.
5. **Still open:** the chart's α, LR and batch size are unknown. We also hold α fixed across arms,
   so the *relative* scale between arms is the same in the SkyRL recipe as in our runs. Re-running
   the recipe regime therefore may not reproduce the chart.

### Current status (2026-12-01)

- **Done:** the 9 main DAPO runs, the PR #1884 version check (`50.35%` per-expert vs `43.45%` shared at step 60, ruling out code version), rank-6 capture & padded `grouped_mm` replay (`12.0–12.9×` per adapter call; `results/rank6_padding_replay.md`), and `e2_perexp_r48n_a32_s42`.
- **Paused queue:** `scripts/experiments_q8d.json` (9 remaining 30-step runs on 4 GPUs each, ~6–7 h total on 8 GPUs) finishes E2–E4 and the `α/√r ≈ 13` 4-corner controls before branching (see Section 3 and [`RESUME.md`](RESUME.md)).

---

## 2. Refined scope

The original idea was a dynamic, budget-aware allocator that moves rank between a shared adapter and
per-expert adapters. Two arguments motivate it:

- **Per-expert LoRA doesn't scale with the number of experts.** At a fixed budget, the per-expert
  rank is about B / E: already 6 at E = 128, and 1–3 at E = 256–384. Each per-expert adapter also
  gets only about k/E of the gradient signal.
- **Real routing is uneven.** The router is frozen under LoRA, so an auxiliary load-balancing loss has
  nothing to act on. Experts that get little traffic get little gradient.

The proposal assumes that a shared start beats per-expert. In our regime it doesn't, and we can't yet
tell whether it does anywhere. The refined scope is therefore three questions in order, each gating
the next:

1. **Is the layout ranking real, or an artifact of step size?** Compare each layout at its own
   reasonable scale. If shared never wins, "shared-first" is the wrong starting point and the project
   becomes "per-expert-first, pool the starved experts".
2. **Is routing load actually skewed on this task, and does it drift?** If load is roughly uniform,
   the imbalance argument goes away and only the scaling argument with E remains.
3. **Is there a useful middle ground between global sharing and per-expert?** Grouped sharing over G
   experts (G = 1 is shared, G = E is per-expert) gives each adapter about k/G of tokens at rank
   about B/G. A static grouped or hybrid layout is the baseline any dynamic allocator must beat. If
   the static version doesn't help, the dynamic one is unlikely to.

Only after these three: the shared-plus-private swap pilot from the proposal (fork a no-swap and a
swap continuation, gate on immediate KL, compare on fresh prompts).

**Plan:** finish the paused `scripts/experiments_q8d.json` gate (E2–E4 + `α/√r ≈ 13` matched controls), then pause and branch on what it establishes before writing any new Bridge kernels or dynamic allocators (see [`RESEARCH_PROPOSAL.md`](RESEARCH_PROPOSAL.md)). Earlier grouping and dynamic-topology design notes remain in [`GROUPING_EXPERIMENTS.md`](GROUPING_EXPERIMENTS.md) and [`DESIGN_dynamic_groups.md`](DESIGN_dynamic_groups.md).

---

## 3. Gated experiment ladder

Defaults for the active Stage-0 gate (`scripts/experiments_q8d.json`, currently **paused**):
- Qwen3-30B-A3B-Base, our regime (lr 1e-4, 32 prompts, 30 steps, 4 GPUs per run, two runs at a time).
- Rank on held-out 500 mean@4.
- **Scale rule:** under Adam, effective weight-update norm scales as **`α/√r`**, not `α/r` (`RESULTS.md`, Update 2026-12-01). All layout and capacity comparisons below match `α/√r`.

| # | experiment | status / runs | decides |
|---|---|---|---|
| E0 | **Ask for the SkyRL#1884 chart's launch command** (α, LR, batch, GPUs, commit) | open (free) | Whether the reference chart's regime can be copied directly |
| E1 | **Code version check:** PR #1884 head vs main, shared & per-expert, seed 42, 60 steps | **done** (`50.35%` vs `43.45%`) | Rules out code version as the cause of the layout ordering |
| E2 | **Routing-load & snapshot measurement:** `per_expert r48n α32` (done) + `shared r768 α32` (at step 10/30) with route stats and 5-step snapshots | 1 done, 1 paused | Confirmed skew (Gini `0.540`, top-20% = `53.6%`), cold drift (`9%→27%`), and `corr(load, \|adv\|-load) = 0.9887` |
| E3 | **Shared at matched `α/√r`:** `shared r768` at `α 256` (`α/√r = 9.24`) and `α 362` (`13.06`, matching `per_expert r6 α32`); `α 128` dropped | queued (2 runs) | Whether shared catches per-expert once step size is matched |
| E4 | **Equal-rank tying & capacity gate:** `per_expert r48 α32` (`1.89B`) vs `shared r48 α32` (`14.75M`), both at `α/√r = 4.62`, seeds 42 & 7 | queued (4 runs) | Clean step-size-matched tying test at rank 48/expert, plus shared checkpoints for D1 |
| E4+ | **4-corner matched controls (`α/√r ≈ 13.0`):** `shared r48 α90` (`14.75M`) and `shared_outer r16 α52` (`229.6M`), seed 42 | queued (2 runs) | Completes the 4-way comparison at `α/√r ≈ 13` with `e2_perexp` and `e3_shared α362` |

### Post-E4 decision fork (gates all next work)

| Stage-0 outcome | What it shows | Next step |
|---|---|---|
| **Case 1:** `shared r48 α90` (`14.75M`) ties the `236M` arms | `236M` DAPO is above the RL capacity cliff; layout cannot separate on capacity here | Move to a **tight-budget DAPO** comparison starting around **`~40M` params** (`r=1`/expert is `39.3M`) before testing allocation or grouping |
| **Case 2:** `per_expert r6` beats `shared r768 α256/362` **and** `shared_outer r16 α52` matches `per_expert` | Outer-only sharing (shared residual-stream factors, private inner factors) accounts for the gain | Pursue **factor-aware / heterogeneous `shared_outer`** (with `α/√r` per-tier scaling) + padded `grouped_mm`; skip full-matrix grouping |
| **Case 3:** `per_expert r6` beats **both** `shared` and `shared_outer` at matched `α/√r` | Experts need distinct outer *and* inner adaptations | Integrate **padded rank-6 `grouped_mm`** into Bridge (`12–13×` adapter speedup already verified in replay) and run the **D1 common-coordinate gradient probe** on E4 `shared_r48` checkpoints before building any grouping kernel |

**Why this order:** E2–E4+ take ~6–7 h total on 8 GPUs and settle both the step-size confound and the capacity-cliff question before committing engineering time to custom Bridge kernels, grouping, or tight-budget ablations. Do **not** compare raw `ΔW_e` across separately initialized per-expert runs (independent random `A_e` forces near-zero overlap by construction; see `RESULTS.md`).
