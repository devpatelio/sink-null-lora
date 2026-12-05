# Results: MoE-LoRA layouts under a fixed parameter budget (DAPO-math)

> **New reader? Start with [docs/PROJECT_STORY.md](docs/PROJECT_STORY.md).** It is a self-contained narrative of the
> whole project, with the concepts, every experiment in order, the current method and the open questions. This file is
> the detailed record, in chronological sections.
> - Early sections: layout comparison and α/√r.
> - From "Shared-rank floor" on: drift (KL), probes, Gate 1, the sensitivity probe tiers, Stage C, the online Fisher
>   pilot, non-oracle masks, super experts and churn.

Setup: see [README §2](README.md#2-main-experiment-dapo-math-qwen3-30b-a3b-base).
- Model and task: Qwen3-30B-A3B-Base, DAPO-Math-17k.
- LoRA: on the expert MLPs only, about 236M trainable params per arm.
- Training: lr 1e-4 for every arm, 60 steps × (32 prompts × 16 samples).
- Eval: every 10 steps on 500 held-out DAPO problems and on AIME-2024, both mean@4 at T 1.0,
  top-p 0.7.

The 9 runs below all finished their 60 steps with no crashes. They ran 2026-11-26 00:15 to
2026-11-27 07:07 UTC.

W&B: [devpatelio/moe_lora_dapo_math](https://wandb.ai/devpatelio/moe_lora_dapo_math)

| run | arm | α | α/r | seed | W&B |
|---|---|---|---|---|---|
| `dapo_shared_r768_s42` | shared r768 | 32 | 0.042 | 42 | `k6wjlz9s` |
| `dapo_shared_r768_s7` | shared r768 | 32 | 0.042 | 7 | `an57z3i0` |
| `dapo_perexp_r48n_s42` | per-expert r48 → 6/expert | 32 | 5.33 | 42 | `j4a7epsk` |
| `dapo_perexp_r48n_s7` | per-expert r48 → 6/expert | 32 | 5.33 | 7 | `8jgsyvek` |
| `dapo_outer_r16_s42` | shared-outer r16 | 32 | 2.0 | 42 | `8nux9y2d` |
| `dapo_outer_r16_s7` | shared-outer r16 | 32 | 2.0 | 7 | `gvpmbl8n` |
| `dapo_shared_r768_a768_s42` | shared r768 | 768 | 1 | 42 | `6kheoxcn` |
| `dapo_perexp_r48n_a6_s42` | per-expert r48 → 6/expert | 6 | 1 | 42 | `rcg2anah` |
| `dapo_outer_r16_a16_s42` | shared-outer r16 | 16 | 1 | 42 | `epvmsm0x` |

## Headline

1. **At α = 32 (2 seeds per arm), both per-expert and shared-outer beat the single shared adapter.**
   On held-out DAPO at step 60, measured as mean@4:

   | arm | mean | seed range |
   |---|---|---|
   | per-expert | 52.3 | 50.2–54.4 |
   | shared-outer | 49.8 | 48.0–51.5 |
   | shared | 45.5 | 45.1–46.0 |

   Both seeds of per-expert and of shared-outer finish above both shared seeds. Per-expert vs
   shared-outer is **not** resolved, because their seed ranges overlap.
2. **Matching α/r = 1 in every arm does not make shared win either.**
   - Shared-outer is unchanged: 48.0 at step 60.
   - Per-expert gets slower: 46.6.
   - Shared gets **worse**: 34.1. At α = 768 it overshoots. Its responses shrink to about 470
     tokens and its entropy stays high. Held-out accuracy stalls at 22–28% from step 10 to step 40.
3. **What predicts speed in this regime is how strongly the LoRA scale amplifies the update, not
   the layout.** Two pieces of evidence:
   - Shared at α 32 and per-expert at α 6 have the same gradient norm (0.0048). Their curves
     nearly coincide: 13.1 vs 13.9 at step 10, and 45.5 vs 46.6 at step 60.
   - Across all 6 configurations, early speed rises with gradient norm until it overshoots.
     See [the table below](#scale-matched-runs-αr--1).
4. **This still differs from the SkyRL#1884 chart (shared > per-expert > shared-outer).** We
   checked the setup and it is wired correctly. The chart's α, LR and batch size are not
   published. Our LR is 10× the SkyRL recipe's and our batch is 16× smaller. See
   [below](#why-this-differs-from-the-skyrl1884-chart).

What these runs cannot claim: that any layout is better *at its own best step size*. Shared's
best α lies somewhere between 32 (too slow) and 768 (overshoots), and is untested.

## Main result: equal params, α = 32, lr 1e-4

![](results/dapo_eval.png)

Values are mean over 2 seeds, with seed 42 / seed 7 in parentheses for the 60-step held-out number.

| arm | params | held-out mean@4, step 10 → 30 → 60 | held-out @60 per seed | held-out pass@4 @60 | AIME mean@4 @60 | AIME pass@4 @60 |
|---|---|---|---|---|---|---|
| **per-expert** r48 → 6/expert | 235.9M | 35.3 → 46.4 → **52.3** | 54.4 / 50.2 | **70.2** | 24.2 | 45.0 |
| shared-outer r16 | 229.6M | 28.6 → 44.1 → 49.8 | 51.5 / 48.0 | 65.8 | 22.1 | 33.3 |
| shared r768 | 235.9M | 13.1 → 34.7 → 45.5 | 45.1 / 46.0 | 64.0 | 21.3 | 38.3 |

All arms start at 7–8% held-out accuracy and 0% on AIME.

Notes:
- **The gap is largest early.** At step 10, per-expert and shared-outer are at 29–35%, while
  shared is at 13%. Shared needs about 30–40 steps to reach where the others are by step 10–20.
  By step 60 the gap is 4–7 points and still narrowing.
- **AIME is too small to rank the arms.** With 30 problems × 4 samples, one problem is worth
  3.3 points. Its 1–3 point differences at step 60 are noise. The 500-problem held-out set is
  the metric to read.
- **Training reward converges more than held-out accuracy.** In the steps 51–60 window, the
  5-step mean of `(r+1)/2` is 43.9 for per-expert, 40.3 for shared-outer and 38.7 for shared.

![](results/dapo_train_reward.png)

| run | s/step, steps 1–10 → 51–60 | mean response tokens, steps 1–10 → 51–60 | policy entropy, steps 1–10 → 51–60 | grad norm, steps 1–10 | wall-clock |
|---|---|---|---|---|---|
| shared s42 / s7 | 113 → 119 / 114 → 123 | 802 → 1061 / 821 → 1167 | 0.74 → 0.13 / 0.76 → 0.13 | 0.0048 / 0.0051 | 2.3 h / 2.3 h |
| per-expert s42 / s7 | 167 → 240 / 157 → 166 | 820 → 2186 / 677 → 1000 | 0.57 → 0.09 / 0.71 → 0.22 | 0.026 / 0.025 | 4.2 h / 3.1 h |
| shared-outer s42 / s7 | 110 → 170 / 110 → 136 | 752 → 2086 / 802 → 1480 | 0.70 → 0.11 / 0.64 → 0.13 | 0.032 / 0.032 | 2.7 h / 2.5 h |

Per-expert is the expensive layout:
- At comparable response lengths, its step takes about 1.4–1.5× as long as shared's in these runs.
  The BF16 Bridge implementation used here sends logical rank 6 to the per-expert loop because
  the narrow factor dimension fails its multiple-of-eight check. The fraction of the observed
  time gap attributable to that loop still needs a matched-batch profile. [Bridge dispatch](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/7171584bd7452caf2adfa6afd12fb89cc37fbc64/src/megatron/bridge/peft/utils.py#L2188-L2209)
- Shared-outer's step time is close to shared's.
- Response length grew more in the faster arms, but how much depended on the seed. Per-expert
  seed 7 stayed at about 1k tokens and still reached 50.2. So longer answers are not the
  explanation for the gap.

## Scale-matched runs (α/r = 1)

α was set to each arm's effective rank, so α/r = 1 everywhere. Per-expert's effective rank is
48 / top-k 8 = 6, so it got α = 6. LR, seed and everything else are unchanged.

![](results/dapo_scale_matched.png)

| run | α/r | grad norm, steps 1–10 | held-out, step 10 → 20 → 30 → 60 | AIME @60 | resp. tokens, steps 1–10 → 51–60 | entropy, steps 51–60 |
|---|---|---|---|---|---|---|
| shared, α 32 (2 seeds) | 0.042 | 0.0048 | 13.1 → 21.8 → 34.7 → 45.5 | 21.3 | ≈ 810 → 1110 | 0.13 |
| per-expert, **α 6** | 1 | 0.0048 | 13.9 → 31.9 → 40.9 → 46.6 | 20.8 | 788 → 1060 | 0.13 |
| shared-outer, **α 16** | 1 | 0.015 | 20.2 → 36.2 → 40.6 → 48.0 | 20.0 | 807 → 1270 | 0.10 |
| shared-outer, α 32 (2 seeds) | 2.0 | 0.032 | 28.6 → 41.0 → 44.1 → 49.8 | 22.1 | ≈ 780 → 1780 | 0.12 |
| per-expert, α 32 (2 seeds) | 5.33 | 0.026 | 35.3 → 41.9 → 46.4 → 52.3 | 24.2 | ≈ 750 → 1590 | 0.15 |
| shared, **α 768** | 1 | 0.146 | **23.8 → 22.4 → 26.4 → 34.1** | 17.5 | 465 → 1110 | **0.61** |

How to read this:
- **Shared at α 768 overshoots.** It is the fastest arm for the first 10 steps (23.8%). Then it
  breaks down:
  - Its responses collapse to about 470 tokens, against 680–820 in every other run.
  - Its entropy never falls (0.61 at the end, against 0.10–0.15 elsewhere).
  - Held-out accuracy stalls for 30 steps.
  - Grad clipping at 1.0 never engaged; the gradient norm was 0.15.
  - α/r = 1 on a rank-768 adapter makes each Adam step move the merged weight much more than
    rank-6 or rank-16 adapters at α/r = 1 do. The size of the change in `(α/r)·B·A` grows
    with rank.
- **Lowering per-expert's α from 32 to 6 slowed it to roughly shared-at-α-32 speed.** Its
  gradient norm also fell to exactly shared's level. It finished 6 points below per-expert at α 32.
- **Shared-outer barely moved** between α 16 and α 32 (48.0 vs 49.8, inside its seed range).
  It is the least sensitive layout.
- **No α tried makes shared the best arm at lr 1e-4.** At α 32 it is too slow, and at α 768 it
  is unstable. Its best is probably in between, at α of roughly 100–300. That point was not run.

**For the dynamic-allocation project:**
- Neither "fixed α" nor "fixed α/r" is a neutral way to compare ranks. Moving rank between
  the shared and per-expert parts changes the effective step size of each part.
- An allocation method needs a scale rule fixed in advance. Options are rsLoRA's α/√r, or
  one LR per part.
- Without that, "more rank here" is mixed up with "bigger step here". In this regime, the
  step-size effect is larger than the layout effect.

## Update 2026-12-01: under Adam the step size scales as α/√r, not α/r

Verified on the E2/E3 adapter snapshots (`runs/<name>/exports/adapter_snapshots/`, rank 0,
layers 0/12/24/36/47).

**Mechanism:**
- B starts at zero, and Adam moves every B coordinate to about the same RMS `b(t)`, whatever r
  or α is. We measured `b(5)` = 0.00022–0.00023 and `b(10)` = 0.00038–0.00040 across per-expert
  r6 α32, shared r768 α32 and shared r768 α128.
- A stays near its Kaiming init: `A₀A₀ᵀ ≈ I/3` (‖A₀‖ = 1.41 per rank-6 expert and 16.0 for r768,
  which equals √(r/3)). By step 10, A has moved only 0.3–1.9%.
- So the diffuse part of the update is ‖ΔW‖ ≈ (α/√r)·√(d_out/3)·b(t).

| run | step | proj | measured ‖ΔW‖_F | bulk prediction | σ₁/‖ΔW‖_F |
|---|---|---|---|---|---|
| per-expert r6, α 32 (α/√r 13.1) | 10 | fc1 / fc2 | 0.1170 / 0.1381 | 0.1171 / 0.1379 | 0.59 / 0.59 |
| shared r768, α 32 (α/√r 1.15) | 10 | fc1 / fc2 | 0.0115 / 0.0163 | 0.0099 / 0.0117 | 0.40 / 0.30 |
| shared r768, α 128 (α/√r 4.6) | 5 | fc1 / fc2 | 0.0270 / 0.0378 | 0.0234 / 0.0272 | 0.40 / 0.32 |

- **Per-expert matches the formula to within 0.3%.** Shared is 15–40% above it, which is
  coherent signal on top of the bulk.
- **Matching shared r768 to per-expert r6:**
  - matching α/√r needs α ≈ 362;
  - matching the measured ‖ΔW‖ at step 10 needs α ≈ 270 (fc2) to 330 (fc1).
  - This is why E3 now runs **α 256 and α 362** (α 128 was dropped).
- **σ₁ ratios are not comparable across ranks.** A pure-noise rank-6 matrix already has σ₁/‖·‖ ≈ 0.41,
  while a pure-noise rank-768 one has about 0.06. So "shared's σ₁ is 15× smaller" says nothing about
  signal strength. Read the σ₁/‖·‖ column against each rank's own noise floor.

**The completed runs line up on α/√r.** Held-out accuracy at step 10, all at lr 1e-4:

| α/√r | 1.15 | 2.45 | 4.0 | 8.0 | 13.1 | 27.7 |
|---|---|---|---|---|---|---|
| run | shared α 32 | per-expert α 6 | outer α 16 | outer α 32 | per-expert α 32 | shared α 768 |
| step 10 | 13.1 | 13.9 | 20.2 | 28.6 | 35.3 | 23.8 (overshoots; 34.1 at 60) |

This is consistent with step size dominating layout. It is not proof: layout and α/√r are partly
collinear across these six points, and the α-varied runs have one seed each.

**What this means for the queue:**
- **E3** (shared r768 at α 256 and α 362) brackets the matched point.
- **E4** is already matched: per_expert r48 α32 and shared r48 α32 both have α/√r 4.62.
- **Two extra runs complete a 4-corner comparison at α/√r ≈ 13.** They are shared r48 α 90
  (14.7M params) and shared-outer r16 α 52 (230M params).
  - The other two corners are per-expert r6 α 32 (done) and shared r768 α 362 (queued).
  - Any heterogeneous-rank allocator must fix a per-rank scale rule in advance (rsLoRA α/√r).

**Other checks on `e2_perexp_r48n_a32_s42` route stats (30 steps):**
- Load Gini is 0.540, and the top 20% of experts carry 53.6% of tokens.
- Spearman correlation of expert load, steps 1–5 vs steps 26–30, is 0.909 (mean over layers).
- corr(load, |advantage|-weighted load) is **0.9887** (minimum 0.9838 over the 48 layers). This
  means advantage weighting is not a distinct allocation signal from raw load on this task.

**Pitfall: do not compare raw ΔW_e across independently initialized experts.** ΔW_e = B_e·A_e,
and each A_e is still within about 2% of an independent random draw. That forces
cos(ΔW_e, ΔW_e') ≈ 0 and a per-expert energy share of about 1/E, even if every B_e were identical.
Cross-expert structure has to be measured in common coordinates instead:
- gradients taken at a shared checkpoint (D1), or
- forks of the same policy.

Subspace-alignment tests also need an anisotropic null, namely the covariance of the
residual-stream input or gradient, not an isotropic random-matrix one.

## Why this differs from the SkyRL#1884 chart

There are two pieces of evidence in the PR, and only one of them conflicts with these runs:
- **The PR body's GSM8K table (ON vs OFF)** compares shared-outer with the default shared
  adapter, both at rank 32. Shared-outer has **7.4× more parameters** there (521M vs 70.5M).
  It shows shared-outer > shared, which **agrees** with what we see.
- **The chart in a later comment (2026-09-28)** shows shared r768 > per-expert r48 > shared-outer r16.
  It plots AIME `mean_positive_reward` over 100 steps, with an eval every 5 steps, at the same
  equal budget. This chart **conflicts** with our runs.

On AIME at step 60:

| arm | the comment's chart | ours, α 32 (2 seeds) |
|---|---|---|
| shared | ≈ 0.29 | 0.21 |
| per-expert | ≈ 0.21 | 0.24 |
| shared-outer | ≈ 0.17 | 0.22 |

Checks that rule out a wiring mistake on our side:
- **Parameter counts:** they match the thread's table exactly (235.9M / 235.9M / 229.6M).
- **Flags:** the policy's resolved config in each run log shows the intended flags. For
  per-expert that is `share_expert_adapters: false`, `normalize_moe_lora: true`, rank 48. The
  `share_expert_adapters: true` entries elsewhere in the log belong to the ref/critic models,
  which have no LoRA (rank 0).
- **α under normalization:** Bridge divides the rank by top-k and leaves α alone
  (`peft/utils.py:get_effective_lora_dim`), so per-expert's scale really is 32/6.
- **Shared-adapter sync:** the shared adapter's gradients are all-reduced across the
  expert-parallel GPUs every step (`megatron_model_wrapper.py:354` →
  `finalize_model_grads_with_expert_adapter_sync`).
- **Starting point:** step-0 accuracy is identical across arms.

**Update 2026-12-02: the chart's configs are now known, and α/√r predicts its ordering.** The user supplied the W&B configs of the
three chart runs (project `qwen3_30b_a3b_expert_lora_compare`, 2026-09-25, 8×B200).

- **Shared across all three runs:** lr 1e-5, warmup 40, weight decay 0.1, 128 prompts × 16 samples, mini-batch 32 (4 updates/step),
  max response 8192, EP 8 / TP 4 / ETP 1 (so EDP = 1), router frozen by LoRA, aux loss 0, AIME eval with 32 samples, 100 steps.
- **The runs differed only in layout, and they used α = rank:**

| chart run | r_actual | α | α/√r_actual | lr·α/√r | the chart (AIME @60) |
|---|---|---|---|---|---|
| `shared_r768` | 768 | 768 | 27.7 | 2.77e-4 | ≈ 0.29 (1st) |
| `norm_r48` (`normalize_moe_lora`: rank 48 → 6, α unchanged) | 6 | 48 | 19.6 | 1.96e-4 | ≈ 0.21 (2nd) |
| `outer_r16` | 16 | 16 | 4.0 | 0.40e-4 | ≈ 0.17 (3rd) |

**The chart's ordering is exactly the α/√r ordering.**
- All three arms sit at lr·α/√r ≤ 2.8e-4, below our sweet spot of about 1.3e-3 (lr 1e-4 × α/√r 13).
  That is the region where more step size means faster learning: our lr 1e-4 table above rises steadily from α/√r 1.15 to 13.1.
  Their 2× more optimizer updates per step and 4× larger batch don't change the order between arms.
- **One step-size curve fits every regime we have:**

| regime | arms and α/√r | outcome |
|---|---|---|
| fixed α = 32, lr 1e-4 | per-expert 13.1 > outer 8.0 > shared 1.15 | ranked in that order |
| α/r = 1, lr 1e-4 | outer 4.0 > per-expert 2.45 | ranked in that order; shared at 27.7 overshot |
| α = r, lr 1e-5 (the chart) | shared > per-expert > outer | ranked in that order |
| matched α/√r ≈ 9–13 | all four corners | tie at 44–46% |

**Caveats:**
- The chart gives only 3 ordinal points. One of six orderings could match by chance, and it is the agreement across all four regimes that makes this convincing.
- A direct confirmation would rerun our regime at lr 1e-5 with α = r (predicted: the chart's ordering), and then at matched α/√r (predicted: a tie).

## Next runs and post-E4 decision gate

The active queue (`scripts/experiments_q8d.json`, currently **paused**, ~6–7 h total on 8 GPUs)
finishes `e2_shared_r768_a32` (from step 10) and runs the step-size-matched gate:

1. **E3 (`α/√r` bracket for shared r768):** `α 256` (`α/√r = 9.24`) and `α 362` (`13.06`, matched
   to `per_expert r6 α32`).
2. **E4 (equal-rank tying at `α/√r = 4.62`):** `per_expert r48 α32` (`1.89B`) vs `shared r48 α32`
   (`14.75M`), seeds 42 and 7.
3. **4-corner controls at `α/√r ≈ 13.0` (seed 42):** `shared r48 α90` (`14.75M`) and
   `shared_outer r16 α52` (`229.6M`), completing the comparison against `e2_perexp` and `e3_shared α362`.

**Decision fork after the queue finishes** (pause before writing new kernels or allocators):
- **Case 1 (capacity cliff):** `shared r48 α90` (`14.75M`) ties the `236M` arms → `236M` DAPO is
  over-provisioned in adapter capacity; shift to a tight-budget DAPO comparison starting around
  **`~40M` params** (`r=1`/expert is `39.3M`) before testing allocation or grouping.
- **Case 2 (outer-only sharing):** `per_expert r6` beats `shared r768 α256/362` and
  `shared_outer r16 α52` matches `per_expert` → outer-only sharing explains the gap; focus on
  factor-aware / heterogeneous `shared_outer` (with `α/√r` scaling) + padded `grouped_mm`, and skip
  full-matrix grouping.
- **Case 3 (private wins both):** `per_expert r6` beats both `shared` and `shared_outer` at
  matched `α/√r` → integrate padded rank-6 `grouped_mm` into Bridge and run the **D1 common-coordinate
  gradient probe** on the saved E4 `shared_r48` checkpoints before building any grouping kernel.
- **Chart regime (optional):** only if E0 yields the SkyRL#1884 launch command and E3 does not
  resolve the ordering.

## E2–E4 gate results (queue finished 2026-12-01 14:01 UTC)

Held-out-500 `mean_positive_reward` (mean@4, %), 30 steps, lr 1e-4, 4 GPUs. Scheduler log: `runs/scheduler.log`.

| run | params | α/√r | @0 | @10 | @20 | @30 |
|---|---|---|---|---|---|---|
| per_expert_norm r48 (6/expert) α32 s42 | 235.9M | 13.06 | 7.2 | 38.9 | 42.2 | **45.6** |
| shared r768 α362 s42 | 235.9M | 13.06 | 7.5 | 38.0 | 36.8 | 42.1 |
| shared r768 α256 s42 | 235.9M | 9.24 | 7.8 | 37.9 | 43.2 | **45.6** |
| shared_outer r16 α52 s42 | 229.6M | 13.0 | 7.5 | 37.5 | 42.9 | 44.3 |
| shared r48 α90 s42 | 14.75M | 12.99 | 8.1 | 36.6 | 41.4 | 45.5 |
| shared r768 α32 s42 (resumed from step 10) | 235.9M | 1.15 | 7.3 | 12.3 | 20.1 | 33.1 |
| per_expert r48 α32 s42 / s7 | 1.89B | 4.62 | 8.0 / 7.5 | 36.1 / 39.1 | 40.9 / 43.2 | 44.0 / 49.4 |
| shared r48 α32 s42 / s7 | 14.75M | 4.62 | 7.6 / 7.2 | 18.6 / 18.9 | 37.3 / 39.7 | 41.3 / 42.4 |

Noise: the per-problem binomial SE on 500 problems is about ±2 pts, and the only same-config seed pair (per_expert r48) differs by 5.4 pts at step 30.
The matched rows are single seeds.

**Reading:**
- **At matched α/√r ≈ 9–13, all four corners land at 44–46%.** This includes the 14.75M shared r48, which has 16× fewer params.
  No layout separates beyond seed noise. The earlier per-expert > shared gap (α = 32) is accounted for by step size.
  Shared r768 α362 dips at step 20 and ends at 42.1. With α256 it reaches 45.6, so 362 may be slightly past shared's best α.
  Both α values are single seeds.
- **Equal rank, equal α/√r = 4.62 (E4):** per_expert r48 is ahead by about 5 pts on average at step 30 and about 18 pts at step 10, over 2 seeds each.
  Shared r48 at α90 closes the gap. At low step size, untying the experts speeds up learning even though the Adam step size is matched.
  At α/√r ≈ 13 the difference goes away.
- **Gate outcome: Case 1 (capacity cliff).** DAPO at 30 steps is over-provisioned at 236M. Caveat for the planned next regime:
  shared at 14.75M already ties, so a ~40M budget (the per-expert minimum, r = 1 per expert = 39.3M) is probably still above the cliff.
  Finding the cliff needs smaller shared ranks (r ≤ 16). Per-expert can't go below 39.3M, so it would only enter through partial or grouped
  allocation (e.g. top-k experts only), longer runs or a harder task. Not launched; this is a decision for the user.

## Shared-rank floor sweep + offline KL / D1 diagnostics (2026-12-01/02)

### Shared rank floor (α/√r ≈ 13, seed 42, 30 steps; `scripts/experiments_shared_cliff.json`)

| shared rank | params | @10 | @20 | @30 |
|---|---|---|---|---|
| r1 α13 | 0.31M | 13.9 | 28.9 | 37.9 |
| r4 α26 | 1.23M | 14.1 | 34.3 | 39.8 |
| r8 α37 | 2.46M | 22.2 | 37.8 | 42.2 |
| r16 α52 | 4.92M | 33.2 | 39.1 | 41.9 |
| r48 α90 (E4) | 14.75M | 36.6 | 41.4 | 45.5 |
| 236M arms (matched) | 236M | 37.5–38.9 | 36.8–43.2 | 42.1–45.6 |

There's **no cliff, just a gradual slope that mostly affects speed.** At step 10, ranks ≤ 4 are about 23 pts behind r48. By step 30, the gap shrinks to
about 3–4 pts for r8/r16 (within the seed spread) and about 7.6 pts for r1. One caveat: matching α/√r does not guarantee each rank's best α,
so part of the low-rank lag may be step size rather than capacity.

### Off-target drift (teacher-forced KL to the base model, `scripts/offline_lora_diag.py kl`)

Per-token KL(adapted‖base) and change in NLL vs the base model, at step 30. **In-domain** = base-model (step-0) responses on 256 DAPO held-out
prompts, response tokens only. **Off-domain** = 256 × 1024-token chunks of WikiText-103 test and Python code (codeparrot-clean-valid).
Base NLL: in-domain 0.148, WikiText 1.884, code 0.869 nats/token.

| adapter | acc@30 | KL in-dom | KL WikiText | ΔNLL WikiText | KL code |
|---|---|---|---|---|---|
| per_expert r6 α32 (236M) | 45.6 | 0.046 | **0.0095** | +0.006 | **0.0037** |
| per_expert r48 α32 s42 / s7 (1.89B) | 44.0 / 49.4 | 0.050 / 0.045 | 0.0116 / 0.0113 | +0.009 / +0.007 | 0.0048 / 0.0042 |
| shared_outer r16 α52 (230M) | 44.3 | 0.039 | 0.0126 | +0.009 | 0.0051 |
| shared r48 α90 (14.75M) | 45.5 | 0.058 | 0.0263 | +0.011 | 0.0105 |
| shared r768 α256 (236M) | 45.6 | 0.079 | **0.0947** | +0.067 | **0.0396** |
| shared r768 α362 (236M) | 42.1 | 0.108 | 0.1223 | +0.080 | 0.0554 |
| shared r48 α32 s42 / s7 | 41.3 / 42.4 | 0.036 / 0.037 | 0.0103 / 0.0097 | +0.004 / +0.005 | 0.0042 / 0.0038 |
| shared r768 α32 | 33.1 | 0.019 | 0.0091 | +0.002 | 0.0036 |
| shared r16 / r8 / r4 / r1 | 41.9 / 42.2 / 39.8 / 37.9 | 0.032 / 0.030 / 0.027 / 0.021 | 0.0137 / 0.0126 / 0.0076 / 0.0052 | ≤ +0.005 | 0.0058 / 0.0050 / 0.0030 / 0.0022 |

**Reading:**
- **At matched in-domain accuracy (~45.5%), the layouts differ sharply in off-target drift.**
  - Per-expert r6 sits at WikiText KL 0.0095 and code KL 0.0037.
  - Shared r48 α90 is about 2.8× higher.
  - Shared r768 α256 is about 10× higher on both, which is a 3.6% WikiText perplexity increase vs 0.6%.
  - Per-expert (r6 and r48) and shared_outer lie on the accuracy-vs-drift Pareto front. Shared reaches the same accuracy only by raising α, and the extra
    movement is largely off-target: the off/in-domain KL ratio is 0.21 for per-expert r6, 0.45 for shared r48 α90 and 1.2 for shared r768 α256.
- **Drift is reproducible across seeds** (per-expert r48: 0.0116 vs 0.0113; shared r48 α32: 0.0103 vs 0.0097), even though accuracy is noisy.
- **Low-rank shared drifts little but learns slower.** Shared r1 has the lowest drift of any arm, at 37.9% accuracy.
- **Caveats:**
  - The absolute numbers are small: worst case +0.08 nats/token on WikiText.
  - These are teacher-forced proxies, not downstream benchmarks. Most arms are single seed.
- **This reverses the "layout doesn't matter" reading of the matched-α/√r gate.** Accuracy ties, but drift does not.

**Merge verification (`verify`):**
- The unit tests on a tiny Qwen3-MoE pass: the unmerged adapter matches merging it into the weights, and the probe gradients match dL/dW (`scripts/test_offline_lora_diag.py`).
- On each run's own step-30 samples, the adapted NLL is lower than the base NLL for both shared r48 α90 (0.047 vs 0.072) and per-expert r6 (0.063 vs 0.079).
- Greedy accuracy on 64 prompts for shared r48 α90 is 28.1% vs 6.2% for the base model. The training-time eval is mean@4 with temperature 1.0, top-p 0.7 and 4096 tokens, and it gives 45.5%.
  Greedy decoding with a 3072-token cap is not a like-for-like check, so this confirms the adapter is live, not exact reproduction.

### D1 cross-half expert-gradient Gram (`d1`, layers 0/24/47, 64 non-degenerate prompt groups per half, step 10)

**Underpowered, so inconclusive.** For both shared r48 α32 and per-expert r48 α32:
- Off-diagonal cross-half cosines are centered at 0 (median 0.000, about 50% negative, p10/p90 about ±0.05–0.25).
- share_ratio (‖ΣG‖²/Σ‖G‖²) is 0.65–1.16.
- Even the diagonal ⟨G_iᵃ, G_iᵇ⟩ is negative for 20–47% of experts (only 68–106 of 128 are positive).

So the per-expert gradient isn't reproducible across halves at 256 samples per half, and the off-diagonal structure can't be read. A real D1 needs
roughly 10× more samples (e.g. fresh rollouts from the checkpoint, or the training batches), or a lower-variance target (factor-space gradients).

### Routing-overlap gate for contrastive sparse expert selection (2026-12-02)

`scripts/analyze_routing_overlap.py` uses base-model routing on DAPO responses (186k tokens), WikiText (262k) and code (262k),
plus training route stats.

- **Base routing is strongly domain-specialized.**
  - Per-layer Spearman correlation of expert load: math vs WikiText −0.10, math vs code 0.05, WikiText vs code −0.33.
  - Jensen-Shannon divergence: 0.27–0.39.
- **Raw top-load selection (ESFT / MoE-Sieve style) already avoids off-domain experts.** At M = 32 of 128 experts it covers 58% of math
  assignments, with 11% WikiText and 14% code exposure (random: 25% / 24% / 25%).
- **Contrastive selection fails on the held-out domain.** It cuts in-sample WikiText exposure (11% → 5.5% at λ = 1) but raises held-out code
  exposure (14% → 16%; at M = 64, 35% → 58%). It trades one domain's overlap for another's, so there's no held-out benefit. **This kills the
  contrastive part of "specificity-gated sparse LoRA".**
- **Selection is stable over training.** Experts chosen from steps 1–5 still cover 59% of math routing at steps 26–30.
- **Coverage is limited.** Even M = 32 leaves 42% of math assignments on unadapted experts.

### Post-hoc expert gating and grouping purity (2026-12-02; signals only, not conclusions)

**These are cheap probes:** one 30-step checkpoint, post-hoc edits rather than training, 128 sequences per set, and teacher-forced proxies.
They point to where a properly standardized experiment should look. They don't settle anything.

**Post-hoc damping of a trained per_expert r6 adapter** (`damp`; load u_e taken from training steps 1–5). Each expert's ΔW_e is multiplied by φ(u_e):

| φ | math retention (own step-30 responses) | WikiText KL (× full) | code KL (× full) |
|---|---|---|---|
| full | 1.00 | 1.00 (0.0095) | 1.00 (0.0042) |
| smooth, n₀ = 0.03 / 0.1 / 0.3 / 1 | 1.00 / 1.01 / 1.02 / 1.03 | 0.99 / 0.96 / 0.91 / 0.87 | 0.97 / 0.94 / 0.86 / 0.82 |
| min(u, 1) | 1.02 | 0.82 | 0.76 |
| hard top-64 / 48 / 32 / 16 | 1.03 / 1.00 / 0.87 / 0.55 | 0.71 / 0.69 / 0.59 / 0.48 | 0.66 / 0.64 / 0.60 / 0.52 |

- **The updates on cold experts add nothing to the math fit.** Removing them keeps 100–103% of the math log-prob gain, down to the top 48 experts.
- **Most of the off-domain drift comes from the hot experts themselves.** Removing the cold ones cuts drift by only about 1.2–1.5× at full retention.

**Grouping purity** (`scripts/analyze_group_purity.py`). Off-domain exposure when a grouped adapter covers 60% of math routing:

| grouping, G = 16 | WikiText | code |
|---|---|---|
| per-expert / oracle (groups sorted by math load) | 0.125 | 0.157 |
| co-activation clusters | 0.212 | 0.244 |
| router-weight k-means | 0.244 | 0.289 |
| random / EP-contiguous | 0.43 | 0.42–0.44 |

- **The oracle grouping matches per-expert at every G from 4 to 32.** That oracle pools experts by task load: hot with hot, cold with cold.
- **Task-agnostic clusters sit about halfway between random and per-expert.**

## Appendix: GSM8K pilot (OLMoE-1B-7B, stopped)

The pilot was a 3-arm × 3-LR GRPO sweep on GSM8K with OLMoE-1B-7B: equal budget of 51.38M
params, α = 32. It was stopped about halfway because every arm saturates at about 75–77%
within 10–20 steps (step 0 is 36.8%). Inter-arm gaps are about 1 point, within eval noise. The
OLMoE per-expert arm at lr 3e-4 was the only unstable configuration (74 → 71–73%). That fits
per-expert having the largest α/r. W&B: [devpatelio/moe_lora_gsm8k_diag](https://wandb.ai/devpatelio/moe_lora_gsm8k_diag).

![](results/olmoe_lr_sweep.png)

Regenerate everything with:

```bash
sudo docker exec skyrl-lora bash -c 'source ~/lora_research/env.sh; cd ~/lora_research/SkyRL; \
  uv run --no-sync --extra megatron python ../scripts/analyze.py && \
  uv run --no-sync --extra megatron python ../scripts/make_report.py'
```

Outputs:
- `results/eval_curves.csv`
- `results/train_metrics.csv`
- `results/summary.json`
- `results/*.png`

### Update 2026-12-02 (signals only; single seed, step-30 checkpoints, post-hoc edits)
- **Fixed-text routing shift (routeshift.json):** no collapse. Top-8 overlap with base on math responses is 0.911 (per-expert r6), 0.885 (shared r48 α90) and 0.839 (shared r768 α256). On WikiText it is 0.98, 0.96 and 0.94. Gini on fixed text is unchanged (math 0.495 → 0.496–0.504), so the Gini growth seen in training reflects a shift in what the policy generates, not router collapse.
- **Damping per-expert r48 α32:** same pattern as r6. Cold experts add nothing (min(u,1): retention 0.99, wiki 0.80×). The top-64 mask gives retention 0.95 with wiki 0.66× and code 0.56×.
- **Load-gating shared r48 α90 after training (route-gated shared probe):**

  | gate | math retention | wiki KL | code KL |
  |---|---|---|---|
  | full | 1.00 | 0.0260 | 0.0116 |
  | min(u,1) | 0.95 | 0.0151 | 0.0068 |
  | top64 mask | 0.83 | 0.0088 | 0.0040 |
  | top48 mask | 0.79 | 0.0086 | 0.0039 |

  For comparison, ungated per-expert r6 has wiki 0.0095 and code 0.0042. Gating cuts shared drift about 3×, down to per-expert level, at a post-hoc cost of 17–21% of the math gain. That gap may close if the gate is in place during training (untested). Reading: shared drift is mostly leakage into cold experts, while per-expert drift is mostly from hot experts.
- **Literature check:**
  - ESFT (2407.01906) is SFT with full fine-tuning of selected experts on DeepSeek-V2-Lite. It finds strong retention of general ability. Its App. B groups experts into coarse experts, which is not a shared adapter.
  - MoE-Sieve (2603.24044) is SFT that applies per-expert LoRA to the per-layer top-25% experts. It matches full LoRA in domain and has no forgetting eval, no grouping and no RL.
  - 2609.05228 is a different "ACE" (inference-time expert skipping) and is not relevant here.
  - The grouping ACE is 2609.06072, "Adapter Consolidation across Experts". It is SFT on OLMoE, Qwen1.5-MoE, Moonlight and Kimi-Linear:
    - Groups are found by Louvain on the CKA of adapter outputs after a 150-step warm-up, then fixed.
    - Each group shares both A and B, at rank r_g = Σ r_e, with the parameter budget conserved. Router weights scale the update.
    - No experts are excluded by load.
    - Results: learned groups 75.61, random groups 74.72, full merge 73.57, LoRA 74.11.
    - Grouped execution covers fc1 only and speeds up training 1.31–1.48×. No forgetting eval.
  - EPnG (2607.01789) prunes and grows per-expert adapters by router statistics (SFT). Not yet read in full.
  - Still to check: DR-LoRA (2601.04823) and HELLoRA.
- **Load-gating shared r768 α256 after training (replicates r48):**
  - full: wiki KL 0.0925, code KL 0.0427.
  - min(u,1): retention 0.95, wiki 0.59×, code 0.52×.
  - top64: retention 0.82, wiki 0.35×, code 0.27×.
  - Caveat: math-gain/KL ratios across runs are not comparable, because each run's retention is measured on its own step-30 responses. The comparison against "lower α" (U-32: 41.3/42.4 %, wiki 0.010) needs online runs at matched math. See docs/superpowers/specs/2026-12-02-load-grouped-moe-lora-design.md.

## Gate 1: online route-gated pilot (2026-12-02, single seed 42, 30 steps; can only rule out, not confirm)
Source: `results/offline_diag/gate1_table.json` (built by `scripts/gate1_table.py`). Gates are applied during training; KL is measured with the gate applied.

| run | dev mean@4 | pass@4 | wiki KL | code KL | logprob gap |
|---|---|---|---|---|---|
| gated top64, α90 (α/√r 13) | 44.1 | 64.6 | 0.0184 | 0.0053 | 0.0137 |
| **gated top64, α125 (α/√r 18)** | **46.5** | 64.4 | **0.0151** | 0.0050 | 0.0164 |
| gated min(u,1), α90 | 42.65 | 58.6 | 0.0205 | 0.0072 | 0.0136 |
| U-90, s42 / s7 | 45.45 / 43.1 | 62.8 / 60.8 | 0.0263 / 0.0273 | 0.0105 / 0.0103 | 0.0128 / 0.0124 |
| U-32, s42 / s7 | 41.35 / 42.35 | 61.4 / 60.2 | 0.0103 / 0.0097 | 0.0042 / 0.0038 | 0.0163 / 0.0171 |
| P (per-expert r6, α32), s42 | 45.6 | 62.8 | 0.0095 | 0.0037 | 0.0130 |

Smoke check: gated top64 at step 5 has wiki KL 0.0048, against 0.0071 for ungated U-90. Gated ≤ ungated, as expected.

**Rules applied verbatim (spec §6):**
- **Kill 1 does not fire.** The best gated run scores 46.5 %, above the 41.9 % bar.
- **Kill 2 does not fire.**
  - No gated run is below 38 %.
  - The largest logprob gap is 0.0164, 1.3× the ungated 0.0124–0.0128, below the 2× limit.
- **→ ADVANCE.**

**Ruling (selection):** the selection filter "wiki KL ≤ 0.013" admits no gated run; the lowest is 0.0151.
- I picked **top64 α125**. It has the best dev mean@4 (46.5) and also the lowest wiki KL of the three gated runs, so it dominates the others on both axes.
- The choice of variant is therefore not sensitive to how the empty filter is resolved.
- Cost if wrong: none for the variant choice. The KL miss itself is flagged below.

**Readings (signals, single seed, U-90 seed spread ±1.2 pts):**
- **Against the ungated frontier.** On a straight line through the U-32 and U-90 seed means, a run at wiki KL 0.0151 would sit at about 42.6 %. Gated α125 is +3.9 pts above that line, and gated α90 is +1.0 pts. Both are inside or near the ±3-pt step-30 noise.
- **Gating cuts drift.** At equal α90, gating cuts wiki KL by 30 % (0.0184 vs 0.027) and code KL by 50 %, with the same math (44.1 vs 43.1–45.45).
- **Online gating drifts more than post-hoc gating.** Online top64 has wiki 0.0184, against 0.0088 for the post-hoc top64 mask on the ungated adapter. When the gate is on during training, the update concentrates in the hot experts, and they carry more of the off-domain drift.
- **Risk for Gate 2:** P reaches 45.6 % at wiki 0.0095. Gated α125 is at 1.58× P's wiki KL, above the 1.2× non-inferiority margin in Gate-2 Win check 2. On this pilot the gated arm would likely land on "Narrow claim", not "Win", unless the 100-step picture differs. Code KL is 1.35× P.
- Gate 2 is **not** launched (user decision), and the sensitivity probe (Tiers 1–3) may change the gate before Gate 2 anyway.

## Sensitivity probe Tier 1 + 3 (2026-12-02; post-hoc gates on U-90 s42 step 30; pre-registration: docs/superpowers/specs/2026-12-02-sensitivity-probe.md)
Report: `results/offline_diag/sens_e4_shared_r48_a90_s42_s30_report.{md,json}`.

**Signal check.** Split-half Spearman across 6,144 experts:
- GRPO utilities are noise: attr −0.008, util_norm 0.048, ratio −0.008.
- Fisher cost is reliable: 0.83.

So, per the rule, attr, util_norm and ratio cannot win.

**Pre-registered verdict, read literally:**
- `cost` "beats load" at M = 32, 64 and 96.
- mass, util_norm, attr and ratio do not.
- The outcome table has no row for "cost wins", because cost was meant as a pure-preservation reference.

**Why that verdict is not informative (control failure, found after unblinding):**
- The surrogate-retention axis R_s has 95% CIs about ±2 wide on 240 eval samples. "Not significantly worse on R_s" is therefore almost always true.
- The **random** control also satisfies the win rule against load at M = 32, 64 and 96. It loses KL but stays inside the R_s noise.
- The rule had no power on the utility axis. Any gate that keeps less KL "wins". I treat the cost "win" as vacuous, not as evidence.

**What the tight metrics show (R_nll = share of the own-rollout NLL gain kept; CIs ±0.01–0.02):**

| gate | R_nll | K_rel (share of full wiki+code KL) |
|---|---|---|
| load top-32 / 64 / 96 | 0.72 / 0.83 / 0.99 | 0.31 / 0.33 / 0.91 |
| cost (drop highest-Fisher) M112 / 96 / 64 | 0.71 / 0.66 / 0.45 | 0.17 / 0.16 / 0.16 |
| ratio M32 | 0.62 | 0.16 |
| random M32 / 64 / 96 / 112 | 0.25 / 0.49 / 0.92 / 0.99 | 0.17 / 0.20 / 0.55 / 0.92 |
| mass (≈ load) | same as load within CI | same as load within CI |

Readings (exploratory, post-hoc, one adapter):
- **Drift is concentrated in a few high-Fisher experts per layer.**
  - Dropping just the 16 highest-cost experts per layer (cost_M112) keeps 71% of the NLL gain at 17% of the KL.
  - load top-32 keeps the same 72% of the NLL gain at 31% of the KL, so it needs about 1.8× the drift.
  - The cost ranking is reliable across data halves.
- **Load and Fisher cost are nearly unrelated.** Per-layer Spearman is 0.21.
  - The coldest quarter of experts holds 34% of the Fisher cost on about 2.5K tokens each, against 84K for the hottest.
  - This matches the earlier "shared drift leaks into cold experts" reading.
  - But the costliest experts are spread across load ranks, which is why load gating leaves KL on the table.
- **K_rel is bimodal across gates (about 0.16 or 0.85 and above), not a smooth tradeoff.**
  - Gates that drop the top-16 Fisher experts collapse to K_rel ≈ 0.16.
  - util_norm and attr keep 32 low-load experts and still have K_rel ≥ 0.86. The experts they keep overlap heavily with load ranks 65–96.
  - Which specific experts drive the jump is not yet isolated. The intersection analysis is suggestive only (the set was built by intersecting masks).
- **The Fisher diagonal underpredicts total KL 2.65×** (wiki: predicted 0.0100, measured 0.0266). It ranks experts well but misses cross-expert terms in magnitude.
- **GRPO per-expert utility cannot be measured at this sample size** (224 scoring samples). A learned φ_e driven by the GRPO gradient alone would be fitting noise. That argues against "learned utility gates" and for preservation-side signals, which are reliable.
- **Caveat:** these are post-hoc gates. The Gate-1 online top64 run drifted about 2× more than the same mask post-hoc. With the gate in place during training, the update re-concentrates into the kept experts. So the cost advantage must be shown online.

## Sensitivity probe Tier 2: rank-wise gates + alignment (2026-12-02; report `sens_e4_shared_r48_a90_s42_s30_report2.md`)
**Pre-registered verdict: rank-wise gates do not beat expert-level gates.**
- rank_attr and rank_ratio win at 0 of 3 budgets.
- The rank attribution fails the signal check: split-half Spearman 0.007.
- The utility axis has the same R_s power problem as Tier 1.
- rank_ratio_K25 sits at the same K_rel as the best expert-level gate (ΔK 0.001 [−0.002, 0.003]). It adds nothing.
- Conclusion: a B·diag(d_e)·A parametrization driven by GRPO utility has no measurable signal to learn from at this sample size.

**Alignment (why a shared adapter works).** `share_ratio` = ‖Σ_e G_e‖² / Σ_e‖G_e‖²: 1 means orthogonal, about E means aligned, below 1 means conflict.

- **GRPO objective, B-space.**
  - Self-consistency (the fraction of experts with ⟨G_e^a, G_e^b⟩ > 0) is 0.73, 0.68, 0.75 and 0.66 at layers 0, 12, 24 and 36. These layers are readable.
  - Layer 47 is unreadable (0.54).
  - share_ratio is 0.39–1.14, cross-expert cosines are centred at 0 (p10/p90 about ±0.2–0.65), and half the off-diagonal mass is negative.
  - **Per-expert update directions are near-orthogonal, not aligned.** Under the pre-registered reading, sharing does not work because experts want the same update. It works because one rank-48 subspace can serve many near-orthogonal per-expert demands, i.e. capacity is not binding.
  - At layer 0 (share_ratio 0.39) there is mild net conflict.
- **Own-likelihood objective (the sharpening direction; a different question).**
  - Self-consistency is 0.89–0.97, share_ratio about 1.0 (0.83–1.10), and cosines ±0.05. The per-expert directions are orthogonal here too.
  - But the aggregate gradient is highly reproducible across halves (cos 0.6–0.99).
- **d-space (48-dim rank-gate gradients).** GRPO is unreadable at 3 of 5 layers (self-consistency 0.50–0.62). Own-likelihood is readable, with share_ratio 0.7–2.4: modest alignment within the shared rank basis.
- **Caveat.** B-space has about 10⁵ dimensions per expert, so near-zero cosines are the null expectation. "Orthogonal" here means "no detectable alignment above that null", not proven orthogonality.

## Sensitivity probe Tier 1b: Fisher exclusion vs controls (2026-12-02; exploratory pre-registered addendum; report `sens_e4_shared_r48_a90_s42_s30_report1b.md`)
**Pre-registered verdict: H1 fails, H2 fails, H3 holds → "Neither".**
- Every H1/H2 pair is **significantly lower on K_rel**.
- Every pair also **fails the R_nll non-inferiority margin (−0.03)**: ΔR_nll is −0.16 to −0.26.

**The canned outcome label "the cost advantage is just removing experts" is wrong, and the controls contradict it.**
- Size-matched random removal does nothing to drift:
  - load64_randx{4,8,16} sit at K_rel 0.31–0.32, the same as load64;
  - randx16 is at 0.94.
- Fisher-chosen removal does a lot:
  - load64_costx4 removes about 1 expert per layer on average, and K_rel falls from 0.325 to 0.165;
  - **costx2 (drop the top-2 Fisher experts in each layer, 1.6% of experts) cuts KL to 0.18× of full.**
- So Fisher finds drift far beyond chance. The same few experts also carry a large share of the in-domain NLL gain (costx2 R_nll 0.75), so excluding them is not free. That is what failed the margin.

**Facts about the Fisher-top experts:**
- Top-1 cost per layer is 22.8× the layer median.
- Their load rank has median 88 of 128 (IQR 58–118). They get 6.7K routed tokens, against a 24K median.
- Top-2 sets overlap 1.0 of 2 between data halves.
- Wiki-ranked and code-ranked top-2 sets overlap only 0.38 of 2. Yet H3 holds: the wiki-Fisher top-16 cuts code KL as much as the code-Fisher top-16 does (0.176 vs 0.172).

**Exploratory, not pre-registered (pair chosen after unblinding):**
- costx2 vs load top-32: ΔR_nll +0.030 [0.013, 0.046] and ΔK_rel −0.135 [−0.139, −0.130].
- costx4 vs load top-32: +0.026 [0.011, 0.043] and −0.139.
- So dropping 2 Fisher-top experts per layer post-hoc dominates keeping the 32 hottest, on both own-NLL retention and drift.

**Caveats:**
- R_nll is own-rollout likelihood, not reward.
- This is post-hoc on one adapter. Online gating re-concentrates drift (Gate 1).
- The decisive test is dev accuracy with the costx2 mask (SKYRL_EVAL_ONLY + gate npz), then an online pilot with those experts excluded.

**Hypothesis to check:** the "super experts" of arXiv 2507.23279 (Qwen3-30B-A3B has a handful of experts producing massive activations; pruning 3 of 6,144 breaks the model). Our high-Fisher experts appear in every layer, not just the early ones, so they are probably not the same set. Overlap is untested.

## Eval-only accuracy under post-hoc Fisher-excluded gates (2026-12-02 14:11 UTC; exploratory, designed after Tier-1b unblinding)

**Setup.**
- Adapter: U-90 s42 at step 30 (e4_shared_r48_a90_s42), loaded weights-only.
- SKYRL_EVAL_ONLY=1: no training.
- Eval: mean@8 on DAPO held-out 500 and AIME24 (30).
- Gates are post-hoc φ masks (results/gates/posthoc_*); the KL columns are Tier 1b's K_rel on the same masks.
- Script: scripts/analyze_evalonly.py → results/offline_diag/evalonly_gates.json.

| gate | experts kept / layer | held-out 500 mean@8 | Δ vs ungated [95% CI] | gain retained* | K_rel (Tier 1b) |
|---|---|---|---|---|---|
| ungated | 128 | 45.15 | — | 100% | 1.00 |
| costx2 (drop top-2 Fisher) | 126 | 42.95 | −2.20 [−3.80, −0.60] | 94% | 0.18 |
| costx4 (drop top-4 Fisher) | 124 | 42.88 | −2.27 [−3.87, −0.65] | 94% | ~0.17 |
| load top-32 | 32 | 39.05 | −6.10 [−7.90, −4.32] | 84% | 0.31 |

\*Base step-0 held-out accuracy is 8.05% (mean@4, from the source run's step-0 eval).

**Paired comparisons on held-out 500:**
- costx2 − top32 = **+3.90 pts [+2.32, +5.50]**;
- costx4 − top32 = +3.82 [+2.22, +5.45];
- costx2 − costx4 = +0.08 [−1.25, +1.43].

AIME24 (n=30) is too small to resolve anything: costx2 +1.25 [−2.1, +4.6], top32 −5.0 [−10.0, 0.0].

**Reading.**
- Removing the ~2 highest-Fisher experts per layer (1.6% of experts) removes ~82% of off-domain drift and costs 2.2 pts of
  held-out accuracy (6% of the gain). The cost is significant but small.
- It dominates the load top-32 gate on both axes: more accuracy at lower drift.
- This confirms Tier 1b's NLL result on actual accuracy: the drift experts carry a little of the gain, not most of it.

**Indicative only.** The probe's full-adapter wiki KL (0.0266) is close to kl_setA's U-90 value (0.0263). On that scale,
costx2 would sit near 0.005 wiki KL, below P's 0.0095. P's 45.6 is dev mean@4, though, so the two are not on a common eval.

**Caveats.**
- One seed and one adapter.
- Post-hoc masks: online gating drifted about 2× more than the same mask applied post-hoc in Gate 1.
- The design was chosen after unblinding.
- This motivates, but does not establish, an online Fisher-excluded gate. That would be a training run, which is proposed,
  not launched.

## Stage C: sequential math → code RL (v2, 2026-12-02 14:12–21:08 UTC; v1 was invalid, see the overnight doc)

**Setup.**
- Each run starts from a step-30 math adapter: weights-only, with fresh Adam, LR and dataloader.
- It then trains 30 steps of LCB code RL.
- Eval: mean@8 on DAPO held-out 500 (math retention) and LCB test 279, paired per problem against the step-0 eval.
- Report: results/stagec/stagec_report.md.

| arm | math held-out 0 → 10 / 20 / 30 (Δ @30 [95% CI]) | LCB 0 → 30 (Δ @30) |
|---|---|---|
| U-90 shared (pre-registered) | 45.7 → 45.5 / 45.7 / 46.2 (**+0.45 [−1.05, +1.93]**) | 28.5 → 34.0 (+5.47 [+3.45, +7.57]) |
| P per-expert | 45.6 → 45.0 / 45.9 / 46.4 (+0.78 [−0.85, +2.43])* | 28.8 → 38.7 (+9.90 [+7.62, +12.28]) |

\*P's step-30 eval ran eval-only from its step-30 checkpoint, after the user's pause (seqcode_P_s42_eval30). The
generation seed and config are the same as the in-run evals.

**Layout difference on the new task** (paired per problem, difference of gains, single seed each):
- LCB: gain(P) − gain(U-90) = **+4.44 pts [+1.57, +7.30]**.
- Math retention: +0.33 [−1.93, +2.62].

Per-expert adapters acquire the second task faster at equal retention. In a single task, Tier 2 found that capacity does
not bind for the shared r48 adapter (expert updates are near-orthogonal). A second task has to reuse the same shared B·A,
which is a plausible place where capacity starts to bind. Caveats: one seed per arm, and the arms start from different
math adapters, both near 45.6.

**Pre-registered go rule (U-90): FALLBACK.** Math drop is −0.45 pts [−1.93, +1.05], so there is no forgetting. Code RL
learns (LCB +5.5) without hurting math.
- At this budget, math→code is not a forgetting testbed. The continual-RL centerpiece needs the single pre-registered
  fallback (sql). That is NOT launched: it is the user's call.
- Routing: code rollouts overlap the math-hot top-32 experts at 0.30–0.41 per layer (random 0.25), and 63–65% of code
  routing mass falls in the math top-64. The two tasks share much of the expert pool, yet the gradients do not interfere
  enough to forget in 30 steps.

## Online Fisher-excluded gate pilot (2026-12-02 21:47 → 2026-12-03 00:37 UTC; pre-registered, user-approved)
**Setup.**
- Shared r48, α90, 30 steps, seeds 42 and 7.
- SKYRL_MOE_LORA_GATE = posthoc_costx2: φ=0 on the 2 highest-Fisher experts per layer (wiki+code Fisher of the finished
  U-90 s42 adapter, so this mask is an **oracle**), φ=1 on the other 126.
- Controls are U-90 s42/s7: identical config, ungated.

| run | held-out mean@4 @30 | Δ vs U-90 same seed [95% CI] | wiki KL | code KL | in-domain KL | train logprob gap |
|---|---|---|---|---|---|---|
| costx2 s42 | 43.35 | −2.10 [−4.65, +0.40] | 0.0052 | 0.0022 | 0.0281 | 0.0145 |
| costx2 s7 | 43.85 | +0.75 [−1.30, +2.80] | 0.0052 | 0.0021 | 0.0480 | 0.0141 |
| **2-seed mean** | **43.60** | −0.68 | **0.0052** | **0.0022** | 0.038 | |
| U-90 2-seed mean | 44.28 | — | 0.0268 | 0.0104 | 0.053 | 0.0138 (s42) |
| P (s42) | 45.60 | | 0.0095 | 0.0037 | 0.046 | |
| top64 α125 (s42) | 46.50 | | 0.0151 | 0.0050 | 0.071 | |
| ungated shared r1 (s42) | 37.90 | | 0.0052 | 0.0022 | 0.021 | |

**Pre-registered verdict: ADVANCE.** Wiki KL 0.0052 ≤ 0.0134 (0.19× U-90) and acc 43.60 ≥ 42.3.
- **Online drift did not come back.** The KL ratio is 0.19× online vs 0.18× predicted post-hoc. Gate 1's load gate, by
  contrast, drifted about 2× more online.
- **Not "just a smaller update".** Ungated shared r1 sits at the identical wiki/code KL and gets 37.9, so the gate buys
  +5.5 pts at equal drift.
- **Pareto front.** No KL-measured run reaches ≥ 43.35 at ≤ 0.0052 wiki KL.
- **vs P:** −2.0 pts for 0.55× the wiki KL and 0.59× the code KL, with 16× fewer adapter params. Not yet a domination.
- **Caveats.**
  - The mask is an oracle (the finished U-90 s42 adapter, wiki+code Fisher). s7 is the cleaner seed and matches.
  - P and top64 have 1 seed each.
- **Next** (pre-registered 00:40, running): a non-oracle wiki-only mask (zero-shot random probe, or a step-5 adapter), then
  α125 and α90 runs with it.

## Non-oracle Fisher masks: hub recovery (2026-12-03 00:47 UTC; pre-registered rule in the probe spec's last section)
Top-2 hubs per layer from **WikiText-only** Fisher (code is never seen by mask construction). Overlap is the mean over 48
layers of shared hubs with the oracle (posthoc_costx2: U-90 s42 step 30, wiki+code). Chance is 0.03. Script:
scripts/nonoracle_mask.py → results/offline_diag/nonoracle_mask_overlap.json.

| mask | source | vs oracle (of 2) | vs s30 wiki-only | split-half |
|---|---|---|---|---|
| s30 wiki-only | the oracle adapter, wiki only | 1.27 | — | 1.02 |
| **s5** | U-90 s42 step-5 adapter | **1.13** | 1.58 | 1.02 |
| s5x | U-90 s7 step-5 adapter | 1.06 | 1.42 | 1.08 |
| **rand** | frozen base model + random-direction probe (zero-shot) | **0.98** | 1.40 | 0.85 |

- Cross-mask agreement: s5–s5x 1.40, rand–s5 1.44, rand–s5x 1.29.
- **Reading.**
  - The hubs are **seed-robust**: two independent seeds' step-5 Fisher agree at 1.40 of 2.
  - They are **largely recoverable zero-shot**: a random-direction probe on the frozen base model agrees with s5 at 1.44,
    and with the step-30 wiki hubs at 1.40.
  - Recovery is near the sampling ceiling. One 64-sequence half of a wiki Fisher agrees with the other half at only
    ~1.0, so the hubs are a property of the base model plus the shared-adapter structure, identified up to Fisher-sample
    noise.
- **Pre-registered choice: s5.** rand needed ≥ 1.0 vs the oracle and got 0.98, a narrow miss.
  - Runs (scripts/experiments_nonoracle.json): s5 mask at α125 and α90 × seeds 42/7, plus **P s7** (second per-expert seed).
  - **Exploratory, not pre-registered:** rand mask at α125 × seeds 42/7. If zero-shot matches s5 online, it is the stronger
    method claim.
  - KL for all 7 runs is automatic (scripts/run_nonoracle_eval.sh).
- **Robustness (not pre-registered):** a second random-probe seed (rand1) overlaps the oracle at 0.85, rand0 at 1.33 and
  s5 at 1.42. Pooling rand0 and rand1 gives 0.94. The zero-shot hubs are stable across probe directions up to about one
  hub per layer of noise.

### Non-oracle runs: accuracy (2026-12-03 06:30 UTC; KL still running)
Held-out DAPO 500, mean@4 at step 30. Δ columns are paired per problem against the same-seed run, with a 95% bootstrap CI.

| arm | s42 | s7 | **2-seed** | Δ vs P same seed (s42 / s7) | 2-seed paired Δ vs P |
|---|---|---|---|---|---|
| **s5 mask, α125** (pre-registered headline) | 43.20 | 44.35 | **43.78** | −2.40 [−4.40, −0.45] / −1.60 [−3.85, +0.65] | −2.00 [−3.50, −0.57] |
| rand mask, α125 (exploratory, zero-shot) | 45.65 | 44.20 | **44.93** | +0.05 [−2.40, +2.50] / −1.75 [−3.80, +0.35] | −0.85 [−2.55, +0.88] |
| s5 mask, α90 | 41.45 | 41.40 | **41.43** | −4.15 / −4.55 | −4.35 [−5.88, −2.85] |
| oracle costx2, α90 (pilot) | 43.35 | 43.85 | 43.60 | −2.25 / −2.10 | |
| **P** (per-expert r48→6 α32) | 45.60 | **45.95** (new) | **45.78** | — | — |
| U-90 (ungated shared) | 45.45 | 43.10 | 44.28 | | |

- **Pre-registered α125 rule, accuracy half: s5 FAILS "matches P".** 43.78 < 44.6, whatever its KL turns out to be. It is
  reported as a frontier point once KL lands.
- **P's second seed confirms P.** 45.95 (s7) vs 45.60 (s42). P is now the best 2-seed accuracy we have (45.78).
- **Non-oracle s5 vs oracle at α90 costs ~2 pts** (41.43 vs 43.60). The s5 mask is only half-right (1.13 of 2 hubs per
  layer), and the wrong half appears to remove experts the task needs.
- **The zero-shot rand mask did better than s5 at α125** (44.93 vs 43.78) and clears the 44.6 accuracy bar, but it is
  exploratory (not the pre-registered mask), and its paired 2-seed Δ vs P (−0.85) is inside the CI. The s5 vs rand gap
  (1.15 pts) is within the ±3-pt step-30 seed noise; do not read it as "zero-shot is better" without more seeds.

### Non-oracle runs: KL and verdict (2026-12-03 06:43 UTC; scripts/run_nonoracle_eval.sh, kl_setA data)

| arm (2-seed mean, s42 / s7) | acc | wiki KL | code KL (held out from every mask) | in-domain KL |
|---|---:|---:|---:|---:|
| P per-expert | 45.78 | 0.0117 (0.0095 / 0.0138) | 0.0043 | 0.043 |
| rand α125 (exploratory) | 44.93 | 0.0062 (0.0060 / 0.0065) | 0.0023 | 0.044 |
| s5 α125 (pre-registered) | 43.78 | 0.0061 (0.0065 / 0.0056) | 0.0023 | 0.036 |
| s5 α90 | 41.43 | 0.0058 | 0.0024 | 0.038 |
| oracle costx2 α90 | 43.60 | 0.0052 | 0.0022 | 0.038 |
| U-90 | 44.28 | 0.0268 | 0.0104 | 0.053 |

- **Pre-registered verdict: s5 α125 is a frontier point, not "matches P".** Drift passes (0.0061 ≤ 0.0095), but accuracy
  fails (43.78 < 44.6).
- **Exploratory: rand α125 passes both halves.** It runs at 0.53× P's wiki and code KL, with Δ vs P −0.85 [−2.55, +0.88].
  It was picked after seeing two exploratory masks, so it is not a claim. Pooling the two non-oracle α125 masks (4 runs)
  gives 44.36.
- **Every gated arm lands in one narrow drift band** (wiki 0.0052–0.0062, code 0.0022–0.0024), whatever the mask or α.
  The gate sets drift; the mask and α set accuracy. s5 α125 vs α90 is +2.35 pts at the same drift.

### Super-experts-only post-hoc ablation (2026-12-03 06:55 UTC; U-90 s42 step 30; results/offline_diag/kl_se3_posthoc.json)

| post-hoc mask on U-90 s42 | experts off (of 6,144) | wiki KL | code KL | in-domain KL |
|---|---:|---:|---:|---:|
| none | 0 | 0.0263 | 0.0105 | 0.0584 |
| super experts only (L1E68, L2E92, L3E82) | 3 | 0.0061 (−77%) | 0.0026 (−75%) | 0.0309 (−47%) |
| costx2 (top-2 Fisher per layer) | 96 | 0.0047 (−82%) | 0.0021 (−80%) | 0.0287 (−51%) |

- 3 experts carry most of the post-hoc drift; the other 93 hubs add 5 more percentage points.
- **The effect is not off-domain-specific.** Removing the 3 super experts also halves in-domain KL. Gated online arms keep
  most of U-90's accuracy at the same lower in-domain KL, which suggests the super-expert part of the update is mostly a
  global perturbation, not task-useful change. That is a hypothesis; accuracy under the SE3 mask was not measured.
- Post-hoc only. Training with SE3 excluded lets the shared A/B re-adapt, so the online result can differ. An online SE3
  arm would need its own pre-registration.

## Super-expert overlap and literature check (2026-12-03 ~01:00 UTC)
**Super experts (Su et al., "Unveiling Super Experts in MoE LLMs", ICLR 2026, arXiv 2507.23279).**
- The paper lists 3 for Qwen3-30B-A3B: L1/E68, L2/E92, L3/E82. It reports that the same set appears in the Base model.
  Layer indexing is not stated in the paper.
- Our Fisher ranks, 0-based: **each is the #1 expert in its layer** under every score we have (oracle wiki+code s30,
  wiki-only s30, s5, and the zero-shot random probe). Cost is 10⁴–6×10⁵ × the layer median, and all 3 are in the oracle
  costx2 mask.
- Under 1-based indexing they rank 34–105 with cost 0.5–0.8× the median. Chance of three rank-1 hits is ~(1/128)³, so
  our data settles the paper's indexing as **0-based**.
- **Reading.** Super experts are the most extreme Fisher hubs, but they are only 3 of the 96 excluded experts (2 per
  layer × 48) and live in layers 1–3, while the hubs span every layer. Queued: a post-hoc KL comparison of
  super-experts-only exclusion vs costx2 on U-90 s42 (scripts/run_superexpert_ablation.sh, runs after the nonoracle
  KL chain). It answers "is the drift just the super experts?"

**Literature (verified by a citation pass; corrections to use in any write-up).**
- **Huan et al.**, ICML 2026, arXiv 2507.00432. The often-quoted "0.019 KL" is **IFEval** on UniReason-**Qwen3-14B** (RL),
  not Qwen3 generally (MATH-500 is 0.084; the SFT model 0.372/0.283).
- **RL's Razor** (Shenfeld, Pari, Agrawal), ICLR 2026, arXiv 2509.04259. Forgetting is predicted by forward KL to the
  base model on the new task. RL forgets less than SFT at equal performance.
- **Nemotron-Cascade 2** (NVIDIA tech report), arXiv 2603.19220. 30B-A3B. Cascade RL "does not fully eliminate capability
  drift" as environments grow, BUT domain RL stages are "remarkably resistant to catastrophic forgetting". The drift it
  describes is residual, not accumulating.
- **Retaining by Doing** (Chen, Razin, Narasimhan, Chen), ICML 2026, arXiv 2510.18874.
  - GRPO non-target drops range from −0.5 to 3.4% (Table 1) and 0.3–1.6% at small scale. **"0.5–2%" is not in the paper.**
  - KL vs forgetting gives r = 0.52 ("moderate").
  - Models are Llama/Qwen2.5, not Qwen3.
- **ESFT** (Wang et al., DeepSeek), **EMNLP 2024**, arXiv 2407.01906. Selects experts by in-domain average gate score or
  token selection ratio (cumulative to p) and trains only those. It is our mirror image: we exclude experts by
  off-domain Fisher.
- **Closest prior art to cite or contrast:**
  - DES-MoE, EMNLP 2025, 2509.16882: progressive freezing of domain-irrelevant experts;
  - FGGM, ICASSP 2026, 2601.18261: diagonal-Fisher binary masks, dense models;
  - EWC-LoRA, ICLR 2026, 2602.17559: Fisher on a shared LoRA;
  - an empirical PEFT-for-MoE study on Qwen3-30B-A3B-Base, 2610.26370 (preprint, only the abstract was read).
  - **Gap:** none found that combines Fisher-based expert exclusion with LoRA on an MoE and an off-domain drift measure.

## Intra-RL problem churn (2026-12-03 ~01:05 UTC; exploratory; no GPUs; scripts/analyze_churn.py → results/offline_diag/churn.json)
"Solved at t" means held-out per-problem mean@4 ≥ 0.5. Unrecovered = acc 0 at step 30; soft = acc < 0.5 at step 30.
- Hard unrecovered loss from step 10 → 30: U-90 3.9–5.2%, costx2 1.6–3.8%, P 2.8%, top64 3.1%. From step 20 → 30: 2.6–4.8% for all arms.
- Pooled over two seeds at t10: U-90 4.6% vs costx2 2.7%, with binomial SEs of about 1%. The direction favours costx2, but
  the gap is not significant at n ≈ 200 solved problems per run.
- **Noise floor** (two evals of identical weights): hard 1.2%, soft 14.6%. Soft churn (6–13%) is entirely sampling noise.
  Hard churn sits a few points above the floor in every arm.
- **Reading.** At 30 steps there is no clear intra-RL forgetting signal that separates the arms, which is consistent with
  Stage C. A churn claim would need longer runs and/or more eval samples per problem.

## Downstream retention, partial: MMLU 5-shot + ARC-C 25-shot (2026-12-03 10:00 UTC; round 1, 8 models; HellaSwag running)
Per-question paired bootstrap; 2-seed arms average the two seeds per question. ARC-C uses `acc` (not acc_norm).
Script: scratchpad ds_partial.py (to be folded into a repo script when HellaSwag lands).

| | MMLU (n=14,042) | ARC-C (n=1,172) |
|---|---:|---:|
| base | 81.01 | 65.53 |
| U-90 − base | −0.07 [−0.34, +0.19] | +0.85 [+0.00, +1.66] |
| P − base | +0.04 [−0.19, +0.25] | +1.19 [+0.43, +2.05] |
| costx2 α90 − base | +0.01 [−0.18, +0.20] | +0.30 [−0.34, +0.98] |
| costx2 − P | −0.03 [−0.22, +0.16] | −0.90 [−1.54, −0.30] |
| s5 α125 s42 − base (1 seed) | −0.03 | +0.00 |

- **No measurable forgetting on MMLU for any arm.** Every model is within ±0.15 pt of base; the CIs are about ±0.25.
  A 5× KL difference (U-90 wiki 0.027 vs gated 0.005) does not show up in MMLU at 30 steps.
- **ARC-C goes up slightly after math RL**, by about 1 pt for U-90 and P. The gated arm gains less (−0.90 vs P, CI
  excludes 0). Lower drift also gives less positive transfer here.
- At this training length, "lower KL" cannot be sold as "less forgetting" on these benchmarks. The drift claim needs a
  regime where forgetting actually happens (longer training or sequential tasks) before it is more than a KL result.

## Super-experts-only online gate: pre-registered verdict (2026-12-03 17:00 UTC; spec: sensitivity-probe.md last section)
| arm (2-seed, s42 / s7) | acc | wiki KL | code KL | in-domain KL |
|---|---:|---:|---:|---:|
| **SE3 α90** (3 of 6,144 experts gated) | **45.13** (46.20 / 44.05) | **0.0093** (0.0080 / 0.0107) | 0.0031 | 0.034 |
| P | 45.78 | 0.0117 | 0.0043 | 0.043 |
| U-90 | 44.28 | 0.0268 | 0.0104 | 0.053 |

- **Verdict: "matches P at lower drift" (PASS)**: acc 45.13 ≥ 44.6 and wiki KL 0.0093 ≤ 0.0095. The drift half passes
  narrowly. "Dominates" fails (45.13 < 45.78).
- Paired 2-seed: vs P −0.65 [−2.23, +0.90]; vs U-90 +0.85 [−0.63, +2.35]; vs rand α125 +0.20 [−1.35, +1.73].
- Prediction check: accuracy as predicted (U-90-like or better). Drift is higher than predicted (0.0093 vs 0.006–0.008;
  post-hoc on U-90 s42 was 0.0061). Online, the shared A/B moves some drift into other experts, but most of the post-hoc
  reduction survives: 0.35× U-90 wiki KL and 0.30× code KL.
- Every expert trains except 3; the mask is a published list; no Fisher pass, data or α change is needed.

## High-step-size shared r768: post-hoc SE3 KL and downstream (2026-12-03 15:34–17:15 UTC; exploratory, 1 seed)
| e3_shared_r768_s42 @30 | DAPO acc | wiki KL (no gate → SE3) | code KL | in-domain KL | MMLU Δ vs base | ARC-C Δ |
|---|---:|---|---|---|---|---|
| α256 | 45.55 | 0.0947 → 0.0241 (−75%) | 0.0396 → 0.0065 (−84%) | 0.079 → 0.044 (−44%) | **−0.87 [−1.25, −0.51]** | −0.17 |
| α362 | 42.10 | 0.1223 → 0.0239 (−80%) | 0.0555 → 0.0057 (−90%) | 0.108 → 0.072 (−33%) | **−0.90 [−1.35, −0.48]** | −0.85 |

- **First measurable forgetting.** Every r48 arm (wiki KL ≤ 0.027) stays within ±0.15 of base MMLU. The high-step-size
  r768 checkpoints (wiki KL ≥ 0.095) lose about 0.9 pt, and the CI excludes 0. Small, but real.
- In that regime the 3 super experts again carry most of the off-domain drift (75–80% wiki, 84–90% code).
- Not yet measured: whether masking them restores MMLU (post-hoc lm-eval with the gate) or prevents the drift online.

## Downstream: HellaSwag (0-shot, acc), round 1
- Base 62.13. Every 30-step r48 arm gains slightly: U-90 +0.62 (both seeds), P +0.43 / +0.07, costx2 +0.35 / +0.26,
  s5 α125 s42 +0.12. No forgetting. Gated and per-expert arms gain a bit less than U-90.

## r768 SE3 mask (a): post-hoc MMLU recovery, pre-registered verdict (2026-12-03 22:50 UTC; spec: sensitivity-probe.md, "r768 MMLU recovery and prevention")
Seed 42, step 30. Same lm-eval settings as the ungated runs. MMLU n = 14,042; 95% per-question paired bootstrap.
DAPO: held-out mean@8, eval-only, paired over the same 500 problems.

| ckpt | MMLU ungated → masked | masked − ungated | masked − base | lost answers returned | gained answers removed | DAPO mean@8 unmasked → masked (Δ) |
|---|---|---|---|---|---|---|
| α256 (primary) | 80.15 → 80.96 | **+0.82 [+0.43, +1.20]** | −0.05 [−0.27, +0.17] | 367/436 (84%) | 257/314 (82%) | 44.73 → 43.77 (−0.95 [−2.65, +0.75]) |
| α362 | 80.11 → 81.13 | **+1.02 [+0.59, +1.45]** | +0.11 [−0.13, +0.36] | 480/554 (87%) | 343/427 (80%) | 41.40 → 44.25 (**+2.85 [+0.85, +4.88]**) |

Base MMLU is 81.01.

- **Verdict: FULL RECOVERY at both checkpoints, but the selectivity rule FAILS.**
  - Recovery: the masked − ungated CI excludes 0.
  - Full recovery: masked is indistinguishable from base.
  - Selectivity fails because R_lost (84%) is less than 2 × R_gained (82%). The mask is a general reversion toward base on MMLU, not targeted repair.
- **What the non-selectivity does show.** The ungated adapter flips 750 MMLU answers (5.3%) in both directions. Zeroing
  the LoRA on 3 of the 6,144 expert slots undoes more than 80% of them. Only 121 of the 13,292 items where base and ungated
  agree change (0.9%; the noise floor). So nearly all of the r768 adapter's effect on MMLU, good and bad, passes through
  the three super experts.
- **DAPO cost of the mask.**
  - α256: no significant cost (−0.95, CI spans 0).
  - α362: the mask *raises* held-out accuracy by 2.85. In the over-stepped checkpoint, the super-expert LoRA hurts the
    target task too. This is a secondary result from one seed.
- **Caveats.**
  - One seed, one training run per α.
  - The eval-only unmasked α256 scores 44.73 on mean@8, against 45.55 on the training-time mean@4. Same checkpoint;
    the difference is the sampling.

### (b) online prevention: partial (DAPO + KL in; MMLU running, ETA ~00:20 UTC)
- DAPO held-out mean@4, paired vs ungated e3_shared_r768_a256_s42:
  - step 30: 46.80 vs 45.55, **+1.25 [−1.30, +3.80]**. The DAPO criterion (≥ −1.5) is met.
  - steps 10 and 20: +0.55 and +0.70.
- KL at step 30, comparing online SE3 / ungated / ungated with the post-hoc mask:

  | | online SE3 | ungated | ungated + post-hoc mask |
  |---|---|---|---|
  | wiki | **0.084** | 0.095 | 0.024 |
  | code | 0.016 | 0.040 | 0.0065 |
  | in-domain | 0.061 | 0.079 | 0.044 |

- **Gating online does not reproduce post-hoc masking.**
  - Online gating removes only ~11% of the wiki drift; post-hoc masking removes 75%. Code drift falls 60%.
  - With the super experts excluded from the start, the off-domain drift mostly re-forms in the other experts.
  - The r48 SE3 online run showed the same thing on a smaller scale: wiki 0.0093 vs the predicted 0.006–0.008.
  - The MMLU verdict for (b) is still pending.

### (b) online prevention: pre-registered verdict, **SUCCESS** (2026-12-04 00:05 UTC; seed 42)
MMLU, n = 14,042, paired:

| comparison | Δ MMLU |
|---|---|
| online SE3 − ungated | **+0.85 [+0.46, +1.23]** |
| online − base | −0.02 [−0.26, +0.21] |
| online − post-hoc mask | +0.03 [−0.21, +0.27] |

- MMLU: online SE3 80.99, ungated 80.15, base 81.01.
- DAPO: +1.25 [−1.30, +3.80] (see above).
- **Both rules pass.** Gating online gives the same MMLU outcome as masking post hoc, with equal or better DAPO.
- Churn vs base: 142 answers lost and 139 gained, against 436 and 314 for ungated.
- **The KL prediction was wrong.** I expected partial recovery at best, because online wiki KL stays high (0.084 vs 0.095).
  But that relocated drift does not cost MMLU. In this regime, wiki KL is not a good proxy for MMLU forgetting; what
  matters is *where* the drift sits.
- Next, as pre-registered and running since 00:13 UTC: gate_se3_r768_a256_s7 (GPUs 0–3) and ungated e3_shared_r768_a256_s7
  (GPUs 4–7), each followed by MMLU.

### Seed-7 replications of (a) and (b): pre-registered verdict, **UNINFORMATIVE** (2026-12-04 03:40 UTC)
The precondition fails: ungated s7 does not forget.

| comparison (MMLU, n = 14,042, paired) | seed 7 | seed 42 |
|---|---|---|
| ungated − base (precondition: CI upper < 0) | **+0.06 [−0.31, +0.43]** (fails) | −0.87 [−1.26, −0.48] |
| post-hoc mask − ungated | −0.18 [−0.53, +0.17] | +0.82 [+0.43, +1.20] |
| post-hoc mask − base | −0.12 [−0.36, +0.11] | −0.05 [−0.27, +0.17] |
| online SE3 − ungated | −0.15 [−0.51, +0.23] | +0.85 [+0.46, +1.23] |
| online SE3 − base | −0.09 [−0.36, +0.17] | −0.02 [−0.26, +0.21] |
| online − post-hoc | +0.03 [−0.23, +0.28] | +0.03 [−0.21, +0.27] |

- MMLU s7: base 81.01, ungated 81.07, post-hoc mask 80.89, online SE3 80.92.
- Ungated s7 − ungated s42: **+0.93 [+0.53, +1.31]**. Seed-to-seed variation in forgetting is as large as the
  forgetting itself. The s42 forgetting does not replicate.
- DAPO, s7:
  - post-hoc mask − unmasked mean@8: −3.02 [−4.60, −1.45] (45.17 → 42.15). Fails the ≥ −1.5 rule.
  - online − ungated mean@4 at step 30: +0.65 [−1.55, +2.90]. Passes the ≥ −1.5 rule.
- Selectivity, s7, relative to ungated s7 (344 lost and 352 gained vs base):
  - post-hoc: 256/344 lost come back, 83/352 gained are kept;
  - online: 263/344 lost come back, 87/352 gained are kept.
  - The gates pull both seeds back toward base. On s7 the losses and gains cancel, so there is no net MMLU change.
- **2-seed pooled** (pre-registered, no rule attached; mean of per-seed deltas, independent bootstrap over questions per
  seed):

  | | Δ MMLU |
  |---|---|
  | ungated − base | −0.41 [−0.67, −0.14] |
  | post-hoc − ungated | +0.32 [+0.07, +0.58] |
  | post-hoc − base | −0.09 [−0.25, +0.08] |
  | online − ungated | +0.35 [+0.09, +0.62] |
  | online − base | −0.06 [−0.24, +0.12] |
  | online − post-hoc | +0.03 [−0.15, +0.21] |

  - DAPO pooled points: post-hoc mask −1.99 (−0.95, −3.02); online +0.95 (+1.25, +0.65).
- **Reading.**
  - The pre-registered replication is uninformative, not failed, and per the rule no further seeds are added.
  - What holds on both seeds: either SE3 gate keeps MMLU equal to base (CIs within ±0.4).
  - Online gating never cost DAPO. Post-hoc masking cost −3.0 on s7.
  - The "fixes forgetting" claim rests on one seed in which forgetting happened.
  - Per the sink-test spec, the s7 sink test is not run (it was conditional on this precondition).

### Sink-token test (s42): pre-registered verdict, **SINK-MEDIATED; not more selective** (2026-12-04 04:05 UTC)
MMLU, n = 14,042, paired. U = ungated r768 α256 s42; A = SE3 gated at all tokens (post hoc).

| condition | MMLU | − U | − A | − base | R = (X−U)/(A−U) | L_back /436 | G_kept /314 |
|---|---|---|---|---|---|---|---|
| A (SE3, all tokens) | 80.96 | +0.82 | — | −0.05 | 1 | 367 | 57 |
| **pos0** (SE3 gated at the first token only) | 80.85 | **+0.71 [+0.33, +1.08]** | −0.11 [−0.33, +0.10] | −0.16 [−0.38, +0.06] | **0.86 [0.59, 1.15]** | 363 | 56 |
| posgt0 (SE3 gated everywhere except the first token) | 80.10 | −0.05 [−0.25, +0.16] | −0.87 [−1.25, −0.48] | −0.92 [−1.30, −0.53] | −0.06 [−0.41, 0.18] | 68 | 268 |

- **Sink-mediated: PASS.** R(pos0) = 0.86 ≥ 0.5, and pos0 − U CI lower bound +0.33 > 0.
- **More selective: FAIL.** G_kept(pos0) − G_kept(A) = −1 [−14, +12].
- pos0 gives the same answer as A on 98.4% of questions. posgt0 is indistinguishable from ungated.
- **Reading.**
  - The whole MMLU-forgetting effect of this adapter comes from the super experts' LoRA delta at a single token
    position: the first token, which is the attention sink.
  - Removing it there, and nowhere else, reproduces whole-expert masking almost answer for answer.
  - The same delta at every other token has no measurable MMLU effect.
  - Selectivity does not improve: the gains and losses both run through the sink. So, per the spec, the subspace
    projection follow-up is not triggered.
- **Caveats.**
  - In MMLU 5-shot, position 0 is the same instruction token for every item.
  - DAPO cannot be measured under token scopes (vLLM path).
  - Single checkpoint. The s7 run is skipped per the spec, because ungated s7 does not forget.
- The KL for pos0 and posgt0 (secondary, no rule) is running.
- **KL by scope (secondary; wiki / code / in-domain, kl_ab):**

  | scope | wiki | code | in-domain |
  |---|---|---|---|
  | ungated | 0.0947 | 0.040 | 0.079 |
  | SE3 all tokens | 0.0241 | 0.0065 | 0.044 |
  | **pos0** | **0.0280** | 0.0081 | 0.061 |
  | posgt0 | 0.0908 | 0.0379 | 0.052 |

  - The double dissociation also shows in off-domain KL: token 0 carries 94% of the wiki-KL reduction from whole-expert
    masking, and the other tokens carry 5%.
  - In-domain KL goes the other way: posgt0 0.052 vs pos0 0.061. That is consistent with SE3's non-sink tokens
    carrying part of the in-domain (math) update.

### Sink-Null subspace fit (2026-12-04 04:27 UTC; diagnostics only, `results/gates/sinknull/fit_diagnostics.json`)
- Data-free: all 151,669 token ids were fed to the base model as one-token sequences.
- **Nearly every token id routes to the super expert at position 0:**
  - (1,68): 151,445 / 151,669;
  - (2,92): 151,598;
  - (3,82): 151,606.
- **Dimensionality of the token-0 inputs:**
  - (1,68): fc1 input is diffuse (k = 1 captures 37%, k = 16 captures 49%); fc2 input is rank-1 (99.8%).
  - (2,92) and (3,82): both inputs are rank-1 (100.0%).
  - So once layer 1 has written the massive activation, every first token looks identical to the later super experts,
    whatever its identity.
- **Coverage of the actual eval first tokens:**
  - The first tokens are MMLU "The" (785) and DAPO `<|im_start|>` (151644).
  - (1,68) fc1 is covered 0.26 / 0.22 at k = 1. Everything else is ≥ 0.999.

### Sink-Null on Qwen: k screen (2026-12-04 05:01 UTC; pre-registered)
- Wiki KL: k = 1 0.02409, k = 4 0.02411, k = 16 0.02407. The threshold is 0.0413, so all pass and **k = 1** is chosen.
- Code KL: 0.0065 (k = 1). In-domain KL: 0.0447.
- **These equal whole-expert SE3 masking** (0.0241 / 0.0065 / 0.0444) to 3 decimals, and are lower than the pos0
  gate (0.0280).
- Reading: a single direction per super expert carries essentially all of its adapter effect on these distributions.
  Projecting it off behaves like masking the expert, plus the few non-token-0 sink-like tokens that the pos0 gate
  misses.
- Expectation, stated before the result: the s7 math cost will be similar to masking (−3.0). The DAPO eval-only will
  decide rule 3.

### Automatic detector (2026-12-04 05:05–05:12 UTC)
- **Qwen calibration.** As pre-registered, the rule returned SE3 + 6 layer-46 experts (late-layer massive outputs), so
  the check FAILED. The amended rule (the SE paper's L < 0.75·n cutoff; a flagged deviation, see spec) returns exactly
  SE3. That is fragile: the runner-up is at 9.5% vs the 10% cutoff.
- **OLMoE-1B-7B-0125 base** (amended rule, all 50,280 ids):
  - 111 experts take token 0 for at least half of the ids.
  - **Detected: (1,11), (1,18), (2,30), (3,39), (6,18), (9,8).**
  - Overlap with the other session's sets: activation rule {(1,9), (1,18), (2,30), (4,27)} shares (1,18) and (2,30).
    The Fisher set {(2,30)} is included.
  - Peaks are far smaller and less separated than on Qwen: max 55 vs 717, decaying 55, 37, 16, 14, 12, 8.
  - Token-0 inputs are rank-1 from layer 2 on (95–100%). The layer-1 experts' fc1 input is diffuse (35%), as in Qwen.

### Sink-Null on Qwen: s7 math (2026-12-04 05:15 UTC; pre-registered rules 2–3)
DAPO held-out mean@8, n = 500, paired by problem, checkpoint e3_shared_r768_a256_s7 step 30:

| variant | acc | − unmasked |
|---|---|---|
| unmasked | 45.17 | — |
| SE3 whole-expert mask | 42.15 | −3.02 [−4.60, −1.45] |
| **Sink-Null k = 1** | **42.55** | **−2.62 [−4.20, −1.08]** |

- Sink-Null − mask: +0.40 [−0.88, +1.65].
- **Rule 2 (≥ −1.5): FAIL.** **Rule 3 (> 0 vs mask): point estimate passes (+0.40), but the CI includes 0.**
- **Verdict: Sink-Null does not strictly beat whole-expert masking.**
  - Its math cost is the same as masking's, as the KL screen predicted.
  - Per the pre-registration, online SE3 gating stays the flagship. Its DAPO was +1.25 (s42) and +0.65 (s7).
  - Sink-Null is reported as a mechanism probe: one direction per super expert carries both the forgetting and part
    of the math gain.
- Remaining pre-registered Qwen evals continue: s42 DAPO; MMLU for SN and RAND; RAND KL.
- Verification note: the Ray worker logs do not contain the export counter lines. Evidence that the projection was
  applied:
  - the run loaded sinknull_k1.npz (gate-mismatch warning in the run log);
  - the eval-only guard did not refuse it;
  - the accuracy differs significantly from unmasked.

### Sink-direction capture of the shared adapter (2026-12-04 ~05:25 UTC; diagnostic, not pre-registered)
Measured on fc2 ΔW = B·A at step 30 (shared r768, α256). top1 = share of ‖ΔW‖² in the leading singular direction;
align = ‖ΔW u‖²/‖ΔW‖², with u the SE's token-0 fc2 input direction (Sink-Null fit). A random direction gives 1/768 =
0.13%.

| run | top1 L1 / L2 / L3 | align L1 / L2 / L3 | median top1, 48 layers |
|---|---|---|---|
| ungated s42 | 57.9 / 93.5 / 86.3% | 23.7 / 33.3 / 30.4% | 5.4% |
| online SE3 s42 | 6.2 / 13.0 / 8.0% | 0.10 / 0.12 / 0.12% | 6.1% |
| ungated s7 | 44.5 / 87.8 / 80.9% | 19.0 / 27.4 / 25.4% | 5.9% |
| online SE3 s7 | 4.9 / 14.8 / 14.8% | 0.12 / 0.12 / 0.14% | 4.9% |

- Without the gate, the early-layer shared adapter puts 20–33% of its update on the sink direction (about 200× chance)
  and becomes nearly rank-1 there. This happens on both seeds. Gating SE3 during training brings it to chance.
- The likely cause: the SE's massive token-0 activation dominates the shared A gradient in those layers.
- **Caveat.** s7 shows the same capture but no MMLU forgetting. So the sink edit is the route, not a sufficient cause.
  The post-hoc math loss (−3.0 / −2.6 on s7) indicates the sink edit also carries part of the math gain. Online gating
  makes RL learn without it.
- Math online vs ungated is not significant (+1.25 [−1.30, +3.80]; +0.65 [−1.55, +2.90]). No capacity claim is made.
- Credit: the other research agent's diagnostic; numbers re-computed here.
- **OLMoE (same diagnostic; rank-8 shared adapters; chance alignment = 1/I = 0.098%).**
  - Ungated full_s{42,7,13}: L2 top1 = 46.7 / 47.9 / 35.1% (median over 16 layers ≈ 21%).
  - sg_hard (only (2,30) gated during training): L2 top1 = 23.8 / 22.1 / 26.5%. So expert (2,30) drives layer 2's
    update concentration.
  - **But sink alignment is at chance in every detected layer**: 0.00–0.23% for full and sg_hard alike.
  - The Qwen "sink capture" does **not** reproduce on OLMoE. Its sink is about 13× weaker (peak 55 vs 717). The OLMoE
    training-time arm therefore tests the method without this mechanism behind it.
- **s42 math (reported, no rule):** Sink-Null 43.20 vs unmasked 44.73: −1.52 [−3.17, +0.15]. Sink-Null − mask:
  −0.57 [−1.90, +0.75].
  - Across both seeds Sink-Null and masking cost about the same math: s42 −1.5 / −1.0, s7 −2.6 / −3.0.

### Correction (2026-12-04 ~06:00 UTC): OLMoE's sink is NOT weaker
- Earlier entries said OLMoE's sink is "about 13× weaker (peak 55 vs 717)". That compared raw activations across
  models, which is invalid: OLMoE's activations are about 20× smaller overall.
- Normalized to each model's median expert peak (the other session's `scripts/sink_screen.py`,
  results/gates/sink_screen/):

  | model | top sink peak / median expert peak |
  |---|---|
  | Qwen | 1,170× |
  | OLMoE | 1,096× |
  | DeepSeek-V2-Lite | 828× (a single expert, L3 E54) |

- So sink weakness does **not** explain the null OLMoE results (no sink alignment; sg_hard −0.24 MMLU vs full).
  The leading hypothesis is now the training setup: high-lr SFT forgetting may be mostly non-sink. That is a
  hypothesis.

### OLMoE stage-1 arms from the other session, scored vs full (2026-12-04 ~06:05 UTC; same-seed paired, n = 14,042 MMLU)
| arm (gate during training) | seed | MMLU-optlik vs full | share of forgetting recovered | GSM8K vs full | wiki KL (full 0.113) |
|---|---|---|---|---|---|
| activation {(1,9),(1,18),(2,30),(4,27)} | 42 | +0.21 [−0.31, +0.76] | ~10% of 2.03 | −2.07 [−5.11, +0.98] | 0.122 |
| sg_soft (Fisher soft gate) | 42 | +0.40 [−0.16, +0.94] | ~20% | −2.39 | 0.103 |
| sg_soft | 7 | +0.13 [−0.36, +0.62] | ~4% of 3.21 | −0.76 | — |
| sg_soft | 13 | −0.05 [−0.59, +0.49] | ~0% | +0.76 | — |
| sg_hard (only (2,30)), 3-seed mean | — | −0.24 | 0% | — | 0.109 (s42) |

- **No gate recovers OLMoE's forgetting.** activation_s42 (4 sink-adjacent experts incl. (1,18), (2,30)) recovers about
  10% with the CI spanning 0, has a GSM8K point cost of −2, and its wiki KL is *higher* than full.
- MMLU free-form shows small consistent gains (+0.55 to +0.61 on 3 of 4 runs, CIs just above 0). That is reported,
  not over-read.
- Consistent with "OLMoE's high-lr SFT forgetting is mostly not sink-mediated". activation_s7/s13 and our
  detected-expert arm are pending.

### OLMoE stage-1 pooled vs full (2026-12-04 06:47 UTC; mean of per-seed deltas, per-seed bootstrap; full forgets −2.33 on average)
| arm (during training) | seeds | MMLU-optlik vs full | recovered | GSM8K vs full |
|---|---|---|---|---|
| sg_hard (2,30) | 3 | −0.24 [−0.55, +0.06] | 0% | −1.09 [−2.76, +0.62] |
| sg_hard_t1000 (2,30) | 3 | −0.03 [−0.36, +0.28] | 0% | −1.49 |
| sg_soft | 3 | +0.16 [−0.15, +0.45] | 7% | −0.80 |
| activation (4 experts) | 3 | −0.05 [−0.37, +0.25] | 0% | −1.67 [−3.45, +0.15] |
| random gate (2,8) | 3 | **−0.85 [−1.13, −0.56]** | worse | −0.25 |
| **lr_quarter** | 1 (s42) | **+1.65 [+1.08, +2.25]** | **81%** | **+2.50 [−0.54, +5.55]** |

- On OLMoE SFT, every expert gate is null.
- The random single-expert gate makes forgetting *worse*. That is unexpected and worth noting.
- A 4× lower learning rate (one seed so far) recovers most of the forgetting **and** keeps or raises GSM8K. So the
  locked lr 2e-3 is over-stepped, as the stage-0 table already suggested (lr 5e-4 dominated).
- In this setup, forgetting is mostly a step-size artifact, not a sink-expert effect.

### Sink-Null on Qwen: s42 MMLU (2026-12-04 07:40 UTC; pre-registered rules 1 and 4)
MMLU 5-shot, n = 14,042, paired by item against the same checkpoint (e3_shared_r768_a256_s42 step 30). U = ungated
80.15; A = SE3 whole-expert mask 80.96; base 81.01. Paired bootstrap over items (10,000 resamples, seed 0); this
reproduces the sink-test row for pos0 exactly (R = 0.86 [0.59, 1.15]).

| variant | MMLU | − U | − A | − base | R = (X−U)/(A−U) | L_back /436 | G_kept /314 |
|---|---|---|---|---|---|---|---|
| **Sink-Null k = 1** | **81.16** | **+1.01 [+0.64, +1.38]** | +0.19 [−0.01, +0.41] | +0.14 [−0.07, +0.36] | **1.23 [0.98, 1.71]** | 371 | 64 |
| random direction k = 1 | 79.98 | −0.16 [−0.36, +0.03] | −0.98 [−1.37, −0.60] | −1.03 [−1.42, −0.65] | **−0.20 [−0.61, 0.03]** | 51 | 267 |
| pos0 (for reference) | 80.85 | +0.71 [+0.33, +1.08] | −0.11 [−0.33, +0.10] | −0.16 [−0.38, +0.06] | 0.86 [0.59, 1.15] | 363 | 56 |

- **Rule 1 (MMLU recovery): PASS.** SN − U lower bound +0.64 > 0, and R(SN) = 1.23 ≥ 0.5.
- **Rule 4 (specificity): PASS.** R(RAND) = −0.20 < 0.5. The random direction is indistinguishable from ungated
  (98.6% same answers).
- **RAND KL (secondary, no rule):** wiki 0.0948 / code 0.0397 / in-domain 0.0789, equal to ungated
  (0.0947 / 0.040 / 0.079). Sink-Null: 0.0241 / 0.0065 / 0.0447.
- **Overall verdict unchanged:** rule 2 failed (s7 math −2.62), so Sink-Null does not strictly beat whole-expert
  masking. Online SE3 gating stays the flagship; Sink-Null is the mechanism probe.
- **Reading.** Projecting one input direction per super expert (3 directions in a 2048/768-dim space) gives all of
  whole-expert masking's MMLU recovery (98.4% same answers as the mask; SN − base CI covers 0), while a random
  direction in the same experts gives none. Forgetting on this checkpoint lives in the sink direction, not in the
  experts as a whole. Single seed (s42 is the only seed that forgets).

### OLMoE stage 1: lower learning rate, all 3 seeds (2026-12-04 07:45 UTC; family arms for H-match, no rule of their own)
Pooled over seeds 42/7/13 (mean of per-seed deltas, per-seed bootstrap); vs full (lr 2e-3), which forgets −2.33 MMLU on average.

| arm | MMLU-optlik vs full | per seed | recovered | GSM8K vs full | per seed |
|---|---|---|---|---|---|
| **lr_quarter (5e-4)** | **+2.01 [+1.65, +2.38]** | +1.65 / +3.10 / +1.28 | **86%** | **+2.87 [+1.12, +4.53]** | +2.50 / +2.50 / +3.59 |
| lr_half (1e-3) | +1.58 [+1.26, +1.90] | +1.32 / +2.39 / +1.03 | 68% | +1.78 [+0.07, +3.48] | +1.63 / +1.85 / +1.85 |
| rank1 (s42 only so far) | +0.78 [+0.07, +1.47] | — | 38% (of −2.03) | −0.76 [−3.92, +2.39] | — |

- The single-seed lr_quarter result replicates: every seed recovers most of the forgetting and gains GSM8K.
- The lower-lr family dominates every expert gate (all gates ≤ 7% recovery). On this OLMoE SFT setup, forgetting is a
  step-size effect.

### Sink-Null on Qwen: MMLU (2026-12-04 07:22 UTC; pre-registered rules 1 and 4; s42, n = 14,042)
| variant | MMLU | − ungated | − mask | − base | R = (X−U)/(A−U) |
|---|---|---|---|---|---|
| Sink-Null k = 1 | 81.16 | **+1.01 [+0.64, +1.38]** | +0.19 [−0.01, +0.41] | +0.14 [−0.07, +0.36] | **1.23 [0.98, 1.71]** |
| random direction k = 1 | 79.98 | −0.16 [−0.36, +0.03] | −0.98 [−1.37, −0.60] | −1.03 [−1.42, −0.65] | −0.20 [−0.61, 0.03] |

- **Rule 1 (MMLU recovery): PASS.** Sink-Null restores MMLU to base, matching or exceeding the whole-expert mask. It
  agrees with the mask on 98.4% of answers.
- **Rule 4 (specificity): PASS.** A random rank-1 direction in the same experts does nothing (R = −0.20). Its KL
  stays at ungated level: wiki 0.0948, code 0.0397, in-domain 0.0789.
- **Overall Sink-Null verdict (pre-registered): does NOT strictly beat masking**, because rule 2 (s7 math ≥ −1.5)
  failed. Rule 3 passed on the point estimate only.
- **Reading.**
  - The sink direction is specifically what matters: 1 direction per expert, versus a random 1 direction.
  - Removing it post hoc restores MMLU fully, but it also takes the math that rides on it (s7 −2.62).

### OLMoE: step-size and rank arms, pooled vs full (2026-12-04 ~08:25 UTC; 3 seeds each)
| arm | MMLU-optlik vs full | recovered | GSM8K vs full |
|---|---|---|---|
| 4× lower lr (lr_quarter) | +2.01 [+1.65, +2.38] | 86% | +2.87 |
| 2× lower lr (lr_half) | +1.58 [+1.25, +1.90] | 68% | +1.78 |
| rank 1 | +1.36 [+0.98, +1.74] | 58% | +0.65 |
| rank 2 | +0.19 [−0.22, +0.61] | 8% | +1.99 |

- On OLMoE SFT, reducing the step size (lr, or rank 1) removes most of the forgetting while also *improving* GSM8K.
- Every expert gate is null. The OLMoE forgetting is a step-size artifact of the locked lr 2e-3.
- Rank-2 CI re-bootstrapped: +0.19 [−0.23, +0.60]. Rank 4 (s42 only): +0.93 [+0.28, +1.59], 46%, GSM8K +0.11.
  The rank series is not monotonic (58% / 8% / 46%); lower lr is the clean result.

### OLMoE training-time arm with the detector's 6 experts (2026-12-04 08:16 UTC; pre-registered O1/O2; 2 of 3 seeds)
| seed | MMLU-optlik vs full | recovered | GSM8K vs full |
|---|---|---|---|
| 42 | +0.26 [−0.28, +0.81] | 13% | −0.33 [−3.26, +2.72] |
| 7 | **−1.25 [−1.79, −0.71]** | −39% (worse) | +1.09 [−1.96, +4.13] |

- As expected from the other gate arms, there is no prevention on OLMoE.
- O1 needs a pooled CI lower bound > 0 and recovery ≥ 0.5; it cannot pass with these two seeds unless seed 13 is
  extreme. Final verdict when s13 lands (~08:35).

### OLMoE: rank 4 and first post-hoc arm (2026-12-04 08:30 UTC)
- **rank 4** (3 seeds): MMLU +0.51 [+0.14, +0.91] vs full, 22% recovered, GSM8K +0.80. The rank series is
  58% / 8% / 22% for r1 / r2 / r4, which is not monotonic. Lower lr remains the clean result.
- **post_repair_hard s42:** the post-hoc Fisher "repair" gate flagged **no experts** (gate_zeros = []), so it is
  identical to full (Δ = 0).
- **Final (s13 at 09:25 UTC):** s13 −0.63. **Pooled over 3 seeds: MMLU −0.54 [−0.84, −0.21] vs full (worse; −23%
  recovered); GSM8K +0.00 [−1.78, +1.63].**
- **O1: FAIL. O2: pass** (task kept).
- On OLMoE SFT, gating the 6 detected sink experts during training makes forgetting slightly worse. That is
  consistent with the random-gate result (−0.85).

### Training-time token-0 SE3 gating: smoke (2026-12-04 09:53 UTC; 2 GPUs EP=2, batch 8, 3 steps; run by session b9)
- rc 0. The worker log (/tmp/skyrl-logs/infra-261204_094320.log in the container) shows:
  - the patch enabled on both ranks;
  - base weights cached for L1E68 / L2E92 / L3E82;
  - corrected_rows 576 / 1152 / 1728 (cumulative);
  - finite loss.
- **minibatch_rollout_logprobs_abs_diff_mean: 0.0234 / 0.0291 / 0.0353, mean 0.0293.**
  - That passes the pre-registered gate (3-step mean ≤ 0.03), narrowly.
  - The value rises across steps, which is expected as B grows, since the export mismatch scales with the adapter.
  - Comparison: b9's Sink-Null smoke under the same setup gave 0.0216 / 0.0309 / 0.0272.
- The 30-step run (s42; s7 appended) stays in b9's Qwen queue. Its logprob-diff trajectory, against the all-token SE3
  run's, will be reported as an off-policy diagnostic.

### Training-time Sink-Null on Qwen s42 (run and pre-registered by session b9; MMLU re-verified here 2026-12-04 ~14:00 UTC)
| vs | MMLU (n = 14,042) |
|---|---|
| ungated (80.15) | **+0.86 [+0.48, +1.24]** (b9's bootstrap: [+0.50, +1.25]; R = 0.99) |
| base (81.01) | −0.01 [−0.25, +0.23] |
| online SE3 (all-token gate during training) | +0.01 [−0.25, +0.27] |

- **MMLU at base:** 81.01. 358 of 436 lost answers return; 63 of 314 gains are kept.
- **Math (b9):** DAPO@30 44.40 vs 45.55 ungated, −1.15 [−3.80, +1.45] (n.s.). Online SE3 gave +1.25 on the same seed.
- **Verdict:** passes b9's pre-registered rules. Training-time Sink-Null prevents forgetting as fully as training-time
  whole-expert gating, and the projection is **mergeable**.
  - The math point estimate is lower than online SE3's: −1.15 vs +1.25, both n.s.
- s13/s7 pending.

**DeepSeek-V2-Lite SFT (b9, s1c step 40, full MMLU vs ungated; collapse means accuracy below base, not format rate):**
- Sink-Null fc2 s7: +0.76 [+0.24, +1.27], R = 1.05, GSM8K +5.5.
- Sink-Null fc2 s42: −0.44 (n.s.), GSM8K −4.9.
- Whole-expert online gate of the single sink expert L3E54, s42: **−6.75**, large harm.
- s13 pending.
- Mixed so far. Whole-expert gating of DeepSeek's lone sink expert is clearly harmful; training-time Sink-Null is not.

### Training-time token-0 SE3 gating, s42 (finished 16:02 UTC; run by b9; MMLU pos0-scope queued, ETA ~19:00)
- **DAPO@30** (all-token-gated inference of a token-0-trained adapter, per the amendment): 45.30 vs ungated 45.55,
  −0.25 [−2.60, +2.10]. R2 (≥ −1.5) passes on s42.
  - Against online SE3 on the same seed (46.80, i.e. +1.25 vs ungated): about −1.5. R3 needs s7.
- **Off-policy diagnostic** (rollout/trainer logprob |diff|, 30 steps; mean / max / first-5 / last-5):
  - token0: 0.0250 / 0.0319 / 0.0265 / 0.0277;
  - gate_se3 s42: 0.0169 / 0.0268 / 0.0242 / 0.0126;
  - gate_sinknull s42: 0.0149 / 0.0283 / 0.0252 / 0.0097.
  - The reference runs' diff falls as training proceeds; token0's stays at about 0.027. That is a persistent but
    modest train/export mismatch at positions > 0, so token0 trains mildly off-policy.
- **Also from b9:**
  - **Qwen ungated s13 also forgets:** MMLU −0.85 [−1.25, −0.46] vs base. Forgetting now appears in 3 of 4
    large-step runs (α256 s42, α362 s42, α256 s13; not α256 s7).
  - Training-time Sink-Null s13: DAPO **+5.20 [+2.70, +7.55]** vs ungated; MMLU being scored.

### Training-time Sink-Null replicates on Qwen s13; DeepSeek tier 1 complete (b9, results/overnight_summary.md, 17:26 UTC)
- **Qwen s13** (ungated forgets: −0.85 [−1.27, −0.46] vs base):
  - Online Sink-Null vs ungated: MMLU 80.87, **+0.71 [+0.33, +1.12], R = 0.83**; DAPO@30 46.80, **+5.20 [+2.90, +7.50]**.
  - Post-hoc Sink-Null: +0.78 [+0.38, +1.17], R = 0.91.
  - With s42 (+0.86, R = 0.99; DAPO −1.15 n.s.), training-time Sink-Null now recovers most-to-all of the forgetting on
    both forgetting seeds, with no significant math cost on either (and a significant gain on s13).
- **DeepSeek-V2-Lite, all 3 seeds** (ungated forgets on all: −0.49 / −0.73 / −4.72):

  | seed | Sink-Null fc2 MMLU | random rank-1 fc2 MMLU | L3E54 whole-expert gate MMLU |
  |---|---|---|---|
  | 42 | −0.44 [−0.90, +0.02] | −1.18 [−1.71, −0.67] | **−6.75** [−7.59, −5.90] |
  | 7  | **+0.76** [+0.24, +1.27] | +0.41 [−0.07, +0.88] | +0.51 [−0.01, +0.99] |
  | 13 | **+3.88** [+3.23, +4.58] | **+3.94** [+3.20, +4.69] | −0.95 [−1.48, −0.41] |

  - GSM8K: Sink-Null beats random on all 3 seeds (−4.93 vs −16.30; +5.46 vs +0.99; +16.68 vs +13.12).
  - Read: on DeepSeek, any rank-1 fc2 projection stabilizes the s13 late-training collapse, so the s13 MMLU rescue is
    **not sink-specific**. Sink beats random on MMLU only on s42 (and s7 point estimate). The sink-specific retention
    claim rests on Qwen (random direction R = −0.20 there). Whole-expert gating of DeepSeek's lone sink expert is
    harmful or neutral on all 3 seeds, so on DeepSeek the subspace method dominates the expert method.

### Token-0 SE3 s42 MMLU — scored against the pre-registered rules (my paired bootstrap, 14,042 items, 10k resamples)
- MMLU-5shot (`--gate_scope pos0`, exact): **80.89**. vs ungated **+0.74 [+0.36, +1.13], R = 0.85**; vs base −0.13 [−0.39, +0.13];
  vs online SE3 −0.11 [−0.39, +0.17]; vs online Sink-Null −0.12 [−0.36, +0.12]. (Matches b9's +0.74 [+0.36, +1.11].)
- **R1 (prevention) passes:** CI lower bound +0.36 > 0.
- **R2 (math kept) passes on s42:** DAPO −0.25 ≥ −1.5. s7 pending.
- **R3:** MMLU part passes (token0 − all-token CI upper +0.17 ≥ 0). DAPO part (pooled token0 − all-token > 0) needs s7;
  s42 alone is −1.50 (45.30 vs 46.80), so it currently points against "better than all-token gating".
- **Read:** gating SE3 only at token 0 prevents forgetting about as well as gating them at all tokens or Sink-Null
  (all three statistically indistinguishable, all indistinguishable from base). It confirms the forgetting route is the
  token-0 path. Under the vLLM approximation it trains mildly off-policy and shows no math advantage so far; Sink-Null
  remains the lead method (exact at train and inference, mergeable, no off-policy gap).

### Task-matched comparator: Qwen alpha=128 (half step size) vs online Sink-Null (b9, ~21:45 UTC; exploratory per addendum)
- Paired MMLU, SN − a128: s42 **−0.35 [−0.68, +0.01]**, s13 **−0.61 [−0.93, −0.28]**. Simply halving the LoRA step size
  retains MMLU at least as well as SN on both forgetting seeds.
- DAPO@30, SN − a128: +0.85 (s42), +2.20 (s13); both CIs touch 0.
- Read: SN and a smaller step are two points on a retention/task trade-off. SN is not shown to dominate a128: it has a
  higher DAPO point estimate but lower MMLU. Needed for the paper: the a192 point (running) to see whether SN sits above
  the step-size curve. One point per seed, not a curve.
- DeepSeek: SN fc2 beats alpha/2 on s7 and s13, loses on s42.
- Also queued (b9 reordered runs/qwen_queue.txt): e3 a192 s42/s13, training-time random rank-1 (gate_sinkrand) s42/s13,
  ungated s42 rerun. scripts/queue_extra_20261204.sh came from session 713f1bd4, not this session.

### Report sync: tables behind the Sink-Null LoRA report rewrite (2026-12-04 ~22:30 UTC; copied from results/overnight_summary.md, scripts/analyze_overnight.py, paired bootstrap over items)

Bootstrap CIs here are the ones the report uses; earlier entries above may differ in the second decimal (different resample draws).

#### Qwen3-30B-A3B (GRPO on DAPO, r768, alpha 256, 30 steps)

**Seed 42** — ungated MMLU vs base: -0.87 [-1.25, -0.51] → forgets (retention claims apply)

| arm | MMLU % | Δ MMLU vs ungated [95% CI] | R | DAPO@30 % | Δ DAPO vs ungated [95% CI] |
|---|---|---|---|---|---|
| base | 81.01 | | | | |
| ungated | 80.15 | — |  | 45.55 | — |
| Sink-Null online (train-time) | 81.01 | +0.86 [+0.50, +1.25] | 0.99 | 44.40 | -1.15 [-3.80, +1.45] |
| Sink-Null post-hoc | 81.16 | +1.01 [+0.64, +1.39] | 1.16 | eval-only run | — |
| SE3 online (whole-expert gate) | 80.99 | +0.85 [+0.44, +1.21] | 0.98 | 46.80 | +1.25 [-1.35, +3.80] |
| SE3 post-hoc | 80.96 | +0.82 [+0.43, +1.18] | 0.94 | eval-only run | — |
| SE3 token-0 online | 80.89 | +0.74 [+0.36, +1.11] | 0.85 | 45.30 | -0.25 [-2.60, +2.20] |
| random rank-1 post-hoc | 79.98 | -0.16 [-0.36, +0.03] | -0.19 | eval-only run | — |
| smaller step (alpha 128) | 81.36 | +1.21 [+0.83, +1.61] | 1.39 | 43.55 | -2.00 [-4.55, +0.70] |

**Seed 13** — ungated MMLU vs base: -0.85 [-1.26, -0.46] → forgets (retention claims apply)

| arm | MMLU % | Δ MMLU vs ungated [95% CI] | R | DAPO@30 % | Δ DAPO vs ungated [95% CI] |
|---|---|---|---|---|---|
| base | 81.01 | | | | |
| ungated | 80.16 | — |  | 41.60 | — |
| Sink-Null online (train-time) | 80.87 | +0.71 [+0.32, +1.10] | 0.83 | 46.80 | +5.20 [+2.90, +7.50] |
| Sink-Null post-hoc | 80.94 | +0.78 [+0.39, +1.16] | 0.91 | eval-only run | — |
| SE3 post-hoc | 80.95 | +0.79 [+0.39, +1.18] | 0.92 | eval-only run | — |
| smaller step (alpha 128) | 81.48 | +1.32 [+0.88, +1.72] | 1.54 | 44.60 | +3.00 [+0.80, +5.15] |

**Seed 7** — ungated MMLU vs base: +0.06 [-0.34, +0.43] → no clear forgetting (task cost only)

| arm | MMLU % | Δ MMLU vs ungated [95% CI] | R | DAPO@30 % | Δ DAPO vs ungated [95% CI] |
|---|---|---|---|---|---|
| base | 81.01 | | | | |
| ungated | 81.07 | — |  | 44.75 | — |
| Sink-Null online (train-time) | — | — |  | 45.30 | +0.55 [-1.65, +2.65] |
| Sink-Null post-hoc | 81.01 | -0.06 [-0.41, +0.29] |  | eval-only run | — |
| SE3 online (whole-expert gate) | 80.92 | -0.15 [-0.51, +0.21] |  | 45.40 | +0.65 [-1.65, +2.85] |
| SE3 post-hoc | 80.89 | -0.18 [-0.52, +0.18] |  | eval-only run | — |
| SE3 token-0 online | — | — |  | 45.45 | +0.70 [-1.75, +3.25] |

#### DeepSeek-V2-Lite (GRPO on GSM8K, shared r256, alpha 512, lr 1e-4, 40 steps)

Base: GSM8K 26.16, MMLU (full, 14,042) 58.14

**Seed 42** — ungated MMLU vs base: -0.49 [-0.90, -0.08] → forgets (retention claims apply)

| arm | GSM8K % | Δ GSM8K vs ungated [95% CI] | MMLU % | Δ MMLU vs ungated [95% CI] | R |
|---|---|---|---|---|---|
| ungated | 44.96 | — | 57.65 | — |  |
| Sink-Null fc2 (train-time) | 40.03 | -4.93 [-8.04, -2.05] | 57.21 | -0.44 [-0.91, +0.04] | -0.90 |
| Sink-Null dual (train-time) | 34.72 | -10.24 [-13.19, -7.20] | 55.19 | -2.46 [-3.06, -1.87] | -5.00 |
| random direction fc2 | 28.66 | -16.30 [-19.18, -13.42] | 56.47 | -1.18 [-1.69, -0.67] | -2.41 |
| L3E54 gate online | 37.91 | -7.05 [-10.01, -4.24] | 50.90 | -6.75 [-7.58, -5.96] | -13.74 |
| smaller step (alpha/2) | 47.46 | +2.50 [-0.30, +5.53] | 57.44 | -0.21 [-0.64, +0.23] | -0.42 |
| lower LR (lr/2) | 52.01 | +7.05 [+4.02, +10.16] | 57.80 | +0.15 [-0.26, +0.55] | 0.30 |

**Seed 7** — ungated MMLU vs base: -0.73 [-1.18, -0.27] → forgets (retention claims apply)

| arm | GSM8K % | Δ GSM8K vs ungated [95% CI] | MMLU % | Δ MMLU vs ungated [95% CI] | R |
|---|---|---|---|---|---|
| ungated | 45.87 | — | 57.41 | — |  |
| Sink-Null fc2 (train-time) | 51.33 | +5.46 [+2.81, +8.49] | 58.18 | +0.76 [+0.26, +1.30] | 1.05 |
| Sink-Null dual (train-time) | 50.49 | +4.62 [+1.59, +7.66] | 57.59 | +0.18 [-0.30, +0.65] | 0.25 |
| random direction fc2 | 46.85 | +0.99 [-2.05, +3.79] | 57.83 | +0.41 [-0.08, +0.90] | 0.57 |
| L3E54 gate online | 45.49 | -0.38 [-3.26, +2.65] | 57.93 | +0.51 [-0.01, +1.03] | 0.71 |
| smaller step (alpha/2) | 49.13 | +3.26 [+0.30, +6.22] | 57.61 | +0.19 [-0.28, +0.66] | 0.26 |
| lower LR (lr/2) | 49.58 | +3.71 [+0.76, +6.75] | 56.22 | -1.19 [-1.80, -0.56] | -1.64 |

**Seed 13** — ungated MMLU vs base: -4.72 [-5.48, -3.98] → forgets (retention claims apply)

| arm | GSM8K % | Δ GSM8K vs ungated [95% CI] | MMLU % | Δ MMLU vs ungated [95% CI] | R |
|---|---|---|---|---|---|
| ungated | 30.33 | — | 53.42 | — |  |
| Sink-Null fc2 (train-time) | 47.01 | +16.68 [+13.87, +19.41] | 57.30 | +3.88 [+3.24, +4.53] | 0.82 |
| Sink-Null dual (train-time) | 38.06 | +7.73 [+5.16, +10.54] | 55.16 | +1.74 [+1.10, +2.36] | 0.37 |
| random direction fc2 | 43.44 | +13.12 [+10.39, +15.77] | 57.36 | +3.94 [+3.23, +4.67] | 0.83 |
| L3E54 gate online | 36.39 | +6.07 [+3.41, +8.80] | 52.47 | -0.95 [-1.47, -0.38] | -0.20 |
| smaller step (alpha/2) | 36.32 | +5.99 [+3.18, +8.79] | 55.33 | +1.92 [+1.40, +2.44] | 0.41 |

#### DeepSeek Sink-Null fc2 minus random fc2 (step 40, paired; from the spec log, 17:02 UTC)
- s42: GSM8K +11.37 [+8.34, +14.40], MMLU +0.74 [+0.30, +1.20]
- s7: GSM8K +4.47 [+1.59, +7.43], MMLU +0.35 [−0.09, +0.78]
- s13: GSM8K +3.56 [+0.53, +6.44], MMLU −0.06 [−0.53, +0.46]

#### Qwen SFT Config A (A100 node, MetaMathQA, as reported by that session; user-pasted 2026-12-04)
- MMLU (n = 14,042): base 81.00, unmasked 80.62 (−0.38 vs base [−0.66, −0.11]); SE3 masked +0.06 [−0.16, +0.27] vs unmasked; random 3-expert mask (rand3_s0) +0.05 [−0.16, +0.26]; SE3 − random +0.01 [−0.21, +0.22].
- GSM8K: base 83.7, unmasked 82.6 (−1.06 [−3.03, +0.91]). ARC / HellaSwag +0.26 / +0.29.
- SE3 update-size rank within own layer: 13th, 87th, 120th of 128. P1 (forgetting precondition, CI upper < −1.0) fails → mask test uninformative. Config B (lr 1e-3) running.

### Qwen training-time Sink-Null, seed 7 MMLU (2026-12-04 22:05 UTC; task-cost seed, no forgetting)
- gate_sinknull_r768_a256_s7 step 30: MMLU 80.94 vs ungated 81.07: −0.13 [−0.51, +0.24]; vs base 81.01: −0.07. DAPO@30 +0.55 [−1.60, +2.65] (rule 2 passes on s7). Sink-Null does no harm where there is nothing to recover.

### DeepSeek half learning rate, seed 13, and 3-seed means (2026-12-04 22:27 UTC; s1c, step 40, full MMLU)
- s1c_lr_half_s13: GSM8K 48.82 (+18.50 [+15.77, +21.23] vs ungated), MMLU 57.48 (+4.06 [+3.38, +4.69]), R 0.86. Better than Sink-Null fc2 on s13 (+16.68 / +3.88).
- 3-seed means (GSM8K / MMLU-full): ungated 40.38 / 56.16; sinknull_fc2 46.12 / 57.56; random fc2 39.65 / 57.22; dual 41.09 / 55.98; online_L3E54 39.93 / 53.76; shrink_half 44.30 / 56.79; lr_half 50.14 / 57.17.
- Reading: Sink-Null has the best 3-seed means among full-step arms and beats shrink_half on both; lr_half has the most GSM8K and slightly less MMLU than Sink-Null (lr_half loses −1.19 MMLU on s7). Means dominated by s13.
- Not claimed (checked and rejected): "only arm with zero collapses" (no arm fell below base GSM8K 26.16 under the corrected criterion); "3.5× lower WikiKL" (mean driven by ungated s13 0.781; SN KL is higher than ungated on s42 0.126 vs 0.078 and s7 0.086 vs 0.077).

### Sink-direction dose-response (exploratory; results/offline_diag/sink_dose_response.md, scripts/sink_dose_response.py)
- Used in the report as Table tab:dose. Sink write fc2 (‖ΔW u‖ over L1–L3, raw shared adapter): α128 0.11/0.11 (MMLU +0.35/+0.47), α256 s7/s13/s42 0.184/0.177/0.226 (+0.06/−0.85/−0.86), α362 0.261 (−0.90), Sink-Null online 0.012–0.013 (−0.14 to 0.00), token-0 online s42 0.181 (−0.12). n = 6 plain runs: Spearman +0.94 with MMLU loss; total norm Spearman +0.77; partial given total norm +0.48.

### DeepSeek dual-side random control, seed 42 (2026-12-04 22:46 UTC; exploratory, 1 seed)
- s1c_sinknull_dual_rand_s42 step 40: GSM8K 32.52, MMLU-full 57.04, wiki KL 0.156. Sink dual s42: 34.72 / 55.19. Random dual keeps more MMLU than sink dual (+1.85) at slightly lower GSM8K (−2.2): the dual-side variant is not sink-specific on s42; consistent with not recommending it.

### Qwen training-time token-0 SE3 gate, seed 7 MMLU (2026-12-04 23:18 UTC; task-cost seed)
- token0_se3_r768_a256_s7 step 30: MMLU 81.09 vs ungated 81.07: +0.02 [−0.32, +0.39]; DAPO@30 +0.70 [−1.70, +3.20]. No harm on the non-forgetting seed.

### DeepSeek online L3E0 gate (non-sink same-layer expert), seed 42 (2026-12-04 23:39 UTC; specificity control, 1 seed)
- s1c_online_L3E0_s42 step 40: GSM8K 43.59, MMLU-full 58.28 (base 58.14), wiki KL 0.103.
- vs ungated: GSM8K −1.36 [−4.17, +1.59], MMLU +0.63 [+0.19, +1.08]. L3E54 − L3E0: GSM8K −5.69 [−8.57, −2.88], MMLU −7.38 [−8.20, −6.61].
- Reading: whole-expert gating of the sink expert is harmful on s42 while gating a random expert is harmless (slightly positive); on s42 L3E0 beats Sink-Null fc2 on MMLU (+0.63 vs −0.44). Supports "DeepSeek retention benefit is not sink-specific; high single-run variance".
