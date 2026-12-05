# MoE-LoRA layout and rank allocation under a fixed compute budget

**Research proposal · updated 1 December 2026**

**First settle whether MoE-LoRA layouts actually separate once Adam’s effective step size (`α/√r`) is matched—and whether 236M trainable parameters is above the RL capacity cliff.** Only after that 6–7 hour gate finishes do we commit engineering time to the matching follow-up: tight-budget (`~40M+`) allocation, heterogeneous `shared_outer`, or Bridge padded rank-6 `grouped_mm` + the common-coordinate gradient probe (D1).

## What we have established so far

On Qwen3-30B-A3B-Base (48 layers, 128 experts, top-8 routing) trained with GRPO on DAPO-Math-17k under an equal ~236M parameter budget:

| Held-out DAPO-Math mean@4 (α = 32, lr = 1e-4) | Shared, r=768 | Shared-outer, r=16 | Private, r=6 |
|---|---:|---:|---:|
| At 20M response tokens (2-seed mean) | 42.2% | 46.1% | **48.2%** |
| At 6 GPU-hours of timed steps (2-seed mean) | 42.9% | **47.9%** | 46.8% |
| Time in policy training, seeds 42 / 7 | 42% / 41% | 41% / 41% | 52% / 56% |

Three empirical findings from the completed runs, PR #1884 checks, rank-6 capture/replay, and E2/E3 snapshots now reshape the plan ([details](RESULTS.md), [replay report](results/rank6_padding_replay.md)):

1. **Under Adam, effective weight-update norm scales as `α/√r`, not `α/r`.** In the E2/E3 snapshots, `A` stays within ~2% of its Kaiming init (`A₀A₀ᵀ ≈ I/3`) while Adam moves every coordinate of `B` to nearly identical RMS (`0.00022` at step 5, `0.00039` at step 10) across layouts and scales. The diffuse update norm therefore follows `‖ΔW‖_F ≈ (α/√r)·√(d_out/3)·b(t)`—verified to within `0.3%` for per-expert (`0.1170` vs `0.1171` on `fc1`, `0.1381` vs `0.1379` on `fc2`). At fixed `α = 32`, `shared r=768` (`α/√r = 1.15`) takes an ~11× smaller step than `per_expert r=6` (`13.06`), while `shared α=768` (`27.7`) overshoots and collapses. The six historical step-10 curves line up monotonically on `α/√r` up to collapse (`13.1 → 13.9 → 20.2 → 28.6 → 35.3`, then overshoot at `27.7`).
2. **Small-rank execution fragmentation is confirmed and cheaply fixable in isolation.** In `capture_rank6_perexp_r48n_s42`, 100% of 63,296 training adapter calls fell back to Megatron-Bridge’s per-expert Python loop because logical rank 6 fails BF16 `grouped_mm`’s multiple-of-8 alignment check. Replaying real recorded shapes on H100 (`scripts/replay_rank_padding.py`) showed zero-padded `grouped_mm` is **12.0–12.9× faster per adapter call** (`6.6–7.3 ms` → `0.55–0.60 ms`, max BF16 relative L2 error `≤ 3.6e-3`), projecting an ~8–12% end-to-end step saving if rank-6 private adapters survive the scale-matched gate.
3. **Routing skew is large, persistent, and makes two earlier heuristics obsolete.** Across 30 steps of `e2_perexp_r48n_a32_s42`:
   - Load Gini is `0.540`; the top 20% of experts handle `53.6%` of tokens, while experts below `0.1×` mean load grow from `9%` to `25–27%`. Early-vs-late Spearman correlation (steps 1–5 vs 26–30) is `0.909`.
   - **`corr(load, |advantage|-weighted load) = 0.9887`** (min `0.9838` across all 48 layers). Advantage weighting is redundant with raw traffic on DAPO-Math, so the earlier Exp 2 contrast (`advantage-weighted` vs `raw load` at rank 4→4/8) is retired.
   - **Init-confound warning:** Comparing raw `ΔW_e = B_e A_e` across separately initialized experts forces `cos(ΔW_e, ΔW_e') ≈ 0` and mean energy share `≈ 1/E` by construction because `A_e` stays near its independent random draw. Cross-expert structure must be measured in **common coordinates** (gradients at a shared checkpoint, or forks from an identical policy).

## Stage 0 · Step-size-matched layout & capacity gate (queued, paused)

Before writing new Bridge kernels or dynamic allocators, finish `scripts/experiments_q8d.json` (9 remaining 30-step runs on 4 GPUs each, ~6–7 h total on 8 GPUs; all with route stats, 5-step snapshots, and 5-step checkpoints):

| Block | Runs (30 steps, lr = 1e-4) | `α/√r` | Params | What it settles |
|---|---|---:|---:|---|
| **E2** | `e2_perexp_r48n_a32_s42` *(done: 45.6% @30)*; `e2_shared_r768_a32_s42` *(resume @10)* | 13.06 / 1.15 | 235.9M | Baseline route drift & snapshots for both endpoints |
| **E3** | `e3_shared_r768_a256_s42`, `e3_shared_r768_a362_s42` | 9.24 / 13.06 | 235.9M | Brackets `shared r768` at per-expert’s step size (`α 128` dropped) |
| **E4** | `e4_perexp_r48_a32` vs `e4_shared_r48_a32` (seeds 42 & 7) | 4.62 / 4.62 | 1.89B / 14.75M | Unconfounded tying test at equal rank 48/expert & equal step size; supplies shared-r48 checkpoints for D1 |
| **E4+** | `e4_shared_r48_a90_s42`, `e3_outer_r16_a52_s42` | 13.0 / 13.0 | 14.75M / 229.6M | Completes the **4-corner matched comparison at `α/√r ≈ 13`** (`per_expert r6`, `shared r768`, `shared_outer r16`, `shared r48`) |

## Stage 1 · Post-E4 decision fork

Read Stage 0’s held-out `mean@4` (at matched tokens and matched GPU-hours) and take **one** branch:

- **Case 1 — Capacity cliff (`shared r48 α90` ties the 236M arms):** `236M` DAPO-Math is over-provisioned in adapter capacity (consistent with low-rank RL findings). Stay in the RL scope, drop to a **tight-budget DAPO regime starting around `~40M` params** (`r=1`/expert is `39.3M`), and re-run the `α/√r`-matched layout comparison where rank starvation actually bites before testing heterogeneous allocation or grouping.
- **Case 2 — Outer-only sharing (`per_expert r6` beats `shared r768 α256/362`, and `shared_outer r16 α52` matches `per_expert`):** Sharing the canonically aligned residual-stream factors (`fc1.A`, `fc2.B`) while keeping private per-expert inner factors (`fc1.B_e`, `fc2.A_e`) explains the gap. Pursue **factor-aware / heterogeneous `shared_outer`** (with `α/√r_e` per-tier scaling and multiple-of-8 rank tiers, keeping a non-zero floor or shared bypass rather than blind `r=0` pruning on cold experts) plus padded `grouped_mm`. Skip full-matrix grouping (ACE / `DESIGN_dynamic_groups.md`).
- **Case 3 — Private wins both (`per_expert r6` beats both `shared` and `shared_outer` at matched `α/√r`):**
  1. **Systems path:** Integrate zero-padded rank-6 `grouped_mm` into Megatron-Bridge (`scripts/probe_rank_padding.py` already verified `< 4e-16` fp64 and `< 3.6e-3` bf16 error; target `≥ 10%` fewer all-in GPU-hours at matched tokens with non-inferior `mean@4` within `-1` pt).
  2. **Learning path:** Run the **D1 common-coordinate gradient probe** (`GROUPING_EXPERIMENTS.md` Exp 2) on the saved E4 `shared_r48` checkpoints—testing whether cross-batch expert gradient affinity predicts held-out shadow-update gain better than load-matched random maps—before building any arbitrary-map grouping kernel or heterogeneous rank allocator.

## Stage 2 · Confirmation criteria (locked before running)

Whichever single method wins Stage 1 must be confirmed under:
- **Fixed scale rule:** `α/√r` (rsLoRA) across all ranks and tiers so capacity changes never confound step size.
- **Strict controls:** equal-histogram randomly permuted assignments (to isolate *who* gets capacity from heterogeneous rank alone), raw-load selector vs pre-Adam gradient sensitivity (`∑ g²`), and tuned static endpoints (`shared`, `shared_outer`, `per_expert`).
- **Evaluation:** at least **3 paired seeds** on a fresh deduplicated held-out DAPO split (reserving the historical 500 problems for dev), scored at **20M generated training response tokens** and **all-in H100 GPU-hours** (including any probe/calibration rollouts). Confirm on a second budget (`~40M` vs `236M`) or a second verifiable RL task before generalizing.
- **Publishable bar:** `≥ +2.0` pts held-out `mean@4` at equal tokens (paired-problem CI excluding 0, consistent across seeds), **or** `≥ 15%` fewer end-to-end GPU-hours within `1.0` pt of the strongest tuned static baseline at matched `α/√r`.

Earlier detailed protocols for grouped sharing, shadow updates, and multi-LoRA remain archived in [`GROUPING_EXPERIMENTS.md`](GROUPING_EXPERIMENTS.md), [`DESIGN_dynamic_groups.md`](DESIGN_dynamic_groups.md), and [`RESEARCH_NOTES.md`](RESEARCH_NOTES.md).
