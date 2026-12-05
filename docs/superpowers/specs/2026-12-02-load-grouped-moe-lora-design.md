# Route-gated shared MoE LoRA under GRPO: design and decision gates

Status: draft v2 for approval, 2026-12-02. This merges the critique and research-agent plans.

v1 used a 16-group, budget-matched layout. That is now a follow-up (§8). The first arm is the simplest
version: one shared adapter, gated per expert. This supersedes Exp. 1 in `GROUPING_EXPERIMENTS.md`.

## 1. Intent

**The finding behind this.** Shared expert LoRA learns math as fast as per-expert LoRA when the step size
α/√r is matched. It drifts about 3× more off-domain, and the probes say that drift is mostly leakage into
experts the task barely uses.

**The proposal.** Gate the shared adapter per expert by task load:

  ΔW_e = φ_e · (α/r) · B A

Here φ_e = 1 on task-hot experts and 0 (or small) on cold ones, fixed from warm-up routing.

**What we hope to show.** Gated shared reaches a better math-vs-forgetting frontier than both of these:
- ungated shared at any α;
- per-expert LoRA.

It would do so with 16× fewer adapter parameters than per-expert r6 (14.75M vs 236M).

## 2. Evidence (signals only: 1 seed, step-30 checkpoints, gating applied after training)

| signal | numbers |
|---|---|
| Layout ordering is explained by α/√r; at matched α/√r, layouts tie on math. | ‖ΔW‖ ∝ lr·α/√r to within 0.3% |
| Gating ungated shared after training cuts drift about 3×, at about 17–18% loss of the math NLL gain. Replicated on two shared runs. | Shared r48 α90, top-64: wiki KL 0.026 → 0.0088 (0.34×), code 0.34×, retention 0.83. Shared r768 α256, top-64: wiki 0.35×, code 0.27×, retention 0.82. |
| Smooth gating φ = min(u,1) keeps more of the math gain. | Retention 0.95 on both shared runs; wiki 0.58–0.59×. |
| Per-expert drift comes mostly from the hot experts (gating helps it less). | Per-expert r6 and r48, top-64: wiki 0.66–0.71× at retention 0.95–1.03 |
| The competing curve: just lower α on ungated shared. | Shared r48 α32 at step 30: 41.3 / 42.4 % math (2 seeds), wiki KL 0.0103 / 0.0097. Compare α90: 45.5 %, 0.026. Per-expert r6: 45.5 %, 0.0095. |
| Routing stays stable under the adapter. | Fixed-text top-8 overlap with base: 0.84–0.91 on math, 0.94–0.98 on WikiText |

**Open question the gates must answer.** Lowering α also cuts drift, but it slows the hot experts. Gating
keeps hot-expert step size and removes the cold-expert leak. These should be different curves, but the
current points are not at matched math accuracy, so the data cannot tell them apart yet.

## 3. Prior work and the gap

- **ESFT (2407.01906)** and **MoE-Sieve (2603.24044)** adapt only task-hot experts with private parameters, in SFT.
  - ESFT uses full fine-tuning; MoE-Sieve uses per-expert LoRA.
  - Neither shares an adapter.
- **ACE (2609.06072)** groups experts by the CKA of their adapter outputs. Each group shares A and B, and
  grouped GEMM execution makes training 1.31–1.48× faster.
  - It is SFT only.
  - It never excludes experts by load.
  - It has no forgetting evaluation.
- **EPnG (2607.01789)** reallocates per-expert capacity using router statistics, in SFT. Not yet read in full.

**The gap.** None of these work under RL. None gates a shared adapter by task load, and none measures
forgetting.

**Second contribution, if the method fails.** We can still publish the mechanism:
- the α/√r confound in layout comparisons;
- shared-adapter drift is cold-expert leakage.

**To check before citing ACE.** Find ACE's α convention. If α grows with rank, then part of its
"rank consolidation" gain may be step size.

## 4. Arms

**Shared setup (unchanged).**

- Model: Qwen3-30B-A3B-Base.
- LoRA on expert fc1 and fc2 only; router and backbone frozen.
- DAPO-math GRPO: 32 prompts × 16 samples, lr 1e-4.
- Hardware: 4 GPUs, EP = 4.
- Evaluation: route stats, snapshots, and dev mean@4 every 5 steps (as in e4_*).

| arm | adapter | α/√r | status |
|---|---|---|---|
| U-90 | ungated shared r48, α90 | 13 | exists at 30 steps (s42) |
| U-32 | ungated shared r48, α32 | 4.6 | exists at 30 steps (s42, s7) |
| P | per-expert r6 (e2 config), α32 | 13 | exists at 30 steps (s42) |
| **G-hard** | gated shared r48, top-64 mask | 13 and 18 | new |
| **G-soft** | gated shared r48, φ = min(u,1) | 13 | new |

**Gate map φ (my calls).**

- Computed per layer.
- Source: routing counts from the base policy's own rollouts on DAPO training prompts.
  - For the pilot, reuse steps 1–5 of `e4_shared_r48_a90_s42` route_stats. That is base-like policy routing
    on training prompts, with no extra cost.
  - For the main runs, compute it from step-1 rollouts of each seed before the first update. Its cost is
    counted.
- u_e = load share × E, so the mean is 1. The top-64 mask is per layer. fc1 and fc2 use the same φ.
- φ is fixed for the whole run.

**Why α/√r = 18 and not 26 for G-hard.** Shared r768 at α/√r 27.7 collapsed, and 13.1 already dipped
relative to 9.2.

## 5. Implementation

**Trainer.**

- The shared expert adapter is Bridge `ParallelLinearAdapter`, applied to the expert-sorted grouped input.
  - Wiring: `megatron/bridge/peft/lora.py:226`.
  - Forward: `lora_layers.py` `LoRALinear`.
- Add a per-layer buffer φ, indexed by global expert id, with an EP-rank offset.
- In the grouped-expert forward, scale the adapter output per token by
  `φ_local.repeat_interleave(m_splits)` before adding it to the base output.
- Do not touch the router weights. Base and adapter outputs are both multiplied by the routing probability
  downstream, as today.
- Implement this as a SkyRL patch to the installed Bridge, the same way earlier patches were done.

**Config.** Add `moe_lora_gate: {path: <npz with per-layer φ>}`. Off by default.

**Export.** `_convert_moe_experts_lora_to_vllm` (`megatron_utils.py:281`) already expands the shared adapter
to all 128 experts. Multiply each expert's B by φ_e after the expansion, then zero cold experts. vLLM is
otherwise unchanged.

**Tests** (CPU tiny model plus one GPU smoke).

- φ ≡ 1 matches ungated, both logits and gradients.
- φ one-hot on the mask matches the merged-masked reference (as in test 5 of `test_offline_lora_diag.py`).
- Trainer vs vLLM logprob gap for a gated run stays within the current ungated-run tolerance.
- Offline KL tool: evaluate gated runs by loading the shared adapter with the same φ (`set_phi`).

**Systems baseline.** Per-expert r6 learning runs keep the existing path, whose math is identical. Step-time
comparisons time per-expert on the padded grouped_mm path (see `results/rank6_padding_replay.md`), not on
the Python-loop fallback.

## 6. Decision gates

The probes after training (Gate 0) only decide what gets trained. A probe cannot pick a winner, because
arms trained without the gate are handicapped when the gate is applied afterwards.

### Gate 0: screen (done)

Gated shared advances. These do not advance as methods:
- damped per-expert (ESFT and MoE-Sieve already cover it, and the drift cut is small);
- router-weight grouping (2× more exposure than load grouping).

### Gate 1: online pilot

**Runs.** 3 runs × 30 steps, seed 42, about 4 h on GPUs 0–3:
- G-hard at α/√r 13;
- G-hard at α/√r 18;
- G-soft at α/√r 13.

They are compared with the existing U-90, U-32 and P runs at step 30.

**Measurements** (all at step 30):
- dev mean@4;
- wiki and code KL from the offline tool, applying the gate;
- (greedy generation dropped 2026-12-02: slow and not like-for-like; dev mean@4 is the math metric).

**Rules** (single seed; step-30 noise is about ±3 points, so this gate can only rule out, not confirm):

| outcome | condition |
|---|---|
| **Kill** | The best gated run has math ≤ 41.9 % (the U-32 mean) and wiki KL ≥ 0.010. It is no better than lowering α. |
| **Kill** | All gated runs collapse below 38 % math, or there is a train/rollout logprob gap above twice the ungated level. |
| **Advance** | Anything else. Take the gated variant and α with the best dev mean@4 among runs with wiki KL ≤ 0.013. |

### Gate 2: main comparison (pre-registered)

**Runs.** 4 arms × 3 seeds (42, 7, 1234) × 100 steps: U-90, U-32, P, and the gated winner from Gate 1.
Existing 30-step runs are extended or rerun to 100 steps with the same configs. That is about 12 runs ×
about 4 h ≈ 48 h on 4 GPUs, or about 24 h on 8.

Single-α baselines are kept on purpose. U-32 and U-90 together sketch the ungated frontier. P at α/√r 13
is the configuration with the strongest existing evidence.

**Outcomes** (steps 50 and 100, merged weights):

- **Math.** Dev-500 mean@4. AIME-24 is reported but not used for ranking.
- **Forgetting.**
  - Wiki and code teacher-forced KL against base.
  - MMLU 5-shot and MBPP 3-shot, as the change from base.
- **Cost.**
  - Step time, with per-expert on the padded kernel.
  - Trainable parameters.
  - Optimizer and checkpoint size.

**Statistics.** Paired bootstrap over problems × seeds, 90% intervals.

**Rules.**

| outcome | condition |
|---|---|
| **Win** | The gated arm passes both checks below. |
| **Narrow claim** | The gated arm sits on the U frontier (gating ≈ lowering α). Publish the mechanism plus the parameter and cost advantage over P. |
| **Kill** | The gated arm is dominated by P on both math and forgetting. |
| **Inconclusive** | An interval crosses a margin. Add 2 seeds once, then report. |

The two checks for a **Win**:

1. **It beats the ungated frontier.** At step 100, its math is above the U-32 to U-90 line drawn at its own
   wiki KL, and the 90% interval of that gap excludes 0.
2. **It is non-inferior to P.** Math is within 1.5 points of P at the interval's lower bound, and forgetting
   is ≤ 1.2× P's on KL and on both benchmarks.

## 7. Non-goals and anti-goals

- **Non-goals.**
  - Router training or a load-balancing loss.
  - Regrouping during training.
  - Learned or CKA maps.
- **Anti-goals.**
  - Claiming wins from probes or single seeds.
  - Comparing at mismatched step size.
  - Speed claims against the Python-loop per-expert path.

## 8. Follow-ups (only after a Gate-2 Win)

- **Load-sorted groups, G = 2–4.** Hot groups share one adapter each, and the cold group is gated off. The
  group-purity probe says this keeps per-expert isolation.
- **Half the budget.**
- **A second task** (code with unit-test reward), with a gate refit on that task's prompts.
- **Mixed math+code**, where the hot sets overlap.
- **Faster execution.** Skip cold experts in the adapter GEMM.
- **Repair #1884.** Confirm at lr 1e-5, α = r.

## 9. Left to the builder

- The exact hook point for the per-token φ scale. This depends on whether `LoRALinear.forward` sees
  `m_splits`.
- The lm-eval-harness task versions.
- The route_stats → φ npz script. Reuse `train_load` from `offline_lora_diag.py`.

## 10. Sequencing after Gate 1 (decided 2026-12-02)

- Stop after Gate 1. Do not launch Gate 2 (the 100-step × 3-seed math-only block) automatically.
- If Gate 1 advances, the next work is **Path 1: sequential Math → Code continual RL**, which replaces the math-only Gate 2 as the main experiment. First, two cheap checks that can kill it:
  1. **Feasibility.** Run a few steps of the SkyRL `lcb` (LiveCodeBench) environment on Qwen3-30B-A3B-Base. Confirm reward is not stuck near 0 and the verifier and sandbox work. The data is not yet staged locally.
  2. **Overlap.** Log routing on real code-RL rollouts and measure the overlap between the code-hot and math-hot expert sets. Heavy overlap kills per-task gated pools.
- Then the experiment itself:
  - Arms: ungated shared at two step sizes; per-expert; per-task gated pools, i.e. ΔW_e = φ_math(e)·B₁A₁ + φ_code(e)·B₂A₂.
  - Measure: math retention after code RL, and code accuracy, with seeds.
- Side pieces, not the centerpiece:
  - RL vs SFT.
  - Fused or skip-cold kernels.
  - Compact sync. Sync is about 11 s of a 110–160 s step, so the possible gain is capped below about 10%.
