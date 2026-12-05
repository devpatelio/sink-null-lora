# Poster outline (draft, 2026-12-04): course project, due 2026-12-07

**Working title:** *Where RL fine-tuning forgets in MoE-LoRA: the attention sink, and a free fix*

Every number below is in RESULTS.md. ⏳ marks a pre-registered run still pending.

---

## 1. Question
- When RL with LoRA on a mixture-of-experts model forgets general knowledge, where does the damage sit?
- Can it be prevented cheaply, without data, without hyperparameters, and without costing task accuracy?

## 2. Setup
- **Model and training.**
  - Qwen3-30B-A3B-Base: 48 layers × 128 experts, top-8 routing.
  - GRPO on DAPO-math with experts-only shared LoRA (r768, α256), 30 steps.
  - Second model: OLMoE-1B-7B-0125 with GSM8K SFT (rank 8).
- **Metrics.**
  - Forgetting: MMLU 5-shot (n = 14,042).
  - Task: DAPO held-out mean@8 (n = 500).
  - Drift: KL to the base model on WikiText, code and in-domain text.
- **Statistics and process.**
  - Paired bootstrap over items.
  - Every test was pre-registered before its result existed. Deviations are logged.

## 3. Background result: layout doesn't matter at matched step size
- At matched α/√r, shared and per-expert LoRA reach the same math accuracy (44–46%).
- That holds even for a 16× smaller shared adapter.
- But shared LoRA leaks more off-domain drift.

## 4. Diagnosis: drift lives in 3 of 6,144 expert slots
- The 3 super experts (Su et al. 2025) carry 75–90% of off-domain KL.

## 5. Forgetting is localized
- Large-step RL forgets in 2 of 3 runs:
  - α256 s42: MMLU −0.87;
  - α362 s42: MMLU −0.90;
  - α256 s7: +0.06, no forgetting.
- Zeroing the 3 super experts' LoRA after training restores MMLU to base: +0.82 [+0.43, +1.20] and +1.02.

## 6. Mechanism: it runs through the attention sink (the key figure)

| gate the 3 super experts at… | MMLU recovery | wiki-KL reduction |
|---|---|---|
| all tokens | 100% | 100% |
| **token 0 only** | **86%** | **94%** |
| every token except 0 | 0% | 5% |

- Data-free sweep of all 151,669 token ids:
  - every first token is routed through the super experts;
  - from layer 2 on, their token-0 input is one direction.
- **Without a gate, RL spends 20–33% of the early-layer update on that sink direction** (about 200× chance) on both
  seeds.
- With the super experts gated during training, that drops to chance.

## 7. Method: detect sink experts, and exclude them during training
- **Detect** with no data: sweep every token id at position 0, and flag experts that see the first token AND produce
  outlier outputs, in the first 75% of layers.
  - Qwen: exactly the 3 super experts.
  - OLMoE: 6 experts, overlapping the activation rule.
- **Exclude** their LoRA slots during training. That is 0.05% of slots, and the adapter still merges like normal LoRA.
- **Qwen, 2 seeds:** MMLU at base (80.99 and 80.92, vs base 81.01). Math unchanged (+1.25, +0.65; not significant).
  - s42: +0.85 [+0.46, +1.23] over the ungated run.
  - Pooled over both seeds: +0.35 [+0.09, +0.62] over ungated.

## 8. Ablations: why it has to happen during training
- On seed 7, the post-hoc fixes cost math:
  - whole-expert masking after training: −3.02 [−4.60, −1.45];
  - Sink-Null (projecting off the sink direction): −2.62 [−4.20, −1.08].
- The sink edit carries both the forgetting and part of the task gain, so it cannot be removed afterwards.
- Gating during training makes RL learn without the sink edit.
- Token-0-only gating is not more selective than whole-expert gating (56 vs 57 of 314 gains kept).

## 9. Does it transfer? (⏳)
- ⏳ OLMoE, training-time arm with the detected experts, 3 seeds (rules O1/O2).
- ⏳ OLMoE post-hoc arms: Sink-Null, mask and random.
- ⏳ The other session's OLMoE preventive arms: activation, sg_hard, random, lower LR.
- ⏳ A100 node: SFT stress test with MetaMathQA on Qwen.
- Already known: OLMoE does **not** show sink capture (alignment at chance), even though its sink is just as strong
  as Qwen's once normalized (1,096× vs 1,170× the median expert). Transfer, if any, works without that mechanism.

## 10. Limitations (stated plainly)
- Forgetting on Qwen depends on the seed. The effect is under 1 MMLU point, in the same range as published MoE-LoRA
  methods (+0.3 to +2.2).
- The training-time method has only 2 Qwen seeds.
- The detector needed a flagged amendment (a layer cutoff), and its margin is thin: the next expert sits at 9.5% vs
  the 10% cutoff.
- Forgetting is measured mainly with MMLU.

## Figures (docs/figures/, PNG + SVG)
- Regenerate: `venv/lmeval/bin/python scripts/figures_compute.py && python3 scripts/figures_plot.py`.
- Every number comes from the raw per-item results; they are cached in figdata.json.

1. `f1_forgetting_recovery`: Δ MMLU vs base per run, comparing ungated, post-hoc mask and gated during training (§5).
2. `f2_sink_dissociation`: token-0 vs other tokens, MMLU recovery and wiki-KL reduction (§6).
3. `f3_sink_alignment`: share of the update on the sink direction, Qwen ungated vs gated (both seeds) and OLMoE
   ungated (§6).
4. `f4_detector`: the detector's token-0 peaks for Qwen and OLMoE, flagged vs excluded (§7).
5. `f5_method_vs_posthoc`: MMLU and math vs ungated for post-hoc mask, Sink-Null and gated during training, s42 and
   s7 (§7–8). Sink-Null MMLU shows "pending" until its run finishes.
