# Effect sizes reported by related papers (gathered 2026-12-04 ~00:05 UTC)

Read from arXiv abstracts plus the HTML full text. Some numbers came from a model-extracted summary (marked "(sum)").
Check every number against the PDF before citing it in the report. **None of these papers uses RL.** All are SFT.

## MoE-LoRA methods: gain over the strongest baseline (absolute points)

**ACE, 2609.06072 (EMNLP 2026)**
- Setting: OLMoE, Qwen1.5-MoE, Moonlight; commonsense / math / code.
- Gain: +0.29 to +1.10 over the strongest baseline (PiSSA/EPnG); +1.5 vs LoRA (OLMoE 75.61 vs 74.11 ±0.39).
- Seeds: 3.
- Efficiency: 1.31–1.48× faster (sum).

**DR-LoRA, 2601.04823 (COLM 2026)**
- Setting: OLMoE, Qwen1.5-MoE, LLaMA-MoE; 6 tasks.
- Gain: avg +1.6 to +2.2 (mean +1.8 over 18 settings).
- Seeds: 3; std 0.2–1.4; p < 0.001.
- Efficiency: matched params, about 5% slower.

**EPnG, 2607.01789 (workshop)**
- Setting: OLMoE, Qwen1.5-MoE; math / code.
- Gain: +0.37 vs ESFT; +1.73 vs LoRA; ties ESFT on Qwen.
- Seeds: not reported.
- Efficiency: matched params.

**HELLoRA, 2605.18795**
- Setting: OLMoE, Mixtral, DeepSeekMoE; GSM8K / HumanEval / safety.
- Gain: −0.21 to +1.27 vs the best baseline; up to +3–5 vs LoRA.
- Seeds: 10.
- Efficiency: params 4.3% → 0.68%; about 1.9× throughput.

**MoE-Sieve, 2603.24044**
- Setting: OLMoE, Qwen1.5-MoE; Spider / GSM8K / HellaSwag.
- Gain: **parity** with full per-expert LoRA (−0.93 to +0.73). TOST at ±2 pp.
- Seeds: 8.
- Efficiency: −70% params, −50% wall-clock.

**SpawnLoRA, 2609.03150**
- Setting: Phi-tiny-MoE, OLMoE; perplexity only.
- Seeds: 3 (Phi only).

**PEFT-for-MoE study, 2610.26370**
- Setting: Qwen3-30B-A3B-Base and others; MATH-500 / intent.
- Result: the redesign gains +2.4 to +17.9 in retention (MMLU-Pro / IFEval) and loses 2.2–4.2 on the target task.
- Seeds: 3.

## Forgetting

**DES-MoE, 2509.16882 (SFT, DeepSeek-V2-Lite)**
- Forgetting from SFT, MMLU vs vanilla 57.5: full fine-tuning −4.4, LoRA −3.2, ESFT −1.5.
- DES-MoE: +0.7. The paper claims an 89% reduction. Seeds unclear.

**Retaining by Doing, 2510.18874**
- GRPO's average drop on non-target tasks is −0.5 to 3.4 (often about 0); SFT's is 5.6–38.5.
- So RL barely forgets.

**RL's Razor, 2509.04259**
- Qualitative: Pareto plots, with forward KL on the new task predicting forgetting. No absolute LLM table.

**Super Experts, 2507.23279**
- Pruning the 3 super experts in BASE Qwen3-30B-A3B: MMLU 77.82 → 56.03, GSM8K 89.61 → 42.38, AIME → 0.
- No fine-tuning, LoRA or forgetting experiments at all.

## Our numbers on the same scales

- **Parity with fewer params (Sieve-type claim).** SE3-gated shared r48 vs per-expert P on held-out DAPO: −0.65 [−2.23, +0.90],
  2 seeds, with 16× fewer params. Our CI is wider than Sieve's ±2 pp TOST and we have fewer seeds.
- **Forgetting repair (DES-MoE-type claim).**
  - The r768 α256 loss of −0.87 MMLU is fully recovered post hoc (+0.82 [+0.43, +1.20]), with no significant DAPO cost.
  - The absolute size is small because GRPO forgets little, consistent with Retaining by Doing.
- **Noise floor.** DAPO-500 gives a ±1.6-pt paired CI per seed, about the size of the typical published gain (+0.3 to +2.2).
  MMLU (n = 14k) gives ±0.4.
