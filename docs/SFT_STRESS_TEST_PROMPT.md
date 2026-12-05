# Prompt for a fresh agent on the A100 node: SFT-LoRA "super-expert mask" stress test

Copy everything below the line into a new Claude Code session on the A100 node. The prompt is self-contained and needs
nothing from the original machine.

---

You are running one pre-registered experiment end to end on this machine. Work autonomously. Do not ask questions
unless you are blocked. Keep a running log in `~/sft_se3/LOG.md` with timestamps and every command you run.

## Background (why this experiment exists)

Our research, done on another cluster:
- We fine-tuned **Qwen3-30B-A3B-Base** (an MoE model: 48 layers, 128 experts per layer, top-8 routing) with **RL (GRPO) and
  LoRA on the expert MLPs only**.
- **Super experts.** Su et al., "Unveiling Super Experts in MoE LLMs" (arXiv 2507.23279), identify 3 "super experts" in
  this model. Using **0-based** layer and expert indices, they are:
  **layer 1 / expert 68, layer 2 / expert 92, layer 3 / expert 82**.
  - These experts produce massive activations.
  - Pruning them from the base model destroys it: MMLU 77.8 → 56.0.
- **Finding 1.** In our RL runs, the LoRA adapter's off-domain drift is concentrated in those 3 expert slots out of
  6,144 (48 × 128). They carry 75–90% of the KL divergence from base on WikiText and code.
- **Finding 2.** In a high-step-size RL run that caused measurable forgetting (MMLU −0.87, CI [−1.26, −0.48]), zeroing the
  LoRA delta on just those 3 experts after training fully restored MMLU, with no significant cost on the math task.
  - Masked − unmasked: +0.82 [+0.43, +1.20].
  - Masked − base: −0.05 [−0.27, +0.17].
- **The weakness.** RL forgets very little, so the effect is small in absolute terms (about 0.9 MMLU points).
  - Supervised fine-tuning (SFT) with LoRA is known to forget more. DES-MoE (arXiv 2509.16882) reports LoRA SFT losing
    3.2 MMLU points on an MoE.

**Question for this node.** After **SFT** with expert-only LoRA, does zeroing the LoRA on the same 3 super experts
recover most of the forgetting while keeping the task gain? And is that specific to those 3 experts, compared against
random and largest-update experts in the same layers?

## Hard rules

1. **Pre-register before training.**
   - Copy the "Pre-registered rules" section below verbatim into `~/sft_se3/PREREG.md`.
   - Add the exact versions and configs you end up using, and a timestamp.
   - Do not change any rule, threshold, mask or benchmark after any eval result exists.
   - If something breaks and forces a change (for example an OOM), log it in LOG.md as a deviation, with the reason,
     before you see any result it could bias.
2. **No hyperparameter sweeps.** Only Config A, plus Config B if and only if the precondition fails (see below).
3. Use only public resources: Hugging Face model and datasets, pip packages. No credentials are needed; the model and
   datasets are public.
4. Put everything under `~/sft_se3/` (or a large scratch disk, which you symlink there).
5. Delete only files you created. You may delete merged checkpoints once their evals are saved.
6. At the end, produce `~/sft_se3/RESULTS.md` and `~/sft_se3/results.tar.gz` (see Deliverables).

## Step 0: Preflight (about 15 min)

- Record the following in LOG.md:
  - `nvidia-smi` output: GPU count and memory;
  - free disk (`df -h`): you need at least 300 GB free;
  - Python and CUDA versions;
  - internet access to huggingface.co and pypi.
- Create a fresh venv (`uv venv` or `python -m venv`). Install `torch` (a CUDA build matching the driver), `transformers`,
  `peft`, `trl`, `accelerate`, `deepspeed`, `datasets`, `lm-eval[vllm]==0.4.*` (we used 0.4.13) and `vllm`.
  If vLLM conflicts with the training stack, use **two venvs**: one for training, one for vLLM + lm-eval.
- Download `Qwen/Qwen3-30B-A3B-Base` (about 61 GB in bf16).
- **Check the expert structure.** Load the config and one layer and print `model.model.layers[1].mlp.experts`.
  - **Path A (preferred).** On transformers **4.57.x** the experts are an `nn.ModuleList` of MLPs with `gate_proj`,
    `up_proj` and `down_proj` `nn.Linear`. Standard PEFT `target_modules` then gives one independent LoRA per expert
    projection. If you have v5+, pin `transformers==4.57.*` and verify that it loads Qwen3-MoE.
  - **Path B (fallback).** On transformers 5.x the experts are fused: `gate_up_proj` has shape [E, 2I, H] and
    `down_proj` has shape [E, H, I]. Use PEFT `target_parameters` only if you can verify that it gives a **separate
    LoRA per expert** that can be zeroed for a single expert. Otherwise write a small custom per-expert LoRA:
    A of shape [E, r, in] and B of shape [E, out, r], with B initialized to 0 and delta_e = (α/r)·B_e·A_e, added
    inside the expert forward.
  - Either way, **LoRA goes on expert MLPs only.** No attention, no router (`mlp.gate`), no embeddings or lm_head.
- **Super-expert index check (gate for everything else).**
  - Run the base model on about 32 WikiText-103 sequences of 512 tokens.
  - Hook every expert's `down_proj` output in layers 0–5 and record max |activation| per (layer, expert).
  - Expect: (1, 68), (2, 92) and (3, 82) (0-based) are each the rank-1 expert in their layer. Log the ratio to the
    runner-up. (Amended 2026-12-04: an earlier ≥ 10× margin was arbitrary. On the A100 node the ratios were 119×, 54×
    and 6.25×.)
  - Log the top-3 per layer. **If this fails, STOP and report.** Do not guess indices.
- Base sanity eval: MMLU 5-shot on the base model with the same harness you will use later. Our HF-backend number was
  81.01; vLLM can differ by ±1, which is fine as long as all variants use the same backend.

## Step 1: SFT training (Config A)

**Data.**
- `meta-math/MetaMathQA`. Take a random **50,000** examples with seed 0.
- Format each one as `"Question: {query}\nAnswer: {response}"` followed by the EOS token. Apply **loss on the answer
  tokens only**.
- Max length 1024; drop longer examples and log how many.

**Model and LoRA.**
- Qwen3-30B-A3B-Base in bf16.
- LoRA on every expert's gate/up/down projection (48 × 128 × 3 modules), **r = 8, α = 16**, dropout 0.
- Router aux loss off, or at the HF default: log which.

**Optimization.**
- AdamW, **lr 2e-4**, cosine schedule, 3% warmup, weight decay 0.
- **2 epochs**, effective batch 64 sequences.
- bf16 and gradient checkpointing.
- Seed 0.

**Parallelism.**
- Data-parallel over all GPUs, with DeepSpeed ZeRO-3 or FSDP (via TRL `SFTTrainer` + accelerate).
- If 80 GB GPUs OOM, cut the micro-batch and raise gradient accumulation. Keep the effective batch at 64.

**Time budget.**
- Measure throughput over the first 20 optimizer steps and project the total.
- If the projection is over 5 h, cut the data to 25,000 examples. That fallback is pre-registered; log it.

**Saving.** Save the adapter at the end (`adapter_A/`), plus the step-0 and final training loss.

## Step 2: Adapter variants (the masks)

Write `make_variant.py`. It loads the adapter, zeros the LoRA B factor (so the delta is exactly 0) on the expert set
listed for each variant, and merges into the base weights with `merge_and_unload`. The output is a standard HF
checkpoint that vLLM can load.

| variant | experts whose LoRA is zeroed (layer, expert), 0-based |
|---|---|
| `unmasked` | none |
| `se3` | (1,68), (2,92), (3,82) |
| `rand3_s0`, `rand3_s1`, `rand3_s2` | one uniformly random expert in each of layers 1, 2 and 3, excluding the super experts (numpy seeds 0/1/2). Log the picks. |
| `topnorm3` | in each of layers 1, 2 and 3, the non-super expert with the largest summed ‖ΔW‖_F over its three projections. Log the picks and norms. |

Also log, for every layer, the 3 experts with the largest ‖ΔW‖_F, and where each super expert ranks in its own layer.
That shows whether the super experts received unusually large updates.

## Step 3: Evaluation

Evaluate the **base model plus all 6 variants** with lm-eval-harness, using the **same backend for all of them**.
- Prefer the vLLM backend on merged checkpoints, one model at a time, with `data_parallel_size` = number of GPUs.
- The fallback is the HF backend via `accelerate launch -m lm_eval`.

Tasks:
- **MMLU 5-shot** (`mmlu`, acc): the primary metric.
- **GSM8K 5-shot** (`gsm8k`, exact match, flexible-extract): the task metric (MetaMathQA trains GSM8K-style math).
- **ARC-Challenge 25-shot** (acc_norm) and **HellaSwag 0-shot** (acc): secondary retention metrics.

Always pass `--log_samples` so you get per-question correctness; the analysis needs paired items. Delete each merged
checkpoint after its evals are saved if disk is tight.

## Step 4: Analysis

`analyze.py` uses a paired bootstrap over questions: 10,000 resamples, 95% percentile CI, matching items by
(task, doc_id). For each benchmark, report:
- each variant's score;
- unmasked − base;
- se3 − unmasked and se3 − base;
- each control − unmasked;
- se3 − each control (paired).

Also report, for MMLU:
- **recovered fraction** = (se3 − unmasked) / (base − unmasked), with a bootstrap CI;
- **selectivity**: of the questions base got right and unmasked got wrong, the fraction se3 gets right again; of the
  questions base got wrong and unmasked got right, the fraction se3 loses.

## Pre-registered rules (copy verbatim into PREREG.md before training)

- **P0, index check.** Each listed expert is the rank-1 max-|down_proj output| expert in its layer (0-based). Otherwise
  stop.
- **P1, precondition: forgetting exists.** Config A unmasked − base on MMLU has a 95% CI upper bound < −1.0 pt.
  - If P1 fails, train **Config B** once: identical to A except **lr 1e-3**. Evaluate base, unmasked and se3, plus the
    controls if time allows. Apply all rules to B.
  - If B also fails P1, report "SFT-LoRA did not produce ≥ 1-pt MMLU forgetting in this setup". The mask test is then
    uninformative. Still report all numbers.
- **H1, recovery.** se3 − unmasked MMLU has a CI lower bound > 0.
- **H2, majority recovery (the headline).** The recovered-fraction point estimate is ≥ 0.5.
- **H3, specificity.** se3 − rand3_sK MMLU has a CI lower bound > 0 for **all three** random draws, AND
  se3 − topnorm3 has a point estimate > 0.
- **H4, task retention.** se3 − unmasked GSM8K point estimate ≥ −2.0 pts (report the CI).
- **Reporting.** Every rule is reported as PASS or FAIL with its numbers. Nothing is dropped. No new variants, seeds or
  benchmarks are added after results exist; anything extra is labelled "exploratory, post hoc".

## Deliverables

- `~/sft_se3/RESULTS.md` containing:
  1. the environment (GPUs, versions) and the exact configs;
  2. the super-expert check table;
  3. training curve summary and wall-clock;
  4. a table of all variants × all benchmarks;
  5. all paired deltas with CIs;
  6. recovered fraction and selectivity;
  7. a PASS/FAIL line for P0, P1, H1, H2, H3 and H4;
  8. ‖ΔW‖ ranks of the super experts;
  9. deviations from this plan;
  10. a 5-line plain-language summary.
- `~/sft_se3/results.tar.gz` with: PREREG.md, LOG.md, RESULTS.md, all lm-eval result JSONs and sample JSONLs, the
  variant pick logs, the norm table, the training logs, and the scripts (train, make_variant, analyze, se_check). Leave
  out model weights. Include the adapter (`adapter_A/`, about 0.5 GB) only if it fits under 2 GB.

## Expected timing (8× A100 80 GB)

| step | time |
|---|---|
| Setup and download | ~1 h |
| SE check and base MMLU | ~0.5 h |
| Training | ~2–5 h (the HF MoE expert loop is slow; measure it) |
| 6 merges and evals | ~2–3 h |

The total is roughly 6–9 h. If the node has fewer or smaller GPUs, keep the configs fixed. Change only the parallelism
and micro-batch, and log it.
