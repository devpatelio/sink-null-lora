# Pre-registration: GPU SG-LoRA Full-Scale Evaluation (Qwen3-30B-A3B & OLMoE-1B-7B)

**Written:** 2026-12-04 ~01:25 UTC — **before** any GPU SG-LoRA profiling, post-hoc full-MMLU, online SG-LoRA, or GPU OLMoE run exists (and before seed-7 Qwen MMLU results land).

**Motivation.** Our pre-registered `SE3` runs on Qwen3-30B-A3B establish that zeroing the shared LoRA delta on 3 published super experts recovers MMLU forgetting both post-hoc and online (seed 42; seed 7 running). However, `SE3` relies on hardcoded, published expert IDs. **SG-LoRA (Sensitivity-Gated LoRA)** replaces hardcoded IDs with a general, model-agnostic calibration procedure: estimate diagonal Fisher sensitivity $F_{\ell,e}$ on a small generic text corpus, normalize per layer $s_{\ell,e} = F_{\ell,e} / \operatorname{median}_j F_{\ell,j}$, and construct either a hard gate $\phi_{\ell,e} = \mathbb{1}[s_{\ell,e} \le \tau]$ or a continuous soft gate $\phi_{\ell,e} = 1 / (1 + \lambda s_{\ell,e})$.

CPU pilots (`results/sg_lora/`, 8–16 sequences) showed promising directionality on Qwen3-30B-A3B and OLMoE-1B-7B — including Fisher beating activation-outlier masking by ~40% on OLMoE off-domain KL — but were pilot-scale only. This spec locks the full-scale GPU evaluation, hyperparameters, baselines, and PASS/FAIL rules.

---

## Locked Method Hyperparameters (shared across ALL models and tasks)

- **Calibration corpus:** WikiText-103 (`wikitext103_test_256x1024.pt`), disjoint calibration splits `A = X[:64]` and `B = X[64:128]` (128 sequences total, truncated to 256 tokens = 32,640 tokens; `X[128:256]` is strictly held out for KL evaluation). Code (`code_python`) is never seen during calibration.
- **Zero-shot random probe:** `unit_probe(rank, seed=7)` (`rank=48` for Qwen3-30B-A3B, `rank=8` for OLMoE-1B-7B), unit Frobenius norm per layer projection (`scripts/sg_lora_profile.py`).
- **Gate rule (`scripts/sg_lora.py`):**
  - **Hard SG-LoRA:** $\tau = 100$ ($\phi_{\ell,e} = 0$ if $s_{\ell,e} > 100$, else $1$).
  - **Soft SG-LoRA:** $\lambda = 0.01$ ($\phi_{\ell,e} = 1 / (1 + 0.01\, s_{\ell,e})$).
- **Controls (computed on the exact same 128×256 calibration tokens):**
  - `activation`: zero the global top-$k$ experts by max $|\text{down\_proj}(y)|$, where $k$ matches the number of zeroed experts in `base_hard` (replicates Su et al.'s super-expert activation criterion at matched sparsity).
  - `routing`: zero the global top-$k$ experts by calibration token routing count (MoE-Sieve-style baseline).
  - `random`: within each layer $\ell$, zero the same count $k_\ell$ of uniformly random experts (`seed=42`).
  - `uniform_soft`: constant $\phi_{\ell,e} = \overline{\phi}_{\text{soft}}$ across all experts (tests whether uniform dampening explains gating).
- **No hyperparameter sweeps on evaluation benchmarks.** $\tau=100$ and $\lambda=0.01$ are fixed from the CPU pilot before seeing any GPU benchmark score.

---

## Experiment 1: Qwen3-30B-A3B Full-Scale Post-Hoc Repair (Zero Retraining)

**Checkpoints:** `e3_shared_r768_a256_s42` step 30 (existing) and `e3_shared_r768_a256_s7` step 30 (if seed 7 passes its forgetting precondition: `ungated − base` MMLU CI upper bound $< 0$).

**Profiling (`scripts/sg_lora_gpu_profile.py`):**
- Compute `sg_base_hard`, `sg_base_soft` (from zero-shot random probe on base model), `sg_learned_hard`, `sg_learned_soft` (from the `s42` trained adapter direction), plus `activation`, `routing`, `random`, and `uniform_soft`.
- Report split-half reliability (half A vs. half B Spearman & outlier Jaccard), random-vs-learned overlap, super-expert recovery (`L1E68`, `L2E92`, `L3E82`), and full-vs-diagonal quadratic curvature ratio.

**Evaluations (full benchmarks, identical settings to `launch_r768_s7.sh`):**
- **MMLU 5-shot (`n = 14,042`, `--log_samples`, `lmeval_gated.py`):**
  - Already run / running: `base`, `unmasked`, `se3` (s42 & s7).
  - Primary new arms (s42; plus s7 if s7 forgets): `sg_base_hard`, `sg_base_soft`, `sg_learned_hard`, `sg_learned_soft`, `activation`, `random`, `uniform_soft`.
- **DAPO-500 held-out mean@8 (eval-only, 2 GPUs, `experiments_sg_qwen_evalonly.json`):**
  - Compare `sg_base_hard`, `sg_learned_hard`, `sg_base_soft`, and `activation` against `unmasked` and `se3` on `s42`.
- **KL (`offline_lora_diag.py kl`, `kl_setA` held-out splits):** WikiText, Code, and In-domain Math for all gates.

**Decision rules (95% paired per-question bootstrap, 10,000 resamples):**
- **Q1 (Automatic Recovery):** `sg_base_hard − unmasked` and `sg_learned_hard − unmasked` MMLU CI lower bounds $> 0$.
- **Q2 (Parity with Oracle SE3 & Base):** `sg_learned_hard − se3` MMLU CI lower bound $\ge -0.35$ pts, and `sg_learned_hard − base` CI upper bound $\ge 0$.
- **Q3 (Specificity):** `sg_base_hard − random` and `sg_base_hard − uniform_soft` MMLU CI lower bounds $> 0$.
- **Q4 (Fisher vs. Activation on Qwen — reported neutrally):** Report paired `sg_base_hard − activation` and `sg_learned_hard − activation` on MMLU, DAPO, and Wiki/Code KL. (Hypothesis: on Qwen, where 3 massive-activation super experts dominate MMLU, both may tie on MMLU while learned-direction Fisher achieves lower off-domain KL.)
- **Q5 (Hard vs. Soft):** Report paired `sg_base_soft − sg_base_hard` and `sg_learned_soft − sg_learned_hard` on MMLU and DAPO.
- **Q6 (Task Retention):** `sg_base_hard − unmasked` and `sg_learned_hard − unmasked` DAPO mean@8 point estimates $\ge -1.5$ pts (CIs reported).

---

## Experiment 2: Qwen3-30B-A3B Preventive Online SG-LoRA (Zero Hardcoded IDs)

**Run:** `gate_sgbasehard_r768_a256_s42` (and `s7` if time & s7 forgetting precondition allow), identical to `gate_se3_r768_a256_s42` (shared `r768`, `α256`, `lr 1e-4`, 4 GPUs, 30 steps) except `SKYRL_MOE_LORA_GATE = results/gates/sg_qwen_gpu/base_hard.npz` (derived purely from the frozen base model before training).

**Metrics:** Full MMLU 5-shot (`n = 14,042`), held-out DAPO-500 mean@4 at step 30, and Wiki/Code/In-domain KL.

**Decision rules:**
- **P1 (Online Prevention):** `online_sg_base_hard − ungated` MMLU CI lower bound $> 0$, AND paired DAPO step-30 point estimate $\ge -1.5$ pts.
- **P2 (Matches Oracle SE3 Online):** Report paired `online_sg_base_hard − online_se3` on MMLU and DAPO.

---

## Experiment 3: Second MoE Backbone — OLMoE-1B-7B-0125-Instruct Full-Scale GPU Study

**Why OLMoE is decisive:** No super experts are hardcoded; the CPU pilot indicated that Fisher detects `(L1, E18)` which max-activation misses, cutting off-domain KL by ~40% more than activation-outlier masking at matched $k$. This experiment tests whether that separation holds at full scale across **3 seeds (`42, 7, 13`)**.

**Profiling (`scripts/sg_lora_gpu_profile.py --model allenai/OLMoE-1B-7B-0125-Instruct`):**
- Same 128×256 WikiText calibration, `rank=8`, $\tau=100$, $\lambda=0.01$.
- Produces `base_hard`, `base_soft`, matched-$k$ `activation`, `routing`, `random`, and `uniform_soft`.

### 3a. OLMoE SFT on GSM8K (3 seeds: 42, 7, 13)
- **Data:** `gsm8k/train.parquet` (2,048 randomly sampled training examples per run, max length 384, loss on answer tokens only; 1 epoch, effective batch 16 → 128 optimizer steps).
- **Model & LoRA:** Expert MLPs (`gate_up_proj`, `down_proj`), shared `rank=8`, `α=16`, AdamW `lr=5e-4`, cosine schedule, bf16.
- **Arms (9 total per seed):**
  1. `full` (ungated shared `r8`),
  2. `sg_hard` (preventive base-profiled hard SG-LoRA),
  3. `sg_soft` (preventive base-profiled soft SG-LoRA),
  4. `activation` (preventive matched-$k$ max-activation mask),
  5. `routing` (preventive matched-$k$ routing-frequency mask),
  6. `random` (preventive matched-$k$ layer-matched random mask),
  7. `uniform_soft` (preventive mean-$\phi$ uniform scaling),
  8. `per_expert` (independent per-expert LoRA `r1` per expert, `α/√r`-matched to shared `r8`: `α = 16/√8 ≈ 5.66`, same 8× parameter budget baseline),
  9. Post-hoc `repair_hard` and `repair_soft` applied to the trained `full` adapter (profiled on the learned adapter direction).
- **Evaluations (per seed, paired by item):**
  - **Off-domain KL:** Full disjoint eval splits (`X[128:256]`, 128 sequences × 256 tokens) on **WikiText-103** and **Code (Python)**.
  - **General capability retention (paired accuracy):** Stratified **MMLU 0-shot** (`n = 1,140`, 20 questions × 57 subjects from cached `cais___mmlu`) + full **ARC-Challenge validation** (`n = 299`).
  - **Target task:** **GSM8K validation** (`n = 256` held-out problems, greedy exact match + teacher-forced answer NLL gain).

### 3b. OLMoE GRPO on ARC-Challenge (3 seeds: 42, 7, 13)
- **Data:** Full cached `ARC-Challenge` train split (~1,119 4-choice questions), batch 8 prompts × 8 rollouts per step, 1 epoch (~140 GRPO steps), `lr=2e-4`, shared `rank=8`, `α=16`.
- **Arms (6 total per seed):** `full`, `sg_hard`, `sg_soft`, `activation`, `routing`, `uniform_soft`.
- **Evaluations (per seed, paired by item):**
  - Full **ARC-Challenge test** (`n = 1,172`) accuracy (target task),
  - Stratified **MMLU** (`n = 1,140`) retention,
  - Full disjoint **WikiText-103** and **Code** KL (128 × 256).

**OLMoE Decision Rules (3-seed pooled paired bootstrap, 10,000 resamples):**
- **O1 (Drift Reduction):** `sg_hard` and `sg_soft` reduce Wiki and Code KL relative to `full`, `random`, `routing`, and `uniform_soft` (95% CI upper bound $< 0$ on all comparisons) in both SFT and GRPO.
- **O2 (Fisher vs. Activation — key novelty test):** Paired `sg_hard − activation` on held-out **Code KL** and **Wiki KL** has 95% CI upper bound $< 0$ (Fisher beats activation-outlier at matched $k$). Also report paired MMLU and target-task deltas.
- **O3 (Retention & Task Parity):** If `full` exhibits MMLU forgetting (CI $< 0$), `sg_hard` / `repair_hard` recover a positive fraction (CI $> 0$) while remaining within $-2.0$ pts of `full` on GSM8K EM (SFT) / ARC-C test (GRPO).
- **O4 (Hard vs. Soft):** Report paired `sg_soft − sg_hard` across drift, MMLU, and target task with no cherry-picking.

---

## Reporting Standard
Every rule (`Q1–Q6`, `P1–P2`, `O1–O4`) is reported verbatim as PASS, FAIL, or UNINFORMATIVE with point estimates and 95% CIs. Nothing is dropped if negative. Any additional ablations (e.g., $\tau$ or $\lambda$ sweeps for the Pareto figure) are explicitly labelled **exploratory**.

---

## Addendum A (2026-12-04 ~02:00 UTC, written before any GPU SG-LoRA or OLMoE GPU data exists). Supersedes Exp 3's design and O1–O4.

**Why.** (1) The `activation` control above (global top-k at matched k) is not the Super Experts method: in the CPU pilot it put 96 of its 107 experts in Qwen layer 46. (2) τ=100 gates ~107 Qwen experts, and masks that large cost ~2 pts DAPO online at r48 (Ch.11/14). (3) An OLMoE comparison is only informative if the ungated adapter both learns the task and forgets. (4) The ARC "GRPO" in Exp 3b trains a one-token letter choice, which is the same format MMLU is scored in, so it cannot be a forgetting testbed. It is dropped.

**Activation baseline = the Super Experts paper's code rule** (github ZunhaiSu/Super-Experts-Profilling, `eval_utils.py`):
- per expert, a = the max |down_proj output| over all calibration tokens and hidden dims;
- the population is layers with index < round(0.75·L);
- select experts with a > P99.5(population) AND a > max(population)//10.
On our Qwen activation profile this gives exactly {L1E68, L2E92, L3E82} = SE3. So on Qwen, **SE3 is the activation baseline**. On OLMoE, the gate is computed with the same rule from the same 128×256 WikiText calibration tokens. Matched-k top-k is kept as a secondary control, `activation_topk`.

**Second threshold.** τ=1000 (`sg_hard_t1000`) is pre-registered as a secondary arm next to the primary τ=100.

**Metrics.**
- **Retention (primary):** MMLU **option-likelihood** accuracy, i.e. the argmax of log p(" A"…" D" | prompt).
- **Retention (secondary):** MMLU **free-form** accuracy: chat template, greedy decoding of ≤8 tokens, first standalone A–D letter; an unparseable answer counts as wrong, and the parse rate is reported.
- **Interpretation rule:** if free-form drops while option-likelihood holds, report a loss of instruction-following / answer format, **not** erased knowledge.
- **Diagnostics only:** KL (wiki/code). No PASS/FAIL rule uses KL.
- **Task:** GSM8K greedy exact match.

### Stage 0: OLMoE forgetting stress test and recipe selection (seed 42, ungated only)
- **Model:** OLMoE-1B-7B-0125-Instruct (the only OLMoE cached; the HF token has expired). Experts-only shared LoRA r8 α16, GSM8K SFT, 2,048 train examples, 1 epoch, batch 16 (128 steps), cosine schedule, clip 1.0.
- **LR ladder:** {5e-4, 1e-3, 2e-3, 4e-3}, one GPU each.
- **Screen data, disjoint from the final data:**
  - **MMLU validation split** (1,531 items). The final retention test is the MMLU **test** split (14,042).
  - **GSM8K test split** (1,319), shuffled with seed 42: items [0:400) are the screen, items [400:1319) are the final task set (919).
- **Forgetting stress test** (paired bootstrap, 10,000 resamples, 95%): ungated EM gain over base has CI lower bound > 0 **AND** ungated MMLU-val option-likelihood change vs base has CI upper bound < 0.
- **Recipe = the smallest LR on the ladder that is a stress test.** It is written into this file before any final-split evaluation.
- **If no LR qualifies:** OLMoE is reported as "no knowledge forgetting under this SFT", and the classification (format loss or none) is reported from the free-form screen. Stage 1 then runs at the smallest LR with a task gain, with retention labelled accordingly.
- **Adapters are saved.** The ladder runs at η*/4 and η*/2 are reused in stage 1.

### Stage 1: OLMoE matched-task-accuracy comparison (seeds 42, 7, 13; locked LR η*)
- **Preventive arms:**
  - `full`, `sg_hard` (τ=100), `sg_hard_t1000`, `sg_soft`, `activation` (paper rule), `random` (layer-matched to sg_hard);
  - **lower-LR family:** full at η*/4, η*/2, η*;
  - **smaller-adapter family:** shared rank r ∈ {1, 2, 4, 8} with α = 16·√(r/8), which holds α/√r and therefore the Adam step size fixed.
- **Post-hoc arms** on each seed's `full` adapter:
  - `repair_hard` (τ=100, learned-direction Fisher), `base_hard` gate, `activation`, `random`;
  - **shrink family:** a uniform φ = c, for c ∈ {0.25, 0.5, 0.75, 1}.
- **Final evaluation:** GSM8K final 919 (task); MMLU test 14,042 option-likelihood (primary retention) and free-form (secondary); ARC-C test 1,172 option-likelihood (secondary); wiki/code KL (diagnostic).
- **H-match (headline), reported separately for preventive and post-hoc:**
  - **Families** (lower-LR, smaller-adapter, shrink): interpolate retention linearly along the family's (task, retention) curve at SG's task accuracy, giving Δ = ret_SG − ret_family(task_SG).
    - Paired bootstrap jointly over GSM8K and MMLU items, pooled over 3 seeds, with per-seed values reported.
    - **PASS** if the pooled CI lower bound > 0.
    - **UNINFORMATIVE** if SG's task accuracy lies outside the family's range (no extrapolation).
  - **Single-point baselines** (activation, random): **PASS** if Δretention CI lower bound > 0 and Δtask CI lower bound > −2 pts.
- **Plots:** task accuracy vs retained accuracy, per seed, for all arms.

### Qwen additions (eval-only, r768 α256, seeds 42 and 7)
- Add `sg_hard_t1000` and a **post-hoc shrink family**, uniform φ = c ∈ {0.25, 0.5, 0.75}, on full MMLU-test and DAPO-500.
- H-match is applied post-hoc, with SG and SE3 compared against the shrink curve.
- The Qwen activation baseline is SE3 (see above).
- **Stage 0 fallback (added 02:05 UTC, before data):** if no LR gives Instruct a task gain (EM CI lower bound > 0), stage 0 is repeated unchanged on the base model `allenai/OLMoE-1B-7B-0125`. Free-form MMLU is then reported, but it is not interpretable for a base model.
- **Stage 0 configs (locked 02:30 UTC, before any stage-0 data):** exactly 6 ungated (lr, epochs) configs on seed 42:
  (5e-4,1), (1e-3,1), (2e-3,1), (4e-3,1), (2e-3,2), (4e-3,2). One epoch = 128 steps; micro-batch 16, batch 16.
  - **Selection rule:** among configs that pass the stress test, pick the one with the smallest lr×epochs; on a tie, pick fewer epochs.
  - **Stage 0 is gate-blind.** It never loads, trains or evaluates a gated arm. τ=100, λ=0.01, τ=1000 (secondary) and the published Super Experts rule are locked above and are not tuned at any point.
  - **Single pipeline:** stage 0 runs as `sg_lora_olmoe_gpu.py --task stage0` via `launch_sg_lora_olmoe_gpu.sh stage0`. Stage 1 refuses to start until `results/sg_lora_gpu/stage0/LOCK` exists.

### Addendum B (2026-12-04 ~02:50 UTC). Stage-0 measurement fix and base-model fallback, decided before any rescored or base data
- **Instruct stage 0 result (as originally scored):** no config was a stress test. Low LRs gave a non-significant EM gain and no MMLU change. High LRs dropped MMLU option-likelihood but gave no EM gain.
- **Bug found afterwards:** SFT targets carry no EOS, so trained models keep generating after `#### N`. The GSM8K scorer took the last number after the *last* `####`, which can score text generated after the answer. That understates trained-model EM. The base Instruct model also scored only 43% at 256 new tokens, so truncation is possible too.
- **Corrected GSM8K metric (primary from now on, stage 0 and stage 1):** greedy decoding, max 512 new tokens, prediction = the first number after the first `####` (if there is no `####`, the last number, as before). Text after a "\nQuestion:" line is cut. EM at a 256-token cut of the same generation is reported as the truncation check. Generated texts are saved.
- **Instruct:** the 6 saved stage-0 adapters are **re-scored, not retrained**, with the corrected metric. MMLU metrics are unaffected but recomputed in the same pass. The stage-0 rule and the selection rule are unchanged.
- **Base-model fallback** (`allenai/OLMoE-1B-7B-0125`), run in parallel because Instruct's eligibility is now uncertain. The base model has no chat template, so it uses a **plain format**:
  - GSM8K: `Question: {user content}\nAnswer:`, with training target " " + answer.
  - Free-form MMLU: the raw prompt ending in "Answer:", greedy decoding of ≤8 tokens.
  - Option-likelihood MMLU is identical across models. Same 6 configs and the same rule.
- **Which model goes to stage 1:** Instruct if any re-scored Instruct config passes, otherwise base if any base config passes. If both fail, OLMoE is reported as having no SFT forgetting stress test, and stage 1 on OLMoE is dropped.
