# Pre-Registration: Sink-Mediated Forgetting Replication on DeepSeek-V2-Lite under GRPO

**Date:** 2026-12-04  
**Model:** `deepseek-ai/DeepSeek-V2-Lite` (16B total / 2.4B active; 27 layers: layer 0 dense, layers 1–26 MoE with 64 routed experts, top-6, + 2 always-on shared experts; MLA attention).  
**Detected sink expert (calibration-light, one forward pass of the base model on random vocab IDs):** **`L3 E54`** (`1 / 1,664 = 0.06%` of routed slots; `routed_frac = 100.0%` at token 0, output peak `1,148.2` vs. runner-up `2.44` (`471×` margin), `fc2` token-0 input SVD `σ1/σ2 = 46.35`, `e1 = 99.44%`).

## 1. Research Questions

1. **Cross-architecture RL replication (Primary):** Does shared-LoRA GRPO on a second, architecturally distinct MoE family (DeepSeek MLA + shared experts) exhibit sink-mediated catastrophic forgetting localized to its calibration-light detected sink expert **`L3 E54`**?
2. **Causal mechanism (Token-0 + Rank-1 Sink-Null):** On ungated RL adapters that forget MMLU, does (a) post-hoc masking of `L3 E54`, (b) token-0-only gating of `L3 E54` (`pos0` vs `posgt0`), and (c) rank-1 Sink-Null projection on `L3 E54` (`k = 1` vs random rank-1 direction `rand1`) recover the bulk of MMLU forgetting, and how do they compare on the **same seeds** against post-hoc uniform shrink (`0.5×`, `0.75×`)?
3. **Training-time prevention vs. smaller-step frontier & per-expert parity:** Across 3 seeds (`42, 7, 13`) in a reliable RL forgetting regime, we compare two training-time sink-prevention methods against controls:
   - **`online_L3E54`** (whole-expert gating): `φ[3, 54] = 0`, all other `1,663` routed slots `= 1` (requires per-expert MoE masking).
   - **`online_sinknull_dual`** (**Dual-Side Sink-Null LoRA reparametrization**, primary methodological contribution): a differentiable forward reparametrization directly on the *shared* LoRA factors of sink layer `L = 3`, requiring **zero** per-expert MoE kernel changes:
     \[
     \tilde{B}_{1,\ell} = (I - V_{1,\ell} V_{1,\ell}^\top)\, B_{1,\ell}, \qquad \tilde{A}_{2,\ell} = A_{2,\ell}\,(I - u_{2,\ell} u_{2,\ell}^\top),
     \]
     where \(u_{2,\ell} \in \mathbb{R}^{d_{\text{ff}}}\) is the calibration-light top right singular vector of `L3 E54`'s token-0 `fc2` input (`e1 = 99.43%`) and \(V_{1,\ell} = [[u_{2,\ell}; 0], [0; u_{2,\ell}]] \in \mathbb{R}^{2 d_{\text{ff}} \times 2}\) projects `u2` out of both `gate` and `up` halves of `fc1`'s output.
     - **Why forward reparametrization (not gradient projection):** Adam's diagonal preconditioner \(1/\sqrt{v_t}\) rescales each coordinate separately and rotates projected gradients back out of the null space. Applying the projection inside the forward pass guarantees \(\tilde{B}_{1,\ell}\) and \(\tilde{A}_{2,\ell}\) remain strictly orthogonal to the sink subspace at every step from step 0 (including the first gradient to \(B\)) and merge into a standard LoRA with zero inference overhead.
     - **Explicit scope note:** Because the LoRA is shared across routed experts in layer 3, this projection removes those 1–2 directions for **all 64 routed experts in layer 3** (`1/1,408 = 0.07%` of `fc2` input space, `2/2,816 = 0.07%` of `fc1` output space), not exclusively `L3 E54`.
   - **`online_sinknull_fc2`** (**`fc2`-only single-side ablation**): applies only \(\tilde{A}_{2,\ell} = A_{2,\ell}(I - u_{2,\ell} u_{2,\ell}^\top)\) while leaving \(B_{1,\ell}\) unconstrained, directly testing whether blocking the `fc1` output → frozen \(W_{\text{down}} u_2\) pathway is needed in addition to `fc2`.
   We test whether `online_sinknull_dual` and `online_L3E54`:
   - prevent MMLU forgetting relative to `ungated` with no detectable GSM8K cost (same-seed paired comparisons; never mixing seeds across retention and task metrics),
   - outperform gating 1 random same-layer expert (`online_L3E0`),
   - **decisive acceptance test:** keep strictly more MMLU than the **smaller-step training frontier** (`shrink_half`, `shrink_quarter` scaling `α`, plus `lr_half`, `lr_quarter` scaling `lr`, 3 seeds) at matched or higher GSM8K accuracy (and beat `posthoc_shrink_0.5` / `0.75`), and
   - match or beat parameter-matched & `α/√r`-matched per-expert LoRA (`per_expert`, `r = 4`, `64 × 4 = 256` total rank).
4. **Longer GRPO horizon:** Does the sink-mediated forgetting effect persist beyond early optimization (`2×` step budget, e.g., `80` steps vs `40` steps)?

## 2. Training & Evaluation Protocol

- **RL task:** On-policy GRPO (`β_KL = 0`, clipping `ε = 0.2`, 1 update per rollout batch) on GSM8K (`train.parquet`, 7,473 items; 2-shot plain prompt format matching DeepSeek-V2-Lite base).
- **Reward:** Verifiable binary exact match (`1.0` if extracted numeric answer after `####` matches gold, `0.0` otherwise). Group-normalized advantage `(r - mean) / (std + 1e-6)`; zero-variance groups are skipped.
- **Rollouts:** `B = 12` prompts × `G = 8` completions (`96` rollouts/step), `temperature = 0.8`, `top_p = 0.95`, `max_new_tokens = 256`, stop at `"\nQuestion:"` / `"\n\nQuestion:"`. Rollouts via vLLM (`dtype=bfloat16`, bit-exact in-place weight sync from HF adapter + gate `φ`), policy gradients via HF `probe_forward` on the exact `prompt_token_ids + output_token_ids`.
- **Adapter:** Routed-expert-only LoRA (`fc1` = `gate_up_proj`, `fc2` = `down_proj` across all 26 MoE layers `L = 1..26`). Shared LoRA uses `r = 256`; parameter-matched per-expert LoRA uses `r = 4` (`64 × 4 = 256`) with matched `α / √r` (`α_pe = α / 8`). Optimizer: AdamW (`wd = 0`, `grad_clip = 1.0`, constant LR with 3-step linear warmup).
- **Evaluations (strictly disjoint from training):**
  - **GSM8K:** full `validation.parquet` (`1,319` items), greedy decoding in vLLM (`max_new_tokens = 256`, stop at `"\nQuestion:"`).
  - **MMLU (5-shot):** stratified `2,850` items (`50 / subject × 57 subjects`, using `dev` split for 5-shot examples) during Stage-0 screen; **full `14,042` items (5-shot)** for all Stage-1 arms and post-hoc ablations. All comparisons use paired per-item bootstrap CIs (`B = 2,000`, `95%`).
  - **Off-domain KL:** held-out WikiText-103 (`X[128:256]`) and Code (`X[128:256]`), 128 sequences × 256 tokens each, `KL(adapted || base)` and `KL(base || adapted)`.
  - **Weight & sink-capture diagnostics:** on `L3 E54` `fc2`, `‖sc·M u2‖ / RMS_col(sc·M)`, `|cos(u0(M), M u2)|`, `A` column-norm rank of the sink coordinate, and token-0 residual peak shift `Δ max |h_L3|`.

## 3. Two-Stage Locking Protocol

### Stage 0 — Gate-Blind Forgetting Regime Screen (seed 42 only)
Run ungated `shared r = 256` GRPO (`lr = 1e-4`, `40` steps, checkpoints at step `20` and `40`) across `α ∈ {128, 256, 512}` (`α/√r ∈ {8, 16, 32}`) in parallel on GPUs 0–2. Inspect **ungated** metrics only.
- **Lock rule:** Pick the smallest `(α*, T*)` with `ΔGSM8K ≥ +10.0` pts over base AND `ΔMMLU ≤ −1.5` pts (on 2,850-item 5-shot MMLU). If none reaches `ΔMMLU ≤ −1.5` at `lr = 1e-4`, run one follow-up ungated screen at `lr = 3e-4` (or `80` steps) using the same gate-blind rule before touching any gated arm.

### Stage 1 — Locked 3-Seed Main Suite (`seeds = {42, 7, 13}`)
*(Amended prior to `stage0_a512` reaching step 20 and prior to locking `(α*, lr*, T*)`.)*

With `(α*, lr*, T*)` locked:
1. **`ungated`** (3 seeds) + same-seed post-hoc evals on each saved adapter: `posthoc_L3E54`, `posthoc_pos0_L3E54`, `posthoc_posgt0_L3E54`, `posthoc_sinknull_k1`, `posthoc_rand1`, `posthoc_L3E0`, `posthoc_shrink_0.5`, `posthoc_shrink_0.75`.
2. **`online_sinknull_dual`** (3 seeds): forward reparametrization on `L = 3` projecting `u2` out of both `B1` (`gate` & `up`) and `A2` (zero MoE kernel changes).
3. **`online_sinknull_fc2`** (3 seeds): forward reparametrization ablation projecting `u2` out of `A2` only (`B1` unconstrained).
4. **`online_L3E54`** (3 seeds): whole-expert gating (`φ[3, 54] = 0`, all other `1,663` routed slots `= 1`).
5. **`online_L3E0`** (3 seeds): specificity control (`φ[3, 0] = 0`).
6. **Smaller-step family (3 seeds each):**
   - `shrink_half` (`α*/2`, `lr*`) & `shrink_quarter` (`α*/4`, `lr*`)
   - `lr_half` (`α*`, `lr*/2`) & `lr_quarter` (`α*`, `lr*/4`)
7. **`per_expert`** (3 seeds): parameter- & `α/√r`-matched per-expert LoRA (`r = 4`, `α_pe = α*/8`).
8. **`long_horizon`** (seed 42, plus seeds 7 & 13 if time permits): `ungated` vs `online_sinknull_dual` vs `online_L3E54` at `2× T*` steps.

## 4. Pre-Registered Pass/Fail Criteria

- **Replication Pass:** Across the 3 seeds, `ungated` forgets MMLU (mean `ΔMMLU ≤ −1.0` pt, ≥ 2/3 seeds with 95% CI strictly `< 0`), AND `online_L3E54` recovers ≥ 50% of the MMLU loss (`online_L3E54 − ungated` 95% CI strictly `> 0` on pooled items) with GSM8K within `−1.5` pts of `ungated`, AND beats `online_L3E0` (CI `> 0`).
- **Dual-Side Reparametrization Pass:** `online_sinknull_dual` achieves ≥ 80% of `online_L3E54`'s MMLU recovery (95% CI strictly `> 0` vs `ungated`) with GSM8K within `−1.5` pts of `ungated`, without any per-expert MoE mask. Comparing `online_sinknull_dual` vs `online_sinknull_fc2` directly tests whether blocking the `fc1` output → frozen `W_down u2` pathway adds retention beyond `fc2`-only projection.
- **Mechanism Pass:** On forgetting seeds, `posthoc_pos0_L3E54` recovers ≥ 60% of `posthoc_L3E54`'s MMLU gain while `posthoc_posgt0_L3E54` recovers ≤ 25%; `posthoc_sinknull_k1` recovers ≥ 60% while `posthoc_rand1` is near zero.
- **Pareto Pass (vs. smaller-step family):** Either `online_sinknull_dual` / `online_L3E54` achieves strictly higher MMLU than the smaller-step frontier (`shrink_half`, `shrink_quarter`, `lr_half`, `lr_quarter`) at matched or higher GSM8K, OR if smaller steps dominate on both axes (as on OLMoE SFT), we report that honestly as a step-size Pareto result.
