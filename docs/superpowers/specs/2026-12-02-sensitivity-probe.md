# Sensitivity probe, Tiers 1 and 3: pre-registration (2026-12-02, written before any result)

**Question.** Should a per-expert gate for shared MoE LoRA come from routing load (free), or from a direct measurement
of learning utility and preservation cost? The answer decides whether learned or sensitivity-aware gates
(φ_e, or B·diag(d_e)·A) earn a training run.

**Object.** e4_shared_r48_a90_s42 at step 30: the ungated shared LoRA, r48, α90. Experts get a multiplier,
ΔW_e = φ_e·(α/r)·B·A, which is post-hoc and applies to fc1 and fc2 alike. Script: `scripts/sensitivity_probe.py`.

## Data (all splits are disjoint between scoring and evaluation)
- **Math**: the step-30 own rollouts (dapo_heldout dump, 500 prompts × 4), keeping only groups with nonzero reward variance (172).
  Shuffle with seed 0, then:
  - groups [0:112] are used for scoring, as split halves a (even) and b (odd);
  - groups [112:172] are used for evaluation (240 samples).
  - Max length is 2048 tokens.
- **Off-domain**: wikitext103_test and code_python, 256 × 1024-token chunks each.
  - Chunks [0:128] are used for Fisher (halves [0:64] and [64:128]).
  - Chunks [128:256] are used to evaluate KL.

## Scores, all [48 layers × 128 experts]
- `load`: training routing share from route_stats steps 1–5. This is the same prior the online gate uses.
- `U1`, `U0`: the GRPO utility −∂L/∂φ_e at φ=1 and at φ=0, where L = −mean_i adv_i · tokenmean_t log π(y_it).
  On-policy, with ratio 1; adv is computed group-wise as (r−mean)/(std+1e-6).
- `attr` = (U0+U1)/2: trapezoid attribution. It approximates the surrogate drop from zeroing expert e's adapter
  (exact for a quadratic, ignoring expert interactions).
- `util_norm` = U1 / n_e, where n_e is the number of tokens routed to e on the scoring data. This is the per-token utility.
- `F_wiki`, `F_code`: the model-sampled diagonal Fisher on φ at φ=0 (the base model). Sample y_t ~ p_base(·|x_<t)
  at every position, then accumulate Σ_seq (∂ Σ_t log p(y_t)/∂φ_e)², i.e. squared per-sequence gradients.
  The predicted KL contribution of e is F_e / (2·tokens).
- The NLL attribution on own responses is recorded as well.

## Families of per-layer gates (keep the top-M experts per layer, φ=1, all others φ=0)
| family | keep rule |
|---|---|
| load | highest `load` (top-M = the online top64 gate at M=64) |
| util_norm | highest per-token utility |
| attr | highest attribution |
| cost | lowest F_wiki/ΣF_wiki + F_code/ΣF_code (pure preservation) |
| ratio | highest attr / (cost + ε) (value per unit of drift, the "E1/E3" proposal) |
| random | uniform random, seed 0 (control) |
| mass (Tier 3) | the smallest per-layer prefix by load reaching cumulative mass τ, with τ calibrated so that the mean number kept equals M |

Budgets: M ∈ {32, 64, 96, 112} kept. Full (φ=1) and base are the references.

## Metrics per gate (eval split)
- `R_s`, the surrogate retention: mean_i adv_i·(tokenmean lp_c − tokenmean lp_base), divided by the same quantity for the full adapter.
- `R_nll`, the NLL retention on the eval rollouts: (NLL_base − NLL_c) / (NLL_base − NLL_full).
- `K_wiki`, `K_code`: per-token KL(adapted‖base). `K_rel` = mean of K_wiki/K_wiki_full and K_code/K_code_full.
- 95% paired bootstrap CIs: 2000 resamples over eval samples (math) and over sequences (wiki/code).

## Pre-registered decision
1. **Signal check.** A score whose pooled split-half Spearman (a vs b, over all 6,144 experts) is below 0.3 is
   declared noise. It is reported, but it cannot "win".
2. **Win at a budget.** At budget M, family F beats load if, against the load gate at the same M:
   - it is not worse on either axis (ΔR_s CI upper bound > 0 and ΔK_rel CI lower bound < 0, i.e. not significantly worse), and
   - it is significantly better on at least one axis (CI excludes 0 in the good direction).
3. **Overall.** F beats load overall if it wins at ≥2 of M ∈ {32, 64, 96}.
4. **Outcome:**
   - **ratio, attr or util_norm beats load** → learned or sensitivity-aware gates earn a training run (Tier 2 next: rank-wise).
   - **Only mass beats load** → adopt adaptive per-layer budgets (no M hyperparameter) and keep load as the signal.
   - **Nothing beats load** → load is sufficient for single-task gating. The sensitivity comparison becomes an analysis result.
5. **Also reported:**
   - Spearman of each score with load (per layer, median).
   - Predicted vs. actual full-adapter KL (Σ_e F_e/2T vs. measured), as a check of the diagonal/second-order approximation.

Caveat that travels with every result: these are post-hoc gates on an adapter trained ungated, and they predict online gates
only approximately (Gate 1 calibrates this).

## Tier 2 addendum (written 2026-12-02 ~08:55 UTC, before any Tier 1 or Tier 2 result exists)
The scoring pass computes rank-wise gates φ[L, e, k] (ΔW_e = s·B·diag(φ_e)·A, with fc1 and fc2 sharing a gate). Expert-level
scores are the sum over k. The pass also computes per-expert B-gradient probes at layers 0, 12, 24, 36 and 47, for both
objectives (GRPO surrogate and own-response log-likelihood), in each split half.

**Rank-wise ablation.**
- Budgets are matched by the fraction of update norm kept, per layer.
  - Kept norm = Σ_e m_eᵀ G m_e / (E · 1ᵀ G 1), where G = Σ_{fc1,fc2} s²·(BᵀB ∘ AAᵀ).
  - Targets: 0.25, 0.50, 0.75. For expert-level gates these equal M = 32, 64, 96.
- Rank-wise families:
  - rank_attr: (e, k) ranked by trapezoid attribution;
  - rank_ratio: attr / (rank cost + ε), where rank cost is F_rank normalized like the expert cost.
- Selection is greedy per layer, by score, until the kept fraction reaches the target.
- References: the expert-level load, attr and ratio gates at M = 32, 64, 96 from Tier 1, evaluated on the same split.
- **Rule:**
  - A rank-wise family "beats expert-level" if, at ≥2 of the 3 budgets, it satisfies the Tier-1 win rule against BOTH
    `load` and the best expert-level family at that budget.
  - The best expert-level family is the one with the highest R_s among those with K_rel ≤ load's.
  - Signal check: split-half Spearman of the rank attribution ≥ 0.3.

**Alignment (why sharing works).** Per probe layer and objective, K_ij = ⟨G_i^a, G_j^b⟩ (B-space, fc1+fc2), plus the same
in d-space (48-dim rank-gate gradients). Report gram_summary (share_ratio, cosine percentiles).
- Self-consistency is **required**: report the fraction of experts with ⟨G_e^a, G_e^b⟩ > 0. Below 0.6 → "alignment
  unreadable at this sample size" (no claim).
- Interpretation, only if readable:
  - share_ratio ≫ 1 with mostly positive cosines → expert updates are aligned, so sharing is close to free;
  - share_ratio ≈ 1 → expert updates are near-orthogonal, so sharing works for another reason (e.g. capacity is not binding);
  - negative mass → conflicts.
- The log-likelihood objective is a different question (the sharpening direction) and is labelled as such.

## Tier 1b addendum (written 2026-12-02 ~11:35 UTC, after the Tier-1 result, before any Tier-1b run)
**Why.** Tier 1's utility axis R_s had no power. Its CIs are about ±2, and the random control passed the win rule against
load. So Tier 1 could not answer "does a preservation-side signal beat load?". Tier 1 did show that Fisher cost is reliable
(split-half 0.83). Tier 1b is labelled **exploratory**: its design was chosen after Tier-1 unblinding.

**Axes.** R_nll (utility, CI ±0.01–0.02) and K_rel. R_s is reported but not used.

**Configs.** All post-hoc on the same adapter and eval split. "cost" is the Tier-1 combined Fisher cost, wiki + code.
- `costx{k}`, k ∈ {2, 4, 8, 16}: all experts except the k highest-cost per layer. costx16 = Tier-1 cost_M112.
- `load64_costx{k}`, k ∈ {4, 8, 16}: the load top-64 minus any of the top-k cost experts that are in it.
- `load64_randx{k}`: a size-matched control. It removes the same number of experts per layer as `load64_costx{k}`, drawn
  uniformly from the load top-64 (seed 1).
- `randx16`: all experts except 16 random per layer (seed 1). This is the size control for costx16.
- `costwikix16`, `costcodex16`: like costx16, but ranked by single-domain Fisher only.
- References, re-run in the same pass: `load_M32`, `load_M64`, `load_M96`.

**Hypotheses. A margin is an absolute ΔR_nll; "lower" means the 95% paired CI of ΔK_rel lies below 0.**
- **H1. Fisher picks drift beyond chance.** For each k ∈ {4, 8, 16}, compare load64_costx{k} with load64_randx{k}. Lower
  K_rel and ΔR_nll lower bound > −0.03 must hold at ≥2 of the 3 k.
- **H2. Better tradeoff than load top-M.** Four fixed pairs:
  - (costx4, load_M96)
  - (costx8, load_M96)
  - (load64_costx8, load_M64)
  - (load64_costx16, load_M64)

  In each pair the Fisher config must have lower K_rel and ΔR_nll lower bound > −0.03. H2 holds if ≥2 of the 4 pairs pass.
- **H3. Cross-domain transfer (applicability).** Both must hold, on point estimates:
  - costwikix16 has K_code_rel ≤ 1.5 × costcodex16's K_code_rel;
  - costcodex16 has K_wiki_rel ≤ 1.5 × costwikix16's K_wiki_rel.

**Outcome.**
- **H1 and H2:** a preservation-aware (Fisher-excluded) gate earns an **online** pilot. This is proposed to the user, not
  auto-launched.
- **H1 only:** Fisher finds the drift experts, but the tradeoff is no better than load.
- **Neither:** the cost "advantage" is just removing experts.
- H3 decides whether the Fisher can come from generic text or must match the protected domain.
- Every claim stays post-hoc. The Gate-1 online run drifted about 2× more than the same mask applied post-hoc.

## Online Fisher-excluded gate pilot (written 2026-12-02 ~21:50 UTC, before any run; approved by the user)
**Why.** Post-hoc, dropping the top-2 Fisher experts per layer (costx2) kept 94% of the held-out gain and cut K_rel to 0.18.
Online gating drifted about 2× more than post-hoc in Gate 1, so the post-hoc result may not survive training.

**Runs.**
- gate_costx2_r48_a90_s{42,7}: shared r48, α90, lr 1e-4, 30 steps, eval at steps 10/20/30 (mean@4, held-out 500 + AIME24).
- SKYRL_MOE_LORA_GATE = results/gates/posthoc_costx2_e4shared_s42_s30.npz (φ=0 on 2 experts per layer, 1 elsewhere).
- Everything else is identical to the ungated controls e4_shared_r48_a90_s{42,7} (U-90).

**Caveat.** The gate was computed from U-90 s42's trained adapter, so it uses information from a finished run. That is
fine for a feasibility pilot, but a deployable method needs the Fisher from an early checkpoint or the base model.
Seed 42 shares its seed with that adapter; seed 7 does not.

**Metrics.**
- Dev mean@4 at step 30 on held-out 500. The pair (gated s, U-90 s) is the comparison.
- Wiki and code KL with offline_lora_diag `kl` (same data as kl_setA / Gate 1), with --gate.

**Decision** (2-seed means; U-90 is dev 44.3, wiki KL 0.0268; P is 45.6 and 0.0095; gated top64 α125 is 46.5 and 0.0151):
- **ADVANCE** to a head-to-head vs P and gated top64 (Gate 2 style) if BOTH hold:
  - wiki KL ≤ 0.5 × U-90 (≤ 0.0134);
  - dev mean@4 ≥ U-90 − 2.0 pts (≥ 42.3).
- **Partial:** KL holds but accuracy fails, or the reverse. Report it; no auto follow-up.
- **KILL** if wiki KL > 0.75 × U-90. The drift experts get re-recruited online and Fisher exclusion does not transfer.
- Also reported: code KL, AIME24, and the logprob gap (rollout vs train, to confirm the gate is applied in export).

## Non-oracle mask + α test (written 2026-12-03 ~00:40 UTC, after the pilot's 2-seed accuracy and s42 KL, before any non-oracle score)
**Pilot status at writing.**
- costx2 α90: 2-seed acc 43.60 (U-90 44.28); s42 wiki KL 0.0052. s7's KL is still running.
- The mask is an oracle: Fisher of the finished U-90 s42 adapter, wiki + code.

**Candidate non-oracle masks** (top-2 per layer by Fisher, WikiText ONLY, so code stays held out):
- `rand`: zero-shot. The frozen base model with a random-direction shared probe (same shapes and norms as U-90's adapter,
  seed 0; scripts/sensitivity_probe.py `--random_probe 0`). No training signal.
- `s5`: early checkpoint. The U-90 s42 adapter at step 5.
- `s5x`: the cross-seed control. U-90 s7 at step 5.

**Overlap metric.** Mean over 48 layers of |top-2 ∩ oracle top-2| (0–2). Chance is 4/128 = 0.03. It is reported against
both the oracle wiki+code s30 hubs and the s30 wiki-only hubs.

**Mask choice for the next runs.**
- Use `rand` if its overlap with the oracle is ≥ 1.0. Otherwise use `s5` if its overlap is ≥ 1.0.
- If neither reaches 1.0, report and launch nothing.

**Runs with the chosen mask.** Shared r48, 30 steps, seeds 42 and 7:
- wave 1: α125 (the headline setting);
- wave 2: α90 (isolates non-oracle vs oracle at the pilot's α).

**Decision.** P has one seed: 45.6 dev, wiki KL 0.0095.
- "Matches P at lower drift" if the α125 2-seed mean acc ≥ 44.6 (within 1 pt of P) AND the mean wiki KL ≤ 0.0095.
- "Dominates" requires acc ≥ 45.6 as well. Anything else is reported as a point on the frontier.
- All wiki-KL claims use kl_setA's data. Code KL is fully held out from mask construction.

## Super-experts-only online gate (written 2026-12-03 ~08:33 UTC, user-approved; before any SE3 training run exists)
**Status at writing.**
- Post-hoc on U-90 s42 step 30, excluding only the 3 published super experts (Su et al., arXiv 2507.23279; L1E68,
  L2E92, L3E82, 0-based) cuts KL: wiki 0.0263→0.0061, code 0.0105→0.0026, in-domain 0.0584→0.0309.
- No accuracy has been measured with this mask, post-hoc or online.

**Arm.** `gate_se3_r48_a90_s{42,7}`.
- Identical to the gated pilot arms: shared r48, lr 1e-4, 4 GPUs, 30 steps, eval every 10, scripts/experiments_se3.json.
- Gate: results/gates/superexperts3.npz (φ = 0 on the 3 super experts, 1 on the other 6,141).
- α90: the U-90 step size, because 99.95% of experts are unmasked.
- Seeds 42 and 7. No other arm, seed or α is added after the results are seen.

**Metrics.** Same as before:
- held-out DAPO-500 mean@4 at step 30;
- wiki, code and in-domain KL from offline_lora_diag `kl` (kl_setA data) with `--gate superexperts3.npz`;
- the paired per-problem 2-seed bootstrap Δ vs P and vs U-90.

**Decision.** 2-seed means; the bar is unchanged from the non-oracle test.
- **"Matches P at lower drift"**: acc ≥ 44.6 AND wiki KL ≤ 0.0095.
- **"Dominates P"**: acc ≥ 45.78 (P's 2-seed mean) as well.
- **Drift fails** (wiki KL > 0.0134 = 0.5 × U-90): the post-hoc result does not transfer online. The shared A/B moves
  the drift into other experts.
- Anything else is a frontier point.

**Prediction (stated before running).** acc ≈ U-90 (43–45.5), wiki KL 0.006–0.008. That is a frontier point that fixes
drift without reaching P's accuracy. Results are reported whichever way they fall.

## r768 MMLU recovery and prevention with the SE3 mask (written 2026-12-03 20:56 UTC, user-approved; before any result below exists)
**Status at writing.**
- Shared r768 seed 42 at step 30, ungated: α256 DAPO 45.55, MMLU −0.87 [−1.25, −0.51] vs base (436 base-correct answers
  lost, 314 gained, net −122). α362: DAPO 42.10, MMLU −0.90 [−1.35, −0.48] (554 lost / 427 gained).
- Post-hoc SE3 cuts their wiki KL by 75–80%. MMLU with the mask has not been measured.
- All tests are seed 42 only.

**(a) Post-hoc recovery: eval-only, no training.**
- MMLU 5-shot (lmeval_gated.py, 1 GPU, batch 4, the same settings as the ungated r768 evals) on r768 α256 and α362 at step 30
  with --gate superexperts3.npz.
- **Primary:** paired MMLU, masked − ungated at α256 (n = 14,042), with a 95% per-question bootstrap CI.
  - **Recovery** if the CI lower bound > 0.
  - **Full recovery** if, in addition, masked − base is not significantly negative (the CI upper bound ≥ 0).
  - **No recovery** otherwise.
- **Selectivity:**
  - R_lost = fraction of the 436 lost answers that return;
  - R_gained = fraction of the 314 gained answers that disappear;
  - flips among the items base and ungated agree on.
  - "Selective" if R_lost ≥ 2 × R_gained. Otherwise the mask is a general pull toward base (weakening), not targeted repair.
- **Secondary:**
  - α362 under the same rules (same seed, second checkpoint);
  - DAPO held-out mean@8, eval-only, masked vs unmasked for both checkpoints (paired, same eval settings, 2 GPUs).

**(b) Online prevention: gate_se3_r768_a256_s42.**
- Config identical to e3_shared_r768_a256_s42 (shared r768, α256, lr 1e-4, 4 GPUs, 30 steps, eval every 10), plus
  SKYRL_MOE_LORA_GATE = superexperts3.npz.
- Comparator: the existing ungated e3_shared_r768_a256_s42 (same seed and config).
- After training: KL (wiki/code/in-domain, with the gate), and MMLU 5-shot with the gate, as in (a).
- **Success requires BOTH:**
  - MMLU: paired (b) − ungated α256, CI lower bound > 0;
  - DAPO: paired held-out mean@4 at step 30, (b) − ungated α256, point estimate ≥ −1.5 pts. One seed gives a CI of about
    ±2.5, so the point estimate is the rule; the CI is reported.
- Also reported: MMLU vs base, and the lost/gained counts as in (a).
- **If success:** the next training budget is an independent seed (s7) of BOTH ungated and SE3 r768 α256, before any α768
  work. **If failure:** reported, with no follow-up runs added.

No additional checkpoints, seeds or masks are added to (a) or (b) after results are seen.

## (a) replication on an independent seed: post-hoc SE3 mask on shared r768 α256 seed 7 (written 2026-12-03 ~23:45 UTC, user-approved; before any s7 result exists)
**Why.** (a) passed on seed 42 (masked − ungated MMLU +0.82 [+0.43, +1.20]; masked − base −0.05 [−0.27, +0.17]; DAPO
mean@8 −0.95 [−2.65, +0.75]). That is the main claim of the write-up, and it rests on one training run.

**Run.**
- e3_shared_r768_a256_s7: identical to e3_shared_r768_a256_s42 except seed 7 (shared r768, α256, lr 1e-4, 4 GPUs,
  30 steps, eval every 10, ckpt every 5, snapshots every 5).
- At step 30:
  - MMLU 5-shot with and without --gate superexperts3.npz (lmeval_gated.py, batch 4, the same settings as s42);
  - DAPO held-out mean@8, eval-only, unmasked vs masked (the same settings as the s42 eval-only jobs).

**Rules.**
- **Precondition.** The ungated s7 run must show forgetting: ungated − base MMLU CI upper bound < 0. If it does not, the
  seed is **uninformative** for recovery (there is nothing to recover). That is reported as such, not as a failure or a
  pass, and no further seeds are added.
- **Replication (primary).** Paired masked − ungated MMLU (n = 14,042) has a 95% CI lower bound > 0.
- **Full recovery.** Masked − base CI upper bound ≥ 0.
- **No DAPO cost.** Paired masked − unmasked DAPO mean@8 has a point estimate ≥ −1.5 pts (CI reported).
- **Also reported, with no rule attached.**
  - Selectivity counts, as in (a).
  - 2-seed pooled estimates: the mean of the per-seed deltas, with a bootstrap over questions within each seed.
  - KL is not run, to save time. It can be added later and is not part of any rule.

No other checkpoints, masks or seeds are added after results are seen.

## (b) replication on seed 7: online SE3 r768 α256 (written 2026-12-04 00:12 UTC; before any s7 result exists)
- Trigger: (b) met its pre-registered success rule on s42:
  - MMLU online − ungated +0.85 [+0.46, +1.23];
  - DAPO +1.25 [−1.30, +3.80].
  The (b) section, user-approved on 12-03, says success means the next budget is s7 of BOTH arms. Ungated s7 is already
  running for the (a) replication.
- Run: gate_se3_r768_a256_s7, identical to gate_se3_r768_a256_s42 except seed 7. After it: MMLU 5-shot with the gate,
  and KL (wiki/code/in-domain) with the gate.
- Comparator: e3_shared_r768_a256_s7 (ungated).
- Rules (same as (b)):
  - **Precondition:** the same as in the (a)-s7 section. If ungated s7 shows no MMLU forgetting, this seed is
    uninformative.
  - **Success:** paired MMLU, online − ungated s7, CI lower bound > 0, AND paired DAPO held-out mean@4 at step 30,
    point estimate ≥ −1.5.
  - 2-seed pooled estimates are reported with no rule attached.

## Sink-token test: is the SE3 effect carried by the first token? (written 2026-12-04 ~02:10 UTC, user-approved; before any result)
**Why.** Masking SE3 post hoc restores MMLU but is not selective: it undoes 84% of lost answers *and* 82% of gained
answers. Super experts produce the massive first-token activations that act as attention sinks (Su et al.,
2507.23279). If the adapter's SE3 update acts mainly through that sink token, gating SE3 only at position 0 should
recover MMLU, and should keep more of the adapter's other effects.

**Conditions.** Checkpoint e3_shared_r768_a256_s42, step 30. MMLU 5-shot, the same settings as the existing runs
(lmeval_gated.py, batch 4, 1 GPU). The gate is superexperts3.npz with `--gate_scope`:
- `pos0`: SE3 gated only at the first real token of each sequence; full adapter elsewhere.
- `posgt0`: SE3 gated at every token except the first; full adapter at the first token.
- Existing comparators: U = ungated (80.15); A = SE3 on all tokens, post hoc (80.96); base (81.01).
- Implementation: `offline_lora_diag.install_scope`, with CPU tests in scripts/test_token_scope.py (14 pass). lm-eval
  loglikelihood pads on the right and passes no mask, so position 0 is column 0. The hook refuses KV-cached decoding.

**Quantities** (paired bootstrap over the 14,042 questions):
- R(X) = (X − U) / (A − U), the share of A's MMLU recovery that condition X reaches.
- L_back(X) = how many of the 436 U-lost items X gets right (A: 367).
- G_kept(X) = how many of the 314 U-gained items X still gets right (A: 57).

**Rules.**
- **Sink-mediated:** R(pos0) ≥ 0.5 AND (pos0 − U) CI lower bound > 0.
- **More selective than whole-expert masking:** sink-mediated AND G_kept(pos0) − G_kept(A) > 0, with a bootstrap CI over
  the 314 gained items that excludes 0. If this holds, mask-free / mergeable versions (subspace projection) become the
  next candidate; that needs its own pre-registration.
- **Not sink-mediated:** R(pos0) < 0.5. If R(posgt0) ≥ 0.5, the non-sink tokens carry the effect. If both are < 0.5, the
  effect needs SE3 gated at all tokens (an interaction).
- **Secondary, no rule:** wiki/code/in-domain KL for pos0 and posgt0. DAPO accuracy is not measured, because token
  scopes are not implemented in the vLLM rollout path; this is a stated limitation.
- **Seed 7:** if the s7 precondition (ungated s7 forgets) passes, the same two conditions are run on
  e3_shared_r768_a256_s7 under the same rules. Its all-token comparator is r768a256se3post_s7.

No other scopes (e.g. the first k tokens, or delimiter tokens) are added after results are seen.

## Sink-Null projection: a mergeable version of the sink gate (written 2026-12-04 ~04:15 UTC, user-approved; before any Sink-Null result)
**Why.** The sink test (s42) found that gating SE3 at token 0 alone gives 86% of whole-expert masking's MMLU recovery
(R = 0.86 [0.59, 1.15]), while gating SE3 everywhere except token 0 gives nothing. A token-position gate cannot be
merged and cannot run in the vLLM math eval. Sink-Null applies the same protection by input *direction* instead of
position: for each super expert, the adapter's A factor is projected off the subspace that the expert's token-0 inputs
occupy. That is mergeable, and it runs in the existing merged-export DAPO eval.
**Question.** Does it keep the MMLU recovery and avoid the math cost that whole-expert masking had on s7 (−3.02)?

**Method (fixed now).**
- Experts: SE3 = (1,68), (2,92), (3,82), 0-based. For every other expert the adapter is unchanged.
- **Subspace fit, data-free.**
  - Base model, no adapter. Every token id in the tokenizer (`range(len(tokenizer))`) is fed as a one-token sequence.
    At position 0 a causal model's state depends only on the token id, so this enumerates every possible token-0
    input.
  - For each SE (L, e), record the inputs of the tokens the router sends to e (top-8):
    - fc1 input: the hidden state entering the experts [H];
    - fc2 input: the expert's intermediate act(gate)·up [I].
  - If fewer than 32 token ids route to e, use all token ids (logged).
  - U_k is the top-k right singular vectors of the uncentered input matrix (fp32), one per (SE, fc).
- **Projection.** For SE e only: ΔW_e' = s·B·A·(I − U_k U_kᵀ), separately for fc1 and fc2. This is applied to the
  LoRA input: (1) in the offline forwards (KL, lm-eval); (2) on the A slice of SE e in the merged export to vLLM
  (DAPO eval-only). It is export- and eval-only; training with it is refused.
- **Random control.** The same experts, fc's and k, but U is a random orthonormal basis (numpy seed 0).

**Diagnostics (no rule).**
- Singular-value spectra.
- How many token ids route to each SE.
- Energy captured by U_k for the fit set.
- Coverage: the captured energy fraction ‖U_kᵀx₀‖²/‖x₀‖² for the actual first token of the MMLU and DAPO prompts.

**Step 1: k screen (WikiText KL, s42, e3_shared_r768_a256_s42 step 30).**
- k ∈ {1, 4, 16}, offline_lora_diag kl with the same settings as the sink test.
- References: ungated wiki KL 0.0947; token-0 gate 0.0280.
- **Selection rule:** choose the smallest k whose wiki KL ≤ 0.0947 − 0.8·(0.0947 − 0.0280) = **0.0413**.
- If no k meets this, Sink-Null fails the screen. Then the chosen k is the one with the lowest wiki KL, all later
  steps still run and are reported, and the outcome is "Sink-Null does not reproduce the sink effect".
- The random control is not screened. It uses the chosen k.

**Step 2: evaluations with the chosen k (no other k is evaluated beyond KL).**
- DAPO held-out mean@8 eval-only (the same settings as evalonly_se3_*) for SN_k on s7 and s42, paired by problem
  against the existing unmasked and SE3-masked eval-only results of the same checkpoint.
- MMLU 5-shot (lmeval_gated, batch 4, the same as the sink test) on s42 for SN_k and RAND_k.
- KL (wiki/code/in-domain) for RAND_k, secondary.

**Rules.** Sink-Null "strictly beats whole-expert masking" iff all four hold:
1. **MMLU recovery (s42):** SN − U CI lower bound > 0 AND R(SN) = (SN − U)/(A − U) ≥ 0.5 (A = SE3 post hoc, 80.96;
   U = 80.15).
2. **Math cost bounded (s7):** SN − unmasked DAPO mean@8 point estimate ≥ −1.5.
3. **Better math than whole-expert masking (s7):** SN − SE3-masked DAPO mean@8 point estimate > 0 (CI reported).
4. **Specificity:** R(RAND) < 0.5.
- If all four pass, Sink-Null LoRA becomes the flagship method. Otherwise online SE3 gating stays the flagship and
  Sink-Null is reported as a mechanism probe.
- s42 DAPO, KL and coverage are reported with no rule.
- No other k, expert set, subspace fit or benchmark is added after results are seen. An online (training-time)
  Sink-Null run needs its own pre-registration.

## Automatic sink-expert detector + OLMoE transfer test (written 2026-12-04 ~05:00 UTC, user-approved; before any detector output or OLMoE Sink-Null result)
**Why.** Sink-Null on Qwen uses 3 experts taken from the Super Experts paper. A method has to find them itself and work
on another model. The other session's OLMoE-1B-7B-0125 (base, plain format) SFT runs at the locked recipe forget on
every seed: full_s{42,7,13} lose −2.03 / −3.21 / −1.75 MMLU option-likelihood (n = 14,042) while gaining about
+29 GSM8K EM.

**Detector (data-free; `sink_subspace.py --detect`).**
- Feed every token id to the base model as a one-token sequence. For every (layer, expert) record:
  - routed_frac: the share of ids routed to it at position 0;
  - amax: the median over those ids of max |expert output| (before the routing weight).
- **Rule:** sink experts = {routed_frac ≥ 0.5} ∩ {amax ≥ 0.1 × the largest amax in that set}.
- **Calibration check on Qwen** (CPU, 8,192 seeded-random ids allowed): it must return exactly SE3 =
  {(1,68), (2,92), (3,82)}.
  - If it does not, the rule (min_route and rel only) may be amended once, logged here, before the detector is run on
    OLMoE.
  - The OLMoE detection then uses all token ids.
- The projection is fit exactly as for Qwen, using **k = 1** fixed (the smallest k in the Qwen screen). Files written:
  - sinknull_k1.npz (SN);
  - random_k1.npz (RAND: the same experts, a random rank-1 basis, seed 0);
  - mask.npz (MASK: whole-expert masking of the detected experts).

**OLMoE evaluation.**
- For each seed in {42, 7, 13}, the saved results/sg_lora_gpu/stage1/full_s{seed}.adapter.pt is evaluated with SN,
  MASK and RAND.
- It uses the other pipeline's own evaluate_final (prompt format plain, the same item sets): MMLU option-likelihood
  (primary, n = 14,042), MMLU free-form, GSM8K EM (n = 919), ARC-C, and wiki/code KL.
- Each variant is paired by item against full_s{seed}.json and base_s0.json.
- Pooled = the mean of per-seed deltas, with an independent bootstrap over items per seed.

**Rules (transfer succeeds iff T1–T3 hold).**
- **T1, recovery:** pooled SN − full MMLU-optlik CI lower bound > 0 AND pooled recovered fraction
  (SN − full)/(base − full) ≥ 0.5.
- **T2, task kept:** pooled SN − full GSM8K EM point estimate ≥ −2.0.
- **T3, specificity:** pooled recovered fraction of RAND < 0.5.

**Reported with no rule:**
- SN − MASK on all metrics;
- per-seed numbers;
- the detector's top-30 table;
- overlap with the other session's activation set {(1,9), (1,18), (2,30), (4,27)} and Fisher set {(2,30)}.

**Edge case.** If the detector returns no experts on OLMoE, the outcome is "no sink experts; Sink-Null does not apply",
and nothing is evaluated. No other k, rule, adapter or benchmark is added after results are seen.

### Deviation: detector calibration failed; amended rule (2026-12-04 ~05:07 UTC, before any OLMoE detector run or OLMoE result)
- **Calibration result (Qwen, CPU, 8,192 seeded ids).** The pre-registered rule returned SE3 plus 6 experts in
  layer 46: (46,5), (46,44), (46,51), (46,74), (46,96), (46,126).
  - The amax ranking is (2,92) 717, **(46,96) 549**, (3,82) 423, (1,68) 320, (46,74) 266, …
  - The late-layer experts also produce massive token-0 outputs. That is consistent with the known late-layer massive
    activations, which undo the sink before unembedding.
  - **The calibration check FAILED.**
- **Why the permitted amendment cannot fix it.** min_route and rel cannot separate (46,96) from SE3: it is routed
  for 99.95% of ids and is larger than (3,82) and (1,68).
- **Amendment, which goes beyond the pre-registered scope, so it is flagged.** Add the Super Experts paper's own
  layer cutoff: candidates must have L < 0.75 · n_layers (`--max_layer_frac 0.75`). It is taken from the source
  paper, not tuned here.
  - On the Qwen top-30 table it returns exactly SE3.
  - **Fragility:** the next candidate, (3,107), sits at amax 68.1 = 9.5% of the max, just under rel = 0.1.
- OLMoE detection uses the amended rule, with all token ids. Everything else is unchanged.

## OLMoE training-time arm with the detected sink experts (written 2026-12-04 ~05:30 UTC, user-approved; before any result of this arm)
**Why.** On Qwen the method is training-time gating. Post-hoc masking and Sink-Null both cost s7 math (−3.0 / −2.6),
while online gating cost none. This arm tests the method itself, with automatic detection, on a second model where
forgetting is reliable.

**Run.** For each seed in {42, 7, 13}, `olmoe_sinknull_eval.py --variant online`.
- It trains a new adapter exactly like stage 1's "full" arm (train_sft_adapter: locked lr 2e-3, 1 epoch, rank 8, α 16,
  shared, 2,048 GSM8K train rows with the same seed, bs 16), but with phi = 0 on the detector's 6 experts
  (results/gates/sinknull_detect_olmoe/mask.npz).
- It evaluates with evaluate_final under the same gate.
- It runs before the OLMoE post-hoc jobs, on GPUs 0,1,2, after the Qwen Sink-Null pipeline ends.

**Comparators (paired by item).**
- full_s{seed} (ungated), base_s0;
- reported with no rule: the other session's preventive arms when available (activation, sg_hard, random,
  lr_quarter, lr_half).

**Rules (pooled over 3 seeds, mean of per-seed deltas, independent bootstrap per seed):**
- **O1, prevention:** online − full MMLU-optlik CI lower bound > 0 AND recovered fraction (online − full)/(base − full)
  ≥ 0.5.
- **O2, task kept:** online − full GSM8K EM point estimate ≥ −2.0.
- **Mechanism, no rule:** the sink-capture diagnostic (top-1 share and sink alignment of fc2 ΔW in the detected
  experts' layers), online vs full.

No other gate, seed or recipe is added after results are seen.

## Token-0 adapter blocking: expert-free sink protection (written 2026-12-04 ~08:37 UTC, user-approved; before any result)
**Why.** Gating experts needs a detector and is MoE-specific. Blocking the adapter at the first token, for all experts,
needs neither. The question is whether the token-0 effect needs SE3 specifically, or whether blocking every expert at
token 0 does the same. If it does, the training-time method can be expert-free. On OLMoE, a token-0 effect is the
precondition for testing it there at all.

These replace the queued OLMoE post-hoc Sink-Null / mask / random jobs (T1–T3). Those are **cancelled before any
result** (sn_s42 was stopped mid-run, user-approved). T1–T3 are reported as "not run".

**Test 2 (Qwen, post hoc).**
- Checkpoint e3_shared_r768_a256_s42 step 30, MMLU 5-shot, same settings as the sink test.
- Gate φ = 0 for **all 6,144 experts** with `--gate_scope pos0` ("ALL0"): the adapter is off at token 0 everywhere and
  fully on elsewhere.
- Compare with U (80.15), A (SE3 all tokens, 80.96) and SE3-pos0 (80.85, R = 0.86).
- **Rules:**
  - B ≈ A, so build the expert-free version: R(ALL0) ≥ 0.5 AND the paired ALL0 − SE3pos0 CI includes 0.
  - B better: ALL0 − SE3pos0 CI lower bound > 0. Build the expert-free version.
  - B worse: R(ALL0) < 0.5 or ALL0 − SE3pos0 CI upper bound < 0. Build the SE3-at-token-0 version.
- Secondary, no rule: lost/gained answer counts.

**Test 1 (OLMoE, post hoc).**
- The saved stage-1 full_s{42,7,13} adapters, with all-expert φ = 0 at token 0 (same scope logic, HF forward).
- Evaluate MMLU option-likelihood (n = 14,042; primary), ARC-C option-likelihood, and wiki/code KL. These are all
  full-sequence evaluations; GSM8K and free-form MMLU need cached generation and are not run.
- Pooled over 3 seeds against full_s{seed}.
- **Rules:**
  - **Token-0-mediated:** pooled ALL0 − full CI lower bound > 0 AND recovered fraction ≥ 0.5. Then a training-time
    token-0 arm on OLMoE is worth building.
  - **Not token-0-mediated:** recovered fraction < 0.25. Then no OLMoE training-time token-0 arm.
  - Anything in between is reported as partial, and the user decides.

No other scopes, expert sets or benchmarks are added after results are seen.
- **Update (2026-12-04 ~08:50 UTC):** both pre-tests were **cancelled by the user before any result** ("skip the
  pre-tests and just test the training-time gating"). The Qwen ALL0 MMLU run was stopped at load; the OLMoE ALL0
  variant passed its CPU smoke test only. Next: training-time token-0 gating of SE3 on Qwen, with its own
  pre-registration.

## Training-time Sink-Null on Qwen r768 (written 2026-12-04 ~09:15 UTC, user-approved; before any result of this arm)
**Why.** Post-hoc Sink-Null k=1 recovered s42 MMLU (81.16 vs ungated 80.15, random rank-1 79.98) but failed its math
rules on s7 (DAPO −2.62), so by the rule above it became a mechanism probe and was never trained. For SE3 the same
post-hoc math cost vanished under training (s7: post-hoc −3.02, online +0.65), so the post-hoc math rule is biased
against the method. This pre-registers the training-time version the rule above requires.

**Runs.** `gate_sinknull_r768_a256_s{42,7}`, identical to `gate_se3_r768_a256_s{42,7}` (shared r768, α256,
lr 1e-4, 4 GPUs, 30 steps, same data and seeds) except:
- `SKYRL_MOE_LORA_GATE=results/gates/sinknull/sinknull_k1.npz` (φ = 1 everywhere, and the same per-expert rank-1
  input projections on fc1 and fc2 of L1E68, L2E92 and L3E82 as the post-hoc arm), and
- `SKYRL_MOE_LORA_PROJ_TRAIN=1`: the trainer forward feeds those experts' rows to the shared adapter as x − (xU)Uᵀ, so
  they train with A(I − UUᵀ). vLLM export applies the same projection (SkyRL `patch_moe_lora_gate.py`; CPU tests check
  outputs and gradients equal the A(I − UUᵀ) reference).
- s42 is the primary seed (the only forgetting seed). s7 (no forgetting: 81.07 vs base 81.01) measures task cost only.

**Metrics** (same pipelines as every r768 arm). MMLU 5-shot full (`lmeval_gated.py`, step-30 snapshot with the same npz),
DAPO held-out mean@4 at step 30 (in-run), and a step-30 eval-only DAPO mean@8 (same npz) for the comparison with
post-hoc arms. Wiki/code KL is a diagnostic only.

**Rules** (paired, same seed):
1. **Prevention (s42):** online SN − ungated MMLU CI lower bound > 0, AND R = (SN − U)/(base − U) ≥ 0.5.
2. **Task kept (s42 and s7):** online SN − ungated DAPO mean@4 at step 30, point estimate ≥ −1.5 on each seed.
3. **Training-time vs post-hoc (s7 and s42, reported):** online SN − post-hoc SN, DAPO mean@8, CI reported. No threshold.
4. **Vs online SE3 (reported):** MMLU and DAPO differences with CIs. No threshold.
- If 1 and 2 pass, training-time Sink-Null is reported as matching online SE3's retention while constraining only a
  rank-1 input subspace of 3 experts. Otherwise it is reported as it comes out.
- **Limitation, stated up front:** one forgetting seed, and Qwen has no smaller-step *training* family (only the
  post-hoc shrink curve on node B). No other k, expert set or benchmark is added after results are seen.

## Training-time token-0 gating of SE3 (written 2026-12-04 ~09:29 UTC, user-requested; before any run)
**Why.**
- Post hoc, gating SE3 at token 0 alone gives 86% of the MMLU recovery (sink test).
- Gating SE3 at all tokens during training prevents forgetting at no measurable math cost, but it removes SE3's
  adapter capacity everywhere.
- Gating SE3 only at token 0 *during training* protects the sink while leaving SE3 trainable at every other position.

**Implementation:** SkyRL `patch_moe_lora_token0.py`, `SKYRL_MOE_LORA_TOKEN0_GATE=superexperts3.npz`.
- **Trainer.** An exact correction after each gated MoE layer removes SE3's LoRA contribution at each sequence's first
  token. The LoRA gradient from those rows cancels. CPU tests pass: 8 own, 26 for the gate patch.
- **vLLM (rollouts and DAPO evals) cannot scope by position.** The merged export gates SE3 at **all** tokens, so
  rollouts and DAPO evals see an approximation of the trained model. This is acknowledged.
  - Post hoc, gating SE3 at positions > 0 moved MMLU by −0.05 and wiki KL 0.0947 → 0.0908, but in-domain KL
    0.079 → 0.052.

**Runs.** token0_se3_r768_a256_s{42,7} (scripts/experiments_token0.json). The config is identical to
gate_se3_r768_a256_s{42,7} (all-token SE3) and e3_shared_r768_a256_s{42,7} (ungated) except for the gate. Preceded
by a 3-step smoke run.

**Measurements (step 30).**
- **Primary:** MMLU 5-shot, n = 14,042, via lmeval_gated `--gate superexperts3.npz --gate_scope pos0`, which is the
  exact trained model.
- **Secondary:**
  - MMLU with the all-token gate (the model vLLM saw);
  - DAPO held-out mean@4 at step 30 (training-time eval, under the vLLM approximation);
  - wiki/code/in-domain KL with `--gate_scope pos0`;
  - sink alignment of fc2 ΔW in layers 1–3.

**Rules.**
- **R1, prevention (s42, the seed that forgets):** token0 − ungated MMLU CI lower bound > 0.
- **R2, math kept:** token0 − ungated DAPO@30 point estimate ≥ −1.5 on each seed.
- **R3, capacity (the hypothesis that it beats all-token gating):** pooled 2-seed token0 − all-token DAPO@30 point
  estimate > 0 (CI reported), AND token0 − all-token MMLU (s42) CI upper bound ≥ 0.
- **Success:** R1 ∧ R2 ∧ R3. If R1 ∧ R2 hold but R3 fails, token-0 gating is "as good as, not better than" all-token
  gating.
- **Reported, no rule:** s7 MMLU (s7 did not forget); the pooled estimates; sink alignment (predicted at chance).

No other scopes, expert sets, seeds or benchmarks are added after results are seen.
- **Amendment (2026-12-04 ~09:40 UTC, before any run; raised by session lora-research-b9).**
  - **Smoke gate on off-policy-ness.** The 3-step smoke must show minibatch_rollout_logprobs_abs_diff_mean
    ≤ 0.03. The reference is ≈ 0.02 for ungated and SE3 runs; b9's Sink-Null smoke gave 0.021. If it is higher,
    the 30-step run is cancelled and token-0 gating is reported as a mechanism result only.
  - **Interpretation of DAPO numbers.** Rollouts and the in-run DAPO eval come from the vLLM policy, which has SE3
    gated at all tokens, not the token-0 policy. R2 is therefore re-stated as "math under the all-token-gated
    inference of a token-0-trained adapter ≥ −1.5". R3 can no longer test the capacity hypothesis at inference, so it
    is kept as a comparison of training procedures under identical inference gating, and labelled as such.
  - MMLU with `--gate_scope pos0` (exact) remains the primary measure.
  - The queue (b9's Qwen block, GPUs 1–4) currently holds s42 only. s7 is requested for R2/R3 and is otherwise
    reported as missing.
- **Clarification (2026-12-04 ~09:50 UTC, before the smoke result):** the smoke gate uses the **mean over the 3 smoke
  steps** of minibatch_rollout_logprobs_abs_diff_mean, which must be ≤ 0.03. For reference, b9's Sink-Null smoke had
  0.022 / 0.031 / 0.027, mean 0.027.

### Addendum: overnight additions to the training-time Sink-Null study (written 2026-12-04 ~10:00 UTC, before any result)

The user asked to run the informative arms rather than hold them behind thresholds. These runs are added and labelled as
listed; nothing here changes the primary s42 rules above.

- **Qwen seed 13** (`e3_shared_r768_a256_s13` ungated, `gate_sinknull_r768_a256_s13` online Sink-Null). Seed 13 counts
  as a forgetting seed only if ungated MMLU < base (81.01) with a paired CI below 0. If it forgets, the online-SN vs ungated
  MMLU difference on s13 is reported in the same form as s42 (confirmatory replication). If it does not forget, s13 measures
  task cost only, like s7. Post-hoc SN and post-hoc SE3 on the s13 ungated adapter are also evaluated.
- **Qwen smaller-step family** (`e3_shared_r768_a128_s{42,13}`, alpha 128 = half step size, otherwise identical). This is
  the matched-task comparator: online SN is compared to alpha=128 on (DAPO step-30, MMLU) per seed. Exploratory: there is
  one point per seed, not a curve.
- **Implementation check (done):** a 3-step smoke shows the projection active at all 6 sites on both EP ranks, export
  projecting the same slices, and rollout/trainer logprob diff 0.022-0.031 (ungated reference ≈ 0.02).
- **DeepSeek stage 1** runs at stage0_a512 (alpha 512, lr 1e-4, 40 steps: GSM8K 26.2 → 42.4, MMLU-screen −0.99) as
  `scripts/launch_dsv2_grpo.sh stage1lean`, with full MMLU. This deviates from the stage-0 lock rule (ΔMMLU ≤ −1.5). The
  rule's follow-up (`stage0_a512_lr3e-4`) still runs and is reported. Order: seed-major over {ungated, sinknull_fc2,
  online_L3E54, sinknull_dual}, then alpha/2 and lr/2 for 3 seeds, then the random-direction and L3E0 controls, then post-hoc.
  Per seed, a DeepSeek seed counts as forgetting if ungated full MMLU is below base with a paired CI below 0. Only those
  seeds enter the Sink-Null retention claim; all seeds enter the task-cost table. `sinknull_dual` is reported with the
  caveat that its gate/up-side projection does not cancel exactly through SwiGLU (u2 is 81% in channel 831).
- (10:02 UTC) The stage-0 follow-up at lr 3e-4 diverged: reward fell from 0.41 to 0, grad norm reached 7.7 at step 20, and the final run had GSM8K 2.2% with 40.9% format. That rules out the rule's own escalation path, so stage 1 at alpha 512, lr 1e-4 is the only usable forgetting regime at this budget.
- (11:25 UTC) **DeepSeek late collapse.** At step 40 on s42, ungated collapsed (train reward 0.40 at step 25 → 0.01; GSM8K 11.1%, format 10.8%) and the online L3E54 gate collapsed (GSM8K 29.2%, format 52%, WikiKL 1.32). Sink-Null fc2 dipped at step 25 and recovered (GSM8K 43.5%, format 92%, MMLU-full 56.94 vs base 58.14). Stage-0, with the same seed and config, did not collapse, so collapse is stochastic here. Step-40-only comparisons therefore confound collapse with forgetting. Stage 1 restarts as `s1c_*`, with checkpoint evals (GSM8K + MMLU-screen + saved adapter) at steps 10/20/30 and full MMLU at 40. Analysis:
  1. **Collapse incidence per arm** across seeds. A run counts as collapsed if its final GSM8K format rate is < 80%. This is reported for all arms, including the three s1_ s42 runs.
  2. **Retention at matched step** on the last checkpoint before either paired run collapses, via paired deltas vs ungated (MMLU-screen, GSM8K).
  3. **Step-40 full-MMLU deltas**, only for pairs where neither run collapsed.

  Whether Sink-Null reduces collapse is exploratory: there are ≤ 4 runs per arm, and the random-direction fc2 control is the comparator for a generic-regularization explanation.
- (12:40 UTC, correction after seeing s1c s42) The "format < 80%" collapse criterion was wrong. s1c_ungated_s42 scored 42–46% GSM8K at 0–6% format: ungated drops the `#### n` marker while staying accurate (format drift, which the extractor tolerates). New criterion: a run has collapsed at a step if its GSM8K accuracy at that step is below base (26.2%). Format rate is reported separately as format drift. Under this rule, the s1_ s42 runs: ungated collapsed (11.1%); L3E54 (29.2%) and Sink-Null fc2 did not. The earlier note's "Sink-Null recovered while ungated collapsed" stands for s1_, but the s1c_ s42 pair (both healthy) shows no Sink-Null retention gain at step 40: full-MMLU −0.44 [−0.93, +0.04] vs ungated, GSM8K −4.93 [−7.88, −2.12].
- (14:26 UTC) **RESULT: Qwen training-time Sink-Null, s42.** MMLU 81.01 vs ungated 80.15: +0.86 [+0.50, +1.25], R = 0.99 (base 81.01). DAPO@30 44.40 vs 45.55: −1.15 [−3.80, +1.45]. Pre-registered rule 1 (CI lower bound > 0 and R ≥ 0.5) PASSES. Rule 2 (DAPO ≥ −1.5) PASSES on the point estimate, but the CI is wide (±2.6). Online-SN and post-hoc SN (+1.01) and online SE3 (+0.85) agree within CI. The difference is that online SN is mergeable and keeps all 128 experts trainable, unlike SE3 whole-expert gating. Rollout/trainer logprob diff stayed normal (mean 0.015, max 0.028).
- **DeepSeek (s1c, step 40, full MMLU vs ungated):**
  - s42: Sink-Null fc2 −0.44 [−0.92, +0.04] (no gain), GSM8K −4.93.
  - s7: Sink-Null fc2 +0.76 [+0.24, +1.27], R = 1.05, GSM8K +5.46 [+2.43, +8.34].
  - Online L3E54 gate s42: MMLU −6.75 [−7.58, −5.90], a large harm.
  - s13 pending.
- (15:00 UTC) The online L3E54 gate on s7 does not harm: MMLU +0.51 [+0.01, +1.03] vs ungated, GSM8K −0.38. So the large s42 harm (both s1_ and s1c_ runs) is seed-specific, not a general effect of L3E54 gating.
- (16:10 UTC) **DeepSeek s13:** ungated forgets strongly at step 40 (MMLU-full −4.72 [−5.46, −3.91] vs base). Its GSM8K also falls from 45.2 at step 30 to 30.3 at step 40. Sink-Null fc2 vs ungated at step 40: MMLU +3.88 [+3.20, +4.55], R = 0.82; GSM8K +16.68 [+13.57, +19.41]. At matched pre-degradation steps (10/20/30) there is no MMLU-screen difference (step 30: −0.32 [−1.30, +0.67]).
  - Interpretation, exploratory: on DeepSeek, Sink-Null's benefit appears when ungated training degrades late (s13 large, s7 small, s42 none), i.e. it acts as a stabilizer of late training rather than reducing early drift.
  - The random-direction fc2 control on s13 decides whether this is specific to the sink direction (s7: random +0.41 vs sink +0.76; s42: random worse than sink).
- (17:02 UTC) **DeepSeek random-direction control, all 3 seeds.** Sink minus random-direction fc2, paired, step 40:
  - s42: GSM8K +11.37 [+8.34, +14.40], MMLU +0.74 [+0.30, +1.20]
  - s7: GSM8K +4.47 [+1.59, +7.43], MMLU +0.35 [−0.09, +0.78]
  - s13: GSM8K +3.56 [+0.53, +6.44], MMLU −0.06 [−0.53, +0.46]

  Honest reading: on DeepSeek, much of the retention benefit vs ungated (notably s13) is generic. A random rank-1 fc2 projection also stabilizes late training (s13 random vs ungated: MMLU +3.94). The sink direction is consistently better on task accuracy (3/3 seeds) and on retention on 1/3 seeds. DeepSeek therefore supports "online Sink-Null is safe and helps task accuracy vs a matched random projection". It does not support "the sink direction specifically prevents forgetting". Qwen is where the sink-specific retention claim lives: there the random rank-1 projection gives −0.16 post-hoc.
- (17:26 UTC) **RESULT: Qwen training-time Sink-Null replicates on s13.** s13 is a forgetting seed: ungated MMLU −0.85 [−1.27, −0.46] vs base.
  - Online SN vs ungated: MMLU +0.71 [+0.33, +1.12], R = 0.83; DAPO@30 +5.20 [+2.90, +7.50].
  - Post-hoc SN on the s13 ungated adapter: +0.78 [+0.38, +1.17], R = 0.91.
  - Across both forgetting seeds, online SN recovers 83–99% of the MMLU loss with DAPO change −1.15 (n.s.) and +5.20. Both pre-registered rules pass on both seeds.

### Addendum: training-time random control and same-seed rerun on Qwen (written 2026-12-04 ~20:00 UTC, before any result of these runs)
**Why.** Qwen's sink-specificity evidence is post-hoc only (random rank-1 R = −0.20). On DeepSeek a *training-time*
random rank-1 projection gave the same MMLU as Sink-Null (s13: +3.94 vs +3.88), i.e. a perturbed trajectory can look
protective. All CIs so far are over eval items from one run per arm, so run-to-run variance at a fixed seed is unmeasured.
Runs (`scripts/queue_extra_20261204.sh`; specs in `scripts/experiments_qwen_overnight.json`):
- `gate_sinkrand_r768_a256_s{42,13}`: identical to `gate_sinknull_r768_a256_s{42,13}` except the gate file is
  `results/gates/sinknull/random_k1.npz` (same 3 experts, same fc1/fc2 sites, seeded random unit directions). MMLU is
  evaluated under the same projection (tags `r768a256rand1online_s{42,13}`).
- `e3_shared_r768_a256_s42_rep`: rerun of ungated s42 with the same spec (tag `r768a256_s42rep`).

Readings (MMLU 5-shot, n = 14,042, paired bootstrap as before; U = ungated same seed, R = (X − U)/(base − U)):
1. **Sink-specific (per seed, s42 and s13):** online SN − online random, CI lower bound > 0, AND R(random) < 0.5. Holds
   on both seeds → the Qwen retention claim is sink-specific under training. R(random) ≥ 0.5 on either seed → reported
   as generic rank-1 regularization on that seed, as on DeepSeek.
2. **Run-to-run noise (s42):** rerun − original ungated MMLU and DAPO@30, with CIs. If the rerun does not forget (rerun −
   base CI includes 0), s42's forgetting is not reproducible at a fixed seed: seed-paired deltas are then reported as
   single-run draws and the claim is restated as "sink-blocked runs stay at base, ungated runs vary".
3. DAPO@30 of the random arm vs online SN is reported with CIs, no threshold.
- Nothing else (k, expert set, benchmark) is added after results are seen.
- (20:13 UTC) **Matched-step comparator, Qwen s42 (unfavourable).** alpha 128 (half step) gives MMLU 81.36, +1.21 [+0.83, +1.61] vs ungated (above base 81.01), and DAPO 43.55.
  - Paired online-SN minus alpha128: MMLU −0.35 [−0.68, +0.01], DAPO +0.85 [−1.35, +3.10].
  - On s42 a smaller step retains at least as well as online Sink-Null at statistically indistinguishable task accuracy, so the "beats lowering the step at matched task" headline is NOT supported on s42.
  - s13: online-SN minus alpha128 DAPO +2.20 [−0.05, +4.50]; alpha128 s13 MMLU pending.
  - Exploratory: one alpha point per seed, not a curve.
- (21:16 UTC) **Matched-step comparator, Qwen, both forgetting seeds.**
  - alpha 128 MMLU: s42 81.36, s13 81.48. Both are above base 81.01, i.e. half-step RL does not forget at all.
  - Paired online-SN minus alpha128:
    - s42: MMLU −0.35 [−0.68, +0.01], DAPO +0.85 [−1.35, +3.10]
    - s13: MMLU −0.61 [−0.93, −0.28], DAPO +2.20 [−0.15, +4.60]
  - **Conclusion:** online Sink-Null does NOT beat lowering the step size on retention. The half step retains more on both seeds (significantly on s13). Sink-Null keeps somewhat more task accuracy (both CIs touch 0). That is a trade-off point, not dominance.
  - The pre-registered headline criterion ("beats lower LR / smaller adapter at matched task accuracy") is NOT met on Qwen.
  - What survives:
    - Sink-Null is a targeted, mechanistically specific fix. A random rank-1 projection gives nothing on Qwen.
    - It removes the super-expert-mediated part of RL forgetting without reducing the step.
    - It costs no task accuracy vs ungated on 3/3 seeds.
  - A one-point-per-seed comparison cannot place Sink-Null on the step-size trade-off curve. That needs alpha ∈ {64, 128, 192} or SN combined with alpha 128.
- (21:18 UTC, written before any alpha-192 result) **Task-matched step-size point: alpha 192, s42 and s13** (`e3_shared_r768_a192_s{42,13}`, otherwise identical).
  - Rule: compare MMLU of online SN against the step-size curve {alpha 128, 192, 256} interpolated linearly in DAPO@30 at SN's DAPO, per seed.
  - SN beats the step-size baseline on a seed only if its MMLU exceeds the interpolated value by more than the paired SN-vs-nearest-alpha CI half-width.
  - Reported per seed. This is a 3-point curve, so the result is labelled exploratory.
- (22:05 UTC) Qwen online Sink-Null s7 MMLU: 80.94 vs ungated 81.07, −0.13 [−0.51, +0.24] (s7 does not forget; task-cost seed). Rule 2 (DAPO ≥ −1.5) passes on s7 (+0.55).

### Addendum: step-size curve for Sink-Null vs ungated (written 2026-12-04 ~22:45 UTC, before any result of these runs)
**Why.** Ungated α128 keeps MMLU at or above base on both forgetting seeds (+0.35, +0.47) with DAPO@30 equal to α256
(44.1 vs 44.0), so a single-point comparison of Sink-Null at α256 is against an over-stepped baseline. The sink-capture
share is ~40% at every α by step 5; the absolute sink write scales with α and tracks MMLU loss
(`results/offline_diag/sink_dose_response.md`). The claim under test: Sink-Null makes retention insensitive to step size.
Runs: `gate_sinknull_r768_a{128,362}_s{42,13}`, `e3_shared_r768_a362_s13` (MMLU tags `r768a{128,362}sn1online_s*`,
`r768a362_s13`), alongside the queued ungated α192 s{42,13}.
1. **Flat retention:** at α128, α256 and α362, Sink-Null MMLU − base has a CI upper bound ≥ 0 on every seed (no
   significant loss), while ungated α362 s13 forgets (CI below 0). Ungated α362 s13 not forgetting → reported, and the
   α362 comparison on that seed measures task cost only.
2. **No cost at the tuned step:** Sink-Null α128 − ungated α128 DAPO@30 point estimate ≥ −1.5 on each seed; MMLU
   difference reported with CI.
3. **Over-stepped side:** Sink-Null α362 − ungated α362, MMLU and DAPO@30 with CIs, per seed; no threshold.
4. **Curve:** DAPO at steps 10/20/30 and MMLU are plotted for every (arm, α) cell. "Sink-Null dominates the best-tuned
   ungated setting" is claimed only if some Sink-Null cell has DAPO@10 and DAPO@30 above ungated α128's (pooled over
   seeds) with MMLU not significantly below it; otherwise the result is reported as a robustness claim (rule 1) or as
   it comes out.
- Nothing else (α values, seeds, benchmarks) is added after results are seen.
- (23:18 UTC) Token-0 SE3 online s7 MMLU: 81.09 vs ungated 81.07, +0.02 [−0.32, +0.39]; DAPO +0.70. s7 does not forget; task-cost only.
- (23:39 UTC) DeepSeek online_L3E0 s42 (non-sink gate control): MMLU +0.63 [+0.19, +1.08] vs ungated, GSM8K −1.36 (n.s.); L3E54 − L3E0 MMLU −7.38. Random-expert gate harmless; sink-expert gate harmful on s42.
