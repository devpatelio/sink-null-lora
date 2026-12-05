# MoE-LoRA research: the whole story so far (written 2026-12-03 ~01:50 UTC)

This document is self-contained. It explains what we set out to do, the concepts you need, every experiment in order
(what we ran, what we found, why it mattered), where we are now, and what is still open. The detailed numbers live in
`RESULTS.md`, the overnight log in `docs/OVERNIGHT_2026-12-02.md`, and the pre-registrations in `docs/superpowers/specs/`.

---

## 0. TL;DR

1. **Question.** We fine-tune a Mixture-of-Experts LLM (Qwen3-30B-A3B-Base) with LoRA on the experts only, using RL
   (GRPO on DAPO math). How should the LoRA be laid out across the 128 experts per layer? The options: one adapter
   **shared** by all experts, a separate adapter **per expert**, or something in between.
2. **The early "layout" differences were mostly step size.** Under Adam, the size of a LoRA update scales like **α/√r**.
   When α/√r is matched, every layout ties on math accuracy (44–46%), including a shared adapter with 16× fewer
   parameters.
3. **But the layouts do not tie on drift.** At equal accuracy, the shared adapter changes the model's behaviour on
   unrelated text (WikiText, code) **2.8× to 10× more** than per-expert. This became the real problem.
4. **The drift is concentrated.** In every layer, about **2 of 128 experts** (1.6%) carry roughly 80% of the off-domain
   drift. We find them with a Fisher-information sensitivity score. The 3 published "super experts" of this model
   are the #1 hub in their layers.
5. **The method.** Turn the shared adapter off on just those ~2 experts per layer during training (a φ=0 gate).
   - Online, over 2 seeds, off-domain drift falls **5×**: wiki KL 0.0268 → 0.0052, **below** per-expert's 0.0117
     (2-seed).
   - Accuracy costs only 0.7 pts (44.3 → 43.6).
   - It is not just "learning less": an ungated adapter at the same drift gets only 37.9%.
6. **The hubs can be found before training.** A step-5 checkpoint, or even the frozen base model with a random probe
   (zero-shot), recovers mostly the same experts, from WikiText alone.
7. **Latest (2026-12-03 morning, Ch.14):**
   - The pre-registered non-oracle test (step-5 mask, α125) **did not match** per-expert: 43.8% vs the 44.6% bar,
     though at half the drift. It is a point on the trade-off curve.
   - Per-expert (P) is still the most accurate method: **45.8%** over 2 seeds, wiki KL 0.0117.
   - The **zero-shot** mask (exploratory) did clear the bar: **44.9%** at **0.53×** P's drift on both WikiText and
     held-out code. Promising, but not pre-registered; it needs a confirmation run before it is a claim.
   - Still running: a "super experts only" control, then downstream benchmarks (MMLU / ARC / HellaSwag).
8. **Biggest open risk.** Lower KL may not mean less real forgetting. Our code-RL stress test (Stage C) produced **no**
   forgetting in any arm, and the literature says KL and forgetting correlate only moderately. The downstream evals are
   the first direct check.

---

## 1. The question and why it matters

LoRA fine-tuning freezes the base weights W and learns a low-rank update ΔW = (α/r)·B·A, where B is d_out×r, A is
r×d_in, and r is the rank. MoE models replace each MLP with E experts (here **E = 128 per layer, 48 layers, top-8
routing**: each token goes through 8 of the 128 experts, so about 3B of the 30B parameters are active).

With LoRA on the experts there is a design choice:
- **Shared:** one (B, A) pair used by every expert in a layer (ΔW_e = ΔW for all e). Cheap: r48 shared = 14.75M params.
- **Per-expert:** each expert has its own (B_e, A_e). Expensive. "Normalized" per-expert divides the rank by top-k, so
  r48 becomes 6 per expert, about 236M params.
- **Shared-outer:** the outer factors are shared and the inner ones are per-expert (a middle ground, about 230M at r16).

SkyRL PR #1884 had a chart suggesting shared > per-expert > shared-outer at equal parameter count. The original goal was
budget-aware, dynamic allocation: shared vs per-expert, or grouping experts. Along the way the question sharpened into:
**what does sharing cost, and can we get its efficiency without its cost?**

## 2. Concepts you need

| concept | what it is here |
|---|---|
| **GRPO** | The RL algorithm. Sample 16 answers per prompt, reward 1 if correct, and score each answer by its advantage relative to the group (r − mean)/std. On-policy. |
| **DAPO-Math-17k** | The training set (math word problems with checkable answers). We evaluate on **500 held-out DAPO problems** (the main metric) and AIME-2024 (30 problems, too small to rank arms). |
| **mean@4 / mean@8** | Accuracy averaged over 4 (or 8) sampled answers per problem. With 500 problems, run-to-run noise is about ±2 pts, and two seeds of the same config have differed by up to 5 pts. |
| **α, r, α/√r** | LoRA scale and rank. Under Adam, B starts at 0 and each coordinate moves at about the same rate, so the update size is ‖ΔW‖ ∝ (α/√r). We verified this on snapshots to <0.3%. **α/√r is the effective step size.** |
| **U-90** | Our main shared arm: shared r48, α90 (α/√r ≈ 13). Ungated. "U-32" is the same at α32. |
| **P** | Our main per-expert arm: per-expert normalized r48 → 6/expert, α32 (α/√r ≈ 13). |
| **KL drift** | Teacher-forced per-token KL(adapted ‖ base) on fixed text: WikiText-103, Python code (codeparrot) and base-model math responses (in-domain). It measures how much the model's predictions changed where it was *not* trained. Off/in ratio = off-domain KL / in-domain KL (lower means more targeted). |
| **Gate φ_e** | A per-expert multiplier on the shared adapter: ΔW_e = φ_e·(α/r)·B·A. φ_e = 0 turns the adapter off for expert e. The gate is applied identically in training and in the weights sent to vLLM for rollouts. We checked this through the training-vs-rollout logprob gap, about 0.014 for both gated and ungated. |
| **Load** | How often the router sends tokens to an expert (measured during math training, steps 1–5). |
| **Fisher cost** | For each expert e: the expected squared gradient of log p(text) with respect to φ_e at φ = 0, with y sampled from the model. Second-order, KL ≈ ½·Σ F_e φ_e², so F_e is roughly "how much drift turning on the adapter at expert e would cause on that text". |
| **Oracle vs non-oracle mask** | Oracle: Fisher computed from the *finished* trained adapter (it uses information from training). Non-oracle: from a step-5 checkpoint (`s5`) or from the frozen base model with a random probe adapter (`rand`, zero-shot). |
| **costx2** | The mask that drops the top-2 Fisher experts per layer (126/128 kept). `costx4`: top-4. |
| **Pre-registration** | Before each experiment we wrote the decision rule (what result means what) into a spec file, so we cannot move the goalposts after seeing data. Exploratory results are labelled as such. |
| **Paired bootstrap** | Arms are compared per problem (same 500 problems), and the confidence interval is resampled over problems. Much tighter than comparing averages. |

## 3. The experiments, in order

### Ch.1 GSM8K pilot on OLMoE-1B-7B (stopped)
- **Did:** 3 layouts × 3 learning rates of GRPO on GSM8K.
- **Found:** every arm saturates at 75–77% within 20 steps, with gaps of about 1 pt, which is noise.
- **So what:** GSM8K is too easy to separate layouts. We switched to DAPO math on Qwen3-30B-A3B.

### Ch.2 DAPO layout comparison at equal params, α = 32 (2026-11-26/27)
- **Did:** shared r768, per-expert r48→6 and shared-outer r16, all about 236M params, 60 steps, 2 seeds.
- **Found:** per-expert 52.3 > outer 49.8 > shared 45.5. That is the *opposite* of the #1884 chart. With α/r = 1
  everywhere, shared at α768 overshot (34.1%, short answers, high entropy).
- **So what:** the gaps tracked how strongly each arm's scale amplified the update, not the layout. This was the first
  hint that step size, not structure, was driving things.

### Ch.3 The α/√r discovery (2026-12-01)
- **Did:** measured ‖ΔW‖ on saved adapter snapshots.
- **Found:** ‖ΔW‖ ≈ (α/√r)·√(d_out/3)·b(t), with b(t) the same for every config. Early speed lines up on α/√r across all
  runs. The #1884 chart (lr 1e-5, α = r) is ordered exactly by α/√r too.
- **So what:** any fair layout comparison must match α/√r (rsLoRA scaling). Rank comparisons at fixed α or fixed α/r are
  confounded.

### Ch.4 Matched-step-size gate E2–E4, and the shared-rank floor (2026-12-01)
- **Did:** all four "corners" at α/√r ≈ 13 (per-expert r6, shared r768, shared-outer r16, shared r48), 30 steps. Then a
  sweep of shared rank downwards (r16, r8, r4, r1).
- **Found:**
  - All corners tie at 44–46%, including **shared r48 at 14.75M params**.
  - At equal rank and low step size (E4, α/√r 4.6), per-expert is about 5 pts ahead, but raising shared's α closes it.
  - Rank floor: there is no cliff, just slower learning at low rank (r1 37.9%, r8 42.2%, r48 45.5% at step 30).
- **So what:** on this task, adapter *capacity* is not the bottleneck. "Which layout learns math better" is not the
  interesting question.

### Ch.5 Drift: the layouts tie on accuracy but not on side effects (2026-12-02) ← the pivot
- **Did:** measured KL to the base model on WikiText, code and in-domain math for every step-30 adapter.
- **Found:** at about 45.5% accuracy, per-expert r6 has wiki KL 0.0095 and code 0.0037. Shared r48 α90 is **2.8×**
  higher. Shared r768 α256 is about **10×** higher. Per-expert and shared-outer sit on the accuracy-vs-drift Pareto
  front; shared does not. Drift reproduces across seeds.
- **Why (intuition):** a shared adapter applies the *same* ΔW to all 128 experts, including experts that math never uses
  but WikiText and code do. The math update "leaks" into them. A per-expert adapter only moves experts that get math
  gradient.
- **So what:** the real cost of sharing is off-domain drift, and that became the target. Can we keep shared's efficiency
  (14.75M params) without the drift?

### Ch.6 Cheap probes: routing, grouping, post-hoc load gating (2026-12-02)
- **Routing.** Base routing is domain-specialized: the math, WikiText and code expert loads are uncorrelated or
  anti-correlated. A "contrastive" expert selection (pick math-hot, wiki-cold experts) *cut* wiki exposure but *raised*
  held-out code exposure. **Killed.**
- **Per-expert damping.** Cold experts' updates add nothing to the math fit. Removing them keeps 100% of the gain.
- **Post-hoc load gating of shared** (keep only the top-64 experts by math load): drift falls about 3×, to per-expert
  level, but costs 17–21% of the math gain post-hoc.
- **So what:** gating the shared adapter to a subset of experts is promising. The next step was to test it during
  training.

### Ch.7 Gate 1: online load-gated shared pilot (pre-registered, single seed)
- **Did:** trained shared r48 with a load gate (top-64 by load, or min(u,1)) on from the start, at α90 and α125.
- **Found:**
  - top64 α125 reached **46.5%** (best single run) with wiki KL 0.0151.
  - Gating cut drift 30–43% vs ungated U-90.
  - But that was still **1.6× P's drift**, and online gating drifted about 2× more than the same mask applied post-hoc.
  - Verdict ADVANCE, with a flagged risk.
- **So what:** load is a weak proxy for "where the drift comes from". We needed to *measure* each expert's contribution.

### Ch.8 Sensitivity probe: what actually predicts an expert's contribution? (pre-registered tiers)
- **Tier 1** scored each expert by GRPO utility (how much the math objective needs it) and by Fisher cost (how much
  drift it causes). It then compared post-hoc masks built from each score against load.
  - **GRPO per-expert utility is pure noise** at this sample size: split-half Spearman about 0.0. You cannot measure "which
    experts matter for math" from RL gradients cheaply. Relevant to ESFT-style methods, which select experts by task
    relevance.
  - **Fisher cost is very reliable** (split-half 0.83) and almost uncorrelated with load (0.21). Drift-heavy experts are
    *not* the busy math experts.
  - The pre-registered "cost beats load" verdict turned out to be vacuous: the random control also passed it. We said so.
- **Tier 2** tested rank-wise gates, and whether experts' updates point the same way.
  - Rank-wise gates do not help.
  - Expert updates are nearly orthogonal, so sharing works because capacity is not binding, not because the experts
    agree. (Caveat: in ~10⁵ dimensions, near-zero cosines are also what chance gives.)
- **Tier 1b** (designed after seeing Tier 1, labelled exploratory) tested Fisher exclusion against size-matched random
  exclusion.
  - Dropping the **top-2 Fisher experts per layer** cuts off-domain KL to **0.18×** of the full adapter.
  - Random controls barely move it: dropping even **16** random experts per layer leaves 0.94×, and size-matched random
    removals inside the load gate do nothing.
  - **Those hub experts also carry part of the in-domain gain**, so exclusion is not free: in-domain NLL retention
    dropped. That is why the pre-registered H1/H2 failed.
  - Extreme concentration: the top hub has about 23× the median cost. Hubs are cold for math (median load rank 88 of 128).
- **So what:** a tiny, stable set of experts carries most of the drift. Excluding them is the candidate method.

### Ch.9 Does exclusion cost accuracy? (eval-only, post-hoc, exploratory)
- **Did:** evaluated the trained U-90 adapter with the costx2 mask applied after training (no retraining).
- **Found:**
  - accuracy 45.15 → 42.95 (−2.2 pts, significant) while drift falls about 82%;
  - load top-32 loses 6.1 pts for less drift reduction;
  - costx2 beats top-32 by **+3.9 [+2.3, +5.5]**.
- **So what:** worth an online test.

### Ch.10 Stage C: does sequential math → code RL cause forgetting? (pre-registered)
- **Did:** started from the math adapters (U-90 and P) and trained 30 steps of code RL (LiveCodeBench). Measured math
  before and after, paired.
- **Bug found by the final code review:** the "weights-only resume" reset the adapter to its initial state after step 1.
  The optimizer's fp32 master copy was never refreshed after loading. Entropy jumped 0.37 → 0.97. We killed the run,
  fixed the bug with tests (the test failed first, then passed), verified the fix at runtime and reran. No other result
  used that path.
- **Found (v2):**
  - **No forgetting in either arm**: math +0.45 (U-90) and +0.78 (P), CIs include 0. Code improved +5.5 (U-90) and
    **+9.9 (P)**.
  - Pre-registered rule: FALLBACK (math→code is not a forgetting testbed). The sql fallback is not launched; it is your
    decision.
  - Side finding: **per-expert learns the second task faster** (+4.4 pts [+1.6, +7.3] more code gain, single seed). A
    plausible place where shared capacity *does* start to bind.
- **So what:** on-policy RL with experts-only LoRA barely forgets in 30 steps. So "less drift" may not show up as "less
  forgetting" in this regime. That is the central risk for the story (see §6).

### Ch.11 Online Fisher-excluded gate pilot (pre-registered; approved by you)
- **Did:** trained shared r48 α90 with the costx2 gate on from step 0. 2 seeds. The mask is an *oracle*: it came from
  the finished U-90 s42 adapter.
- **Found (verdict: ADVANCE):**

  | 2-seed mean | held-out acc | wiki KL | code KL |
  |---|---|---|---|
  | **Fisher-gated (costx2)** | 43.60 | **0.0052** | **0.0022** |
  | U-90 ungated | 44.28 | 0.0268 | 0.0104 |
  | P per-expert (1 seed) | 45.60 | 0.0095 | 0.0037 |
  | ungated shared r1 (same KL) | 37.90 | 0.0052 | 0.0022 |

  - Online drift did **not** come back: 0.19× online vs 0.18× predicted post-hoc. Load gating, by contrast, doubled.
  - Seed 7, which never saw the adapter the mask came from, gives identical KL and beats its ungated twin (+0.75).
  - It is not "a smaller update": the r1 adapter at identical KL gets 5.5 pts less.
  - vs P: −2 pts accuracy for 0.55× the drift with 16× fewer params. A trade-off, not yet a win.

### Ch.12 Can we find the hubs without the oracle? (pre-registered selection rule)
- **Did:** WikiText-only Fisher (so code is never seen) from (a) the U-90 step-5 adapter (`s5`), (b) seed 7's step-5
  adapter (`s5x`), and (c) the frozen base model with a random-direction probe adapter (`rand`, zero-shot).
- **Found:**
  - overlap with the oracle hubs (out of 2 per layer; chance 0.03): s5 **1.13**, s5x 1.06, rand **0.98**;
  - the seeds agree with each other at 1.40, and rand agrees with s5 at 1.44;
  - these are near the noise ceiling: two halves of the *same* Fisher estimate agree at only about 1.0.
  - The pre-registered rule picked s5, because rand narrowly missed 1.0.
- **Super experts** (Su et al., ICLR 2026): the paper lists 3 for this model, L1/E68, L2/E92 and L3/E82. Each is our
  **#1 Fisher hub** in its layer, under every score including zero-shot, at 10⁴–10⁵× the median cost. That only works
  with 0-based layer indexing, which our data thereby settles. They are 3 of our 96 hubs, so the hubs are a broader
  phenomenon, and a "super-experts-only" control is queued.
- **So what:** the drift hubs look like a structural property of the base model, findable before training from generic
  text. That is what makes the method task-agnostic and cheap.

### Ch.13 Intra-RL churn (exploratory)
- **Did:** counted problems that were solved at step 10 and fully lost by step 30.
- **Found:** U-90 4.6% vs costx2 2.7% (SE about 1%, not significant). The softer version is pure sampling noise (the
  noise floor is 14.6%).
- **So what:** no churn story at 30 steps.

### Ch.14 Non-oracle masks online: the α125 test (pre-registered; 2026-12-03)
- **Did:** trained shared r48 with the step-5 mask (`s5`) at α125 and α90, and with the zero-shot mask (`rand`) at
  α125, 2 seeds each, plus a second per-expert seed (P s7). Then measured KL on WikiText, held-out code and math.
- **Found** (2-seed means; acc = held-out DAPO mean@4 at step 30):

  | arm | acc | wiki KL | code KL (held out) |
  |---|---|---|---|
  | P (per-expert) | **45.78** | 0.0117 | 0.0043 |
  | rand mask α125 (exploratory) | 44.93 | 0.0062 | 0.0023 |
  | U-90 (ungated shared) | 44.28 | 0.0268 | 0.0104 |
  | s5 mask α125 (pre-registered) | 43.78 | 0.0061 | 0.0023 |
  | oracle mask α90 (Ch.11) | 43.60 | 0.0052 | 0.0022 |
  | s5 mask α90 | 41.43 | 0.0058 | 0.0024 |

  - **Pre-registered verdict:** s5 α125 is a frontier point, not "matches P" (accuracy 43.78 < 44.6; drift passes).
  - The zero-shot rand mask passes both halves: −0.85 pts vs P [−2.55, +0.88] at about half P's drift. It was
    exploratory, so it is a lead, not a result.
  - Every gated arm lands in the same narrow drift band whichever mask or α is used. The mask choice moves
    **accuracy**, not drift.
  - Raising α from 90 to 125 under the s5 mask bought +2.35 pts with no extra drift. Once the hubs are off, a bigger
    step is nearly free in drift terms.
  - P's second seed drifted more than its first (0.0138 vs 0.0095).
- **So what:** the gate reliably halves drift relative to per-expert, but per-expert still leads on accuracy by
  ~1–2 pts. Whether the zero-shot mask closes that gap needs a pre-registered rerun. Whether halving KL matters at all
  depends on the downstream benchmarks.

### Ch.15 Super experts only, online (pre-registered; 2026-12-03 17:00)
- **Did:** shared r48 α90 with *only* the 3 super experts gated off (SE3), seeds 42 and 7.
- **Found:** acc 45.13 (46.20 / 44.05) vs P 45.78: −0.65 [−2.23, +0.90]. Wiki KL 0.0093 vs P 0.0117.
- **Verdict:** PASS, "matches P at lower drift", though the drift margin is narrow.
- **So what:** 3 experts do the job of the 96-expert Fisher mask, and the method becomes "gate the known super experts",
  with no Fisher pass.

### Ch.16 Downstream benchmarks (2026-12-03)
- **Did:** MMLU 5-shot, ARC-C 25-shot and HellaSwag 0-shot, with per-question paired bootstrap vs base.
- **Found:**
  - Every r48 arm is within ±0.15 of base on MMLU, with small gains on ARC-C and HellaSwag.
  - Only the high-step-size shared r768 runs forget: MMLU −0.87 (α256) and −0.90 (α362), with the CI excluding 0.
- **So what:** at normal settings GRPO-LoRA barely forgets, as RL's Razor and Retaining by Doing predict. To study
  forgetting we must use the r768 regime.

### Ch.17 Forgetting fixed by the super-expert mask (pre-registered; 2026-12-03/04, seed 42)
- **(a) Masking after training** zeros the r768 adapter on the 3 super experts.
  - MMLU recovers fully: +0.82 [+0.43, +1.20] vs unmasked, and masked equals base. α362 shows the same.
  - Math: α256 −0.95 (not significant); α362 **+2.85**.
  - It is not "selective": it undoes the adapter's MMLU changes in both directions. The general-knowledge effect runs
    through those 3 experts, and the math gains live elsewhere.
- **(b) Gating during training.**
  - MMLU +0.85 [+0.46, +1.23] vs ungated, and equal to base. Math +1.25.
  - **Both rules pass.** I had predicted failure, because wiki KL stayed high (0.084): the drift moves to other experts
    but no longer hurts MMLU.
- **So what:** this is the candidate headline. It rests on one seed, so seed-7 replications of both are running.

## 4. The method as it stands

**Super-expert-gated shared MoE LoRA (SE3).**
- One shared LoRA for all experts, with the update switched off (φ = 0) on the model's 3 known super experts
  (L1E68, L2E92, L3E82, 0-based).
- Two uses:
  - **during training:** gate them from the start;
  - **after training:** zero their part of any trained adapter. This is training-free, one line.

**Why it is interesting.**
- It matches per-expert LoRA on math with 16× fewer params.
- In the forgetting regime it keeps general knowledge (MMLU) at base level and keeps the task gain.
- The super experts are a fixed, published property of the model, so nothing has to be estimated.
- No MoE-LoRA paper we found studies RL (all are SFT), and the Super Experts paper does no fine-tuning
  (docs/LITERATURE_EFFECT_SIZES.md).

**Honest limitations.**
- The forgetting results rest on 1 seed so far (s7 running).
- One task (DAPO math), 30-step runs.
- The forgetting effect is small (~0.9 MMLU), because RL forgets little.
- DAPO noise (±1.6 per seed) means we show parity on math, not a win.
- Wiki KL turned out to be a poor proxy for MMLU forgetting.

## 5. What is running now & next staged block (as of 2026-12-04 ~01:40 UTC)
1. **Ungated r768 α256 seed 7 (`e3_shared_r768_a256_s7`):** Training **DONE** (step-30 DAPO −0.105; `evalonly_full` mean@8 −0.0965 = 45.18%). MMLU unmasked/masked and `evalonly_se3` finishing on GPUs 4–7.
2. **SE3-gated r768 α256 seed 7 (`gate_se3_r768_a256_s7`):** Training **DONE** (step-30 DAPO −0.092). MMLU and KL finishing on GPUs 0–2 (GPU 3 is already free).
3. **Next — SG-LoRA generalization & matched-task-accuracy evaluation** (pre-registered in `docs/superpowers/specs/2026-12-04-sg-lora-gpu.md`, incl. Addendum A):
   - **OLMoE-1B-7B Stage 0** (`scripts/sg_olmoe_stage0.py`): ungated GSM8K SFT LR ladder `{5e-4, 1e-3, 2e-3, 4e-3}` on disjoint screen splits (MMLU validation 1,531 + GSM8K `[0:400)`), separating option-likelihood (knowledge) vs. free-form (format) retention.
   - **OLMoE-1B-7B Stage 1** (3 seeds at $\eta^*$ on final GSM8K 919 + MMLU-test 14,042 + ARC-C 1,172): preventive and post-hoc **SG-LoRA** ($\tau \in \{100, 1000\}$, soft $\lambda=0.01$) vs. **lower-LR**, **smaller-adapter**, **post-hoc shrink**, **published Super Experts activation rule**, and **random** via `H-match` (retention at matched task accuracy).
   - **Qwen3-30B-A3B SG-LoRA + shrink curve** (`scripts/launch_sg_lora_qwen.sh`): full MMLU-test + DAPO-500 for automatic SG-LoRA gates ($\tau \in \{100, 1000\}$, soft, learned-direction) and post-hoc uniform shrink $\phi \in \{0.25, 0.5, 0.75\}$ (where published activation = `SE3`).

## 6. Open questions and decisions that are yours
1. **SFT stress test** on the separate A100 node, prompt in `docs/SFT_STRESS_TEST_PROMPT.md`. Does the mask fix the larger
   SFT forgetting (3+ MMLU points)? It is pre-registered, with random and largest-update controls.
2. **The write-up**, due Dec 7. Pivoted from hardcoded `SE3` to the general algorithm **SG-LoRA (Sensitivity-Gated LoRA)** — full blueprint and locked-vs-pending claims tracker in `docs/PAPER_OUTLINE_SG_LORA.md`. Check the literature numbers against the PDFs first.
3. **Deferred:**
   - α768 collapse test (c);
   - lm-eval round 2;
   - more Qwen RL seeds beyond s42 & s7;
   - Gate 2 / the main 3-seed runs;
   - the sql fallback;
   - 1-token ARC-C "GRPO" on OLMoE (dropped in Addendum A because its letter-choice format matches MMLU).

## 7. How we worked (and the mistakes we caught)

- **Pre-register, then report literally.** When a pre-registered rule turned out to be vacuous (Tier 1: the random
  control passed too), we said so instead of claiming a win. Post-hoc designs are labelled exploratory.
- **Controls and noise floors.**
  - Size-matched random masks (Tier 1b).
  - An r1 adapter at equal KL (ruling out "it just learned less").
  - Two evals of the same weights (the churn noise floor).
  - Split-half reliability for every score.
- **Bugs caught.**
  - Weights-only resume reset (found by an independent code review; fixed with tests; Stage C rerun).
  - The LCB code grader crashing under Ray's spawn start method (fixed with a fork context plus a regression test).
  - A vLLM port collision between two schedulers (caught before it bit).
  - Several pasted claims that did not match the data on disk (e.g. "logprob gaps" that were actually NLLs).
- **Remaining weaknesses.** Many results are single seed. 30-step runs. One task. Teacher-forced KL is a proxy.

## 8. Glossary of run names

| name | meaning |
|---|---|
| `e4_shared_r48_a90_s{42,7}` | **U-90**: ungated shared r48 α90 |
| `e2_perexp_r48n_a32_s{42,7}` | **P**: per-expert normalized r48 → 6/expert α32 (s7 running now) |
| `e4_shared_r48_a32_s*` | U-32: shared r48 α32 (lower step size) |
| `cliff_shared_r{1,4,8,16}_*` | shared-rank floor sweep |
| `gate_top64_r48_a{90,125}_s42`, `gate_minu_*` | Gate 1 load-gated shared |
| `gate_costx2_r48_a90_s{42,7}` | online Fisher pilot (oracle mask) |
| `gate_s5x2_r48_a{125,90}_s*`, `gate_randx2_r48_a125_s*` | non-oracle Fisher masks (running) |
| `seqcode_{u90,P}_s42` | Stage C math → code RL (v2; `*_BUGreset` is the invalid v1) |
| `evalonly_*` | post-hoc gate accuracy checks (no training) |

## 9. Where things are

- `RESULTS.md`: every result with tables (chronological sections).
- `docs/OVERNIGHT_2026-12-02.md`: minute-by-minute log of the autonomous run, the morning summary, and every ruling.
- `docs/superpowers/specs/2026-12-02-sensitivity-probe.md`: pre-registrations (Tiers 1/2/1b, the online pilot, the
  non-oracle masks, SE3 online, the r768 (a)/(b) tests and their seed-7 replications).
- `docs/superpowers/specs/2026-12-04-sg-lora-gpu.md`: SG-LoRA full-scale GPU pre-registration + Addendum A (published Super Experts activation rule, OLMoE Stage 0/Stage 1 `H-match` protocol, Qwen $\tau=1000$ + shrink family).
- `docs/PAPER_OUTLINE_SG_LORA.md`: Dec 7 paper blueprint, figure/table plan, and locked-vs-pending claims tracker.
- `docs/LITERATURE_EFFECT_SIZES.md`: what related papers report, on the same scales as ours.
- `docs/SFT_STRESS_TEST_PROMPT.md`: a standalone prompt for running the SFT mask test on another node.
- `docs/superpowers/specs/2026-12-02-load-grouped-moe-lora-design.md`: the route-gated design (Gate 1 rules).
- `DESIGN_dynamic_groups.md`: the original dynamic-grouping design (superseded by the drift direction).
- `RESUME.md`: environment, launch, and stop/resume procedures.
- Key scripts:
  - `scripts/sensitivity_probe.py`: Fisher and utility scoring, post-hoc ablations;
  - `scripts/offline_lora_diag.py`: KL, verify;
  - `scripts/nonoracle_mask.py`;
  - `scripts/lmeval_gated.py`: downstream benchmarks with gates;
  - `scripts/sg_lora.py`, `scripts/sg_lora_gpu_profile.py`, `scripts/sg_olmoe_stage0.py`, `scripts/sg_lora_olmoe_gpu.py`, `scripts/analyze_sg_lora_gpu.py`: SG-LoRA profiling, OLMoE Stage 0/1 runners, and paired-bootstrap verdict analysis;
  - `scripts/scheduler_pinned.py`: the GPU job queue;
  - `scripts/run_dapo_arm.sh`: one training run.
- Results data: `results/offline_diag/` (KL and probes), `results/gates/` (masks), `results/stagec/`,
  `results/downstream/` (lm-eval JSONs plus per-question samples).
- Raw runs: `/mnt/work/dev_patel/lora_research/runs/<run>/` (checkpoints, eval dumps, snapshots). The job log is
  `runs/scheduler.log`.
