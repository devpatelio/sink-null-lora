# Writer brief: final report (NeurIPS 2015 style)

You are writing one part of a research report. Read this whole brief first. It is the single source of truth for the
story, the numbers and the rules. Other writers are drafting the other sections in parallel from this same brief.

## What the report is

- **Purpose.** A clean, final report for a course project (due 2026-12-07), written in NeurIPS paper style. It should
  also make sense to colleagues outside this sub-area.
- **Tone.** Start gently and build up. Define every term at first use: mixture-of-experts, LoRA, GRPO, attention
  sink, super expert. Motivate each experiment before showing it.
- **Calibration.** Be confident where the evidence is strong and plain about limits.
  - Do **not** undersell small but clean effects. A +0.82-point MMLU recovery with CI [+0.43, +1.20] at n = 14,042,
    restoring the base model exactly, is a solid result. RL is known to forget little, and published MoE-LoRA methods
    report gains of +0.3 to +2.2 points.
  - Do not oversell either. No "first", no "novel mechanism", no "solves forgetting".
- **Build (do not run it yourself).** `docs/report/main.tex` uses `style/nips15submit_e.sty`, natbib with numeric
  citations, and `\input{sections/...}`. Figures are at `../figures/*.pdf` relative to `docs/report/`, so write
  `\includegraphics[width=\linewidth]{../figures/f2_sink_dissociation.pdf}`.

## Hard rules

1. **Write only your assigned files** in `docs/report/sections/`. Write the LaTeX body only: no preamble and no
   `\begin{document}`. Do not edit main.tex, refs.bib, this brief, or anyone else's section. Do not run pdflatex;
   the lead compiles.
2. **Citations.** Use `\citep{key}` / `\citet{key}` with keys from `docs/report/refs.bib` **only**. Never invent a
   reference. If you need a citation that does not exist there, write `\todo{cite X}`.
3. **Numbers.** Use only numbers that appear in this brief or in the RESULTS.md lines it points to
   (`/home/dev_patel/lora_research/RESULTS.md`). Never invent, round in a misleading way, or "estimate" a number. If a
   number you need is missing, write `\todo{number: ...}`. Pending results get `\pending{...}`.
4. **Macros from main.tex:** `\todo{}`, `\pending{}`, `\SE` (= "SE3"), `\pt` (= " pt"), `\ci{a}{b}` (= " [a, b]").
   Use `--` for numeric ranges and `$-$` for minus signs in text. Report CIs as 95% paired bootstrap.
5. **Labels.** Use these labels so cross-references work across files. Reference them freely, but only *define* the
   ones you own.
   - Sections: `sec:intro`, `sec:background`, `sec:setup`, `sec:drift`, `sec:mechanism`, `sec:method`, `sec:boundary`,
     `sec:discussion`, `app:prereg`, `app:repro`, `app:detector`.
   - Figures:
     - `fig:forgetting` (f1, owned by sec 4 writer);
     - `fig:sink` (f2) and `fig:alignment` (f3), owned by the sec 5 writer;
     - `fig:detector` (f4) and `fig:posthoc` (f5), owned by the sec 6 writer.
   - Tables:
     - `tab:layout` and `tab:drift` (sec 4);
     - `tab:sinkscope` (sec 5);
     - `tab:method` (sec 6);
     - `tab:olmoe` (sec 7);
     - `tab:prereg` (appendix).
6. **Length (main text ≈ 8–9 pages total).**
   - Abstract: ≤ 200 words.
   - Introduction: ~1 page.
   - Background: ~0.75 page.
   - Setup: ~0.75 page.
   - Sec 4: ~1 page.
   - Sec 5: ~1.5 pages.
   - Sec 6: ~1.25 pages.
   - Sec 7: ~0.75 page.
   - Discussion: ~0.75 page.
   - Appendix: as needed.
7. **Style.** Short paragraphs, active voice, one idea per paragraph. Each experiment subsection follows
   question → design → result → takeaway. Booktabs tables (`\toprule`, `\midrule`, `\bottomrule`). Figure captions are
   self-contained: they say what is plotted and what to conclude.

## The story arc (every section serves this)

1. **Problem.** RL post-training with LoRA on mixture-of-experts (MoE) LLMs is attractive, but it can erode general
   knowledge ("forgetting"). Where, inside an MoE, does that damage live?
2. **Background finding.** A single LoRA adapter shared across all experts matches per-expert LoRA on the task at
   matched step size, with far fewer parameters, but drifts more off-domain.
3. **Diagnosis.** That drift concentrates in **3 of 6,144** expert slots: the published "super experts" of Qwen3-30B-A3B.
4. **Localization.** In the large-step runs that forget, zeroing the LoRA on those 3 experts restores MMLU to the base
   model.
5. **Mechanism.** The effect runs through the **attention sink**, the first token:
   - gating the experts at token 0 alone recovers 86%; gating everywhere else recovers ~0%;
   - the adapter's early-layer update is 146–256× over-aligned (19.0–33.3% vs 0.13% chance) with the sink direction.
6. **Method.** Detect sink experts data-free, then exclude them **during training**. MMLU stays at base on both seeds at
   no measurable math cost.
   - Post-hoc removal and a sink-direction projection ("Sink-Null") both cost math, which justifies intervening
     during training.
7. **Boundary.** On OLMoE with high-learning-rate SFT, no expert gate helps, while a lower learning rate does. The
   method addresses sink-mediated forgetting, not all forgetting.
8. **Honest limits:** seed dependence, 2 seeds, small absolute size, one RL model, the detector amendment.

## Facts and numbers (cite RESULTS.md line ranges if you need more detail)

### Setup (RESULTS.md 66–150, 299–330)

**Model.** Qwen3-30B-A3B-Base \citep{qwen3}: 48 layers × 128 routed experts, top-8 routing, ~3B active parameters.

**RL.**
- GRPO \citep{shao2024deepseekmath} on DAPO-math \citep{yu2025dapo} data, using SkyRL \citep{skyrl} with a Megatron
  backend.
- LoRA \citep{hu2022lora} on the expert MLPs only. Attention, router and embeddings are frozen.
- lr 1e-4, 30 steps, 4 GPUs, evaluation every 10 steps.

**Adapter layouts.**
- **Per-expert:** an independent (A, B) per expert.
- **Shared:** one (A, B) per layer, used by every expert.
- **Shared-outer:** described in RESULTS.md; mention only briefly.

**Step size.** Under Adam, the effective LoRA step size scales as α/√r, not α/r (RESULTS.md 149–211). Arms are
therefore compared at matched α/√r.

**Main forgetting run.** Shared r768 α256 (236M params; α/√r = 9.24), seeds 42 and 7. Also shared r768 α362, seed 42
(α/√r = 13.06).

**Evaluation.**
- Task: DAPO held-out, 500 problems.
  - Training-time evals use mean@4.
  - Eval-only post-hoc comparisons use mean@8 on the same checkpoint.
- Forgetting: MMLU 5-shot \citep{hendrycks2021mmlu}, n = 14,042 (lm-eval-harness, unmerged adapter). Base model MMLU
  is 81.01.
- Drift: teacher-forced per-token KL(adapted‖base) on 256 × 1,024-token WikiText-103 chunks, Python code, and
  in-domain base responses.
- Statistics: paired bootstrap over items, 95% CI, 10,000 resamples.
  - Pooled 2-seed estimates are the mean of per-seed deltas, with an independent bootstrap per seed.

**Process.** Every confirmatory test had its success rule written into a spec file *before* its result existed
(docs/superpowers/specs/2026-12-02-sensitivity-probe.md). Deviations were logged. A tested open-source toolchain
supports this (unit tests on tiny models for every hook).

### Sec 4 facts: layout and drift (RESULTS.md 299–384, 801–815)

**Matched step size gives matched math.** At matched α/√r ≈ 9–13, held-out DAPO at step 30 is:

| arm | params | DAPO@30 |
|---|---|---|
| per-expert norm r48 (6/expert) α32 | 236M | 45.6 |
| shared r768 α256 | 236M | 45.6 |
| shared r48 α90 | 14.75M | 45.5 |
| shared-outer r16 α52 | 230M | 44.3 |

- Seed noise: about ±2 pts binomial SE. The one same-config seed pair differs by 5.4 pts.
- Takeaway: no layout separates beyond noise at matched step size. A 16× smaller shared adapter (14.75M vs 236M) keeps up.
- CORRECTION (lead, 07:05): per-expert r48 α32 (1.89B) is NOT at matched step size (α/√r = 4.62). Do not put it in the
  matched table. It belongs only to the equal-rank comparison (RESULTS.md 299–330), where per-expert is ahead at low
  step size and shared r48 catches up at α90.

**But drift differs** (KL at step 30):

| arm | WikiText KL | code KL |
|---|---|---|
| per-expert r6 α32 | 0.0095 | 0.0037 |
| shared r48 α90 | 0.0263 (≈ 2.8×) | 0.0105 |
| shared r768 α256 | 0.0947 (≈ 10×) | 0.0396 |
| shared r768 α362 | 0.1223 | 0.0554 |

- Off/in-domain KL ratio: 0.21 per-expert r6, 0.45 shared r48 α90, 1.2 shared r768 α256.

**Super experts \citep{su2025superexperts}.**
- Qwen3-30B-A3B has 3 super experts, at 0-based (layer, expert) = (1,68), (2,92), (3,82).
- Pruning them breaks the base model: MMLU 77.82 → 56.03 in the source paper.
- Our Fisher ranking of the drift independently ranks each one #1 in its layer, which settles the paper's indexing as
  0-based.

**Drift concentrates in SE3.** Zeroing only those 3 experts' LoRA after training:
- shared r48 α90 (U-90): wiki KL 0.0263 → 0.0061 (−77%), code 0.0105 → 0.0026 (−75%);
- shared r768 α256: wiki 0.0947 → 0.0241 (−75%), code 0.0396 → 0.0065 (−84%), in-domain 0.079 → 0.044.

So 3 of 6,144 slots (0.05%) carry 75–84% of off-domain drift.

### Forgetting and post-hoc localization (RESULTS.md 912–1018) → Figure f1 (`fig:forgetting`, sec 4 owns it)

MMLU vs base:

| run | ungated | post-hoc SE3 mask | gated during training |
|---|---|---|---|
| α256 s42 | −0.87 [−1.26, −0.48] | −0.05 [−0.27, +0.17] | −0.02 [−0.26, +0.21] |
| α362 s42 | −0.90 [−1.35, −0.48] | +0.11 [−0.13, +0.36] | not run |
| α256 s7 | +0.06 [−0.31, +0.43] (no forgetting) | −0.12 [−0.36, +0.11] | −0.09 [−0.36, +0.17] |

- Post-hoc mask − ungated: α256 s42 +0.82 [+0.43, +1.20]; α362 s42 +1.02 [+0.59, +1.45].
- **Not selective.** The α256 s42 mask returns 367 of the 436 answers that forgetting had lost, but also removes all
  but 57 of the 314 answers the adapter gained.
- Seed 7 does not forget (ungated s7 − ungated s42 = +0.93 [+0.53, +1.31]), so forgetting is seed-dependent at this
  step size. The pre-registered s7 replication is therefore "uninformative" (precondition failed), not failed.

### Sec 5 facts: mechanism (RESULTS.md 1019–1071, 1118–1148) → figures f2 (`fig:sink`), f3 (`fig:alignment`)

**Attention sink.** Most heads put large attention on the first token \citep{xiao2024streamingllm}. Super experts
produce the massive activations that create it \citep{su2025superexperts,sun2024massive}.

**Token-scoped gate test (pre-registered).** Gate SE3 only at position 0 (pos0), or at every position except 0
(posgt0); s42 α256 checkpoint. U = ungated 80.15, A = all-token mask 80.96, base 81.01.

| condition | MMLU | − ungated | R = (X−U)/(A−U) | lost answers returned (/436) | gained kept (/314) |
|---|---|---|---|---|---|
| all tokens | 80.96 | +0.82 | 1 | 367 | 57 |
| pos0 | 80.85 | +0.71 [+0.33, +1.08] | 0.86 [0.59, 1.15] | 363 | 56 |
| posgt0 | 80.10 | −0.05 [−0.25, +0.16] | −0.06 [−0.41, 0.18] | 68 | 268 |

- pos0 agrees with the all-token mask on 98.4% of answers.
- KL (wiki / code / in-domain): ungated 0.0947 / 0.040 / 0.079; all 0.0241 / 0.0065 / 0.044; pos0 0.0280 / 0.0081 /
  0.061; posgt0 0.0908 / 0.0379 / 0.052.
  - pos0 carries 94–95% of the wiki-KL reduction; posgt0 carries 5–6%.
- In-domain KL goes the other way (posgt0 0.052 < pos0 0.061), consistent with SE3's non-sink tokens carrying part of
  the math update.
- Verdict per pre-registered rules: **sink-mediated (pass); more selective (fail)**: G_kept 56 vs 57, difference −1
  [−14, +12].

**Data-free token-0 sweep.** All 151,669 token ids are fed to the base model as one-token sequences. A causal model's
position-0 state depends only on the token id, so this enumerates every possible first token.
- Nearly every id routes to the super experts at position 0: (1,68) 151,445; (2,92) 151,598; (3,82) 151,606.
- From layer 2 on, their token-0 inputs are exactly rank-1 (top direction captures 100.0%). For layer 1, the fc2 input
  is rank-1 (99.8%) and the fc1 input is diffuse (37% at k = 1).

**Sink-direction capture of the trained adapter.** fc2 ΔW = BA at step 30. align = ‖ΔW u‖²/‖ΔW‖² with u the token-0
input direction; chance = 1/768 = 0.13%.

| run | top-1 share L1/L2/L3 | align L1/L2/L3 |
|---|---|---|
| ungated s42 | 57.9/93.5/86.3% | 23.7/33.3/30.4% |
| gated (training) s42 | 6.2/13.0/8.0% | 0.10/0.12/0.12% |
| ungated s7 | 44.5/87.8/80.9% | 19.0/27.4/25.4% |
| gated (training) s7 | 4.9/14.8/14.8% | 0.12/0.12/0.14% |

- The median top-1 share over 48 layers is unchanged (5–6%).
- Takeaway: without the gate, RL spends 19–33% of its early-layer update on the sink direction (146–256× chance), on
  both seeds. Gating during training brings it to chance.
- s7 shows the same capture but no forgetting, so the sink edit is the route, not a sufficient cause.
- Credit: this diagnostic was proposed by a second research agent; the numbers were recomputed.

**Sink-Null (post-hoc projection).** For each SE, the LoRA input is projected off the k-dim token-0 subspace:
ΔW' = s·B·A·(I − UUᵀ).
- k screen on wiki KL: k = 1 gives 0.02409, k = 4 gives 0.02411, k = 16 gives 0.02407. All pass the threshold 0.0413,
  so k = 1 is chosen.
- KL equals whole-expert masking to 3 decimals (wiki 0.0241, code 0.0065, in-domain 0.0447 vs 0.0444).
- Math (DAPO mean@8, eval-only), vs unmasked:
  - s7: Sink-Null −2.62 [−4.20, −1.08]; mask −3.02 [−4.60, −1.45]; Sink-Null − mask +0.40 [−0.88, +1.65].
  - s42: Sink-Null −1.52 [−3.17, +0.15]; mask −0.95 [−2.65, +0.75].
- Verdict: the pre-registered "strictly beats masking" fails (rule 2: s7 math ≥ −1.5).
- MMLU for Sink-Null / random-direction: \pending{Sink-Null MMLU}.
- Reading: one direction per super expert carries both the forgetting and part of the math gain, so it cannot be
  removed after training without cost.

### Sec 6 facts: method (RESULTS.md 958–976, 1083–1094) → figures f4 (`fig:detector`), f5 (`fig:posthoc`)

**Detector (data-free).**
- Sweep every token id at position 0. Candidates are experts routed for ≥ 50% of ids; flag those whose median token-0
  peak |output| is ≥ 10% of the largest candidate's, restricted to layers < 0.75·depth.
- **Pre-registered calibration on Qwen:** the rule must return exactly SE3. As first written (without the depth cutoff)
  it also flagged 6 layer-46 experts with massive token-0 outputs; (46,96) at 549 ranks second, above (3,82) 423 and
  (1,68) 320. So the calibration FAILED.
- **Amendment (logged as a deviation before any OLMoE use):** the Super Experts paper's own layer cutoff
  (L < 0.75·depth). It then returns exactly SE3. The margin is thin: the runner-up (3,107) sits at 9.5% vs the 10%
  cutoff.
- **OLMoE-1B-7B** \citep{muennighoff2024olmoe}: it flags (1,11), (1,18), (2,30), (3,39), (6,18), (9,8). That overlaps
  the Super-Experts activation rule set {(1,9), (1,18), (2,30), (4,27)} at (1,18) and (2,30).
- **DeepSeek-V2-Lite** \citep{deepseekv2}, from a separate cross-model screen: a single routed sink expert (L3 E54).
- Normalized sink strength (top sink peak / median expert peak): Qwen 1,170×, OLMoE 1,096×, DeepSeek-V2-Lite 828×.
- The detector runs on CPU in about 1–2 minutes per model.

**Training-time gating.** φ = 0 on SE3's LoRA slots during GRPO (0.05% of slots; the adapter remains a standard,
mergeable LoRA).
- s42: MMLU 80.99 (base 81.01). Online − ungated +0.85 [+0.46, +1.23]; online − base −0.02 [−0.26, +0.21];
  online − post-hoc +0.03 [−0.21, +0.27].
  - DAPO held-out mean@4 at step 30: +1.25 [−1.30, +3.80] vs ungated.
  - Answer churn vs base: 142 lost / 139 gained, vs 436 / 314 ungated.
- s7: MMLU 80.92; online − ungated −0.15 [−0.51, +0.23] (s7 did not forget); DAPO +0.65 [−1.55, +2.90].
- Pooled over 2 seeds: online − ungated +0.35 [+0.09, +0.62]; online − base −0.06 [−0.24, +0.12].
- Wiki KL with online gating stays high (0.084 vs 0.095 ungated), yet MMLU does not drop. So wiki KL is not a good
  proxy for MMLU forgetting here; where the drift sits matters.
- Comparison for f5: post-hoc removal costs math (s7 −3.02 mask, −2.62 Sink-Null; s42 −0.95, −1.52). Gating during
  training does not (+1.25, +0.65).
- Caveat for f5: the online math numbers are mean@4 training-time evals vs the ungated run; post-hoc numbers are mean@8
  eval-only on the same checkpoint.

### Sec 7 facts: boundary, OLMoE (RESULTS.md 1149–1195)

**Setup** (another workstream, same codebase).
- OLMoE-1B-7B-0125 base, plain prompt format.
- GSM8K SFT, shared rank-8 LoRA, lr 2e-3 (locked from a stage-0 stress screen), 1 epoch, 3 seeds.
- Evaluation: MMLU option-likelihood n = 14,042; GSM8K EM n = 919.

**Ungated forgetting.** −2.03 / −3.21 / −1.75 MMLU (mean −2.33), with GSM8K ≈ +29 points (16.87 → ~45.7).

**Arms during training, pooled vs ungated:**

| arm | seeds | MMLU vs full | GSM8K vs full |
|---|---|---|---|
| (2,30) only (sg_hard) | 3 | −0.24 [−0.55, +0.06] | −1.09 [−2.76, +0.62] |
| (2,30) only, τ1000 | 3 | −0.03 [−0.36, +0.28] | −1.49 |
| Fisher soft gate | 3 | +0.16 [−0.15, +0.45] | −0.80 |
| SE-rule 4 experts (activation) | 3 | −0.05 [−0.37, +0.25] | −1.67 [−3.45, +0.15] |
| random expert (2,8) | 3 | −0.85 [−1.13, −0.56] (worse) | −0.25 |
| 4× lower lr | 1 (s42) | +1.65 [+1.08, +2.25] (81% recovered) | +2.50 [−0.54, +5.55] |

**Pending:**
- \pending{our detector's 6-expert training-time arm (pre-registered rules O1/O2)};
- \pending{post-hoc Sink-Null / mask / random on OLMoE};
- \pending{lr\_quarter s7/s13, lr\_half};
- \pending{Qwen SFT stress test on a separate node}.

**OLMoE adapters show no sink alignment:** 0.00–0.23% vs chance 0.098%. Expert (2,30) does dominate layer 2's update
concentration: L2 top-1 is 35–48% ungated vs 22–27% when gated.

**Sink strength is NOT the explanation.** Normalized, OLMoE's sink is as strong as Qwen's (1,096× vs 1,170×). An
earlier raw comparison suggesting it was weaker was wrong; you may mention this as a lesson.

**Interpretation (hypothesis, label it as such).** OLMoE's high-lr SFT forgetting is mostly a step-size effect, not a
sink-expert effect. RL forgets less than SFT \citep{shenfeld2025razor,chen2025retaining} and may forget mostly through
the sink.

### Related-work facts (the intro/background writer uses these)

- **MoE** \citep{shazeer2017moe,fedus2022switch}; **LoRA** \citep{hu2022lora}; LoRA forgets less
  \citep{biderman2024lora}; catastrophic forgetting \citep{mccloskey1989catastrophic,kirkpatrick2017ewc}.
- **RL forgets less than SFT:**
  - RL's Razor \citep{shenfeld2025razor}: forgetting is predicted by forward KL to the base on the new task;
  - Retaining by Doing \citep{chen2025retaining}: GRPO's non-target drops range from −0.5 to 3.4 (often ~0), vs SFT
    5.6–38.5.
- **Expert-aware fine-tuning:**
  - ESFT \citep{wang2024esft} trains only task-relevant experts (the mirror image of excluding experts);
  - DES-MoE \citep{desmoe}: progressive freezing; reports LoRA SFT forgetting −3.2 MMLU on DeepSeek-V2-Lite;
  - MoE-LoRA methods report +0.3 to +2.2 over strong baselines: ACE \citep{ace2026}, DR-LoRA \citep{drlora2026},
    EPnG \citep{epng2026}, HELLoRA \citep{hellora2026}; parity with fewer params: MoE-Sieve \citep{moesieve2026};
  - a PEFT-for-MoE study on Qwen3-30B-A3B \citep{peftmoe2026};
  - all of these are SFT; none uses RL.
- **Sinks and massive activations:** \citep{xiao2024streamingllm,sun2024massive}. Super experts
  \citep{su2025superexperts} has no fine-tuning experiments.
- **Gap (state carefully).** We found no work that links RL-LoRA forgetting in MoEs to the attention sink or to super
  experts.

## Figures (already made; do not regenerate)

`docs/figures/`, PDF and PNG; open the PNGs to see them.

| file | label | owner | what it shows |
|---|---|---|---|
| f1_forgetting_recovery.pdf | fig:forgetting | sec 4 | ΔMMLU vs base per run × variant |
| f2_sink_dissociation.pdf | fig:sink | sec 5 | % of all-token effect for all/token0/all-but-0; MMLU and wiki KL |
| f3_sink_alignment.pdf | fig:alignment | sec 5 | log-scale alignment, Qwen ungated vs gated (2 seeds) + OLMoE ungated |
| f4_detector.pdf | fig:detector | sec 6 | top token-0 experts per model, flagged vs excluded |
| f5_method_vs_posthoc.pdf | fig:posthoc | sec 6 | MMLU and math vs ungated for post-hoc mask, Sink-Null, gated during training |

Note: f5's MMLU panel shows "pending" for Sink-Null; say so in the caption.

## Lead corrections (07:05 UTC)
- Use "146–256× chance" (or "roughly 150–250×"), never "~200×".
- MMLU deltas are computed on unrounded per-item data, so they can differ by 0.01 from the difference of the rounded
  scores. The setup section states this once.
- Post-hoc math cost is MIXED: whole-expert mask α362 s42 +2.85 [+0.85, +4.88]; α256 s42 −0.95; s7 −3.02. Say
  "unpredictable (+2.85 to −3.02)", while gating during training was never negative.
- Use 0.0947 for the ungated wiki KL everywhere.
