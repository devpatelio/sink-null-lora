# Paper Outline & Claims Matrix (Target: Dec 7, 2026)

**Working Title:** *Sensitivity-Gated Low-Rank Adaptation for Mixture-of-Experts Post-Training*

**One-Sentence Thesis:** In Mixture-of-Experts (MoE) shared-LoRA post-training, catastrophic forgetting is concentrated in a tiny set of functionally sensitive experts that are weakly correlated with task routing load ($\rho=0.21$) — and persists or vanishes independently of aggregate off-domain KL; **SG-LoRA (Sensitivity-Gated LoRA)** decouples adaptation capacity from expert-level exposure ($W'_{\ell,e} = W_{\ell,e} + \phi_{\ell,e}\frac{\alpha}{r}B_\ell A_\ell$), supporting both zero-gradient preventive protection (`SG-LoRA-Act`) and adapter-directed continuous Fisher post-hoc repair (`SG-LoRA-Fisher`) without retraining.

---

## Section-by-Section Blueprint

### 1. Introduction (~1 page)
- **Hook:** MoE LLMs (e.g., Qwen3-30B-A3B, OLMoE-1B-7B) raise a fundamental PEFT layout choice: train independent per-expert LoRAs (high parameter/kernel cost, sparse per-expert tokens) or one shared LoRA across all experts (16× fewer parameters, dense batched GEMM).
- **Empirical twist:** Prior layout comparisons are confounded by realized update norm under Adam, which scales as $\alpha/\sqrt{r}$ in our setup. Once matched, shared and per-expert LoRA achieve similar observed RL math accuracy — **even at 16× fewer parameters** — but shared LoRA causes **2.3×–8.1× more off-domain Wiki KL** (2.4× Code at `r48`) against 2-seed per-expert (`0.0117` Wiki / `0.0043` Code) and measurable MMLU forgetting at high step sizes.
- **Mechanistic insight:** Off-domain interference is not diffuse; it is hyper-concentrated in a tiny subset of functionally sensitive experts (1.6% of experts carry ~80% of off-domain KL; on Qwen3-30B-A3B, just 3 of 6,144 experts account for whether shared LoRA causes measurable MMLU forgetting — even when aggregate off-domain KL stays high under online gating). Crucially, sensitivity is weakly correlated with task routing load ($\rho = 0.21$), while per-expert RL utility has near-zero split-half reliability ($\rho \approx 0.0$) and cannot be estimated reliably online.
- **Method (SG-LoRA):** *Share adaptation capacity broadly, and gate expert-level exposure.* A unified parameterization $W'_{\ell,e} = W_{\ell,e} + \phi_{\ell,e}\frac{\alpha}{r}B_\ell A_\ell$ (leaving pretrained base experts untouched, unlike Super Experts weight pruning) supports:
  1. **Preventive SG-LoRA** (online RL/SFT, zero extra training overhead; supports both zero-backprop activation gating `SG-LoRA-Act` and architecture-agnostic random-probe Fisher gating `SG-LoRA-Fisher`), and
  2. **Adapter-Directed Post-Hoc SG-LoRA Repair** (training-free continuous Fisher damping $\phi_{\ell,e} = 1/(1 + \lambda s_{\ell,e}(\Delta W))$ along the *actual* learned adapter direction $\Delta W$, where activation profiling is blind to the trained update).
- **Contributions bullet list:** (1) Unconfounded $\alpha/\sqrt{r}$ layout analysis & drift discovery; (2) Mechanistic characterization of concentrated expert sensitivity (linking Fisher hubs to Super Experts and revealing KL–forgetting decoupling); (3) SG-LoRA algorithm (hard + soft, preventive + post-hoc) evaluated at matched task accuracy against lower-LR, smaller-adapter, uniform-shrink, and published Super Experts activation baselines; (4) Pre-registered empirical validation across two MoE backbones (Qwen3-30B-A3B, OLMoE-1B-7B) and both RL (GRPO) and SFT.

### 2. Related Work (~0.75 page)
Position precisely around **retention-aware expert allocation under shared LoRA in RL/SFT**:
- **Task-utility MoE-LoRA allocation** (all SFT): *DR-LoRA* (COLM 2026, `2601.04823`), *MoE-Sieve* (`2603.24044`), *EPnG* (`2607.01789`), *ACE* (EMNLP 2026, `2609.06072`), *MoE²-LoRA* (`2607.21978`), *ESFT* (EMNLP 2024, `2407.01906`). Focus on *plasticity* (which experts help the new task); none model retention sensitivity or online RL.
- **Forgetting in RL vs. SFT & Continual Learning:** *RL's Razor* (ICLR 2026, `2509.04259`), *Retaining by Doing* (ICML 2026, `2510.18874`), *DES-MoE* (EMNLP 2025, `2509.16882`), *EWC* (`1612.00796`), *EWC-LoRA* (ICLR 2026, `2602.17559`), *FGGM* (ICASSP 2026, `2601.18261`).
- **Structural Outliers in MoEs:** *Super Experts* (Su et al., ICLR 2026, `2507.23279`) identifies massive-activation experts for base-model pruning/compression — no fine-tuning, LoRA, or forgetting experiments.
- *Compact comparison table* contrasting signal used (routing / gradient utility / CKA / activation outlier / Fisher functional sensitivity) and regime (SFT vs. RL, preventive vs. post-hoc).

### 3. Empirical Motivation: Step Size, Layout Parity, and the Hidden Cost of Sharing (~1.5 pages)
- **Setup:** Qwen3-30B-A3B-Base (48 layers, 128 experts, top-8), GRPO on DAPO-Math-17k, 500 held-out problems, SkyRL + Megatron-Bridge.
- **Finding 1 — Realized update norm under Adam scales as $\alpha/\sqrt{r}$, not $\alpha/r$, in our setup:**
  - Snapshot proof (`RESULTS.md`): `A` stays within 0.3–1.9% of Kaiming init (`A₀A₀ᵀ ≈ I/3`); Adam moves every `B` coordinate to uniform RMS `b(t)`, so $\|\Delta W\|_F \approx (\alpha/\sqrt{r})\sqrt{d_{\text{out}}/3}\,b(t)$ (verified to **<0.3%** on per-expert snapshots).
  - Unconfounded 4-corner comparison at $\alpha/\sqrt{r} \approx 13$: `per-expert r6` (236M), `shared-outer r16` (230M), `shared r768` (236M), and **`shared r48` (14.75M)** all achieve similar observed held-out DAPO accuracy (**44–46%**).
  - Rank floor sweep (`r=1, 4, 8, 16, 48`): smooth degradation, no cliff; capacity is not binding.
- **Finding 2 — Layouts separate sharply on off-domain drift, not accuracy:**
  - At similar ~45% accuracy against 2-seed per-expert (`0.0117` Wiki / `0.0043` Code): `shared r48 α90` has **2.3×** Wiki KL (`0.0268`) and **2.4×** Code KL (`0.0104`) (2.8× vs. seed-42 `P`'s `0.0095`); `shared r768 α256` reaches **8.1×** Wiki KL (`0.0947`, ~10× vs. s42 `P`) and induces measurable MMLU forgetting (**−0.87 [−1.25, −0.51]** at α256; **−0.90 [−1.35, −0.48]** at α362).
  - Why: a shared $\Delta W$ leaks math updates into experts that math rarely routes to but general text/code rely on.
- **Finding 3 — Why routing load and RL utility fail as allocation signals:**
  - `corr(load, |advantage|-weighted load) = 0.9887`; per-expert GRPO utility split-half Spearman $\approx 0.0$.
  - Online load gating (`top64`) cuts drift only 30–43% (still 1.6× per-expert) and drifts ~2× more online than predicted post-hoc.

### 4. Mechanistic Discovery: Concentrated Functional Sensitivity (~1 page)
- **Extreme concentration:** Diagonal Fisher sensitivity $F_{\ell,e}$ on WikiText is highly reliable (split-half Spearman **0.83** on Qwen), weakly correlated with math routing load (**0.21**), and heavy-tailed (top hub $\approx 23\times$ layer median; extreme hubs $10^4\text{–}10^5\times$).
- **Connection to Super Experts:** The 3 published Qwen3-30B-A3B super experts (`L1E68`, `L2E92`, `L3E82`, 0-based) are the **#1 Fisher hub** in their layers under every probe (oracle, step-5, and zero-shot random probe), carrying **75–90%** of off-domain KL and **>80%** of MMLU answer flips (367/436 lost answers returned, 257/314 gained answers removed).
- **KL vs. Forgetting decoupling (important scientific finding):** Under online `SE3` on `r768 α256`, WikiText KL stays high (`0.084` vs `0.095` ungated) as drift relocates to other experts, yet **MMLU forgetting disappears completely** (`+0.85 [+0.46, +1.23]`, matching base `−0.02 [−0.26, +0.21]`). *Where* drift lands matters more than aggregate teacher-forced KL.

### 5. Method: Sensitivity-Gated LoRA (SG-LoRA) (~1 page)
- **Parameterization:** $W'_{\ell,e} = W_{\ell,e} + \phi_{\ell,e}\frac{\alpha}{r} B_\ell A_\ell$ with $\phi_{\ell,e} \in [0, 1]$ frozen during training (zero runtime parameter overhead; folds into weights on merge; identical trainer/vLLM rollout log-prob gap ~0.014).
- **One-time sensitivity profiling:**
  - *Preventive mode (before training):* Random unit-norm low-rank probe $P_\ell$, sample $y \sim p_0(\cdot|x)$ on a small generic calibration corpus (WikiText-103), estimate $F_{\ell,e} = \mathbb{E}[(\partial \log p_\phi(y|x)/\partial \phi_{\ell,e})^2|_{\phi=0}]$.
  - *Post-hoc repair mode (after training):* Same equation with $P_\ell$ replaced by the actual trained adapter $\Delta W_\ell$; zero retraining.
  - Validate both assumptions empirically: (a) random probe predicts learned-adapter sensitivity (`r = 0.80` disjoint Spearman on Qwen CPU pilot; `[PENDING: GPU 128x256]`); (b) diagonal vs. full quadratic curvature (~2× off-diagonal factor, same monotonic collapse).
- **Automatic gating rules (no hardcoded IDs, no fixed per-layer budget):**
  - Normalize per layer: $s_{\ell,e} = F_{\ell,e} / (\operatorname{median}_j F_{\ell,j} + \epsilon)$.
  - **SG-LoRA Hard:** $\phi_{\ell,e} = \mathbb{1}[s_{\ell,e} \le \tau]$ with primary $\tau=100$ (`sg_hard`, selecting ~107/6,144 on Qwen and 2/1,024 on OLMoE) and pre-registered secondary $\tau=1000$ (`sg_hard_t1000`, sharper outlier mask to avoid masking ~100 experts on Qwen).
  - **SG-LoRA Soft (continuous EWC surrogate):** Minimizing $\sum_e [(1-\phi_e)^2 + \lambda s_e \phi_e^2]$ yields closed-form $\phi_{\ell,e} = \frac{1}{1 + \lambda s_{\ell,e}}$ ($\lambda=0.01$).
- **Fair activation-outlier baseline (published Super Experts code rule):** Following Su et al.'s `eval_utils.py` (`layer < round(0.75·L)`, `max |down_proj| > max(P99.5, max//10)`), this rule recovers exact `SE3 = {L1E68, L2E92, L3E82}` on Qwen3-30B-A3B and `{(1,9), (1,18), (2,30)}` on OLMoE-1B-7B-Instruct (a superset of Fisher $\tau=100$'s `{(1,18), (2,30)}`). Matched-$k$ global top-$k$ activation (`activation_topk`) is retained only as a secondary control because on Qwen it dumps 96/107 hits into layer 46 and on OLMoE truncating to $k=2$ drops `(1,18)`.

### 6. Experiments & Results (~2.5 pages)
Structure around 5 sharp empirical questions, strictly reporting pre-registered rules (`docs/superpowers/specs/2026-12-04-sg-lora-gpu.md`, incl. Addendum A):
1. **Q1 — Does sensitive-expert gating achieve similar accuracy to per-expert LoRA at 16× fewer parameters in standard RL (`r48`)?**
   - *Locked:* `SE3 α90` achieves similar observed held-out DAPO accuracy to `P` (45.13 vs 45.78, paired −0.65 [−2.23, +0.90], 2 seeds) at lower Wiki KL (0.0093 vs 0.0117) and Code KL (0.0031 vs 0.0043). `costx2` / `s5` / `rand` α125 trace the accuracy–drift frontier (`0.0052–0.0062` wiki KL, half of `P`).
   - *Locked control:* `ungated shared r1` at equal KL (`0.0052`) drops to `37.90%` (−5.7 pts), proving gating is not merely "learning less."
2. **Q2 — Does SG-LoRA prevent and repair real forgetting in high-step-size RL (`r768 α256`) — and beat uniform adapter shrinking at matched task accuracy?**
   - *Locked (seed 42):*
     - Post-hoc `SE3` (= published activation baseline on Qwen) on α256: MMLU `+0.82 [+0.43, +1.20]` (recovers to base: `−0.05 [−0.27, +0.17]`), DAPO `−0.95 [−2.65, +0.75]`. On α362: MMLU `+1.02 [+0.59, +1.45]`, DAPO **`+2.85 [+0.85, +4.88]`**.
     - Online `SE3` on α256: MMLU `+0.85 [+0.46, +1.23]` (matches base: `−0.02 [−0.26, +0.21]`), DAPO `+1.25 [−1.30, +3.80]`.
   - *In progress (~03:30 UTC):* **Seed-7 replications** — training finished (`gate_se3` step-30 DAPO `-0.092` vs ungated `-0.105`; `evalonly_full` `-0.0965` = 45.18%); MMLU + KL + `evalonly_se3` finishing now.
   - *Staged (Exp 1, 2 & Addendum A Qwen additions):* Full 14,042-question MMLU-test + DAPO-500 for automatic **SG-LoRA** (`base_hard` $\tau=100$, `sg_hard_t1000`, `base_soft`, `learned_hard`, `learned_soft`) vs. `SE3` (activation baseline), `random`, and the **post-hoc shrink family** ($\phi = c \in \{0.25, 0.5, 0.75\}$) evaluated via `H-match` (matched-task-accuracy retention), plus online preventive SG-LoRA.
3. **Q3 — On a second MoE backbone (OLMoE-1B-7B GSM8K SFT), does SG-LoRA beat lower-LR, smaller-adapter, uniform-shrink, and published activation baselines at matched task accuracy?**
   - *Design (Addendum A — 1-token ARC "GRPO" dropped because its format matches MMLU):*
     - **Stage 0 (screen, ungated seed 42 only):** LR ladder `{5e-4, 1e-3, 2e-3, 4e-3}` on `OLMoE-1B-7B-0125-Instruct` (fallback to `OLMoE-1B-7B-0125` Base if no LR yields a GSM8K EM gain), screened on strictly disjoint **MMLU validation (1,531)** and **GSM8K test `[0:400)`**. Selects the smallest LR $\eta^*$ producing both GSM8K EM gain (CI $> 0$) and MMLU-val option-likelihood drop (CI $< 0$). Separates **option-likelihood** (primary: knowledge retention) from **free-form** MMLU (secondary: instruction/format retention).
     - **Stage 1 (3 seeds `42, 7, 13` at $\eta^*$ on final splits: GSM8K `919`, MMLU-test `14,042`, ARC-C test `1,172`; Wiki/Code KL diagnostic only):**
       - *Preventive:* `full`, `sg_hard` ($\tau=100$), `sg_hard_t1000`, `sg_soft`, `activation` (published Super Experts rule), `random`, **lower-LR family** ($\eta^*/4, \eta^*/2, \eta^*$), and **smaller-adapter family** ($r \in \{1, 2, 4, 8\}$ at fixed $\alpha/\sqrt{r}$).
       - *Post-hoc on saved `full` adapters:* `repair_hard` (learned-direction Fisher), `base_hard`, `activation`, `random`, and **shrink family** ($\phi = c \in \{0.25, 0.5, 0.75, 1\}$).
       - *Headline rule (`H-match`):* Linearly interpolate each baseline family's `(task, retention)` curve at SG-LoRA's exact task accuracy (`Δ = ret_SG − ret_family(task_SG)`), 3-seed pooled joint paired bootstrap (10,000 resamples); no extrapolation.
4. **Q4 — Does the mechanism hold under large SFT forgetting (≥ 3 MMLU pts) on Qwen3-30B-A3B?**
   - *Running separately (A100 node):* Pre-registered MetaMathQA SFT stress test (`P0, P1, H1–H4`, with 3 random masks + `topnorm3` control).
5. **Q5 — Ablations & Robustness:**
   - Hard ($\tau=100$ vs $\tau=1000$) vs. soft ($\lambda=0.01$) gating; base random probe vs. learned-adapter direction; diagonal vs. full curvature; selectivity analysis (reversion vs. selective repair); option-likelihood vs. free-form forgetting diagnosis; calibration transfer (WikiText-only profiling evaluated on MMLU + Code).

### 7. Discussion, Limitations & Conclusion (~0.75 page)
- **Fisher vs. published Super Experts activation rule (be candid):** On both Qwen3-30B-A3B (`SE3`) and OLMoE-1B-7B-Instruct (`{(1,9), (1,18), (2,30)}`), the published activation rule (`layer < 0.75·L`, `> max(P99.5, max//10)`) already identifies the core super experts with zero backward passes. If zero-shot hard Fisher ties or trails the activation rule on outlier-dominated models, report that honestly as a practical result: activation profiling is a 0-backprop special case for preventive masking, while Fisher supplies the mechanistic KL-curvature explanation, continuous plasticity scaling ($\phi = 1/(1+\lambda s)$), and adapter-specific **post-hoc repair** along the learned $\Delta W$ direction.
- **Limitations:** 30-step RL horizon on Qwen; DAPO-500 paired CI width (±1.6 pts/seed) supports parity rather than small-margin dominance; diagonal Fisher underestimates aggregate quadratic KL by ~2×; non-selectivity of post-hoc masking on MMLU (undoes both lost and gained items); KL is diagnostic only because online SE3 shows relocated Wiki KL does not necessarily cause MMLU forgetting.

---

## Planned Figures & Tables

| # | Type | Content | Data Status |
|---|---|---|---|
| **Fig 1** | Plot | **Unconfounded $\alpha/\sqrt{r}$ scaling & accuracy–drift Pareto frontier** (Qwen3-30B-A3B: `P`, `outer`, `shared r768/r48/r1`, `load-gated`, `SG-LoRA / SE3`) | **Locked** (`RESULTS.md`) + add GPU SG-LoRA points |
| **Fig 2** | Plot | **Functional sensitivity concentration & stability** (layer-wise Fisher tail distribution, super-expert rank-1 alignment, random-probe vs. learned-adapter scatter, Fisher vs. routing load) | **Locked** (`results/offline_diag/`) + GPU 128×256 profile |
| **Fig 3** | Plot | **Qwen `r768 α256` MMLU forgetting recovery & post-hoc `H-match` curve** (base, ungated, SE3/activation, SG-LoRA hard $\tau\in\{100,1000\}$ / soft, random, uniform shrink family $c\in\{0.25,0.5,0.75\}$ — paired 95% CIs + lost/gained flip breakdown) | s42 SE3 **Locked**; s7 evals finishing; SG-LoRA + shrink **Staged** |
| **Fig 4** | Plot | **OLMoE-1B-7B matched-task-accuracy Pareto curves** (3-seed GSM8K EM vs. MMLU-test option-likelihood & free-form: `SG-LoRA` vs. lower-LR family, smaller-adapter family, uniform-shrink family, published activation rule, random) | Stage 0 ready (`sg_olmoe_stage0.py`); Stage 1 **Pending** |
| **Table 1** | Table | Literature positioning matrix (DR-LoRA, MoE-Sieve, EPnG, ACE, DES-MoE, EWC-LoRA, Super Experts, **SG-LoRA**) | **Ready** (verify arXiv PDFs before camera-ready) |
| **Table 2** | Table | Qwen3-30B-A3B main results (`r48` parity + `r768` forgetting repair, online prevention, and `H-match` vs. shrink family, 2 seeds) | Partial (**s42 SE3 locked; s7 evals finishing; SG-LoRA staged**) |
| **Table 3** | Table | OLMoE-1B-7B 3-seed Stage 1 `H-match` results (preventive & post-hoc, option-likelihood & free-form) + A100 Qwen SFT stress test (`P0–H4`) | **Pending** (Stage 0/1 OLMoE + A100 node) |

---

## Claims Status Tracker (Do Not Overclaim)

| Claim | Current Evidence | Upgrade Needed Before Final Draft |
|---|---|---|
| Effective Adam LoRA realized update norm scales as $\alpha/\sqrt{r}$ in our setup | **Locked** (<0.3% snapshot error, 4-corner similar accuracy) | Done |
| Shared `r48` achieves similar observed accuracy to `per-expert` at 16× fewer params but drifts 2.3×–8.1× more (2-seed Wiki KL) | **Locked** (2 seeds, Wiki + Code KL) | Done |
| `SE3` (= published activation rule on Qwen) recovers & prevents Qwen `r768` MMLU forgetting | **Locked on s42** (`+0.82` post-hoc, `+0.85` online); s7 training done (`-0.092` vs `-0.105` DAPO) | Seed-7 MMLU/DAPO evals finishing ~03:30 UTC |
| Automatic `SG-LoRA` matches/beats uniform shrink (`H-match`) & `SE3` on Qwen without hardcoded IDs | **CPU pilot only** (114 MMLU q) | Exp 1 & 2 + Addendum A Qwen GPU evals |
| On OLMoE SFT, `SG-LoRA` beats lower-LR, smaller-adapter, uniform-shrink, and published activation baselines at matched task accuracy (`H-match`) | **Not yet run** (Addendum A supersedes CPU pilot; note published activation rule hits `{(1,9),(1,18),(2,30)}`, superset of Fisher $\tau=100$) | Stage 0 screen + Stage 1 3-seed GPU OLMoE |
| Mechanism repairs large (3+ pt) SFT forgetting on Qwen | **Running on A100 node** | Paste A100 `RESULTS.md` once complete |
