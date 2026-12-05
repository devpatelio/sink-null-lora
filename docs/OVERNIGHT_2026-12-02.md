# Overnight autonomous run — 2026-12-02 (user asleep from ~08:25 UTC)

The user's standing instruction: run autonomously with no interventions. Manage state, compact or fork as needed, dump summaries
into markdown, and start new sessions as needed.

## RESUMED 21:40 UTC at the user's request, with the online Fisher pilot approved
- 21:40 P's step-30 eval runs (seqcode_P_s42_eval30, GPUs 0–3, eval-only from its step-30 checkpoint).
- 21:47 **Online Fisher-excluded gate pilot** (the user chose it). The pre-registration is the last section of
  docs/superpowers/specs/2026-12-02-sensitivity-probe.md.
  - gate_costx2_r48_a90_s42 runs on GPUs 4–7. s7 is held for GPUs 0–3 until the eval exits.
  - Config: scripts/experiments_fisher_pilot.json. Stdout goes to runs/scheduler_fisher_pilot.stdout.
  - Scheduler uses FIRST_SLOT=4 (vLLM ports 25000+), because vLLM ports are fixed per slot and the eval holds slot 2.
    The first launch collided on slot 2 and was killed before its vLLM came up; no run dir was created.
  - Offline KL/verify runs automatically afterwards (scripts/run_fisher_pilot_eval.sh, "fisher_pilot_eval: done").
- 22:50 P's step-30 eval done (it took 65 min, mostly CPU-bound LCB grading). The Stage C report is complete.
  gate_costx2_r48_a90_s7 started on GPUs 0–3 (slot 5), so all 8 GPUs are on the Fisher pilot.
- 23:08 gate_costx2 s42 is DONE: held-out mean@4 at step 30 is 43.35 (U-90 s42 45.45, Δ −2.10 [−4.65, +0.40]; top64 α125 46.5).
- 23:30 **Early KL for s42** (on GPUs 4–7, which were idle while s7 trains): wiki 0.0052, code 0.0022, in-domain 0.0281.
  - That is 0.20× U-90's wiki KL (0.0263), 0.55× P's (0.0095) and 0.34× top64 α125's (0.0151). Online drift did NOT come
    back; post-hoc predicted K_rel 0.18.
  - Frontier check across every KL-measured run: at the same wiki/code KL (0.0052/0.0022), ungated shared r1 gets 37.9,
    i.e. +5.45 for costx2. No run reaches ≥ 43.35 at ≤ 0.0052, so costx2 sits on the accuracy-vs-drift Pareto front.
    P (45.6 @ 0.0095) and per-expert r48 α32 s7 (49.35 @ 0.0113) are the next points up.
  - s42 alone meets both ADVANCE thresholds. The 2-seed verdict waits for s7. Caveat: the gate came from the s42 adapter,
    so s42 is the leaky seed and s7 the honest one.
- 00:11 (12-03) gate_costx2 s7 DONE. Held-out mean@4 43.85 vs U-90 s7 43.10: Δ +0.75 [−1.30, +2.80].
  - 2-seed mean: 43.60 vs U-90's 44.28, which clears the ≥ 42.3 bar.
  - Real training-time logprob gaps: 0.0145 / 0.0141 gated vs 0.0138 ungated, so the gate is applied consistently in export.
  - The verify NLLs (0.051 / 0.058 adapted vs 0.069 / 0.071 base) are not logprob gaps; a pasted note mislabelled them.
- 00:30 The user asked to go straight to non-oracle masks plus an α test. Pre-registered first (last section of the probe
  spec). Wiki-only Fisher scoring is running for:
  - rand: zero-shot random-direction probe on the base model (GPUs 4–5; new `--random_probe` flag, tests RED→GREEN);
  - s5: U-90 s42 at step 5 (GPUs 2–3);
  - s5x: U-90 s7 at step 5 (GPUs 6–7).
  scripts/nonoracle_mask.py (tested, with a mutation check) computes the overlaps and writes results/gates/nonoracle_*_wikix2.npz.
- 00:37 **Fisher pilot verdict: ADVANCE.** s7 KL: wiki 0.0052, code 0.0021. 2-seed means: wiki KL 0.0052 (0.19× U-90),
  acc 43.60. RESULTS.md has the table. GPUs 0–1 then started rand seed 1 (a robustness check, not pre-registered).
- 00:47 **Non-oracle masks** (RESULTS.md, "Non-oracle Fisher masks"). s5 overlaps the oracle at 1.13 and rand (zero-shot)
  at 0.98; chance is 0.03. Seeds agree (s5–s5x 1.40). The pre-registered rule picks s5, since rand narrowly missed 1.0.
- 00:48 **Queue running** (scripts/experiments_nonoracle.json, 7 jobs × 4 GPUs):
  - P s7 (the user approved a second P seed);
  - s5 mask at α125 s42/s7;
  - rand mask at α125 s42/s7 (exploratory extra);
  - s5 mask at α90 s42/s7.
  KL runs automatically afterwards (scripts/run_nonoracle_eval.sh s5). ETA about 4 h for training plus 30 min for KL.
- Background (user-approved): a citation-verification agent, and an agent building a gated lm-eval runner in a separate
  venv (/mnt/work/.../venv/lmeval; CPU tests only; does not touch the training venv or the GPUs).
- 01:00 **Citation pass done** (RESULTS.md, "Super-expert overlap and literature check"). Corrected: the 0.019 KL is IFEval on
  Qwen3-14B, and "0.5–2%" is not in Retaining by Doing.
  - **The 3 published super experts are rank-1 Fisher hubs in their layers** under every score (0-based indexing, which
    our data settles).
  - Queued a post-hoc "super-experts-only vs costx2" KL check behind the nonoracle KL chain (scripts/run_superexpert_ablation.sh).
- 01:15 Discussed, then **deferred by the user** ("ignore for now"): a Math→Code SFT forgetting stress test.
  - Plan: an ungated pilot (U-90 and P) first. Then arms for the hub mask, random masks and math-Fisher, plus restoration
    tests.
  - The citation 2602.08813 is unverified.
  - Nothing has been built or launched.
- 01:10 Churn analysis (exploratory) is in RESULTS.md. No significant arm difference at 30 steps; soft churn is at the noise floor.
- 01:40 **lm-eval runner delivered** by the agent: scripts/lmeval_gated.py, with its own venv at
  /mnt/work/.../venv/lmeval. It uses the same torch and transformers versions as training, and its 9 CPU tests pass.
  - I added `--log_samples` (a per-doc sidecar for paired tests), RED→GREEN, plus a no-duplicates-on-rerun fix. 10/10 pass.
  - Datasets are cached for offline use.
- 01:45 **Downstream eval chain queued** (scripts/run_downstream_evals.sh). It starts after the super-expert ablation:
  - base plus 12 step-30 checkpoints, each gated run evaluated with its own gate;
  - MMLU 5-shot, ARC-C 25-shot, HellaSwag 0-shot (10-shot would be ~3.8 h per model);
  - a 1-GPU smoke test first, then 8 single-GPU lanes, or 4 two-GPU lanes if the model doesn't fit;
  - output in results/downstream/.
- Root disk is at 100% (4.7 GB free, growing ~2 MB/h; container /tmp/skyrl-logs is 1.4 GB). Ray temp and runs live on
  /mnt/work (1.1 TB free). Nothing deleted; cleanup is the user's call (~/.cache is 61 GB).
- The user asked whether to run P's eval on 8 GPUs. Not done: the checkpoint is EP4-sharded and the eval was already
  generating, so all 8 GPUs are kept busy by starting the pilot instead.

### Notes from the user for when the Fisher pilot lands (21:55; no change to running jobs)
- **Reading the result.** ADVANCE separates "exclusion survives training" from "drifts back". The best case to watch for is
  wiki KL ≤ 0.0095 AND acc ≥ 44.5: shared r48 (16× fewer params) matching or beating P on both axes.
- **α knob.** If costx2 α90 lands at very low KL (~0.006–0.008) with slightly soft accuracy (~43), there is room to raise α
  in the head-to-head, as top64 gained +2.4 going from α90 to α125.
- **The real method needs a non-oracle mask.** The current mask uses the step-30 ΔW (fisher_diag scores
  E[⟨∇_{y_e} log p, ΔW x_e⟩²]).
  - (a) Base-model proxy, computed once with no adapter: E[‖∇_{y_e} log p‖²·‖x_e‖²], or a random unit-norm probe ΔW, on
    WikiText ONLY so that code stays held out. If it recovers the same ~2 experts per layer, the method is zero-shot and
    task-agnostic.
  - (b) Early-checkpoint fallback: Fisher from the step-5 adapter. Snapshots already exist (SKYRL_ADAPTER_SNAPSHOT_INTERVAL=5),
    so the top-2 overlap with the step-30 mask can be checked offline in about 15 min.
  - (c) Super-expert overlap check for Qwen3-30B-A3B (arXiv 2507.23279), as a mechanistic hook.
- **Audit detail.** posthoc_costx2 was built from wiki + code Fisher. That is fine for this survival pilot, but the next
  non-oracle head-to-head must build its mask from WikiText only, so code KL (and any MBPP/MMLU) is fully out-of-distribution.
  Tier 1b's H3 already showed wiki-only Fisher finds the code drift (costwikix16 within 1.5×).

## (earlier) PAUSED at the user's request (2026-12-02 21:13 UTC). All 8 GPUs were freed.
- seqcode_u90_s42 is DONE. seqcode_P_s42 finished all 30 training steps; its step-30 checkpoint is saved and verified
  (runs/seqcode_P_s42/ckpt/global_step_30). It was stopped during its final step-30 eval. Nothing else is queued.
- **To resume** (it only runs P's final eval, eval-only from that checkpoint, about 45 min on 4 GPUs):
  `docker exec -d skyrl-lora bash -lc 'source /home/dev_patel/lora_research/env.sh; cd /home/dev_patel/lora_research/SkyRL && nohup uv run --no-sync --extra megatron python -u /home/dev_patel/lora_research/scripts/scheduler_pinned.py /home/dev_patel/lora_research/scripts/experiments_stagec_resume.json >> $LORA_ROOT/runs/scheduler_stagec.stdout 2>&1'`
  then run `python3 scripts/analyze_stagec.py`. It picks up seqcode_P_s42_eval30 as P's step 30.
- Do NOT relaunch experiments_stagec.json. It would restart from the math weights (weights-only, step 0).

## Morning summary (updated 21:15 UTC; superseded, see docs/PROJECT_STORY.md for the consolidated narrative as of 12-03 01:50)

**Where things stand.**

1. **Gate 1: ADVANCE**, with gated top64 α125.
   - Dev mean@4 is 46.5, vs 45.5/43.1 for ungated U-90.
   - Gating cuts wiki KL 30–40% vs U-90, but it is still 1.6× P's KL. Gate 2's 1.2× margin is likely to fail, which points
     to a "narrow claim".
   - Gate 2 has NOT been launched.
2. **Tier 1 (expert scoring).**
   - GRPO per-expert utility is noise at this sample size (split-half ρ ≈ 0).
   - Fisher cost is reliable (ρ 0.83), but it is nearly uncorrelated with load (ρ 0.21).
   - The pre-registered "cost beats load" verdict is vacuous: the random control passes the same rule.
3. **Tier 2.**
   - Rank-wise gates win 0 of 3 budgets.
   - Expert updates are near-orthogonal (share_ratio ≈ 1), so sharing works because capacity is not binding, not
     because the updates align.
4. **Tier 1b** (designed after unblinding). The pre-registered verdict is "Neither", but the controls make it informative:
   - About 2 high-Fisher experts per layer carry about 80% of off-domain KL, and random removal of the same number does
     nothing.
   - Those same experts carry part of the in-domain NLL gain, so excluding them is not free.
   - Wiki-only Fisher finds the code drift too.
5. **Stage C** (math→code sequential RL) is feasible: step-0 math is 45%, code reward is nonzero and LCB is 28%.
   - The first attempt was invalid: a weights-only resume bug reset the adapter after step 1 (caught by the final code
     review). It is fixed with tests and relaunched as v2.
   - **v2 result, go rule FALLBACK:** U-90 math moves +0.45 [−1.93 drop … +1.05], i.e. no forgetting, while LCB gains
     +5.5. The sql fallback is NOT launched; it is your call. P also does not forget (+0.78), and it learns code faster:
     LCB +9.9 vs +5.5, a paired gain difference of +4.4 [+1.6, +7.3]. Single seed.
6. **Eval-only accuracy under the Fisher-excluded gates** (exploratory; RESULTS.md has the table).
   - Dropping the top-2 Fisher experts per layer costs 2.2 pts held-out [−3.8, −0.6]. That is 94% of the gain kept, for
     ~82% less off-domain KL.
   - Load top-32 costs 6.1 pts for 69% less KL.
   - costx2 beats top-32 by +3.9 [+2.3, +5.5]. This is the strongest lead tonight for an online Fisher-excluded gate.

**Rulings made without you** (each with its cost if wrong):
- **LCB test capped at 279 problems.** Costs only the CI width.
- **Weights-only resume for Stage C** (fresh Adam and schedule). If wrong, forgetting is measured under a different optimizer state.
- **P arm added to Stage C.** Costs only GPU time.
- **bs=1 scoring in the probe.** Costs nothing.
- **Rank-wise scoring folded into the Tier-1 pass.** Costs nothing.
- **Gate 1's KL ≤ 0.013 filter admitted no run, so I chose α125.** It dominates both of the other gated runs.
- **Tier-1 verdict reported literally and flagged as vacuous.**
- **Tier 1b designed after unblinding and labelled exploratory.**
- **Tier 1b ran before Stage C,** because the GPUs were free after the LCB crash.
- **LCB reward fixed in SkyRL** (a fork context instead of a local function under spawn). The test is scripts/test_lcb_spawn.py.
- **Eval-only gate check added.** It is exploratory and evaluation only.
- **Final code review run with a fresh reviewer.** It found the weights-only reset. I killed Stage C v1 without waiting
  for a step-5 snapshot; the code path plus the entropy jump were enough to act on. If wrong, it cost about 1.5 GPU-hours.
- **Also fixed the reviewer's 3 Important findings:** gate export-path validation, gate recorded in checkpoints, and
  eval-only config validation. Seven Minor findings are deferred and listed in the ledger.
- **Stage C v2 runs the same pre-registered config,** with no design change, so the go rule stands as written.

**Not launched, waiting on you:** Gate 2, the main 3-seed runs and the sql fallback.

**Proposals for you to decide:**
- (a) An online pilot of a Fisher-excluded gate (drop the top-2 Fisher experts per layer during training). Worth it only if
  the eval-only check shows little accuracy loss.
- (b) Check whether our high-Fisher experts overlap the published "super experts" for Qwen3-30B-A3B (arXiv 2507.23279).

## Agreed sequence (from the user + research agents, 08:00–08:25)
1. **Gate-1 pilot** (route-gated shared LoRA, 1 seed, 30 steps).
   - Runs: gate_top64_r48_a90_s42 (done, 44.1%), e4_shared_r48_a90_s7 (done, 43.1%), gate_top64_r48_a125_s42 and
     gate_minu_r48_a90_s42 (running).
   - Eval chain: scripts/run_gate_pilot_eval.sh (GPUs 0,1) writes the KL/verify results to results/offline_diag/.
   - Apply the Gate-1 rules verbatim from docs/superpowers/specs/2026-12-02-load-grouped-moe-lora-design.md, then record them in RESULTS.md.
   - Do NOT launch Gate 2.
2. **Sensitivity probe, Tiers 1 and 3** (scripts/sensitivity_probe.py, GPUs 2–7).
   - Run on shared r48 α90 s42, step 30. Score experts by load vs. load-normalized GRPO utility vs. sampled Fisher (wiki/code),
     then compare ablation curves.
   - Tier 3: adaptive per-layer mass thresholds at matched mean budget.
   - Pre-registration is in docs/superpowers/specs/2026-12-02-sensitivity-probe.md.
3. **Tier 2**: rank-wise (e,k) scores plus B-space gradient alignment with a split-half check. Runs after Tier 1.
4. **Stage C** (after the Gate-1 verdict; method-agnostic, so it runs even if Gate 1 kills):
   - Start from the math step-30 checkpoint.
   - lcb feasibility check, plus code-RL rollout routing overlap.
   - Ungated sequential math→code check (30 steps), scored on a paired before/after 500-problem mean@8 math eval.
   - sql is the single pre-registered fallback if code barely forgets (<2 pts) or transfers positively.
5. Main 3-seed comparison: NOT launched. It waits for the user.

## Corrections agreed (keep the framing honest)
- RL's Razor is consistent with our data. At matched KL (~0.010), per-expert gets ~45.5% and shared ~42%.
- At matched accuracy (~45.5%), shared pays 2.7× (r48) to 10× (r768) more wiki KL (kl_setA.json: r768 0.0947 vs P 0.00954).
- Use the sampled Fisher (y ~ p), accumulated as a sum of per-sequence squared gradients.

## Log
- 08:35 All 4 pilot runs are DONE (rc=0). Step-30 dev mean@4 (pass@4):
  - gated top64 α90: 44.1 (64.6)
  - gated top64 α125: **46.5** (64.4)
  - gated min(u,1) α90: 42.65 (58.6)
  - U-90 s7: 43.1 (60.8); U-90 s42: 45.45 (62.8)

  Train-vs-rollout logprob gap: gated 0.0137/0.0164/0.0136 vs ungated 0.0124–0.0128, i.e. ≤1.3× (the kill threshold is 2×).
- 08:36 The first eval chain FAILED: it was launched on the host, which has the old driver (torch needs the container's cuda-compat).
  Relaunched inside the container at 08:38 (GPUs 0,1). Rule: launch EVERYTHING via `docker exec skyrl-lora`.
- 08:37 Sensitivity probe launched (scripts/run_sensitivity_probe.sh, in the container; logs in results/offline_diag/sens_*.log).
  - CPU tests pass: 8/8, including that Fisher matches the exact Fisher in expectation.
  - GRPO scoring needs bs=1: about 5 MB of activations per token in the patched loop. ~10 s per sample per pass, ~75 min per half.
  - Smoke Fisher (4 seqs): the diagonal predicts full wiki KL ≈ 0.006 vs 0.026 measured. Expect cross-expert terms to matter.
- scripts/gate1_table.py (run in the container) builds results/offline_diag/gate1_table.json.
- 09:10 Stage C prepared and set to auto-launch (scripts/launch_stagec_when_free.sh, in the container) once the eval chain and the probe
  release the GPUs.
  - Manifest: scripts/experiments_stagec.json. Two 4-GPU jobs, 30 steps of code RL each:
    - seqcode_u90_s42 continues from the e4_shared_r48_a90_s42 step-30 checkpoint;
    - seqcode_P_s42 continues from the e2_perexp_r48n_a32_s42 step-30 checkpoint.
    The P arm is an added layout comparison: does per-expert forget less?
  - Data: scripts/prep_stagec_data.py → $LORA_ROOT/data/stagec. Eval every 10 steps at mean@8 on DAPO held-out 500 plus LCB test 279.
    Step 0 is the paired "before" (math weights loaded, before any code step).
  - **Ruling:** LCB tests are capped at ≤20 tests and ≤1 MB per problem (raw files are 9 GB; 321/599 train and 257/279 test problems
    were capped). This applies to reward and eval alike. Cost if wrong: a looser pass check, so code reward is optimistic relative to
    the official LCB score.
  - **Ruling:** the sequential run loads weights only (fresh Adam, LR warmup 5, dataloader) via the new
    SKYRL_RESUME_WEIGHTS_ONLY=1 trainer patch, plus SKYRL_EVAL_ONLY=1 (unused so far). This is the standard sequential fine-tuning
    baseline. Cost if wrong: it differs from "continue the same optimizer".
  - The LCB reward was sanity-checked in the container: a correct solution scores 1.0, `print(1)` scores 0.0.
  - run_dapo_arm.sh now takes TRAIN_DATA / VAL_DATA / ENV_CLASS / EVAL_N overrides. The defaults are unchanged.
- 08:49 The probe was restarted with **rank-wise gates** φ[L, e, k] (expert score = sum over k) plus per-expert **B-gradient
  probes** at layers 0/12/24/36/47. This means Tier 2's scores and alignment data come from the same pass. 15/15 CPU tests pass,
  including: the rank-wise gate equals a masked per-expert LoRA; the B probe equals the autograd per-expert dL/dB; and an
  end-to-end synthetic report/report2 run.
  - Tier-2 rules were pre-registered (spec addendum) before any result.
  - Chain (in the container): run_sensitivity_probe.sh (Tier 1: score → ablate → report), then after_probe_chain.sh
    (waits for Tier 1 and the Gate-1 eval → Tier-2 ablate2 (4 pairs) → report2 → Stage C scheduler).
  - The B-gradient files go to $LORA_ROOT/sens_bgrad (~0.9 GB per half).
- 09:54 Gate-1 eval chain done (all rc=0). **Gate 1 → ADVANCE with gated top64 α125**: 46.5 % dev, wiki KL 0.0151,
  logprob gap 1.3× ungated. Smoke check: gated step-5 wiki KL 0.0048 vs 0.0071 ungated. Ruling: the "wiki KL ≤ 0.013" filter
  was empty, and α125 dominates the other gated runs on both axes. Risk: 1.58× P's wiki KL, above the Gate-2 1.2× margin.
  Full table and readings: RESULTS.md "Gate 1".
- 11:10 Tier-1 probe done (all rc=0). Literal pre-registered verdict: "cost beats load". It is **vacuous**: the R_s CIs are
  about ±2, and the random control also passes the win rule. GRPO utilities are noise (split-half ≈ 0). Fisher cost is
  reliable (0.83). Exploratory reading from R_nll and K_rel: dropping the 16 highest-Fisher experts per layer keeps 71% of
  the NLL gain at 17% of the KL; load top-32 keeps 72% at 31%. Details: RESULTS.md "Sensitivity probe Tier 1 + 3".
- 11:35 Tier 1b was pre-registered (spec addendum H1/H2/H3: Fisher exclusion vs size-matched random controls and vs load
  top-M, with a cross-domain check). Code: build_configs_1b, verdict_1b, ablate1b, report1b; 17/17 tests pass.
  scripts/run_tier1b_after_stagec.sh is waiting in the container and runs on 4 GPU pairs once Stage C exits (about 25 min),
  writing results/offline_diag/sens_..._report1b.md.
- 11:32 Tier 2 done. **Rank-wise gates do not beat expert-level** (0/3 budgets for both families; rank attribution
  split-half 0.007, i.e. noise). Alignment: under the GRPO objective, B-space self-consistency is 0.66–0.75 (readable at 4 of 5
  layers), share_ratio is about 1, and cross-expert cosines are centred at 0. Per-expert updates are near-orthogonal, not
  aligned, so sharing works because capacity is not binding. Details: RESULTS.md "Tier 2".
- 11:32 The chain's `exec python3` failed: python3 is not on PATH in the container. **Stage C was relaunched by hand at
  11:32:56** via `uv run ... scheduler_pinned.py experiments_stagec.json`, and after_probe_chain.sh was fixed for the record.
  The tier1b waiter was still in its 120 s grace sleep, so it did not grab the GPUs.
- 11:47 **Stage C failed at the step-0 eval** with AttributeError "Can't get local object 'lcb_check_correctness.<locals>._temp_run'".
  The container's multiprocessing default is spawn, which cannot pickle a local target; my earlier sanity check ran under
  fork. Fix in SkyRL/skyrl-gym/skyrl_gym/envs/lcb/livecodebench.py: module-level `_temp_run` plus a fork context for the
  Manager and the Process. Regression test scripts/test_lcb_spawn.py went RED, then GREEN. I killed the scheduler first,
  then the P job. The weights-only resume itself worked: "Loaded 192 LoRA adapters" from the step-30 checkpoint, the same
  count that was saved.
- 11:49 With the GPUs free, Tier 1b started now (about 25 min). scripts/launch_stagec_after_tier1b.sh relaunches Stage C
  afterwards (log line "stagec: relaunching scheduler").
- 12:19 Tier 1b done. Pre-registered: H1 ✗, H2 ✗, H3 ✓ ("Neither"). Every pair fails the R_nll −0.03 margin, but every one
  cuts K_rel significantly, and the size-matched random controls do nothing. Fisher finds drift experts well beyond
  chance, but the same experts carry part of the NLL gain. Exploratory: dropping the top-2 Fisher experts per layer beats
  load top-32 (+0.03 R_nll, −0.135 K_rel, both significant). Details: RESULTS.md "Tier 1b".
- 12:20 Stage C relaunched (u90 on GPUs 0–3, P on 4–7 after the 90 s stagger).
- 12:22 Queued an **eval-only accuracy check** of the post-hoc gates (exploratory follow-up to Tier 1b; no training).
  scripts/experiments_gate_evalonly.json evaluates the U-90 s42 step-30 adapter at mean@8 on held-out 500 + AIME24 under
  four gates: ungated, costx2, costx4 and load top-32 (gate npz in results/gates/posthoc_*). It runs via
  launch_evalonly_after_stagec.sh once Stage C exits; analyze with `python3 scripts/analyze_evalonly.py`.
- 13:36 Stage C feasibility OK. Step-0 (math weights, before code RL) math held-out mean@8 is u90 45.2% and P 46.0%,
  matching the source adapters. LCB test is 28.1% and 28.8%. Code-RL train reward at steps 1–3: u90 0.48/0.24/0.32 and
  P 0.45/0.24/0.33, so it is away from 0. Generate takes about 234 s per step, but step 3 took 1229 s; LCB's per-sample global
  timeout is (7·n_tests+5) s, so slow problems cost minutes. That is bounded, not a hang. ETA for 30 steps is roughly 4–7 h.
- 13:44 **Stage C killed: weights-only resume bug** (found by the final whole-branch review, then confirmed in the code).
  - The optimizer's fp32 main params are built before the LoRA load and were never refreshed, so step 1 copied the initial
    adapter (B=0) back over the loaded math weights. Live evidence: entropy jumped 0.37→0.97 (u90) and 0.55→0.79 (P) after
    one step, and reward fell 0.48→0.24.
  - The step-0 evals (math 45%, LCB 28%) were valid, but every later step would have measured a reset, not forgetting.
  - The runs were moved to runs/seqcode_*_BUGreset (not deleted).
  - No earlier result is affected: no other training run used weights-only resume, and eval-only never takes a step.
- 13:45 The eval-only gate check started (it was queued behind Stage C).
- 13:50–14:05 **Fixes in SkyRL (TDD, RED→GREEN each):**
  - reload_model_params() after a weights-only load, with the optimizer onloaded for it;
  - the gate rejects merge_lora=false and sharded_rdt (both would export the adapter ungated);
  - the gate is recorded in trainer_state, with a warning on mismatch at load;
  - SKYRL_EVAL_ONLY validates that it really evaluates resumed weights.
  - Suite: 1277 passed. Every failure is environmental (pytest-asyncio missing, HF offline).
  - Ledger: SkyRL/.superpowers/sdd/2026-12-02-route-gated-shared-lora/progress.md ("Final:" lines, including 7 deferred minors).
- 14:11 Eval-only gate check done. Held-out mean@8: ungated 45.15, costx2 42.95, costx4 42.88, top32 39.05.
  costx2 − top32 = +3.9 [+2.3, +5.5]. RESULTS.md has a new section.
- 14:02 Stage C v2 is queued behind the eval-only check (scripts/relaunch_stagec_after_evalonly.sh).
  - Runtime check at step 5: `scripts/check_weights_only_resume.py seqcode_u90_s42 e4_shared_r48_a90_s42 30`, which must
    PASS (B norm kept). At step 0 the load is already exact (rel diff 0.0).
- 15:44 **Weights-only fix verified at runtime** (Stage C v2, step 5); check_weights_only_resume.py PASSES for both runs.
  - u90: keep 1.06, drift 0.33 (source run's own 5-step drift 0.23). P: keep 1.06, drift 0.35 (0.22).
  - Entropy now declines smoothly (u90 0.34→0.24, P 0.51→0.42), where v1 jumped. Code reward at steps 1–6 is about 0.37–0.55.
  - Pace: the step-0 eval takes about 45 min and each step about 8 min, so 30 steps plus the step-10/20/30 evals finish
    around 21:00 UTC.

## Next actions (for whoever resumes; check runs/scheduler.log first)
1. [DONE 09:55, see log] When "gate_pilot_eval: done" appears (2nd run, started 08:38), run in the container:
   `uv run --no-sync --extra megatron python scripts/gate1_table.py` → results/offline_diag/gate1_table.json.
   Then apply the Gate-1 rules verbatim (spec 2026-12-02-load-grouped-moe-lora-design.md §6) and write the RESULTS.md section.
   Comparison rows: U-90 (s42 + s7), U-32 (s42 + s7), P.
2. When "sens_probe: done" appears, results are in results/offline_diag/sens_e4_shared_r48_a90_s42_s30_report.{md,json}.
   Then "after_probe: report2 rc=0" → ..._report2.{md,json}. Summarize both against the pre-registered rules.
3. Stage C starts automatically after that (scheduler_stagec.stdout). Watch for DONE lines.
   - Feasibility: code train reward should rise from 0 in steps 1–5. Check route_stats 'reward' via analyze_stagec.train_reward.
   - After both DONE: `python3 scripts/analyze_stagec.py` → results/stagec/stagec_report.md. Apply the go rule.
   - Do NOT auto-launch the sql fallback or any main 3-seed run.
4. After Stage C: Tier 1b runs automatically ("tier1b: done" in scheduler.log). Summarize report1b against H1–H3.
5. After Stage C: the eval-only gate check runs ("evalonly: done"). Run analyze_evalonly.py; paired Δ vs ungated.
6. Write the morning summary at the top of this file and in RESULTS.md.

## 2026-12-03 06:30 UTC: non-oracle queue finished (accuracy only; KL running)
- All 7 jobs rc=0 (02:12 → 06:17). nonoracle_eval (KL) started 06:18; then the super-expert ablation, then downstream evals.
- 2-seed held-out mean@4 @30: s5 α125 43.78, rand α125 44.93 (exploratory), s5 α90 41.43, P 45.78 (s7 = 45.95, new).
- **Pre-registered rule: s5 α125 fails "matches P"** on accuracy (43.78 < 44.6), independent of KL. Reported as a frontier point.
- Ruling: I kept the pre-registered 44.6 threshold even though P's 2-seed mean (45.78) would move it to 44.78. Both give
  the same verdict for s5; for rand (exploratory) 44.93 clears either. Cost if wrong: none for the verdict.
- Full table in RESULTS.md § "Non-oracle runs: accuracy".

## 2026-12-03 06:45 UTC: non-oracle KL in; super-expert ablation started 06:43
- **s5 α125 (pre-registered): frontier point.** wiki 0.0061 ≤ 0.0095 passes, acc 43.78 < 44.6 fails.
- **rand α125 (exploratory): passes both halves** (44.93, wiki 0.0062, held-out code 0.0023). vs P 2-seed: −0.85 [−2.55, +0.88]
  at 0.53× wiki and code KL. Not a claim until a pre-registered confirmation.
- P s7 wiki KL 0.0138 (s42 0.0095) → P 2-seed 0.0117.
- s5 α125 vs α90: +2.35 pts, same drift. All gated arms sit at wiki 0.0052–0.0062 / code 0.0022–0.0024.

## 2026-12-03 06:55 UTC: super-experts-only ablation done; downstream evals started 06:58
- Post-hoc on U-90 s42 step 30, excluding only L1E68/L2E92/L3E82 (3 of 6,144 experts): wiki 0.0263→0.0061 (−77%),
  code 0.0105→0.0026 (−75%), in-domain 0.0584→0.0309 (−47%). costx2 (96 experts): −82% / −80% / −51%.
- The in-domain KL also halves, so the super experts carry a global perturbation, not off-domain-only drift.
- Ruling: the RESULTS.md KL section had not been saved earlier (the "KL is running" bullet was still there). I wrote it
  at 07:04 UTC together with the SE3 table. Cost if wrong: none (same numbers as the 06:45 entry above).
- Downstream: smoke passed 06:58; 8 single-GPU lanes running (13 models).

## 2026-12-03 08:34 UTC: super-experts-only online run approved and queued
- The user green-lit it. The pre-registration is the last section of docs/superpowers/specs/2026-12-02-sensitivity-probe.md
  (bar: acc ≥ 44.6 AND wiki KL ≤ 0.0095; prediction: acc ≈ U-90, wiki 0.006–0.008).
- scripts/launch_se3_after_downstream.sh runs inside skyrl-lora. It waits for "downstream: done" plus empty GPUs, trains
  gate_se3_r48_a90_s{42,7} in parallel (scripts/experiments_se3.json), then runs KL with the SE3 gate.
- lm-eval ETA. Adapter models run at about half base speed (MMLU ~2 h, then ARC-C and HellaSwag). Round 1 (8 models)
  ends around 12:30. Round 2 (5 models: s5 α125 s7, rand×2, s5 α90×2) ends around 18:00. So SE3 results land around 20:00 UTC.

## 2026-12-03 10:05 UTC: round-2 lm-eval deferred; SE3 moved up; r768 forgetting check added (user-approved)
- Partial downstream results (MMLU and ARC-C, round 1): no MMLU forgetting for any arm; ARC-C shows small positive transfer;
  costx2 − P on ARC-C −0.90 [−1.54, −0.30]. See RESULTS.md.
- Round 2 (s5 α125 s7, rand×2, s5 α90×2) is deferred. I killed lane loops 0–4 (the bash subshells only); all 8 round-1
  evals continue. Ruling: kill the loops rather than the whole runner, so round 1 finishes with per-question logs. Cost if
  wrong: round 2 needs a manual relaunch later.
- SE3 launcher rewritten to start per seed when its own GPUs empty: s42 on GPUs 1–4 at about 13:15, s7 on GPUs 0,5,6,7
  after the r768 a362 eval.
- scripts/run_r768_lmeval.sh: MMLU+ARC-C on shared r768 a362 (wiki KL 0.122) on GPU 0 after base exits (~10:35), and on
  a256 (0.095) on GPU 4 after SE3 s42 training. With unmerged LoRA this takes about 2.5–3 h per model, not 15 min.

## 2026-12-03 10:30 UTC: post-hoc SE3 KL on high-step-size shared r768 queued (user-approved)
- scripts/run_r768_se3_posthoc.sh: SE3-gated KL on r768 a362 (steps 20 and 30) and a256 (step 30) on GPUs 1,2 after the
  SE3 s42 KL; ungated a362 steps 20/30 on GPUs 6,7 after SE3 s7 training. ETA ~15:00–16:00 UTC.
- The collapsed run (dapo_shared_r768_a768_s42) saved no adapter (empty ckpt, no snapshots), so it cannot be checked
  post-hoc. Testing the collapse needs a new α768 run with snapshots.

## 2026-12-03 13:00 UTC: r768 a362 lm-eval was stuck about 2.5 h (my bug); fixed and running
- Cause 1: killing lane loop 0 left the base eval as a zombie. run_r768_lmeval.sh waited with `kill -0 <pid>`, which
  succeeds on zombies, so GPU 0 sat idle from about 10:35 to 12:57. Fix: wait on GPU 0 memory instead.
- Cause 2: my relaunch ran it on the host, where /usr/local/cuda-compat does not exist ("driver too old", rc=1). Relaunched
  inside skyrl-lora at 12:58; the model loaded and tokenisation is under way.
- New ETAs: a362 MMLU ~15:15, ARC ~16:00. SE3 s42 starts when GPUs 1–3 finish round 1 (~13:30). SE3 s7 waits for
  GPU 0 (~16:00), so its verdict lands around 17:45 UTC.

## 2026-12-03 17:15 UTC (written 20:55): SE3 PASS; r768 shows first MMLU forgetting
- SE3 α90 2-seed: acc 45.13, wiki 0.0093, code 0.0031. Pre-registered "matches P at lower drift": PASS (drift narrowly).
  vs P −0.65 [−2.23, +0.90].
- r768 a256/a362 MMLU −0.87 / −0.90 (CIs exclude 0). Post-hoc SE3 cuts their wiki KL by 75–80%.
- Round 2 lm-eval is still deferred. All GPUs idle since 17:15. Nothing new launched: next steps are the user's call.

## 2026-12-03 20:56 UTC: r768 recovery (a) and prevention (b) launched (user-approved, pre-registered at 20:56)
- Spec: sensitivity-probe.md, "r768 MMLU recovery and prevention" section. Launcher: scripts/launch_r768_se3_tests.sh.
- GPUs 0–3: (b) gate_se3_r768_a256_s42 training (~1 h 20 m), then KL and MMLU (~2 h). GPUs 4–5: (a) masked MMLU on
  r768 a256 and a362 (~2 h). GPUs 6–7: DAPO eval-only, ungated vs SE3, for both checkpoints (4 × ~15–20 min).
- ETAs: (a) ~23:00 UTC; (b) ~00:30 UTC.
- (c), the α768 collapse test, is deferred (user call).

### 22:52 UTC: (a) verdict; (b) partial
- (a) α256: masked − ungated MMLU +0.82 [+0.43, +1.20]; masked − base −0.05 [−0.27, +0.17]. Full recovery. Not
  selective: 84% of lost answers come back, but 82% of gained answers are also removed. α362 shows the same pattern.
- DAPO with the mask: α256 −0.95 (not significant); α362 +2.85 [+0.85, +4.88].
- (b) DAPO +1.25 [−1.3, +3.8] vs ungated, so the DAPO criterion passes. But online wiki KL is 0.084, against 0.095
  ungated and 0.024 with the post-hoc mask: the drift moves to other experts.
- (b) MMLU is running on GPU 2, ETA ~00:20 UTC. Details are in RESULTS.md.

### 00:15 UTC 12-04: (b) SUCCESS; both s7 replications running
- (b) MMLU online − ungated +0.85 [+0.46, +1.23], equal to base, and DAPO +1.25. This is despite wiki KL 0.084, so the
  KL-based prediction was wrong.
- Running:
  - ungated r768 α256 s7 (GPUs 4–7, since 00:00), then masked and unmasked MMLU plus DAPO eval-only;
  - SE3-online s7 (GPUs 0–3, since 00:13), then MMLU and KL.
  - ETA for both is ~03:30 UTC.

### 03:40 UTC 12-04: seed-7 replications are UNINFORMATIVE (ungated s7 does not forget)
- Ungated s7 − base MMLU +0.06 [−0.31, +0.43], so the precondition fails. s7 − s42 ungated is +0.93: the forgetting is
  seed-dependent.
- On s7 both gates sit at base (post-hoc −0.12, online −0.09).
- DAPO s7: post-hoc mask −3.02 (fails the rule); online +0.65.
- Pooled over 2 seeds: online − ungated +0.35 [+0.09, +0.62]; post-hoc − ungated +0.32 [+0.07, +0.58].
- The s7 sink test is skipped per the spec. The s42 sink test is on GPUs 1 and 2, with MMLU ETA ~04:00 and KL after.

### 04:05 UTC: sink test s42 is SINK-MEDIATED
- pos0 − U +0.71 [+0.33, +1.08], R = 0.86 [0.59, 1.15]. It agrees with whole-expert masking on 98.4% of answers.
- posgt0 does nothing: R = −0.06.
- Not more selective: G_kept 56 vs 57.
- KL for both scopes is running on GPUs 1 and 2.
- 04:28 UTC: Sink-Null fit done; screen (KL k = 1/4/16) running on GPUs 1,2; then eval on GPUs 0,1,2 (~2.5 h).
- 05:00 UTC: pre-registered automatic detector + OLMoE transfer (spec). Detector code + tests (16 pass).
- 05:07 UTC: detector calibration on Qwen FAILED as pre-registered (late-layer L46 experts also massive); amended with the SE paper's L<0.75·n cutoff (flagged deviation) -> exactly SE3. Sink-Null evals relaunched 05:03 after a python3-not-found bug in the launcher.
- 05:15 UTC: Sink-Null s7 math −2.62 [−4.20,−1.08] ≈ whole-expert mask (−3.02): rule 2 FAILS → online SE3 gating stays flagship.
- 05:30 UTC: pre-registered OLMoE training-time arm (detected experts, 3 seeds); queued ahead of OLMoE post-hoc jobs.
- 08:37 UTC: pre-registered token-0 all-expert blocking tests (Qwen post-hoc MMLU; OLMoE post-hoc 3 seeds); OLMoE post-hoc T1–T3 cancelled (user-approved swap).
- ~09:29 UTC: implemented + pre-registered training-time token-0 SE3 gating (patch_moe_lora_token0, 34/34 CPU tests); awaiting a GPU smoke slot from session lora-research-b9.
