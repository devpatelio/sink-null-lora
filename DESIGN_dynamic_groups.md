# Learning the adapter layout during RL: dynamic shared groups for MoE LoRA

Status: design notes for **after E4** (see [`README.md`](README.md) §3). Nothing here is implemented
except the routing logging that E2–E4 use.

## 1. The problem as a layout (topology) problem

For one MoE layer and projection, a **layout** has three parts:
- a partition π of the E experts into groups g₁ … g_G,
- a rank r_g for each group's adapter, and optionally
- which factors are shared (both factors, or outer only).

The budget is Σ_g r_g · (d_in + d_out) ≤ B, per layer or summed over layers. Today's three arms are
corner points of this space:

| layout | G | rank per group |
|---|---|---|
| shared | 1 | B |
| per-expert | E | B / E |
| G = EP prototype | number of EP ranks | B / G |

A **dynamic layout** changes π and r_g during GRPO through four moves:

| move | what it does | does the policy change? |
|---|---|---|
| **split** (unmerge) | copy a group's adapter into two children over a bipartition of its experts (Net2Net-style) | **no**: both children start identical, so outputs are unchanged |
| **merge** | replace two groups' adapters with one adapter, fitted by a load-weighted low-rank fit of both | yes; measure KL on a fixed probe set and reject large changes |
| **grow rank** | add rank slots, one factor initialized to zero | no |
| **shrink rank** | drop the smallest singular directions of a group's update | yes, bounded by the energy dropped |

Splits and grows add parameters. Merges and shrinks free them. Under a fixed budget, each split is paid
for by shrinks or merges elsewhere. This is the "merge, then unmerge at various points" view:
- the **merged state** is the shared adapter;
- **unmerging** is a function-preserving split;
- what to **track** is whatever predicts that a split, or a merge, will pay for itself.

## 2. What to track

### 2.1 Coverage (cheap, logged in E2–E4 from vLLM rollout routes)

- **Load:** tokens per expert and per group, each step.
- **Advantage mass:** |advantage|-weighted tokens. GRPO groups with identical rewards carry no signal.

These only tell you whether a group *can* get a clean gradient, not whether splitting helps.

Rough scale in our regime: about 512 trajectories × about 950 tokens per step, at 2 optimizer updates
per step. With top-8 routing over 128 experts, that's about 15k routed tokens per expert per update. So
an average expert is **not** starved at our batch size. Starvation is a question for cold experts, large
E or small batches. E2 measures how cold the cold experts are.

### 2.2 Split signal: the cross-term between subsets (the core quantity)

Let G_S be the gradient of the GRPO loss with respect to a group's adapter, restricted to tokens
routed to the experts in subset S.

- **Shared (merged) step:** with plain gradient descent and step η, splitting a group into S₁, S₂
  changes the first-order loss decrease from η‖G₁ + G₂‖² (shared) to η(‖G₁‖² + ‖G₂‖²) (split).
- **Gain from splitting:** the difference is −2η⟨G₁, G₂⟩. Splitting helps exactly when the two
  subsets' gradients **conflict**.
- **Prior work using this quantity:**
  - It's the same quantity as TAG's inter-task affinity for deciding which tasks train together.
  - It's the second-order idea behind *splitting steepest descent*, which splits a neuron along the
    most negative eigen-direction of its "splitting matrix".
- **It can be estimated without noise bias.** Estimate G₁ and G₂ from **disjoint prompt groups**, so
  their sampling noise is independent. Then E⟨Ĝ₁, Ĝ₂⟩ = ⟨G₁, G₂⟩. Estimates from the same completions
  share noise and are biased. This is the formal version of the proposal's "repeat across disjoint
  prompt groups" requirement.
- **Best bipartition.** Build the E×E per-layer Gram matrix K_ij = ⟨G_i^(half a), G_j^(half b)⟩,
  symmetrized, where each half is a disjoint set of prompts. The split of a group that maximizes
  −⟨G_S₁, G_S₂⟩ is a max-cut on K, approximated by the sign pattern of K's most negative eigenvector
  within the group. That's the splitting-matrix criterion, lifted from neurons to experts.
- **What K's shape tells us:**
  - **K close to rank-1 and positive:** experts agree, so global sharing is right and per-expert
    capacity is wasted.
  - **K block-structured:** a static grouping already captures most of the gain.
  - **K close to diagonal:** per-expert is right.
- **Measure in the full weight space, not the current adapter's coordinates.** Gradients with respect
  to a shared adapter only see conflict inside its current subspace. Instead, sketch each expert's
  gradient on ΔW, Σ_t δ_t x_tᵀ, with fixed random projections: (R₁ᵀδ_t)(x_tᵀR₂). This costs little,
  is comparable across experts, and works for experts that have no private adapter yet. It's the
  proposal's "common weight-space sketch".
- **Cost.** Grouped GEMMs already sort tokens by expert, so per-expert partial sums are segmented
  reductions. Run this on occasional probe batches, not every step.

### 2.3 Merge signal

Two groups are merge candidates when two things hold:
- their cross-term is reliably positive (they agree), and
- their adapters act similarly on their inputs (ACE uses CKA on a probe set).

The gain is the freed budget. The cost is the KL of the merged policy on the probe set, plus the
cross-term the two groups were exploiting.

### 2.4 Rank signal (within a group)

- **Grow** when the gradient's energy outside the group's current subspace stays high. This is
  DR-LoRA's growth idea, but driven by the RL gradient instead of routing frequency.
- **Shrink** when the update's spectral tail is small and stays small. GRPO shows spectral concentration
  on dense models, but measure it here rather than assume it.

## 3. Algorithm sketch (split–merge LoRA under a fixed budget)

1. **Start:** G = 1 (shared), at a rank below the budget to leave slack. Alternatively start at G = EP,
   which costs no extra communication.
2. **Every T steps**, between rollout and update, on a probe batch of fresh prompts split into two
   disjoint halves:
   1. per-expert weight-space sketches → cross-half K per layer;
   2. for each group, the best bipartition and its split gain (the cross-term), compared against a noise
      threshold estimated from the half-to-half spread;
   3. merge candidates and their predicted KL;
   4. rank grow/shrink scores.
3. **Pick moves** in a knapsack over gain per parameter, staying within budget. Apply them:
   - splits by copying;
   - merges and shrinks only if the measured KL on the probe set is below ε.
4. **Publish the new layout** to the rollout engine. With merged weights (`merge_lora=true`) this is just
   the next weight sync. Log the train-vs-rollout logprob gap and route agreement at that snapshot.

### Systems notes

- **Group placement and communication.**
  - Groups contained in one EP rank need no gradient communication.
  - Groups that span EP ranks can be kept replicated on EP ranks and reduced with one coalesced EP
    all-reduce. That costs the same as today's global shared adapter at equal budget.
  - Moving experts so groups sit on one rank would remove that all-reduce, but it conflicts with load
    balancing across ranks, because hot experts would pile up together.
- **Kernels.** Keep each group contiguous in the expert ordering, so execution is one grouped GEMM over
  G groups. That means fewer, larger GEMMs than per-expert (ACE reports 1.31–1.48× training speedup from
  this).
- **Compute reuse.**
  - For fc1, the shared `A·x` can be computed once per token per group rather than once per routed
    expert.
  - Grouping **co-activated** experts raises that reuse, so routing-based grouping has a systems
    benefit even if it's not the best grouping for accuracy.
  - fc2's input is expert-specific, so it gets no reuse.

## 4. Lightest validation path (after E4, in order)

| # | experiment | needs | decides |
|---|---|---|---|
| D1 | **Measure K.** Log cross-half weight-space gradient sketches for a few checkpoints of one shared run, and of one per-expert run | sketch logging in the Megatron backward pass. No new training: add it to a ~10-step run | Is K close to rank-1, block-structured or close to diagonal? Does it match co-activation clusters or EP blocks? Does it drift? |
| D2 | **Static groupings at fixed G** (4 and 8–16): K-clusters vs. routing co-activation clusters vs. EP-contiguous vs. **random** (key control) vs. load-balanced bin-packing | the grouped adapter (G = EP prototype, generalized to any expert → group map) | Does *which* experts share matter, beyond how many? If random ≈ K-clusters, dynamic grouping has nothing to learn |
| D3 | **Split-only dynamic,** starting at G = 1, with function-preserving splits | D1 sketches + copying | Does online splitting beat the best static layout from D2 at equal budget and GPU-hours? |
| D4 | Full split, merge and rank moves under the budget | merge, shrink and KL gating | Whether merges and rank moves add anything beyond splits |

Stopping rules:
- If D1 shows K close to rank-1 positive, stop: shared is right, and the project becomes a rank/scale
  study.
- If D2 shows random grouping ≈ structured grouping, stop: drop dynamic grouping and keep a static G.

## 5. How this differs from prior work (based on abstracts and summaries; full texts not read)

| work | what it does | difference from this design |
|---|---|---|
| **DR-LoRA** | grows per-expert rank (pre-allocated slots), scored by routing frequency × gradient importance; SFT | grows rank, never changes sharing topology |
| **EPnG** | prunes under-used experts' adapters and grows important ones, using router gate statistics, at fixed budget; SFT | per-expert reallocation driven by routing statistics, not gradients |
| **ACE** | consolidates functionally similar per-expert adapters (CKA) into higher-rank group-shared adapters, with grouped execution; SFT. Its full-sharing ablation underperforms per-expert | the closest prior work: a static, bottom-up merge. Here: top-down function-preserving splits plus merges, during RL |
| **SpawnLoRA** ("Routing Is Not Enough") | finds that interference comes from near-orthogonal gradients competing inside one adapter subspace, even when routing barely overlaps; spawns zero-initialized sub-adapters when contention is detected | evidence that gradient geometry, not routing, should drive splits; works inside experts rather than across them |
| **Dynamic expert clustering** (Zhu et al.) | periodically regroups experts by parameter and activation similarity, with a shared base per group plus low-rank residuals; pretraining MoE | shows periodic regrouping is workable; not LoRA, not RL |
| **MC-SMoE** | groups experts by router-logit similarity and merges them for compression | the routing-similarity grouping baseline for D2 |
| **TAG; splitting steepest descent** | gradient-affinity task grouping; neuron splitting along negative-curvature directions | theory behind the split criterion in §2.2 |
| **ESFT** | shows task routing concentrates on a small expert subset in fine-grained MoEs | supports measuring task-specific load (E2) before assuming imbalance |
| **R3** (router replay) | addresses train/rollout routing mismatch in MoE RL (on Qwen3-30B-A3B) | layout changes must keep that gap in check; we log it at every snapshot |
| **HydraLoRA / ALoRA** | shared A with multiple B (and the reverse); a follow-up argues the similarity of A comes from shared initialization | relevant to which factors to share (the shared-outer axis) |

**Gap this design fills:** none of these work in RL with GRPO. None treats the sharing topology as the
variable, with function-preserving split and merge moves. None decides splits from a noise-unbiased
gradient cross-term, and none accounts for EP placement.

Sources:
- [DR-LoRA (arXiv 2601.04823)](https://arxiv.org/abs/2601.04823v1)
- [EPnG (arXiv 2607.01789)](https://arxiv.org/pdf/2607.01789)
- [ACE (arXiv 2609.06072)](https://arxiv.org/pdf/2609.06072)
- [Routing Is Not Enough / SpawnLoRA (arXiv 2609.03150)](https://arxiv.org/pdf/2609.03150)
- [Dynamic expert clustering (arXiv 2510.02345)](https://arxiv.org/html/2510.02345v3)
- [MC-SMoE (arXiv 2310.01334)](https://arxiv.org/pdf/2310.01334)
- [TAG (arXiv 2109.04617)](https://arxiv.org/abs/2109.04617)
- [Splitting steepest descent (arXiv 1910.02366)](https://arxiv.org/abs/1910.02366)
- [ESFT (arXiv 2407.01906)](https://arxiv.org/abs/2407.01906)
- [R3 (arXiv 2510.11370)](https://arxiv.org/abs/2510.11370)
- [HydraLoRA (arXiv 2404.19245)](https://arxiv.org/html/2404.19245v2)
