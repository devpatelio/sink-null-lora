# Rank-6 per-expert LoRA: Bridge loop vs zero-padded grouped_mm (2026-12-01)

**Capture:** `runs/capture_rank6_perexp_r48n_s42`. Per-expert r48 normalized (rank 6 per expert), α 32, 4×H100,
EP 4 (32 local experts per rank).
- **Recorder:** `SKYRL_RECORD_EXPERT_SPLITS`. 63,296 adapter calls over steps 1–6 on trainer rank 0. **Every call took
  Bridge's per-expert loop** (`grouped=0`), because bf16 grouped_mm needs every matrix dimension to be a multiple of 8.
- **Shapes:** median 29k routed rows per call (about 900 per expert). The busiest expert gets about 4× the mean, and
  2.8% of experts are empty in a call.

**Replay:** `scripts/replay_rank_padding.py`, one H100 per logical rank.
- **Inputs:** 96 stratified real training-forward calls per projection.
- **Timed:** forward + backward (output, dX, dA, dB).
- **Compared:** a per-expert loop (`reference`, standing in for Bridge's loop) vs zero-padded grouped_mm (`padded`).

| logical rank | proj | loop median (ms) | padded median (ms) | speedup | total over 10,432 calls: loop → padded | max rel. L2 err (bf16) |
|---|---|---|---|---|---|---|
| 3 | fc1 / fc2 | 6.64 / 6.62 | 0.56 / 0.55 | 12.0× / 12.7× | 70 s → 6 s / 69 s → 5 s | 1.7e-3 / 2.0e-3 |
| **6** | fc1 / fc2 | 6.57 / 7.32 | 0.56 / 0.60 | **12.0× / 12.9×** | **71 s → 6 s / 75 s → 6 s** | 3.6e-3 / 3.0e-3 |
| 8 | fc1 / fc2 | 6.62 / 6.65 | 0.50 / 0.47 | 13.3× / 14.4× | 71 s → 5 s / 69 s → 5 s | 7.9e-3 / 7.6e-3 |
| 16 | fc1 / fc2 | 6.86 / 6.95 | 0.50 / 0.48 | 13.7× / 14.9× | 73 s → 5 s / 72 s → 5 s | 7.6e-3 / 6.2e-3 |

**Reading.**
- **Padding is nearly free.** Padded rank 6 costs about 10% more than native rank 8.
- **The loop costs about the same at every rank,** because it's dominated by kernel launches.
- **Rough per-step impact.** About 6.8 steps' worth of training-forward calls were recorded. That puts the adapter
  loop's forward+backward at about 21 s per step on rank 0, versus about 2 s padded. Against about 165–210 s per step,
  the saving is roughly 8–12% of the step.
- **Caveats on that estimate:**
  - It excludes the 42k no-grad (log-prob) forward calls, which would add more savings.
  - It may double-count forwards that are recomputed in the backward pass.
  - It uses the reference loop, not Bridge's exact code.
  
  The profiler traces (`profile/rank*_w0.pt.trace.json`, about 30 GB each) give Bridge's real kernel times. They
  haven't been parsed yet.

**Incident.** Profiling all 4 ranks produced about 30 GB of JSON per rank and pushed the node into host-RAM OOM. Ray's
memory monitor then killed workers across the whole node, including the PR re-run, which resumed from its step-20
checkpoint. Next time, profile 1 rank, or use `export_type=stacks`.
