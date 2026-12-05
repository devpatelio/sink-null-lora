## DAPO-Math · Qwen3-30B-A3B-Base · experts-only LoRA, equal params, alpha 32, lr 1e-4

![](results/dapo_eval.png)

| run | arm | α | seed | held-out DAPO: step 0 → 10 → 20 → 30 → last | AIME-24: step 0 → 10 → 20 → 30 → last |
|---|---|---|---|---|---|
| dapo_outer_r16_a16_s42 | shared-outer | 16 | 42 | 7.8 → 20.2 → 36.2 → 40.6 → 48.0 (step 60) | 0.0 → 5.0 → 14.2 → 19.2 → 20.0 (step 60) |
| dapo_outer_r16_s42 | shared-outer | 32 | 42 | 7.9 → 26.4 → 40.4 → 43.6 → 51.5 (step 60) | 0.0 → 12.5 → 16.7 → 20.8 → 25.0 (step 60) |
| dapo_outer_r16_s7 | shared-outer | 32 | 7 | 8.2 → 30.8 → 41.6 → 44.6 → 48.0 (step 60) | 0.0 → 10.8 → 21.7 → 20.0 → 19.2 (step 60) |
| dapo_perexp_r48n_a6_s42 | per-expert | 6 | 42 | 7.4 → 13.9 → 31.9 → 40.9 → 46.6 (step 60) | 0.0 → 1.7 → 8.3 → 18.3 → 20.8 (step 60) |
| dapo_perexp_r48n_s42 | per-expert | 32 | 42 | 7.6 → 39.6 → 43.4 → 48.0 → 54.4 (step 60) | 0.0 → 18.3 → 17.5 → 27.5 → 26.7 (step 60) |
| dapo_perexp_r48n_s7 | per-expert | 32 | 7 | 7.8 → 31.1 → 40.4 → 44.7 → 50.2 (step 60) | 0.0 → 13.3 → 18.3 → 20.8 → 21.7 (step 60) |
| dapo_shared_r768_a768_s42 | shared | 768 | 42 | 7.2 → 23.8 → 22.4 → 26.4 → 34.1 (step 60) | 0.0 → 4.2 → 3.3 → 5.0 → 17.5 (step 60) |
| dapo_shared_r768_s42 | shared | 32 | 42 | 7.8 → 13.2 → 24.8 → 36.3 → 45.1 (step 60) | 0.0 → 0.8 → 3.3 → 15.0 → 23.3 (step 60) |
| dapo_shared_r768_s7 | shared | 32 | 7 | 7.8 → 13.0 → 18.9 → 33.0 → 46.0 (step 60) | 0.0 → 1.7 → 4.2 → 10.8 → 19.2 (step 60) |

![](results/dapo_train_reward.png)

![](results/dapo_scale_matched.png)

## OLMoE LR sweep (seed 42)

![](results/olmoe_lr_sweep.png)

**lr 3e-05**

| arm | runs (seeds) | step 0 | step 50 | final step | final acc | RL gain | best acc (step) |
|---|---|---|---|---|---|---|---|
| shared | 1 (42) | 36.8 | 74.2 | 100 | 77.1 | +40.3 | 77.1 (100) |
| per-expert | 1 (42) | 36.8 | 76.0 | 50 | 76.0 | +39.2 | 76.6 (30) |
| shared-outer | 1 (42) | 36.7 | 75.1 | 100 | 75.7 | +39.0 | 76.2 (80) |

**lr 1e-04**

| arm | runs (seeds) | step 0 | step 50 | final step | final acc | RL gain | best acc (step) |
|---|---|---|---|---|---|---|---|
| shared | 1 (42) | 36.8 | 75.4 | 100 | 76.3 | +39.6 | 76.3 (100) |
| per-expert | 1 (42) | 36.8 | 76.3 | 50 | 76.3 | +39.6 | 77.4 (30) |
| shared-outer | 1 (42) | 36.8 | 75.9 | 100 | 78.4 | +41.6 | 78.4 (100) |

**lr 3e-04**

| arm | runs (seeds) | step 0 | step 50 | final step | final acc | RL gain | best acc (step) |
|---|---|---|---|---|---|---|---|
| shared | 1 (42) | 36.8 | 76.2 | 100 | 76.6 | +39.9 | 76.6 (100) |
| per-expert | 1 (42) | 36.8 | – | 40 | 72.9 | +36.1 | 74.1 (10) |
