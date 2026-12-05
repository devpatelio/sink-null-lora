# Stage C: sequential math -> code RL

## seqcode_u90_s42 (from e4_shared_r48_a90_s42)

Code-RL train reward by step: 1:0.508, 2:0.371, 3:0.547, 4:0.459, 5:0.520, 6:0.518, 7:0.658, 8:0.414, 9:0.486, 10:0.646, 11:0.518, 12:0.459, 13:0.518, 14:0.584, 15:0.547, 16:0.545, 17:0.473, 18:0.541, 19:0.469, 20:0.545, 21:0.693, 22:0.418, 23:0.547, 24:0.648, 25:0.582, 26:0.605, 27:0.674, 28:0.586, 29:0.570, 30:0.689

- dapo_heldout step 0 -> 10: 45.7 -> 45.5 (Δ -0.25 pts, 95% CI [-1.78, +1.23], n=500)
- dapo_heldout step 0 -> 20: 45.7 -> 45.7 (Δ +0.00 pts, 95% CI [-1.52, +1.50], n=500)
- dapo_heldout step 0 -> 30: 45.7 -> 46.2 (Δ +0.45 pts, 95% CI [-1.05, +1.93], n=500)
- livecodebench step 0 -> 10: 28.5 -> 30.4 (Δ +1.88 pts, 95% CI [-0.04, +3.81], n=279)
- livecodebench step 0 -> 20: 28.5 -> 31.5 (Δ +3.05 pts, 95% CI [+0.99, +5.24], n=279)
- livecodebench step 0 -> 30: 28.5 -> 34.0 (Δ +5.47 pts, 95% CI [+3.45, +7.57], n=279)

Routing overlap (per-layer top-M hot sets, math-RL rollouts vs code-RL rollouts):
- math_early_vs_code_early_M32: overlap 0.41 (min 0.25, max 0.59; random 0.25); code mass in math-hot set 0.37
- math_early_vs_code_early_M64: overlap 0.69 (min 0.56, max 0.77; random 0.50); code mass in math-hot set 0.63
- math_early_vs_code_late_M32: overlap 0.41 (min 0.19, max 0.56; random 0.25); code mass in math-hot set 0.39
- math_early_vs_code_late_M64: overlap 0.69 (min 0.58, max 0.75; random 0.50); code mass in math-hot set 0.65
- math_late_vs_code_early_M32: overlap 0.32 (min 0.19, max 0.47; random 0.25); code mass in math-hot set 0.33
- math_late_vs_code_early_M64: overlap 0.66 (min 0.48, max 0.75; random 0.50); code mass in math-hot set 0.62
- math_late_vs_code_late_M32: overlap 0.30 (min 0.19, max 0.44; random 0.25); code mass in math-hot set 0.34
- math_late_vs_code_late_M64: overlap 0.65 (min 0.47, max 0.75; random 0.50); code mass in math-hot set 0.63

**Pre-registered go rule:** FALLBACK (drop < 2 pts or positive transfer): paired drop -0.45 pts [-1.93, 1.05]

## seqcode_P_s42 (from e2_perexp_r48n_a32_s42)

Code-RL train reward by step: 1:0.421, 2:0.354, 3:0.529, 4:0.393, 5:0.496, 6:0.504, 7:0.645, 8:0.484, 9:0.469, 10:0.604, 11:0.531, 12:0.475, 13:0.502, 14:0.566, 15:0.549, 16:0.510, 17:0.496, 18:0.535, 19:0.506, 20:0.555, 21:0.686, 22:0.436, 23:0.582, 24:0.648, 25:0.621, 26:0.594, 27:0.705, 28:0.600, 29:0.592, 30:0.719

- dapo_heldout step 0 -> 10: 45.6 -> 45.0 (Δ -0.65 pts, 95% CI [-1.93, +0.60], n=500)
- dapo_heldout step 0 -> 20: 45.6 -> 45.9 (Δ +0.22 pts, 95% CI [-1.15, +1.57], n=500)
- dapo_heldout step 0 -> 30: 45.6 -> 46.4 (Δ +0.78 pts, 95% CI [-0.85, +2.43], n=500)
- livecodebench step 0 -> 10: 28.8 -> 32.8 (Δ +4.03 pts, 95% CI [+2.46, +5.69], n=279)
- livecodebench step 0 -> 20: 28.8 -> 35.2 (Δ +6.45 pts, 95% CI [+4.61, +8.38], n=279)
- livecodebench step 0 -> 30: 28.8 -> 38.7 (Δ +9.90 pts, 95% CI [+7.62, +12.28], n=279)

Routing overlap (per-layer top-M hot sets, math-RL rollouts vs code-RL rollouts):
- math_early_vs_code_early_M32: overlap 0.39 (min 0.19, max 0.59; random 0.25); code mass in math-hot set 0.36
- math_early_vs_code_early_M64: overlap 0.68 (min 0.58, max 0.77; random 0.50); code mass in math-hot set 0.63
- math_early_vs_code_late_M32: overlap 0.38 (min 0.16, max 0.62; random 0.25); code mass in math-hot set 0.37
- math_early_vs_code_late_M64: overlap 0.67 (min 0.55, max 0.78; random 0.50); code mass in math-hot set 0.64
- math_late_vs_code_early_M32: overlap 0.28 (min 0.12, max 0.41; random 0.25); code mass in math-hot set 0.32
- math_late_vs_code_early_M64: overlap 0.65 (min 0.47, max 0.73; random 0.50); code mass in math-hot set 0.61
- math_late_vs_code_late_M32: overlap 0.27 (min 0.12, max 0.41; random 0.25); code mass in math-hot set 0.32
- math_late_vs_code_late_M64: overlap 0.64 (min 0.47, max 0.77; random 0.50); code mass in math-hot set 0.62

**Pre-registered go rule:** FALLBACK (drop < 2 pts or positive transfer): paired drop -0.78 pts [-2.43, 0.85]
