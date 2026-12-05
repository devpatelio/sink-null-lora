import numpy as np
import pytest
from sg_lora import gates


def test_gates_use_relative_sensitivity_and_require_no_fixed_budget():
    f = np.array([[1, 2, 201], [0, 0, 0], [7, 7, 7]])
    actual = gates(f, tau=100, strength=0.01)
    np.testing.assert_array_equal(actual["hard"], [[1, 1, 0], [1, 1, 1], [1, 1, 1]])
    for key, v in gates(f * 10, 100, 0.01).items():
        np.testing.assert_allclose(actual[key], v)
    np.testing.assert_allclose(actual["soft"][0], 1 / (1 + 0.01 * f[0] / 2))
    np.testing.assert_array_equal(actual["soft"][1], 1)


@pytest.mark.parametrize("f", [[[0, 0, 1]], [[1, np.inf, 2]], [[1, -1, 2]]])
def test_unusable_profiles(f):
    with pytest.raises(ValueError):
        gates(f, 100, 0.01)


def test_gpu_profiler_controls_match_sparsity_and_mean():
    from sg_lora_gpu_profile import agreement, build_controls, top_mask

    f_a = np.array([[1.0, 2.0, 400.0, 4.0], [10.0, 10.0, 10.0, 5000.0]])
    f_b = np.array([[1.1, 1.9, 390.0, 3.8], [9.5, 10.2, 10.1, 4800.0]])
    g = gates(f_a, tau=100, strength=0.01)
    act = np.array([[1.0, 5.0, 2.0, 3.0], [0.5, 9.0, 1.0, 4.0]])
    cnt = np.array([[10, 20, 30, 40], [50, 60, 70, 80]])
    ctrls = build_controls(g["hard"], g["soft"], act, cnt, seed=42)
    k = int((g["hard"] == 0).sum())
    assert k == 2
    assert int((ctrls["activation_topk"] == 0).sum()) == k
    assert int((ctrls["routing"] == 0).sum()) == k
    assert int((ctrls["random"] == 0).sum()) == k
    assert np.allclose(ctrls["uniform_soft"], g["soft"].mean())
    assert np.allclose(ctrls["permuted_soft"].mean(), g["soft"].mean())
    assert top_mask(act, 1)[1, 1] == 0.0
    ag = agreement(f_a, f_b, tau=100, strength=0.01)
    assert ag["jaccard"] == 1.0 and ag["shared"] == 2


def test_gsm8k_number_extractor_and_paired_ci():
    from analyze_sg_lora_gpu import paired_ci, paired_kl_ci
    from sg_lora_olmoe_gpu import extract_gsm_number

    assert extract_gsm_number("Step 1: 12 + 30 = 42.\n#### 42") == 42
    assert extract_gsm_number("#### 1,234.50") == 1234.5
    assert extract_gsm_number("The answer is -7.0") == -7
    assert extract_gsm_number("no digits here") is None

    a = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
    b = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    pt, ci = paired_ci(a, b, n_boot=2000, seed=0)
    assert np.isclose(pt, 0.8) and ci[0] > 0.0 and ci[1] <= 1.0

    ra = [{"tokens": 10, "kl_sum": 1.0}, {"tokens": 20, "kl_sum": 2.0}]
    rb = [{"tokens": 10, "kl_sum": 3.0}, {"tokens": 20, "kl_sum": 6.0}]
    pt_kl, ci_kl = paired_kl_ci(ra, rb, n_boot=1000, seed=0)
    assert np.isclose(pt_kl, -0.2) and ci_kl[1] < 0.0



def test_super_expert_rule_matches_published_qwen_set():
    from pathlib import Path

    from sg_lora_gpu_profile import super_expert_rule

    rng = np.random.default_rng(0)
    act = rng.uniform(1, 2, size=(8, 16))
    act[1, 3] = 500.0  # super expert in an included layer
    act[2, 5] = 40.0  # heavy but < max // 10 -> not selected
    act[7, 0] = 900.0  # final-layer outlier: outside round(0.75 * 8) = 6 layers -> excluded
    mask = super_expert_rule(act)
    assert [tuple(x) for x in np.argwhere(mask == 0)] == [(1, 3)]
    prof = Path(__file__).resolve().parents[1] / "results/sg_lora/qwen-activation-routing.npz"
    if prof.exists():
        real = super_expert_rule(np.load(prof)["max_output"])
        assert [tuple(map(int, x)) for x in np.argwhere(real == 0)] == [(1, 68), (2, 92), (3, 82)]


def test_generated_answer_takes_first_hash_answer_and_cuts_new_questions():
    from sg_lora_olmoe_gpu import extract_generated_answer

    assert extract_generated_answer("so 48+24=72\n#### 72\nNatalia then sold 13 more\n#### 85") == 72
    assert extract_generated_answer("#### 1,200 dollars") == 1200
    assert extract_generated_answer("x = 5\n#### 5\nQuestion: Tom has 9 apples #### 9") == 5
    assert extract_generated_answer("The answer is 42.") == 42
    assert extract_generated_answer("#### no number") is None


def test_hmatch_detects_sg_above_family_curves(tmp_path):
    import json

    from analyze_sg_lora_gpu import analyze_olmoe_stage1

    rng = np.random.default_rng(0)
    nt, nr = 400, 2000

    def ev(task, ret):
        draw = lambda p, n: (rng.random(n) < p).astype(int).tolist()
        e = {"gsm8k_em": {"correct": draw(task, nt)}, "mmlu_optlik": {"correct": draw(ret, nr)},
             "mmlu_free": {"correct": draw(ret, nr)}, "arc_optlik": {"correct": draw(ret, nr)}}
        e.update(kl_wiki={"kl_fwd": 0.01}, kl_code={"kl_fwd": 0.01})
        return e

    # families trade task for retention along task + ret = 1.0; SG sits well above that line, activation below SG
    arms = {"base": (0.10, 0.60), "full": (0.60, 0.40), "lr_half": (0.45, 0.55), "lr_quarter": (0.30, 0.70),
            "rank4": (0.50, 0.50), "rank2": (0.40, 0.60), "rank1": (0.25, 0.75), "sg_hard": (0.56, 0.60),
            "activation": (0.50, 0.45), "post_shrink_0.75": (0.50, 0.50), "post_shrink_0.5": (0.35, 0.65),
            "post_shrink_0.25": (0.20, 0.80), "post_repair_hard": (0.45, 0.66), "post_activation": (0.52, 0.47)}
    for arm, (t, r) in arms.items():
        for s in ((0,) if arm == "base" else (42, 7, 13)):
            (tmp_path / f"{arm}_s{s}.json").write_text(json.dumps({"arm": arm, "seed": s, "eval": ev(t, r)}))
    res = analyze_olmoe_stage1(tmp_path, n_boot=400)
    hm = res["pooled"]["hmatch"]
    for fam in ("lower_lr", "smaller_adapter"):
        assert hm[f"preventive:sg_hard vs {fam} [mmlu_optlik]"]["verdict"] == "PASS"
    assert hm["posthoc:post_repair_hard vs shrink [mmlu_optlik]"]["verdict"] == "PASS"
    assert res["pooled"]["point_baselines"]["preventive:sg_hard vs activation [mmlu_optlik]"]["verdict"] == "PASS"
    assert res["pooled"]["stress_test_final"]["task_gain"][1][0] > 0
    assert set(res["per_seed"]) == {"s42", "s7", "s13"}


def test_point_baseline_rule_requires_task_noninferiority(tmp_path):
    """SG retaining more but losing >2 pts of task vs the point baseline must FAIL (spec Addendum A)."""
    import json

    from analyze_sg_lora_gpu import analyze_olmoe_stage1

    rng = np.random.default_rng(1)
    draw = lambda p, n: (rng.random(n) < p).astype(int).tolist()
    for arm, (t, r) in {"full": (0.6, 0.4), "sg_hard": (0.45, 0.62), "activation": (0.60, 0.45)}.items():
        for s in (42, 7, 13):
            e = {k: {"correct": draw(r, 2000)} for k in ("mmlu_optlik", "mmlu_free", "arc_optlik")}
            e.update(gsm8k_em={"correct": draw(t, 400)}, kl_wiki={"kl_fwd": 0.0}, kl_code={"kl_fwd": 0.0})
            (tmp_path / f"{arm}_s{s}.json").write_text(json.dumps({"arm": arm, "seed": s, "eval": e}))
    res = analyze_olmoe_stage1(tmp_path, n_boot=400)
    assert res["pooled"]["point_baselines"]["preventive:sg_hard vs activation [mmlu_optlik]"]["verdict"] == "FAIL"
