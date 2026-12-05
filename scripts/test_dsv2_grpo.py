"""Unit tests for scripts/dsv2_grpo.py."""
from types import SimpleNamespace
import numpy as np
import torch
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dsv2_grpo as G
import offline_lora_diag as D


def test_extract_generated_answer():
    assert G.extract_generated_answer("Step 1: 3+2=5.\n#### 5") == 5
    assert G.extract_generated_answer("Ans.\n#### 1,234\nQuestion: another\n#### 99") == 1234
    assert G.extract_generated_answer("Result is -42.5\nQuestion: foo\n#### 10") == -42.5
    assert G.extract_generated_answer("#### no number here") is None
    assert G.extract_generated_answer("no digits at all") is None


def test_build_grpo_batch_alignment_and_filtering():
    # Group 0: mixed rewards [1, 0, 1, 0] -> active; Group 1: all wrong -> skipped!
    def make_ro(p_ids, outputs):
        return SimpleNamespace(
            prompt_token_ids=p_ids,
            outputs=[SimpleNamespace(token_ids=c, text=t) for c, t in outputs],
        )
    ro0 = make_ro([100, 10, 11], [
        ([20, 21, 22], "#### 5"),
        ([30, 31], "#### 4"),
        ([40, 41, 42, 43], "#### 5"),
        ([50], "#### 9"),
    ])
    ro1 = make_ro([100, 12], [([60, 61], "#### 0"), ([62, 63], "#### 1")])
    tensors, stats = G.build_grpo_batch([ro0, ro1], [5, 7], pad_id=999, max_seq_len=64)
    assert stats["groups_active"] == 1
    assert stats["groups_total"] == 2
    assert stats["seqs_active"] == 4
    assert abs(stats["mean_reward"] - 2 / 6) < 1e-6

    ids, att, cm, adv = tensors
    # Sequences are sorted by total length: [50] (len 4), [30,31] (len 5), [20,21,22] (len 6), [40,41,42,43] (len 7)
    targets = ids[:, 1:]
    expected_comps = [[50], [30, 31], [20, 21, 22], [40, 41, 42, 43]]
    for i, comp in enumerate(expected_comps):
        picked = targets[i][cm[i] == 1.0].tolist()
        assert picked == comp, f"Row {i}: got {picked}, expected {comp}"
    assert abs(float(adv.mean())) < 1e-5
    assert adv[0] < 0 and adv[1] < 0 and adv[2] > 0 and adv[3] > 0


def test_build_phi_global_layer_indexing():
    assert G.build_phi("ungated") is None
    phi = G.build_phi("L3E54")
    assert phi.shape == (27, 64)
    assert phi[3, 54] == 0.0
    assert phi.sum() == 27 * 64 - 1
    phi_r = G.build_phi("L3E0")
    assert phi_r[3, 0] == 0.0 and phi_r[3, 54] == 1.0


def test_sinknull_linear_equivalence():
    torch.manual_seed(0)
    x = torch.randn(17, 64)
    A = torch.randn(16, 64)
    B = torch.randn(32, 16)
    U, _ = torch.linalg.qr(torch.randn(64, 2))
    # probe_forward path: B @ (A @ project_input(x, U))
    y_probe = (D.project_input(x, U) @ A.T) @ B.T
    # sync_to_vllm path: x @ (B @ (A - (A @ U) @ U.T)).T
    A_proj = A - (A @ U) @ U.T
    y_vllm = x @ (B @ A_proj).T
    assert torch.allclose(y_probe, y_vllm, atol=1e-5)


def test_mmlu_5shot_loader_disjoint():
    items_scr = G.load_mmlu_5shot(per_subject=50, seed=42)
    assert len(items_scr) == 2850
    # Verify 5-shot format has 6 "Answer:" occurrences (5 demos + 1 target)
    assert items_scr[0][0].count("Answer:") == 6
    assert items_scr[0][1] in (0, 1, 2, 3)


def test_sinknull_reparam_dual_and_fc2_exactness_under_adam():
    """Verify forward reparametrization stays strictly orthogonal to u2 even across AdamW steps
    (unlike gradient projection, which Adam's diagonal preconditioner rotates back out)."""
    torch.manual_seed(7)
    d_in, d_ff, r = 32, 48, 8
    U2, _ = torch.linalg.qr(torch.randn(d_ff, 1))
    u2 = U2[:, 0]
    basis = {"layer": 3, "U_fc2": U2}

    def make_toy_adapter():
        b1 = (torch.randn(1, 2 * d_ff, r) * 0.1).requires_grad_()
        a1 = (torch.randn(1, r, d_in) * 0.1).requires_grad_()
        b2 = (torch.randn(1, d_in, r) * 0.1).requires_grad_()
        a2 = (torch.randn(1, r, d_ff) * 0.1).requires_grad_()
        return {3: {"fc1": (b1, a1, 1.0), "fc2": (b2, a2, 1.0)}, 4: {"fc1": (b1.detach().clone().requires_grad_(), a1.detach().clone().requires_grad_(), 1.0), "fc2": (b2.detach().clone().requires_grad_(), a2.detach().clone().requires_grad_(), 1.0)}}

    # 1. Dual-side reparam: BOTH fc1 output (gate & up) and fc2 input stay orthogonal to u2 across 5 AdamW steps
    ad = make_toy_adapter()
    rp_dual = G.build_reparam("sinknull_dual", basis, device="cpu", k=1)
    opt = torch.optim.AdamW([p for lay in ad.values() for b, a, _ in lay.values() for p in (a, b)], lr=1e-2)
    x = torch.randn(5, d_in)
    h_sink = 1000.0 * u2[None, :].expand(5, -1)  # massive token-0 sink activation along u2!
    for _ in range(5):
        opt.zero_grad()
        eff = G.effective_adapter(ad, rp_dual)
        b1e, a1e, s1 = eff[3]["fc1"]
        b2e, a2e, s2 = eff[3]["fc2"]
        # Check exact zero perturbation on h_sink through fc2 AND exact zero u2 output from fc1 (gate & up)
        d_fc2_sink = s2 * ((h_sink @ a2e[0].T) @ b2e[0].T)
        assert d_fc2_sink.abs().max().item() < 1e-4
        d_fc1 = s1 * ((x @ a1e[0].T) @ b1e[0].T)
        dg, du = d_fc1.chunk(2, dim=-1)
        assert (dg @ u2).abs().max().item() < 1e-5
        assert (du @ u2).abs().max().item() < 1e-5
        # Arbitrary anisotropic loss that strongly pushes along u2 (worst case for Adam diagonal scaling!)
        loss = ((b1e[0] * torch.arange(1, 2 * d_ff + 1)[:, None]).sum() + (a2e[0] * torch.arange(1, d_ff + 1)[None, :]).sum())
        loss.backward()
        # Check gradient orthogonality BEFORE Adam step
        g_b1_g, g_b1_u = ad[3]["fc1"][0].grad[0].chunk(2, dim=0)
        assert (u2 @ g_b1_g).abs().max().item() < 1e-4
        assert (u2 @ g_b1_u).abs().max().item() < 1e-4
        assert (ad[3]["fc2"][1].grad[0] @ u2).abs().max().item() < 1e-4
        opt.step()

    # Non-sink layer 4 must remain completely untouched
    eff_final = G.effective_adapter(ad, rp_dual)
    assert torch.equal(eff_final[4]["fc2"][1], ad[4]["fc2"][1])

    # 2. fc2-only ablation: projects A2 onto orthogonal complement of u2, leaves B1 unconstrained!
    ad2 = make_toy_adapter()
    rp_fc2 = G.build_reparam("sinknull_fc2", basis, device="cpu", k=1)
    eff2 = G.effective_adapter(ad2, rp_fc2)
    b1e2, _, _ = eff2[3]["fc1"]
    _, a2e2, _ = eff2[3]["fc2"]
    assert (a2e2[0] @ u2).abs().max().item() < 1e-6
    assert torch.equal(b1e2, ad2[3]["fc1"][0])  # B1 untouched in fc2-only ablation
    g1, u1 = b1e2[0].chunk(2, dim=0)
    assert (u2 @ g1).abs().max().item() > 1e-3  # B1 retains non-zero u2 component

