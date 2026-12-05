"""CPU tests for Sink-Null projection (spec: sensitivity-probe.md, "Sink-Null projection").
For super expert e the LoRA input is projected off a subspace U: delta_e(x) = s * B A (x - U U^T x), i.e.
Delta W_e' = s * B A (I - U U^T). Projections ride in the gate npz (proj_index [n, 2] = (layer, expert),
proj_fc1 [n, H, k], proj_fc2 [n, I, k]) next to phi. Both offline forwards (lmeval_gated's probe_forward and
offline_lora_diag's lora_experts_forward) must apply it, and the subspace fit must enumerate token-0 inputs.

Run in the lm-eval venv:
  CUDA_VISIBLE_DEVICES="" HF_HOME=/mnt/work/dev_patel/lora_research/hf HF_HUB_OFFLINE=1 \
    /mnt/work/dev_patel/lora_research/venv/lmeval/bin/python -m pytest -q scripts/test_sink_null.py
"""
import os, sys, types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, "/home/dev_patel/lora_research/scripts")
import offline_lora_diag as D  # noqa: E402
import lmeval_gated as G  # noqa: E402
import sensitivity_probe as S  # noqa: E402
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM  # noqa: E402

E, H, I, NL, R, V = 8, 32, 12, 2, 3, 64
PROJ = [(0, 2), (1, 5)]  # (layer, expert) pairs that get a projection


def _model(dtype=torch.float32):
    torch.manual_seed(0)
    cfg = Qwen3MoeConfig(vocab_size=V, hidden_size=H, intermediate_size=48, moe_intermediate_size=I, num_hidden_layers=NL,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_experts=E, num_experts_per_tok=2,
                         norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[], max_position_embeddings=128)
    m = Qwen3MoeForCausalLM(cfg).to(dtype).eval()
    for n, p in m.named_parameters():
        p.requires_grad_(False)
        if "experts" in n:
            torch.nn.init.normal_(p, std=0.2)
    return m


def _adapter():
    g = torch.Generator().manual_seed(1)
    return {L: {"fc1": (torch.randn(1, 2 * I, R, generator=g) * 0.5, torch.randn(1, R, H, generator=g) * 0.5, 0.7),
                "fc2": (torch.randn(1, H, R, generator=g) * 0.5, torch.randn(1, R, I, generator=g) * 0.5, 0.7)}
            for L in range(NL)}


def _orth(n, k, seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, k)))
    return q[:, :k].astype(np.float32)


def _gate_file(tmp_path, k=2, full=False, name="g.npz"):
    k1, k2 = (H, I) if full else (k, k)
    f = tmp_path / name
    np.savez(f, phi=np.ones((NL, E), np.float32), proj_index=np.array(PROJ, np.int64),
             proj_fc1=np.stack([_orth(H, k1, 10 + i) for i in range(len(PROJ))]),
             proj_fc2=np.stack([_orth(I, k2, 20 + i) for i in range(len(PROJ))]))
    return str(f)


def _per_expert_reference(ad, proj):
    """Materialize the projection as a per-expert adapter (leading axis E): A_e' = A (I - U U^T) for projected experts."""
    out = {}
    for L in range(NL):
        out[L] = {}
        for fc in ("fc1", "fc2"):
            B, A, s = ad[L][fc]
            Ae = A.repeat(E, 1, 1).clone()
            for e in range(E):
                U = proj.get((L, e), {}).get(fc)
                if U is not None:
                    U = torch.as_tensor(U)
                    Ae[e] = A[0] - (A[0] @ U) @ U.T
            out[L][fc] = (B, Ae, s)
    return out


def _L(ad):
    """fp32 per-layer adapter list (adapter_to_layers would cast to bf16)."""
    return [ad[L] for L in range(NL)]


IDS = torch.randint(0, V, (2, 9), generator=torch.Generator().manual_seed(2))


def _diag_model():
    m = _model()
    ex = []
    for layer in m.model.layers:
        e = layer.mlp.experts
        e.forward = types.MethodType(D.lora_experts_forward, e)
        e._lora, e._probe = None, None
        ex.append(e)
    return m, ex


def _logits(m):
    return m(IDS).logits.float()


# ------------------------------------------------------------------------------------------------- file format
def test_load_sinkproj_roundtrip_and_absent(tmp_path):
    p = D.load_sinkproj(_gate_file(tmp_path, k=2))
    assert sorted(p) == PROJ
    assert p[(0, 2)]["fc1"].shape == (H, 2) and p[(1, 5)]["fc2"].shape == (I, 2)
    np.savez(tmp_path / "plain.npz", phi=np.ones((NL, E), np.float32))
    assert D.load_sinkproj(str(tmp_path / "plain.npz")) == {}


def test_load_sinkproj_rejects_non_orthonormal(tmp_path):
    f = tmp_path / "bad.npz"
    np.savez(f, phi=np.ones((NL, E), np.float32), proj_index=np.array([[0, 1]]),
             proj_fc1=np.ones((1, H, 2), np.float32), proj_fc2=np.stack([_orth(I, 2, 0)]))
    with pytest.raises(ValueError, match="orthonormal"):
        D.load_sinkproj(str(f))


# ------------------------------------------------------------------------------------------------- forwards
@pytest.mark.parametrize("kind", ["diag", "probe"])
def test_projection_matches_materialized_per_expert_adapter(kind, tmp_path):
    gf = _gate_file(tmp_path, k=2)
    ad = _adapter()
    ref_ad = _per_expert_reference(ad, D.load_sinkproj(gf))
    if kind == "diag":
        m, ex = _diag_model()
        D.apply_gate(ex, gf)
        set_ = lambda lo: D.set_lora(ex, lo)  # noqa: E731
    else:
        m = _model(); ex = G.install_hook(m)
        G.apply_state(ex, _L(ad), gf)
        set_ = None
    if kind == "diag":
        set_(_L(ad))
    out = _logits(m)
    # reference: no projection, per-expert A materialized
    if kind == "diag":
        D.set_proj(ex, None); D.set_phi(ex, None); set_(_L(ref_ad))
    else:
        G.apply_state(ex, _L(ref_ad), None)
    ref = _logits(m)
    assert torch.allclose(out, ref, atol=1e-5), (out - ref).abs().max()
    # and the projection actually changes something
    if kind == "diag":
        set_(_L(ad))
    else:
        G.apply_state(ex, _L(ad), None)
    assert (out - _logits(m)).abs().max() > 1e-4


@pytest.mark.parametrize("kind", ["diag", "probe"])
def test_full_rank_projection_equals_zero_gate(kind, tmp_path):
    """U spanning the whole input space removes the expert's delta entirely: same as phi_e = 0."""
    gf = _gate_file(tmp_path, full=True)
    ad = _adapter()
    phi0 = np.ones((NL, E), np.float32)
    for L, e in PROJ:
        phi0[L, e] = 0.0
    np.savez(tmp_path / "zero.npz", phi=phi0)
    outs = []
    for g in (gf, str(tmp_path / "zero.npz")):
        if kind == "diag":
            m, ex = _diag_model(); D.apply_gate(ex, g); D.set_lora(ex, _L(ad))
        else:
            m = _model(); ex = G.install_hook(m); G.apply_state(ex, _L(ad), g)
        outs.append(_logits(m))
    assert torch.allclose(outs[0], outs[1], atol=1e-5)


def test_plain_gate_leaves_projection_unset(tmp_path):
    np.savez(tmp_path / "plain.npz", phi=np.ones((NL, E), np.float32))
    m = _model(); ex = G.install_hook(m)
    G.apply_state(ex, _L(_adapter()), str(tmp_path / "plain.npz"))
    assert all(e._proj is None for e in ex)
    m2, ex2 = _diag_model(); D.apply_gate(ex2, str(tmp_path / "plain.npz"))
    assert all(getattr(e, "_proj", None) is None for e in ex2)


def test_projection_refuses_scope(tmp_path):
    m = _model(); ex = G.install_hook(m)
    G.apply_state(ex, _L(_adapter()), _gate_file(tmp_path))
    D.install_scope(m, ex, "pos0")
    with pytest.raises(NotImplementedError, match="projection"):
        _logits(m)
    D.install_scope(m, ex, "all")


def test_provenance_records_projection(tmp_path):
    gf = _gate_file(tmp_path, k=2)
    a = G.parse_args(["--run", "r", "--step", "30", "--gate", gf])
    p = G.provenance(a, {}, D.load_gate_phi(gf))
    assert p["gate"]["proj"] == {"n": 2, "k_fc1": 2, "k_fc2": 2, "experts": [[0, 2], [1, 5]]}


# ------------------------------------------------------------------------------------------------- subspace fit
def test_fit_sink_subspace_spans_routed_token0_inputs():
    """With k >= the number of distinct inputs, U spans every routed token-0 input of that expert exactly."""
    import sink_subspace as SS
    m = _model()
    rec = SS.token0_inputs(m, [(0, 2), (1, 5)], token_ids=list(range(V)), batch=16)
    for key in [(0, 2), (1, 5)]:
        r = rec[key]
        assert r["x1"].shape[1] == H and r["x2"].shape[1] == I and r["x1"].shape[0] == r["x2"].shape[0]
        assert 0 < r["n_routed"] <= V
        U = SS.top_subspace(r["x1"], k=r["x1"].shape[0] if r["x1"].shape[0] < H else H)
        resid = r["x1"] - (r["x1"] @ U) @ U.T
        assert np.abs(resid).max() < 1e-3 * np.abs(r["x1"]).max()
    # recorded inputs equal a direct recomputation for one routed token
    key = (1, 5)
    t = int(rec[key]["token_ids"][0])
    cap = {}
    ex = m.model.layers[1].mlp.experts
    h = ex.register_forward_pre_hook(lambda mod, args: cap.update(x=args[0].detach().clone()))  # returns None
    m.model(torch.tensor([[t]]))
    h.remove()
    assert torch.allclose(torch.as_tensor(rec[key]["x1"][0]), cap["x"][0].float(), atol=1e-5)
    gu = cap["x"][0].float() @ ex.gate_up_proj[5].float().T
    g, u = gu.chunk(2)
    assert torch.allclose(torch.as_tensor(rec[key]["x2"][0]), ex.act_fn(g) * u, atol=1e-5)


def test_top_subspace_orthonormal_and_ordered():
    import sink_subspace as SS
    rng = np.random.default_rng(0)
    d = rng.standard_normal(16)
    X = np.outer(rng.standard_normal(50) * 10, d) + rng.standard_normal((50, 16)) * 0.01
    U = SS.top_subspace(X, k=3)
    assert U.shape == (16, 3) and np.allclose(U.T @ U, np.eye(3), atol=1e-5)
    assert abs(abs(U[:, 0] @ d) / np.linalg.norm(d) - 1) < 1e-3  # dominant direction first


def test_write_gate_file_roundtrip(tmp_path):
    import sink_subspace as SS
    U = {(0, 2): {"fc1": _orth(H, 2, 0), "fc2": _orth(I, 2, 1)}, (1, 5): {"fc1": _orth(H, 2, 2), "fc2": _orth(I, 2, 3)}}
    f = str(tmp_path / "sn.npz")
    SS.write_gate(f, U, n_layers=NL, n_experts=E, meta={"k": 2})
    assert (D.load_gate_phi(f) == 1).all()
    p = D.load_sinkproj(f)
    assert sorted(p) == PROJ and np.allclose(p[(1, 5)]["fc2"], U[(1, 5)]["fc2"])
    r = SS.random_like(U, seed=0)
    for key in U:
        for fc in ("fc1", "fc2"):
            assert r[key][fc].shape == U[key][fc].shape
            assert np.allclose(r[key][fc].T @ r[key][fc], np.eye(2), atol=1e-5)


# ------------------------------------------------------------------------------------------------- automatic detector
def test_sweep_all_counts_routing_and_output_magnitude():
    import sink_subspace as SS
    m = _model()
    rec = SS.sweep_all(m, token_ids=list(range(V)), batch=16)
    assert rec["routed_frac"].shape == (NL, E) and rec["amax"].shape == (NL, E)
    # every token goes to exactly top_k = 2 experts per layer
    assert np.allclose(rec["routed_frac"].sum(1), 2.0)
    # direct recomputation of layer-0 routing for all ids
    cap = {}
    h = m.model.layers[0].mlp.experts.register_forward_pre_hook(lambda mod, a: cap.update(idx=a[1].clone()))
    m.model(torch.arange(V)[:, None])
    h.remove()
    want = np.array([(cap["idx"] == e).any(-1).float().mean().item() for e in range(E)])
    assert np.allclose(rec["routed_frac"][0], want)


def test_detect_flags_planted_super_expert_only():
    import sink_subspace as SS
    m = _model()
    with torch.no_grad():
        m.model.layers[1].mlp.experts.down_proj[3] *= 500.0
    rec = SS.sweep_all(m, token_ids=list(range(V)), batch=16)
    # make (1,3) count as a token-0 expert regardless of this tiny model's routing
    rec["routed_frac"][1, 3] = 0.9
    got = SS.detect(rec, min_route=0.5, rel=0.1)
    assert got == [(1, 3)], got


def test_detect_rule_edges():
    import sink_subspace as SS
    rf = np.zeros((2, 4)); am = np.full((2, 4), np.nan)
    rf[0, 1], am[0, 1] = 0.9, 100.0   # sink
    rf[1, 2], am[1, 2] = 0.9, 9.0     # routed but 9% of max -> not a sink
    rf[1, 3], am[1, 3] = 0.4, 1000.0  # huge but routed for < half of ids -> not a token-0 expert
    rf[0, 0], am[0, 0] = 0.6, 10.0    # exactly 10% -> sink (>=)
    assert SS.detect({"routed_frac": rf, "amax": am}, min_route=0.5, rel=0.1) == [(0, 0), (0, 1)]


def test_sweep_all_works_on_olmoe():
    import sink_subspace as SS
    from transformers import OlmoeConfig, OlmoeForCausalLM
    torch.manual_seed(0)
    cfg = OlmoeConfig(vocab_size=V, hidden_size=H, intermediate_size=I, num_hidden_layers=NL, num_attention_heads=4,
                      num_key_value_heads=4, num_experts=E, num_experts_per_tok=2, max_position_embeddings=64)
    m = OlmoeForCausalLM(cfg).eval()
    rec = SS.sweep_all(m, token_ids=list(range(V)), batch=16)
    assert np.allclose(rec["routed_frac"].sum(1), 2.0)
    t0 = SS.token0_inputs(m, [(0, 1)], token_ids=list(range(V)), batch=16)
    assert t0[(0, 1)]["x1"].shape[1] == H


# ------------------------------------------------------------------------------------------------- OLMoE variant setup
def test_olmoe_variant_prepare(tmp_path):
    import olmoe_sinknull_eval as OE
    import sink_subspace as SS
    U = {(1, 5): {"fc1": _orth(H, 1, 7), "fc2": _orth(I, 1, 8)}}
    SS.write_gate(str(tmp_path / "sinknull_k1.npz"), U, NL, E)
    SS.write_gate(str(tmp_path / "random_k1.npz"), SS.random_like(U), NL, E)
    phi0 = np.ones((NL, E), np.float32); phi0[1, 5] = 0
    np.savez(tmp_path / "mask.npz", phi=phi0)
    m = _model(); ex = S.install(m)
    phi, _ = OE.prepare("sn", tmp_path, ex)
    assert phi is None and ex[1]._proj is not None and 5 in ex[1]._proj and ex[0]._proj is None
    phi, _ = OE.prepare("mask", tmp_path, ex)
    assert phi[1, 5] == 0 and phi.sum() == NL * E - 1 and all(e._proj is None for e in ex)
    phi, _ = OE.prepare("rand", tmp_path, ex)
    assert phi is None and not np.allclose(ex[1]._proj[5]["fc1"].numpy(), U[(1, 5)]["fc1"])


def test_detect_layer_cutoff():
    """Amendment 05:07: only layers L < max_layer_frac * n_layers can be sink experts (Super Experts paper's cutoff)."""
    import sink_subspace as SS
    rf = np.zeros((8, 4)); am = np.full((8, 4), np.nan)
    rf[1, 2], am[1, 2] = 0.9, 100.0
    rf[6, 0], am[6, 0] = 0.9, 500.0  # late-layer massive output: excluded at 0.75 (6 >= 0.75 * 8)
    rf[5, 1], am[5, 1] = 0.9, 50.0   # layer 5 < 6: kept
    assert SS.detect({"routed_frac": rf, "amax": am}, 0.5, 0.1) == [(1, 2), (5, 1), (6, 0)]  # no cutoff: all >= 10% of 500
    assert SS.detect({"routed_frac": rf, "amax": am}, 0.5, 0.1, max_layer_frac=0.75) == [(1, 2), (5, 1)]


def test_olmoe_online_variant_uses_mask_gate_without_projection(tmp_path):
    import olmoe_sinknull_eval as OE
    phi0 = np.ones((NL, E), np.float32); phi0[1, 5] = 0
    np.savez(tmp_path / "mask.npz", phi=phi0)
    m = _model(); ex = S.install(m)
    ex[1]._proj = {5: {}}  # stale projection must be cleared
    phi, f = OE.prepare("online", tmp_path, ex)
    assert f.endswith("mask.npz") and phi[1, 5] == 0 and all(e._proj is None for e in ex)
    assert OE.TRAINS == {"online"}


def test_olmoe_all0_token0_blocking():
    """all0: every expert's LoRA off at the first real token only (OLMoE probe path): position 0 = base, rest adapted."""
    import olmoe_sinknull_eval as OE
    from transformers import OlmoeConfig, OlmoeForCausalLM
    torch.manual_seed(0)
    cfg = OlmoeConfig(vocab_size=V, hidden_size=H, intermediate_size=I, num_hidden_layers=NL, num_attention_heads=4,
                      num_key_value_heads=4, num_experts=E, num_experts_per_tok=2, max_position_embeddings=64)
    m = OlmoeForCausalLM(cfg).eval()
    for n, p in m.named_parameters():
        p.requires_grad_(False)
        if "experts" in n:
            torch.nn.init.normal_(p, std=0.2)
    ex = S.install(m)
    lora = _L(_adapter())
    S.set_state(ex); base = m(IDS).logits.float()
    S.set_state(ex, lora=lora); full = m(IDS).logits.float()
    phi = OE.setup_token0(m, ex)
    assert phi.shape == (NL, E) and (phi == 0).all()
    S.set_state(ex, lora=lora, phi_l=phi); out = m(IDS).logits.float()
    assert torch.allclose(out[:, 0], base[:, 0], atol=1e-5)
    assert (out[:, 1:] - base[:, 1:]).abs().max() > 1e-3 and (out[:, 1:] - full[:, 1:]).abs().max() > 1e-5
    D.install_scope(m, ex, "all")
