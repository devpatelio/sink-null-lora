"""CPU tests for token-scoped expert gates (offline_lora_diag.install_scope), used by lmeval_gated --gate_scope and
offline_lora_diag kl --gate_scope. A token scope restricts where a gate phi < 1 acts:
  all    -> every token (the existing behaviour)
  pos0   -> only the first real token of each sequence (attention sink); all other tokens get the full adapter
  posgt0 -> every token except the first real one; the first token gets the full adapter

Run in the lm-eval venv (it imports lm_eval through lmeval_gated):
  CUDA_VISIBLE_DEVICES="" HF_HOME=/mnt/work/dev_patel/lora_research/hf HF_HUB_OFFLINE=1 \
    /mnt/work/dev_patel/lora_research/venv/lmeval/bin/python -m pytest -q scripts/test_token_scope.py
"""
import os, sys, types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, "/home/dev_patel/lora_research/scripts")
import offline_lora_diag as D  # noqa: E402
import lmeval_gated as G  # noqa: E402
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM  # noqa: E402

E, H, I, NL, R, V = 8, 32, 12, 2, 3, 64


def _model():
    torch.manual_seed(0)
    cfg = Qwen3MoeConfig(vocab_size=V, hidden_size=H, intermediate_size=48, moe_intermediate_size=I, num_hidden_layers=NL,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_experts=E, num_experts_per_tok=2,
                         norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[], max_position_embeddings=128)
    m = Qwen3MoeForCausalLM(cfg).to(torch.bfloat16).eval()  # bf16 like the real run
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


@pytest.fixture(scope="module")
def probe():
    """lmeval_gated path: sensitivity_probe.probe_forward via G.install_hook."""
    m = _model()
    ex = G.install_hook(m)
    return m, ex, D.adapter_to_layers(_adapter(), ex)


@pytest.fixture(scope="module")
def diag():
    """offline_lora_diag kl path: lora_experts_forward + set_phi."""
    m = _model()
    ex = []
    for layer in m.model.layers:
        e = layer.mlp.experts
        e.forward = types.MethodType(D.lora_experts_forward, e)
        e._lora, e._probe = None, None
        ex.append(e)
    return m, ex, D.adapter_to_layers(_adapter(), ex)


IDS = torch.randint(0, V, (2, 9), generator=torch.Generator().manual_seed(2))
ZERO = np.zeros((NL, E), dtype=np.float32)


def _set(kind, ex, lora, phi):
    if kind == "probe":
        import sensitivity_probe as S
        S.set_state(ex, lora=lora, phi_l=phi)
    else:
        for e, lo in zip(ex, lora if lora is not None else [None] * len(ex)):
            e._lora = lo
        D.set_phi(ex, phi)


def _logits(m, **kw):
    return m(IDS, **kw).logits.float()


def _ref(fx, kind):
    m, ex, lora = fx
    D.install_scope(m, ex, "all")
    _set(kind, ex, None, None); base = _logits(m)
    _set(kind, ex, lora, None); full = _logits(m)
    return base, full


# ------------------------------------------------------------------------------------------------- mask construction
def test_first_token_mask_right_left_and_no_padding():
    am_right = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    am_left = torch.tensor([[0, 1, 1, 1], [0, 0, 1, 1]])
    assert D.first_token_mask((2, 4), None).tolist() == [[True, False, False, False]] * 2
    assert D.first_token_mask((2, 4), am_right).tolist() == [[True, False, False, False]] * 2
    assert D.first_token_mask((2, 4), am_left).tolist() == [[False, True, False, False], [False, False, True, False]]


def test_scope_mask_for_modes():
    first = torch.tensor([[True, False, False], [False, True, False]])
    assert D.scope_mask(first, "pos0").tolist() == [True, False, False, False, True, False]
    assert D.scope_mask(first, "posgt0").tolist() == [False, True, True, True, False, True]
    with pytest.raises(ValueError):
        D.scope_mask(first, "bogus")


# ------------------------------------------------------------------------------------------------- both forwards
@pytest.mark.parametrize("kind", ["probe", "diag"])
def test_scope_all_equals_unscoped_gate(kind, probe, diag):
    fx = probe if kind == "probe" else diag
    m, ex, lora = fx
    phi = np.ones((NL, E), dtype=np.float32); phi[1, :4] = 0.0
    D.install_scope(m, ex, "all")
    _set(kind, ex, lora, phi)
    a = _logits(m)
    D.install_scope(m, ex, "all")  # idempotent
    assert torch.equal(_logits(m), a)


@pytest.mark.parametrize("kind", ["probe", "diag"])
def test_pos0_scope_with_zero_gate(kind, probe, diag):
    """Gate everything off but only at position 0: position 0 sees the base model exactly (causal attention),
    later positions get the adapter and therefore differ from base, and also from the full adapter (they attend to
    a base-computed position 0)."""
    fx = probe if kind == "probe" else diag
    m, ex, lora = fx
    base, full = _ref(fx, kind)
    D.install_scope(m, ex, "pos0")
    _set(kind, ex, lora, ZERO)
    out = _logits(m)
    D.install_scope(m, ex, "all")
    assert torch.allclose(out[:, 0], base[:, 0], atol=1e-5)
    assert (out[:, 1:] - base[:, 1:]).abs().max() > 1e-3
    assert (out[:, 1:] - full[:, 1:]).abs().max() > 1e-4


@pytest.mark.parametrize("kind", ["probe", "diag"])
def test_posgt0_scope_with_zero_gate(kind, probe, diag):
    """Gate everything off except at position 0: position 0 equals the full adapter, later positions differ from it."""
    fx = probe if kind == "probe" else diag
    m, ex, lora = fx
    base, full = _ref(fx, kind)
    D.install_scope(m, ex, "posgt0")
    _set(kind, ex, lora, ZERO)
    out = _logits(m)
    D.install_scope(m, ex, "all")
    assert torch.allclose(out[:, 0], full[:, 0], atol=1e-5)
    assert (out[:, 1:] - full[:, 1:]).abs().max() > 1e-3


@pytest.mark.parametrize("kind", ["probe", "diag"])
def test_scope_with_all_one_gate_equals_ungated(kind, probe, diag):
    fx = probe if kind == "probe" else diag
    m, ex, lora = fx
    _, full = _ref(fx, kind)
    for mode in ("pos0", "posgt0"):
        D.install_scope(m, ex, mode)
        _set(kind, ex, lora, np.ones((NL, E), dtype=np.float32))
        assert torch.allclose(_logits(m), full, atol=1e-6)
    D.install_scope(m, ex, "all")


def test_both_forwards_agree_under_scope(probe, diag):
    phi = np.ones((NL, E), dtype=np.float32); phi[0, ::2] = 0.0
    outs = []
    for kind, fx in (("probe", probe), ("diag", diag)):
        m, ex, lora = fx
        D.install_scope(m, ex, "pos0")
        _set(kind, ex, lora, phi)
        outs.append(_logits(m))
        _set(kind, ex, None, None); base = _logits(m)
        D.install_scope(m, ex, "all")
    # two implementations in bf16: agree far more closely than the adapter moves the logits
    assert (outs[0] - outs[1]).abs().max() < 0.05 * (outs[0] - base).abs().max()


def test_hook_uses_attention_mask_for_left_padding(probe):
    m, ex, lora = probe
    D.install_scope(m, ex, "pos0")
    _set("probe", ex, lora, ZERO)
    am = torch.ones_like(IDS); am[1, :3] = 0
    m(IDS, attention_mask=am)
    want = D.scope_mask(D.first_token_mask(IDS.shape, am), "pos0")
    assert torch.equal(ex[0]._scope.cpu(), want)
    D.install_scope(m, ex, "all")
    assert all(e._scope is None for e in ex)


def test_scope_refuses_cached_decode(probe):
    m, ex, lora = probe
    D.install_scope(m, ex, "pos0")
    _set("probe", ex, lora, ZERO)
    out = m(IDS[:, :5], use_cache=True)
    with pytest.raises(RuntimeError, match="full-sequence"):
        m(IDS[:, 5:6], past_key_values=out.past_key_values, use_cache=True)
    D.install_scope(m, ex, "all")


# ------------------------------------------------------------------------------------------------- CLI
def test_lmeval_cli_gate_scope():
    a = G.parse_args(["--run", "r", "--step", "30", "--gate", "g.npz", "--gate_scope", "pos0"])
    assert a.gate_scope == "pos0" and a.out.endswith("_gate-g_scope-pos0.json")
    assert G.parse_args(["--run", "r", "--step", "30"]).gate_scope == "all"
    with pytest.raises(SystemExit):
        G.parse_args(["--run", "r", "--step", "30", "--gate_scope", "pos0"])  # scope without a gate
