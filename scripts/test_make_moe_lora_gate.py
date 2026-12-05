"""CPU tests for make_moe_lora_gate.py (gate files for route-gated shared expert LoRA)."""
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, "/home/dev_patel/lora_research/scripts")
from make_moe_lora_gate import build_gate, load_gate  # noqa: E402

rng = np.random.default_rng(0)


def test_top64_exactly_64_per_layer():
    share = rng.dirichlet(np.ones(128), size=48)
    phi = build_gate(share, "top64_mask")
    assert phi.shape == (48, 128) and phi.dtype == np.float32
    assert (phi.sum(1) == 64).all() and set(np.unique(phi)) <= {0.0, 1.0}
    assert all(phi[l, np.argmax(share[l])] == 1 for l in range(48))


def test_minu_bounds_and_identity_on_uniform():
    assert np.allclose(build_gate(np.full((2, 128), 1 / 128), "min(u,1)"), 1.0)
    phi = build_gate(rng.dirichlet(np.ones(128), size=48), "min(u,1)")
    assert phi.min() >= 0 and phi.max() <= 1


def test_unknown_rule_raises():
    with pytest.raises(ValueError):
        build_gate(np.full((1, 128), 1 / 128), "top65_mask")


def test_roundtrip_and_load_gate_validates(tmp_path):
    out = tmp_path / "g.npz"
    subprocess.run([sys.executable, "/home/dev_patel/lora_research/scripts/make_moe_lora_gate.py", "--run",
                    "e4_shared_r48_a90_s42", "--steps", "1-5", "--rule", "top64_mask", "--out", str(out)], check=True)
    phi = load_gate(str(out))
    assert phi.shape == (48, 128) and phi.sum() == 48 * 64
    meta = np.load(out)
    assert str(meta["rule"]) == "top64_mask" and str(meta["source_run"]) == "e4_shared_r48_a90_s42"
    assert list(meta["steps"]) == [1, 2, 3, 4, 5]
    bad = tmp_path / "bad.npz"
    np.savez(bad, phi=np.full((48, 128), 1.5, np.float32))
    with pytest.raises(ValueError):
        load_gate(str(bad))
