"""Build a per-expert gate phi [L, E] for route-gated shared expert LoRA (SKYRL_MOE_LORA_GATE).

phi comes from training-time routing load (route_stats) through the same rules the post-hoc damping probe used
(offline_lora_diag.damp_variants), so the online runs and the offline probes gate identically.

  python make_moe_lora_gate.py --run e4_shared_r48_a90_s42 --steps 1-5 --rule top64_mask --out gate.npz

The npz holds phi (float32 [L, E]), rule, source_run, steps.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offline_lora_diag as D  # noqa: E402


def build_gate(share: np.ndarray, rule: str) -> np.ndarray:
    variants = D.damp_variants(np.asarray(share, dtype=np.float64))
    if rule not in variants:
        raise ValueError(f"unknown gate rule {rule!r}; choose one of {sorted(variants)}")
    return variants[rule].astype(np.float32)


def load_gate(path: str) -> np.ndarray:
    phi = np.load(path)["phi"].astype(np.float32)
    if phi.ndim != 2:
        raise ValueError(f"gate {path}: phi must be [layers, experts], got shape {phi.shape}")
    if not np.isfinite(phi).all() or phi.min() < 0 or phi.max() > 1:
        raise ValueError(f"gate {path}: phi values must lie in [0, 1]")
    return phi


def parse_steps(spec: str) -> list:
    lo, _, hi = spec.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True)
    p.add_argument("--steps", required=True, help="inclusive range, e.g. 1-5")
    p.add_argument("--rule", required=True, help="a damp_variants key, e.g. top64_mask or 'min(u,1)'")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    steps = parse_steps(a.steps)
    phi = build_gate(D.train_load(a.run, steps), a.rule)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, phi=phi, rule=a.rule, source_run=a.run, steps=np.array(steps))
    print(f"wrote {a.out}: rule={a.rule} shape={phi.shape} mean_phi={phi.mean():.4f}")


if __name__ == "__main__":
    main()
