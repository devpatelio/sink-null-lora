"""Create SkyRL-compatible hard and soft expert gates from a calibration Fisher profile."""

import argparse
from pathlib import Path

import numpy as np


def normalized_scores(fisher):
    f = np.asarray(fisher, dtype=np.float64)
    if f.ndim != 2 or not f.size or not np.isfinite(f).all() or (f < 0).any():
        raise ValueError("Expected finite nonnegative [layer, expert] Fisher scores")
    median = np.median(f, axis=1, keepdims=True)
    if ((median == 0) & (f.max(axis=1, keepdims=True) > 0)).any():
        raise ValueError(
            "A nonempty layer has median zero. Collect more calibration tokens."
        )
    return f / np.where(median > 0, median, 1.0)


def gates(fisher, tau, strength):
    if not np.isfinite([tau, strength]).all() or tau <= 0 or strength < 0:
        raise ValueError("Expected a positive threshold and nonnegative strength")
    s = normalized_scores(fisher)
    return {
        "hard": (s <= tau).astype("float32"),
        "soft": (1 / (1 + strength * s)).astype("float32"),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--keys", nargs="+", default=["Fwiki_a", "Fwiki_b"])
    p.add_argument("--tau", type=float, default=100)
    p.add_argument("--strength", type=float, default=0.01)
    args = p.parse_args()
    with np.load(args.profile) as data:
        scores = sum(data[key] for key in args.keys)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, phi in gates(scores, args.tau, args.strength).items():
        np.savez(args.out / f"{name}.npz", phi=phi)
