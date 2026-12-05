import sys

import numpy as np

sys.path.insert(0, "/home/dev_patel/lora_research/scripts")
import nonoracle_mask as N  # noqa: E402


def test_excl_mask_zeros_top_k_per_layer():
    F = np.array([[5.0, 1.0, 9.0, 2.0], [0.0, 3.0, 1.0, 7.0]])
    m = N.excl_mask(F, k=2)
    assert m.tolist() == [[0, 1, 0, 1], [1, 0, 1, 0]]
    assert m.dtype == np.float32


def test_topk_overlap_counts_shared_experts_per_layer():
    a = np.array([[5.0, 1.0, 9.0, 2.0], [0.0, 3.0, 1.0, 7.0]])
    b = np.array([[9.0, 8.0, 0.0, 0.0], [0.0, 1.0, 0.0, 5.0]])
    # layer 0: top2(a)={2,0}, top2(b)={0,1} -> 1 shared; layer 1: top2(a)={3,1}, top2(b)={3,1} -> 2 shared
    assert N.topk_overlap(a, b, k=2).tolist() == [1, 2]


def test_hubs_from_gate_reads_phi_zero_entries():
    phi = np.ones((2, 4), np.float32)
    phi[0, [1, 3]] = 0
    phi[1, [0, 2]] = 0
    score = N.hubs_score_from_gate(phi)
    assert N.topk_overlap(score, np.array([[0, 1, 0, 1], [1, 0, 1, 0]], float), k=2).tolist() == [2, 2]
