"""CPU tests for sensitivity_probe.py on a tiny random Qwen3-MoE (no GPU, no 30B load).

Run inside the container: uv run --no-sync --extra megatron python -m pytest -q scripts/test_sensitivity_probe.py
"""
import copy, json, sys

import numpy as np
import pytest
import torch

sys.path.insert(0, "/home/dev_patel/lora_research/scripts")
import offline_lora_diag as D  # noqa: E402
import sensitivity_probe as S  # noqa: E402
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM  # noqa: E402

E, H, I, V, NL = 8, 32, 12, 64, 2


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    cfg = Qwen3MoeConfig(vocab_size=V, hidden_size=H, intermediate_size=48, moe_intermediate_size=I, num_hidden_layers=NL,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_experts=E, num_experts_per_tok=2,
                         norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[])
    ref = Qwen3MoeForCausalLM(cfg).float().eval()
    for n, p in ref.named_parameters():
        p.requires_grad_(False)
        if "experts" in n:
            torch.nn.init.normal_(p, std=0.2)
    g = torch.Generator().manual_seed(1)
    lora = [{"fc1": (torch.randn(1, 2 * I, 3, generator=g) * 0.3, torch.randn(1, 3, H, generator=g) * 0.3, 0.7),
             "fc2": (torch.randn(1, H, 3, generator=g) * 0.3, torch.randn(1, 3, I, generator=g) * 0.3, 0.7)} for _ in range(NL)]
    return ref, lora


def _probe(ref):
    m = copy.deepcopy(ref)
    return m, S.install(m)


def _diag(ref):
    import types
    m = copy.deepcopy(ref)
    exs = []
    for layer in m.model.layers:
        ex = layer.mlp.experts
        ex.forward = types.MethodType(D.lora_experts_forward, ex)
        ex._lora, ex._probe, ex._phi = None, None, None
        exs.append(ex)
    return m, exs


ids = torch.randint(0, V, (2, 10), generator=torch.Generator().manual_seed(2))


def test_phi_one_tensor_and_list_match_diag_forward(tiny):
    ref, lora = tiny
    pm, pe = _probe(ref)
    dm, de = _diag(ref)
    D.set_lora(de, lora)
    y_ref = dm(ids).logits
    S.set_state(pe, lora=lora, phi_t=S.phi_leaves(pe, 1.0))
    assert torch.allclose(pm(ids).logits, y_ref, atol=1e-5)
    phi = np.ones((NL, E)); phi[0, [1, 4]] = 0.0; phi[1, 2] = 0.5
    D.set_phi(de, phi)
    y_ref = dm(ids).logits
    S.set_state(pe, lora=lora, phi_l=phi)
    assert torch.allclose(pm(ids).logits, y_ref, atol=1e-5)
    pt = S.phi_leaves(pe, 1.0)
    with torch.no_grad():
        for L in range(NL):
            pt[L].copy_(torch.tensor(phi[L], dtype=torch.float32))
    S.set_state(pe, lora=lora, phi_t=pt)
    assert torch.allclose(pm(ids).logits, y_ref, atol=1e-5)
    S.set_state(pe, lora=None)
    assert torch.allclose(pm(ids).logits, ref(ids).logits, atol=1e-5)


def test_phi_gradient_matches_finite_difference(tiny):
    ref, lora = tiny
    pm, pe = _probe(ref)
    torch.set_default_dtype(torch.float64)
    pm = pm.double()
    lora64 = [{k: (B.double(), A.double(), s) for k, (B, A, s) in l.items()} for l in lora]
    try:
        for val in (1.0, 0.0):
            pt = [torch.full((E,), val, dtype=torch.float64, requires_grad=True) for _ in range(NL)]
            S.set_state(pe, lora=lora64, phi_t=pt)
            f = lambda: pm(ids).logits.logsumexp(-1).mean()
            g = torch.autograd.grad(f(), pt)
            for L, e in ((0, 0), (1, 5), (0, 7)):
                with torch.no_grad():
                    pt[L][e] += 1e-3; fp = f()
                    pt[L][e] -= 2e-3; fm = f()
                    pt[L][e] += 1e-3
                # the HF router softmax runs in fp32 even in a float64 model: allow 1e-3 relative
                fd = (fp - fm).item() / 2e-3
                assert abs(fd - g[L][e].item()) < 1e-3 * abs(g[L][e].item()) + 1e-7, (L, e, fd, g[L][e].item())
                assert abs(g[L][e].item()) > 1e-5  # non-trivial
    finally:
        torch.set_default_dtype(torch.float32)


def test_counts_match_router_on_unmasked_tokens(tiny):
    ref, lora = tiny
    pm, pe = _probe(ref)
    seen = {}
    for L, layer in enumerate(pm.model.layers):
        layer.mlp.gate.register_forward_hook(lambda mod, i, o, L=L: seen.__setitem__(L, o[2].detach()))
    att = torch.ones_like(ids); att[1, 7:] = 0
    cnt = [torch.zeros(E, dtype=torch.float64) for _ in range(NL)]
    S.set_state(pe, lora=lora, phi_t=S.phi_leaves(pe, 1.0), count=cnt, count_mask=att.reshape(-1).bool())
    pm(input_ids=ids, attention_mask=att)
    for L in range(NL):
        idx = seen[L][att.reshape(-1).bool()]
        assert torch.equal(cnt[L], torch.bincount(idx.reshape(-1), minlength=E).double())


def test_grpo_grads_equal_manual_autograd(tiny):
    ref, lora = tiny
    pm, pe = _probe(ref)
    S.set_state(pe, lora=lora)
    lab = torch.zeros(10, dtype=torch.bool); lab[4:] = True
    samples = [(ids[0], lab, 1.5), (ids[1][:8], lab[:8], -0.5), (ids[0][:9], lab[:9], 0.25)]
    out = S.grpo_grads(pm, pe, samples, pad_id=0, phi_value=1.0, bs=2)
    # manual, one sample at a time, unpadded
    pt = S.phi_leaves(pe, 1.0)
    S.set_state(pe, lora=lora, phi_t=pt)
    su = 0
    for x, m, a in samples:
        lp = S.token_logprobs(pm(x[None]).logits[:, :-1], x[None, 1:])[0]
        mm = m[1:].float()
        su = su + a * (lp * mm).sum() / mm.sum() / len(samples)
    g = S._stack(torch.autograd.grad(su, pt))
    assert np.allclose(out["util"].sum(-1), g, atol=1e-5)


def test_fisher_is_unbiased_for_exact_fisher(tiny):
    ref, lora = tiny
    pm, pe = _probe(ref)
    S.set_state(pe, lora=lora)
    x = ids[0]
    msk = torch.ones(10, dtype=torch.bool)
    n = 400
    r = S.fisher_diag(pm, pe, [(x, msk)] * n, seed=0)
    # exact: sum_t sum_y p_t(y) (d log p_t(y) / d phi)^2 at phi = 0
    pt = S.phi_leaves(pe, 0.0)
    S.set_state(pe, lora=lora, phi_t=pt)
    lsm = torch.log_softmax(pm(x[None]).logits[0, :-1].float(), -1)
    exact = np.zeros((NL, E))
    for t in range(lsm.shape[0]):
        for y in range(V):
            g = S._stack(torch.autograd.grad(lsm[t, y], pt, retain_graph=True))
            exact += lsm[t, y].exp().item() * g * g
    est = r["F"] / n
    big = exact > 0.05 * exact.max()
    rel = np.abs(est[big] - exact[big]) / exact[big]
    assert np.median(rel) < 0.15, (np.median(rel), est[big][:5], exact[big][:5])
    assert r["tokens"] == n * 9


def test_topm_and_mass_masks():
    rng = np.random.default_rng(0)
    load = rng.dirichlet(np.ones(128) * 0.3, size=48)
    m = S.topm_mask(load, 64)
    assert (m.sum(1) == 64).all() and all(m[L, load[L].argmax()] == 1 for L in range(48))
    for M in (32, 64, 96):
        mm, tau, k = S.mass_mask(load, M)
        assert abs(k.mean() - M) < 2 and (mm.sum(1) == k).all()
        assert k.min() < k.max()  # adaptive: layers differ
    assert (S.mass_counts(load, 1.0) <= 128).all()


def _synthetic_ab(n=60, seqs=20, seed=0):
    rng = np.random.default_rng(seed)
    adv = rng.normal(size=n); ntok = rng.integers(50, 100, n)
    base = rng.normal(-200, 5, n)
    gain = adv * ntok * 0.1
    lp = {"base": base, "full": base + gain, "load_M64": base + 0.8 * gain, "attr_M64": base + 0.8 * gain,
          "ratio_M64": base + 0.95 * gain}
    tok = np.full(seqs, 1000)
    klf = rng.uniform(5, 10, seqs)
    off = {d: {"tok": tok, "kl": {"full": klf, "load_M64": 0.5 * klf, "attr_M64": 0.5 * klf, "ratio_M64": 0.3 * klf}}
           for d in ("wiki", "code")}
    return {"math": {"adv": adv, "ntok": ntok, "lp": lp}, "off": off}


def test_retention_metrics_and_verdict():
    ab = _synthetic_ab()
    m = ab["math"]
    assert np.allclose(S.math_metrics(m["adv"], m["lp"], m["ntok"], "base", "full", "full"), (1.0, 1.0))
    rs, rn = S.math_metrics(m["adv"], m["lp"], m["ntok"], "base", "full", "load_M64")
    assert abs(rs - 0.8) < 1e-9 and abs(rn - 0.8) < 1e-9
    configs = ["full", "load_M64", "attr_M64", "ratio_M64"]
    res = S.evaluate(ab, configs, n_boot=200)
    assert abs(res["ratio_M64"]["K_rel"]["v"] - 0.3) < 1e-9
    assert res["ratio_M64"]["vs_load"]["K_rel"]["hi"] < 0 and res["ratio_M64"]["vs_load"]["R_s"]["lo"] > 0
    assert abs(res["attr_M64"]["vs_load"]["R_s"]["v"]) < 1e-12
    # only M64 is present, so no family can reach 2 wins; a single win is recorded correctly
    v = S.verdict(res, {"attr": 0.9, "ratio": 0.9, "util_norm": 0.9, "cost": 0.9})
    assert v["ratio"]["wins_at_32_64_96"] == [True] and v["ratio"]["beats_load"] is False
    assert v["attr"]["wins_at_32_64_96"] == [False]
    assert S.verdict(res, {"ratio": 0.1})["ratio"]["declared_noise"] is True


def test_spearman():
    a = np.arange(10.0)
    assert abs(S.spearman(a, a ** 3) - 1) < 1e-12 and abs(S.spearman(a, -a) + 1) < 1e-12
    assert abs(S.spearman(np.r_[a, np.inf], np.r_[a, 3.0]) - 1) < 1e-12


def _per_expert_lora(lora, masks=None):
    """Expand a shared lora to E per-expert copies; masks [NL][E, r] zero B columns per expert."""
    out = []
    for L, l in enumerate(lora):
        d = {}
        for p, (B, A, s) in l.items():
            Be = B.expand(E, -1, -1).clone()
            if masks is not None:
                Be = Be * torch.as_tensor(masks[L], dtype=Be.dtype)[:, None, :]
            d[p] = (Be, A.expand(E, -1, -1).clone(), s)
        out.append(d)
    return out


def test_rankwise_gates_match_masked_per_expert_lora(tiny):
    ref, lora = tiny
    pm, pe = _probe(ref)
    dm, de = _diag(ref)
    rng = np.random.default_rng(3)
    masks = [(rng.random((E, 3)) > 0.4).astype(np.float32) for _ in range(NL)]
    masks[0][2] = 0.0
    masks[1][5] = 1.0
    D.set_lora(de, _per_expert_lora(lora, masks))
    y_ref = dm(ids).logits
    S.set_state(pe, lora=lora, phi_l=np.stack(masks))
    assert torch.allclose(pm(ids).logits, y_ref, atol=1e-5)
    pt = [torch.tensor(m, requires_grad=True) for m in masks]
    S.set_state(pe, lora=lora, phi_t=pt)
    assert torch.allclose(pm(ids).logits, y_ref, atol=1e-5)


def test_expert_gradient_is_sum_of_rank_gradients(tiny):
    ref, lora = tiny
    pm, pe = _probe(ref)
    S.set_state(pe, lora=lora)
    lab = torch.zeros(10, dtype=torch.bool); lab[4:] = True
    samples = [(ids[0], lab, 1.5), (ids[1], lab, -0.5)]
    for v in (1.0, 0.0):
        out = S.grpo_grads(pm, pe, samples, pad_id=0, phi_value=v, bs=1)
        assert out["util"].shape == (NL, E, 3)
        pt = S.phi_leaves(pe, v)
        S.set_state(pe, lora=lora, phi_t=pt)
        su = 0
        for x, m, a in samples:
            lp = S.token_logprobs(pm(x[None]).logits[:, :-1], x[None, 1:])[0]
            mm = m[1:].float()
            su = su + a * (lp * mm).sum() / mm.sum() / len(samples)
        g = S._stack(torch.autograd.grad(su, pt))
        assert np.allclose(out["util"].sum(-1), g, atol=1e-5)


def test_bprobe_grad_equals_per_expert_B_grad(tiny):
    ref, lora = tiny
    pm, pe = _probe(ref)
    dm, de = _diag(ref)
    S.set_state(pe, lora=lora)
    lab = torch.zeros(10, dtype=torch.bool); lab[4:] = True
    samples = [(ids[0], lab, 1.5), (ids[1], lab, -0.5)]
    out = S.grpo_grads(pm, pe, samples, pad_id=0, phi_value=1.0, bs=2, probe_layers=(1,))
    pel = _per_expert_lora(lora)
    for l in pel:
        for p in l:
            l[p] = (l[p][0].clone().requires_grad_(True), l[p][1], l[p][2])
    D.set_lora(de, pel)
    su = 0
    for x, m, a in samples:
        lp = S.token_logprobs(dm(x[None]).logits[:, :-1], x[None, 1:])[0]
        mm = m[1:].float()
        su = su + a * (lp * mm).sum() / mm.sum() / len(samples)
    gB = torch.autograd.grad(su, [pel[1]["fc1"][0], pel[1]["fc2"][0]])
    assert torch.allclose(out["bgrad"]["util"][1]["fc1"], gB[0], atol=1e-5)
    assert torch.allclose(out["bgrad"]["util"][1]["fc2"], gB[1], atol=1e-5)
    assert gB[1].abs().sum() > 0


def test_rank_gram_gives_masked_update_norm():
    g = torch.Generator().manual_seed(5)
    ad = {0: {p: (torch.randn(1, o, 4, generator=g), torch.randn(1, 4, i, generator=g), 0.7) for p, o, i in
              (("fc1", 6, 5), ("fc2", 5, 3))}}
    G = S.rank_gram(ad)[0]
    m = np.array([1.0, 0.0, 1.0, 1.0])
    direct = sum((s * B[0] @ torch.diag(torch.tensor(m, dtype=torch.float32)) @ A[0]).pow(2).sum().item()
                 for B, A, s in ad[0].values())
    assert abs(m @ G @ m - direct) < 1e-3 * direct


def test_rank_budget_mask_hits_kept_fraction():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(6, 4)); G = X.T @ X
    score = rng.normal(size=(10, 4))
    for keep in (0.25, 0.5, 0.75):
        m = S.rank_budget_mask(score, G, keep)
        kf = S.kept_fraction(m[None], G[None])[0]
        assert kf >= keep - 1e-9 and kf < keep + 0.2
    full = np.ones((1, 10)); assert abs(S.kept_fraction(full, G[None])[0] - 1) < 1e-12


def test_evaluate_pairs_and_gram_block():
    ab = _synthetic_ab()
    res = S.evaluate(ab, ["full", "load_M64", "ratio_M64", "attr_M64"], n_boot=200, pairs=[("ratio_M64", "attr_M64")])
    v = res["ratio_M64"]["vs_attr_M64"]
    assert S._win(v) and "vs_load" not in res["ratio_M64"]
    A_ = torch.randn(8, 20, generator=torch.Generator().manual_seed(0))
    B_ = A_ + 0.1 * torch.randn(8, 20, generator=torch.Generator().manual_seed(1))
    B_[3] = 0
    r = S.gram_block(A_.double(), B_.double())
    assert r["n_active"] == 7 and r["self_consistency_frac_pos"] == 1.0


def test_reports_end_to_end_on_synthetic_files(tmp_path, monkeypatch):
    import argparse
    L, E_, r = 3, 128, 4
    rng = np.random.default_rng(7)
    monkeypatch.setattr(S, "OUT", str(tmp_path))
    monkeypatch.setattr(S, "BGRAD_DIR", str(tmp_path))
    load = rng.dirichlet(np.ones(E_), size=L)
    monkeypatch.setattr(S.D, "train_load", lambda run, steps: load)
    gB = torch.Generator().manual_seed(0)
    ad = {l: {p: (torch.randn(1, o, r, generator=gB), torch.randn(1, r, 6, generator=gB), 0.5) for p, o in (("fc1", 8), ("fc2", 6))}
          for l in range(L)}
    monkeypatch.setattr(S.D, "load_adapter", lambda run, step: ad)
    a = argparse.Namespace(run="fake", step=30, load_run=None, n_boot=50)
    t = S.tag_of(a)
    g = {}
    for h in "ab":
        for k in ("U1", "U0", "LP1", "LP0"):
            g[f"{k}{h}_rank"] = rng.normal(size=(L, E_, r)) * load[..., None]
            g[f"{k}{h}"] = g[f"{k}{h}_rank"].sum(-1)
        g[f"count{h}"] = rng.integers(0, 100, (L, E_)).astype(float)
    np.savez(f"{tmp_path}/sens_{t}_grpo_ab.npz", **g)
    for d in ("wiki", "code"):
        f = {}
        for h in "ab":
            f[f"F{d}_{h}_rank"] = rng.random((L, E_, r)); f[f"F{d}_{h}"] = f[f"F{d}_{h}_rank"].sum(-1)
            f[f"T{d}_{h}"] = np.array(1000)
        np.savez(f"{tmp_path}/sens_{t}_fisher_{d}.npz", **f)
    bg = {o: {l: {p: torch.randn(E_, 3, r) for p in ("fc1", "fc2")} for l in (0, 2)} for o in ("util", "lp")}
    torch.save(bg, f"{tmp_path}/{t}_a.pt"); torch.save(bg, f"{tmp_path}/{t}_b.pt")

    def fake_ablation(configs, path):
        n, ns = 40, 10
        out = {"math_adv": rng.normal(size=n), "math_ntok": rng.integers(50, 100, n), "math_lp|base": rng.normal(-100, 1, n)}
        for c, m in configs.items():
            keep = float(np.mean(m))
            out[f"math_lp|{c}"] = out["math_lp|base"] + keep * out["math_adv"] * 5 + rng.normal(0, 0.1, n)
            for d in ("wiki", "code"):
                out[f"{d}_kl|{c}"] = keep * rng.uniform(5, 10, ns)
        for d in ("wiki", "code"):
            out[f"{d}_tok"] = np.full(ns, 1000)
        np.savez(path, **out)

    c1, _ = S.build_configs(S.load_scores(a))
    fake_ablation(c1, f"{tmp_path}/sens_{t}_ablate_p0of1.npz")
    S.cmd_report(a)
    rep = json.load(open(f"{tmp_path}/sens_{t}_report.json"))
    assert set(rep["verdict"]) == {"util_norm", "attr", "cost", "ratio", "mass"}
    c2, meta, _ = S.build_configs_t2(a)
    assert abs(meta["rank_attr_K50"]["kept_norm_mean"] - 0.5) < 0.1
    fake_ablation(c2, f"{tmp_path}/sens_{t}_ablate2_p0of1.npz")
    S.cmd_report2(a)
    rep2 = json.load(open(f"{tmp_path}/sens_{t}_report2.json"))
    assert set(rep2["verdict"]) == {"rank_attr", "rank_ratio"}
    assert rep2["alignment"]["bspace"]["util"]["0"]["self_consistency_frac_pos"] == 1.0


def _sc_1b(L=4, E_=128, seed=3):
    rng = np.random.default_rng(seed)
    z = lambda: rng.normal(size=(L, E_))
    sc = {"load": rng.dirichlet(np.ones(E_), size=L), "count": rng.integers(1, 100, (L, E_)).astype(float)}
    for k in ("U1a", "U1b", "U0a", "U0b"):
        sc[k] = z()
    for k in ("Fwiki_a", "Fwiki_b", "Fcode_a", "Fcode_b"):
        sc[k] = rng.gamma(0.5, size=(L, E_))
    return sc


def test_build_configs_1b_masks():
    sc = _sc_1b()
    cfg = S.build_configs_1b(sc)
    fs = S.family_scores(sc)
    cost = fs["_cost"]
    Fw = sc["Fwiki_a"] + sc["Fwiki_b"]
    load64 = S.topm_mask(sc["load"], 64).astype(bool)
    for k in (2, 4, 8, 16):
        m = cfg[f"costx{k}"].astype(bool)
        assert (m.sum(1) == 128 - k).all()
        top = np.argsort(-cost, 1)[:, :k]
        assert not np.take_along_axis(m, top, 1).any()  # the k costliest are dropped
    assert np.array_equal(cfg["costx16"], S.topm_mask(-cost, 112))  # == Tier-1 cost_M112
    for k in (4, 8, 16):
        c, r = cfg[f"load64_costx{k}"].astype(bool), cfg[f"load64_randx{k}"].astype(bool)
        topk = S.topm_mask(cost, k).astype(bool)
        assert np.array_equal(c, load64 & ~topk)
        assert (r <= load64).all() and (r.sum(1) == c.sum(1)).all()  # size-matched, inside load64
        assert not np.array_equal(c, r)
    assert (cfg["randx16"].sum(1) == 112).all()
    w = cfg["costwikix16"].astype(bool)
    assert not np.take_along_axis(w, np.argsort(-Fw, 1)[:, :16], 1).any()
    for ref in ("load_M32", "load_M64", "load_M96"):
        assert np.array_equal(cfg[ref], S.topm_mask(sc["load"], int(ref[6:])))
    assert "full" in cfg


def _fake_res(pairs_ok):
    """res[c]['vs_ref'] dicts: pairs_ok maps (c, ref) -> (dK_hi, dRnll_lo)."""
    res = {}
    for (c, ref), (khi, rlo) in pairs_ok.items():
        res.setdefault(c, {})[f"vs_{ref}"] = {"K_rel": {"v": 0, "lo": khi - 1, "hi": khi}, "R_nll": {"v": 0, "lo": rlo, "hi": rlo + 1}}
    return res


def test_verdict_1b_rules():
    good, bad_k, bad_r = (-0.01, -0.02), (0.01, -0.02), (-0.01, -0.05)
    pairs = dict.fromkeys(S.T1B_H1_PAIRS + S.T1B_H2_PAIRS, bad_k)
    pairs[S.T1B_H1_PAIRS[0]] = good
    pairs[S.T1B_H1_PAIRS[1]] = good
    pairs[S.T1B_H1_PAIRS[2]] = bad_r
    pairs[S.T1B_H2_PAIRS[0]] = good
    res = _fake_res(pairs)
    res["costwikix16"] = res.get("costwikix16", {}); res["costcodex16"] = {}
    res["costwikix16"].update({"K_code_rel": {"v": 0.3}, "K_wiki_rel": {"v": 0.2}})
    res["costcodex16"].update({"K_code_rel": {"v": 0.25}, "K_wiki_rel": {"v": 0.35}})
    v = S.verdict_1b(res)
    assert v["H1"]["pass"] == [True, True, False] and v["H1"]["holds"] is True
    assert v["H2"]["pass"] == [True, False, False, False] and v["H2"]["holds"] is False
    assert v["H3"]["holds"] is False  # 0.35 > 1.5 * 0.2
    res["costcodex16"]["K_wiki_rel"]["v"] = 0.29
    assert S.verdict_1b(res)["H3"]["holds"] is True
    assert v["outcome"].startswith("H1 only")


def test_random_probe_keeps_shape_norm_and_randomizes_direction():
    # Zero-shot (adapter-free) Fisher mask: replace the shared adapter's B and A with seeded random matrices of the same
    # shape and Frobenius norm, so the expert ranking cannot use the trained update direction.
    import torch
    torch.manual_seed(123)
    lora = [{"fc1": (torch.randn(1, 6, 3), torch.randn(1, 3, 5), 1.5), "fc2": (torch.randn(1, 5, 3), torch.randn(1, 3, 4), 1.5)}
            for _ in range(2)]
    r0 = S.random_probe(lora, seed=0)
    r0b = S.random_probe(lora, seed=0)
    r1 = S.random_probe(lora, seed=1)
    for L in range(2):
        for p in ("fc1", "fc2"):
            (B, A, s), (Bn, An, sn) = lora[L][p], r0[L][p]
            assert Bn.shape == B.shape and An.shape == A.shape and sn == s
            assert torch.allclose(Bn.norm(), B.norm(), rtol=1e-4) and torch.allclose(An.norm(), A.norm(), rtol=1e-4)
            cos = torch.nn.functional.cosine_similarity(Bn.flatten(), B.flatten(), dim=0)
            assert abs(float(cos)) < 0.9
            assert torch.equal(Bn, r0b[L][p][0]) and not torch.equal(Bn, r1[L][p][0])


def test_random_probe_accepts_load_adapter_dict():
    # D.load_adapter returns {layer_index: {"fc1": (B, A, s), "fc2": ...}} (a dict, not a list).
    import torch
    ad = {L: {"fc1": (torch.randn(1, 6, 3), torch.randn(1, 3, 5), 1.5)} for L in (0, 1, 2)}
    r = S.random_probe(ad, seed=0)
    assert sorted(r) == [0, 1, 2]
    assert r[2]["fc1"][0].shape == (1, 6, 3)
    assert torch.allclose(r[1]["fc1"][1].norm(), ad[1]["fc1"][1].norm(), rtol=1e-4)
