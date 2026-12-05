"""CPU tests for lmeval_gated.py on a tiny random Qwen3-MoE (no GPU, no 30B load, no dataset downloads).

Run inside the container, in the separate lm-eval venv:
  CUDA_VISIBLE_DEVICES="" HF_HOME=/mnt/work/dev_patel/lora_research/hf HF_HUB_OFFLINE=1 \
    /mnt/work/dev_patel/lora_research/venv/lmeval/bin/python -m pytest -q scripts/test_lmeval_gated.py

The tiny model uses the real (cached) Qwen3 tokenizer, so requests go through HFLM's own tokenization and batching.
Adapters are fake (random shared factors in load_adapter's format) and pass through offline_lora_diag.adapter_to_layers,
as in a real run. The end-to-end test uses a local JSONL multiple-choice task instead of a hub dataset.
"""
import hashlib, json, os, sys, textwrap

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HOME", "/mnt/work/dev_patel/lora_research/hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, "/home/dev_patel/lora_research/scripts")
import offline_lora_diag as D  # noqa: E402
import lmeval_gated as G  # noqa: E402
from transformers import AutoTokenizer, Qwen3MoeConfig, Qwen3MoeForCausalLM  # noqa: E402

E, H, I, NL, R = 8, 32, 12, 2, 3
V = 151936  # Qwen3 vocab, so the real tokenizer's ids are valid


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    cfg = Qwen3MoeConfig(vocab_size=V, hidden_size=H, intermediate_size=48, moe_intermediate_size=I, num_hidden_layers=NL,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_experts=E, num_experts_per_tok=2,
                         norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[], max_position_embeddings=512)
    model = Qwen3MoeForCausalLM(cfg).to(torch.bfloat16).eval()  # bf16 like the real run
    for n, p in model.named_parameters():
        p.requires_grad_(False)
        if "experts" in n:
            torch.nn.init.normal_(p, std=0.2)
    experts = G.install_hook(model)
    tok = AutoTokenizer.from_pretrained(D.MODEL)
    g = torch.Generator().manual_seed(1)
    # load_adapter format: {layer: {"fc1": (B [1|E, out, r], A [1|E, r, in], scale), "fc2": ...}}
    ad = {L: {"fc1": (torch.randn(1, 2 * I, R, generator=g) * 0.5, torch.randn(1, R, H, generator=g) * 0.5, 0.7),
              "fc2": (torch.randn(1, H, R, generator=g) * 0.5, torch.randn(1, R, I, generator=g) * 0.5, 0.7)}
          for L in range(NL)}
    lora = D.adapter_to_layers(ad, experts)
    lm = G.make_lm(model, tok, batch_size=2)
    return model, tok, experts, ad, lora, lm


REQS = [("The capital of France is", " Paris"), ("def add(a, b):\n    return", " a + b"),
        ("Question: 2 + 2 = ?\nAnswer:", " 4")]


def _ids(tok):
    enc = tok(["The quick brown fox jumps over the lazy dog", "Mixture of experts with low rank adapters!"],
              return_tensors="pt", padding=True)
    return enc["input_ids"]


def _logits(lm, ids):
    return lm._model_call(ids).float()


def _ll(lm):
    from lm_eval.api.instance import Instance
    reqs = [Instance(request_type="loglikelihood", doc={}, arguments=a, idx=i) for i, a in enumerate(REQS)]
    return np.array([ll for ll, _ in lm.loglikelihood(reqs, disable_tqdm=True)])


def _gate(tmp_path, phi, name="g.npz"):
    p = tmp_path / name
    np.savez(p, phi=np.asarray(phi, dtype=np.float32))
    return str(p)


# ---------------------------------------------------------------------------------------- (a) adapter changes logits
def test_nonzero_adapter_changes_hflm_logits(tiny):
    model, tok, experts, ad, lora, lm = tiny
    ids = _ids(tok)
    G.apply_state(experts, None, None)
    base, base_ll = _logits(lm, ids), _ll(lm)
    G.apply_state(experts, lora, None)
    ad_logits, ad_ll = _logits(lm, ids), _ll(lm)
    assert (ad_logits - base).abs().max() > 1e-2
    assert np.abs(ad_ll - base_ll).max() > 1e-3
    # the wrapper sees exactly what the model sees
    assert torch.equal(ad_logits, model(ids).logits.float())
    G.apply_state(experts, None, None)
    assert torch.equal(_logits(lm, ids), base)


# ---------------------------------------------------------------------------------------- (b) zero gate == base
def test_all_zero_gate_equals_base_exactly(tiny, tmp_path):
    model, tok, experts, ad, lora, lm = tiny
    ids = _ids(tok)
    G.apply_state(experts, None, None)
    base, base_ll = _logits(lm, ids), _ll(lm)
    phi = G.apply_state(experts, lora, _gate(tmp_path, np.zeros((NL, E))))
    assert phi.shape == (NL, E) and phi.max() == 0
    assert torch.equal(_logits(lm, ids), base)
    assert np.array_equal(_ll(lm), base_ll)
    G.apply_state(experts, None, None)


def test_all_one_gate_equals_ungated(tiny, tmp_path):
    model, tok, experts, ad, lora, lm = tiny
    ids = _ids(tok)
    G.apply_state(experts, lora, None)
    full = _logits(lm, ids)
    G.apply_state(experts, lora, _gate(tmp_path, np.ones((NL, E))))
    assert torch.equal(_logits(lm, ids), full)
    G.apply_state(experts, None, None)


# ---------------------------------------------------------------------------------------- (c) one-expert gate
def _hit_expert(model, ids, L):
    """An expert that layer L actually routes tokens of `ids` to (with the adapter on)."""
    seen = {}
    h = model.model.layers[L].mlp.gate.register_forward_hook(lambda m, i, o: seen.__setitem__("idx", o[2]))
    model(ids)
    h.remove()
    return int(torch.bincount(seen["idx"].reshape(-1), minlength=E).argmax())


def test_gating_one_expert_acts_only_through_that_expert(tiny, tmp_path):
    model, tok, experts, ad, lora, lm = tiny
    ids = _ids(tok)
    G.apply_state(experts, None, None)
    base = _logits(lm, ids)
    G.apply_state(experts, lora, None)
    full = _logits(lm, ids)
    L = 1
    e = _hit_expert(model, ids, L)
    phi = np.ones((NL, E)); phi[L, e] = 0.0
    G.apply_state(experts, lora, _gate(tmp_path, phi))
    gated = _logits(lm, ids)
    # partial gate differs from both the full adapter and no adapter
    assert (gated - full).abs().max() > 1e-3
    assert (gated - base).abs().max() > 1e-3
    # ...and equals the ungated adapter whose delta is removed for expert e of layer L only (per-expert B with B_e = 0)
    ad2 = {k: dict(v) for k, v in ad.items()}
    for p in ("fc1", "fc2"):
        B, A, s = ad[L][p]
        Bx = B.expand(E, *B.shape[1:]).clone()
        Bx[e] = 0
        ad2[L][p] = (Bx, A, s)
    G.apply_state(experts, D.adapter_to_layers(ad2, experts), None)
    assert torch.equal(_logits(lm, ids), gated)
    # a fractional gate on that expert lies strictly between
    phi[L, e] = 0.5
    G.apply_state(experts, lora, _gate(tmp_path, phi, "half.npz"))
    half = _logits(lm, ids)
    assert (half - gated).abs().max() > 1e-4 and (half - full).abs().max() > 1e-4
    G.apply_state(experts, None, None)


def test_gate_shape_mismatch_raises(tiny, tmp_path):
    model, tok, experts, ad, lora, lm = tiny
    with pytest.raises(ValueError, match="shape"):
        G.apply_state(experts, lora, _gate(tmp_path, np.ones((NL + 1, E))))
    G.apply_state(experts, None, None)


# ---------------------------------------------------------------------------------------- CLI
def test_cli_defaults_and_fewshot_overrides():
    a = G.parse_args(["--run", "r", "--step", "7"])
    assert a.tasks == ["mmlu", "hellaswag", "arc_challenge"]
    assert G.fewshot_for(a) == {"mmlu": 5, "hellaswag": 10, "arc_challenge": 25}
    a = G.parse_args(["--run", "r", "--step", "7", "--tasks", "mmlu,humaneval,mbpp,piqa", "--num_fewshot", "mmlu=0",
                      "--allow_code_eval"])
    assert G.fewshot_for(a) == {"mmlu": 0, "humaneval": 0, "mbpp": 3, "piqa": None}
    a = G.parse_args(["--base", "--tasks", "hellaswag", "--num_fewshot", "3"])
    assert G.fewshot_for(a) == {"hellaswag": 3}
    assert a.out.endswith("results/downstream/base.json")


def test_cli_rejects_bad_combinations():
    with pytest.raises(SystemExit):
        G.parse_args(["--run", "r", "--step", "7", "--tasks", "mmlu,humaneval"])  # code task without opt-in
    with pytest.raises(SystemExit):
        G.parse_args(["--base", "--gate", "g.npz"])
    with pytest.raises(SystemExit):
        G.parse_args(["--tasks", "mmlu"])  # neither --base nor --run/--step


# ---------------------------------------------------------------------------------------- (d) end to end + provenance
def _mock_task(d):
    rows = [{"q": f"Question {i}: which word is a color?", "choices": ["red", "dog", "run", "seven"], "label": 0}
            for i in range(6)]
    data = d / "mock.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "mock_mc.yaml").write_text(textwrap.dedent(f"""\
        task: mock_mc
        dataset_path: json
        dataset_kwargs:
          data_files:
            test: {data}
        test_split: test
        fewshot_split: test
        output_type: multiple_choice
        doc_to_text: "{{{{q}}}}\\nAnswer:"
        doc_to_choice: "{{{{choices}}}}"
        doc_to_target: "{{{{label}}}}"
        metric_list:
          - metric: acc
            aggregation: mean
            higher_is_better: true
        metadata:
          version: 1.0
        """))
    return str(d)


def test_end_to_end_json_has_metrics_and_gate_provenance(tiny, tmp_path):
    model, tok, experts, ad, lora, lm = tiny
    phi = np.ones((NL, E)); phi[0, :4] = 0.0
    gpath = _gate(tmp_path, phi)
    out = tmp_path / "out" / "x.json"
    a = G.parse_args(["--run", "fake_run", "--step", "12", "--gate", gpath, "--tasks", "mock_mc", "--num_fewshot",
                      "mock_mc=1", "--limit", "4", "--batch_size", "2", "--include_path", _mock_task(tmp_path),
                      "--out", str(out)])
    res = G.evaluate(a, model, tok, experts, lora, extra={"adapter": {"note": "fake"}})
    j = json.loads(out.read_text())
    assert j == json.loads(json.dumps(res))
    p = j["provenance"]
    assert p["gate"]["sha256"] == hashlib.sha256(open(gpath, "rb").read()).hexdigest()
    assert p["gate"]["path"] == os.path.abspath(gpath)
    assert p["gate"]["mean_phi"] == pytest.approx(phi.mean())
    assert p["run"] == "fake_run" and p["step"] == 12 and p["base"] is False
    assert p["tasks"] == ["mock_mc"] and p["num_fewshot"] == {"mock_mc": 1} and p["limit"] == 4
    assert p["lm_eval_version"] and p["torch_version"] == torch.__version__
    assert p["adapter"] == {"note": "fake"}
    m = j["results"]["mock_mc"]
    assert 0.0 <= m["acc,none"] <= 1.0 and "acc_stderr,none" in m
    assert j["n_samples"]["mock_mc"]["effective"] == 4
    assert j["configs"]["mock_mc"]["num_fewshot"] == 1
    G.apply_state(experts, None, None)


def test_end_to_end_base_has_no_gate(tiny, tmp_path):
    model, tok, experts, ad, lora, lm = tiny
    out = tmp_path / "base.json"
    a = G.parse_args(["--base", "--tasks", "mock_mc", "--limit", "2", "--include_path", _mock_task(tmp_path),
                      "--out", str(out)])
    G.evaluate(a, model, tok, experts, None)
    p = json.loads(out.read_text())["provenance"]
    assert p["base"] is True and p["gate"] is None and p["run"] is None
    assert all(ex._lora is None for ex in experts)


def test_log_samples_writes_per_doc_sidecar_for_paired_tests(tiny, tmp_path):
    # Paired per-question comparisons between arms need per-doc correctness, not just the aggregate.
    model, tok, experts, ad, lora, lm = tiny
    out = tmp_path / "s.json"
    a = G.parse_args(["--base", "--tasks", "mock_mc", "--limit", "4", "--batch_size", "2", "--log_samples",
                      "--include_path", _mock_task(tmp_path), "--out", str(out)])
    G.evaluate(a, model, tok, experts, None)
    G.evaluate(a, model, tok, experts, None)  # a rerun into the same --out must not duplicate rows
    rows = [json.loads(l) for l in open(str(out) + ".samples.jsonl")]
    assert len(rows) == 4 and sorted(r["doc_id"] for r in rows) == [0, 1, 2, 3]
    assert all(r["task"] == "mock_mc" and r["acc"] in (0.0, 1.0) for r in rows)
    agg = json.loads(out.read_text())["results"]["mock_mc"]["acc,none"]
    assert np.mean([r["acc"] for r in rows]) == pytest.approx(agg)
