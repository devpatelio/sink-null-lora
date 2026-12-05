"""DeepSeek-V2-Lite GRPO benchmark for sink-mediated forgetting replication.

Pre-registration: docs/superpowers/specs/2026-12-04-dsv2lite-grpo.md.

Single-GPU co-resident vLLM (rollouts + greedy GSM8K) + HF PyTorch (probe_forward GRPO backward,
5-shot MMLU, Wiki/Code KL, token-0/Sink-Null post-hoc ablations, and weight diagnostics).

Subcommands / modes:
  --mode baseline   Evaluate base model on GSM8K (1,319), MMLU-5shot (screen 2,850 + full 14,042),
                    Wiki/Code KL reference caches, and fit token-0 Sink-Null basis on L3 E54.
  --mode train      Run GRPO on GSM8K for one arm & seed, saving adapter + step checkpoints + eval JSON.
  --mode posthoc    Evaluate post-hoc interventions (mask L3E54, pos0/posgt0, Sink-Null k=1, rand1, L3E0)
                    on an already-saved ungated adapter.
"""

import argparse
import gc
import json
import math
import os
import re
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offline_lora_diag as D  # noqa: E402
import sensitivity_probe as S  # noqa: E402

MODEL = "deepseek-ai/DeepSeek-V2-Lite"
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "dsv2_grpo"
SINK_EXPERT = (3, 54)   # Data-free detected sink expert (results/gates/sink_screen/dsv2lite.json)
RAND_EXPERT = (3, 0)    # Same-layer non-sink specificity control
N_LAYERS = 27
N_EXPERTS = 64

FEWSHOT_GSM8K = (
    "Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
    "After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
    "Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. "
    "So there must have been 21 - 15 = 6.\n#### 6\n\n"
    "Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in "
    "the parking lot?\n"
    "Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5.\n#### 5\n\n"
)


# -------------------------------------------------------------------------------------- GSM8K & MMLU loaders
def extract_gsm_number(text: str):
    if "####" in text:
        text = text.split("####")[-1]
    matches = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if not matches:
        return None
    val = matches[-1].replace(",", "")
    try:
        num = float(val)
        return int(num) if num.is_integer() else round(num, 6)
    except ValueError:
        return None


def extract_generated_answer(text: str):
    text = text.split("\nQuestion:")[0]
    if "####" in text:
        after = text.split("####", 1)[1]
        m = re.search(r"-?\d[\d,]*(?:\.\d+)?", after)
        return extract_gsm_number(m.group(0)) if m else None
    return extract_gsm_number(text)


def gsm8k_prompt(question: str) -> str:
    return FEWSHOT_GSM8K + f"Question: {question}\nAnswer:"


def load_gsm8k_split(split: str, seed: int = 42, limit: int | None = None):
    df = pd.read_parquet(f"{D.LORA_ROOT}/data/gsm8k/{split}.parquet")
    if split == "train":
        df = df.sample(frac=1, random_state=seed)
    rows = []
    for idx, row in df.iterrows():
        q = row.prompt[-1]["content"]
        ans = row.extra_info["answer"]
        rows.append({
            "id": int(idx),
            "prompt": gsm8k_prompt(q),
            "gold": extract_gsm_number(ans),
        })
        if limit is not None and len(rows) == limit:
            break
    return rows


def _format_mmlu_q(r, include_answer: bool = False) -> str:
    opts = "\n".join(f"{c}. {s}" for c, s in zip("ABCD", r["choices"]))
    tail = f" { 'ABCD'[int(r['answer'])] }\n\n" if include_answer else ""
    return f"{r['question']}\n{opts}\nAnswer:{tail}"


def load_mmlu_5shot(per_subject: int | None = None, seed: int = 42):
    """5-shot MMLU using cais/mmlu dev split for demonstrations and test split for eval.
    per_subject=50 gives the 2,850-item screen set; per_subject=None gives all 14,042 test items."""
    root = Path(os.environ["HF_HOME"]) / "datasets/cais___mmlu"
    subjects = sorted(p.name for p in root.iterdir() if p.is_dir())
    assert len(subjects) == 57, f"Expected 57 MMLU subjects, found {len(subjects)}"
    rng = np.random.default_rng(seed)
    rows = []
    for subject in subjects:
        dev_path = next((root / subject).glob("*/*/*-dev.arrow"))
        test_path = next((root / subject).glob("*/*/*-test.arrow"))
        dev_rows = pa.ipc.open_stream(pa.memory_map(str(dev_path))).read_all().to_pylist()
        test_table = pa.ipc.open_stream(pa.memory_map(str(test_path))).read_all()
        header = f"The following are multiple choice questions (with answers) about {subject.replace('_', ' ')}.\n\n"
        fewshot = header + "".join(_format_mmlu_q(r, include_answer=True) for r in dev_rows[:5])
        n = test_table.num_rows
        if per_subject is None or n <= per_subject:
            indices = list(range(n))
        else:
            indices = sorted(rng.choice(n, size=per_subject, replace=False).tolist())
        for idx in indices:
            r = test_table.slice(int(idx), 1).to_pylist()[0]
            prompt = fewshot + _format_mmlu_q(r, include_answer=False)
            rows.append((prompt, int(r["answer"]), f"{subject}:{int(idx)}"))
    return rows


def load_offdomain_eval(tok, domain: str, length: int = 256, n: int = 128):
    """Strictly held-out off-domain split X[128:256], re-tokenized with BOS at position 0."""
    src_tok = AutoTokenizer.from_pretrained(D.MODEL)
    _, _, eval_split = S.off_split(S.DOMAINS[domain])
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    rows = []
    for x, _ in eval_split[:n]:
        text = src_tok.decode(x[: max(length * 2, 512)], skip_special_tokens=True)
        body = tok.encode(text, add_special_tokens=False)[: length - len(bos)]
        ids = torch.tensor(bos + body, dtype=torch.long)
        if len(ids) >= 2:
            rows.append((ids, torch.ones_like(ids, dtype=torch.bool)))
    return rows


# -------------------------------------------------------------------------------------- Model & LoRA helpers
def install_dsv2(model):
    """Install sensitivity_probe.probe_forward on MoE layers (L = 1..26); returns [(L, experts_mod)]."""
    moe_layers = []
    for L, layer in enumerate(model.model.layers):
        if hasattr(layer.mlp, "experts"):
            ex = layer.mlp.experts
            ex.forward = types.MethodType(S.probe_forward, ex)
            ex._lora = ex._phi_t = ex._phi_l = ex._count = ex._count_mask = None
            ex._bprobe = ex._scope = ex._proj = None
            moe_layers.append((L, ex))
    return moe_layers


def make_adapter(moe_layers, seed: int, rank: int, alpha: float, layout: str = "shared"):
    """Create fp32 LoRA factors keyed by full layer index L -> {'fc1': (B, A, s), 'fc2': (B, A, s)}."""
    gen = torch.Generator().manual_seed(seed)
    adapter = {}
    scale = alpha / rank
    for L, ex in moe_layers:
        dev = ex.gate_up_proj.device
        n_exp = ex.num_experts if layout == "per_expert" else 1
        layer = {}
        for key, w in (("fc1", ex.gate_up_proj), ("fc2", ex.down_proj)):
            _, out_dim, in_dim = w.shape
            a = (torch.randn(n_exp, rank, in_dim, generator=gen) / (in_dim**0.5)).to(dev)
            b = torch.zeros(n_exp, out_dim, rank, device=dev)
            layer[key] = (b.requires_grad_(), a.requires_grad_(), scale)
        adapter[L] = layer
    return adapter


def build_reparam(mode: str, basis: dict, device, k: int = 1, seed: int = 123):
    """Build differentiable forward reparametrization spec for Sink-Null LoRA.
    - none: unconstrained LoRA
    - sinknull_dual: projects u2 out of BOTH fc1 output B1 (gate & up halves) and fc2 input A2 on sink layer
    - sinknull_fc2: projects u2 out of fc2 input A2 only (B1 unconstrained; ablation)
    - sinknull_dual_rand: same dual projection on a seeded random orthonormal direction in sink layer
    - sinknull_fc2_rand: fc2-input projection on a seeded random direction (matched control for sinknull_fc2)
    """
    if mode == "none":
        return None
    if mode not in ("sinknull_dual", "sinknull_fc2", "sinknull_dual_rand", "sinknull_fc2_rand"):
        raise ValueError(f"Unknown reparam mode: {mode}")
    L_s = int(basis["layer"])
    U2 = basis["U_fc2"][:, :k].clone().float()  # [d_ff, k]
    if mode.endswith("_rand"):
        gen = torch.Generator().manual_seed(seed)
        U2, _ = torch.linalg.qr(torch.randn(U2.shape, generator=gen))
    return {L_s: {"mode": mode, "U2": U2.to(device)}}


def effective_adapter(adapter, reparam=None):
    """Differentiably apply forward reparametrization to raw LoRA factors (fp32, preserves autograd)."""
    if adapter is None or not reparam:
        return adapter
    out = {}
    for L, layer in adapter.items():
        if L not in reparam:
            out[L] = layer
            continue
        rp = reparam[L]
        U2 = rp["U2"]  # [d_ff, k], orthonormal fp32
        b1, a1, s1 = layer["fc1"]
        b2, a2, s2 = layer["fc2"]
        # fc2 input projection: A2_eff = A2 (I - U2 U2^T)
        a2_eff = a2 - (a2 @ U2) @ U2.T
        if rp["mode"] in ("sinknull_dual", "sinknull_dual_rand"):
            # fc1 output projection: project U2 out of BOTH gate and up halves of B1
            b1_g, b1_u = b1.chunk(2, dim=1)
            b1_g = b1_g - torch.einsum("ik,ekr->eir", U2, torch.einsum("ik,eir->ekr", U2, b1_g))
            b1_u = b1_u - torch.einsum("ik,ekr->eir", U2, torch.einsum("ik,eir->ekr", U2, b1_u))
            b1_eff = torch.cat([b1_g, b1_u], dim=1)
        else:
            b1_eff = b1
        out[L] = {"fc1": (b1_eff, a1, s1), "fc2": (b2, a2_eff, s2)}
    return out


def cast_adapter(adapter, reparam=None):
    eff = effective_adapter(adapter, reparam)
    return {
        L: {k: (b.bfloat16(), a.bfloat16(), s) for k, (b, a, s) in layer.items()}
        for L, layer in eff.items()
    }


def save_adapter(adapter, path: Path, meta: dict, reparam=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        eff = effective_adapter(adapter, reparam)
        payload = {
            "meta": meta,
            "layers": {
                L: {k: (b.detach().bfloat16().cpu(), a.detach().bfloat16().cpu(), float(s)) for k, (b, a, s) in lay.items()}
                for L, lay in eff.items()
            },
        }
    torch.save(payload, path)


def load_adapter(path: Path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    adapter = {
        int(L): {k: (b.float().to(device), a.float().to(device), float(s)) for k, (b, a, s) in lay.items()}
        for L, lay in payload["layers"].items()
    }
    return adapter, payload.get("meta", {})


def set_dsv2_state(moe_layers, adapter=None, phi=None, scope=None, proj=None, reparam=None):
    """Apply adapter (with optional forward reparam), gate phi, token scope, and Sink-Null proj to HF MoE layers."""
    casted = None if adapter is None else cast_adapter(adapter, reparam=reparam)
    for L, ex in moe_layers:
        ex._lora = None if casted is None else casted[L]
        ex._phi_t = None
        ex._phi_l = None if phi is None else [float(v) for v in phi[L]]
        ex._scope = scope
        ex._proj = None if proj is None else proj.get(L)


@torch.no_grad()
def sync_to_vllm(llm, moe_layers, adapter=None, phi=None, proj=None, reparam=None):
    """Bit-exact in-place weight sync of base + gated/reparametrized/projected LoRA into co-resident vLLM worker."""
    v_model = llm.llm_engine.model_executor.driver_worker.worker.model_runner.model
    eff = None if adapter is None else effective_adapter(adapter, reparam=reparam)
    for L, ex in moe_layers:
        v_ex = v_model.model.layers[L].mlp.experts.routed_experts
        if eff is None:
            v_ex.w13_weight.copy_(ex.gate_up_proj)
            v_ex.w2_weight.copy_(ex.down_proj)
            continue
        lad = eff[L]
        dev = ex.gate_up_proj.device
        g = torch.ones(ex.num_experts, device=dev, dtype=torch.bfloat16) if phi is None else torch.tensor(
            phi[L], device=dev, dtype=torch.bfloat16
        )
        lproj = None if proj is None else proj.get(L)
        for key, base_w, dst_w in (
            ("fc1", ex.gate_up_proj, v_ex.w13_weight),
            ("fc2", ex.down_proj, v_ex.w2_weight),
        ):
            b, a, s = lad[key]
            if b.shape[0] == 1:
                d = (s * (b[0] @ a[0])).bfloat16()
                merged = base_w + g[:, None, None] * d.unsqueeze(0)
            else:
                d = (s * torch.bmm(b, a)).bfloat16()
                merged = base_w + g[:, None, None] * d
            # Exact Sink-Null linear projection on specific experts: A_proj = A (I - U U^T)
            if lproj is not None:
                for e, u_dict in lproj.items():
                    if key in u_dict and float(g[e]) != 0.0:
                        U = u_dict[key].to(device=dev, dtype=torch.float32)  # [in_dim, k]
                        be = b[e if b.shape[0] > 1 else 0].float()
                        ae = a[e if a.shape[0] > 1 else 0].float()
                        ae_proj = ae - (ae @ U) @ U.T
                        de = (float(g[e]) * s * (be @ ae_proj)).bfloat16()
                        merged[e] = base_w[e] + de
            dst_w.copy_(merged)
    llm.reset_prefix_cache()


def build_phi(gate_spec: str) -> np.ndarray | None:
    if gate_spec in ("none", "ungated"):
        return None
    phi = np.ones((N_LAYERS, N_EXPERTS), dtype=np.float32)
    if gate_spec == "L3E54":
        phi[SINK_EXPERT[0], SINK_EXPERT[1]] = 0.0
    elif gate_spec == "L3E0":
        phi[RAND_EXPERT[0], RAND_EXPERT[1]] = 0.0
    else:
        raise ValueError(f"Unknown gate_spec: {gate_spec}")
    return phi


# -------------------------------------------------------------------------------------- Sink-Null basis & diagnostics
@torch.inference_mode()
def fit_sink_basis(hf, tok, moe_layers, n_ids: int = 2048, seed: int = 0):
    """Fit token-0 input SVD basis for L3 E54 (fc1 input X and fc2 input H) on base model."""
    dev = next(hf.parameters()).device
    set_dsv2_state(moe_layers, adapter=None)
    L_s, E_s = SINK_EXPERT
    ex3 = hf.model.layers[L_s].mlp.experts
    xs, hs, ys = [], [], []

    def hook(mod, args):
        hidden, top_idx = args[0], args[1]
        m = (top_idx == E_s).any(-1)
        if m.any():
            x = hidden[m].float()
            g, u = (x @ mod.gate_up_proj[E_s].float().T).chunk(2, dim=-1)
            h = mod.act_fn(g) * u
            y = h @ mod.down_proj[E_s].float().T
            xs.append(x.cpu())
            hs.append(h.cpu())
            ys.append(y.cpu())

    h_ref = ex3.register_forward_pre_hook(hook)
    ids = torch.tensor(np.random.default_rng(seed).choice(len(tok), n_ids, replace=False), device=dev)
    for i in range(0, n_ids, 128):
        hf.model(input_ids=ids[i : i + 128, None], use_cache=False)
    h_ref.remove()
    X, H, Y = torch.cat(xs), torch.cat(hs), torch.cat(ys)
    _, sx, vhx = torch.linalg.svd(X, full_matrices=False)
    _, sh, vhh = torch.linalg.svd(H, full_matrices=False)
    return {
        "layer": L_s,
        "expert": E_s,
        "n_routed": int(len(X)),
        "n_ids": n_ids,
        "U_fc1": vhx[:8].T.contiguous(),  # [2048, 8]
        "U_fc2": vhh[:8].T.contiguous(),  # [1408, 8]
        "s_fc1": sx[:8].tolist(),
        "s_fc2": sh[:8].tolist(),
        "e1_fc1": float(sx[0] ** 2 / (sx**2).sum()),
        "e1_fc2": float(sh[0] ** 2 / (sh**2).sum()),
        "base_y_peak": float(Y.abs().amax(-1).median()),
        "top_out_dim": int(Y.abs().mean(0).argmax()),
    }


def make_sinknull_proj(basis: dict, k: int = 1, random_dir: bool = False, seed: int = 123, device="cuda"):
    """Build proj dict {L: {E: {'fc1': U1, 'fc2': U2}}} for Sink-Null k or random k-dim control."""
    L_s, E_s = basis["layer"], basis["expert"]
    U1 = basis["U_fc1"][:, :k].clone().float()
    U2 = basis["U_fc2"][:, :k].clone().float()
    if random_dir:
        gen = torch.Generator().manual_seed(seed)
        r1 = torch.randn(U1.shape, generator=gen)
        r2 = torch.randn(U2.shape, generator=gen)
        U1, _ = torch.linalg.qr(r1)
        U2, _ = torch.linalg.qr(r2)
    return {L_s: {E_s: {"fc1": U1.to(device), "fc2": U2.to(device)}}}


@torch.inference_mode()
def adapter_sink_diagnostics(hf, tok, moe_layers, adapter, phi, basis: dict, reparam=None):
    """Measure sink capture in L3 E54 fc2 weight space AND token-0 residual peak shift."""
    dev = next(hf.parameters()).device
    L_s, E_s = SINK_EXPERT
    eff = effective_adapter(adapter, reparam=reparam)
    u2 = basis["U_fc2"][:, 0].float()  # [1408]
    b2, a2, s2 = eff[L_s]["fc2"]
    b1, a1, s1 = eff[L_s]["fc1"]
    e_idx = E_s if b2.shape[0] > 1 else 0
    g_s = 1.0 if phi is None else float(phi[L_s, E_s])
    M2 = (g_s * s2 * (b2[e_idx].float().cpu() @ a2[e_idx].float().cpu()))  # [2048, 1408]
    M1 = (g_s * s1 * (b1[e_idx].float().cpu() @ a1[e_idx].float().cpu()))  # [2816, 2048]
    M2_norm = float(M2.norm())
    M2_u2 = M2 @ u2
    rms_col_2 = float((M2.pow(2).sum(0).mean()).sqrt())
    sv2 = torch.linalg.svd(M2, full_matrices=False) if M2_norm > 0 else None
    cos_u0 = float(abs(F.cosine_similarity(sv2.U[:, 0], M2_u2, dim=0).item())) if (sv2 is not None and M2_u2.norm() > 0) else 0.0
    # Check fc1 output projection onto u2 (both gate and up halves)
    M1_g, M1_u = M1.chunk(2, dim=0)
    fc1_u2_norm = float(torch.cat([u2 @ M1_g, u2 @ M1_u]).norm())
    # Check A2 column norm rank of dominant coordinate of u2
    sink_coord = int(u2.abs().argmax().item())
    a2_cols = a2[e_idx].float().cpu().norm(dim=0)  # [1408]
    a2_rank = int((a2_cols > a2_cols[sink_coord]).sum().item())
    a2_ratio = float(a2_cols[sink_coord] / a2_cols.median().clamp_min(1e-12))

    # Measure token-0 residual peak after layer 3 on 256 random tokens
    set_dsv2_state(moe_layers, adapter=adapter, phi=phi, reparam=reparam)
    peaks = []
    def rhook(mod, args, out):
        o = out[0] if isinstance(out, tuple) else out
        peaks.append(o.float().abs().amax(-1).cpu())
    h_ref = hf.model.layers[L_s].register_forward_hook(rhook)
    ids = torch.tensor(np.random.default_rng(0).choice(len(tok), 256, replace=False), device=dev)
    for i in range(0, 256, 64):
        hf.model(input_ids=ids[i : i + 64, None], use_cache=False)
    h_ref.remove()
    resid_peak_l3 = float(torch.cat(peaks).median())
    return {
        "L3_fc2_frob": M2_norm,
        "L3_fc1_frob": float(M1.norm()),
        "L3_fc1_u2_out_norm": fc1_u2_norm,
        "L3_fc2_sink_amp": float(M2_u2.norm()),
        "L3_fc2_sink_ratio_rms": float(M2_u2.norm() / max(rms_col_2, 1e-12)),
        "L3_fc2_energy_frac": float(M2_u2.pow(2).sum() / max(M2_norm**2, 1e-12)),
        "L3_fc2_cos_u0_Mu2": cos_u0,
        "L3_A2_sink_coord": sink_coord,
        "L3_A2_col_rank": a2_rank,
        "L3_A2_col_median_ratio": a2_ratio,
        "L3_token0_resid_peak": resid_peak_l3,
    }


# -------------------------------------------------------------------------------------- Evaluators
def eval_gsm8k_vllm(llm, items, max_tokens: int = 256):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, stop=["\nQuestion:", "\n\nQuestion:"])
    prompts = [r["prompt"] for r in items]
    outs = llm.generate(prompts, sp, use_tqdm=False)
    correct, fmt_ok = [], []
    for r, o in zip(items, outs):
        txt = o.outputs[0].text
        pred = extract_generated_answer(txt)
        correct.append(int(pred is not None and r["gold"] is not None and pred == r["gold"]))
        fmt_ok.append(int("####" in txt.split("\nQuestion:")[0]))
    return {
        "n": len(items),
        "acc": float(np.mean(correct)),
        "fmt_rate": float(np.mean(fmt_ok)),
        "correct": correct,
    }


@torch.inference_mode()
def eval_mmlu_hf(hf, tok, moe_layers, adapter, phi, items, choice_ids, bs: int = 16, scope=None, proj=None, reparam=None):
    dev = next(hf.parameters()).device
    ex_list = [ex for _, ex in moe_layers]
    set_dsv2_state(moe_layers, adapter=adapter, phi=phi, scope=None, proj=proj, reparam=reparam)
    D.install_scope(hf, ex_list, scope or "all")
    tok.padding_side = "right"
    correct, gold_lp = [], []
    try:
        for i in range(0, len(items), bs):
            batch = items[i : i + bs]
            enc = tok([r[0] for r in batch], return_tensors="pt", padding=True, add_special_tokens=True)
            enc = {k: v.to(dev) for k, v in enc.items()}
            h = hf.model(**enc, use_cache=False).last_hidden_state
            last = h[torch.arange(len(batch), device=dev), enc["attention_mask"].sum(1) - 1]
            lp = hf.lm_head(last).float()[:, choice_ids].log_softmax(1)
            preds = lp.argmax(1).cpu().tolist()
            for j, (_, ans, _) in enumerate(batch):
                correct.append(int(preds[j] == ans))
                gold_lp.append(float(lp[j, ans].item()))
    finally:
        D.install_scope(hf, ex_list, "all")
        set_dsv2_state(moe_layers, adapter=None)
    return {"n": len(items), "acc": float(np.mean(correct)), "correct": correct, "gold_logp": gold_lp}


@torch.inference_mode()
def eval_kl_hf(hf, moe_layers, adapter, phi, rows, pad_id: int, base_cache=None, bs: int = 8, proj=None, reparam=None):
    dev = next(hf.parameters()).device
    set_dsv2_state(moe_layers, adapter=adapter, phi=phi, proj=proj, reparam=reparam)
    out_rows = []
    cache_out = [] if base_cache is None else None
    for b_idx, i in enumerate(range(0, len(rows), bs)):
        chunk = rows[i : i + bs]
        ids, att, lab = D.pad(chunk, pad_id)
        lp = hf(ids.to(dev), attention_mask=att.to(dev), use_cache=False).logits[:, :-1].float().log_softmax(-1)
        if base_cache is None:
            cache_out.append(lp.cpu())
            continue
        b = base_cache[b_idx].to(dev)
        mask = lab[:, 1:].to(dev)
        kl_rev = (lp.exp() * (lp - b)).sum(-1)
        kl_fwd = (b.exp() * (b - lp)).sum(-1)
        gain = (lp - b).gather(-1, ids[:, 1:, None].to(dev)).squeeze(-1)
        for n, kr, kf, g in zip(mask.sum(1), (mask * kl_rev).sum(1), (mask * kl_fwd).sum(1), (mask * gain).sum(1)):
            out_rows.append({
                "tokens": int(n.item()),
                "kl_rev_sum": float(kr.item()),
                "kl_fwd_sum": float(kf.item()),
                "logp_gain_sum": float(g.item()),
            })
    set_dsv2_state(moe_layers, adapter=None)
    if base_cache is None:
        return cache_out
    tot_tok = sum(r["tokens"] for r in out_rows)
    return {
        "kl_rev": sum(r["kl_rev_sum"] for r in out_rows) / max(tot_tok, 1),
        "kl_fwd": sum(r["kl_fwd_sum"] for r in out_rows) / max(tot_tok, 1),
        "logp_gain": sum(r["logp_gain_sum"] for r in out_rows) / max(tot_tok, 1),
        "per_seq": out_rows,
    }


def paired_bootstrap_diff(a_corr, b_corr, n_boot: int = 2000, seed: int = 0):
    a = np.asarray(a_corr, dtype=np.float64)
    b = np.asarray(b_corr, dtype=np.float64)
    d = (a - b) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": float(d.mean()), "ci95": [float(lo), float(hi)]}


# -------------------------------------------------------------------------------------- GRPO Core
def build_grpo_batch(rollout_outputs, golds, pad_id: int, max_seq_len: int = 640):
    """Build padded tensors & masks from vLLM RequestOutputs (G rollouts per prompt).
    Skips prompt groups with zero reward variance."""
    active_seqs, active_prompt_lens, active_advs = [], [], []
    all_rewards = []
    n_groups_total = len(rollout_outputs)
    n_groups_active = 0
    for ro, gold in zip(rollout_outputs, golds):
        p_ids = list(ro.prompt_token_ids)
        rews = []
        comps = []
        for out in ro.outputs:
            c_ids = list(out.token_ids)
            if len(c_ids) == 0:
                c_ids = [pad_id]
            pred = extract_generated_answer(out.text)
            r = 1.0 if (pred is not None and gold is not None and pred == gold) else 0.0
            rews.append(r)
            comps.append(c_ids)
        all_rewards.extend(rews)
        r_arr = np.asarray(rews, dtype=np.float32)
        std = float(r_arr.std())
        if std < 1e-6:
            continue
        n_groups_active += 1
        advs = (r_arr - float(r_arr.mean())) / (std + 1e-6)
        for c_ids, adv in zip(comps, advs):
            full = (p_ids + c_ids)[:max_seq_len]
            if len(full) <= len(p_ids):
                continue
            active_seqs.append(full)
            active_prompt_lens.append(len(p_ids))
            active_advs.append(float(adv))

    stats = {
        "mean_reward": float(np.mean(all_rewards)) if all_rewards else 0.0,
        "groups_active": n_groups_active,
        "groups_total": n_groups_total,
        "seqs_active": len(active_seqs),
    }
    if not active_seqs:
        return None, stats

    # Sort active sequences by length so each microbatch minimizes padding waste (exact same gradient)
    order = sorted(range(len(active_seqs)), key=lambda idx: len(active_seqs[idx]))
    active_seqs = [active_seqs[i] for i in order]
    active_prompt_lens = [active_prompt_lens[i] for i in order]
    active_advs = [active_advs[i] for i in order]

    max_l = max(len(s) for s in active_seqs)
    n = len(active_seqs)
    input_ids = torch.full((n, max_l), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((n, max_l), dtype=torch.long)
    comp_mask = torch.zeros((n, max_l - 1), dtype=torch.float32)
    for i, (s, p_len) in enumerate(zip(active_seqs, active_prompt_lens)):
        L = len(s)
        input_ids[i, :L] = torch.tensor(s, dtype=torch.long)
        attn_mask[i, :L] = 1
        # Target at index t is input_ids[t+1]; completion starts at input_ids[p_len] -> target index p_len - 1
        comp_mask[i, p_len - 1 : L - 1] = 1.0
    adv_t = torch.tensor(active_advs, dtype=torch.float32)
    return (input_ids, attn_mask, comp_mask, adv_t), stats


def grpo_step(hf, moe_layers, adapter, phi, batch_tensors, opt, params, micro_bs: int = 2, grad_clip: float = 1.0, reparam=None):
    """One on-policy GRPO update accumulated over microbatches with exact token-mean normalization."""
    dev = next(hf.parameters()).device
    input_ids, attn_mask, comp_mask, adv = batch_tensors
    total_tokens = float(comp_mask.sum().item())
    if total_tokens <= 0:
        return {"loss": 0.0, "grad_norm": 0.0, "active_tokens": 0}
    opt.zero_grad()
    hf.gradient_checkpointing_enable()
    hf.enable_input_require_grads()
    tot_loss = 0.0
    n = input_ids.shape[0]
    # Adaptive microbatching: chunk by micro_bs, splitting any long microbatch (>384 tok) to avoid OOM
    chunks = []
    for i in range(0, n, micro_bs):
        mb_len = int(attn_mask[i : i + micro_bs].sum(1).max().item())
        if mb_len > 384 and micro_bs > 2:
            for j in range(i, min(i + micro_bs, n), 2):
                chunks.append((j, min(j + 2, n)))
        else:
            chunks.append((i, min(i + micro_bs, n)))

    for a_i, b_i in chunks:
        set_dsv2_state(moe_layers, adapter=adapter, phi=phi, reparam=reparam)
        att_m = attn_mask[a_i:b_i]
        mb_len = int(att_m.sum(1).max().item())
        ids_m = input_ids[a_i:b_i, :mb_len].to(dev)
        att_m = att_m[:, :mb_len].to(dev)
        cm_m = comp_mask[a_i:b_i, : mb_len - 1].to(dev)
        adv_m = adv[a_i:b_i].to(dev)
        logits = hf(ids_m[:, :-1], attention_mask=att_m[:, :-1], use_cache=False).logits
        # Fused cross_entropy avoids materializing fp32 [B, T, V] log_softmax (~1.5 GB saved)
        nll = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            ids_m[:, 1:].reshape(-1),
            reduction="none",
        ).reshape(ids_m.shape[0], mb_len - 1)
        lp = -nll.float()
        loss_m = -(adv_m[:, None] * lp * cm_m).sum() / total_tokens
        loss_m.backward()
        tot_loss += float(loss_m.detach().item())
        del logits, nll, lp, loss_m
    gnorm = float(torch.nn.utils.clip_grad_norm_(params, grad_clip).item())
    opt.step()
    hf.gradient_checkpointing_disable()
    return {"loss": tot_loss, "grad_norm": gnorm, "active_tokens": int(total_tokens)}


# -------------------------------------------------------------------------------------- CLI Modes
def get_choice_ids(tok):
    ids = [tok.encode(" " + c, add_special_tokens=False) for c in "ABCD"]
    assert all(len(x) == 1 for x in ids), f"Non-single-token choices: {ids}"
    return [x[0] for x in ids]


def run_baseline(args):
    from vllm import LLM
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    choice_ids = get_choice_ids(tok)
    gsm_val = load_gsm8k_split("validation")
    mmlu_screen = load_mmlu_5shot(per_subject=50, seed=42)
    mmlu_full = load_mmlu_5shot(per_subject=None, seed=42)

    t0 = time.time()
    llm = LLM(model=MODEL, dtype="bfloat16", gpu_memory_utilization=0.60, enforce_eager=True, max_model_len=2048)
    gsm_res = eval_gsm8k_vllm(llm, gsm_val)
    print(f"[baseline] GSM8K ({gsm_res['n']}): acc={gsm_res['acc']*100:.2f}%, fmt={gsm_res['fmt_rate']*100:.1f}% ({time.time()-t0:.1f}s)")
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0}).eval()
    hf.requires_grad_(False)
    moe_layers = install_dsv2(hf)

    t1 = time.time()
    basis = fit_sink_basis(hf, tok, moe_layers, n_ids=2048, seed=0)
    torch.save(basis, OUT_DIR / "sink_basis.pt")
    print(f"[baseline] Sink basis L3 E54: routed={basis['n_routed']}/{basis['n_ids']}, "
          f"H e1={basis['e1_fc2']:.4f}, peak={basis['base_y_peak']:.1f} ({time.time()-t1:.1f}s)")

    t2 = time.time()
    m_scr = eval_mmlu_hf(hf, tok, moe_layers, None, None, mmlu_screen, choice_ids, bs=32)
    print(f"[baseline] MMLU-5shot screen ({m_scr['n']}): acc={m_scr['acc']*100:.2f}% ({time.time()-t2:.1f}s)")
    t3 = time.time()
    m_full = eval_mmlu_hf(hf, tok, moe_layers, None, None, mmlu_full, choice_ids, bs=32)
    print(f"[baseline] MMLU-5shot full ({m_full['n']}): acc={m_full['acc']*100:.2f}% ({time.time()-t3:.1f}s)")

    out = {
        "model": MODEL,
        "gsm8k": gsm_res,
        "mmlu_screen": m_scr,
        "mmlu_full": m_full,
        "sink_basis_summary": {k: v for k, v in basis.items() if not isinstance(v, torch.Tensor)},
    }
    with open(OUT_DIR / "baseline.json", "w") as f:
        json.dump(out, f)
    print(f"[baseline] Saved {OUT_DIR / 'baseline.json'}")


def run_train(args):
    from vllm import LLM, SamplingParams
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = OUT_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    choice_ids = get_choice_ids(tok)
    train_rows = load_gsm8k_split("train", seed=args.seed)
    gsm_val = load_gsm8k_split("validation")
    mmlu_items = load_mmlu_5shot(per_subject=50 if args.mmlu_mode == "screen" else None, seed=42)
    mmlu_screen = mmlu_items if args.mmlu_mode == "screen" else load_mmlu_5shot(per_subject=50, seed=42)
    wiki_rows = load_offdomain_eval(tok, "wiki")
    code_rows = load_offdomain_eval(tok, "code")
    basis = torch.load(OUT_DIR / "sink_basis.pt", map_location="cpu", weights_only=False)

    # Co-resident vLLM (~32 GB) + HF (~31 GB) on 1 H100
    t0 = time.time()
    llm = LLM(model=MODEL, dtype="bfloat16", gpu_memory_utilization=0.42, enforce_eager=True, max_model_len=2048)
    hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0}).eval()
    hf.requires_grad_(False)
    moe_layers = install_dsv2(hf)
    print(f"[{args.run_name}] Loaded vLLM+HF in {time.time()-t0:.1f}s (alloc={torch.cuda.memory_allocated()/1e9:.1f} GB)")

    # Base KL caches (on GPU-resident HF before training; stored on CPU)
    wiki_base = eval_kl_hf(hf, moe_layers, None, None, wiki_rows, tok.pad_token_id, base_cache=None, bs=8)
    code_base = eval_kl_hf(hf, moe_layers, None, None, code_rows, tok.pad_token_id, base_cache=None, bs=8)

    phi = build_phi(args.gate)
    reparam = build_reparam(args.reparam, basis, device=0, k=1, seed=args.seed + 1000)
    adapter = make_adapter(moe_layers, seed=args.seed, rank=args.rank, alpha=args.alpha, layout=args.layout)
    params = [p for lay in adapter.values() for b, a, _ in lay.values() for p in (a, b)]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    sp_roll = SamplingParams(
        temperature=args.temperature, top_p=0.95, max_tokens=args.max_new_tokens,
        n=args.group_size, stop=["\nQuestion:", "\n\nQuestion:"], seed=args.seed,
    )
    eval_steps = set(int(x) for x in args.eval_steps.split(",") if x)
    history = []
    ckpt_evals = {}
    meta = vars(args).copy()

    for step in range(1, args.steps + 1):
        ts = time.time()
        # Linear warmup for first 3 steps
        lr_scale = min(1.0, step / 3.0)
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_scale

        # 1. Sync weights to vLLM & rollout B x G completions
        sync_to_vllm(llm, moe_layers, adapter=adapter, phi=phi, reparam=reparam)
        start = ((step - 1) * args.batch_prompts) % len(train_rows)
        batch_rows = [train_rows[(start + k) % len(train_rows)] for k in range(args.batch_prompts)]
        prompts = [r["prompt"] for r in batch_rows]
        golds = [r["gold"] for r in batch_rows]
        sp_roll.seed = args.seed * 10000 + step
        t_r = time.time()
        roll_outs = llm.generate(prompts, sp_roll, use_tqdm=False)
        dt_r = time.time() - t_r

        batch_tensors, r_stats = build_grpo_batch(roll_outs, golds, tok.pad_token_id, max_seq_len=640)
        t_b = time.time()
        if batch_tensors is not None:
            g_stats = grpo_step(hf, moe_layers, adapter, phi, batch_tensors, opt, params,
                                micro_bs=args.micro_bs, grad_clip=1.0, reparam=reparam)
        else:
            g_stats = {"loss": 0.0, "grad_norm": 0.0, "active_tokens": 0}
        dt_b = time.time() - t_b
        torch.cuda.empty_cache()

        rec = {"step": step, **r_stats, **g_stats, "dt_roll": round(dt_r, 2), "dt_bwd": round(dt_b, 2)}
        history.append(rec)
        print(
            f"[{args.run_name}] step {step:3d}/{args.steps} | rew={r_stats['mean_reward']:.3f} "
            f"act={r_stats['groups_active']}/{r_stats['groups_total']} ({r_stats['seqs_active']} seqs) "
            f"gnorm={g_stats['grad_norm']:.3f} | roll={dt_r:.1f}s bwd={dt_b:.1f}s (tot {time.time()-ts:.1f}s)"
        )

        # Intermediate checkpoint eval (while vLLM is still alive)
        if step in eval_steps and step < args.steps:
            save_adapter(adapter, run_dir / f"step{step}.adapter.pt", {**meta, "step": step}, reparam=reparam)
            sync_to_vllm(llm, moe_layers, adapter=adapter, phi=phi, reparam=reparam)
            gsm_c = eval_gsm8k_vllm(llm, gsm_val)
            mmlu_c = eval_mmlu_hf(hf, tok, moe_layers, adapter, phi, mmlu_screen, choice_ids, bs=8, reparam=reparam)
            wiki_c = eval_kl_hf(hf, moe_layers, adapter, phi, wiki_rows, tok.pad_token_id, base_cache=wiki_base, bs=8, reparam=reparam)
            diag_c = adapter_sink_diagnostics(hf, tok, moe_layers, adapter, phi, basis, reparam=reparam)
            ckpt_evals[str(step)] = {
                "gsm8k": gsm_c, "mmlu_screen": mmlu_c,
                "wiki_kl": {"kl_rev": wiki_c["kl_rev"], "kl_fwd": wiki_c["kl_fwd"]},
                "diag": diag_c,
            }
            print(
                f"[{args.run_name}] CKPT step {step}: GSM8K={gsm_c['acc']*100:.2f}%, "
                f"MMLU-scr={mmlu_c['acc']*100:.2f}%, WikiKL={wiki_c['kl_rev']:.4f}, "
                f"L3_sink_rms={diag_c['L3_fc2_sink_ratio_rms']:.2f}x, resid_L3={diag_c['L3_token0_resid_peak']:.1f}"
            )
            torch.cuda.empty_cache()

    # Final save & vLLM GSM8K eval
    save_adapter(adapter, run_dir / "final.adapter.pt", {**meta, "step": args.steps}, reparam=reparam)
    sync_to_vllm(llm, moe_layers, adapter=adapter, phi=phi, reparam=reparam)
    gsm_final = eval_gsm8k_vllm(llm, gsm_val)
    print(f"[{args.run_name}] FINAL GSM8K ({gsm_final['n']}): {gsm_final['acc']*100:.2f}% (fmt={gsm_final['fmt_rate']*100:.1f}%)")

    # Free vLLM before full MMLU & KL eval so HF has full 80 GB VRAM (bs=32!)
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    mmlu_final = eval_mmlu_hf(hf, tok, moe_layers, adapter, phi, mmlu_items, choice_ids, bs=32, reparam=reparam)
    wiki_final = eval_kl_hf(hf, moe_layers, adapter, phi, wiki_rows, tok.pad_token_id, base_cache=wiki_base, bs=8, reparam=reparam)
    code_final = eval_kl_hf(hf, moe_layers, adapter, phi, code_rows, tok.pad_token_id, base_cache=code_base, bs=8, reparam=reparam)
    diag_final = adapter_sink_diagnostics(hf, tok, moe_layers, adapter, phi, basis, reparam=reparam)
    print(
        f"[{args.run_name}] FINAL MMLU-{args.mmlu_mode} ({mmlu_final['n']}): {mmlu_final['acc']*100:.2f}%, "
        f"WikiKL={wiki_final['kl_rev']:.4f}, CodeKL={code_final['kl_rev']:.4f}, "
        f"L3_sink_rms={diag_final['L3_fc2_sink_ratio_rms']:.2f}x, A2_rank={diag_final['L3_A2_col_rank']}/1408, "
        f"resid_L3={diag_final['L3_token0_resid_peak']:.1f}"
    )

    result = {
        "meta": meta,
        "history": history,
        "ckpt_evals": ckpt_evals,
        "final": {
            "gsm8k": gsm_final,
            f"mmlu_{args.mmlu_mode}": mmlu_final,
            "wiki_kl": wiki_final,
            "code_kl": code_final,
            "diag": diag_final,
        },
    }
    with open(run_dir / "result.json", "w") as f:
        json.dump(result, f)
    print(f"[{args.run_name}] Wrote {run_dir / 'result.json'}")


def run_posthoc(args):
    """Run post-hoc causal ablations on a saved ungated adapter:
    mask_L3E54, pos0_L3E54, posgt0_L3E54, sinknull_k1, rand1, mask_L3E0."""
    from vllm import LLM
    adapter_path = Path(args.adapter)
    out_path = Path(args.out) if args.out else adapter_path.parent / "posthoc.json"
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    choice_ids = get_choice_ids(tok)
    gsm_val = load_gsm8k_split("validation")
    mmlu_items = load_mmlu_5shot(per_subject=50 if args.mmlu_mode == "screen" else None, seed=42)
    wiki_rows = load_offdomain_eval(tok, "wiki")
    code_rows = load_offdomain_eval(tok, "code")
    basis = torch.load(OUT_DIR / "sink_basis.pt", map_location="cpu", weights_only=False)

    # First run vLLM GSM8K for all weight-mergeable post-hoc variants
    llm = LLM(model=MODEL, dtype="bfloat16", gpu_memory_utilization=0.42, enforce_eager=True, max_model_len=2048)
    hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0}).eval()
    hf.requires_grad_(False)
    moe_layers = install_dsv2(hf)
    adapter, meta = load_adapter(adapter_path, device=0)

    sn_proj = make_sinknull_proj(basis, k=1, random_dir=False, device=0)
    rand_proj = make_sinknull_proj(basis, k=1, random_dir=True, seed=123, device=0)

    phi_s50 = np.full((N_LAYERS, N_EXPERTS), 0.5, dtype=np.float32)
    phi_s75 = np.full((N_LAYERS, N_EXPERTS), 0.75, dtype=np.float32)

    variants = {
        "ungated":       {"phi": None,                "scope": None,     "proj": None,      "vllm": True},
        "mask_L3E54":    {"phi": build_phi("L3E54"),  "scope": None,     "proj": None,      "vllm": True},
        "pos0_L3E54":    {"phi": build_phi("L3E54"),  "scope": "pos0",   "proj": None,      "vllm": False},
        "posgt0_L3E54":  {"phi": build_phi("L3E54"),  "scope": "posgt0", "proj": None,      "vllm": False},
        "sinknull_k1":   {"phi": None,                "scope": None,     "proj": sn_proj,   "vllm": True},
        "rand1":         {"phi": None,                "scope": None,     "proj": rand_proj, "vllm": True},
        "mask_L3E0":     {"phi": build_phi("L3E0"),   "scope": None,     "proj": None,      "vllm": True},
        "shrink_0.5":    {"phi": phi_s50,             "scope": None,     "proj": None,      "vllm": True},
        "shrink_0.75":   {"phi": phi_s75,             "scope": None,     "proj": None,      "vllm": True},
    }

    out = {"adapter": str(adapter_path), "meta": meta, "variants": {}}
    for vname, cfg in variants.items():
        out["variants"][vname] = {}
        if cfg["vllm"]:
            sync_to_vllm(llm, moe_layers, adapter=adapter, phi=cfg["phi"], proj=cfg["proj"])
            g = eval_gsm8k_vllm(llm, gsm_val)
            out["variants"][vname]["gsm8k"] = g
            print(f"[posthoc {vname}] GSM8K={g['acc']*100:.2f}%")

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    wiki_base = eval_kl_hf(hf, moe_layers, None, None, wiki_rows, tok.pad_token_id, base_cache=None, bs=8)
    code_base = eval_kl_hf(hf, moe_layers, None, None, code_rows, tok.pad_token_id, base_cache=None, bs=8)

    for vname, cfg in variants.items():
        m = eval_mmlu_hf(hf, tok, moe_layers, adapter, cfg["phi"], mmlu_items, choice_ids,
                         bs=32, scope=cfg["scope"], proj=cfg["proj"])
        out["variants"][vname][f"mmlu_{args.mmlu_mode}"] = m
        if cfg["scope"] is None:
            wk = eval_kl_hf(hf, moe_layers, adapter, cfg["phi"], wiki_rows, tok.pad_token_id,
                            base_cache=wiki_base, bs=8, proj=cfg["proj"])
            ck = eval_kl_hf(hf, moe_layers, adapter, cfg["phi"], code_rows, tok.pad_token_id,
                            base_cache=code_base, bs=8, proj=cfg["proj"])
            out["variants"][vname]["wiki_kl"] = {"kl_rev": wk["kl_rev"], "kl_fwd": wk["kl_fwd"]}
            out["variants"][vname]["code_kl"] = {"kl_rev": ck["kl_rev"], "kl_fwd": ck["kl_fwd"]}
        print(f"[posthoc {vname}] MMLU-{args.mmlu_mode}={m['acc']*100:.2f}%")

    # Paired bootstrap diffs vs ungated
    u_corr = out["variants"]["ungated"][f"mmlu_{args.mmlu_mode}"]["correct"]
    for vname in variants:
        if vname != "ungated":
            v_corr = out["variants"][vname][f"mmlu_{args.mmlu_mode}"]["correct"]
            out["variants"][vname]["mmlu_vs_ungated"] = paired_bootstrap_diff(v_corr, u_corr)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"[posthoc] Saved {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["baseline", "train", "posthoc"], required=True)
    ap.add_argument("--run_name", default="dsv2_run")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--layout", choices=["shared", "per_expert"], default="shared")
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--alpha", type=float, default=256.0)
    ap.add_argument("--gate", default="ungated", choices=["ungated", "L3E54", "L3E0"])
    ap.add_argument("--reparam", default="none", choices=["none", "sinknull_dual", "sinknull_fc2", "sinknull_dual_rand", "sinknull_fc2_rand"])
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--eval_steps", default="20")
    ap.add_argument("--batch_prompts", type=int, default=12)
    ap.add_argument("--group_size", type=int, default=8)
    ap.add_argument("--micro_bs", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--mmlu_mode", choices=["screen", "full"], default="screen")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.mode == "baseline":
        run_baseline(args)
    elif args.mode == "train":
        run_train(args)
    elif args.mode == "posthoc":
        run_posthoc(args)


if __name__ == "__main__":
    main()
