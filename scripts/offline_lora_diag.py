"""Offline diagnostics on saved MoE-LoRA adapter snapshots (HF transformers, no Megatron).

Snapshots: runs/<run>/exports/adapter_snapshots/step_XXXXX/rank_*.pt (one file per EP rank, TP=1).
The LoRA is applied UNMERGED through a patched Qwen3MoeExperts.forward that can be switched on and off per adapter, so
the base and adapted logits come from the same weights in the same pass.

Subcommands
  mapcheck  Check that our fc1 [gate; up] layout matches Bridge's GatedMLPMapping (CPU, no model).
  verify    Sanity-check the merge. Teacher-forced NLL of a run's own step-S eval responses, base vs adapted
            (adapted must be clearly lower), plus optional greedy generation + DAPO scoring on N held-out prompts.
  kl        Per-token KL(adapted || base), KL(base || adapted) and NLL on
              in-domain:  base-model (step-0) DAPO held-out eval responses, response tokens only
              off-domain: WikiText-103 test and Python code chunks (prepared by `prepdata`)
  d1        Common-coordinate per-expert gradients G_e = dL/dW_e (full expert weight space, so layout-independent)
            of the GRPO surrogate on a checkpoint's own eval samples, from two disjoint prompt halves a/b, at chosen
            layers. Saves the Gram matrix K_ij = <G_i^a, G_j^b> (DESIGN_dynamic_groups.md §2.2).
  prepdata  Download/tokenize the off-domain text (WikiText-103 test, codeparrot-clean-valid) to $LORA_ROOT/data/offdomain.

Run inside the container:
  uv run --no-sync --extra megatron python scripts/offline_lora_diag.py <cmd> ...
"""
import argparse, ast, glob, json, math, os, random, sys, time, types
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

LORA_ROOT = os.environ.get("LORA_ROOT", "/mnt/work/dev_patel/lora_research")
RUNS = f"{LORA_ROOT}/runs"
MODEL = "Qwen/Qwen3-30B-A3B-Base"
OUT = "/home/dev_patel/lora_research/results/offline_diag"
OFFDOMAIN = f"{LORA_ROOT}/data/offdomain"


# --------------------------------------------------------------------------------------------- adapters
def load_adapter(run, step, device="cpu"):
    """Return {layer: {"fc1": (B, A, scale), "fc2": (B, A, scale)}}.

    Every factor is 3D with a leading expert axis of size E (per-expert) or 1 (shared, broadcast):
    B: [E|1, out, r], A: [E|1, r, in]; delta W_e = scale * B_e @ A_e, scale = alpha / r_actual (Bridge: alpha/self.dim,
    where dim is already the normalized per-expert rank for per_expert_norm).
    """
    files = sorted(glob.glob(f"{RUNS}/{run}/exports/adapter_snapshots/step_{step:05d}/rank_*.pt"))
    assert files, f"no snapshot for {run} step {step}"
    shards = []
    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=False)
        m = d["meta"]
        assert m["tp_size"] == 1 and m.get("pp_rank", 0) == 0, m
        shards.append((m["ep_rank"], m["ep_size"], m["lora_alpha"], d["tensors"]))
    shards.sort(key=lambda s: s[0])
    ep_size = shards[0][1]
    assert [s[0] for s in shards] == list(range(ep_size)), "missing EP shards"
    alpha = shards[0][2]
    out = defaultdict(dict)
    for k in shards[0][3]:
        if not k.endswith("adapter.linear_in.weight"):
            continue
        L = int(k.split("layers.")[1].split(".")[0])
        proj = "fc1" if "linear_fc1" in k else "fc2"
        kb = k.replace("linear_in", "linear_out")

        def gather(key):
            ts = [s[3][key] for s in shards]
            if ts[0].dim() == 2:  # shared: replicated across EP -> must be identical
                for t in ts[1:]:
                    assert torch.equal(t, ts[0]), f"shared tensor differs across EP ranks: {key}"
                return ts[0].unsqueeze(0)
            return torch.cat(ts, 0)  # per-expert: [E_local,...] per rank, ep-major global order

        A, B = gather(k), gather(kb)
        r = A.shape[1]
        assert B.shape[2] == r, (k, A.shape, B.shape)
        out[L][proj] = (B.to(device), A.to(device), alpha / r)
    return dict(out)


def adapter_summary(ad):
    L0 = ad[min(ad)]
    return {p: (tuple(L0[p][0].shape), tuple(L0[p][1].shape), round(L0[p][2], 4)) for p in ("fc1", "fc2")}


# --------------------------------------------------------------------------------------------- model + patch
def _lora_delta(x, fac, e, phi=None, U=None):
    """phi: optional per-expert multiplier [E] (damping / masking experiments).
    U: optional orthonormal [in, k] Sink-Null basis; the LoRA input is projected off it (Delta W' = s B A (I - U U^T))."""
    B, A, s = fac
    i = e if B.shape[0] > 1 else 0
    j = e if A.shape[0] > 1 else 0
    if phi is not None:
        s = s * float(phi[e])
        if s == 0.0:
            return None
    if U is not None:
        x = project_input(x, U)
    return s * F.linear(F.linear(x, A[j]), B[i])


# --------------------------------------------------------------------------------------------- Sink-Null projection
def project_input(x, U):
    """x - (x U) U^T in fp32, returned in x's dtype. U: orthonormal [in, k]."""
    xf = x.float()
    U = U.to(xf.device, torch.float32)
    return (xf - (xf @ U) @ U.T).to(x.dtype)


def load_gate_phi(path):
    from make_moe_lora_gate import load_gate
    return load_gate(path)


def load_sinkproj(path):
    """Sink-Null projections stored in a gate npz: {(layer, expert): {"fc1": U [H, k], "fc2": U [I, k]}} (fp32), or {}
    when the file has none. Keys: proj_index [n, 2] (layer, expert), proj_fc1 [n, H, k1], proj_fc2 [n, I, k2]."""
    z = np.load(path)
    if "proj_index" not in z.files:
        return {}
    idx, P1, P2 = z["proj_index"], z["proj_fc1"].astype(np.float32), z["proj_fc2"].astype(np.float32)
    if idx.ndim != 2 or idx.shape[1] != 2 or len(P1) != len(idx) or len(P2) != len(idx):
        raise ValueError(f"{path}: proj_index/proj_fc1/proj_fc2 shapes disagree: {idx.shape} {P1.shape} {P2.shape}")
    out = {}
    for (L, e), U1, U2 in zip(idx.tolist(), P1, P2):
        for name, U in (("fc1", U1), ("fc2", U2)):
            if not np.allclose(U.T @ U, np.eye(U.shape[1]), atol=1e-4):
                raise ValueError(f"{path}: {name} basis for (layer {L}, expert {e}) is not orthonormal")
        if (L, e) in out:
            raise ValueError(f"{path}: duplicate projection for (layer {L}, expert {e})")
        out[(int(L), int(e))] = {"fc1": U1, "fc2": U2}
    return out


def set_proj(experts, proj):
    """ex._proj = {expert: {"fc1": U, "fc2": U}} on that layer's device, or None (no projection on the layer)."""
    for L, ex in enumerate(experts):
        mine = {e: v for (l, e), v in (proj or {}).items() if l == L}
        if not mine:
            ex._proj = None
            continue
        dev = ex.gate_up_proj.device
        ex._proj = {e: {fc: torch.as_tensor(U, dtype=torch.float32, device=dev) for fc, U in v.items()}
                    for e, v in mine.items()}


def proj_of(ex, e, fc):
    p = getattr(ex, "_proj", None)
    return None if p is None or e not in p else p[e][fc]


def proj_summary(proj):
    if not proj:
        return None
    keys = sorted(proj)
    return {"n": len(keys), "k_fc1": int(proj[keys[0]]["fc1"].shape[1]), "k_fc2": int(proj[keys[0]]["fc2"].shape[1]),
            "experts": [list(k) for k in keys]}


# --------------------------------------------------------------------------------------------- token-scoped gates
SCOPES = ("all", "pos0", "posgt0")


def first_token_mask(shape, attention_mask):
    """[B, S] bool: True at the first real token of each row. Without a mask every row starts at column 0 (lm-eval
    loglikelihood pads on the right and passes no mask); with one, left padding is handled."""
    if attention_mask is None:
        m = torch.zeros(shape, dtype=torch.bool)
        m[:, 0] = True
        return m
    am = attention_mask.bool()
    return am & (am.long().cumsum(1) == 1)


def scope_mask(first, mode):
    """Flattened [B*S] bool (the row-major token order the experts see): where a gate phi < 1 applies."""
    if mode == "pos0":
        return first.reshape(-1)
    if mode == "posgt0":
        return (~first).reshape(-1)
    raise ValueError(f"scope {mode!r} not in {SCOPES[1:]}")


def install_scope(model, experts, mode):
    """Restrict every expert gate to the tokens of `mode` (see SCOPES); "all" removes the restriction. A forward
    pre-hook on model.model computes the token mask per forward; incremental (KV-cached) decoding is refused because
    positions would no longer be absolute."""
    old = getattr(model, "_scope_hook", None)
    if old is not None:
        old.remove()
        model._scope_hook = None
    for ex in experts:
        ex._scope = None
    if mode == "all":
        return
    if mode not in SCOPES:
        raise ValueError(f"scope {mode!r} not in {SCOPES}")

    def pre(module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        shape = tuple(ids.shape) if ids is not None else tuple(kwargs["inputs_embeds"].shape[:2])
        pkv, cp = kwargs.get("past_key_values"), kwargs.get("cache_position")
        if (pkv is not None and pkv.get_seq_length() > 0) or (cp is not None and int(cp[0]) != 0):
            raise RuntimeError("token-scoped gates need full-sequence forwards (no KV-cached decoding)")
        am = kwargs.get("attention_mask")
        if am is not None and am.dim() != 2:
            raise RuntimeError(f"token-scoped gates expect a 2-D attention mask, got {tuple(am.shape)}")
        sm = scope_mask(first_token_mask(shape, None if am is None else am.cpu()), mode)
        cache = {}
        for ex in experts:
            dev = ex.gate_up_proj.device
            if dev not in cache:
                cache[dev] = sm.to(dev)
            ex._scope = cache[dev]

    model._scope_hook = model.model.register_forward_pre_hook(pre, with_kwargs=True)


def scoped_coef(v, scope, tok):
    """Per-token gate for one expert: v on scoped tokens, 1 elsewhere, as fp32 [n, 1]."""
    return torch.where(scope[tok], torch.tensor(float(v), device=tok.device), torch.tensor(1.0, device=tok.device)
                       ).float()[:, None]


def lora_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """Qwen3MoeExperts.forward + optional LoRA (self._lora: {"fc1","fc2"} or None) + optional gradient probes
    (self._probe: {"fc1": D1 [E,out,in] fp32, "fc2": D2} zero params whose .grad = dL/dW_e).
    self._phi (per-expert gate) acts on every token, or only on self._scope tokens when install_scope set one."""
    final = torch.zeros_like(hidden_states)
    with torch.no_grad():
        mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
    lora, probe = getattr(self, "_lora", None), getattr(self, "_probe", None)
    scope = getattr(self, "_scope", None)
    for e in hit:
        e = int(e[0])
        pos, tok = torch.where(mask[e])
        x = hidden_states[tok]
        gu = F.linear(x, self.gate_up_proj[e])
        phi = getattr(self, "_phi", None)
        coef = None
        if lora is not None and scope is not None and proj_of(self, e, "fc1") is not None:
            raise NotImplementedError("Sink-Null projection does not combine with token scopes")
        if lora is not None and scope is not None and phi is not None and float(phi[e]) != 1.0:
            coef, phi = scoped_coef(phi[e], scope, tok), None  # the gate moves from the scale to a per-token factor
        if lora is not None:
            dlt = _lora_delta(x, lora["fc1"], e, phi, proj_of(self, e, "fc1"))
            if dlt is not None:
                if coef is not None:
                    dlt = dlt.float() * coef
                gu = gu + dlt.to(gu.dtype)
        if probe is not None:
            gu = gu + F.linear(x.float(), probe["fc1"][e]).to(gu.dtype)
        gate, up = gu.chunk(2, dim=-1)
        h = self.act_fn(gate) * up
        y = F.linear(h, self.down_proj[e])
        if lora is not None:
            dlt = _lora_delta(h, lora["fc2"], e, phi, proj_of(self, e, "fc2"))
            if dlt is not None:
                if coef is not None:
                    dlt = dlt.float() * coef
                y = y + dlt.to(y.dtype)
        if probe is not None:
            y = y + F.linear(h.float(), probe["fc2"][e]).to(y.dtype)
        y = y * top_k_weights[tok, pos, None]
        final.index_add_(0, tok, y.to(final.dtype))
    return final


def load_model(devices):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    kw = dict(dtype=torch.bfloat16)
    if len(devices) == 1:
        kw["device_map"] = {"": devices[0]}
    else:
        kw["device_map"] = "auto"
        kw["max_memory"] = {int(d.split(":")[1]): "70GiB" for d in devices}  # headroom for logits / activations
    model = AutoModelForCausalLM.from_pretrained(MODEL, **kw)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    experts = []
    for L, layer in enumerate(model.model.layers):
        ex = layer.mlp.experts
        ex.forward = types.MethodType(lora_experts_forward, ex)
        ex._lora, ex._probe = None, None
        experts.append(ex)
    return model, tok, experts


def adapter_to_layers(ad, experts):
    """Move an adapter onto each layer's device. Returns list indexed by layer."""
    per_layer = []
    for L, ex in enumerate(experts):
        dev = ex.gate_up_proj.device
        per_layer.append({p: (B.to(dev, torch.bfloat16), A.to(dev, torch.bfloat16), s) for p, (B, A, s) in ad[L].items()})
    return per_layer


def set_lora(experts, per_layer):
    for L, ex in enumerate(experts):
        ex._lora = None if per_layer is None else per_layer[L]


# --------------------------------------------------------------------------------------------- data
def read_dump(run, step, source="dapo_heldout"):
    f = f"{RUNS}/{run}/exports/dumped_evals/global_step_{step}_evals/{source}.jsonl"
    rows = []
    for l in open(f):
        d = json.loads(l)
        ex = d["env_extras"]
        if isinstance(ex, str):
            ex = ast.literal_eval(ex)
        rows.append(dict(prompt=d["input_prompt"], response=d["output_response"], score=float(d["score"]),
                         gt=ex["reward_model"]["ground_truth"], stop=d.get("stop_reason")))
    return rows


def group_rows(rows):
    g = defaultdict(list)
    for r in rows:
        g[r["prompt"]].append(r)
    return list(g.values())


def encode_pr(tok, prompt, response, max_len):
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    r = tok(response, add_special_tokens=False)["input_ids"]
    ids = (p + r)[:max_len]
    lab = torch.zeros(len(ids), dtype=torch.bool)
    lab[len(p):] = True  # positions whose token is a response token
    return torch.tensor(ids), lab


def batches(seqs, bs):
    for i in range(0, len(seqs), bs):
        yield seqs[i:i + bs]


def pad(seqs, pad_id):
    T = max(len(s[0]) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    lab = torch.zeros((len(seqs), T), dtype=torch.bool)
    for i, (x, m) in enumerate(seqs):
        ids[i, :len(x)] = x
        att[i, :len(x)] = 1
        lab[i, :len(x)] = m
    return ids, att, lab


def first_device(model):
    return model.model.embed_tokens.weight.device


# --------------------------------------------------------------------------------------------- mapcheck
def cmd_mapcheck(args):
    """Static check: Bridge stores fc1 as row-wise [G; U]; HF Qwen3MoeExperts splits gate_up_proj rows as (gate, up)."""
    import inspect
    from megatron.bridge.models.conversion.param_mapping import GatedMLPMapping
    from transformers.models.qwen3_moe import modeling_qwen3_moe as mq
    b = "[G; U]" in inspect.getsource(GatedMLPMapping)
    hsrc = inspect.getsource(mq.Qwen3MoeExperts.forward)
    h = "gate, up = " in hsrc and "chunk(2, dim=-1)" in hsrc
    print("Bridge GatedMLPMapping: Megatron fc1 is row-wise [G; U]:", b)
    print("HF Qwen3MoeExperts: gate, up = linear(x, gate_up_proj[e]).chunk(2, dim=-1):", h)
    print("=> fc1 LoRA delta [2I, H] adds directly onto HF gate_up_proj[e]" if b and h else "MISMATCH: inspect manually")


# --------------------------------------------------------------------------------------------- verify
@torch.no_grad()
def nll_pass(model, ids, att, lab):
    dev = first_device(model)
    logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits[:, :-1].float()
    tgt = ids[:, 1:].to(logits.device)
    m = lab[:, 1:].to(logits.device)
    lp = torch.log_softmax(logits, -1)
    nll = -lp.gather(-1, tgt[..., None])[..., 0]
    return (nll * m).sum().item(), m.sum().item()


def cmd_verify(args):
    model, tok, experts = load_model(args.devices)
    gtag = apply_gate(experts, args.gate)
    ad = load_adapter(args.run, args.step)
    print("adapter", args.run, args.step, adapter_summary(ad), flush=True)
    per_layer = adapter_to_layers(ad, experts)
    rows = read_dump(args.run, args.step)
    random.Random(0).shuffle(rows)
    rows = rows[:args.n_nll]
    seqs = [encode_pr(tok, r["prompt"], r["response"], args.max_len) for r in rows]
    res = {}
    for name, pl in [("base", None), ("adapted", per_layer)]:
        set_lora(experts, pl)
        tot, n = 0.0, 0
        for b in batches(seqs, args.bs):
            s, c = nll_pass(model, *pad(b, tok.pad_token_id))
            tot += s; n += c
        res[name] = tot / n
        print(f"[verify] NLL on {args.run} step-{args.step} own responses ({n} tokens): {name} = {res[name]:.4f}", flush=True)
    if args.n_gen > 0:
        from skyrl_gym.envs.aime.utils import compute_score
        allrows = read_dump(args.run, args.step)
        prompts = list(dict.fromkeys(r["prompt"] for r in allrows))
        gt = {r["prompt"]: r["gt"] for r in allrows}
        random.Random(1).shuffle(prompts)
        prompts = prompts[:args.n_gen]
        tok.padding_side = "left"
        for name, pl in [("base", None), ("adapted", per_layer)]:
            set_lora(experts, pl)
            acc = []
            for b in batches(prompts, args.gen_bs):
                enc = tok(b, return_tensors="pt", padding=True, add_special_tokens=False).to(first_device(model))
                out = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False)
                for p, o in zip(b, out):
                    txt = tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True)
                    acc.append(float(compute_score(txt, gt[p])["acc"]))
            res[f"gen_acc_{name}"] = float(np.mean(acc))
            print(f"[verify] greedy acc on {len(acc)} held-out prompts: {name} = {res[f'gen_acc_{name}']:.3f}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    res["gate"] = args.gate
    gsuf = ("_gated-" + os.path.splitext(os.path.basename(args.gate))[0]) if args.gate else ""
    json.dump(res, open(f"{OUT}/verify_{args.run}_s{args.step}{gsuf}.json", "w"), indent=1)


# --------------------------------------------------------------------------------------------- prepdata
def cmd_prepdata(args):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    os.makedirs(OFFDOMAIN, exist_ok=True)

    def chunks(texts, n, T):
        buf, out = [], []
        for t in texts:
            buf.extend(tok(t, add_special_tokens=False)["input_ids"])
            while len(buf) >= T and len(out) < n:
                out.append(buf[:T]); buf = buf[T:]
            if len(out) >= n:
                break
        return torch.tensor(out)

    wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    text = [t for t in wt["text"] if t.strip()]
    # join paragraphs so chunks are contiguous article text
    joined = ["".join(text[i:i + 200]) for i in range(0, len(text), 200)]
    w = chunks(joined, args.n, args.T)
    torch.save(w, f"{OFFDOMAIN}/wikitext103_test_{args.n}x{args.T}.pt")
    print("wikitext", tuple(w.shape))
    code = load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True)
    c = chunks((r["content"] for r in code), args.n, args.T)
    torch.save(c, f"{OFFDOMAIN}/code_python_{args.n}x{args.T}.pt")
    print("code", tuple(c.shape))


# --------------------------------------------------------------------------------------------- kl
@torch.no_grad()
def kl_metrics(base_logits, logits, tgt, m):
    """Per-token KL(adapted||base), KL(base||adapted), NLL base/adapted, summed over mask m."""
    out = defaultdict(float)
    for i in range(0, base_logits.shape[1], 512):  # chunk over time to bound fp32 memory
        sl = slice(i, i + 512)
        lb = torch.log_softmax(base_logits[:, sl].float(), -1)
        la = torch.log_softmax(logits[:, sl].float(), -1)
        mm = m[:, sl].float()
        pa, pb = la.exp(), lb.exp()
        out["kl_ab"] += ((pa * (la - lb)).sum(-1) * mm).sum().item()
        out["kl_ba"] += ((pb * (lb - la)).sum(-1) * mm).sum().item()
        t = tgt[:, sl, None]
        out["nll_base"] += (-(lb.gather(-1, t)[..., 0]) * mm).sum().item()
        out["nll_adapted"] += (-(la.gather(-1, t)[..., 0]) * mm).sum().item()
        out["tokens"] += mm.sum().item()
    return out


def cmd_kl(args):
    model, tok, experts = load_model(args.devices)
    gtag = apply_gate(experts, args.gate)
    scope = getattr(args, "gate_scope", "all")
    if scope != "all":
        if not args.gate:
            raise SystemExit("--gate_scope needs --gate")
        install_scope(model, experts, scope)
        gtag += f"|scope={scope}"
    dev = first_device(model)
    # datasets: list of (name, list of (ids, mask))
    sets = []
    rows = read_dump(args.indomain_run, 0)  # base-model responses (step 0 eval = no adapter effect)
    random.Random(0).shuffle(rows)
    sets.append(("indomain_dapo_base_responses", [encode_pr(tok, r["prompt"], r["response"], args.max_len) for r in rows[:args.n]]))
    for name in ("wikitext103_test", "code_python"):
        f = sorted(glob.glob(f"{OFFDOMAIN}/{name}_*.pt"))
        if not f:
            print(f"[kl] missing {name}; run prepdata", flush=True); continue
        X = torch.load(f[0])[:args.n]
        sets.append((name, [(x, torch.ones(len(x), dtype=torch.bool)) for x in X]))
    specs = [s.split(":") for s in args.adapters]  # run:step
    os.makedirs(OUT, exist_ok=True)
    outf = f"{OUT}/kl_{args.tag}.json"
    results = json.load(open(outf)) if os.path.exists(outf) else {}
    for run, step in specs:
        key = f"{run}:{step}{gtag}"
        if key in results and not args.overwrite:
            print("[kl] skip (done)", key); continue
        t0 = time.time()
        pl = adapter_to_layers(load_adapter(run, int(step)), experts)
        results[key] = {}
        for sname, seqs in sets:
            acc = defaultdict(float)
            for b in batches(seqs, args.bs):
                ids, att, lab = pad(b, tok.pad_token_id)
                ids, att = ids.to(dev), att.to(dev)
                set_lora(experts, None)
                lb = model(input_ids=ids, attention_mask=att).logits[:, :-1]
                set_lora(experts, pl)
                la = model(input_ids=ids, attention_mask=att).logits[:, :-1]
                mt = kl_metrics(lb, la.to(lb.device), ids[:, 1:].to(lb.device), lab[:, 1:].to(lb.device))
                for k, v in mt.items():
                    acc[k] += v
                del lb, la
            n = acc["tokens"]
            results[key][sname] = {k: (v / n if k != "tokens" else v) for k, v in acc.items()}
            print(f"[kl] {key} {sname}: " + " ".join(f"{k}={v:.5f}" for k, v in results[key][sname].items()), flush=True)
        del pl
        set_lora(experts, None)
        torch.cuda.empty_cache()
        json.dump(results, open(outf, "w"), indent=1)
        print(f"[kl] {key} done in {time.time() - t0:.0f}s", flush=True)


# --------------------------------------------------------------------------------------------- d1
def grpo_samples(rows, max_groups, seed):
    """Group samples by prompt, compute GRPO advantages (r - mean)/(std + 1e-6) within each group, drop zero-adv groups."""
    groups = group_rows(rows)
    out = []
    for g in groups:
        s = np.array([r["score"] for r in g])
        if s.std() < 1e-8:
            continue
        adv = (s - s.mean()) / (s.std() + 1e-6)
        out.append([(r, a) for r, a in zip(g, adv)])
    random.Random(seed).shuffle(out)
    return out[:max_groups]


def cmd_d1(args):
    model, tok, experts = load_model(args.devices)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
    dev = first_device(model)
    pl = None
    if args.step > 0:
        pl = adapter_to_layers(load_adapter(args.run, args.step), experts)
    set_lora(experts, pl)
    layers = [int(x) for x in args.layers.split(",")]
    E = experts[0].num_experts
    probes = {}
    for L in layers:
        ex = experts[L]
        d = ex.gate_up_proj.device
        probes[L] = {"fc1": torch.zeros(E, *ex.gate_up_proj.shape[1:], device=d, dtype=torch.float32, requires_grad=True),
                     "fc2": torch.zeros(E, *ex.down_proj.shape[1:], device=d, dtype=torch.float32, requires_grad=True)}
        ex._probe = probes[L]
    rows = read_dump(args.run, args.step)
    groups = grpo_samples(rows, 2 * args.groups_per_half, seed=args.seed)
    halves = {"a": groups[0::2], "b": groups[1::2]}
    print(f"[d1] {args.run} step {args.step}: {len(groups)} non-degenerate groups -> "
          f"{len(halves['a'])}/{len(halves['b'])} per half; layers {layers}", flush=True)
    G = {}
    counts = {}
    for h, gs in halves.items():
        for L in layers:
            for p in probes[L].values():
                p.grad = None
        samples = [s for g in gs for s in g]
        n_samples = len(samples)
        cnt = {L: torch.zeros(E) for L in layers}
        t0 = time.time()
        for i, (r, adv) in enumerate(samples):
            ids, lab = encode_pr(tok, r["prompt"], r["response"], args.max_len)
            ids = ids[None].to(dev)
            logits = model(input_ids=ids).logits[:, :-1].float()
            lp = torch.log_softmax(logits, -1).gather(-1, ids[:, 1:, None])[..., 0]
            m = lab[None, 1:].to(lp.device).float()
            # on-policy GRPO surrogate (ratio = 1): -adv * token-mean log-prob, averaged over samples
            loss = -(adv * (lp * m).sum() / m.sum().clamp(min=1)) / n_samples
            loss.backward()
            if (i + 1) % 50 == 0:
                print(f"[d1] half {h}: {i + 1}/{n_samples} samples, {time.time() - t0:.0f}s", flush=True)
        G[h] = {L: {k: v.grad.detach().clone() for k, v in probes[L].items()} for L in layers}
    # Gram matrices, per layer and projection, plus the combined fc1+fc2
    os.makedirs(OUT, exist_ok=True)
    summ = {"run": args.run, "step": args.step, "groups_per_half": len(halves["a"]), "layers": {}}
    npz = {}
    for L in layers:
        summ["layers"][L] = {}
        Ks = {}
        for k in ("fc1", "fc2"):
            ga = G["a"][L][k].flatten(1)
            gb = G["b"][L][k].flatten(1)
            Ks[k] = (ga @ gb.T).double().cpu()
        Ks["both"] = Ks["fc1"] + Ks["fc2"]
        for k, K in Ks.items():
            npz[f"K_L{L}_{k}"] = K.numpy()
            summ["layers"][L][k] = gram_summary(K)
        print(f"[d1] layer {L}: " + json.dumps(summ["layers"][L]["both"]), flush=True)
    tag = f"{args.run}_s{args.step}"
    np.savez(f"{OUT}/d1_{tag}.npz", **npz)
    json.dump(summ, open(f"{OUT}/d1_{tag}.json", "w"), indent=1)


def gram_summary(K):
    """K_ij = <G_i^a, G_j^b>. Symmetrize; diag = unbiased ||G_i||^2 (noise-free in expectation)."""
    K = K.numpy()
    S = 0.5 * (K + K.T)
    d = np.diag(S)
    pos = d > 0
    tot, diag = S.sum(), d.sum()
    off = S[np.ix_(pos, pos)]
    nd = np.sqrt(np.outer(d[pos], d[pos]))
    C = off / nd
    iu = np.triu_indices(C.shape[0], 1)
    c = C[iu]
    w = np.linalg.eigvalsh(S)
    return {
        # shared vs split first-order gain: ||sum G||^2 / sum ||G||^2. 1 = orthogonal, ~E = all aligned, <1 = conflict
        "share_ratio": float(tot / diag) if diag != 0 else None,
        "frac_offdiag_neg_mass": float(-(np.minimum(S, 0).sum() - np.minimum(d, 0).sum()) / (np.abs(S).sum() - np.abs(d).sum())),
        "n_experts_pos_diag": int(pos.sum()),
        "cos_median": float(np.median(c)), "cos_p10": float(np.percentile(c, 10)), "cos_p90": float(np.percentile(c, 90)),
        "cos_frac_neg": float((c < 0).mean()),
        "eig_top_frac": float(w[-1] / np.abs(w).sum()), "eig_min_over_top": float(w[0] / w[-1]),
    }



# --------------------------------------------------------------------------------------------- routing
@torch.no_grad()
def cmd_routing(args):
    """Base-model routing profiles p_dom(layer, expert) = share of top-k assignments, per domain.
    math: base (step-0) DAPO held-out responses (response tokens); wikitext / code: cached off-domain chunks."""
    model, tok, experts = load_model(args.devices)
    dev = first_device(model)
    nL, E = len(model.model.layers), experts[0].num_experts
    state = {"mask": None, "counts": None}

    def hook(L):
        def f(mod, inp, out):
            idx = out[2]  # [tokens, top_k]
            m = state["mask"]
            idx = idx[m.reshape(-1).to(idx.device)]
            state["counts"][L] += torch.bincount(idx.reshape(-1), minlength=E).cpu().double()
        return f

    for L, layer in enumerate(model.model.layers):
        layer.mlp.gate.register_forward_hook(hook(L))
    rows = read_dump(args.indomain_run, 0)
    random.Random(0).shuffle(rows)
    sets = [("math", [encode_pr(tok, r["prompt"], r["response"], args.max_len) for r in rows[:args.n]])]
    for name in ("wikitext103_test", "code_python"):
        X = torch.load(sorted(glob.glob(f"{OFFDOMAIN}/{name}_*.pt"))[0])[:args.n]
        sets.append((name.split("_")[0], [(x, torch.ones(len(x), dtype=torch.bool)) for x in X]))
    out = {}
    for name, seqs in sets:
        state["counts"] = torch.zeros(nL, E, dtype=torch.float64)
        for b in batches(seqs, args.bs):
            ids, att, lab = pad(b, tok.pad_token_id)
            state["mask"] = lab & att.bool()
            model(input_ids=ids.to(dev), attention_mask=att.to(dev))
        out[name] = state["counts"].numpy()
        print(f"[routing] {name}: {int(out[name][0].sum() / 8)} tokens", flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/routing_base.npz", **out)


# --------------------------------------------------------------------------------------------- damp
def train_load(run, steps):
    """Training-time routing share [L, E] from route stats (sum over samples and steps)."""
    c = sum(np.load(f"{RUNS}/{run}/exports/route_stats/step_{s:05d}.npz")["counts"].sum(0).astype(np.float64) for s in steps)
    return c / c.sum(1, keepdims=True)


def damp_variants(share):
    """Per-expert multipliers phi [L, E] on a trained adapter's delta W_e. u = load relative to the mean expert."""
    L, E = share.shape
    u = share * E
    V = {"full": np.ones_like(u)}
    for n0 in (0.03, 0.1, 0.3, 1.0):
        V[f"shrink_n0={n0}"] = np.minimum(1.0, (1 + n0) * u / (u + n0))  # =1 at mean load and above, ->0 for cold
    V["min(u,1)"] = np.minimum(u, 1.0)
    V["min(sqrt(u),1)"] = np.minimum(np.sqrt(u), 1.0)
    order = np.argsort(-u, axis=1)
    for M in (16, 32, 48, 64):
        m = np.zeros_like(u)
        np.put_along_axis(m, order[:, :M], 1.0, axis=1)
        V[f"top{M}_mask"] = m
    return V


def set_phi(experts, phi):
    for L, ex in enumerate(experts):
        ex._phi = None if phi is None else [float(v) for v in phi[L]]


def apply_gate(experts, gate_path):
    """Gate every adapted forward by a route-gated shared LoRA gate file (phi [L, E]); returns a key suffix."""
    if not gate_path:
        return ""
    phi = load_gate_phi(gate_path)
    assert phi.shape == (len(experts), experts[0].num_experts), phi.shape
    set_phi(experts, phi)
    proj = load_sinkproj(gate_path)
    set_proj(experts, proj)
    print(f"[gate] {gate_path} mean_phi={phi.mean():.4f} proj={proj_summary(proj)}", flush=True)
    return "|gate=" + os.path.basename(gate_path)


def cmd_damp(args):
    model, tok, experts = load_model(args.devices)
    dev = first_device(model)
    pl = adapter_to_layers(load_adapter(args.run, args.step), experts)
    share = train_load(args.load_run or args.run, range(args.load_lo, args.load_hi + 1))
    V = damp_variants(share)
    own = read_dump(args.run, args.step)
    random.Random(0).shuffle(own)
    sets = [("math_own_step%d" % args.step, [encode_pr(tok, r["prompt"], r["response"], args.max_len) for r in own[:args.n]])]
    for name in ("wikitext103_test", "code_python"):
        X = torch.load(sorted(glob.glob(f"{OFFDOMAIN}/{name}_*.pt"))[0])[:args.n]
        sets.append((name, [(x, torch.ones(len(x), dtype=torch.bool)) for x in X]))
    res = {v: {} for v in V}
    t0 = time.time()
    for sname, seqs in sets:
        acc = {v: defaultdict(float) for v in V}
        for bi, b in enumerate(batches(seqs, args.bs)):
            ids, att, lab = pad(b, tok.pad_token_id)
            ids, att = ids.to(dev), att.to(dev)
            set_lora(experts, None); set_phi(experts, None)
            lb = model(input_ids=ids, attention_mask=att).logits[:, :-1]
            set_lora(experts, pl)
            for v, phi in V.items():
                set_phi(experts, phi)
                la = model(input_ids=ids, attention_mask=att).logits[:, :-1]
                for k, x in kl_metrics(lb, la.to(lb.device), ids[:, 1:].to(lb.device), lab[:, 1:].to(lb.device)).items():
                    acc[v][k] += x
                del la
            del lb
            if bi % 8 == 0:
                print(f"[damp] {sname} batch {bi}, {time.time() - t0:.0f}s", flush=True)
        for v in V:
            n = acc[v]["tokens"]
            res[v][sname] = {k: (x / n if k != "tokens" else x) for k, x in acc[v].items()}
    set_phi(experts, None)
    m = sets[0][0]
    full_gain = res["full"][m]["nll_base"] - res["full"][m]["nll_adapted"]
    summ = {}
    for v in V:
        r = res[v]
        summ[v] = {
            "mean_phi": float(V[v].mean()),
            "frac_full_delta_norm_kept": None,
            "math_retention": (r[m]["nll_base"] - r[m]["nll_adapted"]) / full_gain,
            "wiki_kl": r["wikitext103_test"]["kl_ab"], "code_kl": r["code_python"]["kl_ab"],
            "wiki_kl_rel": r["wikitext103_test"]["kl_ab"] / res["full"]["wikitext103_test"]["kl_ab"],
            "code_kl_rel": r["code_python"]["kl_ab"] / res["full"]["code_python"]["kl_ab"],
            "math_own_kl": r[m]["kl_ab"],
        }
        print(f"[damp] {v:18s} " + " ".join(f"{k}={x:.4f}" for k, x in summ[v].items() if x is not None), flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump({"raw": res, "summary": summ, "load_steps": [args.load_lo, args.load_hi]},
              open(f"{OUT}/damp_{args.run}_s{args.step}.json", "w"), indent=1)


# --------------------------------------------------------------------------------------------- routeshift
@torch.no_grad()
def cmd_routeshift(args):
    """Route the SAME fixed text through base and adapted models: per-layer top-k overlap with base and load Gini."""
    model, tok, experts = load_model(args.devices)
    dev = first_device(model)
    nL, E = len(model.model.layers), experts[0].num_experts
    cap = {}

    def hook(L):
        def f(mod, inp, out):
            cap[L] = out[2].detach()
        return f

    for L, layer in enumerate(model.model.layers):
        layer.mlp.gate.register_forward_hook(hook(L))
    rows = read_dump(args.indomain_run, 0)
    random.Random(0).shuffle(rows)
    sets = [("math_base_resp", [encode_pr(tok, r["prompt"], r["response"], args.max_len) for r in rows[:args.n]])]
    for name in ("wikitext103_test", "code_python"):
        X = torch.load(sorted(glob.glob(f"{OFFDOMAIN}/{name}_*.pt"))[0])[:args.n]
        sets.append((name, [(x, torch.ones(len(x), dtype=torch.bool)) for x in X]))
    models = [("base", None)] + [(s, adapter_to_layers(load_adapter(*s.split(":")[:1], int(s.split(":")[1])), experts))
                                 for s in args.adapters]
    out = {}
    for sname, seqs in sets:
        counts = {m: torch.zeros(nL, E, dtype=torch.float64) for m, _ in models}
        overlap = {m: torch.zeros(nL, dtype=torch.float64) for m, _ in models}
        ntok = 0
        for b in batches(seqs, args.bs):
            ids, att, lab = pad(b, tok.pad_token_id)
            mask = (lab & att.bool()).reshape(-1)
            base_sets = None
            for mname, pl in models:
                set_lora(experts, pl)
                model(input_ids=ids.to(dev), attention_mask=att.to(dev))
                cur = {L: cap[L][mask.to(cap[L].device)].cpu() for L in range(nL)}
                for L in range(nL):
                    counts[mname][L] += torch.bincount(cur[L].reshape(-1), minlength=E).double()
                if base_sets is None:
                    base_sets = {L: F.one_hot(cur[L], E).sum(1).bool() for L in range(nL)}
                for L in range(nL):
                    oh = F.one_hot(cur[L], E).sum(1).bool()
                    overlap[mname][L] += (oh & base_sets[L]).sum(1).double().sum() / cur[L].shape[1]
            ntok += int(mask.sum())
        set_lora(experts, None)
        out[sname] = {}
        for mname, _ in models:
            p = counts[mname] / counts[mname].sum(1, keepdim=True)
            x = torch.sort(p, 1).values
            i = torch.arange(1, E + 1, dtype=torch.float64)
            g = (((2 * i - E - 1) * x).sum(1) / (E * x.sum(1)))
            ov = overlap[mname] / ntok
            out[sname][mname] = {"gini": float(g.mean()), "topk_overlap_mean": float(ov.mean()),
                                 "topk_overlap_by_layer": ov.tolist()}
            print(f"[routeshift] {sname:16s} {mname:32s} gini={g.mean():.3f} topk_overlap_with_base={ov.mean():.3f} "
                  f"(layer0 {ov[0]:.3f}, layer24 {ov[24]:.3f}, layer47 {ov[-1]:.3f})", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f"{OUT}/routeshift.json", "w"), indent=1)

# --------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("mapcheck")
    a = sp.add_parser("verify")
    a.add_argument("--run", required=True); a.add_argument("--step", type=int, default=30)
    a.add_argument("--n_nll", type=int, default=64); a.add_argument("--bs", type=int, default=4)
    a.add_argument("--max_len", type=int, default=3072)
    a.add_argument("--n_gen", type=int, default=0); a.add_argument("--gen_bs", type=int, default=32)
    a.add_argument("--max_new", type=int, default=3072)
    a.add_argument("--gate", default=None, help="gate npz (phi [L,E]) applied to the adapter")
    a = sp.add_parser("prepdata")
    a.add_argument("--n", type=int, default=256); a.add_argument("--T", type=int, default=1024)
    a = sp.add_parser("kl")
    a.add_argument("--adapters", nargs="+", required=True, help="run:step ...")
    a.add_argument("--tag", default="main"); a.add_argument("--n", type=int, default=256)
    a.add_argument("--bs", type=int, default=4); a.add_argument("--max_len", type=int, default=2048)
    a.add_argument("--indomain_run", default="e4_shared_r48_a90_s42"); a.add_argument("--overwrite", action="store_true")
    a.add_argument("--gate", default=None, help="gate npz (phi [L,E]) applied to every adapter")
    a.add_argument("--gate_scope", default="all", choices=list(SCOPES), help="tokens the gate acts on")
    a = sp.add_parser("routing")
    a.add_argument("--n", type=int, default=256); a.add_argument("--bs", type=int, default=4)
    a.add_argument("--max_len", type=int, default=2048); a.add_argument("--indomain_run", default="e4_shared_r48_a90_s42")
    a = sp.add_parser("damp")
    a.add_argument("--run", required=True); a.add_argument("--step", type=int, default=30)
    a.add_argument("--load_run", default=None); a.add_argument("--load_lo", type=int, default=1)
    a.add_argument("--load_hi", type=int, default=5); a.add_argument("--n", type=int, default=128)
    a.add_argument("--bs", type=int, default=4); a.add_argument("--max_len", type=int, default=2048)
    a = sp.add_parser("routeshift")
    a.add_argument("--adapters", nargs="+", required=True); a.add_argument("--n", type=int, default=64)
    a.add_argument("--bs", type=int, default=4); a.add_argument("--max_len", type=int, default=2048)
    a.add_argument("--indomain_run", default="e4_shared_r48_a90_s42")
    a = sp.add_parser("d1")
    a.add_argument("--run", required=True); a.add_argument("--step", type=int, default=10)
    a.add_argument("--layers", default="0,24,47"); a.add_argument("--groups_per_half", type=int, default=64)
    a.add_argument("--max_len", type=int, default=3072); a.add_argument("--seed", type=int, default=0)
    a.add_argument("--grad_ckpt", action="store_true")
    for p in sp.choices.values():
        p.add_argument("--devices", default="cuda:0", type=lambda s: s.split(","))
    args = ap.parse_args()
    {"mapcheck": cmd_mapcheck, "verify": cmd_verify, "prepdata": cmd_prepdata, "kl": cmd_kl, "d1": cmd_d1, "routing": cmd_routing, "damp": cmd_damp, "routeshift": cmd_routeshift}[args.cmd](args)


if __name__ == "__main__":
    main()
