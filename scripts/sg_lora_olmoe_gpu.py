"""Full-scale GPU SG-LoRA benchmark on OLMoE-1B-7B-0125-Instruct (SFT GSM8K + GRPO ARC-Challenge).

Pre-registration: docs/superpowers/specs/2026-12-04-sg-lora-gpu.md (Experiment 3).

Runs one (task, seed) job on a single H100 GPU so 6 jobs (2 tasks x 3 seeds) can run in parallel across GPUs.
Outputs per-item paired metrics (GSM8K exact match + NLL, ARC-C test accuracy, stratified MMLU 0-shot accuracy,
disjoint WikiText-103 and Code KL) to `results/sg_lora_gpu/olmoe_{task}_s{seed}.json`.
"""

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offline_lora_diag as D  # noqa: E402
import sensitivity_probe as S  # noqa: E402
from sg_lora import gates  # noqa: E402
from sg_lora_profile import score  # noqa: E402

MODEL = "allenai/OLMoE-1B-7B-0125-Instruct"
ROOT = Path(__file__).resolve().parents[1]


def extract_gsm_number(text: str):
    """Extract final numeric answer from GSM8K gold or generated response."""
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


PROMPT_FORMAT = "chat"  # "chat" (Instruct) or "plain" (base model, no chat template); set from --prompt_format


def render_prompt(tok, messages) -> str:
    if PROMPT_FORMAT == "plain":
        return f"Question: {messages[-1]['content']}\nAnswer:"
    return tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True)


def target_text(ans: str) -> str:
    return " " + ans if PROMPT_FORMAT == "plain" else ans


def extract_generated_answer(text: str):
    """Spec Addendum B: cut at a new 'Question:' line; first number after the first '####'; else last number."""
    text = text.split("\nQuestion:")[0]
    if "####" in text:
        after = text.split("####", 1)[1]
        m = re.search(r"-?\d[\d,]*(?:\.\d+)?", after)
        if m:
            return extract_gsm_number(m.group(0))
        return None
    return extract_gsm_number(text)


def make_adapter(experts, seed: int, rank: int, alpha: float, layout: str = "shared"):
    """Build trainable LoRA factors (fp32 params, cast to bf16 inside forward via cast_adapter)."""
    gen = torch.Generator().manual_seed(seed)
    layers = []
    scale = alpha / rank
    for ex in experts:
        dev = ex.gate_up_proj.device
        n_exp = ex.num_experts if layout == "per_expert" else 1
        layer = {}
        for key, w in (("fc1", ex.gate_up_proj), ("fc2", ex.down_proj)):
            _, out_dim, in_dim = w.shape
            a = (torch.randn(n_exp, rank, in_dim, generator=gen) / (in_dim**0.5)).to(dev)
            b = torch.zeros(n_exp, out_dim, rank, device=dev)
            layer[key] = (b.requires_grad_(), a.requires_grad_(), scale)
        layers.append(layer)
    return layers


def cast_adapter(layers):
    return [
        {k: (b.bfloat16(), a.bfloat16(), s) for k, (b, a, s) in layer.items()}
        for layer in layers
    ]


def load_offdomain_eval(tok, domain: str, length: int = 256, n: int = 128):
    """Strictly held-out off-domain split X[128:256], re-tokenized for OLMoE."""
    src_tok = AutoTokenizer.from_pretrained(D.MODEL)
    _, _, eval_split = S.off_split(S.DOMAINS[domain])
    rows = []
    for x, _ in eval_split[:n]:
        text = src_tok.decode(x[: max(length * 2, 512)], skip_special_tokens=True)
        ids = torch.tensor(tok.encode(text, add_special_tokens=False)[:length])
        if len(ids) >= 2:
            rows.append((ids, torch.ones_like(ids, dtype=torch.bool)))
    return rows


def load_offdomain_cal(tok, length: int = 256, n: int = 64):
    """WikiText calibration subset (from X[:128]) for post-hoc learned-direction repair."""
    src_tok = AutoTokenizer.from_pretrained(D.MODEL)
    fa, fb, _ = S.off_split(S.DOMAINS["wiki"])
    src = fa[: n // 2] + fb[: n // 2]
    rows = []
    for x, _ in src:
        text = src_tok.decode(x[: max(length * 2, 512)], skip_special_tokens=True)
        ids = torch.tensor(tok.encode(text, add_special_tokens=False)[:length])
        if len(ids) >= 2:
            rows.append(ids)
    return rows


def load_gsm8k(tok, split: str, n: int, seed: int = 42, max_len: int = 384):
    df = pd.read_parquet(f"{D.LORA_ROOT}/data/gsm8k/{split}.parquet")
    rows = []
    for idx, row in df.sample(frac=1, random_state=seed).iterrows():
        prompt = render_prompt(tok, row.prompt)
        ans = row.extra_info["answer"]
        x, lab = D.encode_pr(tok, prompt, target_text(ans), max_len)
        if lab.sum() >= 8:
            rows.append(
                {
                    "id": int(idx),
                    "prompt": prompt,
                    "answer_text": ans,
                    "gold": extract_gsm_number(ans),
                    "ids": x,
                    "lab": lab,
                }
            )
        if len(rows) == n:
            return rows
    raise ValueError(f"Only found {len(rows)}/{n} usable GSM8K rows in {split}")


def load_arc(split: str, tok, limit: int | None = None, seed: int = 21):
    root = Path(os.environ["HF_HOME"]) / "datasets/allenai___ai2_arc/ARC-Challenge"
    path = next(root.glob(f"*/*/*-{split}.arrow"))
    rows = pa.ipc.open_stream(pa.memory_map(str(path))).read_all().to_pylist()
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows)) if limit is not None else range(len(rows))
    out = []
    for i in order:
        r = rows[int(i)]
        if r["choices"]["label"] != list("ABCD") or r["answerKey"] not in list("ABCD"):
            continue
        options = "\n".join(f"{c}. {t}" for c, t in zip("ABCD", r["choices"]["text"]))
        prompt = f"{r['question']}\n{options}\nAnswer:"
        if len(tok.encode(prompt)) <= 320:
            out.append((prompt, "ABCD".index(r["answerKey"]), r["id"]))
        if limit is not None and len(out) == limit:
            break
    return out


def load_mmlu_stratified(per_subject: int = 20, seed: int = 42):
    """Load per_subject uniformly sampled questions from each of 57 MMLU subjects (57*20 = 1,140)."""
    root = Path(os.environ["HF_HOME"]) / "datasets/cais___mmlu"
    rng = np.random.default_rng(seed)
    rows = []
    for path in sorted(root.glob("*/*/*/mmlu-test.arrow")):
        subject = path.relative_to(root).parts[0]
        table = pa.ipc.open_stream(pa.memory_map(str(path))).read_all()
        k = min(per_subject, len(table))
        for idx in rng.choice(len(table), k, replace=False):
            r = table.slice(int(idx), 1).to_pylist()[0]
            options = "\n".join(f"{c}. {s}" for c, s in zip("ABCD", r["choices"]))
            prompt = (
                f"The following is a multiple choice question about {subject.replace('_', ' ')}.\n\n"
                f"{r['question']}\n{options}\nAnswer:"
            )
            rows.append((prompt, int(r["answer"]), f"{subject}:{int(idx)}"))
    return rows


@torch.inference_mode()
def eval_kl_domain(model, experts, adapter, phi, rows, pad_id: int, base_cache: list | None = None, bs: int = 8):
    """Per-sequence KL(adapted || base) and logp gain on held-out text."""
    dev = D.first_device(model)
    S.set_state(experts, lora=None if adapter is None else cast_adapter(adapter), phi_l=phi)
    out_rows = []
    cache_out = [] if base_cache is None else None
    for b_idx, i in enumerate(range(0, len(rows), bs)):
        chunk = rows[i : i + bs]
        ids, att, lab = D.pad(chunk, pad_id)
        lp = model(ids.to(dev), attention_mask=att.to(dev), use_cache=False).logits[:, :-1].float().log_softmax(-1)
        if base_cache is None:
            cache_out.append(lp.cpu())
            continue
        b = base_cache[b_idx].to(dev)
        mask = lab[:, 1:].to(dev)
        kl_rev = (lp.exp() * (lp - b)).sum(-1)  # KL(adapted || base), matches offline_lora_diag
        kl_fwd = (b.exp() * (b - lp)).sum(-1)   # KL(base || adapted), matches RL's Razor & sg_lora_prevention
        gain = (lp - b).gather(-1, ids[:, 1:, None].to(dev)).squeeze(-1)
        for n, kr, kf, g in zip(
            mask.sum(1), (mask * kl_rev).sum(1), (mask * kl_fwd).sum(1), (mask * gain).sum(1)
        ):
            out_rows.append(
                {
                    "tokens": int(n.item()),
                    "kl_sum": float(kr.item()),
                    "kl_fwd_sum": float(kf.item()),
                    "logp_gain_sum": float(g.item()),
                }
            )
    return cache_out if base_cache is None else out_rows


@torch.inference_mode()
def eval_mc(model, tok, experts, adapter, phi, items, choice_ids, bs: int = 16):
    """Paired multiple-choice evaluation; returns per-question [correct_01, gold_logp]."""
    dev = D.first_device(model)
    S.set_state(experts, lora=None if adapter is None else cast_adapter(adapter), phi_l=phi)
    tok.padding_side = "right"
    correct = []
    gold_lp = []
    for i in range(0, len(items), bs):
        batch = items[i : i + bs]
        enc = tok([r[0] for r in batch], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(dev) for k, v in enc.items()}
        h = model.model(**enc, use_cache=False).last_hidden_state
        last = h[torch.arange(len(batch), device=dev), enc["attention_mask"].sum(1) - 1]
        lp = model.lm_head(last).float()[:, choice_ids].log_softmax(1)
        preds = lp.argmax(1).cpu().tolist()
        for j, (_, ans, _) in enumerate(batch):
            correct.append(int(preds[j] == ans))
            gold_lp.append(float(lp[j, ans].item()))
    return {"correct": correct, "gold_logp": gold_lp, "acc": float(np.mean(correct))}


@torch.inference_mode()
def eval_gsm8k_em(model, tok, experts, adapter, phi, items, bs: int = 16, max_new_tokens: int = 512, short: int = 256):
    """Greedy GSM8K exact match (spec Addendum B): max 512 new tokens, first number after first '####'.
    Also reports EM on the same generation cut at `short` tokens (truncation check) and saves texts."""
    dev = D.first_device(model)
    S.set_state(experts, lora=None if adapter is None else cast_adapter(adapter), phi_l=phi)
    tok.padding_side = "left"
    correct, correct_short, hit_max, texts_out = [], [], [], []
    for i in range(0, len(items), bs):
        batch = items[i : i + bs]
        enc = tok([r["prompt"] for r in batch], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(dev) for k, v in enc.items()}
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id, use_cache=True)
        new = gen[:, enc["input_ids"].shape[1] :]
        texts = tok.batch_decode(new, skip_special_tokens=True)
        texts_short = tok.batch_decode(new[:, :short], skip_special_tokens=True)
        for j, (row, txt, txs) in enumerate(zip(batch, texts, texts_short)):
            ok = lambda t: int((p := extract_generated_answer(t)) is not None and row["gold"] is not None and p == row["gold"])
            correct.append(ok(txt))
            correct_short.append(ok(txs))
            hit_max.append(int(not (new[j] == tok.eos_token_id).any() and not (new[j] == tok.pad_token_id).any()))
            texts_out.append(txt)
    tok.padding_side = "right"
    return {"correct": correct, "acc": float(np.mean(correct)), "correct_256": correct_short,
            "acc_256": float(np.mean(correct_short)), "hit_max_rate": float(np.mean(hit_max)), "texts": texts_out}


def train_sft_adapter(model, experts, train_rows, phi, pad_id, *, seed, rank, alpha, layout, lr, bs, micro_bs, epochs=1, log=None):
    """GSM8K SFT of an experts-only LoRA under a fixed gate phi (None = ungated). Shared by stage 0 and stage 1."""
    dev = D.first_device(model)
    adapter = make_adapter(experts, seed=seed, rank=rank, alpha=alpha, layout=layout)
    params = [q for layer in adapter for b, a, _ in layer.values() for q in (a, b)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    per_epoch = len(train_rows) // bs
    steps = per_epoch * epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
    accum = bs // micro_bs
    losses = []
    for step in range(steps):
        opt.zero_grad()
        k = step % per_epoch
        batch = train_rows[k * bs : (k + 1) * bs]
        tot = 0.0
        for j in range(0, len(batch), micro_bs):
            ids, att, lab = D.pad([(x["ids"], x["lab"]) for x in batch[j : j + micro_bs]], pad_id)
            S.set_state(experts, lora=cast_adapter(adapter), phi_l=phi)
            logits = model(ids.to(dev), attention_mask=att.to(dev), use_cache=False).logits[:, :-1]
            loss = -S.token_logprobs(logits, ids[:, 1:].to(dev))[lab[:, 1:].to(dev)].mean() / accum
            loss.backward()
            tot += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        losses.append(tot)
        if log and step % 32 == 0:
            log(f"step {step}/{steps} loss {tot:.4f}")
    return adapter, losses


def save_adapter(adapter, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save([{k: (b.detach().cpu(), a.detach().cpu(), s) for k, (b, a, s) in layer.items()} for layer in adapter], path)


# ---------------- Stage 0 (spec Addendum A): ungated forgetting stress test + recipe selection ----------------
GSM_SCREEN = 400


def gsm8k_split(tok, part: str):
    """Seed-42 shuffle of the GSM8K test split (validation.parquet): screen = [0:400), final = [400:1319)."""
    df = pd.read_parquet(f"{D.LORA_ROOT}/data/gsm8k/validation.parquet").sample(frac=1, random_state=42)
    df = df.iloc[:GSM_SCREEN] if part == "screen" else df.iloc[GSM_SCREEN:]
    return [
        {
            "id": int(idx),
            "prompt": render_prompt(tok, row.prompt),
            "gold": extract_gsm_number(row.extra_info["answer"]),
        }
        for idx, row in df.iterrows()
    ]


def mmlu_split(split: str):
    """All items of an MMLU split ('validation' = stage-0 screen, 'test' = final). (raw_prompt, chat_question, answer, id)."""
    root = Path(os.environ["HF_HOME"]) / "datasets/cais___mmlu"
    rows = []
    for path in sorted(root.glob(f"*/*/*/mmlu-{split}.arrow")):
        subject = path.relative_to(root).parts[0]
        if subject == "all":
            continue
        for i, r in enumerate(pa.ipc.open_stream(pa.memory_map(str(path))).read_all().to_pylist()):
            options = "\n".join(f"{c}. {t}" for c, t in zip("ABCD", r["choices"]))
            head = f"The following is a multiple choice question about {subject.replace('_', ' ')}.\n\n{r['question']}\n{options}"
            rows.append((head + "\nAnswer:", head + "\n\nAnswer with only the letter (A, B, C, or D).", int(r["answer"]), f"{subject}:{i}"))
    return rows


LETTER = re.compile(r"\b([ABCD])\b")


@torch.inference_mode()
def eval_mmlu_freeform(model, tok, experts, adapter, phi, items, bs: int = 64):
    """Free-form MMLU: chat template, greedy <=8 new tokens, first standalone A-D letter (unparseable = wrong)."""
    dev = D.first_device(model)
    S.set_state(experts, lora=None if adapter is None else cast_adapter(adapter), phi_l=phi)
    tok.padding_side = "left"
    correct, parsed = [], []
    for i in range(0, len(items), bs):
        batch = items[i : i + bs]
        prompts = [r[0] if PROMPT_FORMAT == "plain" else
                   tok.apply_chat_template([{"role": "user", "content": r[1]}], tokenize=False, add_generation_prompt=True) for r in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        out = model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
        for r, txt in zip(batch, tok.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)):
            m = LETTER.search(txt)
            parsed.append(int(m is not None))
            correct.append(int(m is not None and "ABCD".index(m.group(1)) == r[2]))
    tok.padding_side = "right"
    return {"correct": correct, "parsed": parsed, "acc": float(np.mean(correct)), "parse_rate": float(np.mean(parsed))}


def paired_diff_ci(a, b, n: int = 10000, seed: int = 0):
    """Paired item bootstrap of mean(a - b), in points: [estimate, lo95, hi95]."""
    d = np.asarray(a, float) - np.asarray(b, float)
    boot = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    return [float(d.mean() * 100), float(np.percentile(boot, 2.5) * 100), float(np.percentile(boot, 97.5) * 100)]


def run_stage0(args, model, tok, experts, choice_ids, pad_id):
    """UNGATED ONLY. Never loads or evaluates a gate (spec Addendum A: stage 0 is gate-blind)."""
    gsm, mmlu = gsm8k_split(tok, "screen"), mmlu_split("validation")
    train = load_gsm8k(tok, "train", args.sft_train, seed=args.seed)
    if args.smoke:
        gsm, mmlu, train = gsm[:16], mmlu[:64], train[:64]
    mc = [(r[0], r[2], r[3]) for r in mmlu]
    tag = f"[stage0 lr={args.sft_lr} ep={args.epochs}]"

    def evaluate(adapter):
        return {
            "gsm8k_em": eval_gsm8k_em(model, tok, experts, adapter, None, gsm, bs=64),
            "mmlu_optlik": eval_mc(model, tok, experts, adapter, None, mc, choice_ids),
            "mmlu_free": eval_mmlu_freeform(model, tok, experts, adapter, None, mmlu),
        }

    t0 = time.time()
    cache = args.out.parent / "base_screen_v2.json"
    if cache.exists() and not args.smoke:
        base = json.loads(cache.read_text())
    else:
        base = evaluate(None)
        if not args.smoke:
            cache.write_text(json.dumps(base))
    print(f"{tag} base ({time.time() - t0:.0f}s): " + " ".join(f"{k}={v['acc']:.4f}" for k, v in base.items()), flush=True)
    t0 = time.time()
    if args.rescore:
        saved = torch.load(args.rescore, map_location="cpu")
        dev = D.first_device(model)
        adapter = [{k: (b.to(dev), a.to(dev), sc) for k, (b, a, sc) in layer.items()} for layer in saved]
        losses = json.loads(Path(str(args.rescore).replace(".adapter.pt", ".json")).read_text())["losses"]
    else:
      adapter, losses = train_sft_adapter(model, experts, train, None, pad_id, seed=args.seed, rank=args.rank, alpha=args.alpha,
                                        layout="shared", lr=args.sft_lr, bs=args.sft_bs, micro_bs=args.sft_micro_bs,
                                        epochs=args.epochs, log=lambda m: print(tag, m, flush=True))
      print(f"{tag} trained {len(losses)} steps in {time.time() - t0:.0f}s", flush=True)
      save_adapter(adapter, args.out.with_suffix(".adapter.pt"))
    full = evaluate(adapter)
    v = {
        "lr": args.sft_lr, "epochs": args.epochs, "steps": len(losses), "model": args.model,
        "em_gain": paired_diff_ci(full["gsm8k_em"]["correct"], base["gsm8k_em"]["correct"]),
        "optlik_change": paired_diff_ci(full["mmlu_optlik"]["correct"], base["mmlu_optlik"]["correct"]),
        "free_change": paired_diff_ci(full["mmlu_free"]["correct"], base["mmlu_free"]["correct"]),
        "em_gain_256": paired_diff_ci(full["gsm8k_em"]["correct_256"], base["gsm8k_em"]["correct_256"]),
        "hit_max_rate": [base["gsm8k_em"]["hit_max_rate"], full["gsm8k_em"]["hit_max_rate"]],
        "prompt_format": PROMPT_FORMAT, "rescored_from": str(args.rescore) if args.rescore else None,
        "parse_rate": [base["mmlu_free"]["parse_rate"], full["mmlu_free"]["parse_rate"]],
        "acc": {k: [base[k]["acc"], full[k]["acc"]] for k in base},
    }
    v["task_gain"] = v["em_gain"][1] > 0
    v["knowledge_drop"] = v["optlik_change"][2] < 0
    v["format_drop"] = v["free_change"][2] < 0
    v["stress_test"] = v["task_gain"] and v["knowledge_drop"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"verdict": v, "base": base, "full": full, "losses": losses, "config": {k: str(x) for k, x in vars(args).items()}}))
    print(f"{tag} VERDICT {json.dumps(v)}", flush=True)


# ---------------- Stage 1 (spec Addendum A): matched-task-accuracy comparison on the FINAL splits ----------------
OUT_ROOT = Path(os.environ.get("SG_OUT_ROOT", ROOT / "results/sg_lora_gpu"))  # override only for smoke tests
# preventive arms: name -> (gate file in the profile dir or None, lr multiplier, rank). alpha = 16*sqrt(r/8) holds alpha/sqrt(r).
PREVENTIVE = {
    "full": (None, 1.0, 8),
    "sg_hard": ("base_hard", 1.0, 8),
    "sg_hard_t1000": ("base_hard_t1000", 1.0, 8),
    "sg_soft": ("base_soft", 1.0, 8),
    "activation": ("activation", 1.0, 8),
    "random": ("random", 1.0, 8),
    "lr_quarter": (None, 0.25, 8),
    "lr_half": (None, 0.5, 8),
    "rank1": (None, 1.0, 1),
    "rank2": (None, 1.0, 2),
    "rank4": (None, 1.0, 4),
}
POSTHOC = ["post_repair_hard", "post_base_hard", "post_activation", "post_random",
           "post_shrink_0.25", "post_shrink_0.5", "post_shrink_0.75"]


def select_recipe():
    """Spec Addenda A+B: Instruct (re-scored) if any config passes the stress test, else base; smallest lr*epochs, tie -> fewer epochs."""
    for group, model, fmt in (("stage0/rescored", "allenai/OLMoE-1B-7B-0125-Instruct", "chat"),
                              ("stage0_base", "allenai/OLMoE-1B-7B-0125", "plain")):
        rows = [json.loads(f.read_text())["verdict"] for f in sorted((OUT_ROOT / group).glob("lr*_ep*.json"))]
        if len(rows) != 6:
            raise SystemExit(f"{group}: expected 6 stage-0 results, found {len(rows)}")
        ok = sorted((v for v in rows if v["stress_test"]), key=lambda v: (v["lr"] * v["epochs"], v["epochs"]))
        if ok:
            v = ok[0]
            return {"model": model, "prompt_format": fmt, "lr": v["lr"], "epochs": v["epochs"], "group": group, "verdict": v}
    return None


@torch.inference_mode()
def eval_kl_paired(model, experts, adapter, phi, rows, pad_id, bs: int = 8):
    """Per-token KL(base || adapted) and KL(adapted || base) on held-out text, base recomputed per batch (no cache)."""
    dev = D.first_device(model)
    kl_f = kl_r = ntok = 0.0
    for i in range(0, len(rows), bs):
        ids, att, lab = D.pad(rows[i : i + bs], pad_id)
        ids, att, mask = ids.to(dev), att.to(dev), lab[:, 1:].to(dev)
        S.set_state(experts)
        b = model(ids, attention_mask=att, use_cache=False).logits[:, :-1].float().log_softmax(-1)
        S.set_state(experts, lora=cast_adapter(adapter), phi_l=phi)
        lp = model(ids, attention_mask=att, use_cache=False).logits[:, :-1].float().log_softmax(-1)
        kl_f += float((mask * (b.exp() * (b - lp)).sum(-1)).sum())
        kl_r += float((mask * (lp.exp() * (lp - b)).sum(-1)).sum())
        ntok += float(mask.sum())
    return {"kl_fwd": kl_f / ntok, "kl_rev": kl_r / ntok, "tokens": ntok}


def evaluate_final(model, tok, experts, adapter, phi, data, choice_ids, pad_id):
    out = {
        "gsm8k_em": eval_gsm8k_em(model, tok, experts, adapter, phi, data["gsm"], bs=128),
        "mmlu_optlik": eval_mc(model, tok, experts, adapter, phi, data["mmlu_mc"], choice_ids),
        "mmlu_free": eval_mmlu_freeform(model, tok, experts, adapter, phi, data["mmlu"], bs=128),
        "arc_optlik": eval_mc(model, tok, experts, adapter, phi, data["arc"], choice_ids),
    }
    for k in ("mmlu_optlik", "mmlu_free", "arc_optlik"):
        out[k].pop("gold_logp", None)
    if adapter is not None:
        out["kl_wiki"] = eval_kl_paired(model, experts, adapter, phi, data["wiki"], pad_id)
        out["kl_code"] = eval_kl_paired(model, experts, adapter, phi, data["code"], pad_id)
    return out


def run_stage1(args, model, tok, experts, choice_ids, pad_id):
    lock = json.loads((OUT_ROOT / "stage0/LOCK").read_text())
    assert lock["model"] == args.model and lock["prompt_format"] == PROMPT_FORMAT, "model/format must match LOCK"
    out_dir = OUT_ROOT / "stage1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.arm}_s{args.seed}.json"
    data = {"gsm": gsm8k_split(tok, "final"), "mmlu": mmlu_split("test"), "arc": load_arc("test", tok, limit=None),
            "wiki": load_offdomain_eval(tok, "wiki"), "code": load_offdomain_eval(tok, "code")}
    data["mmlu_mc"] = [(r[0], r[2], r[3]) for r in data["mmlu"]]
    if args.smoke:
        data = {k: v[:16] for k, v in data.items()}
    tag = f"[stage1 {args.arm} s{args.seed}]"
    rec = {"arm": args.arm, "seed": args.seed, "lock": lock, "ids": {"gsm8k_final": [r["id"] for r in data["gsm"]],
           "mmlu_test": [r[3] for r in data["mmlu"]], "arc_test": [r[2] for r in data["arc"]]}}
    t0 = time.time()
    gate_file = lambda name: np.load(args.gates_dir / f"{name}.npz")["phi"].astype(np.float32)
    if args.arm == "base":
        adapter, phi = None, None
    elif args.arm in PREVENTIVE:
        gname, mult, rank = PREVENTIVE[args.arm]
        phi = None if gname is None else gate_file(gname)
        train = load_gsm8k(tok, "train", args.sft_train, seed=args.seed)
        adapter, losses = train_sft_adapter(model, experts, train, phi, pad_id, seed=args.seed, rank=rank,
                                            alpha=16.0 * math.sqrt(rank / 8), layout="shared", lr=lock["lr"] * mult,
                                            bs=args.sft_bs, micro_bs=args.sft_micro_bs, epochs=lock["epochs"],
                                            log=lambda m: print(tag, m, flush=True))
        save_adapter(adapter, out.with_suffix(".adapter.pt"))
        rec.update(losses=losses, lr=lock["lr"] * mult, rank=rank)
    elif args.arm in POSTHOC:
        src = out_dir / f"full_s{args.seed}.adapter.pt"
        for _ in range(720):  # wait up to 6 h for this seed's full adapter
            if src.exists() and (out_dir / f"full_s{args.seed}.json").exists():
                break
            time.sleep(30)
        dev = D.first_device(model)
        adapter = [{k: (b.to(dev), a.to(dev), sc) for k, (b, a, sc) in layer.items()} for layer in torch.load(src, map_location="cpu")]
        if args.arm == "post_repair_hard":
            cal = load_offdomain_cal(tok, length=256, n=64)
            g = score(model, experts, cast_adapter(adapter), cal, seed=42)
            phi = gates(np.square(g).sum(0) / sum(len(x) - 1 for x in cal), 100.0, 0.01)["hard"]
        elif args.arm.startswith("post_shrink_"):
            c = float(args.arm.rsplit("_", 1)[1])
            phi = np.full((len(experts), experts[0].num_experts), c, dtype=np.float32)
        else:
            phi = gate_file({"post_base_hard": "base_hard", "post_activation": "activation", "post_random": "random"}[args.arm])
    else:
        raise SystemExit(f"unknown arm {args.arm}")
    if phi is not None:
        rec["gate_zeros"] = np.argwhere(phi == 0).tolist()
        rec["gate_mean"] = float(phi.mean())
    print(f"{tag} ready ({time.time() - t0:.0f}s); evaluating", flush=True)
    rec["eval"] = evaluate_final(model, tok, experts, adapter, phi, data, choice_ids, pad_id)
    out.write_text(json.dumps(rec))
    e = rec["eval"]
    print(f"{tag} gsm={e['gsm8k_em']['acc']:.4f} mmlu_ol={e['mmlu_optlik']['acc']:.4f} mmlu_free={e['mmlu_free']['acc']:.4f} "
          f"arc={e['arc_optlik']['acc']:.4f} ({time.time() - t0:.0f}s)", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["stage0", "lock", "stage1"], required=True)
    p.add_argument("--arm", default=None, help="stage1 arm: base | " + " | ".join(list(PREVENTIVE) + POSTHOC))
    p.add_argument("--model", default=MODEL)
    p.add_argument("--epochs", type=int, default=1, help="stage0 only")
    p.add_argument("--smoke", action="store_true", help="stage0 only: tiny sizes")
    p.add_argument("--prompt_format", choices=["chat", "plain"], default="chat")
    p.add_argument("--rescore", type=Path, default=None, help="stage0 only: evaluate a saved adapter instead of training")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gates_dir", type=Path, default=ROOT / "results/gates/sg_olmoe_gpu")
    p.add_argument("--out", type=Path, default=None, help="stage0 output json")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--tau", type=float, default=100.0)
    p.add_argument("--strength", type=float, default=0.01)
    p.add_argument("--sft_train", type=int, default=2048)
    p.add_argument("--sft_val", type=int, default=256)
    p.add_argument("--sft_bs", type=int, default=16)
    p.add_argument("--sft_micro_bs", type=int, default=16)
    p.add_argument("--sft_lr", type=float, default=5e-4)
    p.add_argument("--kl_seqs", type=int, default=128)
    p.add_argument("--mmlu_per_subj", type=int, default=20)
    p.add_argument("--arms", default=None, help="comma-separated subset of arms (optional)")
    args = p.parse_args(argv)
    global PROMPT_FORMAT
    PROMPT_FORMAT = args.prompt_format
    if args.task == "lock":
        recipe = select_recipe()
        (OUT_ROOT / "stage0/LOCK" if recipe else OUT_ROOT / "stage0/NO_STRESS_TEST").write_text(json.dumps(recipe or {}, indent=2))
        print("LOCK" if recipe else "NO STRESS TEST", json.dumps(recipe, indent=2) if recipe else "")
        return

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": args.device})
    model.eval().requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    options = [tok.encode(" " + c, add_special_tokens=False) for c in "ABCD"]
    assert all(len(x) == 1 for x in options)
    choice_ids = [x[0] for x in options]
    experts = S.install(model)
    if args.task == "stage0":
        return run_stage0(args, model, tok, experts, choice_ids, tok.pad_token_id)
    return run_stage1(args, model, tok, experts, choice_ids, tok.pad_token_id)

if __name__ == "__main__":
    main()
