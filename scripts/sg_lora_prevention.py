"""Small matched SFT experiment with base-only calibration on OLMoE."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sensitivity_probe as S
import torch
from sg_lora import gates
from sg_lora_profile import unit_probe
from transformers import AutoModelForCausalLM, AutoTokenizer

D = S.D
OUT = Path(__file__).resolve().parents[1] / "results/sg_lora"
MODEL = "allenai/OLMoE-1B-7B-0125-Instruct"


def trainable_factors(experts, seed, rank=8):
    gen = torch.Generator().manual_seed(seed)
    layers = []
    for ex in experts:
        layer = {}
        for key, w in (("fc1", ex.gate_up_proj), ("fc2", ex.down_proj)):
            _, out_dim, in_dim = w.shape
            a = torch.randn(1, rank, in_dim, generator=gen) / in_dim**0.5
            b = torch.zeros(1, out_dim, rank)
            layer[key] = (b.requires_grad_(), a.requires_grad_(), 1.0)
        layers.append(layer)
    return layers


def cast(layers):
    return [
        {k: (b.bfloat16(), a.bfloat16(), s) for k, (b, a, s) in layer.items()}
        for layer in layers
    ]


def wiki(tok, source_tok, domain, indices):
    data = S.off_split(S.DOMAINS[domain])
    all_rows = [row for part in data for row in part]
    result = []
    for i in indices:
        text = source_tok.decode(all_rows[i][0][:128], skip_special_tokens=True)
        x = torch.tensor(tok.encode(text, add_special_tokens=False)[:64])
        result.append((x, torch.ones_like(x, dtype=torch.bool)))
    return result


def gsm(tok, split, n):
    df = pd.read_parquet(f"{D.LORA_ROOT}/data/gsm8k/{split}.parquet")
    rows = []
    for row in df.sample(frac=1, random_state=42).itertuples():
        prompt = tok.apply_chat_template(
            list(row.prompt), tokenize=False, add_generation_prompt=True
        )
        x, lab = D.encode_pr(tok, prompt, row.extra_info["answer"], 192)
        if lab.sum() >= 16:
            rows.append((x, lab))
        if len(rows) == n:
            return rows
    raise ValueError("Insufficient GSM8K examples")


def profile(model, experts, adapter, calibration):
    halves = []
    for i in range(2):
        S.set_state(experts, lora=cast(adapter))
        halves.append(
            S.fisher_diag(model, experts, calibration[i::2], seed=42 + i)["F"]
        )
    return np.stack(halves)


@torch.no_grad()
def evaluate(model, experts, adapter, phi, batches, base):
    S.set_state(experts, lora=cast(adapter), phi_l=phi)
    rows = {}
    for key, (ids, att, lab) in batches.items():
        lp = (
            model(ids, attention_mask=att, use_cache=False)
            .logits[:, :-1]
            .float()
            .log_softmax(-1)
        )
        b = base[key]
        mask = lab[:, 1:]
        kl = (b.exp() * (b - lp)).sum(-1)
        gain = (lp - b).gather(-1, ids[:, 1:, None]).squeeze(-1)
        rows[key] = [
            {"tokens": int(n), "kl_sum": float(k), "logp_gain_sum": float(g)}
            for n, k, g in zip(mask.sum(1), (mask * kl).sum(1), (mask * gain).sum(1))
        ]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(12)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map={"": "cpu"}
    )
    model.eval().requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(MODEL)
    qwen = AutoTokenizer.from_pretrained(D.MODEL)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    experts = S.install(model)
    calibration = wiki(tok, qwen, "wiki", range(16))
    if args.controls:
        from sg_lora_controls import profile as output_profile
        from sg_lora_controls import top_mask

        act, counts = output_profile(model, experts, calibration)
        np.savez(
            OUT / "olmoe-activation-routing.npz", max_output=act, assignments=counts
        )
        k = int((np.load(OUT / "olmoe-hard.npz")["phi"] == 0).sum())
        variants = {"activation": top_mask(act, k), "routing": top_mask(counts, k)}
    else:
        random_profile = profile(
            model, experts, unit_probe(experts, rank=8, seed=7), calibration
        )
        OUT.mkdir(exist_ok=True, parents=True)
        np.savez(OUT / "olmoe-probe.npz", F_a=random_profile[0], F_b=random_profile[1])
        variants = gates(random_profile.sum(0), 100, 0.01)
        hard, soft = variants.values()
        rng = np.random.default_rng(42)
        variants.update(
            full=np.ones_like(hard),
            uniform=np.full_like(hard, soft.mean()),
            random=np.stack([rng.permutation(row) for row in hard]),
        )
    train = gsm(tok, "train", 8)
    batches = {
        name: D.pad(wiki(tok, qwen, name, range(128, 136)), pad) for name in S.DOMAINS
    }
    batches["gsm8k"] = D.pad(gsm(tok, "validation", 8), pad)
    S.set_state(experts)
    with torch.no_grad():
        base = {
            k: model(x, attention_mask=att, use_cache=False)
            .logits[:, :-1]
            .float()
            .log_softmax(-1)
            for k, (x, att, _) in batches.items()
        }
    report = {}
    # Same initialization, examples, order, optimizer, and number of steps for all gates.
    for key, phi in variants.items():
        print("train", key, flush=True)
        adapter = trainable_factors(experts, seed=42)
        params = [p for layer in adapter for b, a, _ in layer.values() for p in (a, b)]
        opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.0)
        for i in range(0, len(train), 2):
            ids, att, lab = D.pad(train[i : i + 2], pad)
            S.set_state(experts, lora=cast(adapter), phi_l=phi)
            logits = model(ids, attention_mask=att, use_cache=False).logits[:, :-1]
            loss = -S.token_logprobs(logits, ids[:, 1:])[lab[:, 1:]].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        report[key] = evaluate(model, experts, adapter, phi, batches, base)
        np.savez(OUT / f"olmoe-{key}.npz", phi=phi)
        if key == "full":
            learned = profile(model, experts, adapter, calibration)
            np.savez(OUT / "olmoe-learned.npz", F_a=learned[0], F_b=learned[1])
            for name, gate in gates(learned.sum(0), 100, 0.01).items():
                report["repair_" + name] = evaluate(
                    model, experts, adapter, gate, batches, base
                )
        (
            OUT / ("olmoe-sft-controls.json" if args.controls else "olmoe-sft.json")
        ).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
