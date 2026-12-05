"""Preventive OLMoE pilot with one-token, four-choice GRPO on ARC-Challenge."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
from sg_lora import gates
from sg_lora_prevention import MODEL, OUT, D, S, cast, evaluate, trainable_factors, wiki
from transformers import AutoModelForCausalLM, AutoTokenizer


def questions(split, size, tokenizer):
    root = Path(os.environ["HF_HOME"]) / "datasets/allenai___ai2_arc/ARC-Challenge"
    path = next(root.glob(f"*/*/*-{split}.arrow"))
    rows = pa.ipc.open_stream(pa.memory_map(str(path))).read_all().to_pylist()
    rng = np.random.default_rng(21)
    result = []
    for i in rng.permutation(len(rows)):
        row = rows[i]
        if row["choices"]["label"] != list("ABCD") or row["answerKey"] not in list(
            "ABCD"
        ):
            continue
        options = "\n".join(
            f"{label}. {text}" for label, text in zip("ABCD", row["choices"]["text"])
        )
        prompt = row["question"] + "\n" + options + "\nAnswer:"
        if len(tokenizer.encode(prompt)) <= 192:
            result.append((prompt, "ABCD".index(row["answerKey"]), row["id"]))
        if len(result) == size:
            return result
    raise ValueError("Insufficient ARC questions")


def scores(model, tok, rows, choice_ids):
    enc = tok(
        [r[0] for r in rows],
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    )
    h = model.model(**enc, use_cache=False).last_hidden_state
    last = h[torch.arange(len(rows)), enc.attention_mask.sum(1) - 1]
    return model.lm_head(last).float()[:, choice_ids].log_softmax(1)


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
    tok.padding_side = "right"
    options = [tok.encode(" " + c, add_special_tokens=False) for c in "ABCD"]
    assert all(len(x) == 1 for x in options)
    choice_ids = [x[0] for x in options]
    train, test = questions("train", 32, tok), questions("validation", 64, tok)
    experts = S.install(model)
    d = np.load(OUT / "olmoe-probe.npz")
    variants = gates(d["F_a"] + d["F_b"], 100, 0.01)
    hard, soft = variants.values()
    variants.update(full=np.ones_like(hard), uniform=np.full_like(soft, soft.mean()))
    if args.controls:
        from sg_lora_controls import top_mask

        d = np.load(OUT / "olmoe-activation-routing.npz")
        k = int((hard == 0).sum())
        variants = {
            "activation": top_mask(d["max_output"], k),
            "routing": top_mask(d["assignments"], k),
        }
    qwen = AutoTokenizer.from_pretrained(D.MODEL)
    batches = {
        k: D.pad(wiki(tok, qwen, k, range(128, 136)), tok.pad_token_id)
        for k in S.DOMAINS
    }
    with torch.no_grad():
        base = {
            k: model(x, attention_mask=att, use_cache=False)
            .logits[:, :-1]
            .float()
            .log_softmax(-1)
            for k, (x, att, _) in batches.items()
        }
        initial = torch.cat(
            [
                scores(model, tok, test[i : i + 8], choice_ids)
                for i in range(0, len(test), 8)
            ]
        )
    report = {
        "validation_ids": [r[2] for r in test],
        "labels": [r[1] for r in test],
        "base_logp": initial.tolist(),
        "arms": {},
    }
    for key, phi in variants.items():
        adapter = trainable_factors(experts, seed=42)
        params = [p for layer in adapter for b, a, _ in layer.values() for p in (a, b)]
        opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.0)
        gen = torch.Generator().manual_seed(42)
        active = []
        for i in range(0, len(train), 4):
            batch = train[i : i + 4]
            labels = torch.tensor([r[1] for r in batch])
            S.set_state(experts, lora=cast(adapter), phi_l=phi)
            lp = scores(model, tok, batch, choice_ids)
            with torch.no_grad():
                actions = torch.multinomial(
                    lp.exp(), 8, replacement=True, generator=gen
                )
                rewards = (actions == labels[:, None]).float()
                sd = rewards.std(1, keepdim=True)
                adv = (rewards - rewards.mean(1, keepdim=True)) / (sd + 1e-4)
                active.append(int((sd > 0).sum()))
            # One on-policy gradient step per rollout. At the sampling policy the ratio is one.
            selected = lp.gather(1, actions)
            ratio = (selected - selected.detach()).exp()
            loss = -(ratio * adv).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        drift = evaluate(model, experts, adapter, phi, batches, base)
        with torch.no_grad():
            final = torch.cat(
                [
                    scores(model, tok, test[i : i + 8], choice_ids)
                    for i in range(0, len(test), 8)
                ]
            )
        report["arms"][key] = {
            "active_groups": active,
            "drift": drift,
            "validation_logp": final.tolist(),
        }
        (
            OUT / ("olmoe-grpo-controls.json" if args.controls else "olmoe-grpo.json")
        ).write_text(json.dumps(report))
        print(key, sum(active), flush=True)


if __name__ == "__main__":
    main()
