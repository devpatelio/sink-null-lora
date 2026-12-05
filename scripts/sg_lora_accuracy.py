"""Paired zero-shot accuracy pilot on two uniformly sampled questions from each MMLU subject."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
from sg_lora_pilot import OUT, ROOT, RUN, D, S


def questions():
    root = Path(os.environ["HF_HOME"]) / "datasets/cais___mmlu"
    rng = np.random.default_rng(42)
    rows = []
    for path in sorted(root.glob("*/*/*/mmlu-test.arrow")):
        subject = path.relative_to(root).parts[0]
        table = pa.ipc.open_stream(pa.memory_map(str(path))).read_all()
        for idx in rng.choice(len(table), 2, replace=False):
            r = table.slice(int(idx), 1).to_pylist()[0]
            options = "\n".join(f"{c}. {s}" for c, s in zip("ABCD", r["choices"]))
            prompt = f"The following is a multiple choice question about {subject.replace('_', ' ')}.\n\n{r['question']}\n{options}\nAnswer:"
            rows.append((subject, int(idx), r["answer"], prompt))
    assert len(rows) == 114
    return rows


@torch.inference_mode()
def main():
    torch.set_num_threads(12)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--arm", choices=["hard", "soft"])
    args = parser.parse_args()
    rows = questions()
    model, tok = S.load_split_model(["cpu"])
    experts = S.install(model)
    adapter = D.adapter_to_layers(D.load_adapter(RUN, 30), experts)
    # Right-pad; gather the logit at each prompt's actual end.
    tok.padding_side = "right"
    options = [tok.encode(" " + c, add_special_tokens=False) for c in "ABCD"]
    assert all(len(ids) == 1 for ids in options)
    ids = [v[0] for v in options]
    rows.sort(key=lambda r: len(r[3]))
    variants = {
        "base": None,
        "full": None,
        "se3": ROOT / "results/gates/superexperts3.npz",
        "hard": OUT / "qwen-base-hard.npz",
        "soft": OUT / "qwen-base-soft.npz",
    }
    filename = "qwen-mmlu-pilot.json"
    if args.controls:
        from sg_lora_controls import top_mask

        k = int((np.load(variants["hard"])["phi"] == 0).sum())
        soft = np.load(variants["soft"])["phi"]
        extra = {
            "activation": top_mask(
                np.load(OUT / "qwen-activation-routing.npz")["max_output"], k
            ),
            "uniform_soft": np.full_like(soft, soft.mean()),
        }
        variants = {}
        for key, phi in extra.items():
            path = OUT / f"qwen-control-{key}.npz"
            np.savez(path, phi=phi)
            variants[key] = path
        filename = "qwen-mmlu-controls.json"
    if args.arm:
        variants = {args.arm: variants[args.arm]}
        filename = f"qwen-mmlu-{args.arm}.json"
    report = [{"subject": s, "index": i, "answer": a} for s, i, a, _ in rows]
    for key, path in variants.items():
        phi = np.load(path)["phi"] if path else None
        S.set_state(experts, lora=None if key == "base" else adapter, phi_l=phi)
        for i in range(0, len(rows), 12):
            enc = tok(
                [r[3] for r in rows[i : i + 12]],
                padding=True,
                return_tensors="pt",
                add_special_tokens=False,
            )
            # Project just the final hidden state of each question to vocabulary logits.
            hidden = model.model(**enc, use_cache=False).last_hidden_state
            last = hidden[torch.arange(len(hidden)), enc.attention_mask.sum(1) - 1]
            logits = model.lm_head(last).float()[:, ids]
            for row, scores in zip(report[i:], logits):
                row[key] = scores.tolist()
        (OUT / filename).write_text(json.dumps(report))
        print(
            key, sum(np.argmax(row[key]) == row["answer"] for row in report), flush=True
        )


if __name__ == "__main__":
    main()
