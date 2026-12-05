"""CPU post-hoc transfer pilot on the frozen Qwen rank-768 adapter. Run inside skyrl-lora."""

import json
from pathlib import Path

import numpy as np
import sensitivity_probe as S
import torch
from sg_lora import gates

D = S.D
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/sg_lora"
RUN = "e3_shared_r768_a256_s42"


def profiles():
    prefix = Path(D.OUT) / "sens_e4_shared_r48_a90_s42_s30_fisher_wiki_randprobe0.npz"
    with np.load(prefix) as d:
        phi = gates(d["Fwiki_a"] + d["Fwiki_b"], 100, 0.01)
    hard, soft = phi.values()
    rng = np.random.default_rng(42)
    count = np.load(Path(D.OUT) / "routing_base.npz")["wikitext103"]
    route = np.ones_like(hard)
    for i, row in enumerate(hard):
        route[i, np.argsort(-count[i], kind="stable")[: int((row == 0).sum())]] = 0
    phi.update(
        full=np.ones_like(hard),
        uniform=np.full_like(soft, soft.mean()),
        random=np.stack([rng.permutation(row) for row in hard]),
        routing=route,
        se3=np.load(ROOT / "results/gates/superexperts3.npz")["phi"],
    )
    return phi


def data(tok):
    for domain, name in S.DOMAINS.items():
        rows = S.off_split(name)[2]
        yield domain, [(x[:64], m[:64]) for x, m in rows[::16]]
    # One correct completion from each of eight distinct held-out prompts.
    rows = []
    for group in D.group_rows(D.read_dump(RUN, 30))[::4]:
        good = next((r for r in group if r["score"] > 0), None)
        if good is None:
            continue
        x, m = D.encode_pr(tok, good["prompt"], good["response"], 256)
        if m.sum() >= 32:
            end = int(torch.where(m)[0][0]) + 32
            rows.append((x[:end], m[:end]))
        if len(rows) == 8:
            break
    assert len(rows) == 8
    yield "correct_math_prefix", rows


@torch.inference_mode()
def evaluate(model, tok, experts, adapter, phi, outpath):
    results = {}
    for name, rows in data(tok):
        results[name] = {k: [] for k in phi}
        for i in range(0, len(rows), 4):
            ids, att, labels = D.pad(rows[i : i + 4], tok.pad_token_id)
            mask = labels[:, 1:]
            S.set_state(experts)
            base = (
                model(ids, attention_mask=att, use_cache=False)
                .logits[:, :-1]
                .float()
                .log_softmax(-1)
            )
            for key, value in phi.items():
                S.set_state(experts, lora=adapter, phi_l=value)
                lp = (
                    model(ids, attention_mask=att, use_cache=False)
                    .logits[:, :-1]
                    .float()
                    .log_softmax(-1)
                )
                kl = (base.exp() * (base - lp)).sum(-1)
                gain = (lp - base).gather(-1, ids[:, 1:, None]).squeeze(-1)
                for n, k, g in zip(
                    mask.sum(1), (mask * kl).sum(1), (mask * gain).sum(1)
                ):
                    results[name][key].append(
                        {
                            "tokens": int(n),
                            "kl_sum": float(k),
                            "logp_gain_sum": float(g),
                        }
                    )
            print(name, i + 4, flush=True)
            outpath.write_text(json.dumps(results, indent=2))


@torch.inference_mode()
def main():
    torch.set_num_threads(12)
    phi = profiles()
    OUT.mkdir(exist_ok=True, parents=True)
    model, tok = S.load_split_model(["cpu"])
    experts = S.install(model)
    adapter = D.adapter_to_layers(D.load_adapter(RUN, 30), experts)
    evaluate(model, tok, experts, adapter, phi, OUT / "qwen-transfer.json")
    for key, value in phi.items():
        np.savez(OUT / f"qwen-transfer-{key}.npz", phi=value)


if __name__ == "__main__":
    main()
