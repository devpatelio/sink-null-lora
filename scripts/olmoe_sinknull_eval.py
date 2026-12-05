"""OLMoE Sink-Null transfer test (spec: sensitivity-probe.md, "Automatic sink-expert detector + OLMoE transfer test").
Evaluates a saved stage-1 full adapter (results/sg_lora_gpu/stage1/full_s{seed}.adapter.pt) under one variant:
  sn   : Sink-Null rank-1 projection on the detected sink experts (gate_dir/sinknull_k1.npz)
  rand : the same experts, a random rank-1 basis (gate_dir/random_k1.npz)
  mask : whole-expert masking of the detected experts (gate_dir/mask.npz)
  online: TRAIN a new adapter with the detected experts gated (phi = mask.npz), exactly like stage 1's "full" arm
          otherwise (sg_lora_olmoe_gpu.train_sft_adapter, locked lr/epochs, rank 8, alpha 16, shared, same data/seed),
          then evaluate it under the same gate
using sg_lora_olmoe_gpu.evaluate_final unchanged (plain format, the same item sets as stage 1). Output:
results/sg_lora_gpu/sinknull/{variant}_s{seed}.json, same layout as stage1/{arm}_s{seed}.json.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offline_lora_diag as D  # noqa: E402
import sensitivity_probe as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GATE_DIR = ROOT / "results/gates/sinknull_detect_olmoe"
VARIANTS = {"sn": "sinknull_k1.npz", "rand": "random_k1.npz", "mask": "mask.npz", "online": "mask.npz", "all0": None}
TRAINS = {"online"}
TOKEN0 = {"all0"}  # spec "Token-0 adapter blocking": every expert's LoRA off at the first real token, post hoc


def setup_token0(model, experts):
    """All-expert phi = 0 scoped to the first real token (offline_lora_diag.install_scope 'pos0'). Returns phi."""
    D.set_proj(experts, None)
    D.install_scope(model, experts, "pos0")
    return np.zeros((len(experts), experts[0].num_experts), dtype=np.float32)


def prepare(variant, gate_dir, experts):
    """Set the Sink-Null projection on `experts` (or clear it) and return the phi to pass to evaluate_final."""
    f = str(Path(gate_dir) / VARIANTS[variant])
    if variant in ("mask", "online"):
        D.set_proj(experts, None)
        phi = D.load_gate_phi(f)
        return phi, f
    proj = D.load_sinkproj(f)
    if not proj:
        raise ValueError(f"{f} has no projections")
    D.set_proj(experts, proj)
    return None, f


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--variant", choices=list(VARIANTS), required=True)
    ap.add_argument("--gate_dir", default=str(GATE_DIR))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    import sg_lora_olmoe_gpu as O
    from transformers import AutoModelForCausalLM, AutoTokenizer
    lock = json.loads((O.OUT_ROOT / "stage0/LOCK").read_text())
    O.PROMPT_FORMAT = lock["prompt_format"]
    model = AutoModelForCausalLM.from_pretrained(lock["model"], dtype=torch.bfloat16, device_map={"": a.device})
    model.eval().requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(lock["model"])
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    choice_ids = [tok.encode(" " + c, add_special_tokens=False)[0] for c in "ABCD"]
    experts = S.install(model)
    data = {"gsm": O.gsm8k_split(tok, "final"), "mmlu": O.mmlu_split("test"), "arc": O.load_arc("test", tok, limit=None),
            "wiki": O.load_offdomain_eval(tok, "wiki"), "code": O.load_offdomain_eval(tok, "code")}
    data["mmlu_mc"] = [(r[0], r[2], r[3]) for r in data["mmlu"]]
    if a.smoke:
        data = {k: v[:16] for k, v in data.items()}
    out = O.OUT_ROOT / "sinknull" / f"{a.variant}_s{a.seed}{'_smoke' if a.smoke else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.variant in TOKEN0:
        phi, gf = setup_token0(model, experts), "token0:all-experts"
    else:
        phi, gf = prepare(a.variant, a.gate_dir, experts)
    t0 = time.time()
    dev = D.first_device(model)
    extra = {}
    if a.variant in TRAINS:
        train = O.load_gsm8k(tok, "train", 16 if a.smoke else 2048, seed=a.seed)
        adapter, losses = O.train_sft_adapter(model, experts, train, phi, tok.pad_token_id, seed=a.seed, rank=8, alpha=16.0,
                                              layout="shared", lr=lock["lr"], bs=16, micro_bs=16, epochs=lock["epochs"],
                                              log=lambda msg: print(f"[sinknull online s{a.seed}]", msg, flush=True))
        O.save_adapter(adapter, out.with_suffix(".adapter.pt"))
        extra = {"losses": losses, "lr": lock["lr"], "rank": 8}
    else:
        src = O.OUT_ROOT / f"stage1/full_s{a.seed}.adapter.pt"
        adapter = [{k: (b.to(dev), A.to(dev), sc) for k, (b, A, sc) in layer.items()} for layer in torch.load(src, map_location="cpu")]
    rec = {"arm": f"sinknull_{a.variant}", "seed": a.seed, "lock": lock, "gate_file": gf, "smoke": a.smoke,
           "ids": {"gsm8k_final": [r["id"] for r in data["gsm"]], "mmlu_test": [r[3] for r in data["mmlu"]],
                   "arc_test": [r[2] for r in data["arc"]]}}
    rec.update(extra)
    if phi is not None:
        rec["gate_zeros"] = np.argwhere(phi == 0).tolist()
    rec["proj"] = D.proj_summary(D.load_sinkproj(gf)) if a.variant in ("sn", "rand") else None
    if a.variant in TOKEN0:  # full-sequence evals only: the token-0 hook refuses cached generation (GSM8K, free-form MMLU)
        ev = {"mmlu_optlik": O.eval_mc(model, tok, experts, adapter, phi, data["mmlu_mc"], choice_ids),
              "arc_optlik": O.eval_mc(model, tok, experts, adapter, phi, data["arc"], choice_ids)}
        for k in ev:
            ev[k].pop("gold_logp", None)
        ev["kl_wiki"] = O.eval_kl_paired(model, experts, adapter, phi, data["wiki"], tok.pad_token_id)
        ev["kl_code"] = O.eval_kl_paired(model, experts, adapter, phi, data["code"], tok.pad_token_id)
        rec["eval"] = ev
    else:
        rec["eval"] = O.evaluate_final(model, tok, experts, adapter, phi, data, choice_ids, tok.pad_token_id)
    out.write_text(json.dumps(rec))
    e = rec["eval"]
    print(f"[sinknull {a.variant} s{a.seed}] " + " ".join(f"{k}={v['acc']:.4f}" for k, v in e.items() if "acc" in v)
          + f" ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
