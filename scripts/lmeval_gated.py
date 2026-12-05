"""Downstream lm-evaluation-harness eval of Qwen3-30B-A3B-Base + a trained (optionally gated) MoE LoRA adapter.

The adapter is applied UNMERGED through sensitivity_probe's expert hook (`install` / `set_state(lora=, phi_l=)`), on a
model loaded exactly like offline_lora_diag.load_model (bf16, device_map split over --devices). The gate phi [L, E]
multiplies each routed expert's LoRA delta (phi = 0 skips it, so an all-zero gate is bit-identical to the base model).
The patched model object is handed to lm_eval's HFLM; each task runs with its own few-shot count.

Runs in the separate lm-eval venv (NOT the training venv), inside the container:
  docker exec skyrl-lora bash -lc 'cd /home/dev_patel/lora_research && \\
    HF_HOME=/mnt/work/dev_patel/lora_research/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \\
    LD_LIBRARY_PATH=/usr/local/cuda-compat CUDA_VISIBLE_DEVICES=0,1 \\
    /mnt/work/dev_patel/lora_research/venv/lmeval/bin/python scripts/lmeval_gated.py \\
      --run RUN --step N [--gate gate.npz] --tasks mmlu,hellaswag,arc_challenge --devices cuda:0,cuda:1'
  --base evaluates the unmodified base model. humaneval/mbpp execute model-written code: add --allow_code_eval.

Output: compact JSON (metrics per task/subtask, n-samples, per-task config summary, provenance incl. gate sha256).
"""
import argparse, glob, hashlib, json, os, platform, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offline_lora_diag as D  # noqa: E402
import sensitivity_probe as S  # noqa: E402
from make_moe_lora_gate import load_gate  # noqa: E402

REPO = "/home/dev_patel/lora_research"
OUT_DIR = f"{REPO}/results/downstream"
DEFAULT_TASKS = ["mmlu", "hellaswag", "arc_challenge"]
DEFAULT_FEWSHOT = {"mmlu": 5, "hellaswag": 10, "arc_challenge": 25, "humaneval": 0, "mbpp": 3}
CODE_TASKS = {"humaneval", "mbpp", "humaneval_plus", "mbpp_plus", "humaneval_instruct", "mbpp_instruct"}


# --------------------------------------------------------------------------------------------- model + adapter state
def install_hook(model):
    """Route every Qwen3MoeExperts.forward through the gated unmerged-LoRA hook. Returns the per-layer expert modules."""
    return S.install(model)


def apply_state(experts, lora, gate_path):
    """lora: per-layer factors (offline_lora_diag.adapter_to_layers) or None for the base model.
    gate_path: npz with phi [L, E] in [0, 1] (make_moe_lora_gate format) or None. Returns phi or None."""
    phi = None
    if gate_path:
        phi = load_gate(gate_path)
        want = (len(experts), experts[0].num_experts)
        if phi.shape != want:
            raise ValueError(f"gate {gate_path}: phi shape {phi.shape} != (layers, experts) {want}")
    S.set_state(experts, lora=lora, phi_l=None if lora is None else phi)
    D.set_proj(experts, D.load_sinkproj(gate_path) if (gate_path and lora is not None) else None)
    return phi


def make_lm(model, tok, batch_size, max_length=None):
    from lm_eval.models.huggingface import HFLM
    return HFLM(pretrained=model, tokenizer=tok, batch_size=batch_size, max_length=max_length)


def load_everything(a):
    """Real 30B path (GPU): model split as in offline_lora_diag, hook installed, adapter on each layer's device."""
    model, tok, _ = D.load_model(a.devices)
    experts = install_hook(model)
    lora, prov = None, None
    if not a.base:
        ad = D.load_adapter(a.run, a.step)
        lora = D.adapter_to_layers(ad, experts)
        files = sorted(glob.glob(f"{D.RUNS}/{a.run}/exports/adapter_snapshots/step_{a.step:05d}/rank_*.pt"))
        prov = {"snapshot_dir": os.path.dirname(files[0]), "summary": D.adapter_summary(ad),
                "files": {os.path.basename(f): sha256_file(f) for f in files}}
        del ad
    return model, tok, experts, lora, prov


# --------------------------------------------------------------------------------------------- CLI
def _fewshot_spec(s):
    """'5' (all tasks) or 'mmlu=5,hellaswag=10' (per task)."""
    if "=" not in s:
        return int(s)
    return {k.strip(): int(v) for k, v in (kv.split("=") for kv in s.split(","))}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default=None)
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--gate", default=None, help="npz with phi [L, E] multiplying each expert's LoRA delta")
    ap.add_argument("--gate_scope", default="all", choices=list(D.SCOPES),
                    help="tokens the gate acts on: all, pos0 (first token only), posgt0 (all but the first token)")
    ap.add_argument("--base", action="store_true", help="evaluate the base model (no adapter)")
    ap.add_argument("--tasks", default=",".join(DEFAULT_TASKS), type=lambda s: [t for t in s.split(",") if t])
    ap.add_argument("--num_fewshot", default=None, type=_fewshot_spec,
                    help=f"int for every task, or task=k,...; defaults {DEFAULT_FEWSHOT}, other tasks: task default")
    ap.add_argument("--limit", type=float, default=None, help="examples per (sub)task; <1 means a fraction")
    ap.add_argument("--batch_size", default="8", help="int or 'auto'")
    ap.add_argument("--max_length", type=int, default=None, help="HFLM context length (default: model config)")
    ap.add_argument("--devices", default="cuda:0,cuda:1", type=lambda s: s.split(","))
    ap.add_argument("--allow_code_eval", action="store_true",
                    help="required for humaneval/mbpp: executes model-generated code (confirm_run_unsafe_code)")
    ap.add_argument("--include_path", default=None, help="extra lm_eval task YAML directory")
    ap.add_argument("--seed", type=int, default=1234, help="numpy/torch/fewshot seed for lm_eval")
    ap.add_argument("--log_samples", action="store_true",
                    help="also write <out>.samples.jsonl with per-doc metrics (for paired per-question tests)")
    ap.add_argument("--out", default=None, help=f"default {OUT_DIR}/<run>_s<step>[_gate-<name>].json or base.json")
    a = ap.parse_args(argv)
    if a.base and (a.run or a.step is not None or a.gate):
        ap.error("--base takes no --run/--step/--gate")
    if not a.base and (a.run is None or a.step is None):
        ap.error("need --run and --step (or --base)")
    if a.gate_scope != "all" and not a.gate:
        ap.error("--gate_scope needs --gate")
    code = sorted(set(a.tasks) & CODE_TASKS)
    if code and not a.allow_code_eval:
        ap.error(f"{code} execute model-written code; pass --allow_code_eval to opt in")
    if a.limit is not None and a.limit >= 1:
        a.limit = int(a.limit)
    if a.out is None:
        name = "base" if a.base else f"{a.run}_s{a.step}" + (
            f"_gate-{os.path.splitext(os.path.basename(a.gate))[0]}" if a.gate else "") + (
            f"_scope-{a.gate_scope}" if a.gate_scope != "all" else "")
        a.out = f"{OUT_DIR}/{name}.json"
    return a


def fewshot_for(a):
    spec = a.num_fewshot
    if isinstance(spec, int):
        return {t: spec for t in a.tasks}
    spec = spec or {}
    return {t: spec.get(t, DEFAULT_FEWSHOT.get(t)) for t in a.tasks}


# --------------------------------------------------------------------------------------------- eval + report
def sha256_file(path, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def provenance(a, fewshot, phi, extra=None):
    import importlib.metadata as md
    gate = None
    if a.gate:
        gate = {"path": os.path.abspath(a.gate), "sha256": sha256_file(a.gate), "mean_phi": float(phi.mean()),
                "frac_zero": float((phi == 0).mean()), "shape": list(phi.shape),
                "proj": D.proj_summary(D.load_sinkproj(a.gate))}
    p = {"model": D.MODEL, "base": a.base, "run": a.run, "step": a.step, "gate": gate,
         "gate_scope": getattr(a, "gate_scope", "all"), "tasks": a.tasks,
         "num_fewshot": fewshot, "limit": a.limit, "batch_size": a.batch_size, "max_length": a.max_length,
         "seed": a.seed, "devices": a.devices, "allow_code_eval": a.allow_code_eval,
         "lm_eval_version": md.version("lm_eval"), "torch_version": torch.__version__,
         "transformers_version": md.version("transformers"), "python": platform.python_version(),
         "host": platform.node(), "argv": sys.argv, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    p.update(extra or {})
    return p


def run_task(lm, task, k, a, task_manager):
    import lm_eval
    t0 = time.time()
    r = lm_eval.simple_evaluate(model=lm, tasks=[task], num_fewshot=k, limit=a.limit, task_manager=task_manager,
                                log_samples=bool(getattr(a, "log_samples", False)), confirm_run_unsafe_code=a.allow_code_eval, random_seed=a.seed,
                                numpy_random_seed=a.seed, torch_random_seed=a.seed, fewshot_random_seed=a.seed)
    cfg = {n: {"num_fewshot": c.get("num_fewshot"), "dataset_path": c.get("dataset_path"),
               "dataset_name": c.get("dataset_name"), "output_type": c.get("output_type")}
           for n, c in r.get("configs", {}).items()}
    return {"results": {n: {m: v for m, v in d.items() if m != "alias"} for n, d in r["results"].items()},
            "groups": sorted(r.get("groups", {})), "n_samples": r.get("n-samples", {}), "configs": cfg,
            "versions": r.get("versions", {}), "seconds": round(time.time() - t0, 1),
            "samples": {n: [{"task": n, "doc_id": x["doc_id"],
                             **{m: float(v) for m, v in x.items() if m in ("acc", "acc_norm", "exact_match", "pass@1")}}
                            for x in rows] for n, rows in (r.get("samples") or {}).items()}}


def evaluate(a, model, tok, experts, lora, extra=None):
    """Apply adapter/gate state, run every task through HFLM, write the compact JSON to a.out and return it."""
    from lm_eval.tasks import TaskManager
    if a.allow_code_eval:
        os.environ["HF_ALLOW_CODE_EVAL"] = "1"
    if a.base:
        lora = None
    phi = apply_state(experts, lora, a.gate)
    D.install_scope(model, experts, getattr(a, "gate_scope", "all"))
    fewshot = fewshot_for(a)
    out = {"provenance": provenance(a, fewshot, phi, extra), "results": {}, "groups": {}, "n_samples": {},
           "configs": {}, "versions": {}, "seconds": {}}
    bs = int(a.batch_size) if str(a.batch_size).isdigit() else a.batch_size
    lm = make_lm(model, tok, bs, a.max_length)
    tm = TaskManager(include_path=a.include_path)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if getattr(a, "log_samples", False):
        open(a.out + ".samples.jsonl", "w").close()  # start fresh; tasks append below
    for t in a.tasks:
        print(f"[lmeval] {t} num_fewshot={fewshot[t]} limit={a.limit}", flush=True)
        r = run_task(lm, t, fewshot[t], a, tm)
        out["results"].update(r["results"]); out["n_samples"].update(r["n_samples"])
        out["configs"].update(r["configs"]); out["versions"].update(r["versions"])
        out["groups"][t] = r["groups"]; out["seconds"][t] = r["seconds"]
        if getattr(a, "log_samples", False):
            with open(a.out + ".samples.jsonl", "a") as f:
                for rows in r["samples"].values():
                    for x in rows:
                        f.write(json.dumps(x) + "\n")
        head = r["results"].get(t, {})
        print(f"[lmeval] {t}: " + ", ".join(f"{m}={v:.4f}" for m, v in head.items() if isinstance(v, float)) +
              f" ({r['seconds']}s)", flush=True)
        out = _jsonable(out)
        tmp = a.out + ".tmp"
        with open(tmp, "w") as f:  # rewrite after every task so a crash keeps the finished ones
            json.dump(out, f, indent=1)
        os.replace(tmp, a.out)
    print(f"[lmeval] wrote {a.out}", flush=True)
    return out


def main(argv=None):
    a = parse_args(argv)
    model, tok, experts, lora, aprov = load_everything(a)
    evaluate(a, model, tok, experts, lora, extra={"adapter": aprov})


if __name__ == "__main__":
    main()
