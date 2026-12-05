# Route-Gated Shared MoE LoRA Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a shared expert LoRA whose update is scaled per expert by a fixed gate φ, written
ΔW_e = φ_e·(α/r)·B·A. The trainer forward and the merged weights synced to vLLM must apply the same gate.
Then run the Gate-1 online pilot.

**Architecture:**
- Patch module `patch_moe_lora_gate.py`, enabled by the env var `SKYRL_MOE_LORA_GATE=<npz>`, following the
  existing `patch_record_expert_lora_splits.py` pattern. It does two things.
- **Trainer side:** wrap Bridge `ParallelLinearAdapter.forward`. For grouped-expert adapters, the output is
  multiplied per token by φ of that token's expert. Tokens arrive sorted by local expert, so the per-token
  scale is `repeat_interleave(φ_local, m_splits)`.
- **Export side:** wrap `MegatronPeftBridge._select_expert_adapter_weight`. Every merge path calls it per
  expert, and the wrap scales the B (linear_out) slice by φ_e. A context, set by wrapping the two merge
  methods, carries the layer index and identifies which tensor is B.
- The gate npz is built offline from existing route_stats.

**Tech Stack:**
- SkyRL with Megatron-Bridge (installed venv `/mnt/work/dev_patel/lora_research/venv/skyrl-megatron`).
- vLLM, PyTorch, numpy, pytest.

**Spec:** `docs/superpowers/specs/2026-12-02-load-grouped-moe-lora-design.md` (v2, approved 2026-12-02).

## Global Constraints

**Environment**
- Run everything after `source /home/dev_patel/lora_research/env.sh`.
- SkyRL commands run from `/home/dev_patel/lora_research/SkyRL` with `uv run --no-sync --extra megatron ...`.
- Do not modify the installed Megatron-Bridge files. Change behavior only through SkyRL runtime patches.

**Model and parallelism**
- Qwen3-30B-A3B-Base: 48 MoE layers, 128 experts, PP=1, TP=1, ETP=1, EP=4.
- The gate array has shape `[48, 128]` (layer, global expert id), float32, values in [0, 1].

**Run settings**
- Recipe: `scripts/run_dapo_arm.sh`, arm `shared`, rank 48, lr 1e-4, 30 steps, 4 GPUs per run.
- Logging: `SKYRL_ADAPTER_SNAPSHOT_INTERVAL=5`, ckpt_interval 5, eval_interval 10,
  `generator.inference_engine.enable_return_routed_experts=true`.
- α: α/√r = 13 gives α = 90; α/√r = 18 gives α = 125.

**Gate source and rules**
- Gate source: route_stats of `e4_shared_r48_a90_s42`, steps 1–5.
- Gate rules: `top64_mask` and `min(u,1)`. Both are computed by `offline_lora_diag.damp_variants`, so the
  offline probes and the online runs use identical φ.

**Git and GPUs**
- Do not commit. The user has not asked, and `SkyRL` already carries unrelated uncommitted lora_research edits.
- All 8 GPUs are free. The container `folio-assignment4-figure-test` was stopped at the user's request; do
  not restart it. Never run `ray stop`. Kill the scheduler before its jobs.

## Review Focus

- **Gate set on an adapter it can't apply to.** If the gate is set on a per-expert or shared-outer run, the
  run must refuse to start. It must not silently train ungated, because the patch only touches
  `ParallelLinearAdapter`. Task 3 test.
- **Experts that receive no tokens.** An expert with zero tokens in a microbatch (split = 0) must not break
  the scale vector. A token count that does not match `sum(splits)` must raise. Task 2 test.
- **Non-expert adapters.** Adapters on attention, dense MLP, or `shared_experts` must be untouched even when
  the gate is on. Task 2 test.
- **Gradient flow.** With φ ≡ 1, outputs and gradients must equal the ungated adapter bit-for-bit. With
  φ_e = 0, expert e gets no output and contributes no gradient. Task 2 test.
- **Export coverage.** The export must scale only B (not A, which would give φ²). It must cover every
  expert slice in every sync. Task 2 unit test, and the Task 4 smoke counter.

---

### Task 1: Gate files and offline gated evaluation

**Files:**
- Create: `/home/dev_patel/lora_research/scripts/make_moe_lora_gate.py`
- Modify: `/home/dev_patel/lora_research/scripts/offline_lora_diag.py`. Add a `--gate` option to the `kl`
  and `verify` subcommands (argparse in `main()` at about line 674; command bodies `cmd_kl` at about line 335
  and `cmd_verify` at about line 244).
- Test: `/home/dev_patel/lora_research/scripts/test_make_moe_lora_gate.py`

**Interfaces:**
- Produces:
  - `build_gate(share: np.ndarray, rule: str) -> np.ndarray`. Returns `[L, E]` float32. `rule` must be a
    key of `offline_lora_diag.damp_variants(share)`; any other rule raises `ValueError`.
  - `load_gate(path: str) -> np.ndarray`. Reads `np.load(path)["phi"]` and checks it is 2-D with values in
    [0, 1].
  - CLI: `python make_moe_lora_gate.py --run RUN --steps 1-5 --rule top64_mask --out PATH`. It writes an
    npz with keys `phi`, `rule`, `source_run`, `steps`.
  - In `offline_lora_diag.py`: `--gate PATH`. When given, the command calls
    `set_phi(experts, load_gate(PATH))` after `set_lora`. This applies only to adapted forwards; the base
    forward stays ungated.

- [ ] **Step 1: Write the failing tests**

```python
def test_top64_exactly_64_per_layer():
    share = rng.dirichlet(np.ones(128), size=48)
    phi = build_gate(share, "top64_mask")
    assert phi.shape == (48, 128) and phi.dtype == np.float32
    assert (phi.sum(1) == 64).all() and set(np.unique(phi)) <= {0.0, 1.0}
    assert all(phi[l, np.argmax(share[l])] == 1 for l in range(48))

def test_minu_bounds_and_identity_on_uniform():
    assert np.allclose(build_gate(np.full((2, 128), 1 / 128), "min(u,1)"), 1.0)
    phi = build_gate(rng.dirichlet(np.ones(128), size=48), "min(u,1)")
    assert phi.min() >= 0 and phi.max() <= 1

def test_unknown_rule_raises():
    with pytest.raises(ValueError): build_gate(np.full((1, 128), 1 / 128), "top65_mask")

def test_roundtrip_and_load_gate_validates(tmp_path):
    # write via the CLI main() on the real run e4_shared_r48_a90_s42 steps 1-5; load_gate returns (48, 128);
    # a file with phi=1.5 raises ValueError
```

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `cd /home/dev_patel/lora_research/scripts && uv run --project ../SkyRL --no-sync --extra megatron pytest -q test_make_moe_lora_gate.py`

Expected: FAIL (ImportError: make_moe_lora_gate).

- [ ] **Step 3: Implement `build_gate`, `load_gate` and the CLI**

`--steps 1-5` parses to `range(1, 6)`. `share` comes from `offline_lora_diag.train_load(run, steps)`.

- [ ] **Step 4: Add `--gate` to the offline `kl` and `verify` subcommands**

`load_gate` is imported from `make_moe_lora_gate`. Re-run `python test_offline_lora_diag.py` and confirm it
still ends with `ALL OK`.

- [ ] **Step 5: Run the tests and confirm they pass, then build the two pilot gates**

Run the pytest command again. Expected: 4 passed.

Then build the gates:

```bash
python make_moe_lora_gate.py --run e4_shared_r48_a90_s42 --steps 1-5 --rule top64_mask --out /home/dev_patel/lora_research/results/gates/top64_e4shared_s42_st1-5.npz
python make_moe_lora_gate.py --run e4_shared_r48_a90_s42 --steps 1-5 --rule 'min(u,1)' --out /home/dev_patel/lora_research/results/gates/minu_e4shared_s42_st1-5.npz
```

Expected: both files exist.
- top64: `phi.sum() == 48*64`.
- minu: mean φ is about 0.66, matching `mean_phi=0.6623` in `damp_shared_r48_a90.log`.

---

### Task 2: Gate patch, trainer forward and export merge

**Files:**
- Create: `SkyRL/skyrl/backends/skyrl_train/patches/megatron/patch_moe_lora_gate.py`
- Test: `SkyRL/tests/backends/skyrl_train/distributed/test_moe_lora_gate.py`. Mark it `pytestmark = pytest.mark.megatron`
  and skip if megatron is missing, as in `test_packed_per_expert_patch.py`.

**Interfaces:**
- Produces:
  - `ENV_VAR = "SKYRL_MOE_LORA_GATE"`.
  - `parse_expert_linear(name: str) -> Optional[tuple[int, str]]`.
    - Matches `layers.<L>.mlp.experts.linear_fc1|linear_fc2`, with optional prefixes such as `module.`, and
      returns `(L, "linear_fc1")`.
    - Returns `None` for `shared_experts`, attention, or dense MLP.
  - `token_scale(phi_layer: torch.Tensor, ep_rank: int, splits: list[int], numel: int) -> torch.Tensor`.
    - `phi_layer` has shape `[E]`.
    - Let `n = len(splits)`. The result is `repeat_interleave(phi_layer[ep_rank*n:(ep_rank+1)*n], splits)`.
    - Raises `ValueError` if `sum(splits) != numel`.
  - `wrap_adapter_forward(adapter_cls, phi: torch.Tensor, ep_rank_fn: Callable[[], int]) -> None`.
    - `phi` has shape `[L, E]`.
    - It is idempotent and wraps `adapter_cls.forward`.
    - When `self.is_expert` is true and `parse_expert_linear(self.base_linear_name)` matches, splits come
      from `kwargs["m_splits"]`, then `kwargs["tokens_per_expert"]`, then `args[0]`, accepting a tensor or
      a list.
    - The adapter output is multiplied by `token_scale(...)[:, None]` cast to the output dtype and device.
    - The wrapper counts gated calls in `adapter_cls._moe_lora_gate_calls`.
  - `wrap_export_merge(bridge_cls, phi: torch.Tensor) -> None`.
    - It is idempotent.
    - It wraps `_merge_lora_adapter_weights` and `_merge_grouped_export_adapter_weights` to set a
      module-level context `(layer, id(adapter_weights[0].linear_out_weight.weight))`. The layer comes from
      `adapter_weights[0].global_base_prefix` via `parse_expert_linear`; the context is `None` if that does
      not match. The context is reset in `finally`.
    - It wraps `_select_expert_adapter_weight`. When the context is set and
      `id(weight) == ctx.out_id`, the result is multiplied by `phi[layer, expert_idx]`.
      **Out of place** (`res * phi_e`, never `res.mul_`): with ep_size 1 the selected slice is the live B
      parameter (`peft_bridge.py:579`).
    - It counts `_moe_lora_gate_export_slices` and `_moe_lora_gate_export_zeroed`.
  - `validate_moe_lora_gate(gate_path: Optional[str], share_expert_adapters: bool, experts_shared_outer_loras: bool) -> None`.
    - Raises `ValueError` when a gate is set unless `share_expert_adapters` is true and
      `experts_shared_outer_loras` is false.
  - `patch_moe_lora_gate() -> bool`.
    - Reads the env var and loads φ with `np.load(path)["phi"]`, checking shape `[48, 128]` and range [0, 1].
    - Calls both wrappers on `megatron.bridge.peft.utils.ParallelLinearAdapter` and
      `megatron.bridge.models.conversion.peft_bridge.MegatronPeftBridge`, with
      `ep_rank_fn = parallel_state.get_expert_model_parallel_rank`.
    - Logs `[moe_lora_gate] enabled: <path> mean_phi=<x>` and returns True.
    - Returns False when the env var is unset.

- [ ] **Step 1: Write the failing tests**

```python
def test_parse_expert_linear():
    assert parse_expert_linear("module.decoder.layers.3.mlp.experts.linear_fc1") == (3, "linear_fc1")
    assert parse_expert_linear("decoder.layers.47.mlp.experts.linear_fc2") == (47, "linear_fc2")
    for n in ("decoder.layers.3.mlp.shared_experts.linear_fc1", "decoder.layers.3.self_attention.linear_qkv",
              "decoder.layers.3.mlp.linear_fc1"):
        assert parse_expert_linear(n) is None

def test_token_scale_ep_offset_and_empty_expert():
    phi = torch.arange(8.) / 7
    s = token_scale(phi, ep_rank=1, splits=[2, 0, 1, 3], numel=6)
    assert torch.allclose(s, torch.tensor([4, 4, 6, 7, 7, 7.]) / 7)
    with pytest.raises(ValueError): token_scale(phi, 1, [2, 0, 1, 3], numel=5)

class Stub(torch.nn.Module):  # is_expert, base_linear_name, forward(x, *args) -> x @ W
    ...

def test_forward_gated_matches_reference_and_grads():
    # L=2, E=8, ep_rank=1 (local experts 4..7), splits=[2,0,1,3]; phi[0] = arange(8)/7
    # gated(x, splits) == (x @ W) * token_scale(...)[:, None]; W.grad equals the reference autograd grad
def test_forward_phi_ones_is_identity_and_zero_expert_no_grad():
    # phi=ones: output and W.grad bit-identical to the unwrapped stub.
    # phi[0, 5]=0, splits put rows 2..2 on expert 5: those output rows are 0 and x.grad rows are 0
def test_forward_untouched_for_non_expert_and_shared_experts():
    # is_expert=False, or base_linear_name "...mlp.shared_experts.linear_fc1": output == unwrapped
def test_export_merge_scales_only_B():
    # parametrize ep_size in (1, 4): monkeypatch parallel_state.get_expert_model_parallel_world_size;
    # for 4, pass gathered lists via a stubbed _gather_expert_adapter_weight (num_moe_experts=8, 2 per rank)
    # after the merge, assert the B parameter tensor is unchanged (no in-place scaling)
    # MegatronPeftBridge._merge_grouped_export_adapter_weights(object.__new__(MegatronPeftBridge), task, {"w": base},
    #     [aw], num_moe_experts=8)
    # task.global_param_name containing "experts.<e>" for e in (2: phi=1, 5: phi=0, 6: phi=0.5),
    # aw.global_base_prefix="decoder.layers.0.mlp.experts.linear_fc1", 2-D shared A [r,in], B [out,r], alpha=4, dim=2
    # expect base + phi_e * (alpha/dim) * B @ A (fp32 tolerance 1e-5); phi=0 gives base exactly
    # and export counters advanced by 1 slice each, zeroed by 1 for e=5
def test_validate_and_idempotent():
    # validate raises for (path, False, False) and (path, True, True); passes for (None, *) and (path, True, False)
    # calling both wrap_* twice leaves forward / _select_expert_adapter_weight the same object
```

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `cd /home/dev_patel/lora_research/SkyRL && uv run --no-sync --extra megatron pytest -q tests/backends/skyrl_train/distributed/test_moe_lora_gate.py`

Expected: FAIL (ModuleNotFoundError: patch_moe_lora_gate).

- [ ] **Step 3: Implement `patch_moe_lora_gate.py` to the interfaces above**

- Hold φ as a CPU float32 tensor. Move the per-layer row to the output device lazily and cache it per device.
- Implement the export context with `contextvars.ContextVar`.

- [ ] **Step 4: Run the tests and confirm they pass**

Same command. Expected: 7 passed.

---

### Task 3: Wire the patch into the worker and the config check

**Files:**
- Modify: `SkyRL/skyrl/backends/skyrl_train/workers/megatron/megatron_worker.py:848-853`. Right after
  `patch_record_expert_lora_splits()`, call `patch_moe_lora_gate()` with the comment
  `# lora_research: route-gated shared expert LoRA (SKYRL_MOE_LORA_GATE)`.
- Modify: `SkyRL/skyrl/train/utils/utils.py:1295-1296`. Forward `SKYRL_MOE_LORA_GATE` into Ray `env_vars`,
  the same way `SKYRL_RECORD_EXPERT_SPLITS` is forwarded.
- Modify: `SkyRL/skyrl/train/utils/utils.py`, near line 763, where the LoRA config checks are. Call
  `validate_moe_lora_gate(os.environ.get("SKYRL_MOE_LORA_GATE"), cfg.trainer.policy.model.lora.share_expert_adapters, megatron_lora_cfg.experts_shared_outer_loras)`.
- Test: extend `tests/backends/skyrl_train/distributed/test_moe_lora_gate.py`.

**Interfaces:**
- Consumes `patch_moe_lora_gate()` and `validate_moe_lora_gate(...)` from Task 2.

- [ ] **Step 1: Write the failing test**

```python
def test_ray_env_forwards_gate(monkeypatch):
    monkeypatch.setenv("SKYRL_MOE_LORA_GATE", "/x.npz")
    # call the utils.py function that builds env_vars (the one containing line 1293); assert
    # env_vars["SKYRL_MOE_LORA_GATE"] == "/x.npz"
```

- [ ] **Step 2: Run it and confirm it fails.** Same pytest command with `-k ray_env`. Expected: KeyError or
  AssertionError.

- [ ] **Step 3: Make the three edits above.**

- [ ] **Step 4: Run the whole test file plus the existing MoE LoRA tests.**

Run: `uv run --no-sync --extra megatron pytest -q tests/backends/skyrl_train/distributed/test_moe_lora_gate.py tests/backends/skyrl_train/distributed/test_moe_lora_conversion.py tests/backends/skyrl_train/distributed/test_moe_config.py`

Expected: all pass.

---

### Task 4: GPU smoke test, end to end

**Files:**
- Create: `/home/dev_patel/lora_research/scripts/experiments_gate_smoke.json`. It holds one job,
  `gate_smoke_top64_r48_a90`, copied from `cliff_shared_r1_a13_s42` in
  `experiments_shared_cliff.json` with these changes:
  - rank 48, alpha 90, steps 5, eval_interval 5;
  - `env` adds `"SKYRL_MOE_LORA_GATE": "/home/dev_patel/lora_research/results/gates/top64_e4shared_s42_st1-5.npz"`;
  - keep `SKYRL_ADAPTER_SNAPSHOT_INTERVAL=5`.

- [ ] **Step 1: Launch it**

Run: `ALLOWED_GPUS=0,1,2,3 uv run --no-sync python scripts/scheduler_pinned.py scripts/experiments_gate_smoke.json`,
in the background, as earlier queues were.

Expected: `runs/scheduler.log` shows `START gate_smoke_top64_r48_a90`, then `DONE`.

- [ ] **Step 2: Check that the gate fired on both sides**

Grep `runs/gate_smoke_top64_r48_a90.log`.
- Expected `[moe_lora_gate] enabled: ... mean_phi=0.5000`.
- The trainer gated-call counter is above 0.
- On every weight sync, the export counters report `zeroed/slices` between 0.49 and 0.51, i.e. half of the
  experts.
- If any of these fails, stop and debug (superpowers:systematic-debugging) before Task 5.

- [ ] **Step 3: Check that the trainer and vLLM agree**

Over steps 2–5, `policy/rollout_train_logprobs_abs_diff_mean` must be at most 1.5× its value in
`e4_shared_r48_a90_s42` at the same steps. If the export were ungated, the cold experts would differ
between the two engines and this gap would grow with the adapter.

- [ ] **Step 4: Check the offline evaluation**

Run `offline_lora_diag.py kl --gate <top64 npz>` on `gate_smoke_top64_r48_a90:5`, on 2 GPUs.

Expected: wiki KL is no larger than the ungated `e4_shared_r48_a90_s42:5` value, which you compute the same
way without `--gate`.

---

### Task 5: Gate-1 online pilot (spec §6, Gate 1)

**Files:**
- Create: `/home/dev_patel/lora_research/scripts/experiments_gate_pilot.json`. It holds 4 jobs, each 30
  steps, each with the Global Constraints settings and snapshot interval 5. The `rank 48, α90 s7` job is
  the seed-noise control for U-90; there are two 4-GPU lanes, so it costs no extra time.

  | name | alpha | seed | SKYRL_MOE_LORA_GATE |
  |---|---|---|---|
  | `gate_top64_r48_a90_s42` | 90 | 42 | top64 npz |
  | `gate_top64_r48_a125_s42` | 125 | 42 | top64 npz |
  | `gate_minu_r48_a90_s42` | 90 | 42 | minu npz |
  | `e4_shared_r48_a90_s7` | 90 | 7 | (none) |

- Create: `/home/dev_patel/lora_research/scripts/run_gate_pilot_eval.sh`. It waits for the scheduler to
  finish, then on GPUs 0–3, for each gated run at step 30:
  - `offline_lora_diag.py kl --gate <its npz>`;
  - `verify --gate <its npz> --n_gen 0` (teacher-forced NLL sanity check only; dev mean@4 from training is the math metric).

  For `e4_shared_r48_a90_s7:30`, it runs `kl` and `verify --n_gen 0` without a gate.

- Modify: `/home/dev_patel/lora_research/RESULTS.md`. Add a section "Gate-1 online pilot (2026-12-0x)".

- [ ] **Step 1: Launch the pilot and the chained eval**

```bash
uv run --no-sync python scripts/scheduler_pinned.py scripts/experiments_gate_pilot.json
```

Run it in the background on 8 GPUs (2 lanes), with `run_gate_pilot_eval.sh` chained after it.

Expected: the first two jobs start about 90 s apart (STAGGER_S).

- [ ] **Step 2: Tabulate results**

Columns: run, dev mean@4 at step 30 (from eval_curves / train_metrics), wiki KL, code KL, greedy accuracy
(64 prompts).

Comparison rows, at step 30:
- U-90: `e4_shared_r48_a90_s42` and the new s7;
- U-32: `e4_shared_r48_a32_s42/s7`;
- P: `e2_perexp_r48n_a32_s42`.

- [ ] **Step 3: Apply the pre-registered Gate-1 rules verbatim (spec §6)**

| verdict | condition |
|---|---|
| **Kill** | The best gated run has dev math ≤ 41.9 % and wiki KL ≥ 0.010. |
| **Kill** | All gated runs have math < 38 % (the α125 stress point alone overshooting does not kill). |
| **Kill** | Rollout/train logprob gap > 2× ungated. |
| **Advance** | Otherwise. The winner is the gated run with the best dev mean@4 among those with wiki KL ≤ 0.013. |

Write the verdict, the table, and the U-90 seed spread into RESULTS.md. Label it a single-seed pilot that
can only kill. Report to the user; Gate 2 needs their go-ahead.

---

## Self-review notes

**Spec coverage:**
- §4 arms and φ: Tasks 1 and 5.
- §5 trainer, export, tests and offline evaluation: Tasks 1–4.
- §6 Gate 1: Task 5.

**Deliberate deviations from the spec:**
- The spec's `moe_lora_gate: {path}` config becomes the env var `SKYRL_MOE_LORA_GATE`. This matches the
  existing lora_research patches and needs no config schema change.
- The export hook replaces the spec's `_convert_moe_experts_lora_to_vllm` edit. Runs use
  `merge_lora=true` over NCCL, which merges inside Bridge, so that function is never on the path.
- The step-1 gate for main runs is a Gate-2 item. The pilot uses the steps 1–5 map, as the spec states.

**Amendments 2026-12-02 (review):** Kill rule uses all gated runs; no greedy generation in pilot eval;
export scaling out of place with an ep_size=4 test; Task 4's gated-call counter also confirms the TE op-fuser
path (`lora.py` enable_op_fuser) is not bypassing `ParallelLinearAdapter.forward`.

**Not in this plan:** Gate 2 runs, MMLU/MBPP harness, and padded per-expert timing. They wait for a Gate-1
Advance and the user's go-ahead.
