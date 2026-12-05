"""Stage C data: math -> code sequential RL (2026-12-02, docs/OVERNIGHT_2026-12-02.md).

Writes $LORA_ROOT/data/stagec/:
  lcb_train.json     LiveCodeBench train (599 problems), env_class=lcb, tests capped (see below)
  val_math_code.json DAPO held-out 500 (env_class=aime) + LiveCodeBench test (279, env_class=lcb), one uniform schema,
                     so a single code-RL run evaluates math retention and code learning on the same checkpoints.

The tests are capped because the raw LCB files embed every test case (up to hundreds of MB per problem, 9 GB in total).
These extras ride along with each of the 16 samples per prompt through Ray. Keep tests in their original order until the
cap is reached: at most MAX_TESTS tests and MAX_GT_BYTES of serialized ground truth, and always at least one test. This
applies to train reward and eval alike, so it changes difficulty slightly: fewer hidden tests means a looser pass check.
"""
import json, os

LORA_ROOT = os.environ.get("LORA_ROOT", "/mnt/work/dev_patel/lora_research")
SRC = f"{LORA_ROOT}/data/lcb"
DST = f"{LORA_ROOT}/data/stagec"
MAX_TESTS = 20
MAX_GT_BYTES = 1_000_000


def cap_tests(gt_json: str):
    tests = json.loads(gt_json)
    kept, size = [], 0
    for t in tests:
        s = len(json.dumps(t))
        if kept and (len(kept) >= MAX_TESTS or size + s > MAX_GT_BYTES):
            break
        kept.append(t)
        size += s
    return json.dumps(kept), len(tests), len(kept)


def code_rows(path, split):
    rows, stats = [], []
    for r in json.load(open(path)):
        gt, n_all, n_kept = cap_tests(r["reward_spec"]["ground_truth"])
        stats.append((n_all, n_kept))
        rows.append({"data_source": "livecodebench", "prompt": r["prompt"], "env_class": "lcb",
                     "reward_spec": {"method": r["reward_spec"]["method"], "ground_truth": gt},
                     "reward_model": None, "extra_info": {"split": split, "index": str(r["extra_info"]["index"])}})
    return rows, stats


def math_rows():
    import pyarrow.parquet as pq
    out = []
    for r in pq.read_table(f"{LORA_ROOT}/data/dapo/dapo-heldout500.parquet").to_pylist():
        out.append({"data_source": r["data_source"], "prompt": r["prompt"], "env_class": "aime", "reward_spec": None,
                    "reward_model": r["reward_model"], "extra_info": {"split": "heldout", "index": str(r["extra_info"]["index"])}})
    return out


def main():
    os.makedirs(DST, exist_ok=True)
    tr, st_tr = code_rows(f"{SRC}/deepcoder_train.json", "train")
    te, st_te = code_rows(f"{SRC}/test_livecodebench.json", "test")
    json.dump(tr, open(f"{DST}/lcb_train.json", "w"))
    json.dump(math_rows() + te, open(f"{DST}/val_math_code.json", "w"))
    for name, st in (("train", st_tr), ("test", st_te)):
        capped = sum(1 for a, k in st if k < a)
        print(f"{name}: {len(st)} problems, {capped} capped, mean tests {sum(a for a, _ in st) / len(st):.1f} -> "
              f"{sum(k for _, k in st) / len(st):.1f}")
    for f in ("lcb_train.json", "val_math_code.json"):
        print(f, f"{os.path.getsize(f'{DST}/{f}') / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
