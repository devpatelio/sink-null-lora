#!/bin/bash
# Start (or restart) the shared 8-GPU Ray head inside the skyrl-lora container.
source /home/dev_patel/lora_research/env.sh
# Optional: start the head from another checkout/venv (Ray workers use the head's Python).
[ -n "${VENV:-}" ] && export UV_PROJECT_ENVIRONMENT=$VENV
cd ${SKYRL_DIR:-/home/dev_patel/lora_research/SkyRL}
uv run --no-sync --extra megatron ray stop --force >/dev/null 2>&1
unset RAY_ADDRESS
uv run --no-sync --extra megatron ray start --head --port=$RAY_PORT --num-gpus=8 \
  --dashboard-host=127.0.0.1 --dashboard-port=8290 --temp-dir=$RAY_TMPDIR --disable-usage-stats
