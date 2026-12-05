# Source before any command in this project. Keeps all heavy artifacts off the (98% full) root disk.
# Core dumps land in the cwd (the SkyRL worktree), which Ray then tries to upload as the job working_dir.
ulimit -c 0
export LORA_ROOT=/mnt/work/dev_patel/lora_research
export UV_CACHE_DIR=$LORA_ROOT/uv-cache
export UV_PROJECT_ENVIRONMENT=$LORA_ROOT/venv/skyrl-megatron
export UV_LINK_MODE=hardlink
export HF_HOME=$LORA_ROOT/hf
export TRITON_CACHE_DIR=$LORA_ROOT/triton-cache
export TORCHINDUCTOR_CACHE_DIR=$LORA_ROOT/inductor-cache
export TMPDIR=$LORA_ROOT/tmp
# Ray unix-socket paths must stay < 107 chars: use a short symlink into /mnt/work.
mkdir -p $TMPDIR $LORA_ROOT/ray-tmp
[ -e /tmp/r ] || ln -s $LORA_ROOT/ray-tmp /tmp/r
export RAY_TMPDIR=/tmp/r
# One shared Ray cluster (started by scripts/ray_up.sh); every training job attaches to it.
export RAY_PORT=6390
export RAY_ADDRESS=127.0.0.1:$RAY_PORT
# Runs INSIDE the skyrl-lora container (host glibc 2.31 is too old for vLLM 0.33 / torch 2.14 wheels).
# cu13 torch on the host's 550 driver needs the CUDA forward-compat libcuda (580), mounted read-only.
export LD_LIBRARY_PATH=/usr/local/cuda-compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# CUDA toolkit from the venv's nvidia-cu13 wheels (vLLM JIT-compiles kernels for Qwen3-MoE at TP>1).
export CUDA_HOME=$LORA_ROOT/cuda13
export PATH=$CUDA_HOME/bin:$PATH
# vLLM 0.33 routes TP all-reduce through FlashInfer, whose JIT build fails against the pip nvcc 13.4
# (bundled CCCL header mismatch). Fall back to vLLM's prebuilt custom all-reduce.
export VLLM_ALLREDUCE_USE_FLASHINFER=0
export HOME=$LORA_ROOT/home
mkdir -p $HOME
[ -f /home/dev_patel/lora_research/.wandb_key ] && export WANDB_API_KEY=$(cat /home/dev_patel/lora_research/.wandb_key)
