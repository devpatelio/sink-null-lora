#!/bin/bash
# One DAPO-math run: Qwen3-30B-A3B-Base, experts-only LoRA, Megatron + SkyRL. Runs inside the skyrl-lora container.
# Follows SkyRL's examples/train/megatron/run_megatron_dapo_qwen3_30b_a3b_lora.sh (the DAPO recipe), scaled to one node.
#
# Required env: ARM (shared | per_expert_norm | per_expert | shared_outer)  RANK  SEED  NGPUS (4 or 8)  RUN_NAME
# Optional env: STEPS (default 60)  LR (default 1e-4)  EXTRA  PROJECT
set -euo pipefail
source /home/dev_patel/lora_research/env.sh
# Optional: run against another SkyRL checkout/venv (e.g. the PR #1884 head) without touching the default.
[ -n "${VENV:-}" ] && export UV_PROJECT_ENVIRONMENT=$VENV
# Pinned scheduler: private local Ray instance on this job's CUDA_VISIBLE_DEVICES (no shared head).
if [ "${JOB_LOCAL_RAY:-}" = 1 ]; then export RAY_ADDRESS=local; fi
cd ${SKYRL_DIR:-/home/dev_patel/lora_research/SkyRL}

: "${ARM:?}" "${RANK:?}" "${SEED:?}" "${NGPUS:?}" "${RUN_NAME:?}"
STEPS=${STEPS:-60}
LR=${LR:-1e-4}          # single fixed LR for every arm (no sweep); stable for all three layouts at alpha=32 on OLMoE
ALPHA=${ALPHA:-32}      # fixed across arms
PROJECT=${PROJECT:-moe_lora_dapo_math}
EXTRA=${EXTRA:-}
# Regime knobs (defaults = the original 32-prompt runs; the SkyRL recipe uses 512 / 32 / 160).
TRAIN_BS=${TRAIN_BS:-32}
MINI_BS=${MINI_BS:-16}
WARMUP=${WARMUP:-5}
EPOCHS=${EPOCHS:-1}
EVAL_INTERVAL=${EVAL_INTERVAL:-10}
# Checkpointing (default off, as in the original runs). CKPT_INTERVAL=5 RESUME_MODE=latest makes a job stoppable/resumable.
CKPT_INTERVAL=${CKPT_INTERVAL:--1}
RESUME_MODE=${RESUME_MODE:-null}
MAX_CKPTS=${MAX_CKPTS:-1}

case "$ARM" in
  shared)          SHARE=true;  OUTER=false; NORM=false ;;
  per_expert_norm) SHARE=false; OUTER=false; NORM=true  ;;
  per_expert)      SHARE=false; OUTER=false; NORM=false ;;
  shared_outer)    SHARE=true;  OUTER=true;  NORM=false ;;
  *) echo "unknown ARM=$ARM"; exit 1 ;;
esac

MODEL_PATH=$(ls -d $HF_HOME/hub/models--Qwen--Qwen3-30B-A3B-Base/snapshots/*)
D=$LORA_ROOT/data/dapo
OUT=$LORA_ROOT/runs/$RUN_NAME
mkdir -p $OUT
export WANDB_DIR=$OUT WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-dapo} WANDB_MODE=${WANDB_MODE:-online} WANDB_ENTITY=${WANDB_ENTITY:-devpatelio}
export SKYRL_VLLM_START_PORT=${SKYRL_VLLM_START_PORT:-21000}

# Data / env overrides (2026-12-02 Stage C: code RL from a math checkpoint). Defaults = the DAPO-math runs.
TRAIN_DATA=${TRAIN_DATA:-"['$D/dapo-train.parquet']"}
VAL_DATA=${VAL_DATA:-"['$D/dapo-heldout500.parquet','$D/aime-2024-eval.parquet']"}
ENV_CLASS=${ENV_CLASS:-aime}
EVAL_N=${EVAL_N:-4}

MAX_PROMPT=2048
MAX_RESP=4096             # recipe: 8192; halved to keep runs to a few hours
OVERLONG_BUF=1024         # recipe: 4096 (scaled with MAX_RESP)

exec uv run --no-sync --extra megatron -m examples.train.algorithms.dapo.main_dapo \
  data.train_data="$TRAIN_DATA" \
  data.val_data="$VAL_DATA" \
  environment.env_class=$ENV_CLASS \
  trainer.seed=$SEED \
  trainer.strategy=megatron \
  trainer.policy.model.path="$MODEL_PATH" \
  trainer.placement.colocate_all=true \
  trainer.placement.policy_num_nodes=1 \
  trainer.placement.policy_num_gpus_per_node=$NGPUS \
  trainer.placement.ref_num_gpus_per_node=$NGPUS \
  trainer.policy.megatron_config.tensor_model_parallel_size=1 \
  trainer.policy.megatron_config.pipeline_model_parallel_size=1 \
  trainer.policy.megatron_config.context_parallel_size=1 \
  trainer.policy.megatron_config.expert_model_parallel_size=$NGPUS \
  trainer.policy.megatron_config.expert_tensor_parallel_size=1 \
  trainer.policy.megatron_config.lora_config.lora_type=lora \
  trainer.policy.megatron_config.lora_config.merge_lora=true \
  trainer.policy.megatron_config.lora_config.experts_shared_outer_loras=$OUTER \
  trainer.policy.megatron_config.lora_config.normalize_moe_lora=$NORM \
  trainer.policy.model.lora.share_expert_adapters=$SHARE \
  trainer.policy.model.lora.rank=$RANK \
  trainer.policy.model.lora.alpha=$ALPHA \
  trainer.policy.model.lora.dropout=0.0 \
  trainer.policy.model.lora.init_method=kaiming \
  trainer.policy.model.lora.target_modules='[linear_fc1,linear_fc2]' \
  trainer.algorithm.advantage_estimator=grpo \
  trainer.algorithm.grpo_norm_by_std=true \
  trainer.algorithm.policy_loss_type=dual_clip \
  trainer.algorithm.eps_clip_low=0.2 \
  trainer.algorithm.eps_clip_high=0.28 \
  trainer.algorithm.clip_ratio_c=10.0 \
  trainer.algorithm.loss_reduction=token_mean \
  trainer.algorithm.use_kl_loss=false \
  trainer.algorithm.overlong_buffer_len=$OVERLONG_BUF \
  trainer.algorithm.overlong_buffer_penalty_factor=1.0 \
  trainer.algorithm.off_policy_correction.tis_ratio_type=token \
  trainer.algorithm.off_policy_correction.token_tis_ratio_clip_high=2.0 \
  generator.apply_overlong_filtering=true \
  trainer.policy.optimizer_config.lr=$LR \
  trainer.policy.optimizer_config.num_warmup_steps=$WARMUP \
  trainer.policy.optimizer_config.weight_decay=0.1 \
  trainer.policy.optimizer_config.max_grad_norm=1.0 \
  trainer.epochs=$EPOCHS \
  trainer.max_training_steps=$STEPS \
  trainer.update_epochs_per_batch=1 \
  trainer.train_batch_size=$TRAIN_BS \
  trainer.policy_mini_batch_size=$MINI_BS \
  trainer.micro_forward_batch_size_per_gpu=4 \
  trainer.micro_train_batch_size_per_gpu=4 \
  trainer.max_prompt_length=$MAX_PROMPT \
  trainer.remove_microbatch_padding=true \
  trainer.flash_attn=true \
  generator.n_samples_per_prompt=16 \
  generator.sampling_params.max_generate_length=$MAX_RESP \
  generator.sampling_params.temperature=1.0 \
  generator.sampling_params.top_p=1.0 \
  generator.eval_n_samples_per_prompt=$EVAL_N \
  generator.eval_sampling_params.temperature=1.0 \
  generator.eval_sampling_params.top_p=0.7 \
  generator.eval_sampling_params.max_generate_length=$MAX_RESP \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.inference_engine.num_engines=1 \
  generator.inference_engine.tensor_parallel_size=$NGPUS \
  generator.inference_engine.gpu_memory_utilization=0.7 \
  generator.inference_engine.enforce_eager=false \
  generator.inference_engine.engine_init_kwargs.compilation_config.pass_config.fuse_allreduce_rms=false \
  generator.batched=true \
  trainer.eval_before_train=true \
  trainer.eval_interval=$EVAL_INTERVAL \
  trainer.eval_batch_size=1024 \
  trainer.ckpt_interval=$CKPT_INTERVAL \
  trainer.max_ckpts_to_keep=$MAX_CKPTS \
  trainer.hf_save_interval=-1 \
  trainer.export_path=$OUT/exports \
  trainer.ckpt_path=$OUT/ckpt \
  trainer.resume_mode=$RESUME_MODE \
  trainer.logger=wandb \
  trainer.project_name=$PROJECT \
  trainer.run_name=$RUN_NAME \
  $EXTRA
