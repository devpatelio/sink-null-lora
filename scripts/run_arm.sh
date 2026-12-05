#!/bin/bash
# One GRPO + Megatron MoE-LoRA run on GSM8K. Runs inside the skyrl-lora container.
#
# Required env:  MODEL (olmoe | qwen3_30b)  ARM (shared | per_expert_norm | shared_outer)
#                RANK  LR  SEED  NGPUS  RUN_NAME
# Optional env:  STEPS (default 100)  EXTRA (extra hydra overrides)  PROJECT
#
# Everything that is NOT the variable under study is fixed here so arms are comparable:
# same data order (seed), same alpha, same optimizer, same rollout/eval settings.
set -euo pipefail
source /home/dev_patel/lora_research/env.sh
cd /home/dev_patel/lora_research/SkyRL

: "${MODEL:?}" "${ARM:?}" "${RANK:?}" "${LR:?}" "${SEED:?}" "${NGPUS:?}" "${RUN_NAME:?}"
STEPS=${STEPS:-100}
PROJECT=${PROJECT:-moe_lora_gsm8k_diag}
EXTRA=${EXTRA:-}
ALPHA=${ALPHA:-32}   # fixed at 32 across arms (LoRA Without Regret convention); overridden only by the scale-matched ablation

case "$ARM" in
  shared)          SHARE=true;  OUTER=false; NORM=false ;;
  per_expert_norm) SHARE=false; OUTER=false; NORM=true  ;;
  per_expert)      SHARE=false; OUTER=false; NORM=false ;;
  shared_outer)    SHARE=true;  OUTER=true;  NORM=false ;;
  *) echo "unknown ARM=$ARM"; exit 1 ;;
esac

case "$MODEL" in
  olmoe)
    MODEL_PATH=$(ls -d $HF_HOME/hub/models--allenai--OLMoE-1B-7B-0125-Instruct/snapshots/*)
    TP=1; EP=$NGPUS; INFER_TP=1; NUM_ENGINES=$NGPUS
    TRAIN_BS=64; MINI_BS=32; N_SAMPLES=8; MICRO=16; GPU_UTIL=0.5; BATCHED=true; MODEL_EXTRA="" ;;
  qwen3_30b)
    MODEL_PATH=$(ls -d $HF_HOME/hub/models--Qwen--Qwen3-30B-A3B/snapshots/*)
    TP=1; EP=$NGPUS; INFER_TP=$NGPUS; NUM_ENGINES=1
    TRAIN_BS=64; MINI_BS=32; N_SAMPLES=8; MICRO=8; GPU_UTIL=0.6
    BATCHED=false   # chat_template_kwargs requires the non-batched (SkyRL-templated) generator path
    # Non-thinking mode: otherwise <think> traces blow through the 1024-token budget and the
    # run measures length-learning rather than adapter capacity.
    # vLLM's TP all-reduce+RMSNorm fusion JIT-builds a FlashInfer TRT-LLM kernel whose bundled CCCL
    # headers don't match the pip nvcc (13.4); disabling just that fusion pass keeps cudagraphs/compile.
    MODEL_EXTRA="generator.chat_template_kwargs.enable_thinking=false generator.inference_engine.engine_init_kwargs.compilation_config.pass_config.fuse_allreduce_rms=false" ;;
  *) echo "unknown MODEL=$MODEL"; exit 1 ;;
esac

OUT=$LORA_ROOT/runs/$RUN_NAME
mkdir -p $OUT
export WANDB_DIR=$OUT
export WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-$MODEL}
# The provided API key returns 401, so log offline by default; upload later with
#   wandb sync $LORA_ROOT/runs/*/wandb/offline-run-*
export WANDB_MODE=${WANDB_MODE:-offline}
export SKYRL_VLLM_START_PORT=${SKYRL_VLLM_START_PORT:-21000}

# Megatron GPU paths want this (see .agents/docs/backends/megatron.md).
export NVTE_FLASH_ATTN=${NVTE_FLASH_ATTN:-1}

exec uv run --no-sync --extra megatron -m skyrl.train.entrypoints.main_base \
  data.train_data="['$LORA_ROOT/data/gsm8k/train.parquet']" \
  data.val_data="['$LORA_ROOT/data/gsm8k/validation.parquet']" \
  environment.env_class=gsm8k \
  trainer.seed=$SEED \
  trainer.strategy=megatron \
  trainer.policy.model.path="$MODEL_PATH" \
  trainer.placement.colocate_all=true \
  trainer.placement.policy_num_nodes=1 \
  trainer.placement.policy_num_gpus_per_node=$NGPUS \
  trainer.placement.ref_num_gpus_per_node=$NGPUS \
  trainer.policy.megatron_config.tensor_model_parallel_size=$TP \
  trainer.policy.megatron_config.pipeline_model_parallel_size=1 \
  trainer.policy.megatron_config.context_parallel_size=1 \
  trainer.policy.megatron_config.expert_model_parallel_size=$EP \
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
  trainer.algorithm.policy_loss_type=regular \
  trainer.algorithm.loss_reduction=token_mean \
  trainer.algorithm.use_kl_loss=false \
  trainer.policy.optimizer_config.lr=$LR \
  trainer.policy.optimizer_config.weight_decay=0.0 \
  trainer.policy.optimizer_config.num_warmup_steps=0 \
  trainer.policy.optimizer_config.max_grad_norm=1.0 \
  trainer.epochs=1 \
  trainer.max_training_steps=$STEPS \
  trainer.update_epochs_per_batch=1 \
  trainer.train_batch_size=$TRAIN_BS \
  trainer.policy_mini_batch_size=$MINI_BS \
  trainer.micro_forward_batch_size_per_gpu=$MICRO \
  trainer.micro_train_batch_size_per_gpu=$MICRO \
  trainer.max_prompt_length=512 \
  trainer.remove_microbatch_padding=true \
  trainer.flash_attn=true \
  generator.n_samples_per_prompt=$N_SAMPLES \
  generator.sampling_params.max_generate_length=1024 \
  generator.sampling_params.temperature=1.0 \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.inference_engine.num_engines=$NUM_ENGINES \
  generator.inference_engine.tensor_parallel_size=$INFER_TP \
  generator.inference_engine.gpu_memory_utilization=$GPU_UTIL \
  generator.batched=$BATCHED \
  trainer.eval_before_train=true \
  trainer.eval_interval=10 \
  trainer.eval_batch_size=1319 \
  trainer.ckpt_interval=-1 \
  trainer.hf_save_interval=-1 \
  trainer.export_path=$OUT/exports \
  trainer.ckpt_path=$OUT/ckpt \
  trainer.resume_mode=null \
  trainer.logger=wandb \
  trainer.project_name=$PROJECT \
  trainer.run_name=$RUN_NAME \
  $MODEL_EXTRA \
  $EXTRA
