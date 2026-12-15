#!/usr/bin/env bash
set -euo pipefail

: "${VLA_CHECKPOINT:?Set VLA_CHECKPOINT to the UniVLA 7B checkpoint or Hugging Face model ID.}"
: "${LAM_CHECKPOINT:?Set LAM_CHECKPOINT to lam-stage-2.ckpt.}"
: "${RLDS_ROOT:?Set RLDS_ROOT to the parent of libero_10_no_noops/.}"
: "${RUN_ROOT:?Set RUN_ROOT to the output directory.}"

NUM_GPUS="${NUM_GPUS:-1}"
DATASET_NAME="${DATASET_NAME:-libero_10_no_noops}"
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-8}"
GRAD_ACCUMULATION_STEPS="${GRAD_ACCUMULATION_STEPS:-2}"
MAX_STEPS="${MAX_STEPS:-10000}"
SAVE_STEPS="${SAVE_STEPS:-10000}"
LEARNING_RATE="${LEARNING_RATE:-3.5e-4}"
WANDB_MODE="${WANDB_MODE:-offline}"

torchrun --standalone --nnodes 1 --nproc-per-node "${NUM_GPUS}" \
  vla-scripts/finetune_libero_lam_teacher_gate.py \
  --vla_path "${VLA_CHECKPOINT}" \
  --lam_path "${LAM_CHECKPOINT}" \
  --data_root_dir "${RLDS_ROOT}" \
  --dataset_name "${DATASET_NAME}" \
  --run_root_dir "${RUN_ROOT}" \
  --batch_size "${PER_DEVICE_BATCH_SIZE}" \
  --grad_accumulation_steps "${GRAD_ACCUMULATION_STEPS}" \
  --max_steps "${MAX_STEPS}" \
  --save_steps "${SAVE_STEPS}" \
  --learning_rate "${LEARNING_RATE}" \
  --window_size 12 \
  --multi_image True \
  --camera_names primary,wrist \
  --lam_camera_name primary \
  --use_proprio True \
  --proprio_dim 9 \
  --use_future_prompt True \
  --use_future_gate True \
  --future_gate_loss_coef 0.02 \
  --use_lora True \
  --lora_rank 32 \
  --lora_dropout 0.0 \
  --image_aug True \
  --save_latest_checkpoint_only False \
  --wandb_mode "${WANDB_MODE}" \
  "$@"
