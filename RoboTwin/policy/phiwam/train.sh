#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
robotwin_root=${ROBOTWIN_ROOT:-$(cd "${script_dir}/../.." && pwd)}
univla_root=${UNIVLA_ROOT:-$(cd "${robotwin_root}/.." && pwd)}

if [[ $# -lt 4 ]]; then
  echo "Usage: bash train.sh <task_name> <task_config> <vla_path> <lam_path> [gpu_id] [data_root_dir] [extra draccus args...]" >&2
  exit 1
fi

task_name=$1
task_config=$2
vla_path=$3
lam_path=$4
gpu_id=${5:-0}
data_root_dir=${6:-${DATA_ROOT_DIR:-"${univla_root}/data/robotwin/${task_name}-${task_config}"}}
if (( $# >= 6 )); then
  shift 6
else
  shift "$#"
fi

export CUDA_VISIBLE_DEVICES=${gpu_id}
export UNIVLA_REPO=${univla_root}
export PYTHONPATH="${univla_root}:${PYTHONPATH:-}"

torchrun_args=(
  --standalone
  --nnodes 1
  --nproc-per-node "${NPROC_PER_NODE:-1}"
)
if [[ -n "${TORCHRUN_LOG_DIR:-}" ]]; then
  mkdir -p "${TORCHRUN_LOG_DIR}"
  torchrun_args+=(--log-dir "${TORCHRUN_LOG_DIR}" --tee "${TORCHRUN_TEE:-3}")
fi

torchrun "${torchrun_args[@]}" \
  "${script_dir}/finetune_robotwin.py" \
  --vla_path "${vla_path}" \
  --lam_path "${lam_path}" \
  --data_root_dir "${data_root_dir}" \
  --dataset_name "${DATASET_NAME:-robotwin_${task_name}}" \
  --run_root_dir "${RUN_ROOT_DIR:-${univla_root}/runs/robotwin}" \
  --adapter_tmp_dir "${ADAPTER_TMP_DIR:-${univla_root}/adapter-tmp/robotwin}" \
  --camera_name "${CAMERA_NAME:-cam_high}" \
  --camera_names "${CAMERA_NAMES:-cam_high,cam_left_wrist,cam_right_wrist}" \
  --lam_camera_name "${LAM_CAMERA_NAME:-cam_high}" \
  --multi_image "${MULTI_IMAGE:-True}" \
  --batch_size "${BATCH_SIZE:-4}" \
  --grad_accumulation_steps "${GRAD_ACCUMULATION_STEPS:-2}" \
  --max_steps "${MAX_STEPS:-10000}" \
  --save_steps "${SAVE_STEPS:-2500}" \
  --learning_rate "${LEARNING_RATE:-3.5e-4}" \
  --action_dim "${ACTION_DIM:-14}" \
  --proprio_dim "${PROPRIO_DIM:-14}" \
  --window_size "${WINDOW_SIZE:-12}" \
  --use_future_prompt "${USE_FUTURE_PROMPT:-True}" \
  --future_gate_loss_coef "${FUTURE_GATE_LOSS_COEF:-0.02}" \
  --future_gate_min "${FUTURE_GATE_MIN:-0.2}" \
  --future_gate_max "${FUTURE_GATE_MAX:-0.9}" \
  --future_gate_tau "${FUTURE_GATE_TAU:-0.25}" \
  --future_gate_init_bias "${FUTURE_GATE_INIT_BIAS:--1.0}" \
  --gripper_bce_loss "${GRIPPER_BCE_LOSS:-False}" \
  --gripper_loss_weight "${GRIPPER_LOSS_WEIGHT:-1.0}" \
  --gripper_bce_threshold "${GRIPPER_BCE_THRESHOLD:-0.5}" \
  --wandb_mode "${WANDB_MODE:-offline}" \
  "$@"
