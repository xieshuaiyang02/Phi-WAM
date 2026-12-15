#!/usr/bin/env bash
set -euo pipefail

: "${POLICY_CHECKPOINT:?Set POLICY_CHECKPOINT to a merged policy checkpoint directory.}"
: "${ACTION_DECODER:?Set ACTION_DECODER to the matching action_decoder-<step>.pt.}"
: "${LAM_CHECKPOINT:?Set LAM_CHECKPOINT to lam-stage-2.ckpt.}"

NUM_TRIALS="${NUM_TRIALS:-50}"
EXEC_HORIZON="${EXEC_HORIZON:-1}"
SEED="${SEED:-7}"
LOG_DIR="${LOG_DIR:-./experiments/eval_logs}"
LIVE_IMAGE_PATH="${LIVE_IMAGE_PATH:-./rollouts/live_libero_long.jpg}"
TASK_SUITE_NAME="${TASK_SUITE_NAME:-libero_10}"
if [[ "${TASK_SUITE_NAME}" == "libero_plus_10" ]]; then
  DEFAULT_BENCHMARK_SUITE="libero_10"
else
  DEFAULT_BENCHMARK_SUITE="${TASK_SUITE_NAME}"
fi
BENCHMARK_SUITE_NAME="${BENCHMARK_SUITE_NAME:-${DEFAULT_BENCHMARK_SUITE}}"
UNNORM_KEY="${UNNORM_KEY:-${BENCHMARK_SUITE_NAME}_no_noops}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

python experiments/robot/libero/run_libero_dual.py \
  --pretrained_checkpoint "${POLICY_CHECKPOINT}" \
  --action_decoder_path "${ACTION_DECODER}" \
  --lam_path "${LAM_CHECKPOINT}" \
  --task_suite_name "${TASK_SUITE_NAME}" \
  --benchmark_suite_name "${BENCHMARK_SUITE_NAME}" \
  --unnorm_key "${UNNORM_KEY}" \
  --window_size 12 \
  --exec_horizon "${EXEC_HORIZON}" \
  --num_trials_per_task "${NUM_TRIALS}" \
  --local_log_dir "${LOG_DIR}" \
  --live_image_path "${LIVE_IMAGE_PATH}" \
  --save_video False \
  --seed "${SEED}" \
  "$@"
