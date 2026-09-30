#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROBOTWIN_ROOT=${ROBOTWIN_ROOT:-$(cd "${script_dir}/../.." && pwd)}
UNIVLA_ROOT=${UNIVLA_ROOT:-$(cd "${ROBOTWIN_ROOT}/.." && pwd)}
TASK_CONFIG=${TASK_CONFIG:-demo_clean}
SEED=${SEED:-0}
GPU_ID=${GPU_ID:-0}
ACTION_TYPE=${ACTION_TYPE:-qpos}
USE_FUTURE_PROMPT=${USE_FUTURE_PROMPT:-False}
LAM_PATH=${LAM_PATH:-}
FUTURE_PROMPT_NUM_TOKENS=${FUTURE_PROMPT_NUM_TOKENS:-}
LIVE_FUTURE_IMAGE_INTERVAL=${LIVE_FUTURE_IMAGE_INTERVAL:-1}

if [[ -z "${CKPT_DIR:-}" || -z "${DECODER_PATH:-}" || -z "${STATS_PATH:-}" ]]; then
  echo "Please export CKPT_DIR, DECODER_PATH, and STATS_PATH before running this script." >&2
  exit 1
fi

TASKS=(
  beat_block_hammer
  handover_block
  lift_pot
  move_can_pot
  open_microwave
  place_container_plate
  press_stapler
  stack_bowls_two
)

export VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-/etc/vulkan/icd.d/nvidia_icd.json}
export NVIDIA_DRIVER_CAPABILITIES=${NVIDIA_DRIVER_CAPABILITIES:-all}
export TF_CPP_MIN_LOG_LEVEL=${TF_CPP_MIN_LOG_LEVEL:-2}
export TF_ENABLE_ONEDNN_OPTS=${TF_ENABLE_ONEDNN_OPTS:-0}
export ROBOTWIN_CAMERA_SHADER_DIR=${ROBOTWIN_CAMERA_SHADER_DIR:-default}
export ROBOTWIN_RT_DENOISER=${ROBOTWIN_RT_DENOISER:-}

cd "${ROBOTWIN_ROOT}/policy/univla"

keep_one_success_and_fail() {
  local task=$1
  local log_path=$2
  local ckpt_setting
  ckpt_setting=$(basename "${CKPT_DIR}")

  local result_root="${ROBOTWIN_ROOT}/eval_result/${task}/univla/${TASK_CONFIG}/${ckpt_setting}"
  local result_dir
  result_dir=$(find "${result_root}" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -1 || true)
  if [[ -z "${result_dir}" ]]; then
    echo "[WARN] No result directory found for ${task}: ${result_root}" >&2
    return 0
  fi

  local success_ep fail_ep
  success_ep=$(python - "${log_path}" success <<'PY'
import re
import sys

path, target = sys.argv[1], sys.argv[2]
ansi = re.compile(r"\x1b\[[0-9;]*m")
episode = 0
with open(path, "r", errors="ignore") as f:
    for line in f:
        clean = ansi.sub("", line)
        if "Success!" in clean or "Fail!" in clean:
            if target == "success" and "Success!" in clean:
                print(episode)
                raise SystemExit
            if target == "fail" and "Fail!" in clean:
                print(episode)
                raise SystemExit
            episode += 1
PY
)
  fail_ep=$(python - "${log_path}" fail <<'PY'
import re
import sys

path, target = sys.argv[1], sys.argv[2]
ansi = re.compile(r"\x1b\[[0-9;]*m")
episode = 0
with open(path, "r", errors="ignore") as f:
    for line in f:
        clean = ansi.sub("", line)
        if "Success!" in clean or "Fail!" in clean:
            if target == "success" and "Success!" in clean:
                print(episode)
                raise SystemExit
            if target == "fail" and "Fail!" in clean:
                print(episode)
                raise SystemExit
            episode += 1
PY
)

  local keep=()
  if [[ -n "${success_ep}" && -f "${result_dir}/episode${success_ep}.mp4" ]]; then
    mv "${result_dir}/episode${success_ep}.mp4" "${result_dir}/success_episode${success_ep}.mp4"
    keep+=("success_episode${success_ep}.mp4")
  else
    echo "[WARN] No success video found for ${task}." >&2
  fi

  if [[ -n "${fail_ep}" && -f "${result_dir}/episode${fail_ep}.mp4" ]]; then
    mv "${result_dir}/episode${fail_ep}.mp4" "${result_dir}/fail_episode${fail_ep}.mp4"
    keep+=("fail_episode${fail_ep}.mp4")
  else
    echo "[WARN] No failure video found for ${task}." >&2
  fi

  find "${result_dir}" -maxdepth 1 -type f -name "episode*.mp4" -delete
  cp "${log_path}" "${result_dir}/eval_stdout.log"
  echo "[OK] ${task} compact videos saved in ${result_dir}"
  printf '     kept: %s\n' "${keep[@]:-none}"
}

for task in "${TASKS[@]}"; do
  echo "========================================"
  echo "Evaluating ${task}"
  echo "========================================"

  log_dir="${ROBOTWIN_ROOT}/eval_result/_logs"
  mkdir -p "${log_dir}"
  log_path="${log_dir}/${task}_$(date +%Y%m%d_%H%M%S).log"
  live_future_image_path="${LIVE_FUTURE_IMAGE_PATH:-"${ROBOTWIN_ROOT}/live_frames/${task}/future_dino.jpg"}"

  LIVE_FUTURE_IMAGE_PATH="${live_future_image_path}" \
  LIVE_FUTURE_IMAGE_INTERVAL="${LIVE_FUTURE_IMAGE_INTERVAL}" \
  bash eval.sh "${task}" "${TASK_CONFIG}" \
    "${CKPT_DIR}" \
    "${DECODER_PATH}" \
    "${SEED}" "${GPU_ID}" \
    "${STATS_PATH}" \
    "${UNIVLA_ROOT}" \
    "${ACTION_TYPE}" \
    "${USE_FUTURE_PROMPT}" \
    "${LAM_PATH}" \
    "${FUTURE_PROMPT_NUM_TOKENS}" \
    2>&1 | tee "${log_path}"

  keep_one_success_and_fail "${task}" "${log_path}"
done

echo "All task evaluations finished."
