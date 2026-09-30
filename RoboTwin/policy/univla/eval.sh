#!/bin/bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
policy_name=$(basename "${script_dir}")

task_name=${1:?task name, e.g. move_can_pot}
task_config=${2:?task config, e.g. demo_randomized}
checkpoint_path=${3:?UniVLA HF checkpoint path}
action_decoder_path=${4:?UniVLA action decoder checkpoint path}
seed=${5:-0}
gpu_id=${6:-0}
action_stats_path=${7:-}
univla_repo=${8:-${UNIVLA_REPO:?Pass the project checkout as argument 8 or set UNIVLA_REPO}}
action_type=${9:-qpos}
use_future_prompt=${10:-${USE_FUTURE_PROMPT:-}}
lam_path=${11:-}
future_prompt_num_tokens=${12:-}
live_frame_dir=${13:-${LIVE_FRAME_DIR:-"${script_dir}/../../live_frames/${task_name}"}}
image_camera_names=${14:-${IMAGE_CAMERA_NAMES:-}}
gripper_bce=${15:-${GRIPPER_BCE:-}}
gripper_bce_threshold=${16:-${GRIPPER_BCE_THRESHOLD:-}}
live_future_image_path=${17:-${LIVE_FUTURE_IMAGE_PATH:-}}
live_future_image_interval=${18:-${LIVE_FUTURE_IMAGE_INTERVAL:-}}
eval_video_log=${19:-${EVAL_VIDEO_LOG:-}}

if [[ -z "${action_stats_path}" ]]; then
    if [[ -f "${checkpoint_path}/dataset_stats.pkl" ]]; then
        action_stats_path="${checkpoint_path}/dataset_stats.pkl"
    elif [[ -f "$(dirname "${checkpoint_path}")/dataset_stats.pkl" ]]; then
        action_stats_path="$(dirname "${checkpoint_path}")/dataset_stats.pkl"
    fi
fi

export CUDA_VISIBLE_DEVICES=${gpu_id}
export UNIVLA_REPO=${univla_repo}
export PYTHONPATH="${univla_repo}:${PYTHONPATH:-}"

echo -e "\033[33mUniVLA repo: ${univla_repo}\033[0m"
echo -e "\033[33mGPU id: ${gpu_id}\033[0m"
echo -e "\033[33mAction stats: ${action_stats_path:-none}\033[0m"
echo -e "\033[33mLive frame: ${live_frame_dir}/latest.jpg\033[0m"
echo -e "\033[33mLive future DINO: ${live_future_image_path:-none}\033[0m"
echo -e "\033[33mSave evaluation videos: ${eval_video_log:-task-config default}\033[0m"

cd "${script_dir}/../.."

overrides=(
    --task_name "${task_name}"
    --task_config "${task_config}"
    --checkpoint_path "${checkpoint_path}"
    --action_decoder_path "${action_decoder_path}"
    --ckpt_setting "$(basename "${checkpoint_path}")"
    --seed "${seed}"
    --policy_name "${policy_name}"
    --univla_repo "${univla_repo}"
    --action_type "${action_type}"
)

if [[ -n "${use_future_prompt}" ]]; then
    overrides+=(--use_future_prompt "${use_future_prompt}")
fi

if [[ -n "${action_stats_path}" ]]; then
    overrides+=(--action_stats_path "${action_stats_path}")
fi
if [[ -n "${lam_path}" ]]; then
    overrides+=(--lam_path "${lam_path}")
fi
if [[ -n "${future_prompt_num_tokens}" ]]; then
    overrides+=(--future_prompt_num_tokens "${future_prompt_num_tokens}")
fi
if [[ -n "${live_frame_dir}" ]]; then
    overrides+=(--live_frame_dir "${live_frame_dir}")
fi
if [[ -n "${image_camera_names}" ]]; then
    overrides+=(--image_camera_names "${image_camera_names}")
fi
if [[ -n "${gripper_bce}" ]]; then
    overrides+=(--gripper_bce "${gripper_bce}")
fi
if [[ -n "${gripper_bce_threshold}" ]]; then
    overrides+=(--gripper_bce_threshold "${gripper_bce_threshold}")
fi
if [[ -n "${live_future_image_path}" ]]; then
    overrides+=(--live_future_image_path "${live_future_image_path}")
fi
if [[ -n "${live_future_image_interval}" ]]; then
    overrides+=(--live_future_image_interval "${live_future_image_interval}")
fi
if [[ -n "${eval_video_log}" ]]; then
    overrides+=(--eval_video_log "${eval_video_log}")
fi

PYTHONWARNINGS=ignore::UserWarning \
python script/eval_policy.py --config "policy/${policy_name}/deploy_policy.yml" \
    --overrides "${overrides[@]}"
