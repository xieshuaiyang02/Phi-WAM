#!/bin/bash

export PATH=$HOME/bin:$PATH

export PYTORCH_JIT=0

export CUDA_HOME=$HOME/local/cuda-13.0
export CUDACXX=$CUDA_HOME/bin/nvcc
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/lib64:$CUDA_HOME/targets/x86_64-linux/lib:$LD_LIBRARY_PATH
export CPATH=$CUDA_HOME/include:$CUDA_HOME/targets/x86_64-linux/include:$CUDA_HOME/targets/x86_64-linux/include/cccl:$CPATH
export CPLUS_INCLUDE_PATH=$CUDA_HOME/include:$CUDA_HOME/targets/x86_64-linux/include:$CUDA_HOME/targets/x86_64-linux/include/cccl:$CPLUS_INCLUDE_PATH

export TORCH_CUDA_ARCH_LIST="10.0"

export XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 # ensure GPU < 24G

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
policy_name=pi05
task_name=${1}
task_config=${2}
train_config_name=${3}
model_name=${4}
seed=${5}
gpu_id=${6}
checkpoint_id=${7:-${CHECKPOINT_ID:-}}
live_frame_dir=${8:-${LIVE_FRAME_DIR:-"${script_dir}/../../live_frames/${task_name}"}}
live_frame_camera=${9:-${LIVE_FRAME_CAMERA:-head_camera}}
live_frame_name=${10:-${LIVE_FRAME_NAME:-latest.jpg}}

export CUDA_VISIBLE_DEVICES=${gpu_id}
echo -e "\033[33mgpu id (to use): ${gpu_id}\033[0m"
echo -e "\033[33mLive frame: ${live_frame_dir}/${live_frame_name}\033[0m"

# source .venv/bin/activate

cd "${script_dir}/../.." # move to root

overrides=(
    --task_name "${task_name}"
    --task_config "${task_config}"
    --train_config_name "${train_config_name}"
    --model_name "${model_name}"
    --ckpt_setting "${model_name}"
    --seed "${seed}"
    --policy_name "${policy_name}"
)

if [[ -n "${checkpoint_id}" ]]; then
    overrides+=(--checkpoint_id "${checkpoint_id}")
    overrides+=(--ckpt_setting "${model_name}_${checkpoint_id}")
fi
if [[ -n "${live_frame_dir}" ]]; then
    overrides+=(--live_frame_dir "${live_frame_dir}")
    overrides+=(--live_frame_camera "${live_frame_camera}")
    overrides+=(--live_frame_name "${live_frame_name}")
fi

PYTHONFAULTHANDLER=1 CUDA_LAUNCH_BLOCKING=1 PYTHONWARNINGS=ignore::UserWarning \
"${script_dir}/.venv/bin/python" script/eval_policy.py \
    --config policy/$policy_name/deploy_policy.yml \
    --overrides "${overrides[@]}"
