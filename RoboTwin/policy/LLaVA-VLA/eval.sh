#!/bin/bash
policy_name=LLaVA-VLA 
gpu_id=${1}
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
robotwin_root=$(cd "${script_dir}/../.." && pwd)

export PYTHONPATH="${script_dir}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=${gpu_id}
echo -e "\033[33mgpu id (to use): ${gpu_id}\033[0m"
cd "${robotwin_root}"
PYTHONWARNINGS=ignore::UserWarning \
python script/eval_policy.py --config "policy/${policy_name}/deploy_policy.yaml"
