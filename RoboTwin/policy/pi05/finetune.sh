# train_config_name=$1
# model_name=$2
# gpu_use=$3
# shift 3

# export CUDA_VISIBLE_DEVICES=$gpu_use
# export HF_LEROBOT_HOME before launching if a non-default cache is needed.
# echo $CUDA_VISIBLE_DEVICES
# # XLA_PYTHON_CLIENT_MEM_FRACTION=0.8 
# XLA_PYTHON_CLIENT_PREALLOCATE=false \
#     uv run scripts/train.py $train_config_name --exp-name=$model_name --overwrite




train_config_name=$1
model_name=$2
gpu_use=$3
shift 3

export CUDA_VISIBLE_DEVICES=$gpu_use
export HF_HOME=${HF_HOME:-${TMPDIR:-/tmp}/${USER:-openpi}/huggingface}
export HF_LEROBOT_HOME=${HF_LEROBOT_HOME:-${HF_HOME}/lerobot}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${TMPDIR:-/tmp}/${USER:-openpi}/huggingface/datasets}
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_autotune_level=0"
mkdir -p "$HF_DATASETS_CACHE"
echo $CUDA_VISIBLE_DEVICES
XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.7} \
    uv run scripts/train.py $train_config_name --exp-name=$model_name --overwrite "$@"
