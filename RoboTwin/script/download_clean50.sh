#!/usr/bin/env bash
set -Eeuo pipefail

project_root="/data/xieshuaiyang/Phi-WAM"
resource_root="${project_root}/resources/robotwin"
archive_root="${resource_root}/download_cache"
dataset_root="${resource_root}/demo_clean"
marker_root="${archive_root}/.extract_markers"

source /data/xieshuaiyang/miniconda3/etc/profile.d/conda.sh
conda activate robotwin_eval

export http_proxy="${http_proxy:-http://127.0.0.1:7892}"
export https_proxy="${https_proxy:-http://127.0.0.1:7892}"
export HTTP_PROXY="${HTTP_PROXY:-${http_proxy}}"
export HTTPS_PROXY="${HTTPS_PROXY:-${https_proxy}}"
export HF_HOME="${project_root}/resources/.cache/huggingface"
export XDG_CACHE_HOME="${project_root}/resources/.cache"
export HF_HUB_DOWNLOAD_TIMEOUT=600
export HF_HUB_ETAG_TIMEOUT=60

mkdir -p "${archive_root}" "${dataset_root}" "${marker_root}" "${HF_HOME}"

echo "[$(date '+%F %T')] Downloading the 50 official RoboTwin clean archives..."
download_snapshot() {
    python - "${archive_root}" <<'PY'
import sys
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="TianxingChen/RoboTwin2.0",
    repo_type="dataset",
    allow_patterns=["dataset/*/aloha-agilex_clean_50.zip"],
    local_dir=sys.argv[1],
    max_workers=4,
)
PY
}

retry_count=0
until download_snapshot; do
    retry_count=$((retry_count + 1))
    echo "[$(date '+%F %T')] Download interrupted; retry ${retry_count} in 15 seconds..."
    sleep 15
done

mapfile -t archives < <(find "${archive_root}/dataset" -mindepth 2 -maxdepth 2 \
    -type f -name 'aloha-agilex_clean_50.zip' | sort)
if [[ ${#archives[@]} -ne 50 ]]; then
    echo "Expected 50 clean archives, found ${#archives[@]}" >&2
    exit 1
fi

echo "[$(date '+%F %T')] Download complete; extracting ${#archives[@]} tasks..."
for archive in "${archives[@]}"; do
    task_name=$(basename "$(dirname "${archive}")")
    task_root="${dataset_root}/${task_name}"
    task_dir="${task_root}/aloha-agilex_clean_50"
    marker="${marker_root}/${task_name}.clean50.complete"
    episode_count=0
    if [[ -d "${task_dir}/data" ]]; then
        episode_count=$(find "${task_dir}/data" -maxdepth 1 -type f -name 'episode*.hdf5' | wc -l)
    fi
    if [[ "${episode_count}" -eq 50 ]]; then
        touch "${marker}"
        echo "[skip] ${task_name}: already has 50 episodes"
        continue
    fi

    echo "[extract] ${task_name}"
    mkdir -p "${task_root}"
    unzip -q -o "${archive}" -d "${task_root}"
    episode_count=$(find "${task_dir}/data" -maxdepth 1 -type f -name 'episode*.hdf5' | wc -l)
    if [[ "${episode_count}" -ne 50 ]]; then
        echo "${task_name}: expected 50 episodes after extraction, found ${episode_count}" >&2
        exit 1
    fi
    touch "${marker}"
done

complete_tasks=0
for task_dir in "${dataset_root}"/*/aloha-agilex_clean_50; do
    [[ -d "${task_dir}/data" ]] || continue
    episode_count=$(find "${task_dir}/data" -maxdepth 1 -type f -name 'episode*.hdf5' | wc -l)
    [[ "${episode_count}" -eq 50 ]] && complete_tasks=$((complete_tasks + 1))
done
if [[ "${complete_tasks}" -ne 50 ]]; then
    echo "Expected 50 extracted tasks, found ${complete_tasks}" >&2
    exit 1
fi

touch "${resource_root}/CLEAN50_COMPLETE"
echo "[$(date '+%F %T')] RoboTwin clean-50 dataset ready: ${complete_tasks} tasks."
du -sh "${archive_root}" "${dataset_root}"
