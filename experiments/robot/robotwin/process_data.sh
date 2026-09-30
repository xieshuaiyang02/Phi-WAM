#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
robotwin_root=${ROBOTWIN_ROOT:-$(cd "${script_dir}/../.." && pwd)}
univla_root=${UNIVLA_ROOT:-$(cd "${robotwin_root}/.." && pwd)}

if [[ $# -lt 2 ]]; then
  echo "Usage: bash process_data.sh <task_name> <task_config> [num_episodes] [output_dir]" >&2
  exit 1
fi

task_name=$1
task_config=$2
num_episodes=${3:-}
output_dir=${4:-${DATA_ROOT_DIR:-"${univla_root}/data/robotwin/${task_name}-${task_config}"}}
instruction_type=${INSTRUCTION_TYPE:-seen}
instruction_index=${INSTRUCTION_INDEX:-0}

args=(
  --robotwin-root "${robotwin_root}"
  --task-name "${task_name}"
  --task-config "${task_config}"
  --output-dir "${output_dir}"
  --instruction-type "${instruction_type}"
  --instruction-index "${instruction_index}"
)

if [[ -n "${num_episodes}" ]]; then
  args+=(--num-episodes "${num_episodes}")
fi
if [[ -n "${SOURCE_DIR:-}" ]]; then
  args+=(--source-dir "${SOURCE_DIR}")
fi

python "${script_dir}/process_robotwin_data.py" "${args[@]}"
