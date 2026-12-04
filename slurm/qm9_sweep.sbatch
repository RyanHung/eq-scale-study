#!/usr/bin/env bash
#SBATCH --job-name=qm9-alpha
#SBATCH --output=qm9-%A_%a.log

set -euo pipefail
cd "${QM9_REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
exec "${QM9_PYTHON:-python}" -u sweep_qm9.py run "$1" --row "${SLURM_ARRAY_TASK_ID:?}" --mode "${2:-all}"
