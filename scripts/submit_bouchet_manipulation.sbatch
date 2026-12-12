#!/usr/bin/env bash
#SBATCH --job-name=manipulation-pilot
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=rtx_5000_ada:1
#SBATCH --mem=16G
#SBATCH --time=10:00:00
#SBATCH --array=0-7%1
#SBATCH --output=slurm-manipulation-%A_%a.out
#SBATCH --error=slurm-manipulation-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
test "$#" -eq 1 || { echo 'Pass the audited matching preflight passed.json path' >&2; exit 2; }
module reset
module load miniconda/24.11.3
conda activate loop-transformers-bouchet-20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
srun python -m experiments.manipulation_pilot_study --index "${SLURM_ARRAY_TASK_ID:?}" --preflight "$1"
