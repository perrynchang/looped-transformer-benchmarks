#!/usr/bin/env bash
#SBATCH --job-name=major-adapter
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-1%2
#SBATCH --cpus-per-task=4
#SBATCH --gpus=rtx_5000_ada:1
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-major-adapter-%A_%a.out
#SBATCH --error=slurm-major-adapter-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module reset
module load miniconda/24.11.3
conda activate loop-transformers-bouchet-20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
srun python -m experiments.major_adapter_study --index "${SLURM_ARRAY_TASK_ID:?Array required}" --preflight "${1:?Preflight required}"
