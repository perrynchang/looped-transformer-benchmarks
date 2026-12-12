#!/usr/bin/env bash
#SBATCH --job-name=four-loop-mixed-bio-qa
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=rtx_5000_ada:1
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-four-loop-mixed-bio-qa-%j.out
#SBATCH --error=slurm-four-loop-mixed-bio-qa-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module reset
module load miniconda/24.11.3
conda activate loop-transformers-bouchet-20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
srun python -m experiments.four_loop_mixed_study --architecture "${1:?Pass fixed architecture}" --preflight "${2:?Pass verified preflight report path}" --through-step "${3:?Pass fixed segment endpoint}"
