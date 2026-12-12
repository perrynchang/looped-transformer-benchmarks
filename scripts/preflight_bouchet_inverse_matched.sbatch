#!/usr/bin/env bash
#SBATCH --job-name=inverse-matched-preflight
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=rtx_5000_ada:2
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-inverse-matched-preflight-%j.out
#SBATCH --error=slurm-inverse-matched-preflight-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module reset
module load miniconda/24.11.3
conda activate loop-transformers-bouchet-20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="${SLURM_SUBMIT_DIR}"
srun python -m experiments.inverse_matched_study --preflight-all
