#!/usr/bin/env bash
#SBATCH --job-name=inverse-confirm-audit
#SBATCH --partition=day
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-inverse-confirm-audit-%j.out
#SBATCH --error=slurm-inverse-confirm-audit-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module reset
module load miniconda/24.11.3
conda activate loop-transformers-bouchet-20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PYTHONPATH="${SLURM_SUBMIT_DIR}"
export CUDA_VISIBLE_DEVICES=""
srun python artifacts/audit_inverse_confirmation_pipeline.py "$@"
