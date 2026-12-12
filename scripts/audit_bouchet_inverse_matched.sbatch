#!/usr/bin/env bash
#SBATCH --job-name=inverse-matched-audit
#SBATCH --partition=devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-inverse-matched-audit-%j.out
#SBATCH --error=slurm-inverse-matched-audit-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module reset
module load miniconda/24.11.3
conda activate loop-transformers-bouchet-20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PYTHONPATH="${SLURM_SUBMIT_DIR}" CUDA_VISIBLE_DEVICES=""
srun python -m experiments.inverse_matched_audit "$@"
