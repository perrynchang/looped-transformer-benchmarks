#!/usr/bin/env bash
#SBATCH --job-name=major-adapter-control
#SBATCH --partition=day
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-major-adapter-control-%j.out
#SBATCH --error=slurm-major-adapter-control-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module reset
module load miniconda/24.11.3
conda activate loop-transformers-bouchet-20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
srun python -m experiments.major_adapter_controller research --preflight "${1:?Preflight required}"
