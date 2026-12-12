#!/usr/bin/env bash
#SBATCH --job-name=inverse-matched-submit
#SBATCH --partition=devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=slurm-inverse-matched-submit-%j.out
#SBATCH --error=slurm-inverse-matched-submit-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module reset
module load miniconda/24.11.3
conda activate loop-transformers-bouchet-20261012
export PYTHONUNBUFFERED=1 PYTHONPATH="${SLURM_SUBMIT_DIR}" CUDA_VISIBLE_DEVICES=""
srun python -m artifacts.submit_inverse_matched --cluster-main
