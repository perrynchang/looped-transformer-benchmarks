#!/usr/bin/env bash
#SBATCH --job-name=inverse-augmentation
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=rtx_5000_ada:1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-inverse-augmentation-%j.out
#SBATCH --error=slurm-inverse-augmentation-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module reset
module load miniconda/24.11.3
conda activate loop-transformers-bouchet-20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="${SLURM_SUBMIT_DIR}"
srun python -m experiments.inverse_augmentation_study
