#!/usr/bin/env bash
# Three-architecture GPU software preflight only.
#SBATCH --job-name=architecture-preflight
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=rtx_5000_ada:1
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=slurm-architecture-preflight-%j.out
#SBATCH --error=slurm-architecture-preflight-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module reset
module load miniconda/24.11.3
conda activate loop-transformers-bouchet-20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
nvidia-smi
srun python -m experiments.architecture_preflight
