#!/usr/bin/env bash
#SBATCH --job-name=architecture-study
#SBATCH --partition=gpu
#SBATCH --array=0-2%1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=rtx_5000_ada:1
#SBATCH --mem=16G
#SBATCH --time=10:00:00
#SBATCH --output=slurm-architecture-study-%A_%a.out
#SBATCH --error=slurm-architecture-study-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module reset
module load miniconda/24.11.3
conda activate loop-transformers-bouchet-20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
architectures=(vanilla_4 loop_4x2 vanilla_8)
index=${SLURM_ARRAY_TASK_ID:?Array task required}
[[ "$index" =~ ^[012]$ ]] || { echo 'Invalid task index' >&2; exit 2; }
nvidia-smi
srun python -m experiments.architecture_study --architecture "${architectures[$index]}"
