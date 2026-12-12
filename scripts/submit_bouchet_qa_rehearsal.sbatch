#!/usr/bin/env bash
# One QA adaptation with BIO rehearsal.
#SBATCH --job-name=qa-rehearsal
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=rtx_5000_ada:1
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=slurm-qa-rehearsal-%j.out
#SBATCH --error=slurm-qa-rehearsal-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module reset
module load miniconda/24.11.3
conda activate loop-transformers-bouchet-20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
nvidia-smi
srun python -m experiments.qa_rehearsal_run
