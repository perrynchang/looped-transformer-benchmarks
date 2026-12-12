#!/usr/bin/env bash
# Fresh BIO-only learning experiment; diagnostic at 100, 300 and 1,000 exposures.
#SBATCH --job-name=bio1000
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=rtx_5000_ada:1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-bio1000-%j.out
#SBATCH --error=slurm-bio1000-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root using sbatch}"
module reset
module load miniconda/24.11.3
conda activate loop-transformers-bouchet-20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
nvidia-smi
srun python -m experiments.long_bio
