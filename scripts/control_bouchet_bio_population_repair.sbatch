#!/usr/bin/env bash
#SBATCH --job-name=bio-population-repair-control
#SBATCH --partition=devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-bio-population-repair-control-%j.out
#SBATCH --error=slurm-bio-population-repair-control-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module reset
module load miniconda/24.11.3
conda activate loop-transformers-bouchet-20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false
srun python -m experiments.bio_population_repair_workflow "${1:?Phase required}" --preflight "${2:?Preflight required}"
