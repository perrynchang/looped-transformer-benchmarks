#!/usr/bin/env bash
#SBATCH --job-name=training-correctness-audit
#SBATCH --partition=devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=artifacts/training_audit_20261104/cluster-%j.out
#SBATCH --error=artifacts/training_audit_20261104/cluster-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module reset
module load miniconda/24.11.3
conda activate loop-transformers-bouchet-20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PYTHONPATH="${SLURM_SUBMIT_DIR}"
export CUDA_VISIBLE_DEVICES=""
export SLURM_EXPORT_ENV=ALL
srun python -u -m artifacts.training_audit_20261104.cluster_audit
