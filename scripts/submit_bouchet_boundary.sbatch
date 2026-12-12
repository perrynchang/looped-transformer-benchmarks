#!/usr/bin/env bash
# Check initial document-boundary sensitivity on saved BIO checkpoints.
#SBATCH --job-name=bio-boundary
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=rtx_5000_ada:1
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=slurm-bio-boundary-%j.out
#SBATCH --error=slurm-bio-boundary-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit using sbatch from project root}"
module reset
module load miniconda/24.11.3
conda activate loop-transformers-bouchet-20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
for step in 3739 11215 37384; do
    srun python -m experiments.diagnose_bio_boundary \
        --checkpoint "runs/bouchet_bio1000_lr0.001_seed101/bio/checkpoint_step${step}.pt" \
        --output "runs/bio_boundary_${SLURM_JOB_ID}/step${step}"
done
