#!/usr/bin/env bash
# Existing-checkpoint inference only; no training and no test-set evaluation.
#SBATCH --job-name=bio-diagnostic
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=rtx_5000_ada:1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-bio-diagnostic-%j.out
#SBATCH --error=slurm-bio-diagnostic-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit using sbatch from project root}"
module reset
module load miniconda/24.11.3
conda activate loop-transformers-bouchet-20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
nvidia-smi
for lr in 0.0003 0.001; do
    base="runs/yale_vanilla_lr${lr}_seed101"
    for phase in bio qa; do
        if [[ $phase == bio ]]; then step=3739; else step=5000; fi
        srun python -m experiments.diagnose_storage \
            --checkpoint "${base}/${phase}/checkpoint_step${step}.pt" \
            --mode "$phase" --people 256 --device cuda \
            --output "runs/storage_diagnostic_${SLURM_JOB_ID}/lr${lr}_${phase}"
    done
done
