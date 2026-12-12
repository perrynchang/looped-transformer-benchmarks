#!/usr/bin/env bash
# Same evaluator and batch size as the boundary condition; no training.
#SBATCH --job-name=qa-control-check
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=rtx_5000_ada:1
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=slurm-qa-control-check-%j.out
#SBATCH --error=slurm-qa-control-check-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module reset
module load miniconda/24.11.3
conda activate loop-transformers-bouchet-20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
for step in 0 100 300 1000; do
    if [[ $step == 0 ]]; then
        checkpoint=runs/bouchet_bio1000_lr0.001_seed101/bio/checkpoint_step37384.pt
    else
        checkpoint="runs/qa_transfer_bio1000_seed101/qa/checkpoint_step${step}.pt"
    fi
    srun python -m experiments.evaluate_boundary_transfer --checkpoint "$checkpoint" \
        --output "runs/qa_control_recheck_${SLURM_JOB_ID}/step${step}" --mode qa --device cuda
done
