#!/usr/bin/env bash
#SBATCH --job-name=month-loop-sweep
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=rtx_5000_ada:1
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-month-loop-sweep-%j.out
#SBATCH --error=slurm-month-loop-sweep-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module reset
module load miniconda/24.11.3
conda activate loop-transformers-bouchet-20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
root="runs/month_loop_sweep_${SLURM_JOB_ID}"
test ! -e "$root"
mkdir "$root"
srun --ntasks=1 --gpus-per-task=rtx_5000_ada:1 python -m unittest tests.test_month_loop_sweep -v > "$root/tests.log" 2>&1
srun --ntasks=2 --gpus-per-task=rtx_5000_ada:1 --gpu-bind=single:1 --kill-on-bad-exit=1 python -m experiments.month_loop_sweep --phase native
python -m experiments.month_loop_sweep --phase gate
srun --ntasks=2 --gpus-per-task=rtx_5000_ada:1 --gpu-bind=single:1 --kill-on-bad-exit=1 python -m experiments.month_loop_sweep --phase sweep
python -m experiments.month_loop_sweep --phase finish
