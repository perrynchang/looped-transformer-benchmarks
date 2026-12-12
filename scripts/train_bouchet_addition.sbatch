#!/usr/bin/env bash
#SBATCH --job-name=addition-control
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=rtx_5000_ada:1
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm-addition-%A_%a.out
#SBATCH --error=slurm-addition-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module reset
module load miniconda/24.11.3
conda activate loop-transformers-bouchet-20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD"
PYTHON="$PWD/envs/addition-control/bin/python"
"$PYTHON" -c 'from experiments.addition_control_launch import check_expected_manifest; check_expected_manifest()'
case "${SLURM_ARRAY_TASK_ID:?Array index required}" in
    0) ARCHITECTURE=vanilla_2 ;;
    1) ARCHITECTURE=loop_2x6 ;;
    2) ARCHITECTURE=vanilla_12 ;;
    *) exit 2 ;;
esac
srun "$PYTHON" -m experiments.addition_control --architecture "$ARCHITECTURE" --resume
