#!/usr/bin/env bash
#SBATCH --job-name=addition-control-continue
#SBATCH --partition=day
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-addition-controller-%j.out
#SBATCH --error=slurm-addition-controller-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
module reset
module load miniconda/24.11.3
conda activate loop-transformers-bouchet-20261012
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD"
PYTHON="$PWD/envs/addition-control/bin/python"
if [[ "${ADDITION_AUDIT:-0}" == 1 ]]; then
    srun "$PYTHON" -m experiments.addition_control_launch audit
else
    "$PYTHON" -m experiments.addition_control_launch continue
fi
