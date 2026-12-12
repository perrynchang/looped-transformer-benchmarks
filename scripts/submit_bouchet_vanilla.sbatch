#!/usr/bin/env bash
# Bouchet: two 100-exposure vanilla learning-rate runs, at most one concurrent.
# Submit from the project root; see docs/YALE_RUNS.md.
#
#SBATCH --job-name=bio-vanilla
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=16G
#SBATCH --time=10:00:00
#SBATCH --array=0-1%1
#SBATCH --output=slurm-bio-vanilla-%A_%a.out
#SBATCH --error=slurm-bio-vanilla-%A_%a.err

set -euo pipefail

if [[ -z ${SLURM_JOB_ID:-} || -z ${SLURM_SUBMIT_DIR:-} ]]; then
    echo 'Use sbatch scripts/submit_bouchet_vanilla.sbatch from the project root.' >&2
    exit 2
fi
case ${SLURM_ARRAY_TASK_ID:-} in
    0) learning_rate=0.0003 ;;
    1) learning_rate=0.001 ;;
    *) echo 'Array task must be 0 or 1.' >&2; exit 2 ;;
esac
case ${1:-} in
    ''|--preflight-only) ;;
    *) echo 'Only optional argument is --preflight-only.' >&2; exit 2 ;;
esac
cd "$SLURM_SUBMIT_DIR"
if [[ ! -f configs/scaling_plan.json || ! -f scripts/run_yale_vanilla.sh ]]; then
    echo 'Submit from the extracted project root, containing configs/ and scripts/.' >&2
    exit 2
fi
# Activate inside the batch shell: interactive Conda activation does not carry
# across allocations. An explicit absolute Python path remains an escape hatch.
if [[ -z ${PYTHON_BIN:-} ]]; then
    module reset
    module load miniconda
    conda activate "${BIO_CONDA_ENV:-loop-transformers}"
    export PYTHON_BIN="$CONDA_PREFIX/bin/python"
fi
if [[ $PYTHON_BIN != /* || ! -x $PYTHON_BIN ]]; then
    echo "PYTHON_BIN must be an absolute executable path: $PYTHON_BIN" >&2
    exit 2
fi
CPU_COUNT=${SLURM_CPUS_PER_TASK:-4}
export OMP_NUM_THREADS="$CPU_COUNT" MKL_NUM_THREADS="$CPU_COUNT"
export PYTHONUNBUFFERED=1

echo "Slurm job ${SLURM_JOB_ID}, array task ${SLURM_ARRAY_TASK_ID}: BIO LR ${learning_rate}"
echo "Allocated: ${SLURM_JOB_NUM_NODES} node(s), ${CPU_COUNT} CPU cores, visible GPU(s): ${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi
# Exercise the actual BIO/QA batch sizes, checkpoint resume, and evaluation on
# the allocated GPU before committing the long run. These are separate fixtures.
srun --ntasks=1 --cpus-per-task="$CPU_COUNT" \
    "$PYTHON_BIN" -m experiments.preflight --device cuda \
    --output "runs/bouchet_preflight_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}"
if [[ ${1:-} == --preflight-only ]]; then exit 0; fi

exec srun --ntasks=1 --cpus-per-task="$CPU_COUNT" \
    env PYTHON_BIN="$PYTHON_BIN" bash scripts/run_yale_vanilla.sh "$learning_rate"
