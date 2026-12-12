#!/usr/bin/env bash
#SBATCH --job-name=loop-env-setup
#SBATCH --partition=devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=setup-%j.out
#SBATCH --error=setup-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module reset
module load miniconda/24.11.3
conda create -n loop-transformers-bouchet-20261012 python=3.11 -y
conda activate loop-transformers-bouchet-20261012
python -m pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install --no-cache-dir 'numpy>=1.24' tokenizers==0.23.2
python -m pip check
python -m pip freeze > environment-pip-freeze.txt
conda list --explicit > environment-conda-explicit.txt
python -c 'import torch, numpy, tokenizers; print("SETUP PASSED", torch.__version__, torch.version.cuda, numpy.__version__, tokenizers.__version__)'
