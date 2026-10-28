#!/usr/bin/env bash
#SBATCH --job-name=ajt-smoke5
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=runtime/smoke5_%j.log
# One-clip smoke test for both models with the fixed-prefix JSON protocol.
# Run from the repository root:  sbatch scripts/smoke_gpu.sbatch
# The SALMONN preflight is skipped: it needs `git` for the vendor revision check, and
# compute nodes here do not have git. The revision was verified on the login node.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv-sq_llm/bin/python scripts/preflight.py --model sq_llm
.venv-sq_llm/bin/python scripts/run.py --model sq_llm --limit 1 --run-name smoke5
.venv-salmonn_sqa/bin/python scripts/run.py --model salmonn_sqa --limit 1 --run-name smoke5
python3 scripts/report.py --run-name smoke5 --require-valid
