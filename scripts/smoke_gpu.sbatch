#!/usr/bin/env bash
#SBATCH --job-name=ajt-smoke2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=runtime/smoke2_%j.log
# One-clip smoke test for both models with the explicit JSON format prompt.
# Run from the repository root:  sbatch scripts/smoke_gpu.sbatch
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv-sq_llm/bin/python scripts/preflight.py --model sq_llm
.venv-salmonn_sqa/bin/python scripts/preflight.py --model salmonn_sqa
.venv-sq_llm/bin/python scripts/run.py --model sq_llm --limit 1 --run-name smoke2
.venv-salmonn_sqa/bin/python scripts/run.py --model salmonn_sqa --limit 1 --run-name smoke2
python3 scripts/report.py --run-name smoke2 --require-valid
