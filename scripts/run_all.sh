#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-smoke}"
case "$mode" in
  smoke)
    .venv-sq_llm/bin/python scripts/run.py --model sq_llm --limit 1 --run-name smoke
    .venv-salmonn_sqa/bin/python scripts/run.py --model salmonn_sqa --limit 1 --run-name smoke
    python3 scripts/report.py --run-name smoke --require-valid
    ;;
  full)
    .venv-sq_llm/bin/python scripts/run.py --model sq_llm
    .venv-salmonn_sqa/bin/python scripts/run.py --model salmonn_sqa
    python3 scripts/report.py
    ;;
  *) echo 'Usage: bash scripts/run_all.sh [smoke|full]' >&2; exit 2 ;;
esac
