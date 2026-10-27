#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
model="${1:-both}"
case "$model" in sq_llm|salmonn_sqa|both) ;; *) echo 'Usage: bash scripts/setup.sh [sq_llm|salmonn_sqa|both]' >&2; exit 2 ;; esac
# Use a local uv installation; leave any global Python environment untouched.
if command -v uv >/dev/null 2>&1; then
  uv_bin="$(command -v uv)"
else
  python3 -m venv .venv-bootstrap
  .venv-bootstrap/bin/python -m pip install 'uv==0.7.8'
  uv_bin="$PWD/.venv-bootstrap/bin/uv"
fi
export UV_CACHE_DIR="$PWD/.cache/uv"
"$uv_bin" python install 3.10
for name in sq_llm salmonn_sqa; do
  if [[ "$model" != both && "$model" != "$name" ]]; then continue; fi
  env_path="$PWD/.venv-$name"
  if [[ ! -x "$env_path/bin/python" ]]; then "$uv_bin" venv --python 3.10 "$env_path"; fi
  if [[ "$name" == sq_llm ]]; then
    "$uv_bin" pip install --python "$env_path/bin/python" 'torch==2.6.0' 'torchaudio==2.6.0' 'torchvision==0.21.0' --index-url https://download.pytorch.org/whl/cu124
  else
    "$uv_bin" pip install --python "$env_path/bin/python" 'torch==2.0.1' 'torchaudio==2.0.2' --index-url https://download.pytorch.org/whl/cu118
  fi
  "$uv_bin" pip install --python "$env_path/bin/python" -r "requirements/$name.txt"
  "$uv_bin" pip check --python "$env_path/bin/python"
  "$env_path/bin/python" scripts/preflight.py --model "$name" --imports-only
done
echo 'Environments installed. Next: download models; see HANDOFF.md.'
