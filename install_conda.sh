#!/usr/bin/env bash
set -euo pipefail

ENV_NAME=${ENV_NAME:-orchmoa}
PY_VER=${PY_VER:-3.10}

if ! command -v conda >/dev/null 2>&1; then
  echo "[ERROR] conda not found in PATH"
  exit 1
fi

eval "$(conda shell.bash hook)"
if conda env list | awk '{print $1}' | grep -x "$ENV_NAME" >/dev/null 2>&1; then
  echo "[INFO] conda env $ENV_NAME exists, skip create"
else
  conda create -n "$ENV_NAME" python="$PY_VER" -y
fi
conda activate "$ENV_NAME"

pip install -e ./verl
pip install -r requirements.txt
pip install flash-attn==2.7.4.post1 --no-build-isolation
python -m spacy download en_core_web_lg
playwright install

echo "[OK] environment ready: $ENV_NAME"
