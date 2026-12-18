#!/usr/bin/env bash
# BenCaoShiZhen installer for macOS / Linux
set -e
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"

if ! command -v "$PY" >/dev/null 2>&1; then
  echo "[ERROR] python3 not found. Install Python 3.10-3.13 first."
  exit 1
fi

"$PY" -c 'import sys; assert sys.version_info >= (3,10), "Need Python 3.10+"; assert sys.version_info < (3,14), "Use Python 3.13 or lower"; print("Python", sys.version.split()[0])'

if [ ! -x .venv/bin/python ]; then
  echo "Creating virtual environment .venv ..."
  "$PY" -m venv .venv
else
  echo "Virtual environment .venv already exists, reusing it."
fi

.venv/bin/python -m pip install --upgrade pip -q
echo "Installing requirements-serve.txt (about 100 MB) ..."
.venv/bin/python -m pip install -r requirements-serve.txt
.venv/bin/python -c "import numpy, onnxruntime, fastapi, streamlit; print('OK numpy', numpy.__version__, '| onnxruntime', onnxruntime.__version__, '| streamlit', streamlit.__version__)"

cat <<'EOF'

============================================================
Done. Next steps:
  bash run_web.sh   -> Web UI  http://localhost:8501
  bash run_api.sh   -> REST API http://127.0.0.1:8000/docs
  bash check.sh     -> self test (13 classes + 520-image gate)
============================================================
EOF