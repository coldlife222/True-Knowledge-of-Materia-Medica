#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then echo "[ERROR] .venv not found. Run: bash install.sh"; exit 1; fi
if [ ! -f models/model.onnx ]; then echo "[ERROR] models/model.onnx missing. Keep the whole folder together."; exit 1; fi
echo "Web UI: http://localhost:8501  (Ctrl+C to stop)"
exec .venv/bin/python -m streamlit run src/app.py --server.address 0.0.0.0 --server.port 8501