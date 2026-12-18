#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then echo "[ERROR] .venv not found. Run: bash install.sh"; exit 1; fi
echo "REST API: http://127.0.0.1:8000/docs  (Ctrl+C to stop)"
exec .venv/bin/python -m uvicorn src.api:app --host 127.0.0.1 --port 8000