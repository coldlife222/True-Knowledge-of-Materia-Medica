#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then echo "[ERROR] .venv not found. Run: bash install.sh"; exit 1; fi
echo "[1/2] Smoke test on 13 classes ..."
.venv/bin/python tools/smoke_test.py
echo
echo "[2/2] ONNX gate on 520 test images ..."
.venv/bin/python tools/verify_onnx.py
echo
echo "Self-check finished. Two PASS = environment OK."