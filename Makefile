.PHONY: install install-dev test verify api app smoke docker-build

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements-dev.txt

test:
	python -m pytest -q

verify:
	python tools/verify_onnx.py

api:
	uvicorn src.api:app --host 0.0.0.0 --port 8000

app:
	streamlit run src/app.py --server.address 0.0.0.0 --server.port 8501

smoke:
	python -m pytest tests/test_api.py -q && python tools/verify_onnx.py

docker-build:
	docker build -t bencaoshizhen:1.1.0 .
