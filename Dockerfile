# 本草识真推理服务镜像（CPU，仅推理依赖，无需 PyTorch）
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    BENCAO_LOG_JSON=true

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-serve.txt ./
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src ./src
COPY knowledge ./knowledge
COPY models ./models
COPY outputs/mbv3_large_pair/calibration.json ./outputs/mbv3_large_pair/calibration.json

# 非 root 运行
RUN useradd --create-home --uid 10001 bencao && chown -R bencao:bencao /app
USER bencao

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=3).status==200 else 1)"

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
