"""本草识真 · FastAPI 推理服务（生产化实现）。

启动：
    uvicorn src.api:app --host 0.0.0.0 --port 8000
接口：
    GET  /health       存活探针（进程存活即 200）
    GET  /ready        就绪探针（模型已加载返回 200，否则 503）
    POST /predict      兼容入口（multipart/form-data，字段 file，可选 query topk）
    POST /v1/predict   版本化入口，语义同上
设计：
    - lifespan 预加载模型并预热，避免首请求抖动；
    - 统一错误信封 {"error": {"code","message","request_id"}}，不泄露内部堆栈；
    - 上传流式限量读取、格式/像素/边长校验（image_io.decode_image）；
    - 请求 ID 透传（X-Request-ID）、结构化访问日志、并发闸门与线程池推理；
    - 推理与 I/O 解耦：CPU 推理放线程池，事件循环不被阻塞。
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import sys
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from errors import (  # noqa: E402
    AppError,
    ModelNotReadyError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)
from image_io import decode_image  # noqa: E402
from knowledge_base import get_herb, image_quality, quality_hint  # noqa: E402
from logging_setup import request_id_var, setup_logging  # noqa: E402
from predictor import Predictor  # noqa: E402
from schemas import (  # noqa: E402
    ErrorResponse,
    HealthResponse,
    PredictResponse,
)
from settings import Settings  # noqa: E402

settings = Settings.from_env()
setup_logging(settings.log_level, settings.log_json)
logger = logging.getLogger("bencao.api")

DISCLAIMER = "本结果由人工智能模型生成，仅作学习与辅助参考，不构成诊断或质量检验结论。"
ALLOWED_CONTENT_TYPES = {
    "image/jpeg", "image/jpg", "image/png", "image/webp",
    "application/octet-stream",  # curl / 某些客户端默认类型，最终以文件头为准
}
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

_predictor: Predictor | None = None
_state: dict = {"ready": False, "error": None, "semaphore": None}


def get_predictor() -> Predictor:
    """进程级单例；首次调用加载模型（lifespan 会提前触发）。"""
    global _predictor
    if _predictor is None:
        _predictor = Predictor(
            onnx_path=settings.onnx_path,
            run_dir=settings.run_dir,
            warmup=settings.warmup,
            intra_op_threads=settings.intra_op_threads,
        )
    return _predictor


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    _state["semaphore"] = asyncio.Semaphore(max(1, settings.max_concurrency))
    t0 = time.perf_counter()
    try:
        p = get_predictor()
        _state["ready"] = True
        _state["error"] = None
        logger.info("model_loaded", extra={"extra_fields": {"info": p.info(), "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}})
    except Exception as exc:  # 模型缺失不阻止进程启动，/ready 暴露 503
        _state["ready"] = False
        _state["error"] = str(exc)
        logger.error("model_load_failed", extra={"extra_fields": {"error": str(exc)}})
    yield
    logger.info("service_shutdown")
    _state["ready"] = False


app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description="中药饮片细粒度识别（ONNX Runtime CPU）＋置信度校准与拒识＋药典性状知识输出＋品质异常初筛提示。仅作教学与辅助参考。",
    lifespan=lifespan,
    responses={400: {"model": ErrorResponse}, 413: {"model": ErrorResponse}, 415: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID", "X-Process-Time-Ms"],
    )


def _error_response(code: str, message: str, status: int, detail: dict | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "request_id": request_id_var.get(), "detail": detail}},
    )


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("X-Request-ID", "")
    if not _REQUEST_ID_RE.match(rid or ""):
        rid = uuid.uuid4().hex[:16]
    token = request_id_var.set(rid)
    t0 = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = rid
        response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - t0) * 1000:.1f}"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response
    finally:
        cost_ms = round((time.perf_counter() - t0) * 1000, 1)
        logger.info(
            "http_request",
            extra={"extra_fields": {"method": request.method, "path": request.url.path, "status": status, "cost_ms": cost_ms, "request_id": rid}},
        )
        request_id_var.reset(token)


@app.exception_handler(AppError)
async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
    return _error_response(exc.code, exc.message, exc.http_status, exc.detail)


@app.exception_handler(RequestValidationError)
async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    return _error_response("VALIDATION_ERROR", "请求参数不合法", 422, {"errors": jsonable_encoder(exc.errors()[:5])})


@app.exception_handler(Exception)
async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("unhandled_exception")
    return _error_response("INTERNAL_ERROR", "服务内部错误，请稍后重试", 500)


def _require_ready() -> Predictor:
    if not _state["ready"]:
        # 详细失败原因仅写日志，响应不暴露内部路径或堆栈
        raise ModelNotReadyError("模型尚未就绪，请稍后重试或联系管理员")
    return get_predictor()


def _get_semaphore() -> asyncio.Semaphore:
    sem = _state.get("semaphore")
    if sem is None:
        sem = asyncio.Semaphore(max(1, settings.max_concurrency))
        _state["semaphore"] = sem
    return sem


@app.get("/health", response_model=HealthResponse, tags=["ops"], summary="存活探针")
def health() -> dict:
    try:
        p = get_predictor() if _state["ready"] else None
    except Exception:
        p = None
    return {
        "status": "ok",
        "version": settings.version,
        "model_loaded": bool(_state["ready"]),
        "classes": len(p.classes) if p else None,
        "tau": round(p.tau, 3) if p else None,
        "temperature": round(p.T, 3) if p else None,
        "input_size": p.input_size if p else None,
    }


@app.get("/ready", response_model=HealthResponse, tags=["ops"], summary="就绪探针")
def ready() -> JSONResponse | dict:
    if not _state["ready"]:
        return JSONResponse(status_code=503, content={"status": "not_ready", "version": settings.version, "model_loaded": False})
    p = get_predictor()
    return {
        "status": "ready",
        "version": settings.version,
        "model_loaded": True,
        "classes": len(p.classes),
        "tau": round(p.tau, 3),
        "temperature": round(p.T, 3),
        "input_size": p.input_size,
    }


async def _read_upload(file: UploadFile) -> bytes:
    """流式读取并限量，防止超大请求占满内存。"""
    limit = settings.max_upload_bytes
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise PayloadTooLargeError(
                f"图片大小超过上限 {limit / 1024 / 1024:.1f} MB",
                detail={"max_bytes": limit},
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _predict_sync(data: bytes, topk: int) -> dict:
    img, meta = decode_image(
        data,
        max_bytes=settings.max_upload_bytes,
        max_pixels=settings.max_image_pixels,
        min_side=settings.min_image_side,
        allowed_formats=settings.allowed_formats,
    )
    ok, hints, qm = image_quality(img)
    p = get_predictor()
    res = p.predict(img, topk=topk)
    herb = get_herb(res["top1"]) or {}
    return {
        "ok": bool(ok),
        "image": meta.to_dict(),
        "quality_check": {"passed": bool(ok), "hints": hints, "metrics": qm},
        "recognition": res,
        "knowledge": {
            "category": herb.get("category"),
            "traits": herb.get("traits"),
            "confusable": herb.get("confusable"),
            "efficacy": herb.get("efficacy"),
            "source": herb.get("source"),
        },
        "quality_hint": quality_hint(img),
        "disclaimer": DISCLAIMER,
        "model": p.info(),
    }


async def _handle_predict(request: Request, file: UploadFile, topk: int) -> dict:
    _require_ready()
    ctype = (file.content_type or "").split(";")[0].strip().lower()
    if ctype and ctype not in ALLOWED_CONTENT_TYPES:
        raise UnsupportedMediaTypeError(
            f"不支持的 Content-Type：{ctype}（请使用 multipart/form-data 上传 JPG/PNG/WEBP）",
            detail={"content_type": ctype},
        )
    data = await _read_upload(file)
    async with _get_semaphore():
        result = await run_in_threadpool(_predict_sync, data, topk)
    result["request_id"] = request_id_var.get()
    return result


@app.post("/predict", response_model=PredictResponse, tags=["inference"], summary="饮片识别与知识输出（兼容入口）")
async def predict(
    request: Request,
    file: UploadFile = File(..., description="饮片照片（JPG/PNG/WEBP，≤ 8 MB）"),
    topk: int = Query(3, ge=1, le=settings.max_topk, description=f"返回前 K 个类别，默认 3，最大 {settings.max_topk}"),
) -> dict:
    return await _handle_predict(request, file, topk)


@app.post("/v1/predict", response_model=PredictResponse, tags=["inference"], summary="饮片识别与知识输出（版本化入口）")
async def predict_v1(
    request: Request,
    file: UploadFile = File(..., description="饮片照片（JPG/PNG/WEBP，≤ 8 MB）"),
    topk: int = Query(3, ge=1, le=settings.max_topk, description=f"返回前 K 个类别，默认 3，最大 {settings.max_topk}"),
) -> dict:
    return await _handle_predict(request, file, topk)
