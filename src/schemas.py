"""API 数据契约（Pydantic v2）。响应字段与 OpenAPI 文档由模型自动生成。"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TopKItem(BaseModel):
    name: str = Field(..., description="饮片类别名称")
    prob: float = Field(..., ge=0, le=1, description="原始 softmax 概率")
    cal_prob: float = Field(..., ge=0, le=1, description="温度缩放后的校准概率")


class RecognitionResult(BaseModel):
    topk: list[TopKItem]
    top1: str
    top1_prob: float
    top1_raw_prob: float
    rejected: bool = Field(..., description="最大校准概率低于 τ 时为 True，建议重拍或转人工")
    tau: float
    temperature: float
    latency_ms: float = Field(..., ge=0, description="单张预处理+推理+后处理耗时（毫秒，CPU）")


class QualityCheck(BaseModel):
    passed: bool
    hints: list[str]
    metrics: dict[str, Any]


class KnowledgeOut(BaseModel):
    model_config = ConfigDict(extra="allow")
    category: str | None = None
    traits: list[str] | str | None = None
    confusable: str | None = None
    efficacy: str | None = None
    source: str | None = None


class QualityHint(BaseModel):
    level: str
    hints: list[str]
    metrics: dict[str, Any]
    disclaimer: str


class ImageInfo(BaseModel):
    format: str
    width: int
    height: int
    bytes: int


class ModelInfo(BaseModel):
    arch: str
    input_size: int
    num_classes: int
    onnx_path: str
    size_mb: float
    providers: list[str]
    temperature_T: float
    reject_tau: float


class PredictResponse(BaseModel):
    ok: bool = Field(..., description="图像质量是否通过；与识别是否拒识无关")
    request_id: str
    image: ImageInfo
    quality_check: QualityCheck
    recognition: RecognitionResult
    knowledge: KnowledgeOut
    quality_hint: QualityHint
    disclaimer: str
    model: ModelInfo


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool
    classes: int | None = None
    tau: float | None = None
    temperature: float | None = None
    input_size: int | None = None


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str
    detail: dict[str, Any] | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody
