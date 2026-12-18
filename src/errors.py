"""领域异常：统一映射为 API 错误码与 HTTP 状态码，避免把内部堆栈暴露给调用方。"""
from __future__ import annotations


class AppError(Exception):
    """业务异常基类。"""

    code = "APP_ERROR"
    http_status = 400

    def __init__(self, message: str, *, detail: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail or {}


class InvalidImageError(AppError):
    code = "INVALID_IMAGE"
    http_status = 400


class PayloadTooLargeError(AppError):
    code = "PAYLOAD_TOO_LARGE"
    http_status = 413


class UnsupportedMediaTypeError(AppError):
    code = "UNSUPPORTED_MEDIA_TYPE"
    http_status = 415


class ModelNotReadyError(AppError):
    code = "MODEL_NOT_READY"
    http_status = 503


class BusyError(AppError):
    code = "SERVER_BUSY"
    http_status = 503
