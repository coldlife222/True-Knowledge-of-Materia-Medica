"""运行配置：全部可通过环境变量（BENCAO_ 前缀）覆盖，不写死在代码里。"""
from __future__ import annotations

import os
from dataclasses import dataclass


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:  # 配置错误应尽早暴露
        raise ValueError(f"环境变量 {name} 必须为整数，当前值：{raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    """服务配置快照。默认值对应仓库内已训练的 13 类模型。"""

    app_name: str = "本草识真 · 中药饮片智能识别与品质初筛 API"
    version: str = "1.1.0"
    onnx_path: str = "models/model.onnx"
    run_dir: str = "outputs/mbv3_large_pair"
    # 输入安全边界
    max_upload_bytes: int = 8 * 1024 * 1024
    max_image_pixels: int = 30_000_000
    min_image_side: int = 48
    allowed_formats: tuple[str, ...] = ("JPEG", "PNG", "WEBP")
    max_topk: int = 5
    # 推理与并发
    warmup: bool = True
    intra_op_threads: int = 0  # 0 表示交给 ONNX Runtime 自动选择
    max_concurrency: int = 2
    # 可观测性
    log_level: str = "INFO"
    log_json: bool = True
    # 跨域：默认不允许浏览器跨域，通过 BENCAO_CORS_ORIGINS 逗号分隔配置
    cors_origins: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """配置边界校验：错误配置在进程启动时立即暴露，而不是等到处理请求才失败。"""
        if self.max_upload_bytes < 1024:
            raise ValueError("max_upload_bytes 必须 ≥ 1024")
        if self.max_image_pixels < 1024:
            raise ValueError("max_image_pixels 必须 ≥ 1024")
        if self.min_image_side < 8:
            raise ValueError("min_image_side 必须 ≥ 8")
        if not 1 <= self.max_topk <= 10:
            raise ValueError("max_topk 必须在 [1, 10] 内")
        if not 1 <= self.max_concurrency <= 64:
            raise ValueError("max_concurrency 必须在 [1, 64] 内")
        if not 0 <= self.intra_op_threads <= 64:
            raise ValueError("intra_op_threads 必须在 [0, 64] 内")

    @classmethod
    def from_env(cls) -> Settings:
        origins = tuple(o.strip() for o in os.getenv("BENCAO_CORS_ORIGINS", "").split(",") if o.strip())
        return cls(
            onnx_path=os.getenv("BENCAO_ONNX_PATH", cls.onnx_path),
            run_dir=os.getenv("BENCAO_RUN_DIR", cls.run_dir),
            max_upload_bytes=_env_int("BENCAO_MAX_UPLOAD_BYTES", cls.max_upload_bytes),
            max_image_pixels=_env_int("BENCAO_MAX_IMAGE_PIXELS", cls.max_image_pixels),
            min_image_side=_env_int("BENCAO_MIN_IMAGE_SIDE", cls.min_image_side),
            max_topk=_env_int("BENCAO_MAX_TOPK", cls.max_topk),
            warmup=_env_bool("BENCAO_WARMUP", cls.warmup),
            intra_op_threads=_env_int("BENCAO_INTRA_OP_THREADS", cls.intra_op_threads),
            max_concurrency=_env_int("BENCAO_MAX_CONCURRENCY", cls.max_concurrency),
            log_level=os.getenv("BENCAO_LOG_LEVEL", cls.log_level),
            log_json=_env_bool("BENCAO_LOG_JSON", cls.log_json),
            cors_origins=origins,
        )
