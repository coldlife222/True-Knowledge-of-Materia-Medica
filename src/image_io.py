"""安全图像解码：限制字节数、像素数、格式与边长，自动纠正 EXIF 方向。

所有入口（API / 前端 / 脚本）统一调用 `decode_image`，不直接信任上传内容。
"""
from __future__ import annotations

import io
from dataclasses import asdict, dataclass

from PIL import Image, ImageOps, UnidentifiedImageError

from errors import (
    InvalidImageError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)

# PIL 自带解压炸弹阈值之外再加一道项目级上限（由 settings 传入）
ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")


@dataclass(frozen=True)
class ImageMeta:
    format: str
    width: int
    height: int
    bytes: int

    def to_dict(self) -> dict:
        return asdict(self)


def decode_image(
    data: bytes,
    *,
    max_bytes: int = 8 * 1024 * 1024,
    max_pixels: int = 30_000_000,
    min_side: int = 48,
    allowed_formats: tuple[str, ...] = ALLOWED_FORMATS,
) -> tuple[Image.Image, ImageMeta]:
    """把上传字节解码为 RGB 图像；任何不合规输入都抛出带错误码的 AppError。"""
    if not data:
        raise InvalidImageError("上传内容为空")
    if len(data) > max_bytes:
        raise PayloadTooLargeError(
            f"图片大小 {len(data) / 1024 / 1024:.1f} MB 超过上限 {max_bytes / 1024 / 1024:.1f} MB",
            detail={"max_bytes": max_bytes, "received_bytes": len(data)},
        )

    # 第一遍：只读文件头，判断格式与真实尺寸（不解析像素）
    try:
        with Image.open(io.BytesIO(data)) as head:
            fmt = (head.format or "").upper()
            width, height = head.size
    except UnidentifiedImageError as exc:
        raise InvalidImageError("无法识别的文件格式，请上传 JPG / PNG / WEBP 图片") from exc
    except Image.DecompressionBombError as exc:
        raise InvalidImageError("图片像素数过大，已拒绝解析") from exc
    except OSError as exc:
        raise InvalidImageError("图片文件已损坏或无法读取") from exc

    if fmt not in allowed_formats:
        raise UnsupportedMediaTypeError(
            f"不支持的图片格式：{fmt or '未知'}（仅支持 {' / '.join(allowed_formats)}）",
            detail={"format": fmt, "allowed": list(allowed_formats)},
        )
    if width * height > max_pixels:
        raise PayloadTooLargeError(
            f"图片分辨率 {width}×{height} 超过像素上限 {max_pixels}",
            detail={"width": width, "height": height, "max_pixels": max_pixels},
        )
    if min(width, height) < min_side:
        raise InvalidImageError(
            f"图片尺寸 {width}×{height} 过小（最短边需 ≥ {min_side} 像素）",
            detail={"width": width, "height": height, "min_side": min_side},
        )

    # 第二遍：完整校验 + 解码 + 纠正 EXIF 方向
    try:
        with Image.open(io.BytesIO(data)) as raw:
            raw.verify()
        with Image.open(io.BytesIO(data)) as raw:
            img = ImageOps.exif_transpose(raw)
            img = img.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidImageError("图片文件已损坏或无法解码") from exc

    meta = ImageMeta(format=fmt, width=img.width, height=img.height, bytes=len(data))
    return img, meta
