import io

import pytest
from PIL import Image

from errors import InvalidImageError, PayloadTooLargeError, UnsupportedMediaTypeError
from image_io import decode_image


def test_decode_valid_jpeg(sample_image_path):
    img, meta = decode_image(sample_image_path.read_bytes())
    assert img.mode == "RGB"
    assert meta.format == "JPEG"
    assert meta.width >= 48 and meta.height >= 48
    assert meta.bytes > 0


def test_rgba_png_converted_to_rgb():
    buf = io.BytesIO()
    Image.new("RGBA", (128, 128), (10, 200, 30, 128)).save(buf, format="PNG")
    img, meta = decode_image(buf.getvalue())
    assert img.mode == "RGB" and meta.format == "PNG"


def test_empty_payload_rejected():
    with pytest.raises(InvalidImageError):
        decode_image(b"")


def test_random_bytes_rejected():
    with pytest.raises(InvalidImageError):
        decode_image(b"this is definitely not an image")


def test_truncated_jpeg_rejected(sample_image_path):
    with pytest.raises(InvalidImageError):
        decode_image(sample_image_path.read_bytes()[:120])


def test_tiny_image_rejected():
    buf = io.BytesIO()
    Image.new("RGB", (20, 20), (128, 128, 128)).save(buf, format="JPEG")
    with pytest.raises(InvalidImageError):
        decode_image(buf.getvalue())


def test_unsupported_format_rejected():
    buf = io.BytesIO()
    Image.new("RGB", (200, 200), (128, 128, 128)).save(buf, format="BMP")
    with pytest.raises(UnsupportedMediaTypeError):
        decode_image(buf.getvalue())


def test_oversize_bytes_rejected(sample_image_path):
    data = sample_image_path.read_bytes()
    with pytest.raises(PayloadTooLargeError):
        decode_image(data, max_bytes=100)


def test_oversize_pixels_rejected(sample_image_path):
    data = sample_image_path.read_bytes()
    with pytest.raises(PayloadTooLargeError):
        decode_image(data, max_pixels=100)


def test_webp_supported_if_available():
    buf = io.BytesIO()
    try:
        Image.new("RGB", (128, 128), (100, 120, 90)).save(buf, format="WEBP")
    except Exception:
        pytest.skip("当前 Pillow 未编译 WEBP 支持")
    img, meta = decode_image(buf.getvalue())
    assert meta.format == "WEBP" and img.size == (128, 128)
