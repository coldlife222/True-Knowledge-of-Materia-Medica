"""饮片性状知识库与品质异常初筛（启发式，仅作提示）。

设计要点：
- 知识库只读，进程内以 `lru_cache` 缓存，避免每次请求重复读盘与解析 JSON；
- 图像质检与品质初筛为纯函数，无全局状态，输出仅依赖输入像素；
- 阈值与《说明书》/`metrics.json` 口径一致，修改任一阈值前请同步更新文档与测试。
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KB_PATH = os.path.join(ROOT, "knowledge", "herbs.json")

# 图像质量阈值
MIN_SIDE_PX = 180
BLUR_LAPLACIAN_VAR = 35.0
DARK_MEAN_LUMA = 45.0
BRIGHT_MEAN_LUMA = 225.0
# 品质异常初筛阈值（在 520 张测试图上标定：提示率约 10.4%）
DARK_RATIO_THRESHOLD = 0.32
SAT_MEAN_THRESHOLD = 140.0
GRAY_WHITE_RATIO_THRESHOLD = 0.02
LAP_RATIO_THRESHOLD = 3000.0
LAP_DARK_RATIO_THRESHOLD = 0.25

DISCLAIMER_QUALITY = "品质初筛仅依据图像色泽与纹理给出提示，不能替代理化检验与执业药师判断。"


@lru_cache(maxsize=1)
def load_kb() -> dict[str, Any]:
    """加载知识库（只读缓存）。文件缺失或损坏时抛出清晰异常。"""
    if not os.path.exists(KB_PATH):
        raise FileNotFoundError(f"知识库文件不存在：{KB_PATH}")
    with open(KB_PATH, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data.get("herbs"), dict) or not data["herbs"]:
        raise ValueError(f"知识库结构不合法：{KB_PATH}")
    return data


def clear_cache() -> None:
    """测试或热更新知识库后调用。"""
    load_kb.cache_clear()


def get_herb(name: str) -> dict[str, Any] | None:
    """按类别中文名取知识条目；不存在返回 None。"""
    if not isinstance(name, str) or not name:
        return None
    return load_kb()["herbs"].get(name)


def _to_rgb_array(pil_img: Image.Image) -> np.ndarray:
    if not isinstance(pil_img, Image.Image):
        raise TypeError("pil_img 必须为 PIL.Image.Image")
    return np.asarray(pil_img.convert("RGB"), dtype=np.uint8)


def image_quality(pil_img: Image.Image) -> tuple[bool, list[str], dict[str, float | int]]:
    """图像质量检测：清晰度、亮度、分辨率。返回 (可识别?, 提示列表, 指标)。"""
    rgb = _to_rgb_array(pil_img)
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_l = float(gray.mean())
    hints: list[str] = []
    ok = True
    if min(h, w) < MIN_SIDE_PX:
        ok = False
        hints.append("图像分辨率过低（建议边长≥300像素），请靠近饮片重新拍摄")
    if lap_var < BLUR_LAPLACIAN_VAR:
        ok = False
        hints.append("图像模糊（清晰度不足），请对焦后重拍")
    if mean_l < DARK_MEAN_LUMA:
        ok = False
        hints.append("图像过暗，请在自然光或白光下补光拍摄")
    if mean_l > BRIGHT_MEAN_LUMA:
        ok = False
        hints.append("图像过曝，请避开强反光后重拍")
    return ok, hints, {
        "width": int(w),
        "height": int(h),
        "laplacian_var": round(lap_var, 1),
        "mean_brightness": round(mean_l, 1),
    }


def quality_hint(pil_img: Image.Image) -> dict[str, Any]:
    """品质异常初筛：基于 HSV 颜色与纹理的启发式提示，不构成质量结论。"""
    rgb = _to_rgb_array(pil_img)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    s_ch, v_ch = hsv[..., 1], hsv[..., 2]
    dark_ratio = float((v_ch < 55).mean())
    gray_white_ratio = float(((s_ch < 30) & (v_ch > 190)).mean())
    sat_mean = float(s_ch.mean())
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    hints: list[str] = []
    score = 0
    if dark_ratio > DARK_RATIO_THRESHOLD:
        hints.append(f"暗色斑块占比较高（{dark_ratio:.0%}），需留意霉变、泛油或焦斑")
        score += 1
    if sat_mean > SAT_MEAN_THRESHOLD and gray_white_ratio < GRAY_WHITE_RATIO_THRESHOLD:
        hints.append("颜色饱和度过高，可能经过染色或硫熏，建议核对来源")
        score += 1
    if lap_var > LAP_RATIO_THRESHOLD and dark_ratio > LAP_DARK_RATIO_THRESHOLD:
        hints.append("纹理粗糙且暗斑偏多，需留意虫蛀或裂隙")
        score += 1
    if not hints:
        hints.append("未见明显色泽与纹理异常（仅基于图像的初筛提示）")
    return {
        "level": "注意" if score > 0 else "正常",
        "hints": hints,
        "metrics": {
            "dark_pixel_ratio": round(dark_ratio, 4),
            "gray_white_ratio": round(gray_white_ratio, 4),
            "mean_saturation": round(sat_mean, 1),
            "laplacian_var": round(lap_var, 1),
        },
        "disclaimer": DISCLAIMER_QUALITY,
    }
