"""推理封装：ONNX Runtime（CPU）+ 温度缩放 + 拒识阈值。

工程约束：
- 构造时校验 calibration.json 与 ONNX 输出维度一致，配置错误立即失败（fail fast）；
- `predict` 为线程安全的纯函数式调用（不修改实例状态），可在多线程/异步线程池中复用；
- 只依赖 onnxruntime / numpy / Pillow，不引入 PyTorch，保证服务镜像轻量。
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

from errors import InvalidImageError, ModelNotReadyError

logger = logging.getLogger(__name__)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class Predictor:
    """ONNX 推理器。默认加载仓库内 `models/model.onnx` 与方案模型校准参数。"""

    def __init__(
        self,
        onnx_path: str | None = None,
        run_dir: str = "outputs/mbv3_large_pair",
        tau_override: float | None = None,
        *,
        warmup: bool = True,
        intra_op_threads: int = 0,
    ) -> None:
        self.onnx_path = self._resolve(onnx_path or os.path.join("models", "model.onnx"))
        if not os.path.exists(self.onnx_path):
            raise ModelNotReadyError(
                f"未找到 ONNX 模型：{self.onnx_path}。请先运行 train.py → calibrate.py → export_onnx.py"
            )
        cal_path = self._resolve(os.path.join(run_dir, "calibration.json"))
        if not os.path.exists(cal_path):
            cal_path = self._resolve(os.path.join("models", "calibration.json"))
        if not os.path.exists(cal_path):
            raise ModelNotReadyError(f"未找到校准参数文件（{cal_path}）")
        self.calibration_path = cal_path
        with open(cal_path, encoding="utf-8") as f:
            cal = json.load(f)

        classes = cal.get("classes")
        if not isinstance(classes, list) or not classes or not all(isinstance(c, str) and c for c in classes):
            raise ModelNotReadyError("calibration.json 缺少合法的 classes 列表")
        if len(set(classes)) != len(classes):
            raise ModelNotReadyError("calibration.json classes 存在重复类别")
        self.classes: list[str] = list(classes)
        self.T = float(cal.get("temperature_T", 1.0))
        self.tau = float(cal.get("reject_tau", 0.0)) if tau_override is None else float(tau_override)
        self.input_size = int(cal.get("input_size", 160))
        self.arch = str(cal.get("arch", "unknown"))
        if not (math.isfinite(self.T) and 0.05 <= self.T <= 20.0):
            raise ModelNotReadyError(f"温度参数 T={self.T} 超出合理范围 [0.05, 20]")
        if not (math.isfinite(self.tau) and 0.0 <= self.tau <= 1.0):
            raise ModelNotReadyError(f"拒识阈值 τ={self.tau} 必须在 [0, 1] 内")
        if self.input_size < 32 or self.input_size > 1024:
            raise ModelNotReadyError(f"输入尺寸 {self.input_size} 不合理")

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_threads and intra_op_threads > 0:
            so.intra_op_num_threads = int(intra_op_threads)
        try:
            self.sess = ort.InferenceSession(self.onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
        except Exception as exc:  # onnxruntime 抛出多种底层异常，统一转成服务不可用
            raise ModelNotReadyError(f"ONNX 模型加载失败：{exc}") from exc
        inputs = self.sess.get_inputs()
        outputs = self.sess.get_outputs()
        if len(inputs) != 1 or len(outputs) < 1:
            raise ModelNotReadyError("ONNX 模型必须且只能有 1 个输入")
        self.input_name = inputs[0].name
        in_shape = inputs[0].shape
        if len(in_shape) != 4 or (isinstance(in_shape[1], int) and in_shape[1] != 3):
            raise ModelNotReadyError(f"ONNX 输入维度不合法：{in_shape}（应为 [N,3,H,W]）")
        for dim in in_shape[2:]:
            if isinstance(dim, int) and dim != self.input_size:
                raise ModelNotReadyError(
                    f"ONNX 输入尺寸 {in_shape[2:]} 与 calibration.json 的 input_size={self.input_size} 不一致"
                )
        out_shape = outputs[0].shape
        if isinstance(out_shape[-1], int) and out_shape[-1] != len(self.classes):
            raise ModelNotReadyError(
                f"模型输出维度 {out_shape[-1]} 与 calibration.json 类别数 {len(self.classes)} 不一致"
            )
        self._size_mb = round(os.path.getsize(self.onnx_path) / 1024 / 1024, 2)

        if warmup:
            self._warmup()

    @staticmethod
    def _resolve(path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(ROOT, path)

    def _warmup(self) -> None:
        """预热一次，避免首个真实请求承担构图/内存分配耗时。"""
        dummy = Image.new("RGB", (self.input_size, self.input_size), (128, 128, 128))
        self.predict(dummy, topk=1)

    def info(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "input_size": self.input_size,
            "num_classes": len(self.classes),
            "onnx_path": os.path.relpath(self.onnx_path, ROOT),
            "size_mb": self._size_mb,
            "providers": list(self.sess.get_providers()),
            "temperature_T": round(self.T, 4),
            "reject_tau": round(self.tau, 3),
        }

    def preprocess(self, pil_img: Image.Image) -> np.ndarray:
        if not isinstance(pil_img, Image.Image):
            raise InvalidImageError("输入必须为 PIL.Image.Image")
        img = pil_img.convert("RGB").resize((self.input_size, self.input_size), Image.BILINEAR)
        x = np.asarray(img, dtype=np.float32) / 255.0
        x = (x - MEAN) / STD
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None, ...], dtype=np.float32)

    @staticmethod
    def softmax(z: np.ndarray) -> np.ndarray:
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, pil_img: Image.Image, topk: int = 3) -> dict[str, Any]:
        if isinstance(topk, bool):
            raise ValueError("topk 必须为整数")
        topk = int(topk)
        if topk < 1 or topk > len(self.classes):
            raise ValueError(f"topk 必须在 1 到 {len(self.classes)} 之间，当前：{topk}")
        t0 = time.perf_counter()
        x = self.preprocess(pil_img)
        logits = self.sess.run(None, {self.input_name: x})[0]
        prob_raw = self.softmax(np.asarray(logits, dtype=np.float64))[0]
        prob_cal = self.softmax(np.asarray(logits, dtype=np.float64) / self.T)[0]
        order = np.argsort(-prob_cal, kind="stable")[:topk]
        topk_list = [
            {
                "name": self.classes[i],
                "prob": round(float(prob_raw[i]), 4),
                "cal_prob": round(float(prob_cal[i]), 4),
            }
            for i in order
        ]
        maxp = float(prob_cal[order[0]])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "topk": topk_list,
            "top1": self.classes[int(order[0])],
            "top1_prob": round(maxp, 4),
            "top1_raw_prob": round(float(prob_raw[order[0]]), 4),
            "rejected": bool(maxp < self.tau),
            "tau": round(self.tau, 3),
            "temperature": round(self.T, 3),
            "latency_ms": round(latency_ms, 2),
        }
