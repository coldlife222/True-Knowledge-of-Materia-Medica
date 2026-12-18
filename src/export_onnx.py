"""导出 ONNX 并校验数值一致性、测量 ONNX Runtime CPU 时延。

用法：
    python src/export_onnx.py --run_dir outputs/mbv3_large_pair --out models/mbv3_large.onnx
"""
import argparse
import json
import os
import time

import numpy as np
import onnxruntime as ort
import torch

from model import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", default="models/model.onnx")
    args = ap.parse_args()

    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    ckpt = torch.load(os.path.join(args.run_dir, "best.pt"), map_location="cpu", weights_only=False)
    size = int(ckpt["input_size"])
    model = build_model(ckpt["arch"], ckpt["num_classes"], pretrained=False).eval()
    model.load_state_dict(ckpt["model_state"])

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    dummy = torch.randn(1, 3, size, size)
    torch.onnx.export(
        model, dummy, args.out,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=13, do_constant_folding=True,
        dynamo=False, external_data=False,
    )

    # 数值一致性校验
    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        pt_out = model(dummy).numpy()
    onnx_out = sess.run(None, {"input": dummy.numpy()})[0]
    max_diff = float(np.abs(pt_out - onnx_out).max())

    # 时延
    inp = {sess.get_inputs()[0].name: dummy.numpy()}
    sess.run(None, inp)
    t0 = time.perf_counter()
    for _ in range(30):
        sess.run(None, inp)
    lat = (time.perf_counter() - t0) / 30 * 1000

    meta = {
        "onnx_path": args.out,
        "size_mb": round(os.path.getsize(args.out) / 1024 / 1024, 2),
        "arch": ckpt["arch"], "input_size": size, "num_classes": ckpt["num_classes"],
        "classes": ckpt["classes"],
        "max_abs_diff_torch_vs_onnx": round(max_diff, 6),
        "latency_ms_cpu_batch1": round(lat, 2),
        "opset": 13,
    }
    with open(os.path.join(args.run_dir, "onnx_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()