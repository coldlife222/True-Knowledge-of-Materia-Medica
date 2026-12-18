"""发布门禁：在固定 520 张测试集上复算 ONNX 推理指标，并与 outputs/mbv3_large_pair/metrics.json 对齐。

用法：
    python tools/verify_onnx.py
退出码 0 表示一致；非 0 表示模型/校准参数/数据与实验记录不一致，禁止发布。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from predictor import Predictor  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="ONNX 导出模型一致性校验（发布门禁）")
    ap.add_argument("--data", default=str(ROOT / "data" / "herb13" / "test"))
    ap.add_argument("--metrics", default=str(ROOT / "outputs" / "mbv3_large_pair" / "metrics.json"))
    ap.add_argument("--onnx", default=str(ROOT / "models" / "model.onnx"))
    ap.add_argument("--run-dir", default="outputs/mbv3_large_pair")
    ap.add_argument("--tol", type=float, default=1e-4, help="指标允许误差（默认 1e-4，约 0.05 张图）")
    args = ap.parse_args()

    pred = Predictor(onnx_path=args.onnx, run_dir=args.run_dir, warmup=True)
    ref = json.loads(Path(args.metrics).read_text(encoding="utf-8"))["test"]
    data_dir = Path(args.data)
    total = correct_top1 = correct_top3 = rejected = correct_when_kept = 0
    latencies: list[float] = []
    t0 = time.perf_counter()
    for cls in pred.classes:
        files = sorted((data_dir / cls).glob("*.jpg"))
        if not files:
            print(f"[FAIL] 测试目录缺少类别：{cls}", file=sys.stderr)
            return 2
        for fp in files:
            from PIL import Image

            with Image.open(fp) as im:
                res = pred.predict(im.convert("RGB"), topk=3)
            total += 1
            names = [x["name"] for x in res["topk"]]
            hit = names[0] == cls
            correct_top1 += int(hit)
            correct_top3 += int(cls in names)
            latencies.append(res["latency_ms"])
            if res["rejected"]:
                rejected += 1
            elif hit:
                correct_when_kept += 1
    wall = time.perf_counter() - t0
    kept = total - rejected
    calc = {
        "n": total,
        "top1": round(correct_top1 / total, 4),
        "top3": round(correct_top3 / total, 4),
        "coverage": round(kept / total, 4),
        "reject_rate": round(rejected / total, 4),
        "selective_acc": round(correct_when_kept / kept, 4) if kept else 0.0,
    }
    lat_sorted = sorted(latencies)
    p50 = lat_sorted[len(lat_sorted) // 2]
    p95 = lat_sorted[int(len(lat_sorted) * 0.95)]
    ok = (
        calc["n"] == ref["n"]
        and abs(calc["top1"] - ref["top1"]) <= args.tol
        and abs(calc["top3"] - ref["top3"]) <= args.tol
        and abs(calc["coverage"] - ref["coverage"]) <= args.tol
        and abs(calc["selective_acc"] - ref["selective_acc"]) <= args.tol
    )
    print(json.dumps({
        "gate": "PASS" if ok else "FAIL",
        "onnx": pred.info(),
        "computed": calc,
        "reference": {k: ref[k] for k in ("n", "top1", "top3", "coverage", "reject_rate", "selective_acc")},
        "latency_ms": {"p50": round(p50, 2), "p95": round(p95, 2), "wall_s": round(wall, 1)},
    }, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
