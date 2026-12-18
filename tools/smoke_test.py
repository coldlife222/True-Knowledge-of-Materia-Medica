"""端到端冒烟：每个类别取 1 张测试图，走完 解码→质检→识别→知识检索→初筛 全链路。

用法：python tools/smoke_test.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from image_io import decode_image
from knowledge_base import get_herb, image_quality, quality_hint
from predictor import Predictor


def main() -> int:
    t0 = time.perf_counter()
    pred = Predictor()
    rows = []
    for cls in pred.classes:
        files = sorted((ROOT / "data" / "herb13" / "test" / cls).glob("*.jpg"))
        if not files:
            print(f"[FAIL] 缺少类别 {cls} 的测试图")
            return 1
        img, meta = decode_image(files[0].read_bytes())
        ok, hints, _ = image_quality(img)
        res = pred.predict(img, topk=3)
        herb = get_herb(res["top1"])
        q = quality_hint(img)
        if herb is None:
            print(f"[FAIL] 知识库缺少 {res['top1']}")
            return 1
        rows.append((cls, res["top1"], res["top1_prob"], res["rejected"], ok, q["level"], res["latency_ms"]))
    print(f"{'真实':<6}{'Top-1':<6}{'校准置信度':<10}{'拒识':<6}{'质检':<6}{'初筛':<6}{'时延ms':<8}")
    for cls, top1, p, rej, ok, ql, ms in rows:
        print(f"{cls:<6}{top1:<6}{p:<12.4f}{str(rej):<8}{str(ok):<8}{ql:<8}{ms:<8.2f}")
    print(f"\nsmoke OK：{len(rows)}/13 类端到端通过，{time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
