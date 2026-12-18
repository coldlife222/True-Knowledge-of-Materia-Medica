"""本草识真 · Streamlit 前端（手机浏览器可访问，生产化版本）。

启动：
    streamlit run src/app.py --server.port 8501 --server.address 0.0.0.0
特性：
    - 所有上传统一经 image_io.decode_image 做大小/格式/像素安全校验；
    - 模型按 (run_dir, onnx_path, tau) 缓存，切换配置自动重建；
    - 全链路异常兜底，界面只展示可读提示，不出现堆栈。
"""
from __future__ import annotations

import html
import logging
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from errors import AppError  # noqa: E402
from image_io import decode_image  # noqa: E402
from knowledge_base import get_herb, image_quality, quality_hint  # noqa: E402
from logging_setup import setup_logging  # noqa: E402
from predictor import Predictor  # noqa: E402
from settings import Settings  # noqa: E402

settings = Settings.from_env()
setup_logging(settings.log_level, settings.log_json)
logger = logging.getLogger("bencao.app")

st.set_page_config(page_title="本草识真 · 中药饮片智能识别", page_icon="🌿", layout="centered")

st.markdown("""
<style>
.big-title {font-size: 30px; font-weight: 700; color: #1f4d36; margin-bottom: 2px;}
.sub-title {color: #666; margin-bottom: 14px;}
.card {border: 1px solid #dfe8e2; border-radius: 12px; padding: 14px 16px; background: #f8fbf9; margin-bottom: 12px;}
.warn {border: 1px solid #e8c97a; background: #fff9e8; border-radius: 12px; padding: 12px 16px; margin-bottom: 12px;}
.ok {color: #1f7a4d; font-weight: 700;}
.bar-wrap {background:#eef3ef; border-radius: 8px; height: 20px; width: 100%; margin: 3px 0 10px 0;}
.bar {background: linear-gradient(90deg,#2f8f5b,#7cc79a); height: 20px; border-radius: 8px; color:#fff; font-size:12px; line-height:20px; text-align:right; padding-right:6px; box-sizing: border-box;}
.small {font-size: 12px; color: #777;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="big-title">本草识真 · 中药饮片智能识别与品质初筛</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">拍照即识 · 识之有据 · 疑则转人（结果仅供参考，不作为用药依据）</div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner="正在加载识别模型…")
def load_predictor(run_dir: str, onnx_path: str, tau_override: float | None) -> Predictor:
    return Predictor(
        onnx_path=onnx_path,
        run_dir=run_dir,
        tau_override=tau_override,
        warmup=settings.warmup,
        intra_op_threads=settings.intra_op_threads,
    )


with st.sidebar:
    st.header("设置")
    run_dir = st.text_input("校准结果目录", settings.run_dir)
    onnx_path = st.text_input("ONNX 模型路径", settings.onnx_path)
    use_tau = st.checkbox("手动覆盖拒识阈值 τ", value=False)
    tau_val = st.slider("拒识阈值 τ（最大校准概率低于该值则拒识）", 0.0, 0.99, 0.60, 0.01) if use_tau else None
    st.caption("阈值来源于验证集温度缩放校准（calibration.json）")

try:
    pred = load_predictor(run_dir.strip(), onnx_path.strip(), float(tau_val) if use_tau and tau_val is not None else None)
except AppError as exc:
    st.error(f"模型未就绪：{exc.message}")
    st.stop()
except Exception as exc:  # 配置错误等
    logger.exception("predictor_init_failed")
    st.error(f"模型加载失败：{exc}")
    st.stop()

with st.sidebar:
    info = pred.info()
    st.divider()
    st.caption(f"模型：{info['arch']} ｜ 输入 {info['input_size']}×{info['input_size']} ｜ {info['num_classes']} 类")
    st.caption(f"ONNX {info['size_mb']} MB ｜ T={info['temperature_T']} ｜ τ={info['reject_tau']}")
    st.caption("支持类别：" + "、".join(pred.classes))

src = st.radio("选择图像来源", ["上传图片", "手机拍照"], horizontal=True)
img_file = st.file_uploader("上传饮片照片（jpg / png / webp）", type=["jpg", "jpeg", "png", "webp"]) if src == "上传图片" \
    else st.camera_input("拍摄饮片照片")

if img_file is None:
    st.info("请上传或拍摄一张饮片照片（建议：光线均匀、背景干净、饮片占画面主体）。\n\n"
            "当前模型支持类别：" + "、".join(pred.classes))
    st.stop()

try:
    raw = img_file.getvalue() if hasattr(img_file, "getvalue") else img_file.read()
    img, meta = decode_image(
        raw,
        max_bytes=settings.max_upload_bytes,
        max_pixels=settings.max_image_pixels,
        min_side=settings.min_image_side,
        allowed_formats=settings.allowed_formats,
    )
except AppError as exc:
    st.error(f"图片无法处理：{exc.message}")
    st.stop()

st.image(img, caption=f"输入图像 ｜ {meta.format} ｜ {meta.width}×{meta.height} ｜ {meta.bytes / 1024:.0f} KB", use_container_width=True)

# 1) 图像质量检测
ok, hints, qm = image_quality(img)
if not ok:
    st.markdown('<div class="warn"><b>图像质量未通过：</b>' + "；".join(hints) + "</div>", unsafe_allow_html=True)
else:
    st.markdown(f'<div class="card small">图像质检通过 ｜ 清晰度 {qm["laplacian_var"]} ｜ 平均亮度 {qm["mean_brightness"]}</div>',
                unsafe_allow_html=True)

# 2) 识别
try:
    res = pred.predict(img, topk=3)
except Exception:
    logger.exception("predict_failed")
    st.error("识别服务暂时不可用，请稍后重试或转人工复核。")
    st.stop()

if res["rejected"]:
    st.markdown(f'<div class="warn"><b>⚠ 结果不确定（已触发拒识）</b><br>'
                f'最大校准置信度 {res["top1_prob"]:.1%} 低于阈值 τ={res["tau"]}。'
                f'建议：补充光照后重拍，或转人工复核。以下结果仅供参考。</div>', unsafe_allow_html=True)
else:
    st.success(f"识别结果（Top-1）：**{res['top1']}** ｜ 校准置信度 {res['top1_prob']:.1%}")

st.markdown("**Top-3 识别概率**")
for item in res["topk"]:
    w = int(max(2, min(item["cal_prob"] * 100, 100)))
    st.markdown(
        f'<div style="display:flex;justify-content:space-between;font-size:15px;">'
        f'<span>{item["name"]}</span><span>{item["cal_prob"]:.1%}</span></div>'
        f'<div class="bar-wrap"><div class="bar" style="width:{w}%;">{"" if w < 22 else " "}</div></div>',
        unsafe_allow_html=True)

# 3) 知识增强
herb = get_herb(res["top1"])
if herb:
    st.markdown("### 📖 性状鉴别要点")
    traits = herb.get("traits") or []
    st.markdown('<div class="card">'
                f'<b>{html.escape(str(res["top1"]))}</b>（{html.escape(str(herb.get("pinyin", "")))}）｜ {html.escape(str(herb.get("category", "")))}<br>'
                f'<b>性味归经：</b>{html.escape(str(herb.get("nature", "—")))}<br>'
                f'<b>功效：</b>{html.escape(str(herb.get("efficacy", "—")))}<br><b>性状：</b><br>' +
                "".join(f"· {html.escape(str(t))}<br>" for t in traits) +
                f'<br><span class="small">来源：{html.escape(str(herb.get("source", "—")))}（人工核对）</span></div>', unsafe_allow_html=True)
    if herb.get("confusable"):
        st.markdown("### 🔍 易混品对比提示")
        st.markdown(f'<div class="card">{html.escape(str(herb["confusable"]))}</div>', unsafe_allow_html=True)
    if herb.get("quality_tips"):
        st.markdown(f'<div class="card"><b>品质养护提示：</b>{html.escape(str(herb["quality_tips"]))}</div>', unsafe_allow_html=True)

# 4) 品质异常初筛（提示级）
q = quality_hint(img)
st.markdown("### 🧪 品质异常初筛提示（仅作提示）")
st.markdown(f'<div class="{"warn" if q["level"]=="注意" else "card"}"><b>初筛提示等级：{html.escape(str(q["level"]))}</b><br>' +
            "".join(f"· {html.escape(str(h))}<br>" for h in q["hints"]) +
            f'<span class="small">{html.escape(str(q["disclaimer"]))}</span></div>', unsafe_allow_html=True)

# 5) 诊断信息
with st.expander("模型与校准信息"):
    st.write({
        "temperature_T": res["temperature"],
        "reject_tau": res["tau"],
        "raw_top1_prob": res["top1_raw_prob"],
        "calibrated_top1_prob": res["top1_prob"],
        "rejected": res["rejected"],
        "latency_ms": res.get("latency_ms"),
        "onnx": info["onnx_path"],
        "size_mb": info["size_mb"],
    })
    st.json(res["topk"])

st.markdown('<div class="small">免责声明：系统仅提供中药饮片性状鉴别的教学与辅助参考，不替代执业药师审核、理化检验及临床决策。'
            '数据与知识来源：Chinese Herbal Medicine 公开数据集（Apache-2.0）、《中国药典》2020年版一部。</div>',
            unsafe_allow_html=True)
