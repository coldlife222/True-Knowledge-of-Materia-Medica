"""置信度校准（温度缩放）+ 拒识阈值选择 + 测试集评估。

用法：
    python src/calibrate.py --run_dir outputs/mbv3_large_pair

输出（写入 run_dir）：
    calibration.json     温度 T、拒识阈值 tau、验证集与测试集指标
    test_predictions.csv 测试集逐样本预测明细
    confusion_matrix.csv / confusion_matrix.png  混淆矩阵
    metrics.json         完整指标快照
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from dataset import HerbDataset, build_transforms, ensure_classes, scan_split
from model import build_model


def load_model(run_dir, device):
    ckpt = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    model = build_model(ckpt["arch"], ckpt["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt


@torch.no_grad()
def collect_logits(model, loader, device):
    logits, labels = [], []
    for x, y in loader:
        out = model(x.to(device)).cpu()
        logits.append(out)
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)


def fit_temperature(logits, labels):
    """在验证集上以 NLL 最小化为目标拟合温度 T（Guo et al., 2017）。"""
    T = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.LBFGS([T], lr=0.05, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / T.clamp(min=1e-3), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(T.detach().clamp(min=1e-3).item())


def ece(probs, labels, n_bins=15):
    conf, pred = probs.max(1).values, probs.argmax(1)
    acc = (pred == labels).float()
    e = 0.0
    for lo in np.linspace(0, 1, n_bins + 1)[:-1]:
        hi = lo + 1.0 / n_bins
        m = (conf >= lo) & (conf < hi) if hi < 1 else (conf >= lo) & (conf <= hi)
        if m.sum() > 0:
            e += m.float().mean().item() * abs(acc[m].mean().item() - conf[m].mean().item())
    return float(e)


def choose_tau(val_probs, val_labels, target_selective_acc=0.95):
    """选能保持“保留样本准确率≥目标”的最大覆盖率阈值 tau。"""
    conf, pred = val_probs.max(1).values, val_probs.argmax(1)
    correct = (pred == val_labels).float()
    best_tau, best_cov = 0.0, 0.0
    for t in np.arange(0.05, 0.995, 0.005):
        keep = conf >= float(t)
        cov = keep.float().mean().item()
        if cov <= 0 or cov < 0.55:
            continue
        sel_acc = correct[keep].mean().item()
        if sel_acc >= target_selective_acc and cov > best_cov:
            best_tau, best_cov = float(round(t, 3)), cov
    return best_tau, best_cov


def topk_acc(probs, labels, k):
    idx = probs.topk(min(k, probs.size(1)), dim=1).indices
    return float((idx == labels.unsqueeze(1)).any(dim=1).float().mean().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--target_selective_acc", type=float, default=0.95)
    args = ap.parse_args()

    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    run_dir = args.run_dir
    with open(os.path.join(run_dir, "best.pt"), "rb"):
        pass
    ckpt = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    device = torch.device("cpu")
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    root = cfg["data_root"]
    classes = ensure_classes(root)
    size = int(ckpt["input_size"])
    tf = build_transforms(size, False)

    val_items = scan_split(root, classes, "val", cfg.get("val_ratio", 0.15), cfg.get("seed", 42))
    test_items = scan_split(root, classes, "test")
    val_loader = torch.utils.data.DataLoader(HerbDataset(root, val_items, tf), batch_size=64, shuffle=False)
    test_loader = torch.utils.data.DataLoader(HerbDataset(root, test_items, tf), batch_size=64, shuffle=False)

    model, _ = load_model(run_dir, device)
    val_logits, val_labels = collect_logits(model, val_loader, device)
    test_logits, test_labels = collect_logits(model, test_loader, device)

    T = fit_temperature(val_logits, val_labels)
    val_probs_raw = F.softmax(val_logits, dim=1)
    val_probs_cal = F.softmax(val_logits / T, dim=1)

    tau, val_cov = choose_tau(val_probs_cal, val_labels, args.target_selective_acc)
    if tau == 0.0:  # 极端情况兜底：不拒识
        tau = 0.0

    test_probs_raw = F.softmax(test_logits, dim=1)
    test_probs_cal = F.softmax(test_logits / T, dim=1)
    pred = test_probs_cal.argmax(1)
    conf = test_probs_cal.max(1).values
    keep = conf >= tau if tau > 0 else torch.ones_like(conf, dtype=torch.bool)

    # 纯 NumPy 计算混淆矩阵与宏平均 P/R/F1（避免额外依赖）
    y_true, y_pred = test_labels.numpy(), pred.numpy()
    C = len(classes)
    cm = np.zeros((C, C), dtype=int)
    for t, p_ in zip(y_true, y_pred, strict=False):
        cm[int(t), int(p_)] += 1
    precisions, recalls, f1s = [], [], []
    for c in range(C):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        p_c = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r_c = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f_c = 2 * p_c * r_c / (p_c + r_c) if (p_c + r_c) > 0 else 0.0
        precisions.append(p_c)
        recalls.append(r_c)
        f1s.append(f_c)
    precision, recall, f1 = float(np.mean(precisions)), float(np.mean(recalls)), float(np.mean(f1s))

    # CPU 单张时延（batch=1，ONNX 除外，这里测 PyTorch 参考值）
    x_dummy = torch.randn(1, 3, size, size)
    with torch.no_grad():
        model(x_dummy)
        t0 = time.perf_counter()
        for _ in range(20):
            model(x_dummy)
        latency_ms = (time.perf_counter() - t0) / 20 * 1000

    metrics = {
        "arch": ckpt["arch"],
        "input_size": size,
        "num_classes": len(classes),
        "classes": classes,
        "temperature_T": round(T, 4),
        "reject_tau": tau,
        "target_selective_acc": args.target_selective_acc,
        "val": {
            "top1_raw": round(topk_acc(val_probs_raw, val_labels, 1), 4),
            "top1_cal": round(topk_acc(val_probs_cal, val_labels, 1), 4),
            "ece_raw": round(ece(val_probs_raw, val_labels), 4),
            "ece_cal": round(ece(val_probs_cal, val_labels), 4),
            "coverage": round(val_cov, 4),
            "selective_acc": round(float((val_probs_cal.argmax(1) == val_labels)[val_probs_cal.max(1).values >= tau].float().mean()), 4) if tau > 0 else round(float((val_probs_cal.argmax(1) == val_labels).float().mean()), 4),
        },
        "test": {
            "n": int(len(test_labels)),
            "top1": round(topk_acc(test_probs_cal, test_labels, 1), 4),
            "top3": round(topk_acc(test_probs_cal, test_labels, 3), 4),
            "macro_f1": round(float(f1), 4),
            "macro_precision": round(float(precision), 4),
            "macro_recall": round(float(recall), 4),
            "ece_raw": round(ece(test_probs_raw, test_labels), 4),
            "ece_cal": round(ece(test_probs_cal, test_labels), 4),
            "coverage": round(float(keep.float().mean()), 4),
            "reject_rate": round(1 - float(keep.float().mean()), 4),
            "selective_acc": round(float((pred[keep] == test_labels[keep]).float().mean()), 4) if keep.any() else None,
            "latency_ms_cpu_pytorch": round(latency_ms, 2),
            "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
            "ckpt_size_mb": round(os.path.getsize(os.path.join(run_dir, "best.pt")) / 1024 / 1024, 2),
        },
    }

    with open(os.path.join(run_dir, "calibration.json"), "w", encoding="utf-8") as f:
        json.dump({"temperature_T": T, "reject_tau": tau, "input_size": size,
                   "classes": classes, "arch": ckpt["arch"]}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # 预测明细
    with open(os.path.join(run_dir, "test_predictions.csv"), "w", encoding="utf-8-sig") as f:
        f.write("file,true,y_pred,true_name,pred_name,max_prob,max_prob_cal,rejected\n")
        for i, (rel, label) in enumerate(test_items):
            f.write(f"{rel},{label},{int(pred[i])},{classes[label]},{classes[int(pred[i])]},"
                    f"{float(test_probs_raw[i].max()):.4f},{float(conf[i]):.4f},{int(not bool(keep[i]))}\n")

    # 混淆矩阵
    with open(os.path.join(run_dir, "confusion_matrix.csv"), "w", encoding="utf-8-sig") as f:
        f.write("," + ",".join(classes) + "\n")
        for i, c in enumerate(classes):
            f.write(c + "," + ",".join(str(int(v)) for v in cm[i]) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for fp in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                   "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"]:
            if os.path.exists(fp):
                matplotlib.font_manager.fontManager.addfont(fp)
                matplotlib.rcParams["font.family"] = "Noto Sans CJK SC" if "Noto" in fp else "WenQuanYi Zen Hei"
                break
        fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=200)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(classes)), classes, fontsize=8)
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别")
        ax.set_title(f"{ckpt['arch']} 混淆矩阵（测试集 n={len(test_labels)}，Top-1={metrics['test']['top1']*100:.1f}%）")
        for i in range(len(classes)):
            for j in range(len(classes)):
                if cm[i, j] > 0:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6.5,
                            color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(os.path.join(run_dir, "confusion_matrix.png"), bbox_inches="tight")
        plt.close(fig)
    except Exception as e:  # pragma: no cover
        print("confusion_matrix plot skipped:", e)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()