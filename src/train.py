"""训练脚本：迁移学习 + 易混对原型约束 + 可选 Mixup/CutMix。

用法：
    python src/train.py --config configs/mbv3_large_pair.yaml
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from dataset import make_loaders
from model import build_model, set_backbone_frozen

PAIR_FILE = os.path.join("knowledge", "confusable_pairs.json")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_pair_indices(classes):
    """把易混对名称映射为类别下标，忽略不在当前类别表中的对。"""
    if not os.path.exists(PAIR_FILE):
        return []
    with open(PAIR_FILE, encoding="utf-8") as f:
        pairs = json.load(f)
    idx = {c: i for i, c in enumerate(classes)}
    out = []
    for a, b in pairs:
        if a in idx and b in idx:
            out.append((idx[a], idx[b]))
    return out


def pair_prototype_loss(emb, labels, pair_indices, margin=0.1):
    """易混对原型约束：最小化易混类别原型之间的余弦相似度（超过 margin 才惩罚）。"""
    if not pair_indices:
        return emb.new_zeros(())
    z = F.normalize(emb, dim=1)
    unique = labels.unique()
    protos = {}
    for c in unique.tolist():
        protos[c] = z[labels == c].mean(dim=0)
    loss, cnt = emb.new_zeros(()), 0
    for a, b in pair_indices:
        if a in protos and b in protos:
            loss = loss + torch.relu(F.cosine_similarity(protos[a].unsqueeze(0), protos[b].unsqueeze(0)) - margin)
            cnt += 1
    return loss / max(cnt, 1)


def rand_bbox(size, lam):
    _, _, H, W = size
    cut_rat = np.sqrt(1.0 - lam)
    cut_w, cut_h = int(W * cut_rat), int(H * cut_rat)
    cx, cy = np.random.randint(W), np.random.randint(H)
    x1, y1 = np.clip(cx - cut_w // 2, 0, W), np.clip(cy - cut_h // 2, 0, H)
    x2, y2 = np.clip(cx + cut_w // 2, 0, W), np.clip(cy + cut_h // 2, 0, H)
    return x1, y1, x2, y2


def train_one_epoch(model, loader, optimizer, criterion, device, cfg, pair_indices, epoch):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        use_mix = cfg.get("use_mixup_cutmix", False) and random.random() < cfg.get("mix_prob", 0.5)
        if use_mix:
            perm = torch.randperm(x.size(0), device=device)
            lam = np.random.beta(cfg.get("mixup_alpha", 0.2), cfg.get("mixup_alpha", 0.2)) \
                if random.random() < 0.5 else 1.0
            if lam == 1.0:  # CutMix
                lam = np.random.beta(cfg.get("cutmix_alpha", 1.0), cfg.get("cutmix_alpha", 1.0))
                x1, y1, x2, y2 = rand_bbox(x.size(), lam)
                x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
                lam = 1 - ((x2 - x1) * (y2 - y1) / (x.size(-1) * x.size(-2)))
            else:  # Mixup
                lam = np.random.beta(cfg.get("mixup_alpha", 0.2), cfg.get("mixup_alpha", 0.2))
                x = lam * x + (1 - lam) * x[perm]
            y_ = y[perm]
            logits, emb = model(x, return_embedding=True)
            loss = lam * criterion(logits, y) + (1 - lam) * criterion(logits, y_)
            if cfg.get("use_pair_loss", False):
                loss = loss + cfg.get("pair_lambda", 0.5) * pair_prototype_loss(
                    emb, y, pair_indices, cfg.get("pair_margin", 0.1))
            pred = logits.argmax(1)
            correct += (lam * (pred == y).sum().item() + (1 - lam) * (pred == y_).sum().item())
        else:
            logits, emb = model(x, return_embedding=True)
            loss = criterion(logits, y)
            if cfg.get("use_pair_loss", False) and cfg.get("pair_lambda", 0.0) > 0:
                loss = loss + cfg["pair_lambda"] * pair_prototype_loss(
                    emb, y, pair_indices, cfg.get("pair_margin", 0.1))
            correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
        total_loss += loss.item() * y.size(0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    seed_everything(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    out_dir = cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    loaders = make_loaders(cfg)
    classes = loaders["classes"]
    pair_indices = load_pair_indices(classes)
    print(f"[data] classes={len(classes)} sizes={loaders['sizes']} device={device}")
    print(f"[pairs] {[(classes[a], classes[b]) for a, b in pair_indices]}")

    model = build_model(cfg["arch"], len(classes), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.0))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.get("lr", 3e-4), weight_decay=cfg.get("weight_decay", 0.05))
    epochs = int(cfg.get("epochs", 10))
    warmup = int(cfg.get("warmup_epochs", 0))

    def lr_lambda(ep):
        if ep < warmup:
            return (ep + 1) / max(warmup, 1)
        return 0.5 * (1 + np.cos(np.pi * (ep - warmup) / max(1, epochs - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    history = []
    best_acc, best_epoch, bad = -1.0, -1, 0
    t0 = time.time()

    for ep in range(epochs):
        if ep == 0 and cfg.get("freeze_backbone", False):
            set_backbone_frozen(model, True)
        elif ep == warmup:
            set_backbone_frozen(model, False)
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                          lr=cfg.get("lr", 3e-4), weight_decay=cfg.get("weight_decay", 0.05))
        tr_loss, tr_acc = train_one_epoch(model, loaders["train"], optimizer, criterion, device, cfg, pair_indices, ep)
        va_loss, va_acc = evaluate(model, loaders["val"], criterion, device)
        scheduler.step()
        history.append({"epoch": ep + 1, "train_loss": round(tr_loss, 4), "train_acc": round(tr_acc, 4),
                        "val_loss": round(va_loss, 4), "val_acc": round(va_acc, 4),
                        "lr": round(optimizer.param_groups[0]["lr"], 6)})
        print(f"[epoch {ep+1}/{epochs}] train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
              f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} lr={optimizer.param_groups[0]['lr']:.2e}")
        if va_acc > best_acc:
            best_acc, best_epoch, bad = va_acc, ep + 1, 0
            torch.save({"model_state": model.state_dict(), "arch": cfg["arch"], "num_classes": len(classes),
                        "classes": classes, "input_size": int(cfg.get("input_size", 224)),
                        "epoch": ep + 1, "val_acc": va_acc, "config": cfg},
                       os.path.join(out_dir, "best.pt"))
        else:
            bad += 1
            if bad >= int(cfg.get("early_stop_patience", 5)):
                print(f"[early-stop] at epoch {ep+1}, best val_acc={best_acc:.4f} @ epoch {best_epoch}")
                break

    with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump({"config": cfg, "history": history, "best_val_acc": best_acc,
                   "best_epoch": best_epoch, "elapsed_sec": round(time.time() - t0, 1),
                   "pairs": [(classes[a], classes[b]) for a, b in pair_indices]}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "train_log.txt"), "w", encoding="utf-8") as f:
        for h in history:
            f.write(json.dumps(h, ensure_ascii=False) + "\n")
        f.write(f"best_val_acc={best_acc:.4f} best_epoch={best_epoch} elapsed={time.time()-t0:.1f}s\n")
    print(f"[done] best_val_acc={best_acc:.4f} @ epoch {best_epoch}, saved to {out_dir}/best.pt")


if __name__ == "__main__":
    main()