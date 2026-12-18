"""从完整数据集压缩包构建本项目使用的 13 类子集（可选工具）。

完整数据集：Chinese Herbal Medicine（Kaggle: yihengyan111/chinese-herbal-medicine，Apache-2.0）
    目录结构：Dataset/Dataset/{train,test}/<饮片类别>/*.jpg（163 类，约 26.7 万张）

用法：
    python tools/build_subset.py --zip /path/to/chinese-herbal-medicine.zip --out data/herb13
说明：
    每类从官方 train 目录随机取 100 张、test 目录随机取 40 张，随机种子 42。
    训练脚本会再从 train 中按类别分层切出 15% 作为验证集。
"""
import argparse
import os
import random
import zipfile

CLASSES = ["白术", "苍术", "白芍", "赤芍", "浙贝母", "麦冬", "郁金", "茯苓", "甘草", "党参", "黄精", "黄芩", "黄柏"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", default="data/herb13")
    ap.add_argument("--n_train", type=int, default=100)
    ap.add_argument("--n_test", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rnd = random.Random(args.seed)
    z = zipfile.ZipFile(args.zip)
    names = [n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png")) and not n.endswith("/")]
    by = {c: {"train": [], "test": []} for c in CLASSES}
    for n in names:
        p = n.split("/")
        if len(p) == 5 and p[2] in ("train", "test") and p[3] in by:
            by[p[3]][p[2]].append(n)

    count = 0
    for c in CLASSES:
        for split, k in (("train", args.n_train), ("test", args.n_test)):
            files = sorted(by[c][split])
            rnd.shuffle(files)
            d = os.path.join(args.out, split, c)
            os.makedirs(d, exist_ok=True)
            for n in files[:k]:
                out = os.path.join(d, os.path.basename(n))
                if not os.path.exists(out):
                    with open(out, "wb") as f:
                        f.write(z.read(n))
                count += 1
    print("subset ready:", args.out, "files:", count)


if __name__ == "__main__":
    main()