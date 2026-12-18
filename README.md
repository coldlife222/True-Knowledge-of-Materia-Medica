# 本草识真——基于轻量视觉模型的中药饮片智能识别与品质初筛系统

> 浙江中医药大学第一届人工智能创新大赛 · 中医药AI应用赛道 · 系统／原型类作品代码仓库
> 代码与文档均由团队独立完成，AI工具使用情况已在说明书中如实披露。

## 1. 项目简介

针对中药饮片切面类间相似度高、基层鉴别依赖师傅经验、通用识图工具"只给标签不给依据"的问题，本项目构建"拍照即识、识之有据、疑则转人"的饮片鉴别辅助原型：

- **细粒度识别**：MobileNetV3-Large 迁移学习（ResNet18、ShuffleNetV2 为对比基线），160×160 输入；
- **易混品约束（探索性）**：依据药典易混关系（白术—苍术、白芍—赤芍、黄芩—黄柏）构造特征原型约束，并与仅交叉熵基线做对照（实测结论见第 5 节）；
- **校准与拒识**：温度缩放（T=0.572）校准置信度，阈值 τ=0.865，最大校准概率低于 τ 时提示"不确定、建议重拍或转人工"；
- **品质异常初筛（仅提示）**：HSV 颜色＋纹理＋清晰度规则，提示"建议关注"而**不下质量结论**；
- **知识增强**：13 类饮片性状知识库（对照《中国药典》2020 年版一部性状项整理），输出鉴别要点、易混品对比与养护信息；
- **轻量部署**：单文件 ONNX（16.09 MB，opset 13）+ FastAPI 接口 + Streamlit Web／手机 H5 界面。

## 2. 目录结构

```
本草识真-代码仓库/
├── README.md
├── install.bat / install.sh           # 一键安装依赖（Windows / macOS·Linux）
├── run_web.bat / run_web.sh           # 一键启动 Web 原型
├── run_api.bat / run_api.sh           # 一键启动 REST 接口
├── check.bat  / check.sh              # 一键自检（冒烟 + 指标门禁）
├── 启动网页版.bat                       # 中文文件名版本：双击启动 Web 界面
├── 启动接口服务.bat                     # 中文文件名版本：双击启动 REST 接口
├── 运行自检.bat                         # 中文文件名版本：双击自检（首次会自动安装依赖）
├── requirements-serve.txt             # 推理服务最小依赖（约 100 MB，不含 PyTorch）
├── requirements.txt                   # 训练/评估完整依赖（含 PyTorch，2 GB+）
├── requirements-lock.txt              # 实测通过的具体版本（完全复现用）
├── configs/                  # 4 份训练配置：mbv3_large_pair（主模型）/ mbv3_large_ce / resnet18 / shufflenet_v2
├── tools/build_subset.py     # 从完整数据集压缩包抽取 13 类子集（--zip --out --n_train 100 --n_test 40 --seed 42）
├── data/herb13/              # 13 类子集：train(每类100张) / test(每类40张)，共 1 820 张，约 33 MB
├── src/
│   ├── dataset.py            # 数据索引、分层划分、增强
│   ├── model.py              # 主干网络（含 dropout/分类头）
│   ├── train.py              # 训练：AdamW、余弦退火、标签平滑、Mixup/CutMix、易混对原型约束、早停
│   ├── calibrate.py          # 温度缩放 + 拒识阈值 + 测试集指标（纯 NumPy 实现 ECE/Macro-F1 等）
│   ├── export_onnx.py        # 导出单文件 ONNX 并校验与 PyTorch 输出一致性
│   ├── predictor.py          # 统一推理封装（图像质检、识别、校准、拒识、知识检索、品质初筛）
│   ├── knowledge_base.py     # 知识库加载与检索
│   ├── api.py                # FastAPI：GET /health、POST /predict
│   └── app.py                # Streamlit 前端（Web／手机浏览器）
├── tests/                    # pytest 测试：图像安全解码、知识库、推理器、API、交付一致性
├── tools/verify_onnx.py      # 发布门禁：520 张测试集 ONNX 指标回归
├── knowledge/
│   ├── herbs.json            # 13 类药典性状／易混品／功效／养护（meta 标注药典版本）
│   └── confusable_pairs.json # [["白术","苍术"],["白芍","赤芍"],["黄芩","黄柏"]]
├── models/
│   ├── model.onnx            # 单文件 ONNX（16.09 MB）
│   └── calibration.json      # T=0.572、τ=0.865、类别顺序
└── outputs/
    ├── mbv3_large_pair/      # 主模型：best.pt、history.json、metrics.json、calibration.json、test_predictions.csv、confusion_matrix.*
    ├── mbv3_large_ce/        # 基线：仅交叉熵（实测 Top-1 90.96%，高于方案模型 0.58pp）
    ├── resnet18/             # 基线
    └── shufflenet_v2/        # 基线
```

## 3. 数据来源与许可

- **数据集**：Kaggle `yihengyan111/chinese-herbal-medicine`（*Chinese Herbal Medicine*），**163 类、266 767 张**，许可 **Apache-2.0**，仅用于非商业研究与教学。数据不含个人信息。
- **子集**：因院赛周期与 2 核 CPU 算力，按固定种子（42）抽取 **13 类**（白术、苍术、白芍、赤芍、浙贝母、麦冬、郁金、茯苓、甘草、党参、黄精、黄芩、黄柏），每类 100 张训练图像＋40 张测试图像，共 **1 820 张（约 33 MB）**。磁盘上只有 `train/`（每类 100 张，共 1 300 张）与 `test/`（每类 40 张，共 520 张）两个目录；训练时由 `src/dataset.py` 按 seed 42 从 `train/` 分层切出 **1 105 训练 / 195 验证**，因此文档中的"1 105 / 195 / 520"是**运行时口径**，与磁盘目录数（1 300 / 520）并不矛盾。下载完整数据后重跑 `tools/build_subset.py` 即可复现子集，也可改参数扩充类别。
- **知识库**：由团队对照《中华人民共和国药典》（2020 年版一部）各品性状项整理，仅作教学辅助，**不用于临床或检验决策**。
- 仓库不收录第三方数据集原件，仅保留 13 类子集与索引；代码采用 MIT 许可（第三方组件遵循各自许可：PyTorch BSD-3、ONNX Runtime MIT、Streamlit Apache-2.0、OpenCV Apache-2.0 等）。

## 4. 快速开始（换一台电脑也能跑）

### 4.1 三步跑起来：不需要训练，不需要 GPU

模型已导出为 `models/model.onnx`（16.09 MB），校准参数在 `models/calibration.json`，**解压即可推理**。

**Windows**

1. 安装 Python 3.10–3.13（python.org 官方包，安装时勾选 *Add python.exe to PATH*）；
2. 双击 `install.bat`：自动创建 `.venv` 并安装依赖（约 100 MB，需联网，3–5 分钟）；
3. 双击 `run_web.bat`：浏览器打开 <http://localhost:8501>，上传饮片照片即出结果。

**macOS / Linux**

```bash
bash install.sh      # 建 .venv 并安装依赖
bash run_web.sh      # 启动 Web 原型
```

**自检（推荐先跑一次）**：Windows 双击 `check.bat`，macOS/Linux 执行 `bash check.sh`。两段输出 `smoke OK：13/13` 与 `"gate": "PASS"` 即环境正常。

**接口方式**：`run_api.bat` / `bash run_api.sh`，打开 <http://127.0.0.1:8000/docs> 可直接上传图片。

**中文文件名脚本（与上面完全等价，适合不熟悉命令行的场景）**

| 双击文件 | 作用 |
|---|---|
| `启动网页版.bat` | 启动 Web 界面，浏览器访问 <http://localhost:8501> |
| `启动接口服务.bat` | 启动 REST 接口，文档页 <http://127.0.0.1:8000/docs> |
| `运行自检.bat` | 三步自检：依赖导入 → 13 类冒烟 → 520 张测试集门禁 |

三个脚本都**自带首次安装逻辑**：检测到没有 `.venv` 时会先自动调用 `install.bat`（约 100 MB，需联网，一次即可），装完后直接进入对应功能，不需要先手动装依赖。实测在同一台机器上从零开始（删除 `.venv` 后双击 `运行自检.bat`）→ 自动安装 → 输出 `Top-1 0.9038`、`Top-3 0.9808`、`"gate": "PASS"`。

### 4.2 环境要求

| 项目 | 要求 | 说明 |
|---|---|---|
| Python | 3.10–3.13（实测 3.13.16） | 3.13 会自动装 numpy 2.x，本仓库已放宽版本约束 |
| 算力 | 2 核 CPU、2 GB 内存 | 无需 GPU，CPU 单张推理约 3–5 ms |
| 依赖体积 | 约 100 MB（`requirements-serve.txt`，不含 PyTorch） | 训练依赖另见 `requirements.txt`（2 GB+，仅改模型时需要） |
| 网络 | 仅安装依赖时需要 | 装完可离线运行 |
| 需要完全复现版本 | `pip install -r requirements-lock.txt` | 锁定 numpy 2.5.5 / onnxruntime 1.32.0 等实测版本 |

### 4.3 手动命令（与脚本等价）

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-serve.txt     # Windows
.venv/bin/python     -m pip install -r requirements-serve.txt     # macOS/Linux

.venv\Scripts\python -m streamlit run src/app.py --server.address 0.0.0.0 --server.port 8501
.venv\Scripts\python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

### 4.4 交付给他人时的最小文件集

| 必须保留 | 可以删除 |
|---|---|
| `src/`、`models/`（onnx + calibration.json）、`knowledge/`、`tests/`、`tools/`、`configs/`、`README.md`、`requirements*.txt`、`install.*`、`run_*.*`、`check.*`、`Dockerfile` | `outputs/*/*.pt`（4 个训练权重，共 80 MB，仅复现训练时需要） |
| `data/herb13/`（520 张测试图，跑 `check` 与门禁用） | `.venv/`（对方机器自行生成，切勿打包） |

### 4.5 常见问题

| 现象 | 处理 |
|---|---|
| `pip install` 很慢或超时 | 加国内镜像：`pip install -r requirements-serve.txt -i https://pypi.tuna.tsinghua.edu.cn/simple` |
| 提示 numpy 装不上 | 说明 Python 过新/过旧；本仓库要求 numpy>=1.24，Python 3.10–3.13 均可，3.13 会装 numpy 2.x |
| 端口被占用 | 启动时改端口：`--server.port 8502` 或 `--port 8001` |
| 路径含中文或加号 | 已验证可用；若个别旧环境异常，把整个仓库移到纯英文路径 |
| 目标机器不能联网 | 在联网机执行 `pip download -r requirements-serve.txt -d wheels`，拷过去后 `pip install --no-index --find-links wheels -r requirements-serve.txt` |
| 不想装 Python | 用 Docker：`docker build -t bencaoshizhen . && docker run -p 8000:8000 bencaoshizhen` |

### 4.6 训练与评估（可选，需要 PyTorch）

```bash
pip install -r requirements.txt

# （可选）抽取/重建 13 类子集；需先将数据集 zip 放到 /tmp/chm.zip
python tools/build_subset.py --zip /tmp/chm.zip --out data/herb13 --n_train 100 --n_test 40 --seed 42

# 训练主模型（约 4.4 分钟，2 核 CPU）
python src/train.py --config configs/mbv3_large_pair.yaml

# 温度缩放校准 + 拒识阈值 + 测试集评估
python src/calibrate.py --run_dir outputs/mbv3_large_pair

# 导出单文件 ONNX 并校验一致性
python src/export_onnx.py --run_dir outputs/mbv3_large_pair --out models/model.onnx
```

基线：把 `--config` 换成 `configs/mbv3_large_ce.yaml`、`configs/resnet18.yaml`、`configs/shufflenet_v2.yaml`，`--run_dir` 换成对应 `outputs/<name>`。

## 5. 实测结果（测试集 n=520，单次运行，seed=42）

| 指标 | 结果 | 说明 |
|---|---|---|
| Top-1 准确率 | **90.38%** | 主模型 |
| Top-3 准确率 | **98.08%** | 主模型 |
| Macro-F1 | **0.9038** | 13 类宏平均 |
| ECE（校准前 → 后） | 0.2036 → **0.0387** | 温度缩放 T=0.572 |
| 拒识阈值 τ / 覆盖率 | 0.865 / 75.00% | 保留 390 张 |
| 保留样本准确率 | **97.44%** | 置信度 ≥ τ 的样本 |
| 参数量 / ONNX 体积 | 4.22 M / 16.09 MB | opset 13，单文件 |
| CPU 单张时延 | 4.79 ms | ONNX Runtime，batch=1 |
| 训练开销 | 264.2 s / 8 epoch | 2 核 CPU，无 GPU |

**基线对照（同一数据划分与训练脚本，单次运行）**：仅交叉熵的 MobileNetV3-Large 测试 Top-1 为 **90.96%**、Top-3 97.69%、Macro-F1 0.9091、ECE 0.1238→0.0318、覆盖率 80.00% 时保留准确率 97.60%。因此加入易混对原型约束的方案模型 Top-3 略高 0.39 个百分点、Top-1 低 0.58 个百分点，**该约束在本次 8 轮单次运行下未带来 Top-1 净提升**，本仓库与说明书均如实报告，不据此宣称有效性；完整逐样本结果见 `outputs/*/test_predictions.csv`。

## 6. 工程化与质量保障（工业级实现）

代码按“可部署、可观测、可测试、可回归”的工业级标准组织，核心推理链路不依赖 PyTorch（仅 ONNX Runtime），训练与推理解耦。

### 6.1 分层设计

| 模块 | 职责 | 关键工程点 |
|---|---|---|
| `src/settings.py` | 运行配置 | 全部配置来自 `BENCAO_*` 环境变量，启动即校验类型与数值边界（fail-fast），无硬编码秘钥/路径 |
| `src/logging_setup.py` | 结构化日志 | 单行 JSON、`request_id` 上下文透传、幂等初始化、第三方日志降噪 |
| `src/errors.py` | 领域异常 | `INVALID_IMAGE / PAYLOAD_TOO_LARGE / UNSUPPORTED_MEDIA_TYPE / MODEL_NOT_READY / SERVER_BUSY` 统一映射 HTTP 状态码 |
| `src/image_io.py` | 安全图像解码 | 字节上限、像素上限、格式白名单（JPEG/PNG/WEBP）、最短边校验、EXIF 方向纠正、两遍 verify，防解压炸弹与伪装文件 |
| `src/knowledge_base.py` | 知识库与初筛 | `lru_cache` 只读缓存、纯函数、阈值常量化并注明标定口径 |
| `src/predictor.py` | ONNX 推理器 | 构造期校验校准文件合法性、类别唯一性及 ONNX 输入/输出维度一致（fail-fast）；预热；计时；线程安全；只依赖 onnxruntime/numpy/Pillow |
| `src/schemas.py` | 数据契约 | Pydantic v2 响应模型，自动生成 OpenAPI 文档 |
| `src/api.py` | REST 服务 | lifespan 预加载、`/health` 与 `/ready` 探针、`/predict`＋`/v1/predict`、流式限量读取、信号量限流、线程池推理、请求 ID 校验/透传、统一错误信封、异常不外泄堆栈与内部路径、`X-Content-Type-Options: nosniff`、可配置 CORS |
| `src/app.py` | Web 前端 | 安全解码、按配置缓存模型、全链路错误兜底、动态文本 HTML 转义、手机浏览器适配 |

### 6.2 API 约定

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/ready
curl -s -H "X-Request-ID: demo-001" -F "file=@data/herb13/test/白术/xxx.jpg" "http://127.0.0.1:8000/predict?topk=3"
```

- 成功响应：`{ok, request_id, image, quality_check, recognition{topk, top1, top1_prob, top1_raw_prob, rejected, tau, temperature, latency_ms}, knowledge, quality_hint, disclaimer, model}`，字段定义见 `src/schemas.py` 与 `/docs`。
- 错误响应：`{"error": {"code", "message", "request_id", "detail"}}`；
  `400 INVALID_IMAGE`、`413 PAYLOAD_TOO_LARGE`、`415 UNSUPPORTED_MEDIA_TYPE`、`422 VALIDATION_ERROR`、`503 MODEL_NOT_READY`、`500 INTERNAL_ERROR`。
- 响应头：`X-Request-ID`（合法值透传，非法值替换为 16 位随机 ID）、`X-Process-Time-Ms`、`X-Content-Type-Options: nosniff`。

### 6.3 质量门禁（本地全部通过）

```bash
python -m pytest -q                 # 54 项测试：图像安全解码 10、知识库/初筛 8、推理器 10、API 14、配置 9、交付一致性 3（实际以终端输出为准）
python tools/verify_onnx.py         # 发布门禁：在 520 张测试集上复算 ONNX 指标并与 metrics.json 对齐
python tools/smoke_test.py          # 端到端冒烟：每个类别取1张图走完整链路
ruff check src tests tools          # 静态检查（全部通过）
```

`tools/verify_onnx.py` 实测输出（门禁 PASS）：n=520、Top-1 0.9038、Top-3 0.9808、覆盖率 0.75、保留准确率 0.9744，与 `outputs/mbv3_large_pair/metrics.json` 完全一致。

单张时延（ONNX Runtime，CPU）**随机器与负载浮动**，不同次实测 P50 2.9–6.0 ms、P95 3.8–7.3 ms；申报材料中引用的 4.79 ms 是其中一次实测值。PyTorch 前向为 11.2 ms（见 `metrics.json` 的 `latency_ms_cpu_pytorch`）。因此对外表述统一为"**CPU 单张约 3–6 ms**"，不承诺固定值。

### 6.4 容器化与持续集成

```bash
docker build -t bencaoshizhen:1.1.0 .
docker run --rm -p 8000:8000 bencaoshizhen:1.1.0
```

- `Dockerfile`：`python:3.12-slim`、仅装 `requirements-serve.txt`（无 PyTorch）、非 root 用户、内置 `/ready` HEALTHCHECK；
- `.github/workflows/ci.yml`：安装 CPU 版依赖 → ruff 检查 → pytest → `verify_onnx.py` 回归门禁；
- `pyproject.toml`：pytest / ruff 配置；`Makefile`：`make test / verify / api / app / docker-build`。

### 6.5 配置项（环境变量）

| 变量 | 默认值 | 说明 |
|---|---|---|
| `BENCAO_ONNX_PATH` | `models/model.onnx` | ONNX 模型路径 |
| `BENCAO_RUN_DIR` | `outputs/mbv3_large_pair` | 校准参数目录 |
| `BENCAO_MAX_UPLOAD_BYTES` | `8388608` | 上传字节上限 |
| `BENCAO_MAX_IMAGE_PIXELS` | `30000000` | 最大像素数 |
| `BENCAO_MIN_IMAGE_SIDE` | `48` | 最短边下限 |
| `BENCAO_MAX_TOPK` | `5` | 返回类别数上限 |
| `BENCAO_MAX_CONCURRENCY` | `2` | 并发推理闸门 |
| `BENCAO_WARMUP` | `true` | 启动预热 |
| `BENCAO_INTRA_OP_THREADS` | `0` | ONNX Runtime 线程数（0=自动） |
| `BENCAO_LOG_LEVEL` / `BENCAO_LOG_JSON` | `INFO` / `true` | 日志级别与 JSON 格式 |
| `BENCAO_CORS_ORIGINS` | 空 | 允许跨域的来源，逗号分隔 |

## 7. 使用须知

- 系统输出为**教学与辅助参考**，不构成质量检验结论，不替代《中国药典》法定检验与执业药师审方。
- 品质异常提示仅基于图像色泽、纹理、清晰度规则，**光照与背景会影响判断**；提示时请重拍或送检。
- 知识库文本为药典性状项的团队整理版，引用请以药典原文为准。

## 8. 许可与致谢

代码 MIT；数据集 Apache-2.0（Kaggle `yihengyan111/chinese-herbal-medicine`）；预训练权重来自 torchvision ImageNet 权重。感谢指导教师与学院中药学相关老师的指导。
