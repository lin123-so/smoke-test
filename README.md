# 香烟检测 · YOLO26 Cigarette & Smoking Detection

基于 **YOLO26** 的香烟 / 烟头检测系统：支持**图片拖拽检测**与**浏览器摄像头实时检测**，
自带 5 页 Web 监控台（React + FastAPI）；另附桌面端（OpenCV 摄像头 + 弹窗报警）。

| | |
|---|---|
| 模型 | Ultralytics YOLO26n（2 类：`cig_butt` 地上烟头 / `smoking` 手里·嘴里的香烟） |
| 后端 | FastAPI + WebSocket（逐帧推理） |
| 前端 | React 18 + Vite（单页 5 个模块，已构建到 `web/dist`） |
| 运行环境 | Python 3.10 + PyTorch 2.7 (CUDA) + Node 18+ |
| 权重 | `weights/best.pt`（5.4 MB，已随仓库提供） |
| 数据集 | ModelScope：[dslikFG/smoke-detection-dataset](https://www.modelscope.cn/datasets/dslikFG/smoke-detection-dataset) |
| 代码 | GitHub：[lin123-so/smoke-test](https://github.com/lin123-so/smoke-test) · Gitee：[serfhjk/smokeing](https://gitee.com/serfhjk/smokeing) |

---

## 界面预览

**总览**（今日检测 / 吸烟告警 / 平均置信度 / 平均延迟 + 24h 趋势 + 类别分布）

![overview](docs/screenshots/overview.png)

| 图片检测 | 摄像头检测 |
|---|---|
| ![image](docs/screenshots/image.png) | ![camera](docs/screenshots/camera.png) |

| 检测记录 | 系统设置 |
|---|---|
| ![records](docs/screenshots/records.png) | ![settings](docs/screenshots/settings.png) |

**检测效果样例**

| cig_butt（地上烟头） | smoking（手里/嘴里的香烟） |
|---|---|
| ![cig_butt](docs/screenshots/sample_cig_butt.jpg) | ![smoking](docs/screenshots/sample_smoking.jpg) |

---

## 功能特性

- 🖼 **图片检测**：拖拽 / 点击上传，返回带框图 + 置信度 + 坐标，可下载标注图 / 复制 JSON
- 📷 **摄像头检测**：浏览器 `getUserMedia` 取流 → WebSocket 逐帧推理（约 9 fps）→ canvas 实时画框，FPS / 延迟 / 报警记录 / 声音提示
- 📊 **总览**：今日检测、今日吸烟告警、平均置信度、平均延迟、近 24h 趋势柱状图、类别环形图（纯 SVG/CSS）
- 🗂 **检测记录**：缩略图卡片、按类别筛选、清空记录
- ⚙️ **系统设置**：`cig_butt` / `smoking` 阈值与 IoU 滑杆（运行时生效，不写回 yaml）
- 🖥 **桌面端**：`run_camera.py` 用 OpenCV 打开本机 / RTSP 摄像头，IoU 跟踪 + 3/5 命中 + 冷却去抖后弹窗报警
- 🚀 **一键脚本**：`start_web.bat` / `stop_web.bat`

---

## 目录结构

```
.
├── run_camera.py              # 桌面端：OpenCV 摄像头 + 弹窗报警
├── train_baseline.py          # 训练入口（顶部配置区）
├── compare_models.py          # 四模型对比实验（PyCharm 右键 Run）
├── predict_real_test.py       # real_test（无标注）批量预测
├── predict_smoking_test.py    # smoking test 分片批量预测
├── collect_negatives.py       # 用摄像头采负样本（空标签）
├── web_server.py              # FastAPI 后端 + 静态托管（HTTP 8000 + HTTPS 8443）
├── start_web.bat / stop_web.bat
├── requirements.txt
├── configs/default.yaml       # 阈值 / 去抖 / 弹窗 / 摄像头源等配置
├── weights/best.pt            # 训练好的 YOLO26n 权重（2 类）
├── yolo26n.pt / yolo11n.pt / yolov8n.pt / yolo26s.pt   # 对比实验用预训练权重
├── src/smoke_alarm/           # capture / detector / tracker / gate / roi / alarm / pipeline
├── scripts/                   # 数据转换、评估、批量预测、web_control.ps1、gen_certs.ps1 …
├── web/                       # React 前端（src/ 源码，dist/ 已构建）
├── data/                      # 只带 data.yaml / data_orig.yaml（图片标签见 ModelScope）
├── docs/screenshots/          # 界面截图
└── docs/experiments/          # 对比实验结果 compare_summary.json / compare_perclass.json
```

---

## 快速开始

### 1. 环境

```bash
# Python 依赖（CUDA 版 torch 先单独装，按自己的 CUDA 版本选 index-url）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

`web/dist` 已随仓库提供（直接能跑）；改前端源码后需要：

```bash
cd web && npm install && npm run build
```

### 2. 数据集

数据集体积较大，托管在 ModelScope：

```bash
modelscope download --dataset dslikFG/smoke-detection-dataset --local_dir data/yolo
```

下载后把 `images/`、`labels/` 放到 `data/yolo/` 下，并把 `data/yolo/data.yaml` 里的 `path` 改成
`data/yolo` 的绝对路径即可训练。目录约定：

```
data/yolo/{images,labels}/{train,val,test}
data/yolo/data.yaml        # 2 类：0=cig_butt，1=smoking
data/yolo/data_orig.yaml   # 仅原始 cig_butt 单类配置（可选）
```

> 数据也可用 `scripts/convert_coco_to_yolo.py` + `scripts/add_smoking_dataset.py` 从原始数据集重建。

### 3. 训练

改 `train_baseline.py` 顶部配置区（`DATA / EPOCHS / IMGSZ / BATCH / NAME`）后直接运行，或：

```bash
python scripts/train.py --data data/yolo/data.yaml --name baseline_yolo26n_512 \
    --epochs 30 --imgsz 512 --batch 16 --device 0
```

### 4. 运行

```bash
# 桌面端：摄像头 + 弹窗报警
python run_camera.py --source 0

# Web 端：双击 start_web.bat（或手动启动）
python web_server.py        # → http://127.0.0.1:8000
```

`configs/default.yaml` 的 `model.weights` 已指向 `weights/best.pt`（相对路径，仓库根目录下运行即可）。

---

## 局域网 / 其他机器访问

| 访问方式 | 地址 | 摄像头检测 |
|---|---|---|
| 本机 | `http://127.0.0.1:8000` | ✅ 可用 |
| 同一局域网的其他机器 | `http://<本机IP>:8000` | ❌ 浏览器禁用（非安全上下文） |
| 同一局域网的其他机器 | **`https://<本机IP>:8443`** | ✅ 可用（自签名证书，首次点“高级 → 继续前往”） |

- 服务启动时同时监听 `0.0.0.0:8000`（HTTP）和 `0.0.0.0:8443`（HTTPS，使用 `certs/server.crt` + `certs/server.key`）。
- 证书用 `scripts/gen_certs.ps1` 生成（SAN 含本机 IP + 127.0.0.1 + localhost）；**换了局域网 IP 后**重新运行
  `powershell -ExecutionPolicy Bypass -File scripts\gen_certs.ps1` 再重启服务即可。
- 其他机器第一次访问打不开：Windows 防火墙放行 TCP 8000 / 8443（专用网络）。
- 原因：浏览器规定 `getUserMedia` 只能在 `localhost` 或 `https://` 页面调用。

## 模型对比实验

同一份数据（train 8210 / val 1929）、同一组超参：**30 epoch，imgsz 512，batch 8，seed 0**，RTX 3050 Laptop 4 GB 训练。
（`runs/compare_summary.json`、`runs/compare_perclass.json`）

| 模型 | 参数量 (M) | GFLOPs | P | R | mAP50 | mAP50-95 | 训练耗时 | 推理 (ms/图) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **YOLO26n（采用）** | 2.39 | 5.4 | 0.955 | 0.932 | 0.961 | **0.783** | 43.8 min | 3.3 |
| YOLO11n | 2.60 | 6.4 | 0.933 | 0.915 | 0.947 | 0.760 | 37.3 min | 3.2 |
| YOLOv8n | 3.13 | 8.6 | 0.938 | 0.921 | 0.955 | 0.773 | 34.3 min | 3.3 |
| YOLO26s | 9.47 | 20.8 | 0.955 | 0.949 | 0.971 | 0.812 | 64.4 min | 6.8 |

分类型（mAP50 / mAP50-95）：

| 模型 | cig_butt | smoking |
|---|---|---|
| YOLO26n | 1.000 / 0.917 | 0.922 / 0.649 |
| YOLO11n | 0.997 / 0.901 | 0.898 / 0.618 |
| YOLOv8n | 0.999 / 0.910 | 0.911 / 0.637 |
| YOLO26s | 1.000 / 0.932 | 0.943 / 0.691 |

- **nano 档里 YOLO26n 最好**：比 YOLO11n 高 1.4 mAP50 / 2.4 mAP50-95，比 YOLOv8n 高 0.6 / 1.0；参数量还比 v8n 少约 24%。
- **YOLO26s 精度最高**（mAP50-95 0.812，+2.9），但参数量是 26n 的 3.9 倍、推理慢约 2 倍、训练长 47% → 实时场景性价比不如 26n。
- 差距主要在 **smoking** 类：26n 的 smoking mAP50-95 0.649 比 11n 高 3.1 点、比 v8n 高 1.2 点；cig_butt 类大家几乎都满分。
- 每个模型只训练 1 次（seed 0）；1 个百分点以内的差异存在随机波动。
- 仓库自带权重 `weights/best.pt` 是 60 epoch 的基线版本；上表是 30 epoch 同条件对比实验。此前 30 epoch / batch 16 的单次结果（mAP50 0.964 / mAP50-95 0.790）仅作参考。
- val 与训练集同分布（近景 / 网图），分数偏高；真实摄像头场景需以现场效果为准。

### 复现对比实验

```bash
python compare_models.py        # 或在 PyCharm 里右键 Run
```

脚本依次训练 YOLO26n → YOLO11n → YOLOv8n → YOLO26s（30 epoch / imgsz 512 / batch 8 / seed 0，RTX 3050 Laptop 4 GB 约 3 小时），
每个模型跑完写 `runs\<name>\train_summary.json`，全部跑完汇总到 `runs\compare_summary.json`。
结果已整理在 [`docs/experiments/compare_summary.json`](docs/experiments/compare_summary.json) 与
[`docs/experiments/compare_perclass.json`](docs/experiments/compare_perclass.json)。
四个预训练权重（`yolo26n.pt` / `yolo11n.pt` / `yolov8n.pt` / `yolo26s.pt`）已随仓库放在根目录。

---

## Web API（web_server.py）

| Method | Path | 说明 |
|---|---|---|
| GET | `/api/health` | 模型 / 阈值 / 类别 / 设备 |
| POST | `/api/detect/image` | 上传图片，返回带框图 + 框列表 |
| WS | `/ws/detect` | 发 JPEG 二进制 → 回检测框 JSON |
| GET | `/api/records`、`/api/records/{id}/image` | 检测记录、缩略图 |
| POST | `/api/records/clear` | 清空记录 |
| GET | `/api/overview` | 总览统计 |
| GET / POST | `/api/config` | 读取 / 运行时修改阈值 |

