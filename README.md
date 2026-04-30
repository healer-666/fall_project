# YOLOv8n Baseline 使用说明

本说明对应当前项目内已经放好的 Roboflow 数据集，可直接用于本地 YOLOv8 baseline 训练。不修改模型结构，不修改 YOLOv8 源码，也不加入创新方法。

## 1. 当前项目目录

```text
fall_project/
├─ configs/
│  ├─ baseline_yolov8n.yaml
│  └─ conda_env.yml
├─ data/
│  ├─ data.yaml
│  ├─ fall.yaml
│  ├─ train/
│  │  ├─ images/
│  │  └─ labels/
│  ├─ valid/
│  │  ├─ images/
│  │  └─ labels/
│  └─ test/
│     ├─ images/
│     └─ labels/
├─ runs/
├─ scripts/
│  ├─ check_env.py
│  └─ train_baseline.sh
└─ weights/
```

## 2. 当前数据集说明

当前数据集来自 Roboflow，本地目录已经整理完成，可以直接训练：

- 训练集：`data/train/images`
- 验证集：`data/valid/images`
- 测试集：`data/test/images`
- 类别数：`1`
- 类别名称：`Fall-Detected`
- 图像数量：train `3148`，valid `899`，test `450`

### YOLOv8 兼容性修正

Roboflow 原始导出的 `data/data.yaml` 使用了 `../train/images` 这一类路径。由于该文件本身位于 `data/` 目录下，直接用于本地训练时会解析到错误位置，因此本项目已经修正为适合当前目录结构的写法：

```yaml
path: data
train: train/images
val: valid/images
test: test/images
nc: 1
names:
  0: Fall-Detected
```

说明：

- 当前真实训练入口配置文件：`data/data.yaml`
- `data/fall.yaml` 作为项目 baseline 兼容别名，内容与 `data/data.yaml` 保持一致

## 3. 环境安装命令

先创建并激活 conda 环境：

```bash
conda env create -f configs/conda_env.yml
conda activate fall-yolov8
python -m pip install --upgrade pip
pip install ultralytics opencv-python pyyaml
```

如果你在国内网络环境下下载较慢，可以优先使用清华 PyPI 镜像：

```bash
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple ultralytics opencv-python pyyaml
```

如果你使用 NVIDIA GPU，建议安装 CUDA 版本的 PyTorch：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

如果你只打算用 CPU，可以安装 CPU 版本：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

安装完成后，检查环境：

```bash
python scripts/check_env.py
```

说明：本项目默认将 Ultralytics 配置目录放在项目目录下自动生成的 `Ultralytics/` 中，避免 Windows 下写入系统 Roaming 目录时出现权限问题。

## 4. yolov8n.pt 如何下载或自动加载

推荐直接使用自动加载方式。第一次训练时，如果本地没有 `yolov8n.pt`，Ultralytics 会自动下载：

```bash
yolo task=detect mode=train model=yolov8n.pt data=data/data.yaml epochs=1 imgsz=640
```

如果你已经手动下载了官方权重，也可以把文件放到：

```text
weights/yolov8n.pt
```

训练脚本会优先使用 `weights/yolov8n.pt`，找不到时再自动回退到 `yolov8n.pt`。

## 5. 如何开始 10 epoch 冒烟测试

冒烟测试会用当前 Roboflow 数据集跑 10 个 epoch，用来快速确认：

- 数据路径是否正确
- 环境是否正常
- 训练流程是否能完整跑通

运行命令：

```bash
bash scripts/train_baseline.sh smoke
```

如果你在 Windows PowerShell 中运行，推荐直接使用 PowerShell 脚本：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train_baseline.ps1 smoke
```

## 6. 如何开始正式 baseline 训练

如果你只想执行正式 baseline 训练，运行：

```bash
bash scripts/train_baseline.sh full
```

Windows PowerShell 推荐命令：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train_baseline.ps1 full
```

如果你希望按“先 smoke test，再 full train”的顺序执行，运行：

```bash
bash scripts/train_baseline.sh
```

默认 baseline 参数：

- 模型：`yolov8n.pt`
- 数据配置：`data/data.yaml`
- 输入尺寸：`imgsz=640`
- 冒烟测试：`epochs=10`
- 正式训练：`epochs=100`

## 7. 训练结果保存位置

所有训练结果默认保存在：

```text
runs/train/
```

其中：

- 冒烟测试输出目录：`runs/train/fall_yolov8n_smoke_时间戳`
- 正式 baseline 输出目录：`runs/train/fall_yolov8n_baseline_时间戳`

典型结果包括：

- `weights/best.pt`
- `weights/last.pt`
- 训练曲线图
- 验证指标结果

### 结果保存说明

当前训练脚本已经改成“每次运行自动生成唯一时间戳目录”：

- 同一台机器上重复运行不会覆盖上一次实验结果
- smoke test 和 full train 会共用同一个 `RUN_TAG`
- 每次训练成功结束后，会自动把关键指标追加写入 `试验记录.md`
- 如果你想手动指定实验标记，也可以在运行前设置环境变量，例如：

```bash
RUN_TAG=exp01 bash scripts/train_baseline.sh smoke
```

PowerShell 也支持同样的实验标记：

```powershell
$env:RUN_TAG="exp01"
powershell -ExecutionPolicy Bypass -File scripts/train_baseline.ps1 smoke
```

## 8. Windows 终端说明

当前机器上 `bash` 默认解析到 `C:\Windows\System32\bash.exe`，它是 Windows 的 WSL 启动器，不一定等于 Git Bash。也就是说，即使你安装了 Git for Windows，直接输入 `bash scripts/train_baseline.sh smoke` 也可能调用错程序。

更稳妥的做法有两种：

- 直接使用项目里的 PowerShell 脚本：`scripts/train_baseline.ps1`
- 或显式指定 Git Bash 可执行文件路径，再运行 `.sh`

示例：

```powershell
& "D:\Git\bin\bash.exe" scripts/train_baseline.sh smoke
```

## 9. 两条可直接复制的命令

10 epoch smoke test：

```bash
bash scripts/train_baseline.sh smoke
```

正式 baseline 训练：

```bash
bash scripts/train_baseline.sh full
```

## 10. ACVM 实验入口

第三阶段 ACVM 不修改 YOLO 网络结构，而是通过外部脚本控制训练数据列表和分阶段训练。

### 固定数据配置

- `data/data.yaml` / `data/roboflow_clean.yaml`：clean baseline。
- `data/fixed_mix_80_20.yaml`：当前已有的 80/20 固定混合训练列表。
- `runs/acvm/<run_tag>/lists/` 与 `runs/acvm/<run_tag>/data_yamls/`：ACVM 运行时生成的 stage train list 和临时 data yaml。

### 生成多强度 pitch/yaw 数据

```powershell
conda run -n fall-yolov8 python scripts/generate_viewpoint_distortions.py --overwrite
```

默认会生成 `0.05, 0.10, 0.15, 0.20, 0.25, 0.30` 六档 pitch/yaw 数据到 `data_distorted_acvm/`。

### ACVM 干运行检查

```powershell
conda run -n fall-yolov8 python scripts/run_acvm.py --dry-run --max-stages 1 --sample-limit 64 --run-tag smoke
```

### 正式 ACVM 训练

```powershell
conda run -n fall-yolov8 python scripts/run_acvm.py --variant acvm --model yolov8n.pt
```

训练历史会写入：

```text
runs/acvm/acvm_<run_tag>/acvm_history.csv
```

### 统一评估

```powershell
conda run -n fall-yolov8 python scripts/evaluate_acvm.py --weights runs/acvm/acvm_<run_tag>/train/stage_20/weights/last.pt
```

评估脚本会输出 clean test、synthetic pitch/yaw 多强度测试、CAUCAFall Test C 和 Test D 的结果表。
