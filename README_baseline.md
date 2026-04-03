# YOLOv8n Baseline 初始化说明

本说明用于快速搭建跌倒检测项目的 YOLOv8 baseline。当前版本只做最小可运行初始化，不修改 YOLOv8 源码，也不加入创新方法。

## 1. 推荐目录结构

```text
fall_project/
├─ configs/
│  ├─ baseline_yolov8n.yaml
│  └─ conda_env.yml
├─ data/
│  └─ fall.yaml
├─ runs/
├─ scripts/
│  ├─ check_env.py
│  └─ train_baseline.sh
└─ weights/
```

## 2. 环境安装命令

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

## 3. 数据配置文件

数据集配置文件为 `data/fall.yaml`。开始训练前，请先把其中的占位路径改成你自己的数据集根目录，例如：

```yaml
path: /absolute/path/to/fall_dataset
train: images/train
val: images/val
test: images/test
names:
  0: normal
  1: fall
```

说明：

- `path` 是数据集根目录。
- `train`、`val`、`test` 是相对 `path` 的子目录。
- 标签文件默认遵循 YOLO 检测格式。

## 4. yolov8n.pt 如何下载或自动加载

推荐直接使用自动加载方式。第一次训练时，如果本地没有 `yolov8n.pt`，Ultralytics 会自动下载：

```bash
yolo task=detect mode=train model=yolov8n.pt data=data/fall.yaml epochs=1 imgsz=640
```

如果你已经手动下载了官方权重，也可以把文件放到：

```text
weights/yolov8n.pt
```

`scripts/train_baseline.sh` 会优先使用 `weights/yolov8n.pt`，找不到时再自动回退到 `yolov8n.pt`。

## 5. 如何开始 10 epoch 冒烟测试

建议先确认 `data/fall.yaml` 路径已经修改正确，然后运行：

```bash
bash scripts/train_baseline.sh smoke
```

这一步只跑 10 个 epoch，用来快速确认：

- 数据路径是否正确
- 环境是否正常
- 训练流程是否能完整跑通

## 6. 如何开始正式 baseline 训练

如果你想直接按“先冒烟测试，再正式 baseline”的顺序执行，运行：

```bash
bash scripts/train_baseline.sh
```

如果你已经完成冒烟测试，只想单独跑正式 baseline，运行：

```bash
bash scripts/train_baseline.sh full
```

默认 baseline 参数：

- 模型：`yolov8n.pt`
- 输入尺寸：`imgsz=640`
- 正式训练轮数：`epochs=100`

如果后续需要调整 `batch`、`workers` 或 `epochs`，可以直接改 `scripts/train_baseline.sh` 或参考 `configs/baseline_yolov8n.yaml`。

## 7. 训练结果保存位置

所有训练结果默认保存在：

```text
runs/train/
```

其中：

- 冒烟测试输出目录：`runs/train/fall_yolov8n_smoke`
- 正式 baseline 输出目录：`runs/train/fall_yolov8n_baseline`

典型结果包括：

- `weights/best.pt`
- `weights/last.pt`
- 训练曲线图
- 验证指标结果
