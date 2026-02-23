# OC-SORT（Jittor 版本）

本仓库是基于 Jittor 的 OC-SORT 多目标跟踪实验代码，包含：

- YOLOX 检测推理
- OC-SORT 跟踪
- MOT17 / DanceTrack 评测脚本
- PyTorch `.pth/.pth.tar` 权重到 Jittor 的运行时加载

## 1. 功能概览

- MOT17 val-half 全流程：`tools/run_ocsort.py`
- DanceTrack val 全流程：`tools/run_ocsort_dance.py`
- 使用已有跟踪结果直接评测：`--eval-existing`

## 2. 安装

### 2.1 创建环境

```bash
python3 -m venv jittor_env
source jittor_env/bin/activate
python -m pip install --upgrade pip
```

### 2.2 安装依赖

```bash
pip install -r requirements.txt
```

### 2.3（可选）开发模式安装

```bash
python setup.py develop
```

## 3. 数据路径配置

项目优先读取环境变量 `YOLOX_DATADIR` 作为数据根目录；
若未设置，则回退到 `yolox/data/dataloading.py` 中的默认路径。

建议显式设置：

```bash
export YOLOX_DATADIR=/path/to/datasets
```

目录示例：

- MOT17：`$YOLOX_DATADIR/mot/...`
- DanceTrack：`$YOLOX_DATADIR/dancetrack/...`

## 4. 快速开始（最常用）

### 4.1 MOT17 val-half：推理 + 跟踪 + 评测

```bash
python tools/run_ocsort.py \
  -f exps/example/mot/yolox_x_ablation.py \
  -c pretrained/bytetrack_ablation.pth.tar \
  -b 1 -d 0 \
  --expn ocsort_mot17_half
```

### 4.2 DanceTrack val：推理 + 跟踪 + 评测

```bash
python tools/run_ocsort_dance.py \
  -f exps/example/mot/yolox_dancetrack_val.py \
  -c pretrained/bytetrack_dance_model.pth.tar \
  -b 1 -d 1 \
  --expn ocsort_dance_val
```

### 4.3 DanceTrack：仅评测已有结果（跳过推理）

```bash
python tools/run_ocsort_dance.py \
  -f exps/example/mot/yolox_dancetrack_val.py \
  --expn ocsort_dance_val \
  --eval-existing
```

当你已经有结果 txt 文件、只想出指标时，优先使用这个模式。

## 5. 常用参数

来自 `utils/args.py` 的常用参数：

- `--device gpu|cpu`：指定 Jittor 运行设备
- `--fp16`：混合精度评测
- `--conf` / `--nms`：检测阈值
- `--track_thresh` / `--iou_thresh`：跟踪阈值
- `--eval-existing`：跳过推理，直接评测已有 txt

## 6. 输出目录

### MOT17

输出位置：

`evaldata/trackers/mot_challenge/MOT17-val/<expn>_results/data`

### DanceTrack

输出位置：

`evaldata/trackers/mot_challenge/<expn>/<expn>_val`

每个序列会生成一个 MOT 格式 txt 文件。

## 7. 权重加载说明

- `-c` 支持传入 PyTorch 的 `.pth/.pth.tar`
- 脚本内部会自动转换并加载到 Jittor 模型

## 8. 常见问题

### 8.1 `gt_files []` 或评测结果为 NaN

- 检查 `YOLOX_DATADIR` 是否正确
- 检查 GT 路径是否存在
- 检查结果文件序列名与 GT 序列名是否一致

### 8.2 运行很慢

- 确认已使用 GPU：`--device gpu`
- Jittor 首次运行会有编译开销
- 有已有结果时，使用 `--eval-existing` 跳过推理

### 8.3 `python: command not found`

使用 `python3`，或先激活虚拟环境：

```bash
source jittor_env/bin/activate
```

## 9. 参考

原项目网址https://github.com/noahcao/OC_SORT

