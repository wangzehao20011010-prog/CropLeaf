# Task1：农作物叶片 61 类精细病害分类实验说明

## 1. 任务与总体思路

- **任务目标**：对农作物叶片图片进行 **61 类精细病害分类**（作物 × 病害 × 严重度组合）。
- **核心模型**：  
  - 主干网络：`ResNet50`（ImageNet 预训练权重 `pretrained_weights/resnet50-0676ba61.pth`）  
  - 分类头：`MetaEmbeddingClassificationHead`（作物 / 病害 / 严重度三个嵌入，拼接后做 61 类分类）
- **整体流程**：
  1. 数据预处理与清洗  
  2. 训练集划分 train/val  
  3. 使用 `configs/task1.yaml` 训练 ResNet50+MetaEmbedding 模型  
  4. 在内部验证集上评估（F1 ≈ 0.80）  
  5. 在单独的验证集图片上构造自定义标签并评估  
  6. 基于 Grad-CAM 的可解释性分析：  
     - 单张图片可视化  
     - 批量对错分样本做热力图分析

---

## 2. 数据准备

### 2.1 目录结构

项目中数据相关的主要目录：

```text
data/
  raw/
    trainingset/
      images/                                # 官方训练集原始图片
      AgriculturalDisease_train_annotations.json
    validationset/
      images/                                # 验证集图片（文件名如 0_3944.jpg）
      AgriculturalDisease_validation_annotations.json  # 未直接使用
  cleaned/                                   # 预处理后的训练图片（统一尺寸/色彩）
  split/
    task1_split.json                         # Task1 的 train/val 划分
```

### 2.2 训练数据预处理（统一数据底座）

使用 `tools/preprocess.py` / `tools/simple_preprocess.py` 对官方训练集图片做统一处理：

- 统一尺寸：`512 × 512`（`resize_and_pad_image`）
- 灰世界色彩恒常性：`gray_world_color_constancy`
- 输出 JPG：`jpg_quality = 95`
- 可选：MD5 去重、简单脏数据清洗

预处理后图片统一存放在：

```text
data/cleaned/
```

并生成相应的标注文件（如 `annotations.json`），每条包含：

```json
{ "image_id": "1_0.jpg", "disease_class": 1 }
```

### 2.3 训练 / 验证划分（Task1）

使用 `tools/simple_split.py` 对训练标注做 **按类别分层抽样** 划分：

- 划分比例：`train_ratio = 0.9`（约 90% 训练，10% 验证）
- 保证每个类在 train/val 中都尽量出现

输出文件：

```text
data/split/task1_split.json
{
  "train": [ { "image_id": "1_45.JPG", "disease_class": 1 }, ... ],
  "val":   [ { "image_id": "9_22086.jpg", "disease_class": 9 }, ... ],
  ...
}
```

训练脚本通过配置项使用该文件：

```yaml
dataset:
  data_root: ./data/cleaned
  split_file: ./data/split/task1_split.json
```

---

## 3. 模型训练

### 3.1 配置文件

`configs/task1.yaml` 关键配置：

```yaml
model:
  backbone: resnet50
  head: meta_embedding_classification
  num_classes: 61
  pretrained: true
  pretrained_path: ./pretrained_weights/resnet50-0676ba61.pth

training:
  batch_size: 4
  epochs: 200
  learning_rate: 3e-4
  optimizer: adamw
  weight_decay: 1e-4
  scheduler: cosine
  warmup_epochs: 5
  mixed_precision: false

checkpoint:
  save_dir: ./checkpoints/task1
  monitor: val_macro_f1
```

### 3.2 训练命令

在项目根目录运行：

```bash
python tools/train.py --config configs/task1.yaml --task classification
```

训练脚本会：

- 构建 ResNet50+MetaEmbedding 模型（`tools/train.py::build_model`）
- 使用 `data/cleaned` + `task1_split.json` 构造 `train_loader` / `val_loader`
- 每个 epoch 在内部验证集上计算 `val_accuracy` 和 `val_macro_f1`
- 监控 `val_macro_f1`，保存最佳权重到：

```text
checkpoints/task1/best_model.pth
```

当前训练得到的最佳指标（内部验证集）：

- `Best F1 (macro) ≈ 0.8022`
- `Best Accuracy ≈ 0.8389`

---

## 4. 自定义验证集评估（4540 张图片）

由于官方 `AgriculturalDisease_validation_annotations.json` 的 `image_id` 与当前验证图片文件名（如 `0_3944.jpg`）不匹配，**未直接使用官方 JSON**，而是：

### 4.1 构造自定义验证标注

脚本：`tools/gen_custom_val_json.py`  

规则：从文件名前缀推断类别 ID：

```text
0_3944.jpg → disease_class = 0
9_22086.jpg → disease_class = 9
```

生成命令：

```bash
python tools/gen_custom_val_json.py \
  --images-dir data/raw/validationset/images \
  --output data/raw/validationset/custom_val_annotations.json
```

输出文件格式：

```json
[
  { "image_id": "0_3944.jpg", "disease_class": 0 },
  ...
]
```

### 4.2 使用 best_model 在该验证集上评估

脚本：`tools/eval_custom_val.py`

命令：

```bash
python tools/eval_custom_val.py \
  --config configs/task1.yaml \
  --checkpoint checkpoints/task1/best_model.pth \
  --val-json data/raw/validationset/custom_val_annotations.json \
  --data-root data/raw/validationset/images \
  --batch-size 32
```

当前在自定义验证集上的指标（约 4533 张有效样本）：

- `Accuracy ≈ 0.6649`
- `Macro F1 ≈ 0.6193`

---

## 5. 可解释性分析（Grad-CAM）

### 5.1 单张图片 Grad-CAM

脚本：`tools/task1_gradcam.py`  

作用：加载与训练一致的 Task1 模型结构，在指定层（默认 `backbone.7` 即 ResNet layer4）上生成 Grad-CAM 热力图。

示例命令：

```bash
python tools/task1_gradcam.py \
  --config configs/task1.yaml \
  --checkpoint checkpoints/task1/best_model.pth \
  --image data/raw/validationset/images/2_43.jpg \
  --output-dir gradcam_task1
```

输出文件：

```text
gradcam_task1/
  2_43_overlay.jpg    # 原图 + 热力图叠加
  2_43_heatmap.jpg    # 纯 CAM 热力图
```

### 5.2 自动分析错分样本 + 批量 Grad-CAM

脚本：`tools/custom_val_analysis.py`  

功能：

1. 对 `custom_val_annotations.json` 中所有样本做推理  
2. 保存每个样本的 `image_id / true_label / pred_label / confidence / correct`  
3. 自动挑选最多 `N` 个错分样本，批量生成 Grad-CAM 可视化

示例命令：

```bash
python tools/custom_val_analysis.py \
  --config configs/task1.yaml \
  --checkpoint checkpoints/task1/best_model.pth \
  --val-json data/raw/validationset/custom_val_annotations.json \
  --data-root data/raw/validationset/images \
  --output-dir logs/task1/custom_val_analysis \
  --max-samples 50
```

输出内容：

```text
logs/task1/custom_val_analysis/
  custom_val_predictions.json          # 每个样本的预测结果
  metrics.json                         # Accuracy / Macro F1 / 分类报告
  gradcam_misclassified_index.json     # 做了 Grad-CAM 的错分样本索引
  gradcam_misclassified/
    <image>_true<y>_pred<p>_overlay.jpg
    <image>_true<y>_pred<p>_heatmap.jpg
```

这些图片用于分析：

- 模型在错分样本上关注到了哪块区域  
- 是否受背景、光照、噪声等干扰  
- 哪些类别之间存在明显混淆

---

## 6. 复现步骤总结

1. **准备数据**：将官方训练集放入 `data/raw/trainingset`，预处理到 `data/cleaned`，用 `simple_split` 生成 `data/split/task1_split.json`。  
2. **训练模型**：

   ```bash
   python tools/train.py --config configs/task1.yaml --task classification
   ```

3. **内部验证集评估**：训练日志 + `checkpoints/task1/best_model.pth` 中已包含最优结果（F1≈0.80）。  
4. **自定义验证集评估**：

   ```bash
   python tools/gen_custom_val_json.py ...
   python tools/eval_custom_val.py ...
   ```

5. **可解释性分析**：  
   - 单张图：`tools/task1_gradcam.py`  
   - 批量错分样本：`tools/custom_val_analysis.py`
