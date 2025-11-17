# Task2（Risk2）：10-shot 农作物病害分类实验报告

## 1. 问题描述

- **任务类型**：在 **极端 10-shot 条件** 下，对 **61 类农作物病害** 进行多分类。
- **数据约束**：
  - 只能使用比赛官方提供的数据；
  - 允许使用 **ImageNet-1k 预训练权重**；
  - 不允许引入额外真实图片数据。
- **评价指标**：在官方验证集（`validationset`）上计算 **Macro F1**（宏平均 F1）。

本实验文档总结了 Task2 的完整方案：数据构建、模型设计、训练策略、MAML-lite 元学习预热、以及最终结果与分析。

---

## 2. 数据集与 10-shot 三折划分

### 2.1 原始数据

- 官方训练图像：`data/cleaned/*.jpg`
- 官方训练标注：`data/cleaned/annotations.json`
- 官方验证图像：`data/raw/validationset/images/*.jpg`
- 官方验证标注：`data/raw/validationset/custom_val_annotations.json`

### 2.2 10-shot 三折划分

脚本：`tools/task2_make_10shot.py`

主要步骤：

- 对每个病害类别，从官方训练标注中 **随机抽取 10 张图像** 作为 10-shot 样本；
- 使用不同随机种子重复该过程，构建 **3 个 fold**；
- 对于每个 fold `k ∈ {1, 2, 3}`，生成：
  - 训练列表：`data/few_shot/train_10shot_fold{k}.json`
  - 验证列表：`data/few_shot/val_10shot_fold{k}.json`

JSON 文件格式示例：

```jsonc
{
  "image_id": "0_27417.jpg",
  "disease_class": 0
}
```

这三折 10-shot 划分同时用于：

- 常规的监督微调训练；
- 后面的 MAML-lite 元学习预热（也是在这 10-shot 数据上构造 episode）。

---

## 3. 数据预处理与增强

实现文件：`tools/dataset.py`

### 3.1 10-shot 训练数据增强

函数：`create_10shot_transforms(is_training=True, image_size=224)`

- **训练阶段增强**（10-shot 模式）：
  - `RandomResizedCrop(image_size)`
  - `RandAugment(num_ops=2, magnitude=7)`
  - `ColorJitter`（亮度/对比度/饱和度/色相轻微扰动）
  - `RandomHorizontalFlip`
  - `ToTensor` + 按 ImageNet 均值/方差进行 `Normalize`

- **验证阶段增强**：
  - `Resize(image_size + 32)`
  - `CenterCrop(image_size)`
  - `ToTensor` + `Normalize`

### 3.2 在线重复采样（增强倍数）

类：`AugmentedRepeatDataset`（定义在 `tools/dataset.py`）

- 对于训练集中每一条 10-shot 样本，逻辑上重复 `repeat_factor` 次；
- 在 Task2 10-shot 调优配置中使用：
  - `repeat_factor: 10`
- 因为每次取样都会重新经过随机增强，相当于为每张原图在线生成 **10 倍多样化的增强视图**，无需额外存图到磁盘。

### 3.3 数据加载器

函数：`create_dataloaders(config)`

- 读取 `dataset.mode`：
  - 若为 `"10shot"`，则使用 `train_file` / `val_file` 和 `repeat_factor`；
- 构建 `DataLoader`：
  - `batch_size` 由 `training.batch_size` 指定（本实验为 32）；
  - 训练集 `shuffle=True`，验证集 `shuffle=False`。

---

## 4. 模型结构

模型结构在各 fold 的 YAML 配置文件 `model` 段中定义。

以 Fold1 调优配置为例：`configs/task2_10shot_fold1_tuned.yaml`

```yaml
model:
  backbone: resnet50
  head: few_shot_classification
  num_classes: 61
  pretrained: true
  pretrained_path: "./pretrained_weights/resnet50-0676ba61.pth"  # ImageNet-1k
  init_checkpoint: "./checkpoints/task2_10shot/task2_10shot_fold1_tuned_maml_init.pth"  # MAML-lite 预热初始化
```

### 4.1 Backbone：ResNet50

- 使用 `torchvision.models` 提供的 **ResNet50** 作为特征提取 backbone；
- 初始化自 ImageNet-1k 预训练权重：
  - 权重文件路径：`./pretrained_weights/resnet50-0676ba61.pth`
- 在 `tools/train.py` 中由 `build_model` 负责加载与构建。

### 4.2 分类头

实现文件：`models/heads.py`，使用 `FewShotClassificationHead`。

- 输入特征维度：2048（ResNet50 全局池化后的特征维度）；
- 输出维度：61（对应 61 个病害类别的 logits）；
- 该分类头权重为 **随机初始化**，搭建在 ImageNet 预训练的特征之上。

### 4.3 训练策略（每个 fold）

所有 tuned 配置均类似：`configs/task2_10shot_fold{k}_tuned.yaml`

主要超参数：

- `training.batch_size: 32`
- `training.epochs: 40`（训练轮数上限，配合早停）
- 优化器：`AdamW`，
  - 学习率 `learning_rate: 0.001`
  - 权重衰减 `weight_decay: 0.0001`
- 学习率调度器：cosine 退火（按 epoch 调整）；
- **冻结与解冻策略**：
  - 前 `freeze_backbone_epochs = 3` 个 epoch：
    - 冻结 ResNet50 backbone，只训练分类头；
  - 之后解冻 backbone，全网络联合微调；
- 损失函数：
  - `nn.CrossEntropyLoss`，带
    - `label_smoothing = 0.1`；
    - **类别权重** `w_i = 1 / sqrt(n_i)`，缓解 10-shot 划分中类别样本数差异对 Macro F1 的影响；
- 早停策略：
  - 监控指标：`val_macro_f1`；
  - `patience = 5`（若验证集 Macro F1 连续 5 个 epoch 无提升，则提前停止训练）。

以上逻辑主要在 `tools/train.py` 中实现：

- `compute_class_weights(config)`：根据训练集统计类别频次，构建加权交叉熵的 `weight`；
- `train_epoch` / `validate_epoch`：单 epoch 训练和验证；
- 主训练循环中实现冻结/解冻与 early stopping。

---

## 5. MAML-lite 元学习预热

### 5.1 动机

在极端 10-shot 场景下，即使使用 ImageNet 预训练，直接微调仍存在：

- 初始点对少量样本敏感；
- 小数据上容易早期过拟合或收敛到局部最优。

因此在正式微调前，我们加入一个 **MAML-lite 预热阶段**：

- 在每个 fold 的 10-shot 训练集上构造 few-shot episode；
- 采用 MAML 的思想，让模型先在多个 small task 上“快速适应”，以得到更适合少样本任务的初始化；
- 再从这个初始化出发进行常规微调。

### 5.2 实现

- 元学习器：`models/meta.MAML`
- 预热脚本：`tools/task2_maml_pretrain.py`

核心流程：

1. 使用与 Task2 训练完全一致的结构（ResNet50 + FewShotClassificationHead）；
2. 用 `MAML(model, inner_lr, inner_steps, first_order)` 封装模型，得到 meta-learner；
3. 在当前 fold 的 10-shot 训练集上，重复采样 episode：
   - `n_way` 个随机类别；
   - 每个类别：`k_shot` 个 support 样本，`q_query` 个 query 样本；
4. 对每个 episode：
   - **内循环（support 集）**：
     - 使用 `inner_lr` 和 `inner_steps`，对 support 样本做若干步梯度更新，得到适应后的参数；
   - **外循环（query 集）**：
     - 用适应后的参数在 query 样本上计算损失；
     - 将该损失对“初始参数”做反向传播，更新模型的初始参数；
5. 重复多个 episode 后，得到一个新的初始化点（MAML-lite 预热结果）。

### 5.3 Episode 超参数设置

三折统一的 MAML-lite 设置为：

- `n_way = 10`
- `k_shot = 4`
- `q_query = 4`
- 内循环（inner loop）：
  - `inner_lr = 0.01`
  - `inner_steps = 3`
- 外循环（outer loop）：
  - `outer_lr = 0.001`
  - `episodes = 10`
- 一阶近似：
  - 使用 `--first-order`，忽略二阶梯度，
  - 提高数值稳定性并减少显存/计算开销。

### 5.4 预热权重的使用方式

`tools/task2_maml_pretrain.py` 会读取对应 fold 的 tuned 配置文件，例如：

- Fold1：`configs/task2_10shot_fold1_tuned.yaml`

脚本内部会：

- 根据该配置构建与训练阶段完全一致的模型；
- 在该 fold 的 10-shot 训练集上执行上述 MAML-lite 预热；
- 最终将只包含 `model_state_dict` 的权重保存到：
  - Fold1：`checkpoints/task2_10shot/task2_10shot_fold1_tuned_maml_init.pth`
  - Fold2：`checkpoints/task2_10shot/task2_10shot_fold2_tuned_maml_init.pth`
  - Fold3：`checkpoints/task2_10shot/task2_10shot_fold3_tuned_maml_init.pth`

对应地，在每个 fold 的 tuned 配置中设置：

```yaml
model:
  ...
  init_checkpoint: "./checkpoints/task2_10shot/task2_10shot_fold{k}_tuned_maml_init.pth"
```

在 `tools/train.py` 中，构建完模型后会自动检查该字段：

- 若存在且文件路径有效，则加载该 `init_checkpoint`（`strict=False`），
- 从而实现：
  - **ImageNet 预训练 → MAML-lite 预热 → 正式 10-shot 微调** 的完整流程。

---

## 6. 训练与评估流程

### 6.1 每个 fold 的训练流程（MAML-lite + tuned）

以下命令均在项目根目录 `CropLeaf/` 下运行。

#### 步骤一：MAML-lite 预热

**Fold 1：**

```bash
python tools/task2_maml_pretrain.py \
  --config configs/task2_10shot_fold1_tuned.yaml \
  --n-way 10 --k-shot 4 --q-query 4 --episodes 10 --first-order
```

**Fold 2：**

```bash
python tools/task2_maml_pretrain.py \
  --config configs/task2_10shot_fold2_tuned.yaml \
  --n-way 10 --k-shot 4 --q-query 4 --episodes 10 --first-order
```

**Fold 3：**

```bash
python tools/task2_maml_pretrain.py \
  --config configs/task2_10shot_fold3_tuned.yaml \
  --n-way 10 --k-shot 4 --q-query 4 --episodes 10 --first-order
```

执行后会分别生成：

- `task2_10shot_fold1_tuned_maml_init.pth`
- `task2_10shot_fold2_tuned_maml_init.pth`
- `task2_10shot_fold3_tuned_maml_init.pth`

保存路径均在 `checkpoints/task2_10shot/` 下。

#### 步骤二：基于 MAML-lite 初始化的微调训练（tuned 配置）

**Fold 1：**

```bash
python tools/train.py --config configs/task2_10shot_fold1_tuned.yaml --task classification
```

**Fold 2：**

```bash
python tools/train.py --config configs/task2_10shot_fold2_tuned.yaml --task classification
```

**Fold 3：**

```bash
python tools/train.py --config configs/task2_10shot_fold3_tuned.yaml --task classification
```

训练过程中会：

- 使用早停策略根据 `val_macro_f1` 选择最佳 epoch；
- 将最优模型权重保存到：
  - Fold1：`checkpoints/task2_10shot/fold1_tuned/best_model.pth`
  - Fold2：`checkpoints/task2_10shot/fold2_tuned/best_model.pth`
  - Fold3：`checkpoints/task2_10shot/fold3_tuned/best_model.pth`

### 6.2 在官方验证集上的评估

评估脚本：`tools/task2_eval_val.py`

**单折评估**（例如 Fold1）：

```bash
python tools/task2_eval_val.py \
  --data-root data/raw/validationset/images \
  --configs configs/task2_10shot_fold1_tuned.yaml
```

脚本会：

- 加载该 fold 对应的 best checkpoint；
- 在官方验证集上推理，计算 Accuracy 和 Macro F1；
- 将预测保存到：
  - `evaluation_results/task2_10shot/task2_10shot_fold1.csv`（Fold1）

其他 fold 替换对应 config 即可。

### 6.3 三折 ensemble 评估

为了充分利用三折不同的 10-shot 划分和随机性，对三折模型做 softmax 概率平均融合：

```bash
python tools/task2_eval_val.py \
  --data-root data/raw/validationset/images \
  --configs \
    configs/task2_10shot_fold1_tuned.yaml \
    configs/task2_10shot_fold2_tuned.yaml \
    configs/task2_10shot_fold3_tuned.yaml
```

脚本将：

- 分别评估三个 fold 的模型，输出各自的 Accuracy 和 Macro F1；
- 对三折预测的 softmax 概率取平均，得到 ensemble 预测；
- 计算 ensemble 的 Accuracy 和 Macro F1；
- 保存 ensemble 预测到：
  - `evaluation_results/task2_10shot/task2_10shot_ensemble.csv`
- 将详细指标写入：
  - `evaluation_results/task2_10shot/metrics.json`

---

## 7. 实验结果

### 7.1 最终 MAML-lite + tuned 结果（官方验证集）

从最新一次 `tools/task2_eval_val.py` 的输出中得到：

- **Fold 1**
  - Accuracy：**0.5625**
  - Macro F1：**0.5108**
- **Fold 2**
  - Accuracy：**0.5321**
  - Macro F1：**0.4717**
- **Fold 3**
  - Accuracy：**0.5200**
  - Macro F1：**0.4690**

- **三折 ensemble（softmax 均值融合）**
  - Accuracy：**0.6578**
  - **Macro F1：0.6036**

在每类仅 10 张训练样本的极端条件下，Macro F1 达到 **0.60+**，说明整体方案在该任务上表现良好。

### 7.2 Baseline vs. MAML-lite 对比（定性）

- **Baseline：无 MAML-lite，仅使用 tuned 配置**
  - 三折 ensemble Macro F1 约为 **0.5714**（前期实验结果）；
- **MAML-lite + tuned**
  - 三折 ensemble Macro F1 提升到 **0.6036**。

即：加入 MAML-lite 预热后，在官方验证集上获得了约 **+0.03** 的 Macro F1 绝对提升。

---

## 8. 分析与讨论

### 8.1 三折 ensemble 的作用

- 在 10-shot 极少样本场景下，每个 fold 的单模模型表现波动较大（Macro F1 大约在 0.47–0.51 范围）；
- 不同 fold 使用不同的 10-shot 划分与随机种子，单折之间的错误模式具有一定互补性；
- 对三折模型进行 softmax 概率平均融合后：
  - 整体 Accuracy 与 Macro F1 均明显提升；
  - 模型对特定类别划分的敏感性下降，性能更稳定。

### 8.2 MAML-lite 预热的效果和注意点

- 直接套用 MAML 而不注意 episode 设计和优化细节，可能会导致性能下降；
- 本实验中采用了相对保守的 MAML-lite 设置（10-way, 4-shot, 4-query, 10 个 episode，一阶近似）：
  - 单个 episode 的 outer accuracy 较低，但整体上能把初始化推向更适合 10-shot 任务的区域；
  - 在这一初始化上进行常规微调，最终 ensemble Macro F1 得到可观的提升；
- 实践经验：MAML 更多是一个“轻微 nudging”的预热，
  - 不宜在外循环做太多步骤或使用过大的 outer_lr，
  - 否则可能破坏 ImageNet 预训练的良好特征。

### 8.3 关键技术点总结

在本任务中，对性能贡献较大的关键组件包括：

- **数据增强**：RandAugment + ColorJitter + RandomResizedCrop，在 10-shot 场景下极大丰富了数据多样性；
- **类别加权损失**：`1/sqrt(n_i)` 的 class weight 提升了 Macro F1；
- **冻结-解冻训练策略**：先稳定训练分类头，再联合微调 backbone，有助于防止一开始就“破坏”预训练特征；
- **MAML-lite 预热**：在 ImageNet 初始化基础上针对 10-shot 数据做小幅元学习适配，为后续微调提供了更好的起点；
- **三折 ensemble**：显著降低了单折结果的随机性，提高了最终指标。

---

## 9. 可复现性与环境说明

- 代码仓库：当前 `CropLeaf` 项目；
- 主要相关脚本：
  - `tools/task2_make_10shot.py`：10-shot 三折划分；
  - `tools/dataset.py`：数据集、增强与 AugmentedRepeatDataset；
  - `tools/train.py`：通用训练脚本（包含 Task2 的特殊逻辑，如冻结/解冻、类别权重、早停等）；
  - `models/heads.py`：FewShotClassificationHead 实现；
  - `models/meta.py`：MAML 元学习器实现；
  - `tools/task2_maml_pretrain.py`：Task2 专用的 MAML-lite 预热脚本；
  - `tools/task2_eval_val.py`：在官方验证集上的评估与三折 ensemble；
- 依赖环境：
  - 详见项目根目录下的 `requirements.txt`（包含 PyTorch、torchvision、scikit-learn 等）；
- 硬件环境：
  - 实验在支持 CUDA 的 GPU 上完成，10-shot 训练与 MAML-lite 预热均可在可接受时间内完成（单 fold 级别为数分钟）。

---

## 10. 总结

在 61 类农作物病害的 **极端 10-shot** 场景下，本实验设计并实现了如下完整方案：

1. 基于官方标注构建 3-fold 10-shot 划分；
2. 使用 **ResNet50 + 小型分类头**，配合强数据增强和类别加权；
3. 采用 **先冻结后解冻** 的训练策略，并引入 early stopping 防止过拟合；
4. 在正式微调前加入 **MAML-lite 元学习预热阶段**，对初始化进行少量适配；
5. 对三折模型进行 **softmax 概率平均融合**，在官方验证集上获得最终表现。

最终，系统在官方验证集上达到了 **Macro F1 = 0.6036** 的成绩，
表明在不引入额外真实数据的前提下，通过数据增强、类别重加权、冻结-解冻训练策略与 MAML-lite 元学习等技术的组合，可以在极端少样本农作物病害分类任务中取得较为理想的效果。
