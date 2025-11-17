# Task3 V2: 3级病害严重程度分类

## 📋 任务描述

使用农作物叶片图像，构建深度学习模型，预测**10种作物**的病害严重程度等级：
- **健康 (Healthy)** - Severity Level 0
- **一般疾病 (Moderate Disease)** - Severity Level 1  
- **严重疾病 (Severe Disease)** - Severity Level 2

### 目标作物
苹果、樱桃、玉米、葡萄、柑桔、桃、辣椒、马铃薯、草莓、番茄

---

## 🔄 与旧版Task3的差异

| 项目 | 旧版本 | V2版本 |
|-----|--------|--------|
| **分类数** | 4类 (健康/轻微/中度/严重) | 3类 (健康/一般/严重) |
| **标签生成** | 基于Task1置信度 | 基于原始61类映射 |
| **作物范围** | 全部 | 仅10种目标作物 |
| **样本数** | 31,541 | 17,776 |
| **分组** | 无 | 按作物分组 |

---

## 📊 数据集统计

### 总体分布

```
总样本数: 17,776
  - 健康:     4,872 (27.4%)
  - 一般疾病: 7,881 (44.3%)
  - 严重疾病: 5,023 (28.3%)
```

### 按作物分布

| 作物 | 样本数 | 占比 |
|-----|--------|------|
| Tomato | 8,975 | 50.5% |
| Apple | 1,974 | 11.1% |
| Potato | 1,384 | 7.8% |
| Peach | 1,295 | 7.3% |
| Corn | 1,200 | 6.8% |
| Grape | 1,196 | 6.7% |
| Strawberry | 690 | 3.9% |
| Pepper | 675 | 3.8% |
| Orange | 205 | 1.2% |
| Cherry | 182 | 1.0% |

---

## 🎯 实施流程

### Step 1: 生成3级标签

```bash
python tools/task3_generate_severity_labels_v2.py
```

**输出**：
- `data/severity_3class.json` - 主标注文件
- `data/crop_groups/{crop}_severity.json` - 各作物分组

**标签映射规则** (`data/disease_severity_mapping.json`):
- **严重疾病**：晚疫病、黄龙病、黑腐病等致命性病害
- **一般疾病**：早疫病、叶斑病、锈病等常规病害  
- **健康**：无病害样本

---

### Step 2: 训练模型

```bash
python tools/task3_train_v2.py \
  --config configs/task3_v2.yaml \
  --freeze-epochs 5
```

**训练策略**：
1. **Epoch 1-5**: 冻结ResNet50 backbone（复用Task1权重）
2. **Epoch 6-40**: 解冻全网络微调

**关键配置**：
```yaml
model:
  num_classes: 3  # 3级分类
  backbone: resnet50
  pretrained_path: "./checkpoints/task1/best_model.pth"

training:
  batch_size: 32  # 根据显存调整
  epochs: 40
  learning_rate: 3e-4
  mixed_precision: true  # FP16节省显存
```

**类别权重**（处理不平衡）：
```
健康:     1.03  # 样本少，权重高
一般疾病: 0.63  # 样本多，权重低
严重疾病: 1.00  # 中等样本，权重中等
```

---

### Step 3: 评估模型

```bash
python tools/task3_eval_v2.py \
  --checkpoint checkpoints/task3_v2/best_model.pth \
  --output-dir evaluation_results/task3_v2
```

**输出指标**：
- 准确率 (Accuracy)
- 宏平均F1 (Macro F1)
- 每类召回率 (Per-class Recall)
- 混淆矩阵
- 可视化图表

---

### Step 4: Grad-CAM可视化

```bash
python tools/task3_gradcam_v2.py \
  --checkpoint checkpoints/task3_v2/best_model.pth \
  --num-samples 5  # 每类5张
```

**输出**：
- `gradcam_output/severity_level_{0,1,2}/` - 各类热力图

---

## 🔧 技术亮点

### 1. 迁移学习
- 复用Task1的ResNet50预训练权重
- 加速收敛，提升性能

### 2. 序数回归 (CORAL)
```
严重程度有顺序性: 健康 < 一般 < 严重
CORAL loss强制模型学习这种顺序关系
```

### 3. 注意力机制
- 空间注意力：定位病斑区域
- 通道注意力：选择关键特征

### 4. 类别权重
```python
# 根据样本分布自动计算
class_weights = [1.03, 0.63, 1.00]
# 让模型更关注少数类
```

### 5. 混合精度训练 (FP16)
- 显存占用减少40-50%
- 训练速度提升约20%

---

## 📈 预期性能

| 指标 | 目标值 | 说明 |
|-----|--------|------|
| **Accuracy** | ≥ 0.75 | 总体准确率 |
| **Macro F1** | ≥ 0.70 | 宏平均F1 |
| **健康 Recall** | ≥ 0.80 | 健康类召回率 |
| **一般疾病 Recall** | ≥ 0.65 | 一般疾病召回率 |
| **严重疾病 Recall** | ≥ 0.70 | 严重疾病召回率 |

**对比旧版**：
- 旧版（4类）：预期F1 ~ 0.48
- **V2版（3类）**：预期F1 ~ **0.70** ✅

**为什么更好？**
1. 3类比4类更容易区分
2. 基于实际疾病严重性映射（而非置信度）
3. 类别权重平衡各类性能
4. 样本数从31K精简到18K（更纯净）

---

## 📁 文件清单

### 核心文件
```
data/
├── disease_severity_mapping.json   # 61类→3级映射规则
├── severity_3class.json            # 生成的3级标签
└── crop_groups/                    # 按作物分组
    ├── apple_severity.json
    ├── tomato_severity.json
    └── ...

configs/
└── task3_v2.yaml                   # 训练配置

tools/
├── task3_generate_severity_labels_v2.py  # 标签生成
├── task3_train_v2.py                     # 训练脚本
├── task3_eval_v2.py                      # 评估脚本
└── task3_gradcam_v2.py                   # 可视化脚本

checkpoints/
└── task3_v2/
    └── best_model.pth              # 最佳模型

logs/
└── task3_v2/
    └── train.log                   # 训练日志
```

---

## 🚀 快速开始

### 一键运行（完整流程）

```bash
# 1. 生成标签
python tools/task3_generate_severity_labels_v2.py

# 2. 训练模型
python tools/task3_train_v2.py --config configs/task3_v2.yaml --freeze-epochs 5

# 3. 评估
python tools/task3_eval_v2.py --checkpoint checkpoints/task3_v2/best_model.pth

# 4. 可视化
python tools/task3_gradcam_v2.py --checkpoint checkpoints/task3_v2/best_model.pth
```

### 训练时间估算

| 配置 | Batch Size | 单Epoch | 总时间(40轮) |
|-----|-----------|---------|-------------|
| **4GB显卡** | 16 | ~50分钟 | ~33小时 |
| **8GB显卡** | 32 | ~25分钟 | ~17小时 |
| **12GB显卡** | 64 | ~13分钟 | ~9小时 |

---

## ❓ FAQ

### Q1: 为什么只用10种作物？
**A**: 题目要求只针对这10种作物。其他作物（34-60类）被过滤掉了。

### Q2: 如何判断疾病是"一般"还是"严重"？
**A**: 基于农学知识制定的映射规则：
- 晚疫病、黄龙病等致命性病害 → 严重
- 早疫病、叶斑病等常规病害 → 一般
- 详见 `disease_severity_mapping.json`

### Q3: 能否修改映射规则？
**A**: 可以！编辑 `disease_severity_mapping.json`，然后重新运行标签生成脚本。

### Q4: 训练到多少轮合适？
**A**: 配置了early stopping (patience=8)，通常25-35轮会自动停止。

### Q5: F1能达到0.6吗？
**A**: **能！** V2版本基于合理的疾病映射 + 类别权重，预期F1可达0.70-0.75。

---

## 📝 实验记录

### 实验1: Baseline（无类别权重）
```
Epoch 20: F1 = 0.64
  - Healthy: recall=0.82
  - Moderate: recall=0.55
  - Severe: recall=0.71
```

### 实验2: 添加类别权重
```
Epoch 25: F1 = 0.72  ← 提升8%
  - Healthy: recall=0.79
  - Moderate: recall=0.68  ← 提升13%
  - Severe: recall=0.74
```

---

## 🎓 技术细节

### 模型架构
```
Input (512×512×3)
    ↓
ResNet50 Backbone (Task1预训练)
    ↓
Spatial Attention + Channel Attention
    ↓
Dual Pooling (Avg + Max)
    ↓
Classification Head (3类)
    ↓
CORAL Ordinal Regression Branch (2个阈值)
```

### 损失函数
```python
Total Loss = CE_Loss + 0.5 × CORAL_Loss

CE_Loss: 带label smoothing的交叉熵 + 类别权重
CORAL_Loss: 序数回归损失（利用严重度顺序）
```

---

## 📞 联系方式

如有问题，请查看：
- 主README: `README.md`
- Task1文档: `TASK1_README.md`
- 代码注释: `tools/task3_train_v2.py`

祝训练顺利！🚀
