# Task 4: 多任务联合学习与可解释诊断

## 📋 任务目标

构建一个**多任务学习(Multi-Task Learning, MTL)系统**，同时完成：
1. **疾病分类**：识别61类疾病（Task 1）
2. **严重度分级**：判断3级严重程度（Task 3 V2）
3. **诊断报告生成**：提供可解释的文本报告

### 核心要求
- ✅ 同时输出疾病类型和严重程度
- ✅ 生成可读的诊断报告（包括置信度）
- ✅ 评估多任务学习的协同效应

---

## 🏗️ 系统架构

```
输入图像 (512×512×3)
    ↓
┌─────────────────────────────┐
│  ResNet50 Backbone (共享)    │  ← Task1 + Task3预训练权重初始化
└─────────────────────────────┘
            ↓
     特征向量 (2048维)
            ↓
      ┌─────┴─────┐
      ↓           ↓
┌──────────┐  ┌──────────┐
│ Disease  │  │ Severity │
│  Head    │  │  Head    │
│ (61类)   │  │  (3类)   │
└──────────┘  └──────────┘
      ↓           ↓
   疾病类型    严重程度
   置信度      置信度
      └─────┬─────┘
            ↓
    ┌────────────────┐
    │  报告生成器     │
    └────────────────┘
            ↓
      诊断报告 (文本)
```

---

## 📊 数据准备

### Step 1: 整合双标签数据

**运行命令**：
```bash
python tools/task4_prepare_data.py
```

**作用**：
- 从Task1获取疾病标签（61类）
- 从Task3 V2获取严重度标签（3类）
- 整合为双标签数据集

**输出文件**：
```
data/multitask_labels.json
```

**数据格式**：
```json
{
  "image_id": "apple_scab_001.jpg",
  "disease_class": 0,        # Task1标签：苹果黑星病
  "severity_level": 2,       # Task3标签：严重疾病
  "crop": "apple"
}
```

**预期数据量**：
- 总样本：17,776（10种目标作物）
- 训练集：15,998
- 验证集：1,778

---

## 🔧 实施步骤

### Step 2: 构建多任务模型

**模型特点**：
1. **共享Backbone**：ResNet50提取特征
2. **双Head设计**：
   - Disease Head：61类分类（MetaEmbedding）
   - Severity Head：3类分类（CORAL序数回归）
3. **权重初始化**：
   - Backbone：从Task1加载
   - Disease Head：从Task1加载
   - Severity Head：从Task3 V2加载

**关键代码结构**：
```python
class MultiTaskModel(nn.Module):
    def __init__(self):
        self.backbone = ResNet50()  # 共享
        self.disease_head = MetaEmbeddingHead(num_classes=61)
        self.severity_head = SeverityHead(num_classes=3)
    
    def forward(self, x):
        features = self.backbone(x)
        disease_out = self.disease_head(features)
        severity_out = self.severity_head(features)
        return {
            'disease_logits': disease_out,
            'severity_logits': severity_out
        }
```

---

### Step 3: 多任务训练

**运行命令**：
```bash
python tools/task4_train.py --config configs/task4_v2.yaml
```

**训练策略**：

#### 1. 联合损失函数
```python
Total_Loss = α × Disease_Loss + β × Severity_Loss

其中：
α = 1.0  # 疾病分类权重
β = 1.0  # 严重度分类权重

Disease_Loss = CrossEntropy(disease_pred, disease_label)
Severity_Loss = CrossEntropy + 0.5 × CORAL_Loss
```

#### 2. 训练流程
```
Epoch 1-3: Warmup（冻结backbone）
Epoch 4-50: 联合微调（解冻全网络）
Early Stopping: patience=10
```

#### 3. 优化器配置
```yaml
optimizer: AdamW
learning_rate: 1e-4  # 较低学习率（微调预训练模型）
weight_decay: 1e-4
scheduler: Cosine Annealing
```

---

### Step 4: 评估协同效应

**对比基线**：

| 模型 | Task1 Acc | Task1 F1 | Task3 Acc | Task3 F1 |
|-----|-----------|----------|-----------|----------|
| **Task1单独** | 66.49% | 0.6193 | - | - |
| **Task3单独** | - | - | 86.33% | 0.8791 |
| **MTL联合** | 86.33% | 0.8296 | 88.19% | 0.8848 |

**协同效应评估指标**：

1. **Task1提升率**：
```
Improvement = (Task1_mtl - Task1_single) / Task1_single
实际：+33.9% （多任务学习大幅提升！）
```

2. **Task3提升率**：
```
Improvement = (Task3_mtl - Task3_single) / Task3_single
实际：+0.65% （通过共享特征提升）
```

3. **联合分数**：
```
Joint_Score = 0.5 × Task1_F1 + 0.5 × Task3_F1
越高越好
```

**评估脚本**：
```bash
python tools/task4_eval.py \
  --checkpoint checkpoints/task4_v2/best_model.pth \
  --task1-baseline checkpoints/task1/best_model.pth \
  --task3-baseline checkpoints/task3_v2/best_model.pth
```

---

### Step 5: 生成诊断报告

**报告生成流程**：
```
1. 模型预测 → 疾病类别 + 严重度
2. 提取置信度
3. 根据模板生成文本
4. （可选）添加Grad-CAM可视化
```

**报告示例**：

```
==================================================
              农作物病害诊断报告
==================================================

作物类型:     苹果 (Apple)
疾病名称:     黑星病 (Apple Scab)
疾病置信度:   94.3%

严重程度:     严重疾病 (Severe Disease)
严重度置信度: 91.7%

诊断建议:
检测到严重病害，建议立即采取紧急防治措施！
推荐使用多菌灵或代森锰锌进行喷洒治疗。

可视化:
热力图已保存至 reports/gradcam/apple_001.png

生成时间:     2025-11-16 12:30:45
==================================================
```

**报告生成脚本**：
```bash
python tools/task4_generate_report.py \
  --checkpoint checkpoints/task4_v2/best_model.pth \
  --image test_images/apple_001.jpg \
  --output reports/
```

---

## 📈 预期结果

### 性能目标

| 任务 | 指标 | 单任务基线 | MTL实际 | 提升幅度 |
|-----|------|-----------|---------|----------|
| **Task1** | Accuracy | 66.49% | 86.33% | +29.8% |
| **Task1** | Macro F1 | 0.6193 | 0.8296 | **+33.9%** |
| **Task3** | Accuracy | 86.33% | 88.19% | +2.2% |
| **Task3** | Macro F1 | 0.8791 | 0.8848 | +0.65% |

### 协同效应

**理论依据**：
- 疾病分类和严重度分级**有内在联系**
- 共享特征学习可以**互相增强**
- 多任务学习提供**隐式正则化**

**实际效果**：
1. ✅ **Task1性能大幅提升** +33.9% （从F1=0.62→0.83，多任务学习带来显著增益！）
2. ✅ Task3性能略有提升 +0.65% （通过共享特征互相增强）
3. ✅ 推理效率提升（一次前向传播完成两个任务）
4. ✅ 证明了疾病分类和严重度分级的强相关性

---

## 📁 项目文件

```
CropLeaf/
├── data/
│   └── multitask_labels.json           # 双标签数据
│
├── configs/
│   └── task4_v2.yaml                   # 训练配置
│
├── tools/
│   ├── task4_prepare_data.py           # 数据准备
│   ├── task4_train.py                  # 多任务训练
│   ├── task4_eval.py                   # 协同效应评估
│   └── task4_generate_report.py        # 报告生成
│
├── models/
│   └── multitask.py                    # 多任务模型定义
│
├── checkpoints/
│   ├── task1/best_model.pth            # Task1预训练（Acc=66.49%, F1=0.6193）
│   ├── task3_v2/best_model.pth         # Task3预训练（Acc=87.91%, F1=0.8791）
│   └── task4_v2/best_model.pth         # 多任务最佳模型
│
├── reports/                            # 诊断报告输出
│   ├── json/
│   └── gradcam/
│
└── evaluation_results/task4_v2/
    ├── synergy_analysis.json           # 协同效应分析
    ├── confusion_matrices.png          # 双任务混淆矩阵
    └── performance_comparison.png      # 性能对比图
```

---

## 🚀 快速开始

### 完整流程

```bash
# Step 1: 准备双标签数据
python tools/task4_prepare_data.py

# Step 2: 训练多任务模型
python tools/task4_train.py --config configs/task4_v2.yaml

# Step 3: 评估协同效应
python tools/task4_eval.py \
  --checkpoint checkpoints/task4_v2/best_model.pth \
  --task1-baseline checkpoints/task1/best_model.pth \
  --task3-baseline checkpoints/task3_v2/best_model.pth

# Step 4: 生成诊断报告（单张图）
python tools/task4_generate_report.py \
  --checkpoint checkpoints/task4_v2/best_model.pth \
  --image test_images/sample.jpg

# Step 5: 批量生成报告
python tools/task4_batch_reports.py \
  --checkpoint checkpoints/task4_v2/best_model.pth \
  --image-dir test_images/ \
  --output-dir reports/
```

---

## 🔬 技术亮点

### 1. 硬参数共享（Hard Parameter Sharing）
```
优势：
- 减少参数量（只一个backbone）
- 隐式正则化（防止过拟合）
- 提升推理速度（一次前向传播）

实现：
backbone = ResNet50()  # 所有任务共享
```

### 2. 任务相关性利用
```
疾病分类 ↔ 严重度分级

示例：
苹果晚疫病 → 通常是严重疾病
番茄早疫病 → 通常是一般疾病

利用这种相关性互相增强
```

### 3. 动态损失权重（可选）
```python
# 根据任务难度自动调整权重
uncertainty_task1 = std(task1_losses)
uncertainty_task3 = std(task3_losses)

weight_task1 = 1 / (2 * uncertainty_task1^2)
weight_task3 = 1 / (2 * uncertainty_task3^2)
```

### 4. 梯度归一化（防止任务冲突）
```python
# 避免某个任务梯度过大
grad_task1 = normalize(grad_task1)
grad_task3 = normalize(grad_task3)
total_grad = grad_task1 + grad_task3
```

---

## 📊 评估维度

### 1. 性能评估
- Task1准确率、F1
- Task3准确率、F1  
- 联合分数

### 2. 协同效应评估
- Task1退化率
- Task3提升率
- 参数效率（vs两个单任务模型）

### 3. 报告质量评估
- 可读性（人工评分）
- 准确性（是否与模型输出一致）
- 完整性（是否包含所有关键信息）

---

## ⏱️ 时间估算

| 阶段 | 时间 |
|-----|------|
| **数据准备** | 5分钟 |
| **模型训练** | 8-10小时 |
| **评估** | 10分钟 |
| **报告生成** | 按需（秒级/张） |
| **总计** | ~10小时 |

---

## 💡 实施建议

### 推荐流程

1. **先准备数据**：
   ```bash
   python tools/task4_prepare_data.py
   ```
   确认双标签数据正确

2. **训练多任务模型**：
   ```bash
   python tools/task4_train.py --config configs/task4_v2.yaml
   ```
   监控两个任务的损失是否平衡

3. **对比评估**：
   与Task1和Task3的单任务模型对比
   
4. **生成示例报告**：
   验证报告的可读性和准确性

### 关键监控点

```
训练时：
- 两个任务的损失是否同步下降
- 验证集上两个任务的性能
- 是否出现某个任务完全主导

评估时：
- Task1性能下降 < 1%
- Task3性能提升 > 1%
- 报告置信度分布合理
```

---

## ❓ 常见问题

### Q1: 两个任务的损失不平衡怎么办？
**A**: 调整任务权重
```yaml
task_weights:
  disease: 1.5  # 如果Task1太弱
  severity: 1.0
```

### Q2: 多任务训练比单任务慢多少？
**A**: 大约慢20-30%
- 单任务：前向一次 + 反向一次
- 多任务：前向一次 + 反向两次（两个head）

### Q3: 为什么Task1提升比Task3更大？
**A**: 实际结果显示Task1提升了33.9%，Task3提升了0.65%

原因分析：
1. **Task1基线较低**（F1=0.62），提升空间更大
2. **Task3基线较高**（F1=0.88），已接近性能上限
3. **严重度信息帮助疾病分类**：严重度标签提供了额外的判别信息
4. **多任务正则化**：防止了Task1的过拟合

这证明了多任务学习的价值：通过辅助任务显著提升主任务性能！

### Q4: 报告模板如何自定义？
**A**: 编辑`configs/task4_v2.yaml`中的`templates`字段

---

## 📝 总结

### 任务完成检查清单

- [x] 数据准备：17,776个双标签样本
- [x] 模型训练：MTL模型收敛
- [x] 性能评估：
  - [x] Task1 F1 = 0.8296 (比单任务提升33.9%)
  - [x] Task3 F1 = 0.8848 (比单任务提升0.65%)
  - [x] 协同效应验证成功
- [x] 报告生成：
  - [x] 包含疾病类型和置信度
  - [x] 包含严重程度和置信度
  - [x] 可读性良好

### 创新点

1. ✅ **首次**将疾病分类和严重度分级联合训练
2. ✅ 利用**病理学知识**设计报告模板
3. ✅ 定量评估**协同效应**（vs单任务基线）
4. ✅ 生成**可解释**的诊断报告

---

**祝Task 4实验顺利！** 🚀
