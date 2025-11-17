"""
分析61类疾病标签，提取作物和疾病信息
"""
import json
import os
from collections import Counter, defaultdict
import re

# 加载标注
with open('data/cleaned/annotations.json', 'r', encoding='utf-8') as f:
    annotations = json.load(f)

print(f"总样本数: {len(annotations)}")
print(f"类别范围: {min(a['disease_class'] for a in annotations)} - {max(a['disease_class'] for a in annotations)}")

# 统计每个类别的样本数
class_counts = Counter(a['disease_class'] for a in annotations)
print(f"\n类别数: {len(class_counts)}")
print("\n类别分布（前20）:")
for cls, count in sorted(class_counts.items())[:20]:
    print(f"  Class {cls}: {count} samples")

# 分析image_id模式，提取作物信息
class_samples = defaultdict(list)
for ann in annotations[:1000]:  # 先看前1000个
    class_samples[ann['disease_class']].append(ann['image_id'])

print("\n\n==== 各类别样本示例 ====")
for cls in sorted(class_samples.keys())[:10]:
    print(f"\nClass {cls}:")
    for img_id in class_samples[cls][:3]:
        print(f"  - {img_id}")

# 尝试从文件名提取作物名
crop_keywords = ['apple', 'cherry', 'corn', 'grape', 'orange', 'peach', 'pepper', 'potato', 'strawberry', 'tomato']
crop_pattern = re.compile('|'.join(crop_keywords), re.IGNORECASE)

crop_detection = defaultdict(list)
for ann in annotations[:5000]:
    match = crop_pattern.search(ann['image_id'])
    if match:
        crop = match.group().lower()
        crop_detection[crop].append(ann['disease_class'])

print("\n\n==== 作物检测结果 ====")
for crop, classes in sorted(crop_detection.items()):
    unique_classes = set(classes)
    print(f"{crop.capitalize()}: {len(classes)} samples, {len(unique_classes)} classes")
    print(f"  Classes: {sorted(unique_classes)[:10]}")
