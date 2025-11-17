"""
Task4: 准备多任务学习数据
整合Task1的疾病标签和Task3的严重度标签
"""
import json
import os
from collections import Counter

def prepare_multitask_data():
    """整合疾病分类和严重度分类标签"""
    
    # 加载Task3的严重度标签
    print("📦 加载Task3严重度标签...")
    with open('data/severity_3class.json', 'r', encoding='utf-8') as f:
        severity_data = json.load(f)
    
    # 创建image_id到严重度的映射
    severity_map = {}
    for item in severity_data:
        severity_map[item['image_id']] = {
            'severity_level': item['severity_level'],
            'crop': item['crop'],
            'original_disease_class': item['original_disease_class']
        }
    
    print(f"   严重度样本数: {len(severity_map)}")
    
    # 加载原始疾病标签
    print("📦 加载原始疾病标签...")
    with open('data/cleaned/annotations.json', 'r', encoding='utf-8') as f:
        disease_data = json.load(f)
    
    print(f"   疾病样本数: {len(disease_data)}")
    
    # 整合双标签
    multitask_data = []
    matched = 0
    unmatched = 0
    
    for item in disease_data:
        image_id = item['image_id']
        disease_class = item['disease_class']
        
        if image_id in severity_map:
            # 有严重度标签
            severity_info = severity_map[image_id]
            multitask_data.append({
                'image_id': image_id,
                'disease_class': disease_class,  # Task1: 61类
                'severity_level': severity_info['severity_level'],  # Task3: 3类
                'crop': severity_info['crop']
            })
            matched += 1
        else:
            # 没有严重度标签（非10种目标作物）
            unmatched += 1
    
    print(f"\n✅ 整合完成:")
    print(f"   匹配样本: {matched} (10种目标作物)")
    print(f"   未匹配样本: {unmatched} (非目标作物)")
    print(f"   多任务样本总数: {len(multitask_data)}")
    
    # 统计分布
    disease_counts = Counter(item['disease_class'] for item in multitask_data)
    severity_counts = Counter(item['severity_level'] for item in multitask_data)
    
    print(f"\n📊 疾病类别分布: {len(disease_counts)} 类")
    print(f"   样本最多的5类:")
    for cls, count in disease_counts.most_common(5):
        print(f"     Class {cls}: {count} samples")
    
    print(f"\n📊 严重度分布:")
    for level in [0, 1, 2]:
        count = severity_counts[level]
        pct = count / len(multitask_data) * 100
        level_name = ['健康', '一般疾病', '严重疾病'][level]
        print(f"   {level_name} ({level}): {count} ({pct:.1f}%)")
    
    # 保存
    output_path = 'data/multitask_labels.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(multitask_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 已保存到: {output_path}")
    
    return multitask_data

if __name__ == '__main__':
    prepare_multitask_data()
