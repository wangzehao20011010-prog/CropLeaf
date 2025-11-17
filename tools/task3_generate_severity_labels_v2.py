"""
Task3 V2: 生成3级严重度标签（健康、一般疾病、严重疾病）
按10种作物分组，过滤非目标作物
"""
import json
import os
from collections import Counter

def generate_severity_labels():
    # 加载61类到严重度的映射
    with open('data/disease_severity_mapping.json', 'r', encoding='utf-8') as f:
        severity_map = json.load(f)
    
    # 加载原始标注
    with open('data/cleaned/annotations.json', 'r', encoding='utf-8') as f:
        annotations = json.load(f)
    
    print(f"📦 原始样本数: {len(annotations)}")
    print(f"📋 标签映射: {len(severity_map['mapping'])} 类")
    
    # 生成新标注
    new_annotations = []
    crop_stats = Counter()
    severity_stats = Counter()
    filtered_out = 0
    
    target_crops = set(severity_map['target_crops'])
    
    for ann in annotations:
        disease_class = ann['disease_class']
        class_str = str(disease_class)
        
        if class_str not in severity_map['mapping']:
            print(f"⚠️  警告: 类别 {disease_class} 未在映射中，跳过")
            filtered_out += 1
            continue
        
        info = severity_map['mapping'][class_str]
        crop = info['crop']
        
        # 只保留10种目标作物
        if crop not in target_crops:
            filtered_out += 1
            continue
        
        severity_level = info['severity']  # 0/1/2
        
        new_annotations.append({
            'image_id': ann['image_id'],
            'crop': crop,
            'original_disease_class': disease_class,
            'disease_name': info['disease'],
            'severity_level': severity_level,  # 0:健康, 1:一般疾病, 2:严重疾病
            'reason': info['reason']
        })
        
        crop_stats[crop] += 1
        severity_stats[severity_level] += 1
    
    print(f"\n✅ 生成新标注: {len(new_annotations)} 样本")
    print(f"❌ 过滤掉: {filtered_out} 样本（非目标作物）")
    
    # 打印统计信息
    print(f"\n📊 严重度分布:")
    for level in [0, 1, 2]:
        count = severity_stats[level]
        pct = count / len(new_annotations) * 100
        level_name = severity_map['severity_levels'][str(level)]
        print(f"  {level_name}: {count} ({pct:.1f}%)")
    
    print(f"\n🌾 作物分布:")
    for crop, count in sorted(crop_stats.items(), key=lambda x: -x[1]):
        pct = count / len(new_annotations) * 100
        print(f"  {crop.capitalize()}: {count} ({pct:.1f}%)")
    
    # 保存新标注
    output_path = 'data/severity_3class.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(new_annotations, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 已保存到: {output_path}")
    
    # 按作物分组保存（可选）
    crop_groups = {}
    for ann in new_annotations:
        crop = ann['crop']
        if crop not in crop_groups:
            crop_groups[crop] = []
        crop_groups[crop].append(ann)
    
    os.makedirs('data/crop_groups', exist_ok=True)
    for crop, crop_anns in crop_groups.items():
        crop_path = f'data/crop_groups/{crop}_severity.json'
        with open(crop_path, 'w', encoding='utf-8') as f:
            json.dump(crop_anns, f, indent=2, ensure_ascii=False)
        print(f"  └─ {crop}: {len(crop_anns)} samples → {crop_path}")
    
    return new_annotations

if __name__ == '__main__':
    generate_severity_labels()
