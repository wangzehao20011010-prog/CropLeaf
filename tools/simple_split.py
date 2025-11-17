"""
简单高效的数据划分脚本 - Task1专用
90% train / 10% val，分层抽样保证类别平衡
"""
import os
import json
import random
import argparse
from collections import defaultdict, Counter
from pathlib import Path


def stratified_split(annotations, train_ratio=0.9, seed=42):
    """分层抽样划分数据集"""
    random.seed(seed)
    
    # 按类别分组
    class_to_samples = defaultdict(list)
    for item in annotations:
        class_id = item['disease_class']
        class_to_samples[class_id].append(item)
    
    train_samples = []
    val_samples = []
    
    print(f"按类别进行分层抽样 (train_ratio={train_ratio}):")
    
    for class_id, samples in class_to_samples.items():
        # 打乱样本
        random.shuffle(samples)
        
        # 计算训练集数量
        n_total = len(samples)
        n_train = max(1, int(n_total * train_ratio))  # 确保每类至少有1个训练样本
        
        # 划分
        train_class_samples = samples[:n_train]
        val_class_samples = samples[n_train:]
        
        train_samples.extend(train_class_samples)
        val_samples.extend(val_class_samples)
        
        print(f"  类别 {class_id}: {n_total} -> train({len(train_class_samples)}) + val({len(val_class_samples)})")
    
    return train_samples, val_samples


def main():
    parser = argparse.ArgumentParser(description="简单数据划分 - Task1")
    parser.add_argument('--annotations', required=True, help='标注文件路径')
    parser.add_argument('--output_dir', required=True, help='输出目录')
    parser.add_argument('--train_ratio', default=0.9, type=float, help='训练集比例')
    parser.add_argument('--seed', default=42, type=int, help='随机种子')
    
    args = parser.parse_args()
    
    print("🚀 开始Task1数据划分...")
    
    # 1. 加载标注文件
    print(f"📖 加载标注文件: {args.annotations}")
    with open(args.annotations, 'r', encoding='utf-8') as f:
        annotations = json.load(f)
    
    print(f"总样本数: {len(annotations)}")
    
    # 2. 统计类别分布
    class_counts = Counter([item['disease_class'] for item in annotations])
    print(f"类别数量: {len(class_counts)}")
    print(f"类别分布: 最少 {min(class_counts.values())}张, 最多 {max(class_counts.values())}张")
    
    # 3. 分层划分
    train_samples, val_samples = stratified_split(
        annotations, 
        train_ratio=args.train_ratio,
        seed=args.seed
    )
    
    # 4. 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 5. 保存划分结果
    task1_split = {
        'train': train_samples,
        'val': val_samples,
        'split_info': {
            'total_samples': len(annotations),
            'train_samples': len(train_samples),
            'val_samples': len(val_samples),
            'train_ratio': len(train_samples) / len(annotations),
            'num_classes': len(class_counts),
            'seed': args.seed
        }
    }
    
    output_path = os.path.join(args.output_dir, 'task1_split.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(task1_split, f, ensure_ascii=False, indent=2)
    
    # 6. 验证类别平衡
    train_classes = Counter([item['disease_class'] for item in train_samples])
    val_classes = Counter([item['disease_class'] for item in val_samples])
    
    print(f"\n✅ 数据划分完成!")
    print(f"📊 划分统计:")
    print(f"  - 训练集: {len(train_samples)} 样本, {len(train_classes)} 类别")
    print(f"  - 验证集: {len(val_samples)} 样本, {len(val_classes)} 类别") 
    print(f"  - 实际比例: {len(train_samples)/(len(train_samples)+len(val_samples)):.3f}")
    print(f"📁 输出文件: {output_path}")
    
    # 检查是否有类别缺失
    missing_in_train = set(class_counts.keys()) - set(train_classes.keys())
    missing_in_val = set(class_counts.keys()) - set(val_classes.keys())
    
    if missing_in_train:
        print(f"⚠️  训练集缺失类别: {missing_in_train}")
    if missing_in_val:
        print(f"⚠️  验证集缺失类别: {missing_in_val}")
    
    print(f"\n🎯 Task1数据划分完成，可以开始训练了！")


if __name__ == "__main__":
    main()
