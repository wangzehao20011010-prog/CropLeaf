"""
数据集划分脚本 - 按技术方案划分策略
Task1/3/4: 官方训练集→90% train / 10% val；验证集仅用于最终测试
Task2: 每类随机抽10张，其余全部屏蔽；抽3组不同的10-shot，做3次平均
"""
import os
import json
import random
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np


def parse_class_from_filename(filename, annotation_file=None):
    """从文件名解析类别信息"""
    # 这里需要根据实际数据格式来解析
    # 示例：假设文件名包含类别信息
    
    if annotation_file and os.path.exists(annotation_file):
        # 从标注文件读取
        with open(annotation_file, 'r', encoding='utf-8') as f:
            annotations = json.load(f)
        
        # 处理列表格式的标注文件
        if isinstance(annotations, list):
            # 创建文件名到类别的映射
            filename_to_class = {}
            for item in annotations:
                filename_to_class[item['image_id']] = {
                    'disease_class': item['disease_class'],
                    'crop_type': item.get('crop_type', 0),  # 默认值
                    'severity': item.get('severity', 0)      # 默认值
                }
            annotations = filename_to_class
        
        base_name = os.path.basename(filename)  # 直接使用文件名
        return annotations.get(base_name, {})
    
    # 简单的文件名解析（需要根据实际情况调整）
    parts = Path(filename).stem.split('_')
    
    # 假设格式：crop_disease_severity_id.jpg
    if len(parts) >= 3:
        return {
            'crop': parts[0],
            'disease': parts[1], 
            'severity': parts[2],
            'class_id': '_'.join(parts[:3])  # 组合成61类ID
        }
    
    return {'class_id': 'unknown'}


def create_task1_split(data_dir, output_dir, train_ratio=0.9, annotation_file=None):
    """Task1: 61类精细分类数据划分"""
    print("创建Task1数据划分 (61类精细分类)...")
    
    # 收集所有图像文件
    image_files = []
    image_extensions = {'.jpg', '.jpeg', '.png'}
    
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if Path(file).suffix.lower() in image_extensions:
                image_files.append(os.path.join(root, file))
    
    # 按类别分组
    class_groups = defaultdict(list)
    
    for img_path in image_files:
        class_info = parse_class_from_filename(img_path, annotation_file)
        class_id = class_info.get('class_id', 'unknown')
        
        class_groups[class_id].append({
            'image_path': img_path,
            'class_info': class_info
        })
    
    # 每类按比例划分
    train_data = []
    val_data = []
    
    for class_id, samples in class_groups.items():
        if class_id == 'unknown':
            continue
            
        # 随机打乱
        random.shuffle(samples)
        
        # 按比例划分
        split_idx = int(len(samples) * train_ratio)
        train_samples = samples[:split_idx]
        val_samples = samples[split_idx:]
        
        train_data.extend(train_samples)
        val_data.extend(val_samples)
        
        print(f"类别 {class_id}: {len(train_samples)} 训练, {len(val_samples)} 验证")
    
    # 保存划分结果
    split_data = {
        'task': 'task1_classification',
        'num_classes': len(class_groups) - (1 if 'unknown' in class_groups else 0),
        'train_ratio': train_ratio,
        'train': train_data,
        'val': val_data,
        'class_distribution': {k: len(v) for k, v in class_groups.items() if k != 'unknown'}
    }
    
    output_file = os.path.join(output_dir, 'task1_split.json')
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(split_data, f, ensure_ascii=False, indent=2)
    
    print(f"Task1划分完成: 训练集 {len(train_data)}, 验证集 {len(val_data)}")
    return split_data


def create_task2_few_shot_splits(data_dir, output_dir, k_shot=10, n_splits=3, annotation_file=None):
    """Task2: 10-shot极端少样本学习，创建3组不同划分"""
    print(f"创建Task2数据划分 ({k_shot}-shot, {n_splits}组)...")
    
    # 收集数据
    image_files = []
    image_extensions = {'.jpg', '.jpeg', '.png'}
    
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if Path(file).suffix.lower() in image_extensions:
                image_files.append(os.path.join(root, file))
    
    # 按类别分组
    class_groups = defaultdict(list)
    
    for img_path in image_files:
        class_info = parse_class_from_filename(img_path, annotation_file)
        class_id = class_info.get('class_id', 'unknown')
        
        if class_id != 'unknown':
            class_groups[class_id].append({
                'image_path': img_path,
                'class_info': class_info
            })
    
    # 创建3组不同的10-shot划分
    few_shot_splits = []
    
    for split_idx in range(n_splits):
        print(f"创建第 {split_idx + 1} 组 {k_shot}-shot 划分...")
        
        support_set = []
        query_set = []
        masked_set = []  # 其余全部屏蔽
        
        for class_id, samples in class_groups.items():
            if len(samples) < k_shot:
                print(f"警告: 类别 {class_id} 样本数不足 {k_shot}，实际 {len(samples)}")
                continue
                
            # 随机打乱
            random.shuffle(samples)
            
            # 选择k_shot作为支持集
            support_samples = samples[:k_shot]
            
            # 剩余样本中选择一部分作为查询集（测试用）
            remaining = samples[k_shot:]
            if len(remaining) > 0:
                query_size = min(15, len(remaining))  # 最多15张作为查询集
                query_samples = remaining[:query_size]
                masked_samples = remaining[query_size:]  # 其余屏蔽
            else:
                query_samples = []
                masked_samples = []
            
            support_set.extend(support_samples)
            query_set.extend(query_samples) 
            masked_set.extend(masked_samples)
        
        split_data = {
            'split_id': split_idx + 1,
            'k_shot': k_shot,
            'support_set': support_set,
            'query_set': query_set,
            'masked_set': masked_set,
            'num_classes': len([k for k in class_groups.keys() if len(class_groups[k]) >= k_shot])
        }
        
        few_shot_splits.append(split_data)
        
        # 保存单独的划分文件
        split_file = os.path.join(output_dir, f'task2_split_{split_idx + 1}.json')
        with open(split_file, 'w', encoding='utf-8') as f:
            json.dump(split_data, f, ensure_ascii=False, indent=2)
            
        print(f"第 {split_idx + 1} 组: 支持集 {len(support_set)}, 查询集 {len(query_set)}, 屏蔽 {len(masked_set)}")
    
    # 保存汇总文件
    summary = {
        'task': 'task2_few_shot',
        'k_shot': k_shot,
        'n_splits': n_splits,
        'splits': few_shot_splits
    }
    
    summary_file = os.path.join(output_dir, 'task2_few_shot_summary.json')
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    print(f"Task2划分完成: {n_splits}组 {k_shot}-shot 划分")
    return summary


def create_task3_severity_split(data_dir, output_dir, train_ratio=0.9, annotation_file=None):
    """Task3: 4级严重度分级数据划分"""
    print("创建Task3数据划分 (4级严重度分级)...")
    
    # 收集数据并提取严重度信息
    image_files = []
    image_extensions = {'.jpg', '.jpeg', '.png'}
    
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if Path(file).suffix.lower() in image_extensions:
                image_files.append(os.path.join(root, file))
    
    # 按严重度分组 (healthy=0, general=1, serious=2, 混合标记需要人工校验)
    severity_groups = defaultdict(list)
    severity_mapping = {
        'healthy': 0,
        'general': 1, 
        'serious': 2
    }
    
    for img_path in image_files:
        class_info = parse_class_from_filename(img_path, annotation_file)
        severity = class_info.get('severity', 'unknown')
        
        # 处理混合标记（general&serious同时存在时细拆为1.5后人工校验为2）
        if 'general' in severity and 'serious' in severity:
            severity_level = 2  # 人工校验后归为重度
        elif severity in severity_mapping:
            severity_level = severity_mapping[severity]
        else:
            continue  # 跳过未知严重度
            
        severity_groups[severity_level].append({
            'image_path': img_path,
            'severity_level': severity_level,
            'original_severity': severity,
            'class_info': class_info
        })
    
    # 每个严重度级别按比例划分
    train_data = []
    val_data = []
    
    for severity_level, samples in severity_groups.items():
        random.shuffle(samples)
        
        split_idx = int(len(samples) * train_ratio)
        train_samples = samples[:split_idx]
        val_samples = samples[split_idx:]
        
        train_data.extend(train_samples)
        val_data.extend(val_samples)
        
        severity_names = ['健康', '轻度', '重度']
        severity_name = severity_names[severity_level] if severity_level < len(severity_names) else f'级别{severity_level}'
        print(f"严重度 {severity_name}: {len(train_samples)} 训练, {len(val_samples)} 验证")
    
    # 保存划分结果
    split_data = {
        'task': 'task3_severity',
        'num_severity_levels': len(severity_groups),
        'severity_mapping': severity_mapping,
        'train_ratio': train_ratio,
        'train': train_data,
        'val': val_data,
        'severity_distribution': {k: len(v) for k, v in severity_groups.items()}
    }
    
    output_file = os.path.join(output_dir, 'task3_split.json')
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(split_data, f, ensure_ascii=False, indent=2)
    
    print(f"Task3划分完成: 训练集 {len(train_data)}, 验证集 {len(val_data)}")
    return split_data


def create_multitask_split(task1_split, task3_split, output_dir):
    """Task4: 多任务联合划分，基于Task1和Task3的数据"""
    print("创建Task4数据划分 (多任务联合)...")
    
    # 合并Task1和Task3的数据，确保样本一致性
    multitask_train = []
    multitask_val = []
    
    # 创建图像路径到Task1标签的映射
    task1_train_map = {item['image_path']: item for item in task1_split['train']}
    task1_val_map = {item['image_path']: item for item in task1_split['val']}
    
    # 创建图像路径到Task3标签的映射
    task3_train_map = {item['image_path']: item for item in task3_split['train']}
    task3_val_map = {item['image_path']: item for item in task3_split['val']}
    
    # 合并训练集
    for img_path in task1_train_map.keys():
        if img_path in task3_train_map:
            multitask_sample = {
                'image_path': img_path,
                'classification': task1_train_map[img_path]['class_info'],
                'severity': task3_train_map[img_path]['severity_level'],
                'combined': True
            }
            multitask_train.append(multitask_sample)
    
    # 合并验证集
    for img_path in task1_val_map.keys():
        if img_path in task3_val_map:
            multitask_sample = {
                'image_path': img_path,
                'classification': task1_val_map[img_path]['class_info'],
                'severity': task3_val_map[img_path]['severity_level'],
                'combined': True
            }
            multitask_val.append(multitask_sample)
    
    # 保存多任务划分
    multitask_split = {
        'task': 'task4_multitask',
        'description': '多任务联合训练数据划分',
        'tasks': ['classification_61class', 'severity_4level'],
        'train': multitask_train,
        'val': multitask_val,
        'train_size': len(multitask_train),
        'val_size': len(multitask_val)
    }
    
    output_file = os.path.join(output_dir, 'task4_multitask_split.json')
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(multitask_split, f, ensure_ascii=False, indent=2)
    
    print(f"Task4划分完成: 训练集 {len(multitask_train)}, 验证集 {len(multitask_val)}")
    return multitask_split


def main():
    parser = argparse.ArgumentParser(description="数据集划分脚本 - 四个任务")
    parser.add_argument('--data_dir', required=True, help='清洗后的数据目录')
    parser.add_argument('--output_dir', required=True, help='划分结果输出目录') 
    parser.add_argument('--annotation_file', help='标注文件路径 (可选)')
    parser.add_argument('--train_ratio', default=0.9, type=float, help='训练集比例 (默认: 0.9)')
    parser.add_argument('--k_shot', default=10, type=int, help='few-shot的shot数 (默认: 10)')
    parser.add_argument('--n_splits', default=3, type=int, help='few-shot划分数 (默认: 3)')
    parser.add_argument('--seed', default=42, type=int, help='随机种子 (默认: 42)')
    
    args = parser.parse_args()
    
    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("开始数据集划分...")
    
    # Task1: 61类精细分类
    task1_split = create_task1_split(
        args.data_dir, args.output_dir, args.train_ratio, args.annotation_file
    )
    
    # Task2: 10-shot极端少样本学习
    task2_split = create_task2_few_shot_splits(
        args.data_dir, args.output_dir, args.k_shot, args.n_splits, args.annotation_file
    )
    
    # Task3: 4级严重度分级
    task3_split = create_task3_severity_split(
        args.data_dir, args.output_dir, args.train_ratio, args.annotation_file
    )
    
    # Task4: 多任务联合
    task4_split = create_multitask_split(task1_split, task3_split, args.output_dir)
    
    print("\n所有任务数据划分完成!")
    print(f"划分文件保存在: {args.output_dir}")


if __name__ == "__main__":
    main()
