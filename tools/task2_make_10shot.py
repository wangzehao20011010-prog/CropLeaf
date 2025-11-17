"""
Task2 10-shot 划分脚本
- 从 data/cleaned/annotations.json 中读取官方训练标注
- 对每个 disease_class 随机抽取 10 张图像，构成 10-shot support 集
- 生成 3 份不同的 10-shot 列表（3-fold）
- 每个 fold 中，再从 610 张里按类分层划分 90%/10% 为 train/val
- 输出：data/few_shot/train_10shot_fold{k}.json 与 val_10shot_fold{k}.json
"""

import os
import json
import random
import argparse
from collections import defaultdict
from pathlib import Path


def load_annotations(annotations_path):
    """加载官方标注文件 annotations.json"""
    with open(annotations_path, 'r', encoding='utf-8') as f:
        annotations = json.load(f)
    print(f"✅ 加载标注文件: {annotations_path}, 样本数: {len(annotations)}")
    return annotations


def group_by_class(annotations):
    """按 disease_class 分组"""
    class_to_samples = defaultdict(list)
    for item in annotations:
        cls = item['disease_class']
        class_to_samples[cls].append(item)
    print(f"📊 类别数: {len(class_to_samples)}")
    return class_to_samples


def sample_10shot_per_class(class_to_samples, k_shot=10, seed=42):
    """对每个类别随机抽取 k_shot 个样本，返回 10-shot 列表"""
    random.seed(seed)
    ten_shot_list = []

    for cls, samples in class_to_samples.items():
        if len(samples) < k_shot:
            print(f"⚠️ 类别 {cls} 样本不足 {k_shot} 张，实际 {len(samples)}，将使用全部样本")
            chosen = samples
        else:
            chosen = random.sample(samples, k_shot)
        ten_shot_list.extend(chosen)
        print(f"  类别 {cls}: 总数 {len(samples)}, 选取 {len(chosen)}")

    print(f"🎯 10-shot 总样本数: {len(ten_shot_list)}")
    return ten_shot_list


def stratified_train_val_split(ten_shot_list, train_ratio=0.9, seed=42):
    """在 10-shot 610 样本上按类别做分层 90/10 划分为 train/val"""
    random.seed(seed)
    class_to_samples = defaultdict(list)
    for item in ten_shot_list:
        cls = item['disease_class']
        class_to_samples[cls].append(item)

    train_list = []
    val_list = []

    for cls, samples in class_to_samples.items():
        random.shuffle(samples)
        n_total = len(samples)
        n_train = max(1, int(n_total * train_ratio))
        train_cls = samples[:n_train]
        val_cls = samples[n_train:]

        train_list.extend(train_cls)
        val_list.extend(val_cls)

        print(f"  类别 {cls}: {n_total} -> train({len(train_cls)}) + val({len(val_cls)})")

    print(f"📊 划分结果: train={len(train_list)}, val={len(val_list)}")
    return train_list, val_list


def save_split(train_list, val_list, output_dir, fold_id):
    """保存当前 fold 的 train/val 10-shot 列表"""
    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(output_dir, f"train_10shot_fold{fold_id}.json")
    val_path = os.path.join(output_dir, f"val_10shot_fold{fold_id}.json")

    with open(train_path, 'w', encoding='utf-8') as f:
        json.dump(train_list, f, ensure_ascii=False, indent=2)
    with open(val_path, 'w', encoding='utf-8') as f:
        json.dump(val_list, f, ensure_ascii=False, indent=2)

    print(f"💾 已保存: {train_path} ({len(train_list)})")
    print(f"💾 已保存: {val_path} ({len(val_list)})")


def main():
    parser = argparse.ArgumentParser(description="Task2 10-shot 划分脚本 (3-fold)")
    parser.add_argument('--annotations', type=str, default='./data/cleaned/annotations.json',
                        help='官方训练标注文件路径')
    parser.add_argument('--output_dir', type=str, default='./data/few_shot',
                        help='10-shot 划分输出目录')
    parser.add_argument('--k_shot', type=int, default=10, help='每类样本数 (默认 10)')
    parser.add_argument('--n_folds', type=int, default=3, help='fold 数 (默认 3)')
    parser.add_argument('--train_ratio', type=float, default=0.9, help='10-shot 内部 train 比例 (默认 0.9)')
    parser.add_argument('--seed', type=int, default=42, help='随机种子 (仅用于第 1 个 fold 基础)')

    args = parser.parse_args()

    annotations = load_annotations(args.annotations)
    class_to_samples = group_by_class(annotations)

    print("🚀 开始生成 10-shot 划分 (3-fold)...")

    for fold_id in range(1, args.n_folds + 1):
        fold_seed = args.seed + fold_id - 1
        print(f"\n===== Fold {fold_id} (seed={fold_seed}) =====")
        ten_shot_list = sample_10shot_per_class(class_to_samples, k_shot=args.k_shot, seed=fold_seed)
        train_list, val_list = stratified_train_val_split(ten_shot_list, train_ratio=args.train_ratio, seed=fold_seed)
        save_split(train_list, val_list, args.output_dir, fold_id)

    print("\n✅ 所有 10-shot 划分完成！")


if __name__ == '__main__':
    main()
