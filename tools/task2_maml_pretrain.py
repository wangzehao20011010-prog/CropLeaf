"""MAML-lite pretraining for Task2 10-shot classification (ResNet50 + small head).

Usage example (per fold):

    # 在 fold1 的 10-shot 训练集上做 10 个 episode 的 MAML-lite 预热
    python tools/task2_maml_pretrain.py \
        --config configs/task2_10shot_fold1_tuned.yaml \
        --output checkpoints/task2_10shot/fold1_maml_init.pth \
        --n-way 10 --k-shot 4 --q-query 4 --episodes 10

然后在新的训练配置中，将 model.init_checkpoint 指向上述输出权重，实现
"ImageNet 预训练 → MAML-lite 预热 → 正式 10-shot 训练" 的初始化流程。
"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from PIL import Image

import sys
import yaml

# Add project root to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from tools.train import build_model, load_config  # type: ignore
from tools.dataset import CropDiseaseDataset, create_10shot_transforms  # type: ignore
from models.meta import MAML  # type: ignore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task2 10-shot MAML-lite pretraining script")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/task2_10shot_fold1_tuned.yaml",
        help="Task2 配置文件路径（用于构建模型和获取数据路径）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="预热后初始化权重的保存路径 (默认: 根据 config 自动推断)",
    )
    parser.add_argument("--n-way", type=int, default=10, help="每个 episode 采样的类别数")
    parser.add_argument("--k-shot", type=int, default=4, help="support 集每类样本数")
    parser.add_argument("--q-query", type=int, default=4, help="query 集每类样本数")
    parser.add_argument(
        "--episodes", type=int, default=10, help="外循环 episode 数 (MAML outer steps)"
    )
    parser.add_argument("--inner-lr", type=float, default=0.01, help="内循环学习率")
    parser.add_argument("--outer-lr", type=float, default=0.001, help="外循环学习率")
    parser.add_argument("--inner-steps", type=int, default=3, help="内循环步数")
    parser.add_argument(
        "--first-order",
        action="store_true",
        help="使用一阶 MAML（忽略二阶项），更稳定也更省显存",
    )
    parser.add_argument(
        "--seed", type=int, default=2025, help="随机种子，保证 episode 采样可复现"
    )
    return parser.parse_args()


def build_episode_dataset(config: dict) -> tuple[CropDiseaseDataset, dict[int, list[int]]]:
    """根据 Task2 配置构建 10-shot 训练集及按类别索引。

    返回:
        dataset: CropDiseaseDataset
        class_to_indices: dict[class_id, List[dataset_index]]
    """
    dataset_cfg = config["dataset"]
    train_file = dataset_cfg["train_file"]
    data_root = dataset_cfg["data_root"]
    image_size = dataset_cfg["image_size"]

    with open(train_file, "r", encoding="utf-8") as f:
        train_data = json.load(f)

    transform = create_10shot_transforms(is_training=True, image_size=image_size)
    dataset = CropDiseaseDataset(train_data, data_root=data_root, transform=transform)

    class_to_indices: dict[int, list[int]] = defaultdict(list)
    for idx, item in enumerate(train_data):
        cls = int(item["disease_class"])
        class_to_indices[cls].append(idx)

    return dataset, class_to_indices


def sample_episode(
    dataset: CropDiseaseDataset,
    class_to_indices: dict[int, list[int]],
    n_way: int,
    k_shot: int,
    q_query: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """从 10-shot 训练集中采样一个 episode (support/query)。

    返回的张量形状:
        support_x: [1, n_way * k_shot, C, H, W]
        support_y: [1, n_way * k_shot]
        query_x:   [1, n_way * q_query, C, H, W]
        query_y:   [1, n_way * q_query]
    """
    import random

    # 过滤掉样本数不够的类别
    min_required = k_shot + q_query
    candidate_classes = [c for c, idxs in class_to_indices.items() if len(idxs) >= min_required]
    if len(candidate_classes) < n_way:
        raise RuntimeError(
            f"可用类别数不足以采样 {n_way}-way episode (需要 {n_way} 个, 只有 {len(candidate_classes)} 个满足 >= {min_required} 样本)"
        )

    chosen_classes = random.sample(candidate_classes, n_way)

    support_images = []
    support_labels = []
    query_images = []
    query_labels = []

    for cls in chosen_classes:
        idxs = class_to_indices[cls]
        chosen_indices = random.sample(idxs, min_required)
        sup_idx = chosen_indices[:k_shot]
        qry_idx = chosen_indices[k_shot:]

        for di in sup_idx:
            img, label = dataset[di]
            support_images.append(img)
            support_labels.append(int(label))

        for di in qry_idx:
            img, label = dataset[di]
            query_images.append(img)
            query_labels.append(int(label))

    support_x = torch.stack(support_images, dim=0).unsqueeze(0).to(device)
    query_x = torch.stack(query_images, dim=0).unsqueeze(0).to(device)
    support_y = torch.tensor(support_labels, dtype=torch.long, device=device).unsqueeze(0)
    query_y = torch.tensor(query_labels, dtype=torch.long, device=device).unsqueeze(0)

    return support_x, support_y, query_x, query_y


def main() -> None:
    args = parse_args()

    # 固定随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    config = load_config(args.config)

    # 构建模型 (与 Task2 正式训练完全一致)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device for MAML-lite pretraining: {device}")

    base_model = build_model(config, task_type="classification")
    base_model = base_model.to(device)

    # 使用现有模型包装为 MAML meta-learner
    maml = MAML(
        model=base_model,
        inner_lr=args.inner_lr,
        inner_steps=args.inner_steps,
        first_order=args.first_order,
    ).to(device)

    # 外循环优化器 (只更新底层模型参数)
    outer_optimizer = torch.optim.Adam(maml.model.parameters(), lr=args.outer_lr)

    # 构建 episode 数据
    dataset, class_to_indices = build_episode_dataset(config)
    print(
        f"Loaded 10-shot train set for MAML-lite: {len(dataset)} samples, ",
        f"{len(class_to_indices)} classes with at least 1 sample",
    )

    # MAML-lite 预热循环
    maml.model.train()

    for episode in range(1, args.episodes + 1):
        support_x, support_y, query_x, query_y = sample_episode(
            dataset,
            class_to_indices,
            n_way=args.n_way,
            k_shot=args.k_shot,
            q_query=args.q_query,
            device=device,
        )

        # MAML forward: 对 support 做内循环适应，在 query 上计算外部 loss
        result = maml(
            support_x=support_x,
            support_y=support_y,
            query_x=query_x,
            query_y=query_y,
            task_type="classification",
        )

        outer_loss = result["loss"]
        outer_acc = result.get("accuracy", None)

        outer_optimizer.zero_grad()
        outer_loss.backward()
        outer_optimizer.step()

        if episode % 1 == 0:
            if outer_acc is not None:
                print(
                    f"Episode {episode}/{args.episodes} - "
                    f"outer_loss: {outer_loss.item():.4f}, outer_acc: {outer_acc.item():.4f}"
                )
            else:
                print(
                    f"Episode {episode}/{args.episodes} - "
                    f"outer_loss: {outer_loss.item():.4f}"
                )

    # 保存预热后的初始化权重
    if args.output is None:
        cfg_name = Path(args.config).stem  # e.g. task2_10shot_fold1_tuned
        default_dir = Path("checkpoints/task2_10shot")
        default_dir.mkdir(parents=True, exist_ok=True)
        output_path = default_dir / f"{cfg_name}_maml_init.pth"
    else:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save({"model_state_dict": maml.model.state_dict()}, output_path)
    print(f"\n✅ MAML-lite 预热完成，初始化权重已保存到: {output_path}")


if __name__ == "__main__":
    main()
