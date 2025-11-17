"""
Task4: 多任务联合训练
同时训练疾病分类（61类）和严重度分级（3类）
"""
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import autocast, GradScaler
import os
import sys
import json
import logging
from pathlib import Path
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score

sys.path.append(str(Path(__file__).parent.parent))

from models.multitask import build_multitask_model
from models.heads import coral_loss
from tools.dataset import create_transforms
from PIL import Image


class MultiTaskDataset(Dataset):
    """多任务数据集"""
    
    def __init__(self, annotations, data_root, transform=None):
        self.annotations = annotations
        self.data_root = data_root
        self.transform = transform
    
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        ann = self.annotations[idx]
        
        # 加载图像
        img_path = os.path.join(self.data_root, ann['image_id'])
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        # 双标签
        disease_label = ann['disease_class']
        severity_label = ann['severity_level']
        
        return image, disease_label, severity_label


def setup_logging(log_dir):
    """设置日志"""
    os.makedirs(log_dir, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, 'train.log'), encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def create_data_loaders(config, logger):
    """创建数据加载器"""
    # 加载多任务标签
    annotations_file = config['dataset']['annotations_file']
    logger.info(f"加载多任务标签: {annotations_file}")
    
    with open(annotations_file, 'r', encoding='utf-8') as f:
        annotations = json.load(f)
    
    logger.info(f"总样本数: {len(annotations)}")
    
    # 划分训练/验证集
    train_ratio = config['dataset'].get('train_ratio', 0.9)
    indices = np.arange(len(annotations))
    np.random.shuffle(indices)
    
    split_idx = int(len(indices) * train_ratio)
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    
    train_anns = [annotations[i] for i in train_indices]
    val_anns = [annotations[i] for i in val_indices]
    
    logger.info(f"训练集: {len(train_anns)}, 验证集: {len(val_anns)}")
    
    # 创建transforms
    train_transform = create_transforms(is_training=True, image_size=512)
    val_transform = create_transforms(is_training=False, image_size=512)
    
    # 创建datasets
    train_dataset = MultiTaskDataset(train_anns, config['dataset']['data_root'], train_transform)
    val_dataset = MultiTaskDataset(val_anns, config['dataset']['data_root'], val_transform)
    
    # 创建dataloaders
    batch_size = config['training']['batch_size']
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader, val_loader


def train_epoch(model, train_loader, disease_criterion, severity_criterion, 
                optimizer, device, config, epoch, scaler=None):
    """训练一个epoch"""
    model.train()
    
    total_loss = 0
    disease_preds, disease_labels = [], []
    severity_preds, severity_labels = [], []
    
    use_amp = config['training'].get('mixed_precision', False) and scaler is not None
    task_weights = config['training'].get('task_weights', {'disease': 1.0, 'severity': 1.0})
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
    
    for images, disease_label, severity_label in pbar:
        images = images.to(device)
        disease_label = disease_label.to(device)
        severity_label = severity_label.to(device)
        
        optimizer.zero_grad()
        
        # 前向传播
        with autocast(enabled=use_amp):
            outputs = model(images)
            
            # Disease loss
            disease_logits = outputs['disease_logits']
            disease_loss = disease_criterion(disease_logits, disease_label)
            
            # Severity loss
            severity_logits = outputs['severity_logits']
            severity_ce_loss = severity_criterion(severity_logits, severity_label)
            
            # CORAL ordinal loss (如果有)
            severity_loss = severity_ce_loss
            if 'severity_ordinal_logits' in outputs:
                ordinal_logits = outputs['severity_ordinal_logits']
                ordinal_loss = coral_loss(ordinal_logits, severity_label, num_classes=3)
                severity_loss = severity_ce_loss + 0.5 * ordinal_loss
            
            # 总损失
            total = (task_weights['disease'] * disease_loss + 
                    task_weights['severity'] * severity_loss)
        
        # 反向传播
        if use_amp:
            scaler.scale(total).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            total.backward()
            optimizer.step()
        
        total_loss += total.item()
        
        # 预测
        disease_pred = torch.argmax(disease_logits, dim=1)
        severity_pred = torch.argmax(severity_logits, dim=1)
        
        disease_preds.extend(disease_pred.cpu().numpy())
        disease_labels.extend(disease_label.cpu().numpy())
        severity_preds.extend(severity_pred.cpu().numpy())
        severity_labels.extend(severity_label.cpu().numpy())
        
        pbar.set_postfix({'loss': total.item()})
    
    # 计算指标
    avg_loss = total_loss / len(train_loader)
    disease_acc = accuracy_score(disease_labels, disease_preds)
    disease_f1 = f1_score(disease_labels, disease_preds, average='macro')
    severity_acc = accuracy_score(severity_labels, severity_preds)
    severity_f1 = f1_score(severity_labels, severity_preds, average='macro')
    
    return avg_loss, disease_acc, disease_f1, severity_acc, severity_f1


@torch.no_grad()
def validate(model, val_loader, disease_criterion, severity_criterion, device, config):
    """验证"""
    model.eval()
    
    total_loss = 0
    disease_preds, disease_labels = [], []
    severity_preds, severity_labels = [], []
    
    task_weights = config['training'].get('task_weights', {'disease': 1.0, 'severity': 1.0})
    
    for images, disease_label, severity_label in tqdm(val_loader, desc="Validating"):
        images = images.to(device)
        disease_label = disease_label.to(device)
        severity_label = severity_label.to(device)
        
        # 前向传播
        outputs = model(images)
        
        # Disease loss
        disease_logits = outputs['disease_logits']
        disease_loss = disease_criterion(disease_logits, disease_label)
        
        # Severity loss
        severity_logits = outputs['severity_logits']
        severity_ce_loss = severity_criterion(severity_logits, severity_label)
        
        severity_loss = severity_ce_loss
        if 'severity_ordinal_logits' in outputs:
            ordinal_logits = outputs['severity_ordinal_logits']
            ordinal_loss = coral_loss(ordinal_logits, severity_label, num_classes=3)
            severity_loss = severity_ce_loss + 0.5 * ordinal_loss
        
        # 总损失
        total = (task_weights['disease'] * disease_loss + 
                task_weights['severity'] * severity_loss)
        total_loss += total.item()
        
        # 预测
        disease_pred = torch.argmax(disease_logits, dim=1)
        severity_pred = torch.argmax(severity_logits, dim=1)
        
        disease_preds.extend(disease_pred.cpu().numpy())
        disease_labels.extend(disease_label.cpu().numpy())
        severity_preds.extend(severity_pred.cpu().numpy())
        severity_labels.extend(severity_label.cpu().numpy())
    
    # 计算指标
    avg_loss = total_loss / len(val_loader)
    disease_acc = accuracy_score(disease_labels, disease_preds)
    disease_f1 = f1_score(disease_labels, disease_preds, average='macro')
    severity_acc = accuracy_score(severity_labels, severity_preds)
    severity_f1 = f1_score(severity_labels, severity_preds, average='macro')
    
    # 联合分数
    joint_score = 0.5 * disease_f1 + 0.5 * severity_f1
    
    return avg_loss, disease_acc, disease_f1, severity_acc, severity_f1, joint_score


def main():
    parser = argparse.ArgumentParser(description='Task4 Multi-Task Training')
    parser.add_argument('--config', type=str, default='configs/task4_v2.yaml')
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 设置日志
    logger = setup_logging(config['logging']['log_dir'])
    logger.info("🚀 开始Task4多任务训练")
    logger.info(f"   设备: {device}")
    logger.info(f"   配置: {args.config}")
    
    # 设置随机种子
    seed = config.get('seed', 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # 构建模型
    model = build_multitask_model(config, device)
    logger.info("✅ 多任务模型构建完成")
    
    # 数据加载器
    train_loader, val_loader = create_data_loaders(config, logger)
    
    # 损失函数
    disease_criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    # Severity的类别权重
    class_weights = torch.tensor([1.159, 0.717, 1.124], dtype=torch.float32).to(device)
    severity_criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    
    # 优化器
    lr = float(config['training']['learning_rate'])
    weight_decay = float(config['training']['weight_decay'])
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # 学习率调度器
    epochs = config['training']['epochs']
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # 混合精度
    scaler = GradScaler() if config['training'].get('mixed_precision', False) else None
    if scaler:
        logger.info("✅ 启用混合精度训练 (FP16)")
    
    # 训练循环
    best_joint_score = 0
    patience_counter = 0
    patience = config['training']['early_stopping']['patience']
    
    checkpoint_dir = config['checkpoint']['save_dir']
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    logger.info(f"🔧 开始训练 - 总共 {epochs} epochs")
    
    for epoch in range(1, epochs + 1):
        # 训练
        train_loss, train_disease_acc, train_disease_f1, train_severity_acc, train_severity_f1 = train_epoch(
            model, train_loader, disease_criterion, severity_criterion,
            optimizer, device, config, epoch, scaler
        )
        
        # 验证
        val_loss, val_disease_acc, val_disease_f1, val_severity_acc, val_severity_f1, val_joint_score = validate(
            model, val_loader, disease_criterion, severity_criterion, device, config
        )
        
        # 日志
        logger.info(f"\nEpoch {epoch}/{epochs}")
        logger.info(f"  Train: loss={train_loss:.4f}")
        logger.info(f"    Disease: acc={train_disease_acc:.4f}, f1={train_disease_f1:.4f}")
        logger.info(f"    Severity: acc={train_severity_acc:.4f}, f1={train_severity_f1:.4f}")
        logger.info(f"  Val: loss={val_loss:.4f}")
        logger.info(f"    Disease: acc={val_disease_acc:.4f}, f1={val_disease_f1:.4f}")
        logger.info(f"    Severity: acc={val_severity_acc:.4f}, f1={val_severity_f1:.4f}")
        logger.info(f"    Joint Score: {val_joint_score:.4f}")
        
        # 学习率调度
        scheduler.step()
        
        # 清理GPU缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # 保存最佳模型
        if val_joint_score > best_joint_score:
            best_joint_score = val_joint_score
            patience_counter = 0
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_joint_score': best_joint_score,
                'val_disease_acc': val_disease_acc,
                'val_disease_f1': val_disease_f1,
                'val_severity_acc': val_severity_acc,
                'val_severity_f1': val_severity_f1,
                'config': config
            }
            
            save_path = os.path.join(checkpoint_dir, 'best_model.pth')
            torch.save(checkpoint, save_path)
            logger.info(f"  ✅ 保存最佳模型 (Joint Score={val_joint_score:.4f})")
        else:
            patience_counter += 1
            logger.info(f"  ⏳ Early stopping: {patience_counter}/{patience}")
        
        # Early stopping
        if patience_counter >= patience:
            logger.info(f"🛑 Early stopping触发！最佳Joint Score: {best_joint_score:.4f}")
            break
    
    logger.info("\n✨ 训练完成！")
    logger.info(f"最佳Joint Score: {best_joint_score:.4f}")


if __name__ == '__main__':
    main()
