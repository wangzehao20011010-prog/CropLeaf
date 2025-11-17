"""
Task3: Train 4-class severity classification model
基于Task1预训练权重，训练4级严重度分类模型
"""
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, SubsetRandomSampler
from torch.cuda.amp import autocast, GradScaler
import torchvision.models as tv_models
import os
import sys
import logging
import json
from pathlib import Path
import numpy as np
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from models.heads import SeverityClassificationHead, coral_loss
from tools.dataset import CropDiseaseDataset, create_transforms


def setup_logging(log_dir):
    """Setup logging"""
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


def build_model(config, device):
    """Build Task3 severity classification model"""
    # Build backbone (same as Task1)
    backbone_name = config['model'].get('backbone', 'resnet50')
    if backbone_name == 'resnet50':
        backbone_full = tv_models.resnet50(pretrained=False)
        backbone = nn.Sequential(*list(backbone_full.children())[:-2])
        in_channels = 2048
    else:
        raise NotImplementedError(f"Backbone {backbone_name} not implemented")
    
    # Build severity head (3-class)
    head = SeverityClassificationHead(
        in_channels=in_channels,
        num_classes=3,  # 健康/一般疾病/严重疾病
        dropout=0.1,
        use_ordinal=config['model']['ordinal_regression']['enable']
    )
    
    # Create full model
    class SeverityModel(nn.Module):
        def __init__(self, backbone, head):
            super().__init__()
            self.backbone = backbone
            self.head = head
        
        def forward(self, x):
            features = self.backbone(x)
            return self.head(features)
    
    model = SeverityModel(backbone, head)
    
    # Load Task1 pretrained weights (backbone only)
    pretrained_path = config['model'].get('pretrained_path')
    if pretrained_path and os.path.exists(pretrained_path):
        print(f"📦 加载Task1预训练权重: {pretrained_path}")
        checkpoint = torch.load(pretrained_path, map_location='cpu')
        
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        
        # Load only backbone weights
        backbone_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith('backbone.'):
                backbone_state_dict[key] = value
        
        missing, unexpected = model.load_state_dict(backbone_state_dict, strict=False)
        print(f"✅ Backbone权重加载完成")
        print(f"   新初始化的head参数: {len([k for k in missing if k.startswith('head.')])}")
    
    model = model.to(device)
    return model


def create_data_loaders(config, logger):
    """Create train/val data loaders"""
    # Load severity labels
    annotations_file = config['dataset']['annotations_file']
    logger.info(f"加载标签文件: {annotations_file}")
    
    with open(annotations_file, 'r', encoding='utf-8') as f:
        annotations = json.load(f)
    
    # Convert to format expected by dataset
    # Change key from 'severity_level' to 'disease_class' for compatibility
    label_field = config['dataset'].get('label_field', 'severity_level')
    for ann in annotations:
        ann['disease_class'] = ann[label_field]
    
    logger.info(f"总样本数: {len(annotations)}")
    
    # Split train/val
    train_ratio = config['dataset'].get('train_ratio', 0.9)
    indices = np.arange(len(annotations))
    np.random.shuffle(indices)
    
    split_idx = int(len(indices) * train_ratio)
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    
    logger.info(f"训练集: {len(train_indices)}, 验证集: {len(val_indices)}")
    
    # Create datasets
    data_root = config['dataset']['data_root']
    image_size = config['dataset']['image_size']
    
    train_dataset = CropDiseaseDataset(
        annotations=annotations,
        data_root=data_root,
        transform=create_transforms(is_training=True, image_size=image_size)
    )
    
    val_dataset = CropDiseaseDataset(
        annotations=annotations,
        data_root=data_root,
        transform=create_transforms(is_training=False, image_size=image_size)
    )
    
    # Create data loaders with subset samplers
    batch_size = config['training']['batch_size']
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=SubsetRandomSampler(train_indices),
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        sampler=SubsetRandomSampler(val_indices),
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader, val_loader


def train_epoch(model, train_loader, criterion, optimizer, device, config, epoch, scaler=None):
    """Train one epoch"""
    model.train()
    
    total_loss = 0
    all_preds = []
    all_labels = []
    
    use_ordinal = config['model']['ordinal_regression']['enable']
    ordinal_weight = config['loss'].get('ordinal_weight', 0.5)
    use_amp = config['training'].get('mixed_precision', False) and scaler is not None
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
    
    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        # Forward with mixed precision
        with autocast(enabled=use_amp):
            outputs = model(images)
            logits = outputs['logits']
            
            # Classification loss
            cls_loss = criterion(logits, labels)
            
            # Ordinal regression loss (if enabled)
            if use_ordinal and 'ordinal_logits' in outputs:
                ordinal_logits = outputs['ordinal_logits']
                ord_loss = coral_loss(ordinal_logits, labels, num_classes=3)
                loss = cls_loss + ordinal_weight * ord_loss
            else:
                loss = cls_loss
        
        # Backward with gradient scaling
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        
        # Statistics
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        # Update progress bar
        pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(train_loader)
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    
    return avg_loss, accuracy, macro_f1


@torch.no_grad()
def validate(model, val_loader, criterion, device, config):
    """Validate model"""
    model.eval()
    
    total_loss = 0
    all_preds = []
    all_labels = []
    
    use_ordinal = config['model']['ordinal_regression']['enable']
    ordinal_weight = config['loss'].get('ordinal_weight', 0.5)
    
    for images, labels in tqdm(val_loader, desc="Validating"):
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward
        outputs = model(images)
        logits = outputs['logits']
        
        # Loss
        cls_loss = criterion(logits, labels)
        
        if use_ordinal and 'ordinal_logits' in outputs:
            ordinal_logits = outputs['ordinal_logits']
            ord_loss = coral_loss(ordinal_logits, labels, num_classes=3)
            loss = cls_loss + ordinal_weight * ord_loss
        else:
            loss = cls_loss
        
        total_loss += loss.item()
        
        # Predictions
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(val_loader)
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    
    # Per-class metrics
    report = classification_report(all_labels, all_preds, 
                                   target_names=['Healthy', 'Moderate_Disease', 'Severe_Disease'],
                                   output_dict=True)
    
    return avg_loss, accuracy, macro_f1, report


def main():
    parser = argparse.ArgumentParser(description='Train Task3 severity classification')
    parser.add_argument('--config', type=str, default='configs/task3.yaml',
                        help='Config file')
    parser.add_argument('--freeze-epochs', type=int, default=5,
                        help='Number of epochs to freeze backbone')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger = setup_logging(config['logging']['log_dir'])
    
    logger.info(f"🚀 开始Task3训练")
    logger.info(f"   设备: {device}")
    logger.info(f"   配置文件: {args.config}")
    
    # Set seed
    torch.manual_seed(config.get('seed', 42))
    np.random.seed(config.get('seed', 42))
    
    # Build model
    model = build_model(config, device)
    logger.info(f"✅ 模型构建完成")
    
    # Data loaders
    train_loader, val_loader = create_data_loaders(config, logger)
    
    # Loss and optimizer
    label_smoothing = config['loss'].get('label_smoothing', 0.1)
    
    # 计算类别权重以处理不平衡问题
    # 3级Severity分布: [4872(健康), 7881(一般), 5023(严重)]
    class_counts = torch.tensor([4872, 7881, 5023], dtype=torch.float32)
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * 3  # 归一化到平均值1
    class_weights = class_weights.to(device)
    logger.info(f"📊 类别权重: {class_weights.tolist()}")
    logger.info(f"   健康: {class_weights[0]:.3f}, 一般疾病: {class_weights[1]:.3f}, 严重疾病: {class_weights[2]:.3f}")
    
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing, weight=class_weights)
    
    lr = float(config['training']['learning_rate'])
    weight_decay = float(config['training']['weight_decay'])
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=config['training']['epochs']
    )
    
    # Mixed precision scaler
    scaler = GradScaler() if config['training'].get('mixed_precision', False) else None
    if scaler:
        logger.info("✅ 启用混合精度训练 (FP16)")
    
    # Resume from checkpoint
    start_epoch = 1
    best_f1 = 0
    patience_counter = 0
    
    if args.resume and os.path.exists(args.resume):
        logger.info(f"📂 从checkpoint恢复: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        # 注意：不加载optimizer状态，因为batch_size和精度设置改变了
        # optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_f1 = checkpoint.get('best_f1', 0)
        logger.info(f"   继续从Epoch {start_epoch}开始")
        logger.info(f"   当前最佳F1: {best_f1:.4f}")
        logger.info(f"   ⚠️  Optimizer已重新初始化（因配置改变）")
    
    # Training loop
    patience = config['training']['early_stopping']['patience']
    
    epochs = config['training']['epochs']
    checkpoint_dir = config['checkpoint']['save_dir']
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    logger.info(f"🔧 开始训练 - 总共 {epochs} epochs (从Epoch {start_epoch}开始)")
    
    for epoch in range(start_epoch, epochs + 1):
        # Freeze/unfreeze backbone
        if epoch <= args.freeze_epochs:
            for param in model.backbone.parameters():
                param.requires_grad = False
            logger.info(f"  [Epoch {epoch}] Backbone冻结")
        elif epoch == args.freeze_epochs + 1:
            for param in model.backbone.parameters():
                param.requires_grad = True
            logger.info(f"  [Epoch {epoch}] Backbone解冻")
        
        # Train
        train_loss, train_acc, train_f1 = train_epoch(
            model, train_loader, criterion, optimizer, device, config, epoch, scaler
        )
        
        # Validate
        val_loss, val_acc, val_f1, val_report = validate(
            model, val_loader, criterion, device, config
        )
        
        # Logging
        logger.info(f"Epoch {epoch}/{epochs}")
        logger.info(f"  Train: loss={train_loss:.4f}, acc={train_acc:.4f}, f1={train_f1:.4f}")
        logger.info(f"  Val:   loss={val_loss:.4f}, acc={val_acc:.4f}, f1={val_f1:.4f}")
        logger.info(f"  Per-class recall: {[val_report[cls]['recall'] for cls in ['Healthy', 'Moderate_Disease', 'Severe_Disease']]}")
        
        # Scheduler step
        scheduler.step()
        
        # Clear GPU cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Save best model
        if val_f1 > best_f1:
            best_f1 = val_f1
            patience_counter = 0
            
            save_path = os.path.join(checkpoint_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_f1': best_f1,
                'val_accuracy': val_acc,
                'config': config
            }, save_path)
            
            logger.info(f"  ✅ 保存最佳模型 (F1={best_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"  ⚠️  早停触发 (patience={patience})")
                break
    
    logger.info(f"\n🎉 训练完成！")
    logger.info(f"   最佳验证F1: {best_f1:.4f}")


if __name__ == '__main__':
    main()
