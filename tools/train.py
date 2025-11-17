"""
Training script for all tasks
"""
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.models as tv_models
import os
import sys
import logging
import json
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from models.mobile_vit import MobileViT
from models.heads import (
    MetaEmbeddingClassificationHead,
    FewShotClassificationHead, 
    SeverityClassificationHead,
    MultiTaskJointHead
)
from models.meta import MAML, PrototypicalNetwork
from tools.dataset import create_dataloaders
from sklearn.metrics import f1_score
import numpy as np


def setup_logging(log_dir, log_level=logging.INFO):
    """Setup logging configuration"""
    os.makedirs(log_dir, exist_ok=True)
    
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, 'train.log')),
            logging.StreamHandler()
        ]
    )


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def build_model(config, task_type):
    """Build model based on task type"""
    # Build backbone
    backbone_name = config['model'].get('backbone', 'mobile_vit_s')
    pretrained = config['model'].get('pretrained', False)

    if backbone_name.startswith('mobile_vit'):
        backbone = MobileViT()

        # Load pretrained weights if specified
        if pretrained:
            pretrained_path = config['model'].get('pretrained_path')
            if pretrained_path and os.path.exists(pretrained_path):
                print(f"Loading pretrained weights from: {pretrained_path}")
                checkpoint = torch.load(pretrained_path, map_location='cpu')
                # Handle different checkpoint formats
                if 'model' in checkpoint:
                    state_dict = checkpoint['model']
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint

                # Filter out incompatible classifier weights
                backbone_state_dict = {}
                for key, value in state_dict.items():
                    if key.startswith('classifier'):
                        print(f"⚠️  Skipping classifier layer: {key} (shape mismatch)")
                        continue
                    backbone_state_dict[key] = value

                # Load weights with strict=False to handle missing keys
                missing_keys, unexpected_keys = backbone.load_state_dict(backbone_state_dict, strict=False)

                print("✅ Pretrained backbone weights loaded successfully!")
                if missing_keys:
                    print(f"📝 Missing keys (will be randomly initialized): {len(missing_keys)}")
                if unexpected_keys:
                    print(f"📝 Unexpected keys (ignored): {len(unexpected_keys)}")
            else:
                print(f"❌ Pretrained weight file not found: {pretrained_path}")
    elif backbone_name == 'resnet50':
        backbone_full = tv_models.resnet50(pretrained=False)
        if pretrained:
            pretrained_path = config['model'].get('pretrained_path')
            if pretrained_path and os.path.exists(pretrained_path):
                print(f"Loading ResNet50 pretrained weights from: {pretrained_path}")
                checkpoint = torch.load(pretrained_path, map_location='cpu')
                if 'model' in checkpoint:
                    state_dict = checkpoint['model']
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint

                missing_keys, unexpected_keys = backbone_full.load_state_dict(state_dict, strict=False)
                print("✅ ResNet50 pretrained weights loaded successfully!")
                if missing_keys:
                    print(f"📝 Missing keys (will be randomly initialized): {len(missing_keys)}")
                if unexpected_keys:
                    print(f"📝 Unexpected keys (ignored): {len(unexpected_keys)}")
            else:
                print(f"❌ ResNet50 pretrained weight file not found: {pretrained_path}")

        modules = list(backbone_full.children())[:-2]
        backbone = nn.Sequential(*modules)
    else:
        raise ValueError(f"Unsupported backbone: {backbone_name}")

    if backbone_name == 'resnet50':
        feature_channels = 2048
    else:
        feature_channels = 512

    if task_type == 'classification':
        # 根据 head 类型选择不同的分类头
        head_type = config['model'].get('head', 'meta_embedding_classification')

        if head_type == 'meta_embedding_classification':
            head = MetaEmbeddingClassificationHead(
                in_channels=feature_channels,
                num_classes=config['model']['num_classes'],
                crop_classes=config['model']['meta_embedding']['crop_classes'],
                disease_classes=config['model']['meta_embedding']['disease_classes'],
                severity_classes=config['model']['meta_embedding']['severity_classes'],
                embedding_dim=config['model']['meta_embedding']['embedding_dim']
            )
        elif head_type == 'few_shot_classification':
            # 简单分类头：全局平均池化 + 全连接
            head = FewShotClassificationHead(
                in_channels=feature_channels,
                num_classes=config['model']['num_classes']
            )
        else:
            # 默认回退到简单分类头
            head = FewShotClassificationHead(
                in_channels=feature_channels,
                num_classes=config['model']['num_classes']
            )

        class BackboneWithHead(nn.Module):
            def __init__(self, backbone, head, backbone_name):
                super().__init__()
                self.backbone = backbone
                self.head = head
                self.backbone_name = backbone_name

            def forward(self, x):
                if self.backbone_name.startswith('mobile_vit'):
                    features = self.backbone.extract_features(x)
                else:
                    features = self.backbone(x)
                return self.head(features)

        model = BackboneWithHead(backbone, head, backbone_name)

    elif task_type == 'segmentation':
        # Use FewShotClassificationHead as a placeholder
        head = FewShotClassificationHead(
            in_channels=feature_channels,
            num_classes=config['model']['num_classes']
        )
        model = nn.Sequential(backbone, head)

    elif task_type == 'disease':
        head = SeverityClassificationHead(
            in_channels=feature_channels,
            num_classes=config['model']['num_classes']
        )
        model = nn.Sequential(backbone, head)

    elif task_type == 'few_shot':
        if config['meta_learning']['meta_algorithm'] == 'maml':
            model = MAML(
                backbone,
                inner_lr=config['meta_learning']['inner_lr'],
                inner_steps=config['meta_learning']['inner_steps']
            )
        else:  # prototypical
            model = PrototypicalNetwork(backbone)

    return model


def build_optimizer(model, config):
    """Build optimizer"""
    optimizer_type = config['training']['optimizer'].lower()
    lr = float(config['training']['learning_rate'])  # 确保为float类型
    weight_decay = float(config['training'].get('weight_decay', 0))  # 确保为float类型
    # 只优化需要梯度的参数（支持冻结backbone）
    params = [p for p in model.parameters() if p.requires_grad]
    
    if optimizer_type == 'adam':
        optimizer = optim.Adam(params, lr=lr, weight_decay=weight_decay)
    elif optimizer_type == 'adamw':
        optimizer = optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    elif optimizer_type == 'sgd':
        momentum = config['training'].get('momentum', 0.9)
        optimizer = optim.SGD(params, lr=lr, weight_decay=weight_decay, momentum=momentum)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_type}")
    
    return optimizer


def build_scheduler(optimizer, config):
    """Build learning rate scheduler"""
    scheduler_type = config['training'].get('scheduler', 'none')
    
    if scheduler_type == 'cosine':
        epochs = config['training']['epochs']
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif scheduler_type == 'step':
        step_size = config['training'].get('step_size', 30)
        gamma = config['training'].get('gamma', 0.1)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    elif scheduler_type == 'polynomial':
        epochs = config['training']['epochs']
        power = config['training'].get('poly_power', 0.9)
        scheduler = optim.lr_scheduler.PolynomialLR(optimizer, total_iters=epochs, power=power)
    else:
        scheduler = None
    
    return scheduler


def compute_class_weights(config):
    """根据训练集统计类别频次，返回加权交叉熵的类别权重"""
    dataset_cfg = config['dataset']
    num_classes = config['model']['num_classes']
    mode = dataset_cfg.get('mode', 'default')

    counts = np.zeros(num_classes, dtype=np.int64)

    if mode == '10shot':
        train_file = dataset_cfg['train_file']
        with open(train_file, 'r', encoding='utf-8') as f:
            train_data = json.load(f)
        for item in train_data:
            cls = item['disease_class']
            if 0 <= cls < num_classes:
                counts[cls] += 1
    else:
        split_file = dataset_cfg['split_file']
        with open(split_file, 'r', encoding='utf-8') as f:
            split_data = json.load(f)
        for item in split_data['train']:
            cls = item['disease_class']
            if 0 <= cls < num_classes:
                counts[cls] += 1

    # 避免除以0
    counts[counts == 0] = 1
    weights = 1.0 / np.sqrt(counts.astype(np.float32))
    # 归一化到均值为1，避免整体loss缩放过大
    weights = weights / weights.mean()

    return torch.tensor(weights, dtype=torch.float32)


def train_epoch(model, dataloader, optimizer, criterion, device, task_type):
    """Training epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    
    for batch_idx, (inputs, targets) in enumerate(dataloader):
        inputs = inputs.to(device)
        targets = targets.to(device)
        
        # 前向传播
        optimizer.zero_grad()
        
        if task_type == 'classification':
            outputs = model(inputs)
            # 处理MetaEmbeddingHead的输出
            if isinstance(outputs, dict):
                logits = outputs['logits']
            else:
                logits = outputs
            
            loss = criterion(logits, targets)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            # 统计
            total_loss += loss.item()
            _, predicted = logits.max(1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)
            
            # 保存用于F1计算
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
        
        # 打印进度
        if batch_idx % 100 == 0:
            print(f'  Batch {batch_idx}/{len(dataloader)}, Loss: {loss.item():.4f}')
    
    accuracy = correct / total if total > 0 else 0
    f1 = f1_score(all_targets, all_preds, average='macro')
    
    return total_loss / len(dataloader), accuracy, f1


def validate_epoch(model, dataloader, criterion, device, task_type):
    """Validation epoch"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            if task_type == 'classification':
                outputs = model(inputs)
                # 处理MetaEmbeddingHead的输出
                if isinstance(outputs, dict):
                    logits = outputs['logits']
                else:
                    logits = outputs
                
                loss = criterion(logits, targets)
                total_loss += loss.item()
                
                # 计算准确率
                _, predicted = logits.max(1)
                correct += predicted.eq(targets).sum().item()
                total += targets.size(0)
                
                # 保存用于F1计算
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
    
    accuracy = correct / total if total > 0 else 0
    f1 = f1_score(all_targets, all_preds, average='macro')
    
    return total_loss / len(dataloader), accuracy, f1


def load_checkpoint(model, optimizer, checkpoint_path):
    """Load model and optimizer from checkpoint"""
    if os.path.isfile(checkpoint_path):
        print(f"=> Loading checkpoint '{checkpoint_path}'")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # 加载模型状态
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
            
        # 处理多GPU训练的情况
        if hasattr(model, 'module'):
            model.module.load_state_dict(state_dict)
        else:
            model.load_state_dict(state_dict)
            
        # 加载优化器状态
        if 'optimizer' in checkpoint and optimizer is not None:
            optimizer.load_state_dict(checkpoint['optimizer'])
            
        # 加载其他训练状态
        if 'epoch' in checkpoint:
            start_epoch = checkpoint['epoch'] + 1
        else:
            start_epoch = 0
            
        if 'best_metric' in checkpoint:
            best_metric = checkpoint['best_metric']
        else:
            best_metric = 0.0
            
        print(f"=> Loaded checkpoint '{checkpoint_path}' (epoch {start_epoch}, best_metric {best_metric:.4f})")
        return model, optimizer, start_epoch, best_metric
    else:
        print(f"=> No checkpoint found at '{checkpoint_path}'")
        return model, optimizer, 0, 0.0


def save_checkpoint(state, is_best, filename='checkpoint.pth'):
    """Save training checkpoint"""
    torch.save(state, filename)
    if is_best:
        best_model_path = os.path.join(os.path.dirname(filename), 'best_model.pth')
        torch.save(state, best_model_path)


def main():
    parser = argparse.ArgumentParser(description='Training script')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--task', type=str, required=True, 
                       choices=['classification', 'segmentation', 'disease', 'few_shot'],
                       help='Task type')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup logging
    setup_logging(config['logging']['log_dir'])
    logging.info(f"Starting training for {args.task} task")
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")
    
    # 清理显存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"🔧 GPU显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB")
    
    # Set random seed
    torch.manual_seed(config.get('seed', 42))
    
    # Build model
    model = build_model(config, args.task)
    model = model.to(device)

    # 可选：加载额外的初始化权重（例如 Task2 的 MAML-lite 预热结果）
    init_ckpt_path = config['model'].get('init_checkpoint') if 'model' in config else None
    if init_ckpt_path:
        if os.path.exists(init_ckpt_path):
            logging.info(f"Loading init checkpoint from: {init_ckpt_path}")
            ckpt_init = torch.load(init_ckpt_path, map_location='cpu')
            if isinstance(ckpt_init, dict) and 'model_state_dict' in ckpt_init:
                state_dict_init = ckpt_init['model_state_dict']
            else:
                state_dict_init = ckpt_init
            model.load_state_dict(state_dict_init, strict=False)
            logging.info("Init checkpoint loaded (strict=False)")
        else:
            logging.warning(f"Init checkpoint not found: {init_ckpt_path}")
    
    # Task2 10-shot: 支持前若干epoch冻结backbone
    freeze_backbone_epochs = int(config['training'].get('freeze_backbone_epochs', 0))
    if freeze_backbone_epochs > 0 and args.task == 'classification' and hasattr(model, 'backbone'):
        logging.info(f"Freezing backbone parameters for first {freeze_backbone_epochs} epochs")
        for param in model.backbone.parameters():
            param.requires_grad = False
    
    # Build optimizer and scheduler（根据 requires_grad 参数构建）
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    
    # Build dataloaders
    print("🔄 创建数据加载器...")
    train_loader, val_loader = create_dataloaders(config)
    
    # 类别权重（主要给 Task2 10-shot 使用）
    use_class_weights = config['training'].get('use_class_weights', False)
    class_weights = None
    if args.task == 'classification' and use_class_weights:
        class_weights = compute_class_weights(config).to(device)
        logging.info("Using class-weighted CrossEntropyLoss for classification task")

    # Build criterion
    if args.task in ['classification', 'disease']:
        # 可选的 label smoothing
        loss_cfg = config.get('loss', {})
        label_smoothing = float(loss_cfg.get('label_smoothing', 0.0))

        if class_weights is not None:
            criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
        else:
            criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    elif args.task == 'segmentation':
        criterion = nn.CrossEntropyLoss(ignore_index=255)
    else:  # few_shot
        criterion = None  # Loss is computed inside MAML
    
    # 从检查点恢复
    if args.resume:
        model, optimizer, start_epoch, best_metric = load_checkpoint(model, optimizer, args.resume)
        print(f"Resuming training from epoch {start_epoch}")
    else:
        start_epoch = 0
        best_metric = 0.0
    
    # Training loop
    monitor_metric = config['checkpoint']['monitor']  # val_macro_f1
    epochs = config['training']['epochs']
    # early stopping 配置
    early_cfg = config['training'].get('early_stopping', None)
    patience = None
    if early_cfg is not None:
        patience_val = early_cfg.get('patience', None)
        if patience_val is not None:
            patience = int(patience_val)
    no_improve_epochs = 0
    
    print("🚀 开始真正的训练!")
    
    for epoch in range(start_epoch, epochs):
        logging.info(f"Epoch {epoch+1}/{epochs}")
        
        # 真实训练和验证
        train_loss, train_acc, train_f1 = train_epoch(model, train_loader, optimizer, criterion, device, args.task)
        val_loss, val_accuracy, val_f1 = validate_epoch(model, val_loader, criterion, device, args.task)
        
        logging.info(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}, Val F1: {val_f1:.4f}")
        
        # Update scheduler
        if scheduler:
            scheduler.step()
        
        # Determine which metric to monitor
        if monitor_metric == 'val_macro_f1':
            current_metric = val_f1
        elif monitor_metric == 'val_accuracy':
            current_metric = val_accuracy
        else:
            current_metric = val_accuracy  # fallback
        
        # Save checkpoint when monitored metric improves
        if current_metric > best_metric:
            best_metric = current_metric
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_metric': best_metric,
                'best_accuracy': val_accuracy,
                'best_f1': val_f1,
                'monitor_metric': monitor_metric,
                'config': config
            }
            
            checkpoint_dir = config['checkpoint']['save_dir']
            os.makedirs(checkpoint_dir, exist_ok=True)
            torch.save(checkpoint, os.path.join(checkpoint_dir, 'best_model.pth'))
            logging.info(f"🎯 New best model saved! {monitor_metric}: {best_metric:.4f} (Acc: {val_accuracy:.4f}, F1: {val_f1:.4f})")
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
        if (epoch + 1) % 20 == 0:
            last_checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_metric': best_metric,
                'best_accuracy': val_accuracy,
                'best_f1': val_f1,
                'monitor_metric': monitor_metric,
                'config': config
            }
            checkpoint_dir = config['checkpoint']['save_dir']
            os.makedirs(checkpoint_dir, exist_ok=True)
            torch.save(last_checkpoint, os.path.join(checkpoint_dir, 'last.pth'))
            logging.info(f"Last checkpoint saved at epoch {epoch+1}")

        # 在指定epoch之后解冻backbone，并重新构建优化器/学习率调度器
        if freeze_backbone_epochs > 0 and (epoch + 1) == freeze_backbone_epochs and args.task == 'classification' and hasattr(model, 'backbone'):
            logging.info("Unfreezing backbone parameters and rebuilding optimizer/scheduler")
            for param in model.backbone.parameters():
                param.requires_grad = True
            optimizer = build_optimizer(model, config)
            scheduler = build_scheduler(optimizer, config)

        # Early stopping
        if patience is not None and no_improve_epochs >= patience:
            logging.info(f"Early stopping triggered at epoch {epoch+1} (no improvement for {no_improve_epochs} epochs)")
            break
    
    logging.info("Training completed!")


if __name__ == '__main__':
    main()
