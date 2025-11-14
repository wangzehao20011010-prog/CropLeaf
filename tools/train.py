"""
Training script for all tasks
"""
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import sys
import logging
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from models.mobile_vit import MobileViT
from models.heads import ClassificationHead, SegmentationHead, DiseaseDetectionHead
from models.meta import MAML, PrototypicalNetwork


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
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def build_model(config, task_type):
    """Build model based on task type"""
    # Build backbone
    backbone = MobileViT()
    
    if task_type == 'classification':
        head = ClassificationHead(
            in_channels=512,
            num_classes=config['model']['num_classes']
        )
        model = nn.Sequential(backbone, head)
        
    elif task_type == 'segmentation':
        head = SegmentationHead(
            in_channels=512,
            num_classes=config['model']['num_classes']
        )
        model = nn.Sequential(backbone, head)
        
    elif task_type == 'disease':
        head = DiseaseDetectionHead(
            in_channels=512,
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
    lr = config['training']['learning_rate']
    weight_decay = config['training'].get('weight_decay', 0)
    
    if optimizer_type == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_type == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_type == 'sgd':
        momentum = config['training'].get('momentum', 0.9)
        optimizer = optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=momentum)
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


def train_epoch(model, dataloader, optimizer, criterion, device, task_type):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    num_batches = len(dataloader)
    
    for batch_idx, batch in enumerate(dataloader):
        if task_type == 'few_shot':
            # Few-shot learning batch structure
            support_x, support_y, query_x, query_y = batch
            support_x = support_x.to(device)
            support_y = support_y.to(device)
            query_x = query_x.to(device)
            query_y = query_y.to(device)
            
            optimizer.zero_grad()
            result = model(support_x, support_y, query_x, query_y)
            loss = result['loss']
            
        else:
            # Standard supervised learning
            inputs, targets = batch
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            
            if task_type == 'disease' and isinstance(outputs, tuple):
                outputs, _ = outputs  # Ignore attention weights during training
            
            loss = criterion(outputs, targets)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        if batch_idx % 10 == 0:
            logging.info(f'Batch {batch_idx}/{num_batches}, Loss: {loss.item():.4f}')
    
    return total_loss / num_batches


def validate_epoch(model, dataloader, criterion, device, task_type):
    """Validate for one epoch"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in dataloader:
            if task_type == 'few_shot':
                support_x, support_y, query_x, query_y = batch
                support_x = support_x.to(device)
                support_y = support_y.to(device)
                query_x = query_x.to(device)
                query_y = query_y.to(device)
                
                result = model(support_x, support_y, query_x, query_y)
                loss = result['loss']
                accuracy = result.get('accuracy', 0)
                
                total_loss += loss.item()
                correct += accuracy.item() * query_y.size(0)
                total += query_y.size(0)
                
            else:
                inputs, targets = batch
                inputs = inputs.to(device)
                targets = targets.to(device)
                
                outputs = model(inputs)
                
                if task_type == 'disease' and isinstance(outputs, tuple):
                    outputs, _ = outputs
                
                loss = criterion(outputs, targets)
                total_loss += loss.item()
                
                # Calculate accuracy
                if task_type in ['classification', 'disease']:
                    _, predicted = outputs.max(1)
                    correct += predicted.eq(targets).sum().item()
                    total += targets.size(0)
                elif task_type == 'segmentation':
                    predicted = outputs.argmax(1)
                    valid_mask = targets != 255
                    if valid_mask.sum() > 0:
                        correct += predicted[valid_mask].eq(targets[valid_mask]).sum().item()
                        total += valid_mask.sum().item()
    
    accuracy = correct / total if total > 0 else 0
    return total_loss / len(dataloader), accuracy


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
    
    # Set random seed
    torch.manual_seed(config.get('seed', 42))
    
    # Build model
    model = build_model(config, args.task)
    model = model.to(device)
    
    # Build optimizer and scheduler
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    
    # TODO: Build dataloaders (implement dataset classes)
    # train_loader = build_dataloader(config, 'train', args.task)
    # val_loader = build_dataloader(config, 'val', args.task)
    
    # Build criterion
    if args.task in ['classification', 'disease']:
        criterion = nn.CrossEntropyLoss()
    elif args.task == 'segmentation':
        criterion = nn.CrossEntropyLoss(ignore_index=255)
    else:  # few_shot
        criterion = None  # Loss is computed inside MAML
    
    # Training loop
    best_accuracy = 0
    epochs = config['training']['epochs']
    
    for epoch in range(epochs):
        logging.info(f"Epoch {epoch+1}/{epochs}")
        
        # TODO: Implement actual training with dataloaders
        # train_loss = train_epoch(model, train_loader, optimizer, criterion, device, args.task)
        # val_loss, val_accuracy = validate_epoch(model, val_loader, criterion, device, args.task)
        
        # Placeholder for demonstration
        train_loss = 0.5
        val_loss = 0.4
        val_accuracy = 0.8
        
        logging.info(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}")
        
        # Update scheduler
        if scheduler:
            scheduler.step()
        
        # Save checkpoint
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_accuracy': best_accuracy,
                'config': config
            }
            
            checkpoint_dir = config['checkpoint']['save_dir']
            os.makedirs(checkpoint_dir, exist_ok=True)
            torch.save(checkpoint, os.path.join(checkpoint_dir, 'best_model.pth'))
            logging.info(f"New best model saved with accuracy: {best_accuracy:.4f}")
    
    logging.info("Training completed!")


if __name__ == '__main__':
    main()
