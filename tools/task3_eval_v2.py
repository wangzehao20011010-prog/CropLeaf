"""
Task3: Evaluate 4-class severity classification model
评估4级严重度分类模型，输出指标和可视化
"""
import argparse
import yaml
import torch
import torch.nn as nn
import torchvision.models as tv_models
import os
import sys
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix
)

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from models.heads import SeverityClassificationHead
from tools.dataset import CropDiseaseDataset, create_transforms
from torch.utils.data import DataLoader


def build_model(config, checkpoint_path, device):
    """Build model and load checkpoint"""
    # Build backbone
    backbone_name = config['model'].get('backbone', 'resnet50')
    if backbone_name == 'resnet50':
        backbone_full = tv_models.resnet50(pretrained=False)
        backbone = nn.Sequential(*list(backbone_full.children())[:-2])
        in_channels = 2048
    else:
        raise NotImplementedError(f"Backbone {backbone_name} not implemented")
    
    # Build head (3-class)
    head = SeverityClassificationHead(
        in_channels=in_channels,
        num_classes=3,  # 3级分类
        dropout=0.1,
        use_ordinal=config['model']['ordinal_regression']['enable']
    )
    
    # Create model
    class SeverityModel(nn.Module):
        def __init__(self, backbone, head):
            super().__init__()
            self.backbone = backbone
            self.head = head
        
        def forward(self, x):
            features = self.backbone(x)
            return self.head(features)
    
    model = SeverityModel(backbone, head)
    
    # Load checkpoint
    print(f"📦 加载模型: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    return model


@torch.no_grad()
def evaluate_model(model, data_loader, device):
    """Evaluate model on dataset"""
    all_preds = []
    all_labels = []
    all_probs = []
    
    print("🔍 开始评估...")
    for images, labels in tqdm(data_loader):
        images = images.to(device)
        
        # Forward
        outputs = model(images)
        logits = outputs['logits']
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    return all_preds, all_labels, all_probs


def compute_metrics(preds, labels):
    """Compute evaluation metrics"""
    metrics = {}
    
    # Overall metrics
    metrics['accuracy'] = accuracy_score(labels, preds)
    metrics['macro_f1'] = f1_score(labels, preds, average='macro')
    metrics['macro_precision'] = precision_score(labels, preds, average='macro')
    metrics['macro_recall'] = recall_score(labels, preds, average='macro')
    
    # Per-class metrics
    class_names = ['Healthy', 'Moderate_Disease', 'Severe_Disease']
    report = classification_report(labels, preds, target_names=class_names, output_dict=True)
    
    metrics['per_class'] = {}
    for i, cls_name in enumerate(class_names):
        metrics['per_class'][cls_name] = {
            'precision': report[cls_name]['precision'],
            'recall': report[cls_name]['recall'],
            'f1-score': report[cls_name]['f1-score'],
            'support': report[cls_name]['support']
        }
    
    # Confusion matrix
    cm = confusion_matrix(labels, preds)
    metrics['confusion_matrix'] = cm.tolist()
    
    return metrics


def plot_confusion_matrix(cm, class_names, output_path):
    """Plot confusion matrix"""
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)
    plt.title('Confusion Matrix - Task3 Severity Classification')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ 混淆矩阵已保存: {output_path}")


def plot_per_class_metrics(metrics, output_path):
    """Plot per-class metrics"""
    class_names = ['Healthy', 'Moderate_Disease', 'Severe_Disease']
    
    precisions = [metrics['per_class'][cls]['precision'] for cls in class_names]
    recalls = [metrics['per_class'][cls]['recall'] for cls in class_names]
    f1_scores = [metrics['per_class'][cls]['f1-score'] for cls in class_names]
    
    x = np.arange(len(class_names))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width, precisions, width, label='Precision', alpha=0.8)
    ax.bar(x, recalls, width, label='Recall', alpha=0.8)
    ax.bar(x + width, f1_scores, width, label='F1-Score', alpha=0.8)
    
    ax.set_xlabel('Severity Class')
    ax.set_ylabel('Score')
    ax.set_title('Per-Class Metrics - Task3 Severity Classification')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1.0])
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ 每类指标图已保存: {output_path}")


def print_metrics_summary(metrics):
    """Print metrics summary"""
    print("\n" + "="*60)
    print("📊 Task3 Severity Classification - 评估结果")
    print("="*60)
    
    print(f"\n总体指标:")
    print(f"  Accuracy:          {metrics['accuracy']:.4f}")
    print(f"  Macro F1-Score:    {metrics['macro_f1']:.4f}")
    print(f"  Macro Precision:   {metrics['macro_precision']:.4f}")
    print(f"  Macro Recall:      {metrics['macro_recall']:.4f}")
    
    print(f"\n每类指标:")
    class_names = ['Healthy', 'Moderate_Disease', 'Severe_Disease']
    print(f"  {'Class':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
    print(f"  {'-'*58}")
    
    for cls_name in class_names:
        cls_metrics = metrics['per_class'][cls_name]
        print(f"  {cls_name:<12} "
              f"{cls_metrics['precision']:<12.4f} "
              f"{cls_metrics['recall']:<12.4f} "
              f"{cls_metrics['f1-score']:<12.4f} "
              f"{int(cls_metrics['support']):<10}")
    
    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Evaluate Task3 severity classification')
    parser.add_argument('--config', type=str, default='configs/task3.yaml',
                        help='Config file')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/task3/best_model.pth',
                        help='Model checkpoint')
    parser.add_argument('--data-json', type=str, default='data/severity_4class.json',
                        help='Data annotations')
    parser.add_argument('--data-root', type=str, default='data/cleaned',
                        help='Data root directory')
    parser.add_argument('--output-dir', type=str, default='evaluation_results/task3',
                        help='Output directory')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 设备: {device}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load data
    print(f"📁 加载数据: {args.data_json}")
    with open(args.data_json, 'r', encoding='utf-8') as f:
        annotations = json.load(f)
    
    # Convert severity_level to disease_class
    for ann in annotations:
        ann['disease_class'] = ann.get('severity_level', ann.get('severity_id', 0))
    
    # Create dataset
    transform = create_transforms(is_training=False, image_size=512)
    dataset = CropDiseaseDataset(
        annotations=annotations,
        data_root=args.data_root,
        transform=transform
    )
    
    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    print(f"   总样本数: {len(dataset)}")
    
    # Build model
    model = build_model(config, args.checkpoint, device)
    
    # Evaluate
    preds, labels, probs = evaluate_model(model, data_loader, device)
    
    # Compute metrics
    metrics = compute_metrics(preds, labels)
    
    # Print summary
    print_metrics_summary(metrics)
    
    # Save metrics
    metrics_path = os.path.join(args.output_dir, 'metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"✅ 指标已保存: {metrics_path}")
    
    # Plot confusion matrix
    cm = np.array(metrics['confusion_matrix'])
    class_names = ['Healthy', 'Moderate_Disease', 'Severe_Disease']
    cm_path = os.path.join(args.output_dir, 'confusion_matrix.png')
    plot_confusion_matrix(cm, class_names, cm_path)
    
    # Plot per-class metrics
    metrics_plot_path = os.path.join(args.output_dir, 'per_class_metrics.png')
    plot_per_class_metrics(metrics, metrics_plot_path)
    
    print("\n✨ 评估完成！")


if __name__ == '__main__':
    main()
