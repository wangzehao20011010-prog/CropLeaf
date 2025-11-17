"""
Task3: Generate 4-class severity labels from Task1 model predictions
自动基于Task1模型的预测置信度生成4级严重度标签
"""
import argparse
import json
import os
import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from models.mobile_vit import MobileViT
from models.heads import MetaEmbeddingClassificationHead
import torchvision.models as tv_models
from tools.dataset import CropDiseaseDataset


def build_task1_model(config_path, checkpoint_path, device):
    """Build Task1 model for inference"""
    import yaml
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Build backbone
    backbone_name = config['model'].get('backbone', 'resnet50')
    if backbone_name == 'resnet50':
        backbone_full = tv_models.resnet50(pretrained=False)
        # Remove the final FC layer
        backbone = nn.Sequential(*list(backbone_full.children())[:-2])
        in_channels = 2048
    else:
        backbone = MobileViT()
        in_channels = 512
    
    # Build head
    head = MetaEmbeddingClassificationHead(
        in_channels=in_channels,
        num_classes=61,
        dropout=0.1
    )
    
    # Create model
    class Task1Model(nn.Module):
        def __init__(self, backbone, head):
            super().__init__()
            self.backbone = backbone
            self.head = head
        
        def forward(self, x):
            features = self.backbone(x)
            out = self.head(features)
            return out['logits']
    
    model = Task1Model(backbone, head)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    return model


def compute_severity_from_confidence(confidence, class_distribution):
    """
    基于模型置信度和类别分布计算严重度
    
    Severity分级规则:
    - 0 (Healthy): 置信度 > 0.85
    - 1 (Mild): 0.70 < 置信度 <= 0.85
    - 2 (Moderate): 0.50 < 置信度 <= 0.70
    - 3 (Severe): 置信度 <= 0.50
    
    这个规则假设：模型越确信，病害越轻微或健康
    """
    if confidence > 0.85:
        return 0  # Healthy/Very mild
    elif confidence > 0.70:
        return 1  # Mild
    elif confidence > 0.50:
        return 2  # Moderate
    else:
        return 3  # Severe


def generate_severity_labels(task1_model, data_loader, device, output_path):
    """
    使用Task1模型生成4级严重度标签
    """
    results = []
    severity_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    
    print("🔍 正在使用Task1模型生成严重度标签...")
    
    with torch.no_grad():
        for batch in tqdm(data_loader):
            images = batch['image'].to(device)
            image_ids = batch['image_id']
            
            # 前向推理
            logits = task1_model(images)
            probs = torch.softmax(logits, dim=1)
            
            # 获取最高置信度
            confidences, pred_classes = torch.max(probs, dim=1)
            
            # 计算类别分布熵（不确定性）
            entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=1)
            
            for idx in range(len(image_ids)):
                confidence = confidences[idx].item()
                pred_class = pred_classes[idx].item()
                image_id = image_ids[idx]
                ent = entropy[idx].item()
                
                # 计算严重度
                class_dist = probs[idx].cpu().numpy()
                severity = compute_severity_from_confidence(confidence, class_dist)
                
                results.append({
                    'image_id': image_id,
                    'severity_id': int(severity),
                    'confidence': float(confidence),
                    'entropy': float(ent),
                    'predicted_disease_class': int(pred_class)
                })
                
                severity_counts[severity] += 1
    
    # 打印统计信息
    total = sum(severity_counts.values())
    print("\n📊 严重度标签分布:")
    print(f"  - Severity 0 (Healthy): {severity_counts[0]} ({severity_counts[0]/total*100:.1f}%)")
    print(f"  - Severity 1 (Mild):    {severity_counts[1]} ({severity_counts[1]/total*100:.1f}%)")
    print(f"  - Severity 2 (Moderate):{severity_counts[2]} ({severity_counts[2]/total*100:.1f}%)")
    print(f"  - Severity 3 (Severe):  {severity_counts[3]} ({severity_counts[3]/total*100:.1f}%)")
    
    # 保存结果
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ 标签已保存到: {output_path}")
    print(f"   总样本数: {len(results)}")
    
    return results, severity_counts


def main():
    parser = argparse.ArgumentParser(description='Generate 4-class severity labels')
    parser.add_argument('--task1-config', type=str, default='configs/task1.yaml',
                        help='Task1 config file')
    parser.add_argument('--task1-checkpoint', type=str, default='checkpoints/task1/best_model.pth',
                        help='Task1 checkpoint file')
    parser.add_argument('--data-json', type=str, default='data/cleaned/annotations.json',
                        help='Input data annotations')
    parser.add_argument('--data-root', type=str, default='data/cleaned',
                        help='Root directory of images')
    parser.add_argument('--output', type=str, default='data/severity_4class.json',
                        help='Output severity labels JSON')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size for inference')
    parser.add_argument('--num-workers', type=int, default=4,
                        help='Number of data loading workers')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 使用设备: {device}")
    
    # Load Task1 model
    print(f"📦 加载Task1模型: {args.task1_checkpoint}")
    task1_model = build_task1_model(args.task1_config, args.task1_checkpoint, device)
    
    # Load data
    print(f"📁 加载数据: {args.data_json}")
    with open(args.data_json, 'r', encoding='utf-8') as f:
        annotations = json.load(f)
    
    # Create dataset
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    dataset = CropDiseaseDataset(
        data_root=args.data_root,
        annotations=annotations,
        transform=transform,
        return_image_id=True
    )
    
    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    print(f"   总样本数: {len(dataset)}")
    
    # Generate labels
    results, severity_counts = generate_severity_labels(
        task1_model, data_loader, device, args.output
    )
    
    print("\n✨ 标签生成完成！")


if __name__ == '__main__':
    main()
