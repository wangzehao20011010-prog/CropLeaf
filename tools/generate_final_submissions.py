"""
简化版：生成所有任务的预测结果CSV
直接复用现有评估脚本的逻辑
"""
import os
import sys
import yaml
import torch
import json
import csv
import argparse
from pathlib import Path
from tqdm import tqdm
import logging

sys.path.append(str(Path(__file__).parent.parent))

from tools.train import build_model
from models.multitask import build_multitask_model
from tools.task4_train import create_data_loaders


def generate_task1_csv(output_file):
    """生成Task1预测结果"""
    print("\n" + "="*60)
    print("📊 Task1: 61类疾病分类")
    print("="*60)
    
    # 加载配置和模型
    config_path = 'configs/task1.yaml'
    checkpoint_path = 'checkpoints/task1/best_model.pth'
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载数据
    split_file = config['dataset']['split_file']
    with open(split_file, 'r', encoding='utf-8') as f:
        split_data = json.load(f)
    
    val_data = split_data.get('val', [])
    
    # 加载模型
    model = build_model(config, 'classification')
    model = model.to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 数据加载器
    from torchvision import transforms
    from PIL import Image
    from torch.utils.data import Dataset, DataLoader
    
    class SimpleDataset(Dataset):
        def __init__(self, items, data_root, transform):
            self.items = items
            self.data_root = data_root
            self.transform = transform
        
        def __len__(self):
            return len(self.items)
        
        def __getitem__(self, idx):
            item = self.items[idx]
            img_path = os.path.join(self.data_root, item['image_id'])
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, item['image_id']
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = SimpleDataset(val_data, config['dataset']['data_root'], transform)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)
    
    # 预测
    predictions = []
    print("🔍 正在预测...")
    with torch.no_grad():
        for images, image_ids in tqdm(dataloader):
            images = images.to(device)
            outputs = model(images)
            
            # 处理不同的输出格式
            if isinstance(outputs, dict):
                logits = outputs['logits']
            else:
                logits = outputs
            
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            
            for i, pred in enumerate(preds):
                predictions.append({
                    'image_id': image_ids[i],
                    'label': int(pred)
                })
    
    # 保存CSV
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['image_id', 'label'])
        writer.writeheader()
        writer.writerows(predictions)
    
    print(f"✅ 已保存 {len(predictions)} 条预测结果")
    return predictions


def generate_task3_csv(output_file):
    """生成Task3预测结果"""
    print("\n" + "="*60)
    print("📊 Task3: 3级严重度分级")
    print("="*60)
    
    config_path = 'configs/task3_v2.yaml'
    checkpoint_path = 'checkpoints/task3_v2/best_model.pth'
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载数据
    annotations_file = config['dataset']['annotations_file']
    with open(annotations_file, 'r', encoding='utf-8') as f:
        all_data = json.load(f)
    
    train_ratio = config['dataset'].get('train_ratio', 0.9)
    split_idx = int(len(all_data) * train_ratio)
    val_data = all_data[split_idx:]
    
    # 加载模型 - Task3使用SeverityClassificationHead
    from torchvision import models as tv_models
    from models.heads import SeverityClassificationHead
    
    # 构建backbone
    backbone_full = tv_models.resnet50(pretrained=False)
    
    # 加载checkpoint来确定正确的结构
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 从checkpoint中检查head类型
    has_ordinal = any('ordinal' in k for k in checkpoint['model_state_dict'].keys())
    
    if has_ordinal:
        # Task3 V2使用SeverityClassificationHead
        modules = list(backbone_full.children())[:-2]
        backbone = torch.nn.Sequential(*modules)
        head = SeverityClassificationHead(
            in_channels=2048,
            num_classes=config['model']['num_classes'],
            use_attention=True,
            use_ordinal=True
        )
        
        class BackboneWithHead(torch.nn.Module):
            def __init__(self, backbone, head):
                super().__init__()
                self.backbone = backbone
                self.head = head
            
            def forward(self, x):
                features = self.backbone(x)
                return self.head(features)
        
        model = BackboneWithHead(backbone, head)
    else:
        # 使用简单分类头
        model = build_model(config, 'classification')
    
    model = model.to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 数据加载
    from torchvision import transforms
    from PIL import Image
    from torch.utils.data import Dataset, DataLoader
    
    class SimpleDataset(Dataset):
        def __init__(self, items, data_root, transform):
            self.items = items
            self.data_root = data_root
            self.transform = transform
        
        def __len__(self):
            return len(self.items)
        
        def __getitem__(self, idx):
            item = self.items[idx]
            img_path = os.path.join(self.data_root, item['image_id'])
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, item['image_id']
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = SimpleDataset(val_data, config['dataset']['data_root'], transform)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)
    
    # 预测
    predictions = []
    print("🔍 正在预测...")
    with torch.no_grad():
        for images, image_ids in tqdm(dataloader):
            images = images.to(device)
            outputs = model(images)
            
            # 处理不同的输出格式
            if isinstance(outputs, dict):
                logits = outputs['logits']
            else:
                logits = outputs
            
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            
            for i, pred in enumerate(preds):
                predictions.append({
                    'image_id': image_ids[i],
                    'severity': int(pred)
                })
    
    # 保存CSV
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['image_id', 'severity'])
        writer.writeheader()
        writer.writerows(predictions)
    
    print(f"✅ 已保存 {len(predictions)} 条预测结果")
    return predictions


def generate_task4_csv_and_json(output_csv, output_json):
    """生成Task4预测结果"""
    print("\n" + "="*60)
    print("📊 Task4: 多任务学习")
    print("="*60)
    
    config_path = 'configs/task4_v2.yaml'
    checkpoint_path = 'checkpoints/task4_v2/best_model.pth'
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载模型
    model = build_multitask_model(config, device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 创建数据加载器（使用一个临时logger）
    import logging
    logger = logging.getLogger('task4')
    logger.setLevel(logging.INFO)
    
    _, val_loader = create_data_loaders(config, logger)
    
    # 预测
    csv_predictions = []
    json_reports = []
    severity_names = ['健康', '一般疾病', '严重疾病']
    
    print("🔍 正在预测...")
    with torch.no_grad():
        for batch_idx, (images, disease_labels, severity_labels) in enumerate(tqdm(val_loader)):
            images = images.to(device)
            
            outputs = model(images)
            
            # Disease预测
            disease_logits = outputs['disease_logits']
            disease_probs = torch.softmax(disease_logits, dim=1)
            disease_preds = torch.argmax(disease_logits, dim=1)
            disease_confs = torch.max(disease_probs, dim=1)[0]
            
            # Severity预测
            severity_logits = outputs['severity_logits']
            severity_probs = torch.softmax(severity_logits, dim=1)
            severity_preds = torch.argmax(severity_logits, dim=1)
            severity_confs = torch.max(severity_probs, dim=1)[0]
            
            # 保存结果
            for i in range(len(images)):
                img_id = f"batch{batch_idx:04d}_img{i:02d}.jpg"
                
                # CSV格式
                csv_predictions.append({
                    'image_id': img_id,
                    'disease_label': int(disease_preds[i]),
                    'severity_label': int(severity_preds[i])
                })
                
                # JSON格式
                json_reports.append({
                    'image_id': img_id,
                    'disease': {
                        'label': int(disease_preds[i]),
                        'confidence': float(disease_confs[i])
                    },
                    'severity': {
                        'label': int(severity_preds[i]),
                        'level': severity_names[int(severity_preds[i])],
                        'confidence': float(severity_confs[i])
                    },
                    'joint_confidence': float(disease_confs[i] * severity_confs[i])
                })
    
    # 保存CSV
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['image_id', 'disease_label', 'severity_label'])
        writer.writeheader()
        writer.writerows(csv_predictions)
    
    print(f"✅ 已保存 {len(csv_predictions)} 条CSV结果")
    
    # 保存JSON
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(json_reports, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 已保存 {len(json_reports)} 条JSON报告")
    
    return csv_predictions, json_reports


def main():
    parser = argparse.ArgumentParser(description='生成所有任务的最终提交文件')
    parser.add_argument('--output-dir', type=str, default='final_results',
                       help='输出文件夹')
    args = parser.parse_args()
    
    # 创建输出文件夹
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print(f"🔧 输出目录: {output_dir.absolute()}")
    
    # Task1
    try:
        generate_task1_csv(output_dir / 'task1.csv')
    except Exception as e:
        print(f"❌ Task1失败: {e}")
        import traceback
        traceback.print_exc()
    
    # Task3 (没有Task2的checkpoint)
    try:
        generate_task3_csv(output_dir / 'task3.csv')
    except Exception as e:
        print(f"❌ Task3失败: {e}")
        import traceback
        traceback.print_exc()
    
    # Task4
    try:
        generate_task4_csv_and_json(
            output_dir / 'task4.csv',
            output_dir / 'task4_reports.json'
        )
    except Exception as e:
        print(f"❌ Task4失败: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*60)
    print("✨ 生成完成！")
    print(f"📁 输出目录: {output_dir.absolute()}")
    print("="*60)
    print("\n文件列表:")
    for file in sorted(output_dir.glob('*')):
        size_kb = file.stat().st_size / 1024
        print(f"  - {file.name} ({size_kb:.1f} KB)")


if __name__ == '__main__':
    main()
