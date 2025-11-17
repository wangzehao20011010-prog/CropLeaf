"""
统一生成所有任务的预测结果
输出格式：
- Task1: task1.csv (image_id, label)
- Task2: task2.csv (image_id, label)
- Task3: task3.csv (image_id, severity)
- Task4: task4.csv (image_id, disease_label, severity_label) + report.json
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
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image

sys.path.append(str(Path(__file__).parent.parent))

from tools.train import build_model
from models.multitask import build_multitask_model
from tools.task4_train import MultiTaskDataset, create_data_loaders


class SimpleDataset(torch.utils.data.Dataset):
    """简单的图片数据集"""
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        if self.transform:
            image = self.transform(image)
        label = self.labels[idx] if self.labels else -1
        return image, label, self.image_paths[idx]


def load_split_data(split_file, data_root):
    """加载split文件的验证集数据"""
    with open(split_file, 'r', encoding='utf-8') as f:
        split_data = json.load(f)
    
    val_data = split_data.get('val', [])
    image_paths = [os.path.join(data_root, item['image_id']) for item in val_data]
    labels = [item['disease_class'] for item in val_data]
    image_ids = [item['image_id'] for item in val_data]
    
    return image_ids, image_paths, labels


@torch.no_grad()
def generate_task1_predictions(config_path, checkpoint_path, output_file, device):
    """生成Task1预测结果"""
    print("\n" + "="*60)
    print("📊 Task1: 61类疾病分类")
    print("="*60)
    
    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 加载数据
    split_file = config['dataset']['split_file']
    data_root = config['dataset']['data_root']
    image_ids, image_paths, labels = load_split_data(split_file, data_root)
    
    # 数据转换
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = SimpleDataset(image_paths, labels, transform)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)
    
    # 加载模型 (Task1)
    model = build_model(config, 'classification')
    model = model.to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 预测
    predictions = []
    print("🔍 正在预测...")
    for images, _, paths in tqdm(dataloader):
        images = images.to(device)
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        
        for i, pred in enumerate(preds):
            img_id = os.path.basename(paths[i])
            predictions.append({'image_id': img_id, 'label': int(pred)})
    
    # 保存CSV
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['image_id', 'label'])
        writer.writeheader()
        writer.writerows(predictions)
    
    print(f"✅ 已保存 {len(predictions)} 条预测结果到: {output_file}")
    return predictions


@torch.no_grad()
def generate_task2_predictions(checkpoint_path, output_file, device):
    """生成Task2预测结果（使用fold1的模型）"""
    print("\n" + "="*60)
    print("📊 Task2: 10-shot学习")
    print("="*60)
    
    # Task2使用相同的验证集，复用Task1的数据加载
    config_path = 'configs/task1.yaml'
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    split_file = config['dataset']['split_file']
    data_root = config['dataset']['data_root']
    image_ids, image_paths, labels = load_split_data(split_file, data_root)
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = SimpleDataset(image_paths, labels, transform)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)
    
    # 加载模型 (Task2)
    config['model']['num_classes'] = 61
    model = build_model(config, 'classification')
    model = model.to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 预测
    predictions = []
    print("🔍 正在预测...")
    for images, _, paths in tqdm(dataloader):
        images = images.to(device)
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        
        for i, pred in enumerate(preds):
            img_id = os.path.basename(paths[i])
            predictions.append({'image_id': img_id, 'label': int(pred)})
    
    # 保存CSV
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['image_id', 'label'])
        writer.writeheader()
        writer.writerows(predictions)
    
    print(f"✅ 已保存 {len(predictions)} 条预测结果到: {output_file}")
    return predictions


@torch.no_grad()
def generate_task3_predictions(config_path, checkpoint_path, output_file, device):
    """生成Task3预测结果"""
    print("\n" + "="*60)
    print("📊 Task3: 3级严重度分级")
    print("="*60)
    
    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 加载Task3的验证集
    annotations_file = config['dataset']['annotations_file']
    data_root = config['dataset']['data_root']
    
    with open(annotations_file, 'r', encoding='utf-8') as f:
        all_data = json.load(f)
    
    # 按比例划分验证集
    train_ratio = config['dataset'].get('train_ratio', 0.9)
    split_idx = int(len(all_data) * train_ratio)
    val_data = all_data[split_idx:]
    
    image_ids = [item['image_id'] for item in val_data]
    image_paths = [os.path.join(data_root, item['image_id']) for item in val_data]
    labels = [item['severity_level'] for item in val_data]
    
    # 数据转换
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = SimpleDataset(image_paths, labels, transform)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)
    
    # 加载模型 (Task3)
    model = build_model(config, 'classification')
    model = model.to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 预测
    predictions = []
    print("🔍 正在预测...")
    for images, _, paths in tqdm(dataloader):
        images = images.to(device)
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        
        for i, pred in enumerate(preds):
            img_id = os.path.basename(paths[i])
            predictions.append({'image_id': img_id, 'severity': int(pred)})
    
    # 保存CSV
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['image_id', 'severity'])
        writer.writeheader()
        writer.writerows(predictions)
    
    print(f"✅ 已保存 {len(predictions)} 条预测结果到: {output_file}")
    return predictions


@torch.no_grad()
def generate_task4_predictions(config_path, checkpoint_path, output_csv, output_json, device):
    """生成Task4预测结果"""
    print("\n" + "="*60)
    print("📊 Task4: 多任务学习")
    print("="*60)
    
    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 加载模型
    model = build_multitask_model(config, device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 创建数据加载器
    _, val_loader = create_data_loaders(config, None)
    
    # 预测
    csv_predictions = []
    json_reports = []
    
    print("🔍 正在预测...")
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
            img_id = f"image_{batch_idx * val_loader.batch_size + i}.jpg"
            
            # CSV格式（简洁）
            csv_predictions.append({
                'image_id': img_id,
                'disease_label': int(disease_preds[i]),
                'severity_label': int(severity_preds[i])
            })
            
            # JSON格式（详细报告）
            severity_names = ['健康', '一般疾病', '严重疾病']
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
    
    print(f"✅ 已保存 {len(csv_predictions)} 条CSV结果到: {output_csv}")
    
    # 保存JSON
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(json_reports, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 已保存 {len(json_reports)} 条JSON报告到: {output_json}")
    
    return csv_predictions, json_reports


def main():
    parser = argparse.ArgumentParser(description='生成所有任务的预测结果')
    parser.add_argument('--output-dir', type=str, default='final_results',
                       help='输出文件夹')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='设备')
    args = parser.parse_args()
    
    # 创建输出文件夹
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    device = torch.device(args.device)
    print(f"🔧 使用设备: {device}")
    
    # Task1
    try:
        generate_task1_predictions(
            config_path='configs/task1.yaml',
            checkpoint_path='checkpoints/task1/best_model.pth',
            output_file=output_dir / 'task1.csv',
            device=device
        )
    except Exception as e:
        print(f"❌ Task1预测失败: {e}")
    
    # Task2
    try:
        generate_task2_predictions(
            checkpoint_path='checkpoints/task2_10shot/fold1_tuned/best_model.pth',
            output_file=output_dir / 'task2.csv',
            device=device
        )
    except Exception as e:
        print(f"❌ Task2预测失败: {e}")
    
    # Task3
    try:
        generate_task3_predictions(
            config_path='configs/task3_v2.yaml',
            checkpoint_path='checkpoints/task3_v2/best_model.pth',
            output_file=output_dir / 'task3.csv',
            device=device
        )
    except Exception as e:
        print(f"❌ Task3预测失败: {e}")
    
    # Task4
    try:
        generate_task4_predictions(
            config_path='configs/task4_v2.yaml',
            checkpoint_path='checkpoints/task4_v2/best_model.pth',
            output_csv=output_dir / 'task4.csv',
            output_json=output_dir / 'task4_reports.json',
            device=device
        )
    except Exception as e:
        print(f"❌ Task4预测失败: {e}")
    
    print("\n" + "="*60)
    print("✨ 所有预测结果已生成！")
    print(f"📁 输出目录: {output_dir.absolute()}")
    print("="*60)
    print("\n文件列表:")
    for file in sorted(output_dir.glob('*')):
        print(f"  - {file.name}")


if __name__ == '__main__':
    main()
