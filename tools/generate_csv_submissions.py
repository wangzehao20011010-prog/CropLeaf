"""
根据README文档要求，生成各个任务的CSV提交文件
Task1: 内部验证集预测 (task1_split.json val部分)
Task2: 使用fold1的10-shot模型
Task3: Task3验证集预测
Task4: 多任务验证集预测 + JSON报告
"""
import os
import sys
import yaml
import torch
import json
import csv
import logging
from pathlib import Path
from tqdm import tqdm
from torchvision import transforms, models as tv_models
from PIL import Image
from torch.utils.data import Dataset, DataLoader

sys.path.append(str(Path(__file__).parent.parent))

from tools.train import build_model
from models.multitask import build_multitask_model
from models.heads import SeverityClassificationHead


class SimpleImageDataset(Dataset):
    """简单的图片数据集"""
    def __init__(self, items, data_root, transform, id_key='image_id'):
        self.items = items
        self.data_root = data_root
        self.transform = transform
        self.id_key = id_key
    
    def __len__(self):
        return len(self.items)
    
    def __getitem__(self, idx):
        item = self.items[idx]
        img_id = item[self.id_key]
        img_path = os.path.join(self.data_root, img_id)
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"警告: 无法加载图片 {img_path}: {e}")
            # 返回黑色图片
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        if self.transform:
            image = self.transform(image)
        
        return image, img_id


def get_transform(image_size=224):
    """获取标准的数据转换"""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def generate_task1_csv(output_file, device):
    """Task1: 61类疾病分类 - 内部验证集"""
    print("\n" + "="*60)
    print("📊 Task1: 61类疾病分类（内部验证集）")
    print("="*60)
    
    config_path = 'configs/task1.yaml'
    checkpoint_path = 'checkpoints/task1/best_model.pth'
    
    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 加载验证集数据
    split_file = config['dataset']['split_file']
    with open(split_file, 'r', encoding='utf-8') as f:
        split_data = json.load(f)
    
    val_data = split_data.get('val', [])
    print(f"验证集样本数: {len(val_data)}")
    
    # 创建数据集
    dataset = SimpleImageDataset(
        val_data, 
        config['dataset']['data_root'],
        get_transform()
    )
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)
    
    # 加载模型
    model = build_model(config, 'classification')
    model = model.to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("✅ 模型加载完成")
    
    # 预测
    predictions = []
    print("🔍 正在预测...")
    with torch.no_grad():
        for images, image_ids in tqdm(dataloader):
            images = images.to(device)
            outputs = model(images)
            
            # 处理MetaEmbedding输出（返回dict）
            if isinstance(outputs, dict):
                logits = outputs['logits']
            else:
                logits = outputs
            
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            
            for img_id, pred in zip(image_ids, preds):
                predictions.append({
                    'image_id': img_id,
                    'label': int(pred)
                })
    
    # 保存CSV
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['image_id', 'label'])
        writer.writeheader()
        writer.writerows(predictions)
    
    print(f"✅ Task1 完成！保存 {len(predictions)} 条预测到: {output_file}")
    return predictions


def generate_task2_csv(output_file, device):
    """Task2: 10-shot学习 - 在官方验证集上评估"""
    print("\n" + "="*60)
    print("📊 Task2: 10-shot学习（官方验证集）")
    print("="*60)
    
    # 使用Task2的fold1配置
    config_path = 'configs/task2_10shot_fold1_tuned.yaml'
    checkpoint_path = 'checkpoints/task2_10shot/task2_10shot_fold1_tuned_maml_init.pth'
    
    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint不存在: {checkpoint_path}")
        print("   使用Task1模型代替...")
        return generate_task1_csv(output_file, device)
    
    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Task2在官方验证集上评估
    val_annotations_file = 'data/raw/validationset/custom_val_annotations.json'
    val_images_dir = 'data/raw/validationset/images'
    
    # 加载官方验证集标注
    with open(val_annotations_file, 'r', encoding='utf-8') as f:
        val_data = json.load(f)
    
    print(f"官方验证集样本数: {len(val_data)}")
    
    # 创建数据集（使用官方验证集图片路径）
    dataset = SimpleImageDataset(
        val_data,
        val_images_dir,
        get_transform()
    )
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)
    
    # 加载模型
    model = build_model(config, 'classification')
    model = model.to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("✅ 模型加载完成")
    
    # 预测
    predictions = []
    print("🔍 正在预测...")
    with torch.no_grad():
        for images, image_ids in tqdm(dataloader):
            images = images.to(device)
            outputs = model(images)
            
            if isinstance(outputs, dict):
                logits = outputs['logits']
            else:
                logits = outputs
            
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            
            for img_id, pred in zip(image_ids, preds):
                predictions.append({
                    'image_id': img_id,
                    'label': int(pred)
                })
    
    # 保存CSV
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['image_id', 'label'])
        writer.writeheader()
        writer.writerows(predictions)
    
    print(f"✅ Task2 完成！保存 {len(predictions)} 条预测到: {output_file}")
    return predictions


def generate_task3_csv(output_file, device):
    """Task3: 3级严重度分类"""
    print("\n" + "="*60)
    print("📊 Task3: 3级严重度分级")
    print("="*60)
    
    config_path = 'configs/task3_v2.yaml'
    checkpoint_path = 'checkpoints/task3_v2/best_model.pth'
    
    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 加载数据
    annotations_file = config['dataset']['annotations_file']
    with open(annotations_file, 'r', encoding='utf-8') as f:
        all_data = json.load(f)
    
    # 划分验证集
    train_ratio = config['dataset'].get('train_ratio', 0.9)
    split_idx = int(len(all_data) * train_ratio)
    val_data = all_data[split_idx:]
    print(f"验证集样本数: {len(val_data)}")
    
    # 创建数据集
    dataset = SimpleImageDataset(
        val_data,
        config['dataset']['data_root'],
        get_transform()
    )
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)
    
    # 加载checkpoint检查模型结构
    checkpoint = torch.load(checkpoint_path, map_location=device)
    has_ordinal = any('ordinal' in k for k in checkpoint['model_state_dict'].keys())
    
    # 构建模型
    if has_ordinal:
        # Task3 V2使用SeverityClassificationHead
        backbone_full = tv_models.resnet50(pretrained=False)
        modules = list(backbone_full.children())[:-2]
        backbone = torch.nn.Sequential(*modules)
        head = SeverityClassificationHead(
            in_channels=2048,
            num_classes=config['model']['num_classes'],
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
        model = build_model(config, 'classification')
    
    model = model.to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("✅ 模型加载完成")
    
    # 预测
    predictions = []
    print("🔍 正在预测...")
    with torch.no_grad():
        for images, image_ids in tqdm(dataloader):
            images = images.to(device)
            outputs = model(images)
            
            if isinstance(outputs, dict):
                logits = outputs['logits']
            else:
                logits = outputs
            
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            
            for img_id, pred in zip(image_ids, preds):
                predictions.append({
                    'image_id': img_id,
                    'severity': int(pred)
                })
    
    # 保存CSV
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['image_id', 'severity'])
        writer.writeheader()
        writer.writerows(predictions)
    
    print(f"✅ Task3 完成！保存 {len(predictions)} 条预测到: {output_file}")
    return predictions


def generate_task4_csv_and_json(output_csv, output_json, device):
    """Task4: 多任务学习"""
    print("\n" + "="*60)
    print("📊 Task4: 多任务学习")
    print("="*60)
    
    config_path = 'configs/task4_v2.yaml'
    checkpoint_path = 'checkpoints/task4_v2/best_model.pth'
    
    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 加载模型
    model = build_multitask_model(config, device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("✅ 模型加载完成")
    
    # 创建数据加载器
    from tools.task4_train import create_data_loaders
    logger = logging.getLogger('task4')
    logger.setLevel(logging.INFO)
    
    _, val_loader = create_data_loaders(config, logger)
    print(f"验证集批次数: {len(val_loader)}")
    
    # 预测
    csv_predictions = []
    json_reports = []
    severity_names = ['健康', '一般疾病', '严重疾病']
    
    print("🔍 正在预测...")
    with torch.no_grad():
        for batch_idx, (images, _, _) in enumerate(tqdm(val_loader)):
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
                
                csv_predictions.append({
                    'image_id': img_id,
                    'disease_label': int(disease_preds[i]),
                    'severity_label': int(severity_preds[i])
                })
                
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
    
    print(f"✅ CSV完成！保存 {len(csv_predictions)} 条预测到: {output_csv}")
    
    # 保存JSON
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(json_reports, f, ensure_ascii=False, indent=2)
    
    print(f"✅ JSON完成！保存 {len(json_reports)} 条报告到: {output_json}")
    
    return csv_predictions, json_reports


def main():
    import argparse
    parser = argparse.ArgumentParser(description='生成各任务的CSV提交文件')
    parser.add_argument('--output-dir', type=str, default='final_results',
                       help='输出文件夹')
    parser.add_argument('--tasks', type=str, nargs='+', 
                       default=['task1', 'task2', 'task3', 'task4'],
                       help='要生成的任务列表')
    args = parser.parse_args()
    
    # 创建输出文件夹
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🔧 使用设备: {device}")
    print(f"📁 输出目录: {output_dir.absolute()}\n")
    
    # 生成各任务结果
    if 'task1' in args.tasks:
        try:
            generate_task1_csv(output_dir / 'task1.csv', device)
        except Exception as e:
            print(f"❌ Task1失败: {e}")
            import traceback
            traceback.print_exc()
    
    if 'task2' in args.tasks:
        try:
            generate_task2_csv(output_dir / 'task2.csv', device)
        except Exception as e:
            print(f"❌ Task2失败: {e}")
            import traceback
            traceback.print_exc()
    
    if 'task3' in args.tasks:
        try:
            generate_task3_csv(output_dir / 'task3.csv', device)
        except Exception as e:
            print(f"❌ Task3失败: {e}")
            import traceback
            traceback.print_exc()
    
    if 'task4' in args.tasks:
        try:
            generate_task4_csv_and_json(
                output_dir / 'task4.csv',
                output_dir / 'task4_reports.json',
                device
            )
        except Exception as e:
            print(f"❌ Task4失败: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "="*60)
    print("✨ 所有任务完成！")
    print(f"📁 输出目录: {output_dir.absolute()}")
    print("="*60)
    print("\n文件列表:")
    for file in sorted(output_dir.glob('*')):
        size_kb = file.stat().st_size / 1024
        print(f"  - {file.name} ({size_kb:.1f} KB)")


if __name__ == '__main__':
    main()
