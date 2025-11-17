"""
统一生成四个任务的提交文件
Task1 → task1.csv (image_id, label)
Task2 → task2.csv (image_id, label)
Task3 → task3.csv (image_id, severity)
Task4 → task4.csv + report.json (多任务输出)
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
from PIL import Image
import numpy as np
from tqdm import tqdm
from datetime import datetime
import csv

sys.path.append(str(Path(__file__).parent.parent))

from models.multitask import build_multitask_model
from models.heads import SeverityClassificationHead
from tools.dataset import create_transforms
from tools.train import build_model, load_config


class ValidationDataset(torch.utils.data.Dataset):
    """验证集数据集"""
    def __init__(self, image_ids, data_root, transform=None):
        self.image_ids = image_ids
        self.data_root = Path(data_root)
        self.transform = transform
    
    def __len__(self):
        return len(self.image_ids)
    
    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_path = self.data_root / img_id
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"⚠️  加载图像失败 {img_path}: {e}")
            image = Image.new('RGB', (512, 512), (0, 0, 0))
        
        if self.transform:
            image = self.transform(image)
        
        return image, img_id


def load_validation_annotations(val_json_path):
    """加载验证集标注"""
    with open(val_json_path, 'r', encoding='utf-8') as f:
        annotations = json.load(f)
    
    image_ids = [ann['image_id'] for ann in annotations]
    return image_ids, annotations


def load_task1_model(checkpoint_path, device):
    """加载Task1模型（61类疾病分类）"""
    print("📦 加载Task1模型...")
    config_path = 'configs/task1.yaml'
    
    # 加载配置
    config = load_config(config_path)
    
    # 构建模型
    model = build_model(config, task_type='classification')
    model.to(device)
    
    # 加载checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    return model


def load_task2_models(checkpoint_dir, device):
    """加载Task2模型（10-shot few-shot learning，三个fold）"""
    print("📦 加载Task2模型（三折）...")
    models = []
    configs = [
        'configs/task2_10shot_fold1_tuned.yaml',
        'configs/task2_10shot_fold2_tuned.yaml',
        'configs/task2_10shot_fold3_tuned.yaml'
    ]
    
    for i, config_path in enumerate(configs, 1):
        if not os.path.exists(config_path):
            print(f"⚠️  配置文件不存在: {config_path}")
            continue
        
        config = load_config(config_path)
        model = build_model(config, task_type='classification')
        model.to(device)
        
        # 加载checkpoint
        ckpt_path = os.path.join(checkpoint_dir, f'task2_10shot_fold{i}_tuned_maml_init.pth')
        if not os.path.exists(ckpt_path):
            print(f"⚠️  Checkpoint不存在: {ckpt_path}")
            continue
        
        checkpoint = torch.load(ckpt_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model.eval()
        models.append(model)
        print(f"   Fold {i} 模型已加载")
    
    return models


def load_task3_model(checkpoint_path, config_path, device):
    """加载Task3模型（3级严重度分类）"""
    print("📦 加载Task3模型...")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 构建backbone
    backbone_name = config['model'].get('backbone', 'resnet50')
    if backbone_name == 'resnet50':
        backbone_full = tv_models.resnet50(pretrained=False)
        backbone = nn.Sequential(*list(backbone_full.children())[:-2])
        in_channels = 2048
    else:
        raise NotImplementedError(f"Backbone {backbone_name} not implemented")
    
    # 构建head
    head = SeverityClassificationHead(
        in_channels=in_channels,
        num_classes=3,
        dropout=0.1,
        use_ordinal=config['model']['ordinal_regression']['enable']
    )
    
    # 创建模型
    class SeverityModel(nn.Module):
        def __init__(self, backbone, head):
            super().__init__()
            self.backbone = backbone
            self.head = head
        
        def forward(self, x):
            features = self.backbone(x)
            return self.head(features)
    
    model = SeverityModel(backbone, head)
    
    # 加载checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    return model


def load_task4_model(checkpoint_path, config_path, device):
    """加载Task4模型（多任务学习）"""
    print("📦 加载Task4模型...")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 构建模型
    model = build_multitask_model(config, device)
    
    # 加载checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model


@torch.no_grad()
def generate_task1_predictions(model, dataloader, device):
    """生成Task1预测（61类疾病分类）"""
    print("\n🔍 Task1: 生成61类疾病分类预测...")
    
    predictions = []
    image_ids = []
    
    for images, img_ids in tqdm(dataloader):
        images = images.to(device)
        
        outputs = model(images)
        if isinstance(outputs, dict) and 'logits' in outputs:
            logits = outputs['logits']
        else:
            logits = outputs
        
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        
        predictions.extend(preds)
        image_ids.extend(img_ids)
    
    return image_ids, predictions


@torch.no_grad()
def generate_task2_predictions(models, dataloader, device):
    """生成Task2预测（10-shot分类，集成预测）"""
    print("\n🔍 Task2: 生成10-shot分类预测（三折集成）...")
    
    all_probs = []
    image_ids = []
    
    # 对每个fold模型进行预测
    for fold_idx, model in enumerate(models, 1):
        print(f"   Fold {fold_idx} 预测中...")
        fold_probs = []
        fold_img_ids = []
        
        for images, img_ids in tqdm(dataloader, desc=f"Fold {fold_idx}"):
            images = images.to(device)
            
            outputs = model(images)
            if isinstance(outputs, dict) and 'logits' in outputs:
                logits = outputs['logits']
            else:
                logits = outputs
            
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            fold_probs.append(probs)
            
            if fold_idx == 1:
                fold_img_ids.extend(img_ids)
        
        fold_probs = np.concatenate(fold_probs, axis=0)
        all_probs.append(fold_probs)
        
        if fold_idx == 1:
            image_ids = fold_img_ids
    
    # 集成预测（平均概率）
    if len(all_probs) > 0:
        prob_stack = np.stack(all_probs, axis=0)  # [F, N, C]
        mean_probs = prob_stack.mean(axis=0)  # [N, C]
        predictions = np.argmax(mean_probs, axis=1)
    else:
        predictions = np.zeros(len(image_ids), dtype=int)
    
    return image_ids, predictions


@torch.no_grad()
def generate_task3_predictions(model, dataloader, device):
    """生成Task3预测（3级严重度分类）"""
    print("\n🔍 Task3: 生成3级严重度分类预测...")
    
    predictions = []
    image_ids = []
    
    for images, img_ids in tqdm(dataloader):
        images = images.to(device)
        
        outputs = model(images)
        logits = outputs['logits']
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        
        predictions.extend(preds)
        image_ids.extend(img_ids)
    
    return image_ids, predictions


@torch.no_grad()
def generate_task4_predictions(model, dataloader, device):
    """生成Task4预测（多任务输出）"""
    print("\n🔍 Task4: 生成多任务预测...")
    
    disease_predictions = []
    severity_predictions = []
    disease_confidences = []
    severity_confidences = []
    image_ids = []
    
    for images, img_ids in tqdm(dataloader):
        images = images.to(device)
        
        outputs = model(images)
        
        # Disease预测
        disease_logits = outputs['disease_logits']
        disease_probs = torch.softmax(disease_logits, dim=1)
        disease_pred = torch.argmax(disease_logits, dim=1)
        disease_conf = torch.max(disease_probs, dim=1)[0]
        
        # Severity预测
        severity_logits = outputs['severity_logits']
        severity_probs = torch.softmax(severity_logits, dim=1)
        severity_pred = torch.argmax(severity_logits, dim=1)
        severity_conf = torch.max(severity_probs, dim=1)[0]
        
        disease_predictions.extend(disease_pred.cpu().numpy())
        severity_predictions.extend(severity_pred.cpu().numpy())
        disease_confidences.extend(disease_conf.cpu().numpy())
        severity_confidences.extend(severity_conf.cpu().numpy())
        image_ids.extend(img_ids)
    
    return {
        'image_ids': image_ids,
        'disease_predictions': disease_predictions,
        'severity_predictions': severity_predictions,
        'disease_confidences': disease_confidences,
        'severity_confidences': severity_confidences
    }


def save_csv(image_ids, predictions, output_path, columns=['image_id', 'label']):
    """保存CSV文件"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for img_id, pred in zip(image_ids, predictions):
            writer.writerow([img_id, pred])
    
    print(f"✅ 已保存: {output_path}")


def generate_task4_report(task4_results, output_path):
    """生成Task4的JSON报告"""
    # 加载疾病映射
    mapping_file = 'data/disease_severity_mapping.json'
    with open(mapping_file, 'r', encoding='utf-8') as f:
        disease_mapping = json.load(f)
    
    severity_names = {
        0: "健康 (Healthy)",
        1: "一般疾病 (Moderate Disease)",
        2: "严重疾病 (Severe Disease)"
    }
    
    crop_names = {
        'apple': '苹果', 'cherry': '樱桃', 'corn': '玉米',
        'grape': '葡萄', 'orange': '柑桔', 'peach': '桃',
        'pepper': '辣椒', 'potato': '马铃薯',
        'strawberry': '草莓', 'tomato': '番茄'
    }
    
    reports = []
    
    for i, img_id in enumerate(task4_results['image_ids']):
        disease_class = int(task4_results['disease_predictions'][i])
        severity_level = int(task4_results['severity_predictions'][i])
        disease_conf = float(task4_results['disease_confidences'][i])
        severity_conf = float(task4_results['severity_confidences'][i])
        
        # 获取疾病信息
        disease_info = disease_mapping['mapping'].get(str(disease_class), {
            'crop': 'unknown',
            'disease': f'disease_{disease_class}'
        })
        
        crop = disease_info['crop']
        disease_name = disease_info['disease']
        
        report = {
            'image_id': img_id,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'crop': crop,
            'crop_chinese': crop_names.get(crop, crop),
            'disease': {
                'class_id': disease_class,
                'name': disease_name,
                'confidence': f"{disease_conf*100:.1f}%"
            },
            'severity': {
                'level': severity_level,
                'name': severity_names[severity_level],
                'confidence': f"{severity_conf*100:.1f}%"
            }
        }
        
        reports.append(report)
    
    # 保存报告
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(reports, f, indent=2, ensure_ascii=False)
    
    print(f"✅ 已保存: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='生成所有任务的提交文件')
    parser.add_argument('--val-json', type=str, 
                       default='data/raw/validationset/AgriculturalDisease_validation_annotations.json',
                       help='验证集标注JSON')
    parser.add_argument('--data-root', type=str, default='data/cleaned',
                       help='验证集图像根目录')
    parser.add_argument('--task1-checkpoint', type=str, 
                       default='checkpoints/task1/best_model.pth',
                       help='Task1模型checkpoint')
    parser.add_argument('--task2-checkpoint-dir', type=str,
                       default='checkpoints/task2_10shot',
                       help='Task2模型checkpoint目录')
    parser.add_argument('--task3-checkpoint', type=str,
                       default='checkpoints/task3_v2/best_model.pth',
                       help='Task3模型checkpoint')
    parser.add_argument('--task3-config', type=str,
                       default='configs/task3_v2.yaml',
                       help='Task3配置文件')
    parser.add_argument('--task4-checkpoint', type=str,
                       default='checkpoints/task4_v2/best_model.pth',
                       help='Task4模型checkpoint')
    parser.add_argument('--task4-config', type=str,
                       default='configs/task4_v2.yaml',
                       help='Task4配置文件')
    parser.add_argument('--output-dir', type=str, 
                       default='submissions',
                       help='输出目录')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--image-size', type=int, default=512,
                       help='图像大小')
    
    args = parser.parse_args()
    
    # 创建输出目录（带时间戳）
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = Path(args.output_dir) / f'submission_{timestamp}'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📁 输出目录: {output_dir}")
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 设备: {device}")
    
    # 加载验证集
    print("\n📂 加载验证集标注...")
    image_ids, annotations = load_validation_annotations(args.val_json)
    print(f"   验证集样本数: {len(image_ids)}")
    
    # 创建数据集和dataloader
    transform = create_transforms(is_training=False, image_size=args.image_size)
    dataset = ValidationDataset(image_ids, args.data_root, transform)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Task1: 61类疾病分类
    if os.path.exists(args.task1_checkpoint):
        try:
            model_task1 = load_task1_model(args.task1_checkpoint, device)
            img_ids_t1, preds_t1 = generate_task1_predictions(model_task1, dataloader, device)
            save_csv(img_ids_t1, preds_t1, output_dir / 'task1.csv', ['image_id', 'label'])
            del model_task1
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"❌ Task1生成失败: {e}")
    else:
        print(f"⚠️  Task1 checkpoint不存在: {args.task1_checkpoint}")
    
    # Task2: 10-shot分类
    if os.path.exists(args.task2_checkpoint_dir):
        try:
            models_task2 = load_task2_models(args.task2_checkpoint_dir, device)
            if len(models_task2) > 0:
                img_ids_t2, preds_t2 = generate_task2_predictions(models_task2, dataloader, device)
                save_csv(img_ids_t2, preds_t2, output_dir / 'task2.csv', ['image_id', 'label'])
                del models_task2
                torch.cuda.empty_cache()
            else:
                print("⚠️  没有可用的Task2模型")
        except Exception as e:
            print(f"❌ Task2生成失败: {e}")
    else:
        print(f"⚠️  Task2 checkpoint目录不存在: {args.task2_checkpoint_dir}")
    
    # Task3: 3级严重度分类
    if os.path.exists(args.task3_checkpoint):
        try:
            model_task3 = load_task3_model(args.task3_checkpoint, args.task3_config, device)
            img_ids_t3, preds_t3 = generate_task3_predictions(model_task3, dataloader, device)
            save_csv(img_ids_t3, preds_t3, output_dir / 'task3.csv', ['image_id', 'severity'])
            del model_task3
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"❌ Task3生成失败: {e}")
    else:
        print(f"⚠️  Task3 checkpoint不存在: {args.task3_checkpoint}")
    
    # Task4: 多任务学习
    if os.path.exists(args.task4_checkpoint):
        try:
            model_task4 = load_task4_model(args.task4_checkpoint, args.task4_config, device)
            results_t4 = generate_task4_predictions(model_task4, dataloader, device)
            
            # 保存task4.csv（包含disease和severity）
            task4_data = []
            for i in range(len(results_t4['image_ids'])):
                task4_data.append([
                    results_t4['image_ids'][i],
                    results_t4['disease_predictions'][i],
                    results_t4['severity_predictions'][i]
                ])
            
            with open(output_dir / 'task4.csv', 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['image_id', 'disease_label', 'severity_label'])
                writer.writerows(task4_data)
            print(f"✅ 已保存: {output_dir / 'task4.csv'}")
            
            # 生成report.json
            generate_task4_report(results_t4, output_dir / 'report.json')
            
            del model_task4
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"❌ Task4生成失败: {e}")
    else:
        print(f"⚠️  Task4 checkpoint不存在: {args.task4_checkpoint}")
    
    print(f"\n✨ 所有提交文件已生成在: {output_dir}")
    print(f"   - task1.csv: 61类疾病分类")
    print(f"   - task2.csv: 10-shot few-shot分类")
    print(f"   - task3.csv: 3级严重度分类")
    print(f"   - task4.csv + report.json: 多任务输出")


if __name__ == '__main__':
    main()
