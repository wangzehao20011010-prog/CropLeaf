"""
Task4: 多任务模型评估与协同效应分析
对比Task1和Task3的单任务基线
"""
import argparse
import yaml
import torch
import torch.nn as nn
import os
import sys
import json
import logging
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

sys.path.append(str(Path(__file__).parent.parent))

from models.multitask import build_multitask_model
from tools.task4_train import MultiTaskDataset, create_data_loaders


@torch.no_grad()
def evaluate_multitask_model(model, data_loader, device):
    """评估多任务模型"""
    model.eval()
    
    disease_preds, disease_labels = [], []
    severity_preds, severity_labels = [], []
    disease_confidences = []
    severity_confidences = []
    
    print("🔍 评估多任务模型...")
    for images, disease_label, severity_label in tqdm(data_loader):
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
        
        disease_preds.extend(disease_pred.cpu().numpy())
        disease_labels.extend(disease_label.numpy())
        disease_confidences.extend(disease_conf.cpu().numpy())
        
        severity_preds.extend(severity_pred.cpu().numpy())
        severity_labels.extend(severity_label.numpy())
        severity_confidences.extend(severity_conf.cpu().numpy())
    
    # 计算指标
    results = {
        'disease': {
            'accuracy': accuracy_score(disease_labels, disease_preds),
            'macro_f1': f1_score(disease_labels, disease_preds, average='macro'),
            'predictions': disease_preds,
            'labels': disease_labels,
            'confidences': disease_confidences
        },
        'severity': {
            'accuracy': accuracy_score(severity_labels, severity_preds),
            'macro_f1': f1_score(severity_labels, severity_preds, average='macro'),
            'predictions': severity_preds,
            'labels': severity_labels,
            'confidences': severity_confidences
        }
    }
    
    # 联合分数
    results['joint_score'] = 0.5 * results['disease']['macro_f1'] + 0.5 * results['severity']['macro_f1']
    
    return results


def analyze_synergy(mtl_results, task1_baseline, task3_baseline, output_dir):
    """
    分析多任务学习的协同效应
    
    Args:
        mtl_results: 多任务模型结果
        task1_baseline: Task1单任务基线性能
        task3_baseline: Task3单任务基线性能
        output_dir: 输出目录
    """
    print("\n" + "="*60)
    print("📊 协同效应分析")
    print("="*60)
    
    # Task1对比
    task1_mtl_acc = mtl_results['disease']['accuracy']
    task1_mtl_f1 = mtl_results['disease']['macro_f1']
    task1_acc_change = (task1_mtl_acc - task1_baseline['accuracy']) / task1_baseline['accuracy']
    task1_f1_change = (task1_mtl_f1 - task1_baseline['f1']) / task1_baseline['f1']
    
    print(f"\n【Task1: 61类疾病分类】")
    print(f"  单任务基线:")
    print(f"    Accuracy: {task1_baseline['accuracy']:.4f}")
    print(f"    Macro F1: {task1_baseline['f1']:.4f}")
    print(f"  多任务学习:")
    print(f"    Accuracy: {task1_mtl_acc:.4f}")
    print(f"    Macro F1: {task1_mtl_f1:.4f}")
    print(f"  性能变化:")
    print(f"    Accuracy: {(task1_mtl_acc - task1_baseline['accuracy']):+.4f} ({task1_acc_change*100:+.2f}%)")
    print(f"    Macro F1: {(task1_mtl_f1 - task1_baseline['f1']):+.4f} ({task1_f1_change*100:+.2f}%)")
    
    if task1_f1_change > 0.10:
        print(f"    ✅ Task1性能大幅提升 (>{task1_f1_change*100:.1f}%)")
    elif task1_f1_change > 0:
        print(f"    ✅ Task1性能提升")
    elif task1_f1_change > -0.01:
        print(f"    ✅ Task1性能基本保持 (变化<1%)")
    else:
        print(f"    ⚠️  Task1性能下降超过1%")
    
    # Task3对比
    task3_mtl_acc = mtl_results['severity']['accuracy']
    task3_mtl_f1 = mtl_results['severity']['macro_f1']
    task3_improvement = (task3_mtl_f1 - task3_baseline['f1']) / task3_baseline['f1']
    
    task3_acc_change = (task3_mtl_acc - task3_baseline['accuracy']) / task3_baseline['accuracy']
    
    print(f"\n【Task3: 3级严重度分级】")
    print(f"  单任务基线:")
    print(f"    Accuracy: {task3_baseline['accuracy']:.4f}")
    print(f"    Macro F1: {task3_baseline['f1']:.4f}")
    print(f"  多任务学习:")
    print(f"    Accuracy: {task3_mtl_acc:.4f}")
    print(f"    Macro F1: {task3_mtl_f1:.4f}")
    print(f"  性能变化:")
    print(f"    Accuracy: {(task3_mtl_acc - task3_baseline['accuracy']):+.4f} ({task3_acc_change*100:+.2f}%)")
    print(f"    Macro F1: {(task3_mtl_f1 - task3_baseline['f1']):+.4f} ({task3_improvement*100:+.2f}%)")
    
    if task3_improvement > 0.01:
        print(f"    ✅ Task3性能提升>1%")
    elif task3_improvement > 0:
        print(f"    ⚠️  Task3性能略有提升")
    else:
        print(f"    ❌ Task3性能未提升")
    
    # 总结
    print(f"\n【协同效应总结】")
    print(f"  联合分数: {mtl_results['joint_score']:.4f}")
    
    synergy_effective = (task1_f1_change > 0 or abs(task1_f1_change) < 0.01) and task3_improvement > 0
    if task1_f1_change > 0.10 and task3_improvement > 0:
        print(f"  ✅ 多任务学习效果显著！Task1大幅提升({task1_f1_change*100:.1f}%)，Task3也得到提升({task3_improvement*100:.1f}%)")
    elif synergy_effective:
        print(f"  ✅ 多任务学习有效！Task1和Task3性能均有提升或保持")
    else:
        print(f"  ⚠️  协同效应需要进一步优化")
    
    print("="*60)
    
    # 保存分析结果
    analysis = {
        'task1': {
            'baseline': task1_baseline,
            'multitask': {
                'accuracy': float(task1_mtl_acc),
                'macro_f1': float(task1_mtl_f1)
            },
            'acc_change': float(task1_acc_change),
            'f1_change': float(task1_f1_change)
        },
        'task3': {
            'baseline': task3_baseline,
            'multitask': {
                'accuracy': float(task3_mtl_acc),
                'macro_f1': float(task3_mtl_f1)
            },
            'improvement': float(task3_improvement)
        },
        'joint_score': float(mtl_results['joint_score']),
        'synergy_effective': synergy_effective
    }
    
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'synergy_analysis.json'), 'w') as f:
        json.dump(analysis, f, indent=2)
    
    print(f"\n💾 分析结果已保存到: {output_dir}/synergy_analysis.json")
    
    return analysis


def plot_performance_comparison(analysis, output_dir):
    """绘制性能对比图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Task1对比
    ax1 = axes[0]
    categories = ['Accuracy', 'Macro F1']
    baseline = [analysis['task1']['baseline']['accuracy'], 
                analysis['task1']['baseline']['f1']]
    multitask = [analysis['task1']['multitask']['accuracy'],
                 analysis['task1']['multitask']['macro_f1']]
    
    x = np.arange(len(categories))
    width = 0.35
    
    ax1.bar(x - width/2, baseline, width, label='Single Task', alpha=0.8, color='#FF7F0E')
    ax1.bar(x + width/2, multitask, width, label='Multi-Task', alpha=0.8, color='#1F77B4')
    ax1.set_ylabel('Score')
    ax1.set_title('Task1: Disease Classification (61 classes)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories)
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim([0.5, 0.95])  # 修正y轴范围以显示Task1的实际值(0.6-0.8)
    
    # Task3对比
    ax2 = axes[1]
    baseline = [analysis['task3']['baseline']['accuracy'],
                analysis['task3']['baseline']['f1']]
    multitask = [analysis['task3']['multitask']['accuracy'],
                 analysis['task3']['multitask']['macro_f1']]
    
    ax2.bar(x - width/2, baseline, width, label='Single Task', alpha=0.8, color='#FF7F0E')
    ax2.bar(x + width/2, multitask, width, label='Multi-Task', alpha=0.8, color='#1F77B4')
    ax2.set_ylabel('Score')
    ax2.set_title('Task3: Severity Grading (3 levels)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories)
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    ax2.set_ylim([0.8, 0.92])  # 调整y轴范围以更好显示Task3的值
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'performance_comparison.png'), dpi=300, bbox_inches='tight')
    print(f"✅ 性能对比图已保存: {output_dir}/performance_comparison.png")


def main():
    parser = argparse.ArgumentParser(description='Task4 Evaluation & Synergy Analysis')
    parser.add_argument('--checkpoint', type=str, required=True, 
                       help='Multi-task model checkpoint')
    parser.add_argument('--config', type=str, default='configs/task4_v2.yaml')
    parser.add_argument('--output-dir', type=str, default='evaluation_results/task4_v2')
    args = parser.parse_args()
    
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # 加载配置
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 设备: {device}")
    
    # 加载多任务模型
    print(f"📦 加载多任务模型: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # 构建模型
    model = build_multitask_model(config, device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 创建数据加载器（使用验证集）
    _, val_loader = create_data_loaders(config, logging.getLogger(__name__))
    
    # 评估多任务模型
    mtl_results = evaluate_multitask_model(model, val_loader, device)
    
    # 打印多任务结果
    print("\n" + "="*60)
    print("📊 多任务模型评估结果")
    print("="*60)
    print(f"\nDisease Classification (61类):")
    print(f"  Accuracy: {mtl_results['disease']['accuracy']:.4f}")
    print(f"  Macro F1: {mtl_results['disease']['macro_f1']:.4f}")
    print(f"\nSeverity Grading (3级):")
    print(f"  Accuracy: {mtl_results['severity']['accuracy']:.4f}")
    print(f"  Macro F1: {mtl_results['severity']['macro_f1']:.4f}")
    print(f"\nJoint Score: {mtl_results['joint_score']:.4f}")
    print("="*60)
    
    # 获取单任务基线（从配置文件）
    task1_baseline = config['evaluation']['baseline']
    task3_baseline = {
        'accuracy': config['evaluation']['baseline']['task3_accuracy'],
        'f1': config['evaluation']['baseline']['task3_f1']
    }
    
    # 分析协同效应
    analysis = analyze_synergy(mtl_results, 
                              {'accuracy': task1_baseline['task1_accuracy'], 
                               'f1': task1_baseline['task1_f1']},
                              task3_baseline,
                              args.output_dir)
    
    # 绘制对比图
    plot_performance_comparison(analysis, args.output_dir)
    
    print("\n✨ 评估完成！")


if __name__ == '__main__':
    main()
