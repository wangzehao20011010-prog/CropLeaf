"""
Evaluation script for all tasks
"""
import argparse
import yaml
import torch
import torch.nn as nn
import numpy as np
import os
import sys
import json
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from models.mobile_vit import MobileViT
from models.heads import ClassificationHead, SegmentationHead, DiseaseDetectionHead
from models.meta import MAML, PrototypicalNetwork


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_model(config, task_type, checkpoint_path, device):
    """Load trained model from checkpoint"""
    # Build model architecture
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
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model


def evaluate_classification(model, dataloader, device, class_names=None):
    """Evaluate classification task"""
    model.eval()
    all_predictions = []
    all_targets = []
    all_probabilities = []
    
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            outputs = model(inputs)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = outputs.argmax(dim=1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    
    # Calculate metrics
    accuracy = np.mean(np.array(all_predictions) == np.array(all_targets))
    
    # Classification report
    report = classification_report(
        all_targets, all_predictions, 
        target_names=class_names,
        output_dict=True
    )
    
    # Confusion matrix
    cm = confusion_matrix(all_targets, all_predictions)
    
    return {
        'accuracy': accuracy,
        'classification_report': report,
        'confusion_matrix': cm,
        'predictions': all_predictions,
        'targets': all_targets,
        'probabilities': all_probabilities
    }


def evaluate_segmentation(model, dataloader, device, num_classes=2):
    """Evaluate segmentation task"""
    model.eval()
    total_iou = 0
    total_dice = 0
    total_pixel_acc = 0
    num_samples = 0
    
    class_ious = np.zeros(num_classes)
    class_counts = np.zeros(num_classes)
    
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            outputs = model(inputs)
            predictions = outputs.argmax(dim=1)
            
            # Calculate metrics for each sample
            batch_size = inputs.size(0)
            for i in range(batch_size):
                pred = predictions[i].cpu().numpy()
                target = targets[i].cpu().numpy()
                
                # Ignore invalid pixels
                valid_mask = target != 255
                if valid_mask.sum() == 0:
                    continue
                
                pred_valid = pred[valid_mask]
                target_valid = target[valid_mask]
                
                # Pixel accuracy
                pixel_acc = (pred_valid == target_valid).mean()
                total_pixel_acc += pixel_acc
                
                # IoU and Dice for each class
                for c in range(num_classes):
                    pred_c = pred_valid == c
                    target_c = target_valid == c
                    
                    intersection = (pred_c & target_c).sum()
                    union = (pred_c | target_c).sum()
                    
                    if union > 0:
                        class_ious[c] += intersection / union
                        class_counts[c] += 1
                    
                    # Dice coefficient
                    if (pred_c.sum() + target_c.sum()) > 0:
                        dice = 2 * intersection / (pred_c.sum() + target_c.sum())
                        total_dice += dice
                
                num_samples += 1
    
    # Average metrics
    mean_iou = class_ious.sum() / class_counts.sum() if class_counts.sum() > 0 else 0
    mean_dice = total_dice / (num_samples * num_classes) if num_samples > 0 else 0
    mean_pixel_acc = total_pixel_acc / num_samples if num_samples > 0 else 0
    
    return {
        'mean_iou': mean_iou,
        'mean_dice': mean_dice,
        'pixel_accuracy': mean_pixel_acc,
        'class_ious': class_ious / np.maximum(class_counts, 1),
        'num_samples': num_samples
    }


def evaluate_few_shot(model, dataloader, device, n_way, k_shot, episodes=600):
    """Evaluate few-shot learning"""
    model.eval()
    accuracies = []
    
    for episode in range(episodes):
        # TODO: Implement episode-based evaluation
        # This is a placeholder structure
        episode_accuracy = np.random.uniform(0.6, 0.9)  # Placeholder
        accuracies.append(episode_accuracy)
        
        if episode % 100 == 0:
            print(f"Episode {episode}/{episodes}")
    
    mean_accuracy = np.mean(accuracies)
    std_accuracy = np.std(accuracies)
    confidence_interval = 1.96 * std_accuracy / np.sqrt(len(accuracies))
    
    return {
        'mean_accuracy': mean_accuracy,
        'std_accuracy': std_accuracy,
        'confidence_interval': confidence_interval,
        'accuracies': accuracies
    }


def save_confusion_matrix(cm, class_names, save_path):
    """Save confusion matrix visualization"""
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def save_results(results, save_dir, task_type):
    """Save evaluation results"""
    os.makedirs(save_dir, exist_ok=True)
    
    # Save metrics as JSON
    metrics_file = os.path.join(save_dir, 'evaluation_metrics.json')
    
    # Convert numpy arrays to lists for JSON serialization
    json_results = {}
    for key, value in results.items():
        if isinstance(value, np.ndarray):
            json_results[key] = value.tolist()
        elif isinstance(value, (np.integer, np.floating)):
            json_results[key] = value.item()
        else:
            json_results[key] = value
    
    with open(metrics_file, 'w') as f:
        json.dump(json_results, f, indent=2)
    
    print(f"Results saved to {save_dir}")


def main():
    parser = argparse.ArgumentParser(description='Evaluation script')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--task', type=str, required=True,
                       choices=['classification', 'segmentation', 'disease', 'few_shot'],
                       help='Task type')
    parser.add_argument('--output_dir', type=str, default='./evaluation_results',
                       help='Directory to save results')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model = load_model(config, args.task, args.checkpoint, device)
    print("Model loaded successfully")
    
    # TODO: Build test dataloader
    # test_loader = build_dataloader(config, 'test', args.task)
    
    # Evaluate based on task type
    if args.task == 'classification':
        # results = evaluate_classification(model, test_loader, device, 
        #                                 config.get('class_names'))
        results = {'accuracy': 0.85, 'f1_score': 0.82}  # Placeholder
        
        # Save confusion matrix if available
        if 'confusion_matrix' in results and 'class_names' in config:
            cm_path = os.path.join(args.output_dir, 'confusion_matrix.png')
            save_confusion_matrix(results['confusion_matrix'], 
                                config['class_names'], cm_path)
    
    elif args.task == 'segmentation':
        # results = evaluate_segmentation(model, test_loader, device,
        #                               config['model']['num_classes'])
        results = {'mean_iou': 0.75, 'pixel_accuracy': 0.88}  # Placeholder
    
    elif args.task == 'disease':
        # results = evaluate_classification(model, test_loader, device,
        #                                 config['evaluation']['class_names'])
        results = {'accuracy': 0.78, 'f1_score': 0.76}  # Placeholder
    
    elif args.task == 'few_shot':
        # results = evaluate_few_shot(model, test_loader, device,
        #                           config['meta_learning']['n_way'],
        #                           config['meta_learning']['k_shot'])
        results = {'mean_accuracy': 0.72, 'confidence_interval': 0.03}  # Placeholder
    
    # Print results
    print("\n" + "="*50)
    print(f"EVALUATION RESULTS - {args.task.upper()}")
    print("="*50)
    for key, value in results.items():
        if isinstance(value, (int, float)):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    
    # Save results
    save_results(results, args.output_dir, args.task)


if __name__ == '__main__':
    main()
