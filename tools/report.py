"""
Automatic report generation for competition submission
"""
import argparse
import json
import yaml
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
import os
from datetime import datetime
from jinja2 import Template


class ReportGenerator:
    """Generate comprehensive reports for all tasks"""
    
    def __init__(self, config_dir, results_dir, output_dir):
        self.config_dir = Path(config_dir)
        self.results_dir = Path(results_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Create subdirectories
        self.figures_dir = self.output_dir / 'figures'
        self.figures_dir.mkdir(exist_ok=True)
        
    def load_configs(self):
        """Load all task configurations"""
        configs = {}
        for task_file in ['task1.yaml', 'task2.yaml', 'task3.yaml', 'task4.yaml']:
            config_path = self.config_dir / task_file
            if config_path.exists():
                with open(config_path, 'r') as f:
                    configs[task_file.split('.')[0]] = yaml.safe_load(f)
        return configs
    
    def load_results(self):
        """Load evaluation results for all tasks"""
        results = {}
        task_mapping = {
            'task1': 'classification',
            'task2': 'segmentation', 
            'task3': 'disease',
            'task4': 'few_shot'
        }
        
        for task, task_type in task_mapping.items():
            result_path = self.results_dir / task / 'evaluation_metrics.json'
            if result_path.exists():
                with open(result_path, 'r') as f:
                    results[task] = json.load(f)
                    results[task]['task_type'] = task_type
        
        return results
    
    def generate_performance_plots(self, results):
        """Generate performance visualization plots"""
        # Task performance comparison
        tasks = list(results.keys())
        accuracies = []
        
        for task in tasks:
            if 'accuracy' in results[task]:
                accuracies.append(results[task]['accuracy'])
            elif 'mean_accuracy' in results[task]:
                accuracies.append(results[task]['mean_accuracy'])
            elif 'pixel_accuracy' in results[task]:
                accuracies.append(results[task]['pixel_accuracy'])
            else:
                accuracies.append(0)
        
        # Performance comparison bar plot
        plt.figure(figsize=(10, 6))
        bars = plt.bar(tasks, accuracies, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
        plt.title('Performance Comparison Across Tasks', fontsize=16, fontweight='bold')
        plt.ylabel('Accuracy', fontsize=12)
        plt.xlabel('Tasks', fontsize=12)
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.ylim(0, 1.1)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.figures_dir / 'task_performance_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Individual task detailed plots
        self.generate_task_specific_plots(results)
        
        return str(self.figures_dir / 'task_performance_comparison.png')
    
    def generate_task_specific_plots(self, results):
        """Generate task-specific detailed plots"""
        
        # Task 1: Classification metrics
        if 'task1' in results and 'classification_report' in results['task1']:
            report = results['task1']['classification_report']
            if isinstance(report, dict):
                self.plot_classification_metrics(report, 'task1')
        
        # Task 2: Segmentation IoU plot
        if 'task2' in results:
            self.plot_segmentation_metrics(results['task2'])
        
        # Task 3: Disease detection confusion matrix
        if 'task3' in results and 'confusion_matrix' in results['task3']:
            self.plot_confusion_matrix(results['task3']['confusion_matrix'], 'task3')
        
        # Task 4: Few-shot learning confidence intervals
        if 'task4' in results:
            self.plot_few_shot_results(results['task4'])
    
    def plot_classification_metrics(self, report, task_name):
        """Plot classification metrics (precision, recall, f1)"""
        # Extract per-class metrics
        classes = [k for k in report.keys() if k not in ['accuracy', 'macro avg', 'weighted avg']]
        
        if not classes:
            return
        
        precision = [report[c]['precision'] for c in classes]
        recall = [report[c]['recall'] for c in classes]
        f1_score = [report[c]['f1-score'] for c in classes]
        
        x = np.arange(len(classes))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(x - width, precision, width, label='Precision', alpha=0.8)
        ax.bar(x, recall, width, label='Recall', alpha=0.8)
        ax.bar(x + width, f1_score, width, label='F1-Score', alpha=0.8)
        
        ax.set_xlabel('Classes')
        ax.set_ylabel('Score')
        ax.set_title(f'{task_name.upper()} - Per-Class Performance Metrics')
        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=45)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.figures_dir / f'{task_name}_classification_metrics.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_segmentation_metrics(self, results):
        """Plot segmentation metrics"""
        metrics = ['mean_iou', 'mean_dice', 'pixel_accuracy']
        values = [results.get(metric, 0) for metric in metrics]
        
        plt.figure(figsize=(8, 6))
        bars = plt.bar(metrics, values, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        plt.title('Task 2 - Segmentation Metrics', fontweight='bold')
        plt.ylabel('Score')
        
        for bar, val in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.ylim(0, 1.1)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.figures_dir / 'task2_segmentation_metrics.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_confusion_matrix(self, cm_data, task_name):
        """Plot confusion matrix"""
        cm = np.array(cm_data)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'{task_name.upper()} - Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(self.figures_dir / f'{task_name}_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_few_shot_results(self, results):
        """Plot few-shot learning results with confidence intervals"""
        if 'accuracies' in results:
            accuracies = results['accuracies']
            
            plt.figure(figsize=(10, 6))
            plt.plot(accuracies, alpha=0.7, color='#45B7D1')
            plt.axhline(y=results['mean_accuracy'], color='red', linestyle='--', 
                       label=f'Mean: {results["mean_accuracy"]:.3f}')
            
            # Confidence interval
            ci = results.get('confidence_interval', 0)
            plt.fill_between(range(len(accuracies)), 
                           results['mean_accuracy'] - ci,
                           results['mean_accuracy'] + ci,
                           alpha=0.3, color='red', label=f'95% CI: ±{ci:.3f}')
            
            plt.title('Task 4 - Few-shot Learning Episode Performance')
            plt.xlabel('Episode')
            plt.ylabel('Accuracy')
            plt.legend()
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(self.figures_dir / 'task4_few_shot_performance.png', dpi=300, bbox_inches='tight')
            plt.close()
    
    def generate_summary_table(self, results):
        """Generate summary table of all results"""
        summary_data = []
        
        for task, data in results.items():
            task_info = {
                'Task': task.replace('task', 'Task '),
                'Type': data['task_type'].title(),
                'Primary Metric': '',
                'Score': 0,
                'Additional Info': ''
            }
            
            if data['task_type'] == 'classification':
                task_info['Primary Metric'] = 'Accuracy'
                task_info['Score'] = f"{data.get('accuracy', 0):.3f}"
                if 'classification_report' in data:
                    macro_f1 = data['classification_report'].get('macro avg', {}).get('f1-score', 0)
                    task_info['Additional Info'] = f"Macro F1: {macro_f1:.3f}"
            
            elif data['task_type'] == 'segmentation':
                task_info['Primary Metric'] = 'Mean IoU'
                task_info['Score'] = f"{data.get('mean_iou', 0):.3f}"
                task_info['Additional Info'] = f"Pixel Acc: {data.get('pixel_accuracy', 0):.3f}"
            
            elif data['task_type'] == 'disease':
                task_info['Primary Metric'] = 'Accuracy'
                task_info['Score'] = f"{data.get('accuracy', 0):.3f}"
                task_info['Additional Info'] = f"F1: {data.get('f1_score', 0):.3f}"
            
            elif data['task_type'] == 'few_shot':
                task_info['Primary Metric'] = 'Mean Accuracy'
                task_info['Score'] = f"{data.get('mean_accuracy', 0):.3f}"
                ci = data.get('confidence_interval', 0)
                task_info['Additional Info'] = f"95% CI: ±{ci:.3f}"
            
            summary_data.append(task_info)
        
        return pd.DataFrame(summary_data)
    
    def generate_html_report(self, configs, results, summary_df):
        """Generate comprehensive HTML report"""
        
        # HTML template
        html_template = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CropLeaf Competition Report</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; line-height: 1.6; }
        .header { text-align: center; border-bottom: 3px solid #4ECDC4; padding-bottom: 20px; }
        .section { margin: 30px 0; }
        .task-section { border: 1px solid #ddd; padding: 20px; margin: 20px 0; border-radius: 8px; }
        table { width: 100%; border-collapse: collapse; margin: 20px 0; }
        th, td { padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }
        th { background-color: #f2f2f2; font-weight: bold; }
        .metric-highlight { background-color: #e8f6f3; font-weight: bold; }
        .figure { text-align: center; margin: 20px 0; }
        .figure img { max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 4px; }
        .config-section { background-color: #f9f9f9; padding: 15px; border-radius: 4px; margin: 10px 0; }
        .timestamp { color: #666; font-style: italic; }
    </style>
</head>
<body>
    <div class="header">
        <h1>CropLeaf Competition Report</h1>
        <p class="timestamp">Generated on {{ timestamp }}</p>
    </div>

    <div class="section">
        <h2>Executive Summary</h2>
        <p>This report presents the comprehensive evaluation results for all four tasks in the CropLeaf competition:</p>
        <ul>
            <li><strong>Task 1:</strong> Crop Classification</li>
            <li><strong>Task 2:</strong> Leaf Segmentation</li>
            <li><strong>Task 3:</strong> Disease Detection</li>
            <li><strong>Task 4:</strong> Few-shot Learning</li>
        </ul>
        
        <div class="figure">
            <img src="figures/task_performance_comparison.png" alt="Performance Comparison">
            <p><em>Figure 1: Performance comparison across all tasks</em></p>
        </div>
    </div>

    <div class="section">
        <h2>Results Summary</h2>
        {{ summary_table }}
    </div>

    {% for task, config in configs.items() %}
    <div class="task-section">
        <h2>{{ task.replace('task', 'Task ').upper() }} - {{ task_types[task] }}</h2>
        
        <h3>Configuration</h3>
        <div class="config-section">
            <p><strong>Model:</strong> {{ config.model.backbone }}</p>
            <p><strong>Learning Rate:</strong> {{ config.training.learning_rate }}</p>
            <p><strong>Batch Size:</strong> {{ config.training.batch_size }}</p>
            <p><strong>Epochs:</strong> {{ config.training.epochs }}</p>
        </div>
        
        {% if task in results %}
        <h3>Results</h3>
        {% set result = results[task] %}
        {% if result.task_type == 'classification' %}
            <p class="metric-highlight">Accuracy: {{ "%.3f"|format(result.accuracy) }}</p>
            {% if 'figures/' + task + '_classification_metrics.png' %}
            <div class="figure">
                <img src="figures/{{ task }}_classification_metrics.png" alt="{{ task }} metrics">
                <p><em>Per-class performance metrics</em></p>
            </div>
            {% endif %}
        {% elif result.task_type == 'segmentation' %}
            <p class="metric-highlight">Mean IoU: {{ "%.3f"|format(result.mean_iou) }}</p>
            <p>Pixel Accuracy: {{ "%.3f"|format(result.pixel_accuracy) }}</p>
            <p>Mean Dice: {{ "%.3f"|format(result.mean_dice) }}</p>
            <div class="figure">
                <img src="figures/task2_segmentation_metrics.png" alt="Segmentation metrics">
                <p><em>Segmentation performance metrics</em></p>
            </div>
        {% elif result.task_type == 'disease' %}
            <p class="metric-highlight">Accuracy: {{ "%.3f"|format(result.accuracy) }}</p>
            <p>F1-Score: {{ "%.3f"|format(result.f1_score) }}</p>
        {% elif result.task_type == 'few_shot' %}
            <p class="metric-highlight">Mean Accuracy: {{ "%.3f"|format(result.mean_accuracy) }}</p>
            <p>Confidence Interval: ±{{ "%.3f"|format(result.confidence_interval) }}</p>
            <div class="figure">
                <img src="figures/task4_few_shot_performance.png" alt="Few-shot performance">
                <p><em>Few-shot learning episode performance</em></p>
            </div>
        {% endif %}
        {% endif %}
    </div>
    {% endfor %}

    <div class="section">
        <h2>Technical Approach</h2>
        <h3>Architecture</h3>
        <p>All tasks utilize a MobileViT backbone for efficient feature extraction, with task-specific heads:</p>
        <ul>
            <li><strong>Classification Head:</strong> Global average pooling + fully connected layer</li>
            <li><strong>Segmentation Head:</strong> Decoder with upsampling for pixel-wise predictions</li>
            <li><strong>Disease Detection Head:</strong> Attention mechanism + dual pooling for localization</li>
        </ul>
        
        <h3>Meta-Learning</h3>
        <p>Task 4 implements MAML (Model-Agnostic Meta-Learning) for few-shot learning with:</p>
        <ul>
            <li>Inner loop adaptation on support sets</li>
            <li>Outer loop optimization on query sets</li>
            <li>Gradient-based meta-learning</li>
        </ul>
        
        <h3>Data Augmentation</h3>
        <p>Comprehensive augmentation strategies including rotation, cropping, color jittering, and task-specific techniques.</p>
    </div>

    <div class="section">
        <h2>Conclusion</h2>
        <p>The CropLeaf system demonstrates strong performance across all four tasks, leveraging modern deep learning techniques 
        and careful engineering. The MobileViT architecture provides an excellent balance between accuracy and efficiency, 
        while the task-specific designs address the unique challenges of each problem domain.</p>
        
        <p><strong>Key Achievements:</strong></p>
        <ul>
            {% for _, row in summary_df.iterrows() %}
            <li>{{ row['Task'] }}: {{ row['Score'] }} {{ row['Primary Metric'].lower() }}</li>
            {% endfor %}
        </ul>
    </div>
</body>
</html>
        """
        
        # Prepare template variables
        task_types = {
            'task1': 'Crop Classification',
            'task2': 'Leaf Segmentation', 
            'task3': 'Disease Detection',
            'task4': 'Few-shot Learning'
        }
        
        template = Template(html_template)
        html_content = template.render(
            configs=configs,
            results=results,
            summary_table=summary_df.to_html(classes='table', escape=False, index=False),
            summary_df=summary_df,
            task_types=task_types,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
        
        # Save HTML report
        report_path = self.output_dir / 'competition_report.html'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        return str(report_path)
    
    def generate_report(self):
        """Main method to generate complete report"""
        print("Loading configurations...")
        configs = self.load_configs()
        
        print("Loading results...")
        results = self.load_results()
        
        if not results:
            print("No evaluation results found!")
            return
        
        print("Generating performance plots...")
        self.generate_performance_plots(results)
        
        print("Creating summary table...")
        summary_df = self.generate_summary_table(results)
        
        print("Generating HTML report...")
        report_path = self.generate_html_report(configs, results, summary_df)
        
        print(f"Report generation complete!")
        print(f"HTML Report: {report_path}")
        print(f"Figures: {self.figures_dir}")
        
        return report_path


def main():
    parser = argparse.ArgumentParser(description='Generate competition report')
    parser.add_argument('--config_dir', type=str, default='./configs',
                       help='Directory containing config files')
    parser.add_argument('--results_dir', type=str, default='./evaluation_results',
                       help='Directory containing evaluation results')
    parser.add_argument('--output_dir', type=str, default='./report_output',
                       help='Output directory for report')
    args = parser.parse_args()
    
    # Generate report
    generator = ReportGenerator(args.config_dir, args.results_dir, args.output_dir)
    generator.generate_report()


if __name__ == '__main__':
    main()
