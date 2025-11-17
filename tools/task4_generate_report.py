"""
Task4: 生成可解释的诊断报告
包括疾病类型、严重程度、置信度、建议等
"""
import argparse
import yaml
import torch
import os
import sys
from pathlib import Path
from PIL import Image
import json
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent))

from models.multitask import build_multitask_model
from tools.dataset import create_transforms


# 疾病ID到名称的映射（简化版，实际应该从配置文件加载）
DISEASE_NAMES = {
    0: "Apple Scab (苹果黑星病)",
    1: "Apple Black Rot (苹果黑腐病)",
    2: "Apple Cedar Rust (苹果锈病)",
    3: "Apple Healthy (苹果健康)",
    # ... 其他疾病（完整的需要61个）
    24: "Tomato Bacterial Spot (番茄细菌性斑点病)",
    25: "Tomato Early Blight (番茄早疫病)",
    26: "Tomato Late Blight (番茄晚疫病)",
    27: "Tomato Leaf Mold (番茄叶霉病)",
    33: "Tomato Healthy (番茄健康)",
}

# 严重度名称
SEVERITY_NAMES = {
    0: "健康 (Healthy)",
    1: "一般疾病 (Moderate Disease)",
    2: "严重疾病 (Severe Disease)"
}

# 作物名称
CROP_NAMES = {
    'apple': '苹果',
    'cherry': '樱桃',
    'corn': '玉米',
    'grape': '葡萄',
    'orange': '柑桔',
    'peach': '桃',
    'pepper': '辣椒',
    'potato': '马铃薯',
    'strawberry': '草莓',
    'tomato': '番茄'
}

# 建议模板
SUGGESTIONS = {
    0: "叶片健康，继续保持良好的田间管理。建议定期监测，做好预防工作。",
    1: "发现一般病害，建议进行常规防治措施。可使用适当的杀菌剂或农药，并加强通风和排水。",
    2: "检测到严重病害，建议立即采取紧急防治措施！应尽快使用针对性强的药剂治疗，并考虑隔离病株以防扩散。"
}


def load_disease_mapping():
    """加载疾病映射（从severity_mapping中提取）"""
    mapping_file = 'data/disease_severity_mapping.json'
    if os.path.exists(mapping_file):
        with open(mapping_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        disease_map = {}
        for class_id, info in data['mapping'].items():
            disease_map[int(class_id)] = {
                'name': info['disease'],
                'crop': info['crop'],
                'chinese_name': f"{CROP_NAMES.get(info['crop'], info['crop'])} - {info['disease']}"
            }
        return disease_map
    else:
        # 使用默认映射
        return {i: {'name': DISEASE_NAMES.get(i, f'Disease_{i}'), 
                    'crop': 'unknown',
                    'chinese_name': DISEASE_NAMES.get(i, f'疾病{i}')} 
                for i in range(61)}


@torch.no_grad()
def predict_single_image(model, image_path, transform, device):
    """
    对单张图像进行预测
    
    Returns:
        dict: {
            'disease_class': int,
            'disease_confidence': float,
            'severity_level': int,
            'severity_confidence': float
        }
    """
    # 加载图像
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # 预测
    model.eval()
    outputs = model(input_tensor)
    
    # Disease预测
    disease_logits = outputs['disease_logits']
    disease_probs = torch.softmax(disease_logits, dim=1)
    disease_class = torch.argmax(disease_logits, dim=1).item()
    disease_confidence = torch.max(disease_probs, dim=1)[0].item()
    
    # Severity预测
    severity_logits = outputs['severity_logits']
    severity_probs = torch.softmax(severity_logits, dim=1)
    severity_level = torch.argmax(severity_logits, dim=1).item()
    severity_confidence = torch.max(severity_probs, dim=1)[0].item()
    
    return {
        'disease_class': disease_class,
        'disease_confidence': disease_confidence,
        'disease_probs': disease_probs.cpu().numpy()[0],
        'severity_level': severity_level,
        'severity_confidence': severity_confidence,
        'severity_probs': severity_probs.cpu().numpy()[0]
    }


def generate_report(prediction, disease_map, output_format='text'):
    """
    生成诊断报告
    
    Args:
        prediction: 预测结果
        disease_map: 疾病映射
        output_format: 'text' 或 'json'
    """
    disease_class = prediction['disease_class']
    disease_conf = prediction['disease_confidence']
    severity_level = prediction['severity_level']
    severity_conf = prediction['severity_confidence']
    
    # 获取疾病信息
    disease_info = disease_map.get(disease_class, {
        'name': f'Disease_{disease_class}',
        'crop': 'unknown',
        'chinese_name': f'疾病{disease_class}'
    })
    
    crop = disease_info['crop']
    disease_name = disease_info['chinese_name']
    severity_name = SEVERITY_NAMES[severity_level]
    suggestion = SUGGESTIONS[severity_level]
    
    if output_format == 'json':
        report = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'crop': crop,
            'crop_chinese': CROP_NAMES.get(crop, crop),
            'disease': {
                'class_id': disease_class,
                'name': disease_name,
                'confidence': f"{disease_conf*100:.1f}%"
            },
            'severity': {
                'level': severity_level,
                'name': severity_name,
                'confidence': f"{severity_conf*100:.1f}%"
            },
            'suggestion': suggestion
        }
        return json.dumps(report, indent=2, ensure_ascii=False)
    
    else:  # text格式
        report = f"""
{'='*60}
              农作物病害诊断报告
{'='*60}

诊断时间:     {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
作物类型:     {CROP_NAMES.get(crop, crop)}

【疾病识别】
疾病名称:     {disease_name}
疾病ID:       {disease_class}
置信度:       {disease_conf*100:.1f}%

【严重程度】
严重等级:     {severity_name}
等级ID:       {severity_level}
置信度:       {severity_conf*100:.1f}%

【诊断建议】
{suggestion}

{'='*60}
"""
        return report


def main():
    parser = argparse.ArgumentParser(description='Generate Diagnostic Report for Single Image')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Multi-task model checkpoint')
    parser.add_argument('--image', type=str, required=True,
                       help='Input image path')
    parser.add_argument('--config', type=str, default='configs/task4_v2.yaml')
    parser.add_argument('--output', type=str, default=None,
                       help='Output report path (optional)')
    parser.add_argument('--format', type=str, default='text', choices=['text', 'json'],
                       help='Report format')
    parser.add_argument('--min-confidence', type=float, default=0.7,
                       help='Minimum confidence to generate report')
    args = parser.parse_args()
    
    # 检查图像是否存在
    if not os.path.exists(args.image):
        print(f"❌ 图像不存在: {args.image}")
        return
    
    # 加载配置
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 设备: {device}")
    
    # 加载模型
    print(f"📦 加载模型: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = build_multitask_model(config, device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 创建transform
    transform = create_transforms(is_training=False, image_size=512)
    
    # 预测
    print(f"🔍 分析图像: {args.image}")
    prediction = predict_single_image(model, args.image, transform, device)
    
    # 检查置信度
    min_conf = min(prediction['disease_confidence'], prediction['severity_confidence'])
    if min_conf < args.min_confidence:
        print(f"\n⚠️  警告: 预测置信度较低 ({min_conf*100:.1f}%)")
        print(f"   建议置信度阈值: {args.min_confidence*100:.0f}%")
        print(f"   报告仅供参考，建议人工复核。\n")
    
    # 加载疾病映射
    disease_map = load_disease_mapping()
    
    # 生成报告
    report = generate_report(prediction, disease_map, args.format)
    
    # 输出报告
    print(report)
    
    # 保存报告
    if args.output:
        os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\n💾 报告已保存到: {args.output}")
    
    print("\n✨ 诊断完成！")


if __name__ == '__main__':
    main()
