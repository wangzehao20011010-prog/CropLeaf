"""
Grad-CAM++ 可解释性分析 - 按技术方案实现
1. Grad-CAM++ 热力图生成
2. 病斑面积计算
3. 置信度分析
4. 与严重度的线性回归分析
"""
import torch
import torch.nn.functional as F
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import json
import argparse
from pathlib import Path
from PIL import Image
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from models.mobile_vit import MobileViT
from models.heads import *


class GradCAMPlusPlus:
    """Grad-CAM++ 实现 - 改进的可解释性分析"""
    
    def __init__(self, model, target_layer_name='layer4'):
        self.model = model
        self.target_layer_name = target_layer_name
        self.gradients = None
        self.activations = None
        self.alpha = None  # Grad-CAM++ 的权重
        
        # 注册钩子
        self.register_hooks()
        
    def register_hooks(self):
        """注册前向和反向传播钩子"""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        # 查找目标层
        target_module = None
        for name, module in self.model.named_modules():
            if name == self.target_layer_name:
                target_module = module
                break
                
        if target_module is None:
            available_layers = [name for name, _ in self.model.named_modules()]
            raise ValueError(f"目标层 '{self.target_layer_name}' 未找到。可用层: {available_layers}")
        
        # 注册钩子
        target_module.register_forward_hook(forward_hook)
        target_module.register_full_backward_hook(backward_hook)
    
    def generate_cam(self, input_tensor, class_idx=None):
        """生成 Grad-CAM++ 热力图"""
        self.model.eval()
        
        # 前向传播
        output = self.model(input_tensor)
        
        # 如果是多任务模型，提取分类输出
        if isinstance(output, dict):
            if 'classification' in output:
                logits = output['classification']['logits']
            elif 'logits' in output:
                logits = output['logits']
            else:
                logits = list(output.values())[0]
        else:
            logits = output
            
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()
        
        # 反向传播
        self.model.zero_grad()
        score = logits[0, class_idx]
        score.backward(retain_graph=True)
        
        # 计算 Grad-CAM++ 权重
        gradients = self.gradients[0]  # [C, H, W]
        activations = self.activations[0]  # [C, H, W]
        
        # Grad-CAM++ 公式
        alpha_num = gradients.pow(2)
        alpha_denom = 2.0 * gradients.pow(2) + \
                      (activations * gradients.pow(3)).sum(dim=[1, 2], keepdim=True)
        alpha_denom = torch.where(alpha_denom != 0.0, alpha_denom, torch.ones_like(alpha_denom))
        alpha = alpha_num / alpha_denom
        
        # 权重计算
        weights = (alpha * F.relu(gradients)).sum(dim=[1, 2])
        
        # 生成热力图
        cam = (weights.view(-1, 1, 1) * activations).sum(dim=0)
        cam = F.relu(cam)
        
        # 归一化到 [0, 1]
        if cam.max() > 0:
            cam = cam / cam.max()
        
        return cam.cpu().numpy(), class_idx, logits[0, class_idx].item()
    
    def resize_cam(self, cam, input_size):
        """调整热力图尺寸到输入图像大小"""
        cam_resized = cv2.resize(cam, input_size)
        return cam_resized
    
    def apply_colormap(self, cam, colormap=cv2.COLORMAP_JET):
        """应用颜色映射"""
        cam_uint8 = np.uint8(255 * cam)
        cam_colored = cv2.applyColorMap(cam_uint8, colormap)
        return cam_colored
    
    def overlay_on_image(self, image, cam, alpha=0.5):
        """将热力图叠加到原图上"""
        # 确保图像是 RGB 格式
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = image
        else:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
        # 应用颜色映射
        cam_colored = self.apply_colormap(cam)
        cam_rgb = cv2.cvtColor(cam_colored, cv2.COLOR_BGR2RGB)
        
        # 叠加
        overlay = (1 - alpha) * image_rgb + alpha * cam_rgb
        return overlay.astype(np.uint8)


def calculate_lesion_area(cam, threshold=0.5):
    """计算病斑面积占比"""
    # 二值化热力图
    binary_mask = (cam > threshold).astype(np.uint8)
    
    # 计算面积占比
    total_pixels = cam.shape[0] * cam.shape[1]
    lesion_pixels = np.sum(binary_mask)
    area_ratio = lesion_pixels / total_pixels
    
    return area_ratio, binary_mask


def severity_area_regression_analysis(cam_results, severity_labels, output_dir):
    """病斑面积与严重度的线性回归分析"""
    print("进行病斑面积与严重度的回归分析...")
    
    areas = []
    severities = []
    
    for result in cam_results:
        if 'area_ratio' in result and 'severity' in result:
            areas.append(result['area_ratio'])
            severities.append(result['severity'])
    
    if len(areas) < 10:
        print(f"警告: 样本数量不足 ({len(areas)}), 跳过回归分析")
        return None
    
    # 转换为numpy数组
    X = np.array(areas).reshape(-1, 1)
    y = np.array(severities)
    
    # 线性回归
    regressor = LinearRegression()
    regressor.fit(X, y)
    
    # 预测和评估
    y_pred = regressor.predict(X)
    r2 = r2_score(y, y_pred)
    
    # 保存回归结果
    regression_result = {
        'r2_score': float(r2),
        'coefficient': float(regressor.coef_[0]),
        'intercept': float(regressor.intercept_),
        'n_samples': len(areas),
        'target_r2': 0.75  # 目标 R² ≥ 0.75
    }
    
    # 绘制回归图
    plt.figure(figsize=(10, 6))
    plt.scatter(areas, severities, alpha=0.6, label='数据点')
    plt.plot(areas, y_pred, 'r-', label=f'线性回归 (R²={r2:.3f})')
    plt.xlabel('病斑面积占比')
    plt.ylabel('严重度级别')
    plt.title(f'病斑面积与严重度回归分析 (R²={r2:.3f})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig(os.path.join(output_dir, 'severity_area_regression.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 保存回归结果
    with open(os.path.join(output_dir, 'regression_analysis.json'), 'w', encoding='utf-8') as f:
        json.dump(regression_result, f, ensure_ascii=False, indent=2)
    
    print(f"回归分析完成: R² = {r2:.3f} {'✓' if r2 >= 0.75 else '✗'}")
    return regression_result


def generate_interpretation_report(image_path, model, cam_analyzer, output_dir, 
                                   confidence_threshold=0.85):
    """生成可解释性报告"""
    # 加载和预处理图像
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"无法加载图像: {image_path}")
    
    # 调整图像尺寸
    image_resized = cv2.resize(image, (512, 512))
    
    # 转换为张量
    image_tensor = torch.from_numpy(image_resized).permute(2, 0, 1).float() / 255.0
    image_tensor = image_tensor.unsqueeze(0)  # 添加批次维度
    
    # 生成热力图
    cam, predicted_class, confidence = cam_analyzer.generate_cam(image_tensor)
    
    # 调整热力图尺寸
    cam_resized = cam_analyzer.resize_cam(cam, (512, 512))
    
    # 计算病斑面积
    area_ratio, binary_mask = calculate_lesion_area(cam_resized, threshold=0.5)
    
    # 生成叠加图像
    overlay_image = cam_analyzer.overlay_on_image(image_resized, cam_resized)
    
    # 保存结果
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    
    # 原图
    cv2.imwrite(os.path.join(output_dir, f'{base_name}_original.jpg'), image_resized)
    
    # 热力图
    cam_colored = cam_analyzer.apply_colormap(cam_resized)
    cv2.imwrite(os.path.join(output_dir, f'{base_name}_heatmap.jpg'), cam_colored)
    
    # 叠加图
    overlay_rgb = cv2.cvtColor(overlay_image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(output_dir, f'{base_name}_overlay.jpg'), overlay_rgb)
    
    # 二值化mask
    binary_colored = binary_mask * 255
    cv2.imwrite(os.path.join(output_dir, f'{base_name}_mask.jpg'), binary_colored)
    
    # 生成报告数据
    report_data = {
        'image_path': image_path,
        'predicted_class': int(predicted_class),
        'confidence': float(confidence),
        'area_ratio': float(area_ratio),
        'heatmap_path': f'{base_name}_heatmap.jpg',
        'overlay_path': f'{base_name}_overlay.jpg',
        'mask_path': f'{base_name}_mask.jpg',
        'confident_prediction': confidence >= confidence_threshold
    }
    
    # 根据置信度生成建议
    if confidence >= confidence_threshold:
        if area_ratio < 0.1:
            suggestion = "叶片基本健康，建议继续观察"
        elif area_ratio < 0.3:
            suggestion = "发现轻微病害，建议定期巡查"
        elif area_ratio < 0.6:
            suggestion = "病害较为严重，建议及时用药治疗"
        else:
            suggestion = "病害非常严重，建议立即用药并隔离"
    else:
        suggestion = "模型预测不确定，建议人工复查"
    
    report_data['suggestion'] = suggestion
    
    return report_data


def batch_analysis(image_dir, model_path, output_dir, target_layer='layer4'):
    """批量分析图像"""
    print(f"开始批量分析: {image_dir}")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载模型
    print("加载模型...")
    model = torch.load(model_path, map_location='cpu')
    model.eval()
    
    # 初始化 Grad-CAM++
    cam_analyzer = GradCAMPlusPlus(model, target_layer)
    
    # 收集图像文件
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    image_files = []
    
    for root, dirs, files in os.walk(image_dir):
        for file in files:
            if Path(file).suffix.lower() in image_extensions:
                image_files.append(os.path.join(root, file))
    
    print(f"找到 {len(image_files)} 个图像文件")
    
    # 批量处理
    all_results = []
    
    for i, image_path in enumerate(image_files):
        try:
            print(f"处理 {i+1}/{len(image_files)}: {os.path.basename(image_path)}")
            
            result = generate_interpretation_report(
                image_path, model, cam_analyzer, output_dir
            )
            
            all_results.append(result)
            
        except Exception as e:
            print(f"处理图像 {image_path} 时出错: {e}")
            continue
    
    # 保存批量结果
    with open(os.path.join(output_dir, 'batch_results.json'), 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    
    # 进行回归分析（如果有严重度标签）
    severity_area_regression_analysis(all_results, [], output_dir)
    
    print(f"批量分析完成，结果保存在: {output_dir}")
    return all_results


def main():
    parser = argparse.ArgumentParser(description="Grad-CAM++ 可解释性分析")
    parser.add_argument('--model', required=True, help='模型文件路径')
    parser.add_argument('--image', help='单张图像路径')
    parser.add_argument('--image_dir', help='图像目录（批量处理）')
    parser.add_argument('--output_dir', required=True, help='输出目录')
    parser.add_argument('--target_layer', default='layer4', help='目标层名称')
    parser.add_argument('--confidence_threshold', default=0.85, type=float, 
                        help='置信度阈值 (默认: 0.85)')
    
    args = parser.parse_args()
    
    if not args.image and not args.image_dir:
        raise ValueError("必须指定 --image 或 --image_dir")
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.image:
        # 单张图像分析
        print(f"分析单张图像: {args.image}")
        
        # 加载模型
        model = torch.load(args.model, map_location='cpu')
        model.eval()
        
        # 初始化分析器
        cam_analyzer = GradCAMPlusPlus(model, args.target_layer)
        
        # 生成报告
        result = generate_interpretation_report(
            args.image, model, cam_analyzer, args.output_dir, args.confidence_threshold
        )
        
        print("分析完成:")
        print(f"- 预测类别: {result['predicted_class']}")
        print(f"- 置信度: {result['confidence']:.3f}")
        print(f"- 病斑面积占比: {result['area_ratio']:.3f}")
        print(f"- 建议: {result['suggestion']}")
        
    elif args.image_dir:
        # 批量分析
        results = batch_analysis(args.image_dir, args.model, args.output_dir, args.target_layer)
        
        # 统计信息
        confident_predictions = sum(1 for r in results if r['confident_prediction'])
        avg_confidence = np.mean([r['confidence'] for r in results])
        avg_area_ratio = np.mean([r['area_ratio'] for r in results])
        
        print(f"\n批量分析统计:")
        print(f"- 总图像数: {len(results)}")
        print(f"- 高置信度预测: {confident_predictions} ({confident_predictions/len(results)*100:.1f}%)")
        print(f"- 平均置信度: {avg_confidence:.3f}")
        print(f"- 平均病斑面积占比: {avg_area_ratio:.3f}")


if __name__ == "__main__":
    main()
