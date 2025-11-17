"""
Task3: Grad-CAM visualization for severity classification
为4级严重度分类模型生成Grad-CAM热力图
"""
import argparse
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
import os
import sys
import json
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from models.heads import SeverityClassificationHead
from torchvision import transforms


class GradCAM:
    """Grad-CAM implementation"""
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_image, target_class=None):
        """Generate CAM for input image"""
        # Forward pass
        outputs = self.model(input_image)
        logits = outputs['logits']
        
        if target_class is None:
            target_class = torch.argmax(logits, dim=1)
        
        # Backward pass
        self.model.zero_grad()
        class_loss = logits[0, target_class]
        class_loss.backward()
        
        # Compute CAM
        gradients = self.gradients[0]  # [C, H, W]
        activations = self.activations[0]  # [C, H, W]
        
        # Global average pooling of gradients
        weights = torch.mean(gradients, dim=(1, 2))  # [C]
        
        # Weighted combination
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # ReLU
        cam = F.relu(cam)
        
        # Normalize to [0, 1]
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        
        return cam.cpu().numpy()


def build_model(config, checkpoint_path, device):
    """Build model"""
    backbone_name = config['model'].get('backbone', 'resnet50')
    if backbone_name == 'resnet50':
        backbone_full = tv_models.resnet50(pretrained=False)
        backbone = nn.Sequential(*list(backbone_full.children())[:-2])
        in_channels = 2048
    else:
        raise NotImplementedError(f"Backbone {backbone_name} not implemented")
    
    head = SeverityClassificationHead(
        in_channels=in_channels,
        num_classes=4,
        dropout=0.1,
        use_ordinal=config['model']['ordinal_regression']['enable']
    )
    
    class SeverityModel(nn.Module):
        def __init__(self, backbone, head):
            super().__init__()
            self.backbone = backbone
            self.head = head
        
        def forward(self, x):
            features = self.backbone(x)
            return self.head(features)
    
    model = SeverityModel(backbone, head)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    return model


def overlay_heatmap(image, heatmap, alpha=0.5, colormap=cv2.COLORMAP_JET):
    """Overlay heatmap on image"""
    # Resize heatmap to match image size
    heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    
    # Apply colormap
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), colormap)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Overlay
    overlay = (alpha * heatmap_colored + (1 - alpha) * image).astype(np.uint8)
    
    return overlay, heatmap_colored


def process_single_image(model, image_path, output_dir, device, class_names):
    """Process single image and generate Grad-CAM"""
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    image_np = np.array(image)
    
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    input_tensor = transform(image).unsqueeze(0).to(device)
    input_tensor.requires_grad = True
    
    # Get target layer (last conv layer of backbone)
    target_layer = model.backbone[-1]  # ResNet50 layer4
    
    # Create Grad-CAM
    gradcam = GradCAM(model, target_layer)
    
    # Generate CAM
    cam = gradcam.generate_cam(input_tensor)
    
    # Get prediction
    with torch.no_grad():
        outputs = model(input_tensor)
        logits = outputs['logits']
        probs = torch.softmax(logits, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_class].item()
    
    # Resize image for overlay
    image_resized = cv2.resize(image_np, (512, 512))
    
    # Create overlay
    overlay, heatmap_colored = overlay_heatmap(image_resized, cam, alpha=0.5)
    
    # Save results
    image_name = os.path.splitext(os.path.basename(image_path))[0]
    
    # Save overlay
    overlay_path = os.path.join(output_dir, f'{image_name}_overlay.jpg')
    Image.fromarray(overlay).save(overlay_path)
    
    # Save heatmap
    heatmap_path = os.path.join(output_dir, f'{image_name}_heatmap.jpg')
    Image.fromarray(heatmap_colored).save(heatmap_path)
    
    return pred_class, confidence, overlay_path, heatmap_path


def batch_process_images(model, data_json, data_root, output_dir, device, 
                         samples_per_class=5):
    """Batch process images - 5 samples per class"""
    class_names = ['Healthy', 'Mild', 'Moderate', 'Severe']
    
    # Load annotations
    with open(data_json, 'r', encoding='utf-8') as f:
        annotations = json.load(f)
    
    # Group by severity
    severity_groups = {i: [] for i in range(4)}
    for ann in annotations:
        severity_id = ann['severity_id']
        severity_groups[severity_id].append(ann)
    
    # Sample from each class
    results = []
    
    print(f"🎨 批量生成Grad-CAM (每类{samples_per_class}张)")
    
    for severity_id in range(4):
        class_name = class_names[severity_id]
        samples = severity_groups[severity_id]
        
        if len(samples) == 0:
            print(f"  ⚠️  {class_name}: 无样本")
            continue
        
        # Random sample
        np.random.shuffle(samples)
        selected = samples[:samples_per_class]
        
        print(f"  处理 {class_name}: {len(selected)}张")
        
        for ann in tqdm(selected, desc=f"  {class_name}"):
            image_path = os.path.join(data_root, ann['image_id'])
            
            if not os.path.exists(image_path):
                continue
            
            try:
                pred_class, confidence, overlay_path, heatmap_path = process_single_image(
                    model, image_path, output_dir, device, class_names
                )
                
                results.append({
                    'image_id': ann['image_id'],
                    'true_severity': severity_id,
                    'pred_severity': pred_class,
                    'confidence': float(confidence),
                    'overlay_path': overlay_path,
                    'heatmap_path': heatmap_path
                })
            except Exception as e:
                print(f"    ❌ 处理失败 {ann['image_id']}: {e}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Generate Grad-CAM for Task3')
    parser.add_argument('--config', type=str, default='configs/task3.yaml',
                        help='Config file')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/task3/best_model.pth',
                        help='Model checkpoint')
    parser.add_argument('--data-json', type=str, default='data/severity_4class.json',
                        help='Data annotations')
    parser.add_argument('--data-root', type=str, default='data/cleaned',
                        help='Data root')
    parser.add_argument('--output-dir', type=str, default='gradcam_task3',
                        help='Output directory')
    parser.add_argument('--samples-per-class', type=int, default=5,
                        help='Number of samples per class')
    parser.add_argument('--image', type=str, default=None,
                        help='Single image path (optional)')
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 设备: {device}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Build model
    print(f"📦 加载模型: {args.checkpoint}")
    model = build_model(config, args.checkpoint, device)
    
    class_names = ['Healthy', 'Mild', 'Moderate', 'Severe']
    
    # Single image mode
    if args.image:
        print(f"🖼️  处理单张图片: {args.image}")
        pred_class, confidence, overlay_path, heatmap_path = process_single_image(
            model, args.image, args.output_dir, device, class_names
        )
        print(f"  预测: {class_names[pred_class]} (置信度: {confidence:.3f})")
        print(f"  叠加图: {overlay_path}")
        print(f"  热力图: {heatmap_path}")
    
    # Batch mode
    else:
        results = batch_process_images(
            model, args.data_json, args.data_root, args.output_dir, device,
            args.samples_per_class
        )
        
        # Save results
        results_path = os.path.join(args.output_dir, 'gradcam_results.json')
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ 结果已保存: {results_path}")
        print(f"   总共生成: {len(results)}张热力图")
    
    print("\n✨ Grad-CAM生成完成！")


if __name__ == '__main__':
    main()
