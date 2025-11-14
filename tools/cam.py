"""
Grad-CAM visualization for model interpretation
"""
import argparse
import torch
import torch.nn.functional as F
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from pathlib import Path
from PIL import Image

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from models.mobile_vit import MobileViT
from models.heads import ClassificationHead, DiseaseDetectionHead


class GradCAM:
    """Grad-CAM implementation"""
    
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.register_hooks()
    
    def register_hooks(self):
        """Register forward and backward hooks"""
        def forward_hook(module, input, output):
            self.activations = output
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]
        
        # Find target layer
        target_module = None
        for name, module in self.model.named_modules():
            if name == self.target_layer:
                target_module = module
                break
        
        if target_module is None:
            raise ValueError(f"Target layer '{self.target_layer}' not found")
        
        target_module.register_forward_hook(forward_hook)
        target_module.register_backward_hook(backward_hook)
    
    def generate_cam(self, input_tensor, class_idx=None):
        """Generate CAM for given input"""
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        class_score = output[0, class_idx]
        class_score.backward(retain_graph=True)
        
        # Generate CAM
        gradients = self.gradients[0]  # Remove batch dimension
        activations = self.activations[0]  # Remove batch dimension
        
        # Global average pooling of gradients
        weights = torch.mean(gradients, dim=(1, 2))
        
        # Weighted combination of activation maps
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i, :, :]
        
        # Apply ReLU and normalize
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / cam.max() if cam.max() > 0 else cam
        
        return cam.detach().cpu().numpy()
    
    def visualize_cam(self, input_image, cam, alpha=0.4, colormap=cv2.COLORMAP_JET):
        """Overlay CAM on input image"""
        # Resize CAM to input image size
        input_size = input_image.shape[:2]
        cam_resized = cv2.resize(cam, (input_size[1], input_size[0]))
        
        # Apply colormap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), colormap)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Normalize input image
        if input_image.max() <= 1:
            input_image = (input_image * 255).astype(np.uint8)
        
        # Overlay heatmap on image
        overlay = alpha * heatmap + (1 - alpha) * input_image
        overlay = overlay.astype(np.uint8)
        
        return overlay, heatmap


class GuidedGradCAM:
    """Guided Grad-CAM for more precise localization"""
    
    def __init__(self, model, target_layer):
        self.gradcam = GradCAM(model, target_layer)
        self.model = model
        
        # Store original relu functions
        self.relu_outputs = []
        self.register_relu_hooks()
    
    def register_relu_hooks(self):
        """Register hooks for ReLU layers"""
        def relu_hook_function(module, grad_in, grad_out):
            # Guided backpropagation: only keep positive gradients
            return (torch.clamp(grad_in[0], min=0.0),)
        
        for module in self.model.modules():
            if isinstance(module, torch.nn.ReLU):
                module.register_backward_hook(relu_hook_function)
    
    def generate_guided_gradcam(self, input_tensor, class_idx=None):
        """Generate Guided Grad-CAM"""
        # Generate regular CAM
        cam = self.gradcam.generate_cam(input_tensor, class_idx)
        
        # Generate guided gradients
        input_tensor.requires_grad_(True)
        output = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        
        self.model.zero_grad()
        class_score = output[0, class_idx]
        class_score.backward(retain_graph=True)
        
        guided_gradients = input_tensor.grad.data[0]
        guided_gradients = guided_gradients.cpu().numpy().transpose(1, 2, 0)
        
        # Combine CAM with guided gradients
        cam_resized = cv2.resize(cam, (guided_gradients.shape[1], guided_gradients.shape[0]))
        
        # Element-wise multiplication
        guided_gradcam = np.maximum(guided_gradients, 0) * cam_resized[..., np.newaxis]
        
        # Normalize
        guided_gradcam = guided_gradcam - guided_gradcam.min()
        guided_gradcam = guided_gradcam / guided_gradcam.max() if guided_gradcam.max() > 0 else guided_gradcam
        
        return guided_gradcam


def load_model(model_path, num_classes, device):
    """Load trained model"""
    backbone = MobileViT()
    head = ClassificationHead(in_channels=512, num_classes=num_classes)
    model = torch.nn.Sequential(backbone, head)
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model


def preprocess_image(image_path, image_size=512):
    """Preprocess input image"""
    image = Image.open(image_path).convert('RGB')
    image = image.resize((image_size, image_size))
    
    # Convert to tensor and normalize
    image_array = np.array(image) / 255.0
    
    # ImageNet normalization (adjust if using different pretrained weights)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    image_normalized = (image_array - mean) / std
    image_tensor = torch.FloatTensor(image_normalized).permute(2, 0, 1).unsqueeze(0)
    
    return image_tensor, image_array


def save_visualizations(input_image, cam_overlay, heatmap, guided_gradcam, 
                       output_dir, image_name, class_name):
    """Save visualization results"""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Original image
    axes[0, 0].imshow(input_image)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    # Grad-CAM overlay
    axes[0, 1].imshow(cam_overlay)
    axes[0, 1].set_title(f'Grad-CAM: {class_name}')
    axes[0, 1].axis('off')
    
    # Heatmap only
    axes[1, 0].imshow(heatmap)
    axes[1, 0].set_title('Activation Heatmap')
    axes[1, 0].axis('off')
    
    # Guided Grad-CAM
    if guided_gradcam is not None:
        guided_gradcam_viz = np.mean(guided_gradcam, axis=2)
        axes[1, 1].imshow(guided_gradcam_viz, cmap='hot')
        axes[1, 1].set_title('Guided Grad-CAM')
    else:
        axes[1, 1].text(0.5, 0.5, 'Guided Grad-CAM\nNot Available', 
                       ha='center', va='center', transform=axes[1, 1].transAxes)
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, f'{image_name}_gradcam.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Visualization saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Generate Grad-CAM visualizations')
    parser.add_argument('--model', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--output_dir', type=str, default='./gradcam_results', 
                       help='Output directory')
    parser.add_argument('--target_layer', type=str, default='0.layer4', 
                       help='Target layer for Grad-CAM')
    parser.add_argument('--class_idx', type=int, default=None, 
                       help='Target class index (if None, use predicted class)')
    parser.add_argument('--num_classes', type=int, default=10, 
                       help='Number of classes')
    parser.add_argument('--class_names', type=str, nargs='+', 
                       default=[f'Class_{i}' for i in range(10)],
                       help='Class names')
    parser.add_argument('--guided', action='store_true', 
                       help='Generate Guided Grad-CAM')
    args = parser.parse_args()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print("Loading model...")
    model = load_model(args.model, args.num_classes, device)
    
    # Preprocess image
    print("Preprocessing image...")
    image_tensor, original_image = preprocess_image(args.image)
    image_tensor = image_tensor.to(device)
    
    # Initialize Grad-CAM
    if args.guided:
        gradcam = GuidedGradCAM(model, args.target_layer)
    else:
        gradcam = GradCAM(model, args.target_layer)
    
    # Generate prediction
    with torch.no_grad():
        output = model(image_tensor)
        predicted_class = output.argmax(dim=1).item()
        confidence = F.softmax(output, dim=1).max().item()
    
    target_class = args.class_idx if args.class_idx is not None else predicted_class
    class_name = args.class_names[target_class] if target_class < len(args.class_names) else f'Class_{target_class}'
    
    print(f"Predicted class: {predicted_class} ({args.class_names[predicted_class]}) with confidence {confidence:.3f}")
    print(f"Generating Grad-CAM for class: {target_class} ({class_name})")
    
    # Generate CAM
    if args.guided:
        guided_gradcam = gradcam.generate_guided_gradcam(image_tensor, target_class)
        cam = gradcam.gradcam.generate_cam(image_tensor, target_class)
    else:
        cam = gradcam.generate_cam(image_tensor, target_class)
        guided_gradcam = None
    
    # Visualize
    overlay, heatmap = gradcam.visualize_cam(original_image, cam) if not args.guided else gradcam.gradcam.visualize_cam(original_image, cam)
    
    # Save results
    image_name = Path(args.image).stem
    save_visualizations(original_image, overlay, heatmap, guided_gradcam, 
                       args.output_dir, image_name, class_name)


if __name__ == '__main__':
    main()
