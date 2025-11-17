"""
多任务学习模型：同时进行疾病分类（61类）和严重度分级（3类）
"""
import torch
import torch.nn as nn
import torchvision.models as tv_models
from models.heads import MetaEmbeddingClassificationHead, SeverityClassificationHead


class MultiTaskModel(nn.Module):
    """
    多任务学习模型
    
    架构：
    Input → ResNet50 Backbone (共享) → [Disease Head (61类)] + [Severity Head (3类)]
    """
    
    def __init__(self, num_disease_classes=61, num_severity_classes=3, 
                 use_ordinal=True, dropout=0.1):
        super().__init__()
        
        # 共享的ResNet50 backbone
        backbone_full = tv_models.resnet50(pretrained=False)
        self.backbone = nn.Sequential(*list(backbone_full.children())[:-2])
        in_channels = 2048
        
        # Disease Head (61类疾病分类)
        self.disease_head = MetaEmbeddingClassificationHead(
            in_channels=in_channels,
            num_classes=num_disease_classes,
            dropout=dropout
        )
        
        # Severity Head (3类严重度分类)
        self.severity_head = SeverityClassificationHead(
            in_channels=in_channels,
            num_classes=num_severity_classes,
            dropout=dropout,
            use_ordinal=use_ordinal
        )
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入图像 [B, 3, 512, 512]
        
        Returns:
            dict: {
                'disease_logits': [B, 61],
                'disease_embeddings': [B, 128],
                'severity_logits': [B, 3],
                'severity_ordinal_logits': [B, 2] (如果use_ordinal=True)
            }
        """
        # 共享特征提取
        features = self.backbone(x)  # [B, 2048, H, W]
        
        # Disease分类
        disease_out = self.disease_head(features)
        
        # Severity分类
        severity_out = self.severity_head(features)
        
        # 整合输出
        output = {
            'disease_logits': disease_out['logits'],
            'disease_embeddings': disease_out['embeddings'],
            'severity_logits': severity_out['logits']
        }
        
        # 如果有序数回归分支
        if 'ordinal_logits' in severity_out:
            output['severity_ordinal_logits'] = severity_out['ordinal_logits']
        
        return output
    
    def load_pretrained_weights(self, task1_path=None, task3_path=None, device='cpu'):
        """
        从Task1和Task3的预训练模型加载权重
        
        Args:
            task1_path: Task1模型路径
            task3_path: Task3模型路径
            device: 设备
        """
        # 加载Task1权重 (backbone + disease head)
        if task1_path:
            print(f"📦 加载Task1权重: {task1_path}")
            task1_ckpt = torch.load(task1_path, map_location=device)
            task1_state = task1_ckpt['model_state_dict'] if 'model_state_dict' in task1_ckpt else task1_ckpt
            
            # 加载backbone
            backbone_state = {k.replace('backbone.', ''): v 
                            for k, v in task1_state.items() 
                            if k.startswith('backbone.')}
            self.backbone.load_state_dict(backbone_state, strict=False)
            print("   ✅ Backbone加载完成")
            
            # 加载disease head
            disease_head_state = {k.replace('head.', ''): v 
                                for k, v in task1_state.items() 
                                if k.startswith('head.')}
            self.disease_head.load_state_dict(disease_head_state, strict=False)
            print("   ✅ Disease Head加载完成")
        
        # 加载Task3权重 (severity head)
        if task3_path:
            print(f"📦 加载Task3权重: {task3_path}")
            task3_ckpt = torch.load(task3_path, map_location=device)
            task3_state = task3_ckpt['model_state_dict'] if 'model_state_dict' in task3_ckpt else task3_ckpt
            
            # 加载severity head
            severity_head_state = {k.replace('head.', ''): v 
                                  for k, v in task3_state.items() 
                                  if k.startswith('head.')}
            self.severity_head.load_state_dict(severity_head_state, strict=False)
            print("   ✅ Severity Head加载完成")
    
    def get_disease_prediction(self, logits):
        """获取疾病预测结果"""
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1)
        confidences = torch.max(probs, dim=1)[0]
        return preds, confidences
    
    def get_severity_prediction(self, logits):
        """获取严重度预测结果"""
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1)
        confidences = torch.max(probs, dim=1)[0]
        return preds, confidences


def build_multitask_model(config, device='cpu'):
    """
    构建多任务模型
    
    Args:
        config: 配置字典
        device: 设备
    
    Returns:
        MultiTaskModel实例
    """
    model = MultiTaskModel(
        num_disease_classes=61,
        num_severity_classes=3,
        use_ordinal=True,
        dropout=0.1
    )
    
    # 加载预训练权重
    task1_path = config['model']['pretrained'].get('task1_checkpoint')
    task3_path = config['model']['pretrained'].get('task3_checkpoint')
    
    model.load_pretrained_weights(task1_path, task3_path, device)
    
    model = model.to(device)
    return model
