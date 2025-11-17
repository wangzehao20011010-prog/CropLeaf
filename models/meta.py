"""
MAML (Model-Agnostic Meta-Learning) implementation for few-shot learning
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
import copy


class MAML(nn.Module):
    """
    Meta-learning wrapper using MAML algorithm
    """
    def __init__(self, model, inner_lr=0.01, inner_steps=5, first_order=False):
        super().__init__()
        self.model = model
        self.inner_lr = inner_lr
        self.inner_steps = inner_steps
        self.first_order = first_order
        
    def forward(self, support_x, support_y, query_x, query_y=None, task_type='classification'):
        """
        Args:
            support_x: Support set inputs [batch_size, n_way*k_shot, ...]
            support_y: Support set labels [batch_size, n_way*k_shot, ...]  
            query_x: Query set inputs [batch_size, n_query, ...]
            query_y: Query set labels [batch_size, n_query, ...] (optional)
            task_type: Type of task ('classification', 'segmentation', 'disease')
        """
        batch_size = support_x.size(0)
        losses_q = []
        accuracies_q = []
        
        for i in range(batch_size):
            # Inner loop: adapt to support set
            adapted_params = self._inner_loop(
                support_x[i], support_y[i], task_type
            )
            
            # Outer loop: evaluate on query set
            with torch.set_grad_enabled(query_y is not None):
                query_loss, query_acc = self._outer_loop(
                    query_x[i], query_y[i] if query_y is not None else None, 
                    adapted_params, task_type
                )
                
            losses_q.append(query_loss)
            if query_acc is not None:
                accuracies_q.append(query_acc)
        
        result = {
            'loss': torch.stack(losses_q).mean(),
        }
        if accuracies_q:
            result['accuracy'] = torch.stack(accuracies_q).mean()
            
        return result
    
    def _inner_loop(self, support_x, support_y, task_type):
        """Adapt model parameters on support set"""
        # Clone current parameters
        adapted_params = OrderedDict()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                adapted_params[name] = param.clone()
        
        # Inner loop adaptation
        for step in range(self.inner_steps):
            # Forward pass with current parameters
            logits = self._forward_with_params(support_x, adapted_params, task_type)
            
            # Compute loss
            loss = self._compute_loss(logits, support_y, task_type)
            
            # Compute gradients
            grads = torch.autograd.grad(
                loss,
                adapted_params.values(),
                create_graph=not self.first_order,
                retain_graph=True,
                allow_unused=True,
            )
            
            # Update parameters（对未参与计算图的参数保持不变）
            for (name, param), grad in zip(adapted_params.items(), grads):
                if grad is None:
                    # 该参数在当前前向/损失中未被使用，跳过更新
                    adapted_params[name] = param
                else:
                    adapted_params[name] = param - self.inner_lr * grad
        
        return adapted_params
    
    def _outer_loop(self, query_x, query_y, adapted_params, task_type):
        """Evaluate adapted model on query set"""
        # Forward pass with adapted parameters
        logits = self._forward_with_params(query_x, adapted_params, task_type)
        
        if query_y is not None:
            # Compute loss
            loss = self._compute_loss(logits, query_y, task_type)
            
            # Compute accuracy
            accuracy = self._compute_accuracy(logits, query_y, task_type)
            
            return loss, accuracy
        else:
            return logits, None
    
    def _forward_with_params(self, x, params, task_type):
        """Forward pass using given parameters"""
        # This is a simplified version - in practice, you'd need to
        # manually implement forward pass with custom parameters
        def apply_params(module, prefix=''):
            for name, child in module.named_children():
                child_prefix = f"{prefix}.{name}" if prefix else name
                apply_params(child, child_prefix)
            
            for name, param in module.named_parameters(recurse=False):
                param_name = f"{prefix}.{name}" if prefix else name
                if param_name in params:
                    param.data = params[param_name]
        
        # Temporarily replace parameters
        original_params = {}
        for name, param in self.model.named_parameters():
            if name in params:
                original_params[name] = param.data.clone()
                param.data = params[name]
        
        # Forward pass
        try:
            if hasattr(self.model, 'extract_features'):
                features = self.model.extract_features(x)
                if task_type == 'classification':
                    logits = self.model.classification_head(features)
                elif task_type == 'segmentation':
                    logits = self.model.segmentation_head(features)
                elif task_type == 'disease':
                    logits, _ = self.model.disease_head(features)
            else:
                logits = self.model(x)
        finally:
            # Restore original parameters
            for name, param in self.model.named_parameters():
                if name in original_params:
                    param.data = original_params[name]
        
        return logits
    
    def _compute_loss(self, logits, targets, task_type):
        """Compute task-specific loss"""
        if task_type == 'classification' or task_type == 'disease':
            return F.cross_entropy(logits, targets)
        elif task_type == 'segmentation':
            return F.cross_entropy(logits, targets, ignore_index=255)
        else:
            raise ValueError(f"Unknown task type: {task_type}")
    
    def _compute_accuracy(self, logits, targets, task_type):
        """Compute task-specific accuracy"""
        if task_type == 'classification' or task_type == 'disease':
            pred = logits.argmax(dim=1)
            return (pred == targets).float().mean()
        elif task_type == 'segmentation':
            pred = logits.argmax(dim=1)
            valid_mask = targets != 255
            if valid_mask.sum() == 0:
                return torch.tensor(0.0, device=logits.device)
            return (pred[valid_mask] == targets[valid_mask]).float().mean()
        else:
            raise ValueError(f"Unknown task type: {task_type}")


class PrototypicalNetwork(nn.Module):
    """
    Prototypical Networks for few-shot learning
    Alternative to MAML for comparison
    """
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        
    def forward(self, support_x, support_y, query_x, n_way, k_shot):
        """
        Args:
            support_x: Support set [n_way*k_shot, C, H, W]
            support_y: Support set labels [n_way*k_shot]
            query_x: Query set [n_query, C, H, W]
            n_way: Number of classes
            k_shot: Number of shots per class
        """
        # Extract features
        support_features = self.backbone.extract_features(support_x)
        support_features = F.adaptive_avg_pool2d(support_features, 1).squeeze()
        
        query_features = self.backbone.extract_features(query_x)
        query_features = F.adaptive_avg_pool2d(query_features, 1).squeeze()
        
        # Compute prototypes
        prototypes = []
        for c in range(n_way):
            class_mask = support_y == c
            class_features = support_features[class_mask]
            prototype = class_features.mean(0)
            prototypes.append(prototype)
        
        prototypes = torch.stack(prototypes)
        
        # Compute distances and logits
        distances = torch.cdist(query_features, prototypes)
        logits = -distances
        
        return logits
