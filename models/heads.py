"""
Task-specific heads for the four tasks according to technical proposal
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MetaEmbeddingClassificationHead(nn.Module):
    """Task 1: 61类精细分类，使用元嵌入思想的三元组分解"""
    def __init__(self, in_channels=512, num_classes=61, 
                 crop_classes=12, disease_classes=15, severity_classes=4,
                 embedding_dim=128, dropout=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.crop_classes = crop_classes
        self.disease_classes = disease_classes  
        self.severity_classes = severity_classes
        self.embedding_dim = embedding_dim
        
        # 全局特征提取
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        
        # 三元组分支嵌入
        self.crop_embedding = nn.Sequential(
            nn.Linear(in_channels, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, crop_classes)
        )
        
        self.disease_embedding = nn.Sequential(
            nn.Linear(in_channels, embedding_dim),
            nn.ReLU(inplace=True), 
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, disease_classes)
        )
        
        self.severity_embedding = nn.Sequential(
            nn.Linear(in_channels, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout), 
            nn.Linear(embedding_dim, severity_classes)
        )
        
        # 融合分类器
        fusion_dim = crop_classes + disease_classes + severity_classes
        self.fusion_classifier = nn.Sequential(
            nn.Linear(fusion_dim, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, num_classes)
        )
        
    def forward(self, x):
        # 全局特征
        x = self.avgpool(x)
        x = torch.flatten(x, 1) 
        x = self.dropout(x)
        
        # 三元组嵌入
        crop_logits = self.crop_embedding(x)
        disease_logits = self.disease_embedding(x)
        severity_logits = self.severity_embedding(x)
        
        # 拼接嵌入向量
        crop_emb = F.softmax(crop_logits, dim=1)
        disease_emb = F.softmax(disease_logits, dim=1)
        severity_emb = F.softmax(severity_logits, dim=1)
        
        fused_embedding = torch.cat([crop_emb, disease_emb, severity_emb], dim=1)
        
        # 最终分类
        final_logits = self.fusion_classifier(fused_embedding)
        
        return {
            'logits': final_logits,
            'crop_logits': crop_logits,
            'disease_logits': disease_logits, 
            'severity_logits': severity_logits,
            'embeddings': fused_embedding
        }


class FewShotClassificationHead(nn.Module):
    """Task 2: 极端10-shot识别头部"""
    def __init__(self, in_channels=512, num_classes=61, dropout=0.1):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1) 
        self.dropout = nn.Dropout(dropout)
        
        # 可适应的分类器，支持不同的way数
        self.classifier = nn.Linear(in_channels, num_classes)
        
        # 用于MAML的快速权重
        self.fast_weights = None
        
    def forward(self, x, fast_weights=None):
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        
        if fast_weights is not None:
            # 使用MAML快速权重
            x = F.linear(x, fast_weights['weight'], fast_weights['bias'])
        else:
            x = self.classifier(x)
            
        return x
        
    def set_fast_weights(self, fast_weights):
        """设置MAML快速适应权重"""
        self.fast_weights = fast_weights


class SeverityClassificationHead(nn.Module):
    """Task 3: 4级严重度分级（健康/轻/中/重）"""
    def __init__(self, in_channels=512, num_classes=4, dropout=0.1, use_ordinal=True):
        super().__init__()
        self.num_classes = num_classes
        self.use_ordinal = use_ordinal
        
        # 空间-通道注意力机制
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 8, 1),
            nn.BatchNorm2d(in_channels // 8), 
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 8, 1, 1),
            nn.Sigmoid()
        )
        
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 16, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 16, in_channels, 1),
            nn.Sigmoid()
        )
        
        # 特征聚合
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        
        # 分类器
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(in_channels * 2, in_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(in_channels, num_classes)
        )
        
        # 序数回归分支 (CORAL)
        if use_ordinal:
            self.ordinal_classifier = nn.Linear(in_channels * 2, num_classes - 1)
            
    def forward(self, x):
        # 注意力机制
        spatial_att = self.spatial_attention(x)
        channel_att = self.channel_attention(x)
        
        x_att = x * spatial_att * channel_att
        
        # 特征聚合
        avg_feat = self.avgpool(x_att)
        max_feat = self.maxpool(x_att)
        
        feat = torch.cat([avg_feat, max_feat], dim=1)
        feat = torch.flatten(feat, 1)
        feat = self.dropout(feat)
        
        # 常规分类
        class_logits = self.classifier(feat)
        
        result = {
            'logits': class_logits,
            'spatial_attention': spatial_att,
            'channel_attention': channel_att
        }
        
        # 序数回归
        if self.use_ordinal:
            ordinal_logits = self.ordinal_classifier(feat)
            result['ordinal_logits'] = ordinal_logits
            
        return result


class ConsistencyRegularizerHead(nn.Module):
    """一致性正则化头部，确保分类-严重度组合在嵌入空间接近"""
    def __init__(self, embedding_dim=128, distance_threshold=0.5):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.distance_threshold = distance_threshold
        
        # 嵌入空间映射
        self.cls_embedding = nn.Linear(61, embedding_dim)  # 61类->嵌入
        self.sev_embedding = nn.Linear(4, embedding_dim)   # 4级->嵌入
        
    def forward(self, cls_logits, sev_logits):
        """计算分类和严重度预测的一致性"""
        # 软标签嵌入
        cls_soft = F.softmax(cls_logits, dim=1)
        sev_soft = F.softmax(sev_logits, dim=1)
        
        cls_emb = self.cls_embedding(cls_soft)
        sev_emb = self.sev_embedding(sev_soft)
        
        # L2距离
        distance = F.pairwise_distance(cls_emb, sev_emb, p=2)
        
        # 一致性损失：距离应该小于阈值
        consistency_loss = F.relu(distance - self.distance_threshold).mean()
        
        return {
            'consistency_loss': consistency_loss,
            'distance': distance,
            'cls_embedding': cls_emb,
            'sev_embedding': sev_emb
        }


class MultiTaskJointHead(nn.Module):
    """Task 4: 多任务联合头部 (Hcls + Hsev + Hcons)"""
    def __init__(self, in_channels=512, 
                 classification_classes=61,
                 severity_classes=4, 
                 embedding_dim=128,
                 dropout=0.1):
        super().__init__()
        
        # 三个任务头
        self.classification_head = MetaEmbeddingClassificationHead(
            in_channels, classification_classes, dropout=dropout
        )
        
        self.severity_head = SeverityClassificationHead(
            in_channels, severity_classes, dropout=dropout
        )
        
        self.consistency_head = ConsistencyRegularizerHead(
            embedding_dim=embedding_dim
        )
        
    def forward(self, x):
        # 分类和严重度预测
        cls_out = self.classification_head(x)
        sev_out = self.severity_head(x)
        
        # 一致性正则化
        cons_out = self.consistency_head(
            cls_out['logits'], sev_out['logits']
        )
        
        return {
            'classification': cls_out,
            'severity': sev_out,
            'consistency': cons_out,
            # 组合输出
            'joint_logits': {
                'cls_logits': cls_out['logits'],
                'sev_logits': sev_out['logits']
            }
        }


# 辅助函数
def coral_loss(logits, targets, num_classes):
    """CORAL (Consistent Rank Logits) 序数回归损失"""
    batch_size = logits.size(0)
    
    # 将类别标签转换为序数标签
    levels = torch.arange(num_classes - 1, dtype=torch.float32, device=logits.device)
    levels = levels.view(1, -1).repeat(batch_size, 1)
    
    target_levels = (targets.view(-1, 1).float() > levels).float()
    
    # 二元交叉熵损失
    loss = F.binary_cross_entropy_with_logits(logits, target_levels, reduction='mean')
    
    return loss


def ordinal_to_class_probs(ordinal_logits):
    """将序数回归logits转换为类别概率"""
    # 应用sigmoid得到累积概率
    cumulative_probs = torch.sigmoid(ordinal_logits)
    
    # 转换为类别概率
    class_probs = []
    
    # P(y=0) = 1 - P(y>0)
    class_probs.append(1 - cumulative_probs[:, 0:1])
    
    # P(y=k) = P(y>k-1) - P(y>k)
    for i in range(1, cumulative_probs.size(1)):
        prob = cumulative_probs[:, i-1:i] - cumulative_probs[:, i:i+1]
        class_probs.append(prob)
        
    # P(y=K) = P(y>K-1)
    class_probs.append(cumulative_probs[:, -1:])
    
    return torch.cat(class_probs, dim=1)
