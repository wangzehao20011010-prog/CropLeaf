"""
Task-specific heads for the three tasks
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassificationHead(nn.Module):
    """Head for crop classification task"""
    def __init__(self, in_channels=512, num_classes=10, dropout=0.1):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(in_channels, num_classes)
        
    def forward(self, x):
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x


class SegmentationHead(nn.Module):
    """Head for leaf segmentation task"""
    def __init__(self, in_channels=512, num_classes=2, dropout=0.1):
        super().__init__()
        
        # Decoder layers
        self.decoder = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            
            nn.Conv2d(256, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            
            nn.Conv2d(128, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        
        # Final classifier
        self.classifier = nn.Conv2d(64, num_classes, 1)
        
        # Upsampling to match input size
        self.upsample = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=False)
        
    def forward(self, x):
        x = self.decoder(x)
        x = self.classifier(x)
        x = self.upsample(x)
        return x


class DiseaseDetectionHead(nn.Module):
    """Head for disease detection task"""
    def __init__(self, in_channels=512, num_classes=5, dropout=0.1):
        super().__init__()
        
        # Attention mechanism for disease localization
        self.attention = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, 1),
            nn.BatchNorm2d(in_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 4, 1, 1),
            nn.Sigmoid()
        )
        
        # Feature aggregation
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        
        # Classifier
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(in_channels * 2, in_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(in_channels, num_classes)
        )
        
    def forward(self, x):
        # Apply attention
        att_weights = self.attention(x)
        x_att = x * att_weights
        
        # Feature aggregation
        avg_feat = self.avgpool(x_att)
        max_feat = self.maxpool(x_att)
        
        # Concatenate features
        feat = torch.cat([avg_feat, max_feat], dim=1)
        feat = torch.flatten(feat, 1)
        
        # Classification
        feat = self.dropout(feat)
        output = self.classifier(feat)
        
        return output, att_weights


class MultiTaskHead(nn.Module):
    """Combined head for all three tasks"""
    def __init__(self, in_channels=512, 
                 classification_classes=10, 
                 segmentation_classes=2, 
                 disease_classes=5,
                 dropout=0.1):
        super().__init__()
        
        self.classification_head = ClassificationHead(in_channels, classification_classes, dropout)
        self.segmentation_head = SegmentationHead(in_channels, segmentation_classes, dropout)
        self.disease_head = DiseaseDetectionHead(in_channels, disease_classes, dropout)
        
    def forward(self, x):
        cls_out = self.classification_head(x)
        seg_out = self.segmentation_head(x)
        dis_out, att_weights = self.disease_head(x)
        
        return {
            'classification': cls_out,
            'segmentation': seg_out, 
            'disease': dis_out,
            'attention': att_weights
        }
