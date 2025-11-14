"""
MobileViT backbone implementation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MobileViTBlock(nn.Module):
    def __init__(self, in_channels, out_channels, patch_size=2, num_heads=4, mlp_ratio=2.0):
        super().__init__()
        self.patch_size = patch_size
        self.num_heads = num_heads
        
        # Local representation
        self.conv1 = nn.Conv2d(in_channels, in_channels, 3, 1, 1, groups=in_channels)
        self.conv2 = nn.Conv2d(in_channels, out_channels, 1)
        
        # Global representation (Transformer)
        self.norm1 = nn.LayerNorm(out_channels)
        self.attn = nn.MultiheadAttention(out_channels, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(out_channels)
        
        mlp_hidden = int(out_channels * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(out_channels, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, out_channels)
        )
        
        # Fusion
        self.conv3 = nn.Conv2d(out_channels, out_channels, 1)
        
    def forward(self, x):
        # Local representation
        h = self.conv1(x)
        h = self.conv2(h)
        
        # Unfold to patches
        B, C, H, W = h.shape
        P = self.patch_size
        patches = h.unfold(2, P, P).unfold(3, P, P)
        patches = patches.contiguous().view(B, C, -1, P*P).permute(0, 2, 3, 1)
        patches = patches.view(B, -1, C)
        
        # Transformer
        patches_norm = self.norm1(patches)
        attn_out, _ = self.attn(patches_norm, patches_norm, patches_norm)
        patches = patches + attn_out
        
        patches_norm = self.norm2(patches)
        mlp_out = self.mlp(patches_norm)
        patches = patches + mlp_out
        
        # Fold back
        num_patches_h = H // P
        num_patches_w = W // P
        patches = patches.view(B, num_patches_h, num_patches_w, P, P, C)
        patches = patches.permute(0, 5, 1, 3, 2, 4).contiguous()
        output = patches.view(B, C, H, W)
        
        # Fusion
        output = self.conv3(output)
        
        return output


class MobileViT(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        
        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        )
        
        # MobileViT blocks
        self.layer1 = MobileViTBlock(32, 64)
        self.layer2 = MobileViTBlock(64, 128) 
        self.layer3 = MobileViTBlock(128, 256)
        self.layer4 = MobileViTBlock(256, 512)
        
        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        
        # Classifier
        self.classifier = nn.Linear(512, num_classes)
        
    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        
        return x

    def extract_features(self, x):
        """Extract features for downstream tasks"""
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        return x
