"""
Task1数据集加载器 - 61类精细分类
"""
import os
import json
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms


class CropDiseaseDataset(Dataset):
    """农作物病害分类数据集"""
    
    def __init__(self, data_list=None, data_root=None, transform=None, 
                 annotations=None, return_image_id=False):
        """
        Args:
            data_list: 数据列表，每个元素包含image_id和disease_class (优先使用)
            data_root: 图片根目录
            transform: 数据变换
            annotations: 或者直接传入annotations列表 (与data_list二选一)
            return_image_id: 是否返回image_id (用于推理)
        """
        if data_list is not None:
            self.data_list = data_list
        elif annotations is not None:
            self.data_list = annotations
        else:
            raise ValueError("Must provide either data_list or annotations")
            
        self.data_root = data_root
        self.transform = transform
        self.return_image_id = return_image_id
        
        # 验证数据完整性
        self._validate_data()
        
    def _validate_data(self):
        """验证数据完整性"""
        missing_files = []
        for item in self.data_list[:10]:  # 只检查前10个
            img_path = os.path.join(self.data_root, item['image_id'])
            if not os.path.exists(img_path):
                missing_files.append(item['image_id'])
        
        if missing_files:
            print(f"⚠️  发现缺失文件样例: {missing_files[:3]}")
        else:
            print("✅ 数据文件验证通过")
    
    def __len__(self):
        return len(self.data_list)
    
    def __getitem__(self, idx):
        """获取单个样本"""
        item = self.data_list[idx]
        
        # 加载图片
        img_path = os.path.join(self.data_root, item['image_id'])
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"❌ 无法加载图片 {img_path}: {e}")
            # 返回黑色图片作为fallback
            image = Image.new('RGB', (512, 512), (0, 0, 0))
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        # 获取标签
        label = item.get('disease_class', -1)
        
        # 根据需要返回不同格式
        if self.return_image_id:
            return {
                'image': image,
                'label': label,
                'image_id': item['image_id']
            }
        else:
            return image, label


class AugmentedRepeatDataset(Dataset):
    """对基础数据集进行重复采样，每次重新做随机增强"""
    
    def __init__(self, base_dataset, repeat_factor=20):
        self.base_dataset = base_dataset
        self.repeat_factor = repeat_factor
    
    def __len__(self):
        return len(self.base_dataset) * self.repeat_factor
    
    def __getitem__(self, idx):
        base_idx = idx % len(self.base_dataset)
        return self.base_dataset[base_idx]


def create_transforms(is_training=True, image_size=512):
    """创建数据变换"""
    
    if is_training:
        # 训练时的数据增强
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.1
            ),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    else:
        # 验证时只做基本处理
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    return transform


def create_10shot_transforms(is_training=True, image_size=512):
    """创建 Task2 10-shot 专用的数据变换"""
    if is_training:
        transform = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandAugment(num_ops=2, magnitude=7),
            transforms.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.1
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    return transform


def load_split_data(split_file):
    """加载数据划分文件"""
    with open(split_file, 'r', encoding='utf-8') as f:
        split_data = json.load(f)
    
    train_data = split_data['train']
    val_data = split_data['val']
    
    print(f"📊 加载数据划分:")
    print(f"  训练集: {len(train_data)} 样本")
    print(f"  验证集: {len(val_data)} 样本")
    
    return train_data, val_data


def load_few_shot_data(train_file, val_file):
    """加载 10-shot few-shot 训练/验证列表"""
    with open(train_file, 'r', encoding='utf-8') as f:
        train_data = json.load(f)
    with open(val_file, 'r', encoding='utf-8') as f:
        val_data = json.load(f)
    
    print(f"📊 加载10-shot划分:")
    print(f"  训练集: {len(train_data)} 样本")
    print(f"  验证集: {len(val_data)} 样本")
    
    return train_data, val_data


def create_dataloaders(config):
    """创建数据加载器"""
    dataset_cfg = config['dataset']
    data_root = dataset_cfg['data_root']
    image_size = dataset_cfg['image_size']
    mode = dataset_cfg.get('mode', 'default')

    if mode == '10shot':
        # Task2 10-shot 模式：仅使用 few_shot 列表，并通过重复数据集实现 20x 在线增强
        train_file = dataset_cfg['train_file']
        val_file = dataset_cfg['val_file']
        train_data, val_data = load_few_shot_data(train_file, val_file)

        train_transform = create_10shot_transforms(
            is_training=True,
            image_size=image_size
        )
        val_transform = create_10shot_transforms(
            is_training=False,
            image_size=image_size
        )

        base_train_dataset = CropDiseaseDataset(
            data_list=train_data,
            data_root=data_root,
            transform=train_transform
        )

        repeat_factor = dataset_cfg.get('repeat_factor', 20)
        train_dataset = AugmentedRepeatDataset(
            base_dataset=base_train_dataset,
            repeat_factor=repeat_factor
        )

        val_dataset = CropDiseaseDataset(
            data_list=val_data,
            data_root=data_root,
            transform=val_transform
        )
    else:
        # 默认 Task1 模式：使用 task1_split.json 中的 train/val 划分
        train_data, val_data = load_split_data(dataset_cfg['split_file'])

        train_transform = create_transforms(
            is_training=True,
            image_size=image_size
        )
        val_transform = create_transforms(
            is_training=False,
            image_size=image_size
        )

        train_dataset = CropDiseaseDataset(
            data_list=train_data,
            data_root=data_root,
            transform=train_transform
        )

        val_dataset = CropDiseaseDataset(
            data_list=val_data,
            data_root=data_root,
            transform=val_transform
        )

    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    print(f"✅ 数据加载器创建完成")
    print(f"  训练批次: {len(train_loader)}")
    print(f"  验证批次: {len(val_loader)}")
    
    return train_loader, val_loader
