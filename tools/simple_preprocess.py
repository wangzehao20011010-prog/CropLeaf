"""
简单数据预处理脚本 - 保持原始文件名
"""
import os
import cv2
import numpy as np
import hashlib
import json
import argparse
from pathlib import Path
from tqdm import tqdm


def gray_world_color_constancy(image):
    """灰世界色彩恒常性校正"""
    mean_b = np.mean(image[:, :, 0])
    mean_g = np.mean(image[:, :, 1]) 
    mean_r = np.mean(image[:, :, 2])
    
    gray_mean = (mean_b + mean_g + mean_r) / 3
    
    scale_b = gray_mean / mean_b if mean_b > 0 else 1.0
    scale_g = gray_mean / mean_g if mean_g > 0 else 1.0
    scale_r = gray_mean / mean_r if mean_r > 0 else 1.0
    
    corrected = image.astype(np.float32)
    corrected[:, :, 0] *= scale_b
    corrected[:, :, 1] *= scale_g  
    corrected[:, :, 2] *= scale_r
    
    return np.clip(corrected, 0, 255).astype(np.uint8)


def resize_and_pad_image(image, target_size=(512, 512)):
    """调整图像尺寸并保持长宽比"""
    h, w = image.shape[:2]
    target_h, target_w = target_size
    
    # 计算缩放比例
    scale = min(target_w / w, target_h / h)
    
    # 计算新尺寸
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    # 调整尺寸
    resized = cv2.resize(image, (new_w, new_h))
    
    # 创建画布并居中
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    y_offset = (target_h - new_h) // 2
    x_offset = (target_w - new_w) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    
    return canvas


def process_single_image(input_path, output_path, target_size=(512, 512), jpg_quality=95):
    """处理单张图像"""
    try:
        # 读取图像
        image = cv2.imread(input_path)
        if image is None:
            print(f"无法读取图像: {input_path}")
            return False
            
        # 1. 调整尺寸到512×512
        image = resize_and_pad_image(image, target_size)
        
        # 2. 灰世界色彩恒常性校正
        image = gray_world_color_constancy(image)
        
        # 3. 保存为JPG格式，quality=95
        cv2.imwrite(output_path, image, [cv2.IMWRITE_JPEG_QUALITY, jpg_quality])
        
        return True
        
    except Exception as e:
        print(f"处理图像 {input_path} 时出错: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="简单数据预处理 - 保持原文件名")
    parser.add_argument('--input', required=True, help='输入数据目录')
    parser.add_argument('--output', required=True, help='输出数据目录')
    parser.add_argument('--size', default=512, type=int, help='目标图像尺寸 (默认: 512)')
    parser.add_argument('--quality', default=95, type=int, help='JPG质量 (默认: 95)')
    
    args = parser.parse_args()
    
    input_dir = args.input
    output_dir = args.output
    target_size = (args.size, args.size)
    jpg_quality = args.quality
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有图像文件
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.JPG', '.JPEG', '.PNG'}
    image_files = []
    
    for file in os.listdir(input_dir):
        if any(file.endswith(ext) for ext in image_extensions):
            image_files.append(os.path.join(input_dir, file))
    
    print(f"找到 {len(image_files)} 个图像文件")
    
    # 处理图像
    processed_count = 0
    failed_count = 0
    
    for input_path in tqdm(image_files, desc="处理图像"):
        # 保持原始文件名，只改扩展名为.jpg
        original_filename = os.path.basename(input_path)
        filename_without_ext = os.path.splitext(original_filename)[0]
        output_filename = filename_without_ext + '.jpg'
        output_path = os.path.join(output_dir, output_filename)
        
        if process_single_image(input_path, output_path, target_size, jpg_quality):
            processed_count += 1
        else:
            failed_count += 1
    
    print(f"\\n数据处理完成!")
    print(f"- 成功处理: {processed_count} 个文件")  
    print(f"- 处理失败: {failed_count} 个文件")


if __name__ == "__main__":
    main()
