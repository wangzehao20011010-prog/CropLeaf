"""
数据预处理脚本 - 按技术方案实现统一数据底座
1. 统一分辨率 512×512
2. 统一color-constancy（灰世界）
3. 统一JPG quality 95
4. MD5去重
5. 脏数据清洗
"""
import os
import cv2
import numpy as np
import hashlib
import json
import argparse
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
import shutil


def calculate_md5(filepath):
    """计算文件MD5值"""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def gray_world_color_constancy(image):
    """灰世界色彩恒常性校正"""
    # 计算各通道均值
    mean_b = np.mean(image[:, :, 0])
    mean_g = np.mean(image[:, :, 1]) 
    mean_r = np.mean(image[:, :, 2])
    
    # 计算全局均值
    gray_mean = (mean_b + mean_g + mean_r) / 3
    
    # 计算缩放因子
    scale_b = gray_mean / mean_b if mean_b > 0 else 1.0
    scale_g = gray_mean / mean_g if mean_g > 0 else 1.0
    scale_r = gray_mean / mean_r if mean_r > 0 else 1.0
    
    # 应用校正
    corrected = image.astype(np.float32)
    corrected[:, :, 0] *= scale_b
    corrected[:, :, 1] *= scale_g  
    corrected[:, :, 2] *= scale_r
    
    # 限制到有效范围
    corrected = np.clip(corrected, 0, 255)
    
    return corrected.astype(np.uint8)


def resize_and_pad_image(image, target_size=(512, 512)):
    """调整图像大小并填充到目标尺寸"""
    h, w = image.shape[:2]
    target_h, target_w = target_size
    
    # 计算缩放比例，保持长宽比
    scale = min(target_w / w, target_h / h)
    
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    # 缩放图像
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # 创建目标尺寸的黑色画布
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    
    # 居中放置缩放后的图像
    y_offset = (target_h - new_h) // 2
    x_offset = (target_w - new_w) // 2
    
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    
    return canvas


def detect_duplicate_by_md5(input_dir, output_dir):
    """按MD5去重"""
    print("开始MD5去重...")
    
    md5_dict = {}
    duplicate_files = []
    
    # 遍历所有图像文件
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    for root, dirs, files in os.walk(input_dir):
        for file in tqdm(files, desc="计算MD5"):
            if Path(file).suffix.lower() in image_extensions:
                filepath = os.path.join(root, file)
                try:
                    md5_hash = calculate_md5(filepath)
                    
                    if md5_hash in md5_dict:
                        duplicate_files.append(filepath)
                        print(f"发现重复文件: {filepath} (原始: {md5_dict[md5_hash]})")
                    else:
                        md5_dict[md5_hash] = filepath
                        
                except Exception as e:
                    print(f"处理文件 {filepath} 时出错: {e}")
    
    # 保存去重报告
    report = {
        'total_files': len(md5_dict) + len(duplicate_files),
        'unique_files': len(md5_dict),
        'duplicate_files': len(duplicate_files),
        'duplicates': duplicate_files
    }
    
    with open(os.path.join(output_dir, 'dedup_report.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        
    print(f"去重完成: 总文件 {report['total_files']}, 唯一文件 {report['unique_files']}, 重复文件 {report['duplicate_files']}")
    
    return list(md5_dict.values())


def clean_dirty_data(file_list, class_distribution_file=None):
    """脏数据清洗 - 删除明显错标的数据"""
    print("开始脏数据清洗...")
    
    # 这里可以实现基于类别分布的可视化分析
    # 删除明显错标的数据（如苹果叶片标成葡萄黑痘病）
    
    # 简单的文件名/路径检查
    clean_files = []
    dirty_files = []
    
    # 定义一些明显的错标模式
    error_patterns = [
        ('apple', 'grape'),  # 苹果标成葡萄
        ('healthy', 'disease'),  # 健康标成病害（通过文件名判断）
    ]
    
    for filepath in tqdm(file_list, desc="清洗脏数据"):
        filename_lower = os.path.basename(filepath).lower()
        
        is_dirty = False
        for pattern in error_patterns:
            if pattern[0] in filename_lower and pattern[1] in filename_lower:
                is_dirty = True
                break
                
        if is_dirty:
            dirty_files.append(filepath)
            print(f"标记为脏数据: {filepath}")
        else:
            clean_files.append(filepath)
    
    print(f"脏数据清洗完成: 保留 {len(clean_files)} 个文件, 删除 {len(dirty_files)} 个脏数据")
    
    return clean_files, dirty_files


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


def process_dataset(input_dir, output_dir, target_size=(512, 512), jpg_quality=95):
    """处理整个数据集"""
    print(f"开始处理数据集: {input_dir} -> {output_dir}")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. MD5去重
    unique_files = detect_duplicate_by_md5(input_dir, output_dir)
    
    # 2. 脏数据清洗
    clean_files, dirty_files = clean_dirty_data(unique_files)
    
    # 3. 处理图像
    processed_count = 0
    failed_count = 0
    
    for input_path in tqdm(clean_files, desc="处理图像"):
        # 保持原始文件名（只改变扩展名为.jpg）
        original_filename = os.path.basename(input_path)
        filename_without_ext = os.path.splitext(original_filename)[0]
        output_filename = filename_without_ext + '.jpg'
        output_path = os.path.join(output_dir, output_filename)
            
        # 确保输出目录存在（这里不需要创建子目录了，因为直接放在根目录）
        os.makedirs(output_dir, exist_ok=True)
        
        # 处理图像
        if process_single_image(input_path, output_path, target_size, jpg_quality):
            processed_count += 1
        else:
            failed_count += 1
    
    # 生成处理报告
    report = {
        'input_dir': input_dir,
        'output_dir': output_dir,
        'target_size': target_size,
        'jpg_quality': jpg_quality,
        'total_unique_files': len(unique_files),
        'clean_files': len(clean_files),
        'dirty_files': len(dirty_files),
        'processed_successfully': processed_count,
        'processing_failed': failed_count,
        'dirty_file_list': dirty_files
    }
    
    with open(os.path.join(output_dir, 'processing_report.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"数据处理完成!")
    print(f"- 成功处理: {processed_count} 个文件")  
    print(f"- 处理失败: {failed_count} 个文件")
    print(f"- 脏数据: {len(dirty_files)} 个文件")
    
    return report


def main():
    parser = argparse.ArgumentParser(description="数据预处理脚本 - 统一数据底座")
    parser.add_argument('--input', required=True, help='输入数据目录')
    parser.add_argument('--output', required=True, help='输出数据目录')
    parser.add_argument('--size', default=512, type=int, help='目标图像尺寸 (默认: 512)')
    parser.add_argument('--quality', default=95, type=int, help='JPG质量 (默认: 95)')
    
    args = parser.parse_args()
    
    target_size = (args.size, args.size)
    
    # 处理数据集
    report = process_dataset(args.input, args.output, target_size, args.quality)
    
    print(f"\n处理报告已保存至: {os.path.join(args.output, 'processing_report.json')}")


if __name__ == "__main__":
    main()
