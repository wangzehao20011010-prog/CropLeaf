"""
自动报告生成系统 - 按技术方案实现
1. Jinja2模板引擎自动生成JSON与PDF报告
2. 包含字段：crop, disease, severity, confidence, area_ratio, suggestion, heatmap_path
3. 报告模板："该{作物}叶片患{病害}，模型置信度{score}%，病斑面积占比{ratio}%，建议{用药/巡查/无害}。"
"""
import os
import json
import argparse
from pathlib import Path
from datetime import datetime
from jinja2 import Template, Environment, FileSystemLoader
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import matplotlib.pyplot as plt
import numpy as np


# 注册中文字体（如果需要）
def register_chinese_font():
    """注册中文字体支持"""
    try:
        # 尝试注册常见的中文字体
        font_paths = [
            "C:/Windows/Fonts/simsun.ttc",  # 宋体
            "C:/Windows/Fonts/simhei.ttf",  # 黑体
            "/System/Library/Fonts/PingFang.ttc",  # macOS
        ]
        
        for font_path in font_paths:
            if os.path.exists(font_path):
                pdfmetrics.registerFont(TTFont('Chinese', font_path))
                return True
                
    except Exception as e:
        print(f"中文字体注册失败: {e}")
        
    return False


class ReportGenerator:
    """自动报告生成器"""
    
    def __init__(self, template_dir=None):
        self.template_dir = template_dir or os.path.join(Path(__file__).parent, 'templates')
        self.chinese_font_available = register_chinese_font()
        
        # 创建模板目录
        os.makedirs(self.template_dir, exist_ok=True)
        
        # 初始化Jinja2环境
        self.jinja_env = Environment(loader=FileSystemLoader(self.template_dir))
        
        # 类别映射（需要根据实际数据调整）
        self.crop_mapping = self._load_crop_mapping()
        self.disease_mapping = self._load_disease_mapping()
        self.severity_mapping = {0: "健康", 1: "轻度", 2: "中度", 3: "重度"}
        
    def _load_crop_mapping(self):
        """加载作物类别映射"""
        # 示例映射，需要根据实际61类数据调整
        return {
            0: "苹果", 1: "葡萄", 2: "番茄", 3: "玉米", 4: "水稻",
            5: "小麦", 6: "大豆", 7: "棉花", 8: "甘蔗", 9: "马铃薯"
            # ... 需要完整的61类映射
        }
        
    def _load_disease_mapping(self):
        """加载病害类别映射"""
        # 示例映射，需要根据实际数据调整
        return {
            0: "健康", 1: "叶斑病", 2: "锈病", 3: "白粉病", 4: "炭疽病",
            5: "霜霉病", 6: "细菌性病害", 7: "病毒病", 8: "缺素症", 9: "虫害"
            # ... 需要完整的病害映射
        }
    
    def create_default_templates(self):
        """创建默认模板文件"""
        # JSON报告模板
        json_template = '''
{
    "报告ID": "{{ report_id }}",
    "生成时间": "{{ timestamp }}",
    "图像信息": {
        "图像路径": "{{ image_path }}",
        "热力图路径": "{{ heatmap_path }}"
    },
    "分析结果": {
        "作物类型": "{{ crop }}",
        "病害类型": "{{ disease }}",
        "严重程度": "{{ severity }}",
        "模型置信度": {{ confidence }},
        "病斑面积占比": {{ area_ratio }}
    },
    "诊断报告": "{{ diagnosis_text }}",
    "建议措施": "{{ suggestion }}",
    "模型信息": {
        "模型版本": "{{ model_version }}",
        "分析方法": "MobileViT + Grad-CAM++"
    }
}
        '''.strip()
        
        # HTML报告模板
        html_template = '''
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>作物叶片病害诊断报告</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; }
        .header { text-align: center; border-bottom: 2px solid #333; padding-bottom: 20px; }
        .content { margin: 30px 0; }
        .result-box { background: #f5f5f5; padding: 20px; border-radius: 8px; margin: 20px 0; }
        .image-section { text-align: center; margin: 30px 0; }
        .image-section img { max-width: 400px; margin: 10px; border: 1px solid #ddd; }
        .confidence { font-size: 1.2em; font-weight: bold; color: #2c5aa0; }
        .suggestion { background: #e8f5e8; padding: 15px; border-left: 4px solid #4caf50; }
    </style>
</head>
<body>
    <div class="header">
        <h1>作物叶片病害智能诊断报告</h1>
        <p>报告ID: {{ report_id }} | 生成时间: {{ timestamp }}</p>
    </div>
    
    <div class="content">
        <div class="result-box">
            <h2>诊断结果</h2>
            <p class="confidence">{{ diagnosis_text }}</p>
            <ul>
                <li><strong>作物类型:</strong> {{ crop }}</li>
                <li><strong>病害类型:</strong> {{ disease }}</li>
                <li><strong>严重程度:</strong> {{ severity }}</li>
                <li><strong>置信度:</strong> {{ "%.1f"|format(confidence * 100) }}%</li>
                <li><strong>病斑面积:</strong> {{ "%.1f"|format(area_ratio * 100) }}%</li>
            </ul>
        </div>
        
        <div class="image-section">
            <h3>分析图像</h3>
            <img src="{{ heatmap_path }}" alt="热力图分析">
        </div>
        
        <div class="suggestion">
            <h3>处理建议</h3>
            <p>{{ suggestion }}</p>
        </div>
    </div>
</body>
</html>
        '''.strip()
        
        # 保存模板文件
        with open(os.path.join(self.template_dir, 'report.json'), 'w', encoding='utf-8') as f:
            f.write(json_template)
            
        with open(os.path.join(self.template_dir, 'report.html'), 'w', encoding='utf-8') as f:
            f.write(html_template)
            
        print(f"默认模板已创建在: {self.template_dir}")
    
    def generate_diagnosis_text(self, crop, disease, confidence, area_ratio):
        """生成诊断文本"""
        confidence_pct = confidence * 100
        area_pct = area_ratio * 100
        
        # 按技术方案的模板格式
        diagnosis = f"该{crop}叶片患{disease}，模型置信度{confidence_pct:.1f}%，病斑面积占比{area_pct:.1f}%"
        
        return diagnosis
    
    def generate_suggestion(self, disease, severity, area_ratio, confidence):
        """生成处理建议"""
        if confidence < 0.85:
            return "模型预测不确定，建议人工复查"
        
        if disease == "健康":
            return "叶片健康，继续保持良好的管理措施"
        
        if area_ratio < 0.1:
            if severity in ["健康", "轻度"]:
                return "发现轻微病害，建议加强巡查，注意防护措施"
            else:
                return "病害处于早期阶段，建议及时采取预防性用药"
        elif area_ratio < 0.3:
            if severity == "轻度":
                return "轻度病害，建议使用对症药剂进行治疗"
            elif severity == "中度":
                return "中度病害，建议加大用药浓度，增加施药频次"
            else:
                return "病害较为严重，建议立即用药并加强田间管理"
        elif area_ratio < 0.6:
            return "病害严重，建议立即使用高效药剂治疗，并隔离病株"
        else:
            return "病害极其严重，建议立即清除病株，彻底消毒，防止蔓延"
    
    def prepare_report_data(self, analysis_result):
        """准备报告数据"""
        # 提取基本信息
        predicted_class = analysis_result.get('predicted_class', 0)
        confidence = analysis_result.get('confidence', 0.0)
        area_ratio = analysis_result.get('area_ratio', 0.0)
        
        # 解析类别信息（这里需要根据实际的61类解析）
        crop = self.crop_mapping.get(predicted_class % 10, "未知作物")  # 简化处理
        disease = self.disease_mapping.get(predicted_class // 10, "未知病害")  # 简化处理
        
        # 从文件名或其他方式获取严重度（这里使用面积比例估算）
        if area_ratio < 0.1:
            severity = "健康"
        elif area_ratio < 0.3:
            severity = "轻度"
        elif area_ratio < 0.6:
            severity = "中度"
        else:
            severity = "重度"
        
        # 生成诊断文本和建议
        diagnosis_text = self.generate_diagnosis_text(crop, disease, confidence, area_ratio)
        suggestion = self.generate_suggestion(disease, severity, area_ratio, confidence)
        
        # 准备完整数据
        report_data = {
            'report_id': f"RPT_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'image_path': analysis_result.get('image_path', ''),
            'heatmap_path': analysis_result.get('heatmap_path', ''),
            'crop': crop,
            'disease': disease,
            'severity': severity,
            'confidence': confidence,
            'area_ratio': area_ratio,
            'diagnosis_text': diagnosis_text,
            'suggestion': suggestion,
            'model_version': 'MobileViT-S v1.0'
        }
        
        return report_data
    
    def generate_json_report(self, analysis_result, output_path):
        """生成JSON报告"""
        report_data = self.prepare_report_data(analysis_result)
        
        # 使用模板生成JSON
        try:
            template = self.jinja_env.get_template('report.json')
            json_content = template.render(**report_data)
            
            # 解析并格式化JSON
            json_data = json.loads(json_content)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, ensure_ascii=False, indent=2)
                
        except Exception as e:
            # 如果模板不存在，使用默认格式
            print(f"使用默认JSON格式: {e}")
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(report_data, f, ensure_ascii=False, indent=2)
        
        return report_data
    
    def generate_html_report(self, analysis_result, output_path):
        """生成HTML报告"""
        report_data = self.prepare_report_data(analysis_result)
        
        try:
            template = self.jinja_env.get_template('report.html')
            html_content = template.render(**report_data)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
                
        except Exception as e:
            print(f"HTML模板生成失败: {e}")
        
        return report_data
    
    def generate_pdf_report(self, analysis_result, output_path):
        """生成PDF报告"""
        report_data = self.prepare_report_data(analysis_result)
        
        # 创建PDF文档
        doc = SimpleDocTemplate(output_path, pagesize=A4)
        styles = getSampleStyleSheet()
        
        # 创建自定义样式
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=16,
            spaceAfter=30,
            alignment=1,  # 居中
            fontName='Chinese' if self.chinese_font_available else 'Helvetica-Bold'
        )
        
        normal_style = ParagraphStyle(
            'CustomNormal',
            parent=styles['Normal'],
            fontSize=12,
            spaceAfter=12,
            fontName='Chinese' if self.chinese_font_available else 'Helvetica'
        )
        
        # 构建PDF内容
        story = []
        
        # 标题
        title = Paragraph("作物叶片病害智能诊断报告", title_style)
        story.append(title)
        story.append(Spacer(1, 20))
        
        # 报告信息
        info_text = f"报告ID: {report_data['report_id']}<br/>生成时间: {report_data['timestamp']}"
        story.append(Paragraph(info_text, normal_style))
        story.append(Spacer(1, 20))
        
        # 诊断结果表格
        data = [
            ['项目', '结果'],
            ['作物类型', report_data['crop']],
            ['病害类型', report_data['disease']],
            ['严重程度', report_data['severity']],
            ['置信度', f"{report_data['confidence']*100:.1f}%"],
            ['病斑面积占比', f"{report_data['area_ratio']*100:.1f}%"],
        ]
        
        table = Table(data, colWidths=[2*inch, 3*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 14),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        story.append(table)
        story.append(Spacer(1, 30))
        
        # 诊断描述
        diagnosis = Paragraph(f"<b>诊断结果:</b><br/>{report_data['diagnosis_text']}", normal_style)
        story.append(diagnosis)
        story.append(Spacer(1, 20))
        
        # 处理建议
        suggestion = Paragraph(f"<b>处理建议:</b><br/>{report_data['suggestion']}", normal_style)
        story.append(suggestion)
        
        # 生成PDF
        doc.build(story)
        
        return report_data
    
    def generate_batch_summary_report(self, batch_results, output_dir):
        """生成批量分析汇总报告"""
        summary_data = {
            'total_images': len(batch_results),
            'high_confidence_count': sum(1 for r in batch_results if r['confidence'] >= 0.85),
            'avg_confidence': np.mean([r['confidence'] for r in batch_results]),
            'avg_area_ratio': np.mean([r['area_ratio'] for r in batch_results]),
            'severity_distribution': {},
            'crop_distribution': {},
            'disease_distribution': {}
        }
        
        # 统计分布
        for result in batch_results:
            report_data = self.prepare_report_data(result)
            
            # 严重度分布
            severity = report_data['severity']
            summary_data['severity_distribution'][severity] = \
                summary_data['severity_distribution'].get(severity, 0) + 1
        
        # 生成汇总图表
        self._generate_summary_charts(summary_data, output_dir)
        
        # 保存汇总数据
        summary_path = os.path.join(output_dir, 'batch_summary.json')
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary_data, f, ensure_ascii=False, indent=2)
        
        return summary_data
    
    def _generate_summary_charts(self, summary_data, output_dir):
        """生成汇总图表"""
        # 严重度分布饼图
        if summary_data['severity_distribution']:
            labels = list(summary_data['severity_distribution'].keys())
            sizes = list(summary_data['severity_distribution'].values())
            
            plt.figure(figsize=(10, 8))
            plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
            plt.title('严重度分布')
            plt.axis('equal')
            plt.savefig(os.path.join(output_dir, 'severity_distribution.png'), dpi=300, bbox_inches='tight')
            plt.close()


def main():
    parser = argparse.ArgumentParser(description="自动报告生成系统")
    parser.add_argument('--analysis_results', required=True, help='分析结果JSON文件路径')
    parser.add_argument('--output_dir', required=True, help='报告输出目录')
    parser.add_argument('--formats', nargs='+', default=['json', 'html', 'pdf'], 
                        choices=['json', 'html', 'pdf'], help='报告格式')
    parser.add_argument('--template_dir', help='自定义模板目录')
    
    args = parser.parse_args()
    
    # 创建报告生成器
    generator = ReportGenerator(args.template_dir)
    
    # 创建默认模板（如果不存在）
    if not os.path.exists(generator.template_dir):
        generator.create_default_templates()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载分析结果
    with open(args.analysis_results, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    # 处理单个结果或批量结果
    if isinstance(results, dict):
        # 单个结果
        results = [results]
    
    print(f"生成 {len(results)} 个报告...")
    
    # 为每个结果生成报告
    for i, result in enumerate(results):
        base_name = f"report_{i+1:03d}"
        
        for fmt in args.formats:
            if fmt == 'json':
                output_path = os.path.join(args.output_dir, f"{base_name}.json")
                generator.generate_json_report(result, output_path)
                
            elif fmt == 'html':
                output_path = os.path.join(args.output_dir, f"{base_name}.html")
                generator.generate_html_report(result, output_path)
                
            elif fmt == 'pdf':
                output_path = os.path.join(args.output_dir, f"{base_name}.pdf")
                generator.generate_pdf_report(result, output_path)
    
    # 生成批量汇总报告
    if len(results) > 1:
        generator.generate_batch_summary_report(results, args.output_dir)
    
    print(f"报告生成完成，保存在: {args.output_dir}")


if __name__ == "__main__":
    main()
