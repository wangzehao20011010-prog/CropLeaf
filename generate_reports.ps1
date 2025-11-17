# Task4 诊断报告生成脚本
# 自动选择3张图片生成报告

Write-Host "🚀 开始生成诊断报告..." -ForegroundColor Green

# 图片在 data/cleaned/ 目录下，格式为 {class_id}_{image_id}.jpg

# 1. 类别0的图片
Write-Host "`n1️⃣ 生成报告 (类别0)..." -ForegroundColor Cyan
python tools/task4_generate_report.py --checkpoint checkpoints/task4_v2/best_model.pth --image data/cleaned/0_27417.jpg --output reports/report_1_class0.txt
if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ 报告已保存: reports/report_1_class0.txt" -ForegroundColor Green
} else {
    Write-Host "❌ 生成报告失败" -ForegroundColor Red
}

# 2. 类别10的图片
Write-Host "`n2️⃣ 生成报告 (类别10)..." -ForegroundColor Cyan
python tools/task4_generate_report.py --checkpoint checkpoints/task4_v2/best_model.pth --image data/cleaned/10_16932.jpg --output reports/report_2_class10.txt
if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ 报告已保存: reports/report_2_class10.txt" -ForegroundColor Green
} else {
    Write-Host "❌ 生成报告失败" -ForegroundColor Red
}

# 3. 类别60的图片
Write-Host "`n3️⃣ 生成报告 (类别60)..." -ForegroundColor Cyan
python tools/task4_generate_report.py --checkpoint checkpoints/task4_v2/best_model.pth --image data/cleaned/60_9244.jpg --output reports/report_3_class60.txt
if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ 报告已保存: reports/report_3_class60.txt" -ForegroundColor Green
} else {
    Write-Host "❌ 生成报告失败" -ForegroundColor Red
}

Write-Host "`n🎉 所有报告生成完成！" -ForegroundColor Green
Write-Host "📁 查看报告: dir reports\*.txt" -ForegroundColor Yellow
