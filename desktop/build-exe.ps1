$ErrorActionPreference = 'Stop'
$env:UV_CACHE_DIR = "E:\LocalAI\models\uv-cache"
Set-Location "E:\LocalAI\desktop"

Write-Host "=== 1. 创建独立打包虚拟环境 ===" -ForegroundColor Cyan
if (-not (Test-Path ".venv")) {
  uv venv --python 3.12 .venv
}
uv pip install --python .venv\Scripts\python.exe pywebview pyinstaller pillow

Write-Host "=== 2. 生成桌面应用图标 ===" -ForegroundColor Cyan
& ".\.venv\Scripts\python.exe" make_icon.py

Write-Host "=== 3. PyInstaller 单文件无黑框打包 LocalAI-Hub.exe ===" -ForegroundColor Cyan
& ".\.venv\Scripts\pyinstaller.exe" `
  --noconfirm `
  --clean `
  --onefile `
  --windowed `
  --name "LocalAI-Hub" `
  --icon "E:\LocalAI\desktop\localai.ico" `
  --distpath "E:\LocalAI" `
  --workpath "E:\LocalAI\desktop\build" `
  --specpath "E:\LocalAI\desktop" `
  "E:\LocalAI\desktop\launcher.py"

$exePath = "E:\LocalAI\LocalAI-Hub.exe"
if (-not (Test-Path $exePath)) { throw "打包失败：未生成 $exePath" }
$sizeMb = [math]::Round((Get-Item $exePath).Length / 1MB, 2)
Write-Host "=== 打包成功: $exePath ($sizeMb MB) ===" -ForegroundColor Green

# 创建桌面快捷方式
$desktop = [Environment]::GetFolderPath("Desktop")
$lnkPath = Join-Path $desktop "LocalAI 无审查中枢.lnk"
$ws = New-Object -ComObject WScript.Shell
$sc = $ws.CreateShortcut($lnkPath)
$sc.TargetPath = $exePath
$sc.WorkingDirectory = "E:\LocalAI"
$sc.IconLocation = "E:\LocalAI\desktop\localai.ico"
$sc.Description = "LocalAI 本地无审查混合大模型 + 知识库 + 自动化中枢"
$sc.Save()
Write-Host "已创建桌面快捷方式: $lnkPath" -ForegroundColor Green
