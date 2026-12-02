# 优雅停止所有 LocalAI 服务并释放全部显存与内存
Write-Host "正在停止 LocalAI 相关服务..." -ForegroundColor Yellow

# Stop llama-server
taskkill /F /IM llama-server.exe 2>$null | Out-Null

# Stop Hub & Open WebUI (filter by E:\LocalAI path)
Get-CimInstance Win32_Process | Where-Object {
  $_.ProcessId -ne $PID -and
  ($_.Name -match "python|open-webui") -and
  ($_.CommandLine -like "*E:\LocalAI\hub*" -or $_.CommandLine -like "*E:\LocalAI\open-webui*")
} | ForEach-Object {
  Write-Host "  停止进程 PID=$($_.ProcessId): $($_.Name)"
  Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}

# Stop Ollama
taskkill /F /IM ollama.exe 2>$null | Out-Null

Write-Host "所有 LocalAI 服务已停止，显存与内存已释放。" -ForegroundColor Green
