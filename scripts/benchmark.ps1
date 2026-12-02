# 本地模型速度与显存/内存占用基准测试
$ErrorActionPreference = 'Stop'
$prompt = "请用中文简明对比稠密大模型与 MoE 稀疏激活架构在 16GB 显存 + 64GB 内存个人工作站上的优缺点，控制在 180 字左右。"

function Bench-Ollama([string]$model) {
  Write-Host "`n>>> 测试 Ollama 模型: $model" -ForegroundColor Cyan
  $body = @{
    model = $model
    messages = @(@{ role = "user"; content = $prompt })
    stream = $false
    think = $false
    options = @{ num_predict = 128; temperature = 0.2 }
  } | ConvertTo-Json -Depth 5

  $resp = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/chat" -Method Post -Body ([System.Text.Encoding]::UTF8.GetBytes($body)) -ContentType "application/json; charset=utf-8" -TimeoutSec 180
  $genSec = [math]::Round($resp.eval_duration / 1e9, 2)
  $ppSec  = [math]::Round($resp.prompt_eval_duration / 1e9, 2)
  $tps    = if ($genSec -gt 0) { [math]::Round($resp.eval_count / $genSec, 1) } else { 0 }
  $pps    = if ($ppSec -gt 0)  { [math]::Round($resp.prompt_eval_count / $ppSec, 1) } else { 0 }

  $ps = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/ps"
  $m = $ps.models | Where-Object { $_.name -eq $model } | Select-Object -First 1
  $vramGb = if ($m) { [math]::Round($m.size_vram / 1GB, 2) } else { 0 }
  $totGb  = if ($m) { [math]::Round($m.size / 1GB, 2) } else { 0 }
  $ramGb  = [math]::Round([math]::Max(0, $totGb - $vramGb), 2)

  Write-Host ("  生成速度 : {0} tok/s ({1} tokens / {2}s)" -f $tps, $resp.eval_count, $genSec) -ForegroundColor Green
  Write-Host ("  提示处理 : {0} tok/s" -f $pps) -ForegroundColor Gray
  Write-Host ("  资源分布 : 显存 VRAM = {0} GB | 内存 RAM = {1} GB | 总计 = {2} GB" -f $vramGb, $ramGb, $totGb) -ForegroundColor Yellow

  # Unload after bench so next model gets clean 16GB VRAM
  $unload = @{ model = $model; keep_alive = 0 } | ConvertTo-Json
  Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/generate" -Method Post -Body $unload -ContentType "application/json" | Out-Null
  Start-Sleep -Seconds 2
}

$tags = (Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags").models.name
foreach ($m in @("qwen3:14b", "qwen3:30b")) {
  if ($tags -contains $m) {
    Bench-Ollama $m
  } else {
    Write-Host "跳过未安装模型: $m" -ForegroundColor DarkGray
  }
}
