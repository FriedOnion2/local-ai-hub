<#
.SYNOPSIS
  使用 llama.cpp 启动 MoE 混合推理引擎（RTX 5070 Ti 16GB 显存 + 64GB 内存协同调优）
.DESCRIPTION
  自动把热层（Attention / Shared / Router / KV Cache）锁定在 16GB 显存中，
  把稀疏 MoE 专家层卸载到 64GB 系统内存（-ot ".ffn_.*_exps.=CPU"），
  适合跑 30B–120B 级 MoE GGUF 模型（如 Qwen3-30B-A3B / Qwen3-Next-80B / GPT-OSS / Llama-4-Scout）。
#>
param(
  [string]$ModelPath = "",
  [string]$OllamaModel = "huihui_ai/qwen3-abliterated:14b-v2",
  [int]$CtxSize = 16384,
  [int]$CpuMoeLayers = 26,
  [int]$Threads = 14,
  [int]$Port = 8080,
  [switch]$NoMoeCpuOffload
)

$ErrorActionPreference = 'Stop'
$root = "E:\LocalAI"
$llamaServer = "$root\bin\llama.cpp\llama-server.exe"

if (-not (Test-Path $llamaServer)) {
  throw "未找到 llama-server.exe: $llamaServer"
}

# 1. 自动寻找 GGUF 文件：优先参数 -> E:\LocalAI\models\gguf\ -> 复用 Ollama 模型权重 blob
if (-not $ModelPath) {
  $ggufs = Get-ChildItem "$root\models\gguf\*.gguf" -ErrorAction SilentlyContinue | Sort-Object Length -Descending
  if ($ggufs.Count -gt 0) {
    $ModelPath = $ggufs[0].FullName
    Write-Host "自动选用 GGUF: $ModelPath" -ForegroundColor Cyan
  } else {
    # 直接读取 Ollama manifest JSON 定位 GGUF blob（支持 library / user/repo / hf.co/user/repo）
    $lastColon = $OllamaModel.LastIndexOf(":")
    if ($lastColon -gt 0) {
      $repoPart = $OllamaModel.Substring(0, $lastColon)
      $mTag = $OllamaModel.Substring($lastColon + 1)
    } else {
      $repoPart = $OllamaModel
      $mTag = "latest"
    }
    $segs = $repoPart.Split("/")
    if ($segs.Length -eq 1) {
      $manifestPath = "$root\models\ollama\manifests\registry.ollama.ai\library\$($segs[0])\$mTag"
    } elseif ($segs.Length -eq 2) {
      $manifestPath = "$root\models\ollama\manifests\registry.ollama.ai\$($segs[0])\$($segs[1])\$mTag"
    } else {
      $manifestPath = "$root\models\ollama\manifests\" + ($segs -join "\") + "\$mTag"
    }
    if (Test-Path $manifestPath) {
      $manifest = Get-Content $manifestPath -Raw | ConvertFrom-Json
      $modelLayer = $manifest.layers | Where-Object { $_.mediaType -eq "application/vnd.ollama.image.model" } | Select-Object -First 1
      if ($modelLayer) {
        $blobName = $modelLayer.digest -replace ":", "-"
        $ModelPath = "$root\models\ollama\blobs\$blobName"
        Write-Host "自动复用 Ollama 模型 $OllamaModel 的 GGUF 权重: $ModelPath" -ForegroundColor Cyan
      }
    }
  }
}

if (-not $ModelPath -or -not (Test-Path $ModelPath)) {
  throw "未找到可用的 GGUF 模型！请将 .gguf 放入 E:\LocalAI\models\gguf\ 或先用 ollama pull $OllamaModel。"
}

# 停掉旧的 llama-server
Get-Process -Name "llama-server" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 300

$modelAlias = [System.IO.Path]::GetFileNameWithoutExtension($ModelPath)
if ($modelAlias -like "sha256-*") { $modelAlias = "local-moe-hybrid" }

$argsList = @(
  "-m", $ModelPath,
  "--host", "127.0.0.1",
  "--port", "$Port",
  "-c", "$CtxSize",
  "-ngl", "99",
  "-t", "$Threads",
  "-fa", "on",
  "-ctk", "q8_0",
  "-ctv", "q8_0",
  "--jinja",
  "--alias", $modelAlias
)

if (-not $NoMoeCpuOffload) {
  # 针对 16GB 显存 + 64GB 内存甜点调优：前半部分 MoE 专家层吃满 5070 Ti GDDR7 显存，后 $CpuMoeLayers 层放内存
  if ($CpuMoeLayers -gt 0) {
    $argsList += @("--n-cpu-moe", "$CpuMoeLayers", "--load-mode", "none")
  } else {
    $argsList += @("-ot", ".ffn_.*_exps.=CPU", "--load-mode", "none")
  }
}

Write-Host "启动 llama-server MoE 混合推理 (: $Port)..." -ForegroundColor Green
Write-Host "命令: $llamaServer $($argsList -join ' ')" -ForegroundColor Gray

Start-Process -FilePath $llamaServer -ArgumentList $argsList -WindowStyle Hidden `
  -RedirectStandardOutput "$root\logs\llama-server.out.log" -RedirectStandardError "$root\logs\llama-server.err.log"

for ($i=0; $i -lt 40; $i++) {
  Start-Sleep -Milliseconds 500
  try {
    $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2 -UseBasicParsing
    if ($r.StatusCode -eq 200) {
      Write-Host "llama-server MoE 已就绪！OpenAI API: http://127.0.0.1:$Port/v1" -ForegroundColor Green
      exit 0
    }
  } catch {}
}
Write-Host "llama-server 仍在后台加载权重，可查看日志: E:\LocalAI\logs\llama-server.err.log" -ForegroundColor Yellow
