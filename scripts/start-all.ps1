# LocalAI 一键启动所有本地服务（Ollama + LocalAI Hub + Open WebUI）
$ErrorActionPreference = 'Continue'
$root = "E:\LocalAI"
New-Item -ItemType Directory -Force -Path "$root\logs" | Out-Null

Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "  启动 LocalAI 混合大模型中枢 (E:\LocalAI)" -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan

# 1. 启动 Ollama (:11434)
$env:OLLAMA_MODELS = "$root\models\ollama"
$env:OLLAMA_FLASH_ATTENTION = "1"
$env:OLLAMA_KV_CACHE_TYPE = "q8_0"
$env:OLLAMA_KEEP_ALIVE = "10m"
$env:OLLAMA_HOST = "127.0.0.1:11434"
$env:OLLAMA_ORIGINS = "*"

$ollamaUp = $false
try { if ((Invoke-WebRequest "http://127.0.0.1:11434/api/tags" -TimeoutSec 2 -UseBasicParsing).StatusCode -eq 200) { $ollamaUp = $true } } catch {}
if (-not $ollamaUp) {
  Write-Host "[1/3] 启动 Ollama 推理引擎 (:11434)..." -ForegroundColor Yellow
  Start-Process -FilePath "$root\bin\ollama\ollama.exe" -ArgumentList "serve" -WindowStyle Hidden `
    -RedirectStandardOutput "$root\logs\ollama.out.log" -RedirectStandardError "$root\logs\ollama.err.log"
  Start-Sleep -Seconds 2
} else {
  Write-Host "[1/3] Ollama 已在运行 (:11434)" -ForegroundColor Green
}

# 2. 启动自研自动化 & 语音中枢 (:8787)
$hubUp = $false
try { if ((Invoke-WebRequest "http://127.0.0.1:8787/api/health" -TimeoutSec 2 -UseBasicParsing).StatusCode -eq 200) { $hubUp = $true } } catch {}
if (-not $hubUp) {
  Write-Host "[2/3] 启动 LocalAI 自动化/RAG/语音中枢 (:8787)..." -ForegroundColor Yellow
  $env:LOCAL_AI_ROOT = $root
  $env:HF_HOME = "$root\models\hf-cache"
  Start-Process -FilePath "$root\hub\.venv\Scripts\python.exe" `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8787" `
    -WorkingDirectory "$root\hub" -WindowStyle Hidden `
    -RedirectStandardOutput "$root\logs\hub.out.log" -RedirectStandardError "$root\logs\hub.err.log"
  Start-Sleep -Seconds 2
} else {
  Write-Host "[2/3] LocalAI Hub 已在运行 (:8787)" -ForegroundColor Green
}

# 3. 启动 Open WebUI (:3000) — 已自动对接 Ollama + llama-server + 本地语音 API
$webuiUp = $false
try { if ((Invoke-WebRequest "http://127.0.0.1:3000/health" -TimeoutSec 2 -UseBasicParsing).StatusCode -eq 200) { $webuiUp = $true } } catch {}
if (-not $webuiUp) {
  Write-Host "[3/3] 启动 Open WebUI (:3000)（首次初始化约需 15-30 秒）..." -ForegroundColor Yellow
  $env:DATA_DIR = "$root\open-webui\data"
  $env:HF_HOME = "$root\models\hf-cache"
  $env:OLLAMA_BASE_URL = "http://127.0.0.1:11434"
  $env:OPENAI_API_BASE_URL = "http://127.0.0.1:8080/v1"
  $env:OPENAI_API_KEY = "local-llama-cpp"
  $env:RAG_EMBEDDING_ENGINE = "ollama"
  $env:RAG_EMBEDDING_MODEL = "bge-m3"
  $env:AUDIO_STT_ENGINE = "openai"
  $env:AUDIO_STT_OPENAI_API_BASE_URL = "http://127.0.0.1:8787/v1"
  $env:AUDIO_STT_OPENAI_API_KEY = "local"
  $env:AUDIO_TTS_ENGINE = "openai"
  $env:AUDIO_TTS_OPENAI_API_BASE_URL = "http://127.0.0.1:8787/v1"
  $env:AUDIO_TTS_OPENAI_API_KEY = "local"
  $env:WEBUI_AUTH = "false"
  $env:ANONYMIZED_TELEMETRY = "false"
  $env:DO_NOT_TRACK = "true"
  $env:SCARF_NO_ANALYTICS = "true"

  Start-Process -FilePath "$root\open-webui\.venv\Scripts\open-webui.exe" `
    -ArgumentList "serve", "--host", "127.0.0.1", "--port", "3000" `
    -WorkingDirectory "$root\open-webui" -WindowStyle Hidden `
    -RedirectStandardOutput "$root\logs\open-webui.out.log" -RedirectStandardError "$root\logs\open-webui.err.log"
} else {
  Write-Host "[3/3] Open WebUI 已在运行 (:3000)" -ForegroundColor Green
}

Write-Host ""
Write-Host "访问地址：" -ForegroundColor Cyan
Write-Host "  • LocalAI 自动化/RAG/语音中枢 : http://127.0.0.1:8787" -ForegroundColor White
Write-Host "  • Open WebUI 对话与知识库     : http://127.0.0.1:3000" -ForegroundColor White
Write-Host "  • Ollama API                 : http://127.0.0.1:11434" -ForegroundColor White
Write-Host "  • 如需启动 llama.cpp MoE 引擎 : E:\LocalAI\scripts\start-llama-moe.ps1" -ForegroundColor Gray
