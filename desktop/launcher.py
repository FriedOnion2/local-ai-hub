import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import webview

CREATE_NO_WINDOW = 0x08000000


def resolve_root() -> Path:
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if (exe_dir / "hub").exists():
            return exe_dir
    env_root = os.environ.get("LOCAL_AI_ROOT")
    if env_root and Path(env_root).exists():
        return Path(env_root)
    return Path(r"E:\LocalAI")


ROOT = resolve_root()
LOGS = ROOT / "logs"
LOGS.mkdir(parents=True, exist_ok=True)


def is_http_up(url: str, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status < 500
    except Exception:
        return False


def start_backend_services() -> None:
    """Silently ensure Ollama (:11434), LocalAI Hub (:8787), and Open WebUI (:3000) are up."""
    # 1. Ollama
    if not is_http_up("http://127.0.0.1:11434/api/tags"):
        env = os.environ.copy()
        env.update(
            {
                "OLLAMA_MODELS": str(ROOT / "models" / "ollama"),
                "OLLAMA_FLASH_ATTENTION": "1",
                "OLLAMA_KV_CACHE_TYPE": "q8_0",
                "OLLAMA_KEEP_ALIVE": "10m",
                "OLLAMA_HOST": "127.0.0.1:11434",
                "OLLAMA_ORIGINS": "*",
            }
        )
        ollama_exe = ROOT / "bin" / "ollama" / "ollama.exe"
        if ollama_exe.exists():
            subprocess.Popen(
                [str(ollama_exe), "serve"],
                env=env,
                stdout=open(LOGS / "ollama.out.log", "ab"),
                stderr=open(LOGS / "ollama.err.log", "ab"),
                creationflags=CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS,
            )

    # 2. LocalAI Hub (:8787)
    if not is_http_up("http://127.0.0.1:8787/api/health"):
        env = os.environ.copy()
        env.update(
            {
                "LOCAL_AI_ROOT": str(ROOT),
                "HF_HOME": str(ROOT / "models" / "hf-cache"),
            }
        )
        hub_py = ROOT / "hub" / ".venv" / "Scripts" / "python.exe"
        if hub_py.exists():
            subprocess.Popen(
                [str(hub_py), "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8787"],
                cwd=str(ROOT / "hub"),
                env=env,
                stdout=open(LOGS / "hub.out.log", "ab"),
                stderr=open(LOGS / "hub.err.log", "ab"),
                creationflags=CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS,
            )

    # 3. Open WebUI (:3000)
    if not is_http_up("http://127.0.0.1:3000/health"):
        env = os.environ.copy()
        env.update(
            {
                "DATA_DIR": str(ROOT / "open-webui" / "data"),
                "HF_HOME": str(ROOT / "models" / "hf-cache"),
                "OLLAMA_BASE_URL": "http://127.0.0.1:11434",
                "OPENAI_API_BASE_URL": "http://127.0.0.1:8080/v1",
                "OPENAI_API_KEY": "local-llama-cpp",
                "RAG_EMBEDDING_ENGINE": "ollama",
                "RAG_EMBEDDING_MODEL": "bge-m3",
                "AUDIO_STT_ENGINE": "openai",
                "AUDIO_STT_OPENAI_API_BASE_URL": "http://127.0.0.1:8787/v1",
                "AUDIO_STT_OPENAI_API_KEY": "local",
                "AUDIO_TTS_ENGINE": "openai",
                "AUDIO_TTS_OPENAI_API_BASE_URL": "http://127.0.0.1:8787/v1",
                "AUDIO_TTS_OPENAI_API_KEY": "local",
                "WEBUI_AUTH": "false",
                "ANONYMIZED_TELEMETRY": "false",
                "DO_NOT_TRACK": "true",
                "SCARF_NO_ANALYTICS": "true",
            }
        )
        ow_exe = ROOT / "open-webui" / ".venv" / "Scripts" / "open-webui.exe"
        if ow_exe.exists():
            subprocess.Popen(
                [str(ow_exe), "serve", "--host", "127.0.0.1", "--port", "3000"],
                cwd=str(ROOT / "open-webui"),
                env=env,
                stdout=open(LOGS / "open-webui.out.log", "ab"),
                stderr=open(LOGS / "open-webui.err.log", "ab"),
                creationflags=CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS,
            )


SPLASH_HTML = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<style>
  body {
    margin: 0; height: 100vh; display: grid; place-items: center;
    background: radial-gradient(circle at top, #172038, #0b0f17 70%);
    color: #e6edf7; font-family: "Segoe UI", "Microsoft YaHei", sans-serif;
  }
  .box { text-align: center; }
  .logo {
    width: 72px; height: 72px; margin: 0 auto 18px; border-radius: 18px;
    background: linear-gradient(135deg, #a78bfa, #22d3ee);
    display: grid; place-items: center; font-size: 32px; font-weight: 800; color: #08101c;
    box-shadow: 0 0 36px rgba(139,92,246,.45);
  }
  h2 { margin: 0 0 8px; font-size: 20px; }
  p { margin: 0; color: #8ea0bc; font-size: 13.5px; }
  .spin {
    width: 28px; height: 28px; margin: 22px auto 0;
    border: 3px solid #253249; border-top-color: #22d3ee; border-radius: 50%;
    animation: sp 0.8s linear infinite;
  }
  @keyframes sp { to { transform: rotate(360deg); } }
</style>
</head>
<body>
  <div class="box">
    <div class="logo">AI</div>
    <h2>正在启动 LocalAI 无审查混合大模型中枢...</h2>
    <p>拉起 Ollama / 本地 RAG / 语音与无审查模型引擎 (RTX 5070 Ti + 64GB RAM)</p>
    <div class="spin"></div>
  </div>
</body>
</html>
"""


def boot_and_navigate(window: webview.Window) -> None:
    start_backend_services()
    for _ in range(60):
        if is_http_up("http://127.0.0.1:8787/api/health", timeout=1.0):
            window.load_url("http://127.0.0.1:8787")
            return
        time.sleep(0.5)
    window.load_html(
        "<body style='background:#0b0f17;color:#fca5a5;font-family:sans-serif;padding:40px'>"
        "<h2>启动 LocalAI Hub 超时</h2><p>请检查日志：E:\\LocalAI\\logs\\hub.err.log</p></body>"
    )


def main() -> None:
    win = webview.create_window(
        title="LocalAI 无审查混合大模型中枢",
        html=SPLASH_HTML,
        width=1400,
        height=900,
        min_size=(1024, 680),
        background_color="#0b0f17",
    )
    threading.Thread(target=boot_and_navigate, args=(win,), daemon=True).start()
    webview.start(gui="edgechromium")


if __name__ == "__main__":
    main()
