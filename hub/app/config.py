from pathlib import Path
import json
import os

ROOT_DIR = Path(os.environ.get("LOCAL_AI_ROOT", r"E:\LocalAI"))
HUB_DIR = ROOT_DIR / "hub"
DATA_DIR = HUB_DIR / "data"
KNOWLEDGE_DIR = ROOT_DIR / "knowledge"
INBOX_DIR = ROOT_DIR / "inbox"
GGUF_DIR = ROOT_DIR / "models" / "gguf"
HF_CACHE_DIR = ROOT_DIR / "models" / "hf-cache"
LLAMA_BIN_DIR = ROOT_DIR / "bin" / "llama.cpp"
OLLAMA_BIN_DIR = ROOT_DIR / "bin" / "ollama"
LOGS_DIR = ROOT_DIR / "logs"

for _p in [DATA_DIR, KNOWLEDGE_DIR, INBOX_DIR, GGUF_DIR, HF_CACHE_DIR, LOGS_DIR]:
    _p.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))

CONFIG_FILE = DATA_DIR / "config.json"

DEFAULT_CONFIG = {
    "ollama_url": "http://127.0.0.1:11434",
    "llama_server_url": "http://127.0.0.1:8080",
    "open_webui_url": "http://127.0.0.1:3000",
    "default_chat_model": "huihui_ai/qwen3-abliterated:14b-v2",
    "fast_utility_model": "huihui_ai/qwen3-abliterated:14b-v2",
    "default_moe_model": "huihui_ai/qwen3-abliterated:30b-a3b-instruct-2507-q4_K_M",
    "embed_model": "bge-m3",
    "watched_rag_dirs": [str(KNOWLEDGE_DIR)],
    "whisper_model": "small",
    "whisper_device": "cpu",
    "tts_engine": "local",  # "local" (offline Windows SAPI) or "edge" (online neural)
    "tts_voice_edge": "zh-CN-XiaoxiaoNeural",
    "tts_rate": 0,
    "auto_organize_inbox": False,
}


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_FILE.exists():
        try:
            saved = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            cfg.update(saved)
        except Exception:
            pass
    return cfg


def save_config(updates: dict) -> dict:
    cfg = load_config()
    cfg.update(updates)
    CONFIG_FILE.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return cfg
