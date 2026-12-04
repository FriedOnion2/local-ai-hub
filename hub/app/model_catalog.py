import asyncio
import json
from pathlib import Path
from typing import Any
import httpx

from .config import GGUF_DIR, ROOT_DIR, load_config

OLLAMA_MODELS_DIR = ROOT_DIR / "models" / "ollama"

UNCENSORED_CATALOG: list[dict[str, Any]] = [
    {
        "id": "hf.co/synthetic0x/Qwen4-35B-A3B-Heretic-GGUF:Q4_K_M",
        "gguf_file": "Qwen4-35B-A3B-Heretic-Q4_K_M.gguf",
        "title": "Qwen4-35B-A3B Heretic 无审查（最新 Qwen4 旗舰 MoE）",
        "arch": "Qwen4 MoE 35B+PLE (3.8B激活)",
        "size_gb": 33.5,
        "fit": "16GB 显存 + 64GB 内存绝配 · 1M 上下文",
        "badge": "Qwen4 旗舰",
        "moe": True,
        "desc": "最新 Qwen4 开源主力，采用 Heretic 去审查 + imatrix 校准量化，热层锁 5070 Ti 显存、专家与 PLE 层放 64GB 内存，全面替代旧版 Qwen3 30B。",
    },
    {
        "id": "huihui_ai/qwen3-abliterated:14b-v2",
        "title": "Qwen3-14B Abliterated v2（全显存极速轻主力）",
        "arch": "Dense 14B",
        "size_gb": 9.0,
        "fit": "16GB 显存全装 · ~70 tok/s",
        "badge": "极速日常",
        "moe": False,
        "desc": "完整装进 5070 Ti 显存，70 tok/s 毫秒级响应，适合语音助手、文件自动整理和日常轻量任务。",
    },
    {
        "id": "hf.co/kitaniai/Qwen4-35B-A3B-Uncensored-GGUF:Q4_K_M",
        "gguf_file": "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
        "title": "Qwen4-35B-A3B Uncensored (KitaniAI 版)",
        "arch": "Qwen4 MoE 35B+PLE (3.8B激活)",
        "size_gb": 33.6,
        "fit": "16GB 显存 + 64GB 内存 · 1M 上下文",
        "badge": "Qwen4 备选",
        "moe": True,
        "desc": "社区高人气 KitaniAI 制作的 Qwen4-35B-A3B 无审查版，适合作为 Heretic 版本的备选风格。",
    },
    {
        "id": "hf.co/synthetic0x/Qwen4-35B-A3B-Heretic-GGUF:IQ3_M",
        "gguf_file": "Qwen4-35B-A3B-Heretic-IQ3_M.gguf",
        "title": "Qwen4-35B-A3B Heretic IQ3_M（省内存轻量版）",
        "arch": "Qwen4 MoE 35B+PLE (3.8B激活)",
        "size_gb": 25.8,
        "fit": "16GB 显存 + 26GB 内存",
        "badge": "Qwen4 轻量",
        "moe": True,
        "desc": "相比 Q4_K_M 节省约 8GB 内存占用，适合同时开多个大型应用或游戏时运行 Qwen4。",
    },
    {
        "id": "hf.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:UD-IQ4_XS",
        "title": "Qwen3.8-27B Abliterated（27B 全显存高密版）",
        "arch": "Dense 27B",
        "size_gb": 13.4,
        "fit": "16GB 显存极限全装",
        "badge": "27B 稠密",
        "moe": False,
        "desc": "Unsloth Dynamic IQ4_XS 刚好压进 5070 Ti 16GB 显存的 27B 无审查稠密模型。",
    },
    {
        "id": "dolphin3:8b",
        "title": "Dolphin 3.0 8B（超轻量极速无审查）",
        "arch": "Dense 8B",
        "size_gb": 4.9,
        "fit": "5GB 显存 · 120+ tok/s",
        "badge": "超轻极速",
        "moe": False,
        "desc": "经典 Dolphin 无审查系列，显存占用极低，适合边打游戏边开后台语音助手。",
    },
]

_PULL_STATE: dict[str, Any] = {
    "active": False,
    "model": None,
    "status": "idle",
    "percent": 0,
    "completed_gb": 0.0,
    "total_gb": 0.0,
    "error": None,
}
_PULL_TASK: asyncio.Task | None = None


def resolve_local_gguf(model_name: str) -> Path | None:
    """Resolve either a direct GGUF filename in E:\\LocalAI\\models\\gguf or an Ollama manifest blob."""
    direct = GGUF_DIR / model_name
    if direct.is_file():
        return direct
    for entry in UNCENSORED_CATALOG:
        if entry["id"] == model_name and entry.get("gguf_file"):
            cand = GGUF_DIR / entry["gguf_file"]
            if cand.is_file():
                return cand
    return resolve_ollama_gguf_blob(model_name)


def resolve_ollama_gguf_blob(model_name: str) -> Path | None:
    """Resolve an Ollama model name (library, namespace/name, or hf.co/user/repo) to its GGUF blob."""
    if ":" in model_name:
        repo_part, tag = model_name.rsplit(":", 1)
    else:
        repo_part, tag = model_name, "latest"

    segments = repo_part.split("/")
    if len(segments) == 1:
        manifest_path = OLLAMA_MODELS_DIR / "manifests" / "registry.ollama.ai" / "library" / segments[0] / tag
    elif len(segments) == 2:
        manifest_path = OLLAMA_MODELS_DIR / "manifests" / "registry.ollama.ai" / segments[0] / segments[1] / tag
    else:
        manifest_path = OLLAMA_MODELS_DIR / "manifests" / Path(*segments) / tag

    if not manifest_path.exists():
        return None

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for layer in manifest.get("layers", []):
            if layer.get("mediaType") == "application/vnd.ollama.image.model":
                digest = layer["digest"].replace(":", "-")
                blob = OLLAMA_MODELS_DIR / "blobs" / digest
                if blob.exists():
                    return blob
    except Exception:
        return None
    return None


def get_pull_status() -> dict[str, Any]:
    return dict(_PULL_STATE)


async def _run_pull(model_name: str) -> None:
    global _PULL_STATE
    cfg = load_config()
    _PULL_STATE = {
        "active": True,
        "model": model_name,
        "status": "connecting",
        "percent": 0,
        "completed_gb": 0.0,
        "total_gb": 0.0,
        "error": None,
    }
    try:
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream(
                "POST",
                f"{cfg['ollama_url']}/api/pull",
                json={"model": model_name, "stream": True},
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        ev = json.loads(line)
                    except Exception:
                        continue
                    if "error" in ev:
                        raise RuntimeError(ev["error"])
                    status = ev.get("status", "pulling")
                    total = ev.get("total") or 0
                    completed = ev.get("completed") or 0
                    pct = int(completed * 100 / total) if total > 0 else _PULL_STATE["percent"]
                    _PULL_STATE.update(
                        {
                            "status": status,
                            "percent": 100 if status == "success" else min(99, pct),
                            "completed_gb": round(completed / (1024**3), 2) if total else _PULL_STATE["completed_gb"],
                            "total_gb": round(total / (1024**3), 2) if total else _PULL_STATE["total_gb"],
                        }
                    )
        _PULL_STATE["active"] = False
        _PULL_STATE["status"] = "success"
        _PULL_STATE["percent"] = 100
    except Exception as exc:
        _PULL_STATE["active"] = False
        _PULL_STATE["status"] = "error"
        _PULL_STATE["error"] = str(exc)


def start_pull(model_name: str) -> dict[str, Any]:
    global _PULL_TASK
    if _PULL_STATE.get("active"):
        return {"started": False, "message": f"正在下载 {_PULL_STATE['model']}，请等待当前任务完成。"}
    _PULL_TASK = asyncio.create_task(_run_pull(model_name.strip()))
    return {"started": True, "model": model_name.strip()}
