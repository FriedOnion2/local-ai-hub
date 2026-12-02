import asyncio
import json
from pathlib import Path
from typing import Any
import httpx

from .config import ROOT_DIR, load_config

OLLAMA_MODELS_DIR = ROOT_DIR / "models" / "ollama"

UNCENSORED_CATALOG: list[dict[str, Any]] = [
    {
        "id": "huihui_ai/qwen3-abliterated:14b-v2",
        "title": "Qwen3-14B Abliterated v2（全显存极速主力）",
        "arch": "Dense 14B",
        "size_gb": 9.3,
        "fit": "16GB 显存全装 · ~70 tok/s",
        "badge": "推荐主力",
        "moe": False,
        "desc": "中文/英文极强、低拒绝率无审查微调版，完整放入 RTX 5070 Ti 显存，日常对话/写作/RAG/整理文件飞快。",
    },
    {
        "id": "huihui_ai/qwen3-abliterated:30b-a3b-instruct-2507-q4_K_M",
        "title": "Qwen3-30B-A3B MoE Abliterated（64GB 内存协同主力）",
        "arch": "MoE 30B (3B激活)",
        "size_gb": 18.6,
        "fit": "2GB 显存 + 17GB 内存 · ~34 tok/s",
        "badge": "MoE 必装",
        "moe": True,
        "desc": "稀疏激活指令直出版（无冗余思考废话），配合 llama.cpp -ot 把专家层放 64GB 内存，高速且几乎不占显存。",
    },
    {
        "id": "hf.co/huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated-MTP-GGUF:Q4_K",
        "title": "Qwen3.6-35B-A3B MoE Abliterated（新一代大 MoE）",
        "arch": "MoE 35B (3B激活)",
        "size_gb": 20.2,
        "fit": "3GB 显存 + 18GB 内存 · 高速",
        "badge": "新一代 MoE",
        "moe": True,
        "desc": "Hugging Face 320万+下载的新一代 Qwen3.6 35B 稀疏无审查版，知识面与长文创作更强。",
    },
    {
        "id": "hf.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:UD-IQ4_XS",
        "title": "Qwen3.8-27B Abliterated（高智商全显存压缩版）",
        "arch": "Dense 27B",
        "size_gb": 13.4,
        "fit": "16GB 显存极限全装",
        "badge": "27B 旗舰",
        "moe": False,
        "desc": "470万+下载的 27B 无审查高密模型，Unsloth Dynamic IQ4_XS 刚好压进 5070 Ti 16GB 显存。",
    },
    {
        "id": "huihui_ai/qwen3-abliterated:32b-q4_K_M",
        "title": "Qwen3-32B Abliterated（强推理重型稠密）",
        "arch": "Dense 32B",
        "size_gb": 20.0,
        "fit": "14GB 显存 + 6GB 内存混合",
        "badge": "重型推理",
        "moe": False,
        "desc": "32B 稠密无审查版，复杂分析、深度写作与代码能力突出。",
    },
    {
        "id": "dolphin3:8b",
        "title": "Dolphin 3.0 8B（超轻量极速无审查）",
        "arch": "Dense 8B",
        "size_gb": 4.9,
        "fit": "5GB 显存 · 120+ tok/s",
        "badge": "超轻极速",
        "moe": False,
        "desc": "经典 Dolphin 无审查系列，显存占用极低，适合边打游戏边开后台语音/杂活助手。",
    },
    {
        "id": "dolphin-mixtral:8x7b",
        "title": "Dolphin Mixtral 8x7B MoE（47B 经典无审查）",
        "arch": "MoE 47B (13B激活)",
        "size_gb": 26.4,
        "fit": "吃满 16GB 显存 + 64GB 内存",
        "badge": "47B MoE",
        "moe": True,
        "desc": "经典 8x7B 无审查创意写作 MoE，充分利用 64GB 大内存优势。",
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
        # e.g. hf.co/owner/repo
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
