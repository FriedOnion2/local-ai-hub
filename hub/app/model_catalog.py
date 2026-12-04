import asyncio
import json
from pathlib import Path
from typing import Any
import httpx

from .config import GGUF_DIR, ROOT_DIR, load_config

OLLAMA_MODELS_DIR = ROOT_DIR / "models" / "ollama"

UNCENSORED_CATALOG: list[dict[str, Any]] = [
    {
        "id": "hf.co/synthetic0x/Qwen4-35B-A3B-Heretic-GGUF:Q6_K",
        "gguf_file": "Qwen4-35B-A3B-Heretic-Q6_K.gguf",
        "title": "Qwen4-35B-A3B Heretic Q6_K（近无损综合旗舰 MoE）",
        "arch": "Qwen4 MoE 35B+PLE (3.8B激活)",
        "size_gb": 47.5,
        "fit": "16GB 显存 + 64GB 内存满血 · 1M 上下文",
        "badge": "Qwen4 近无损",
        "moe": True,
        "cpu_moe_layers": 32,
        "desc": "Qwen4 开源主力近无损 Q6_K 版 + Heretic 三轮正交去审查，综合能力、中文文采与长上下文拉满。",
    },
    {
        "id": "hf.co/bartowski/huihui-ai_Qwen3-Coder-Next-abliterated-GGUF:Q4_K_M",
        "gguf_file": "huihui-ai_Qwen3-Coder-Next-abliterated-Q4_K_M.gguf",
        "title": "Qwen3-Coder-Next 80B-A3B 无审查（代码/逆向/安全天花板）",
        "arch": "MoE 80B (3B激活)",
        "size_gb": 45.2,
        "fit": "16GB 显存 + 64GB 内存 · 30–45 tok/s",
        "badge": "80B 代码神兽",
        "moe": True,
        "cpu_moe_layers": 38,
        "desc": "80B 参数代码与工程特化无审查 MoE，仅激活 3B 参数；擅长复杂架构、脚本、逆向分析与安全审计。",
    },
    {
        "id": "hf.co/bartowski/Mistral-Small-Drummer-22B-GGUF:Q4_K_M",
        "gguf_file": "Mistral-Small-Drummer-22B-Q4_K_M.gguf",
        "title": "Mistral-Small-Drummer 22B（去 AI 味创意写作/RP 特化）",
        "arch": "Dense 22B",
        "size_gb": 12.4,
        "fit": "16GB 显存全装 · 极速无内存压力",
        "badge": "写作 / RP 特化",
        "moe": False,
        "cpu_moe_layers": 0,
        "desc": "社区口碑极佳的无审查创意写作与角色扮演特化模型，极少说教与套话，12.4GB 完整塞进 5070 Ti 显存。",
    },
    {
        "id": "huihui_ai/qwen3-abliterated:14b-v2",
        "title": "Qwen3-14B Abliterated v2（全显存轻量工具主力）",
        "arch": "Dense 14B",
        "size_gb": 9.0,
        "fit": "16GB 显存全装 · 70 tok/s",
        "badge": "极速工具",
        "moe": False,
        "cpu_moe_layers": 0,
        "desc": "9GB 全显存 70 tok/s 极速响应，适合本地语音助手、文件自动整理与后台轻负载问答。",
    },
    {
        "id": "hf.co/mradermacher/Qwen3.5-122B-A10B-abliterated-GGUF:Q3_K_S",
        "gguf_file": "Qwen3.5-122B-A10B-abliterated.Q3_K_S.gguf",
        "title": "Qwen3.5-122B-A10B 无审查（122B 硬件极限综合巨兽）",
        "arch": "MoE 122B (10B激活)",
        "size_gb": 49.3,
        "fit": "16GB 显存 + 64GB 内存极限冲顶",
        "badge": "122B 极限",
        "moe": True,
        "cpu_moe_layers": 40,
        "desc": "64GB 内存能塞进的最大参数无审查综合推理模型，10B 激活，适合极高难度综合推演。",
    },
    {
        "id": "hf.co/mradermacher/Huihui-Qwen3.8-27B-Coder390-EfficientThink-abliterated-GGUF:IQ4_XS",
        "gguf_file": "Huihui-Qwen3.8-27B-Coder390-EfficientThink-abliterated.IQ4_XS.gguf",
        "title": "Qwen3.8-27B-Coder390 EfficientThink（全显存代码思考）",
        "arch": "Dense 27B",
        "size_gb": 14.4,
        "fit": "16GB 显存全装",
        "badge": "27B 代码",
        "moe": False,
        "cpu_moe_layers": 0,
        "desc": "27B 稠密代码与高效思考特化版，刚好压进 5070 Ti 16GB 显存，不占系统内存。",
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


def get_catalog_entry(model_name: str) -> dict[str, Any] | None:
    for entry in UNCENSORED_CATALOG:
        if entry["id"] == model_name or entry.get("gguf_file") == model_name:
            return entry
    return None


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
