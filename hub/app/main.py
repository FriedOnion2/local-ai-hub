import asyncio
import os
import subprocess
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import json
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import GGUF_DIR, HUB_DIR, KNOWLEDGE_DIR, LLAMA_BIN_DIR, LOGS_DIR, load_config, save_config
from .llm_client import chat_completion, chat_stream, unload_ollama_model
from .model_catalog import UNCENSORED_CATALOG, get_catalog_entry, get_pull_status, resolve_local_gguf, start_pull
from .organizer import apply_organize_plan, generate_organize_plan, list_history, scan_folder, undo_batch
from .rag_engine import (
    delete_document,
    hybrid_search,
    index_file,
    list_documents,
    rag_answer,
    scan_directories,
    start_watcher,
    stop_watcher,
)
from .system_monitor import get_gpu_stats, get_host_stats, get_services_status
from .voice_engine import synthesize_speech, transcribe_audio_bytes


@asynccontextmanager
async def lifespan(app: FastAPI):
    loop = asyncio.get_running_loop()
    start_watcher(loop)
    yield
    stop_watcher()


app = FastAPI(title="LocalAI Hybrid Hub", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------- Models --------------------
class ConfigUpdate(BaseModel):
    updates: dict[str, Any]


class RagQueryReq(BaseModel):
    question: str
    model: str | None = None
    backend: str = "ollama"
    top_k: int = 5


class OrganizePlanReq(BaseModel):
    target_dir: str
    categories: list[str] | None = None
    rename_files: bool = False
    model: str | None = None
    max_files: int = 40


class OrganizeApplyReq(BaseModel):
    items: list[dict[str, Any]]


class UndoReq(BaseModel):
    batch_id: str | None = None


class SpeechReq(BaseModel):
    model: str = "tts-1"
    input: str
    voice: str = "alloy"
    engine: str | None = None


class VoiceChatReq(BaseModel):
    text: str
    use_rag: bool = True
    model: str | None = None
    backend: str = "ollama"
    tts_engine: str | None = None


class LlamaLaunchReq(BaseModel):
    gguf_path: str = ""
    ollama_model: str | None = None
    ctx_size: int = 16384
    moe_cpu_offload: bool = True
    cpu_moe_layers: int = 26
    n_gpu_layers: int = 99
    threads: int = 14


class DirectChatReq(BaseModel):
    messages: list[dict[str, str]]
    model: str | None = None
    backend: str = "ollama"
    temperature: float = 0.7
    think: bool = False


class PullModelReq(BaseModel):
    model: str


# -------------------- Status & System --------------------
@app.get("/api/health")
async def health():
    return {"status": "ok", "ts": time.time()}


@app.get("/api/status")
async def status():
    return {
        "gpu": get_gpu_stats(),
        "host": get_host_stats(),
        "services": await get_services_status(),
        "config": load_config(),
        "rag_doc_count": len(list_documents()),
    }


@app.post("/api/config")
async def update_config(req: ConfigUpdate):
    return save_config(req.updates)


@app.post("/api/ollama/unload")
async def api_unload_model(model: str):
    ok = await unload_ollama_model(model)
    return {"ok": ok, "model": model}


@app.get("/api/uncensored/catalog")
async def api_uncensored_catalog():
    services = await get_services_status()
    installed_ollama = {m["name"] for m in services["ollama"]["models"]}
    installed_ggufs = {f["name"] for f in services["gguf_files"]}
    items = []
    for entry in UNCENSORED_CATALOG:
        is_inst = (
            entry["id"] in installed_ollama
            or (entry.get("gguf_file") in installed_ggufs)
            or any(
                m.startswith(entry["id"].split(":")[0]) and (":" not in entry["id"] or m == entry["id"])
                for m in installed_ollama
            )
        )
        items.append({**entry, "installed": is_inst})
    return {"catalog": items, "pull": get_pull_status()}


@app.post("/api/ollama/pull")
async def api_ollama_pull(req: PullModelReq):
    if not req.model.strip():
        raise HTTPException(400, "模型名称不能为空")
    return start_pull(req.model.strip())


@app.get("/api/ollama/pull/status")
async def api_ollama_pull_status():
    return get_pull_status()


@app.post("/api/chat")
async def api_direct_chat(req: DirectChatReq):
    try:
        return await chat_completion(
            messages=req.messages,
            model=req.model,
            backend=req.backend,
            temperature=req.temperature,
            think=req.think,
        )
    except Exception as exc:
        raise HTTPException(503, f"模型推理请求失败：{exc}")


@app.post("/api/chat/stream")
async def api_direct_chat_stream(req: DirectChatReq):
    async def event_gen():
        async for chunk in chat_stream(
            messages=req.messages,
            model=req.model,
            backend=req.backend,
            temperature=req.temperature,
            think=req.think,
        ):
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/llama/start")
async def api_start_llama_server(req: LlamaLaunchReq):
    exe = LLAMA_BIN_DIR / "llama-server.exe"
    if not exe.exists():
        raise HTTPException(404, f"llama-server.exe 不存在: {exe}")

    model_path: Path | None = None
    if req.gguf_path and req.gguf_path.strip():
        model_path = Path(req.gguf_path.strip())
    elif req.ollama_model:
        model_path = resolve_local_gguf(req.ollama_model.strip())
    if not model_path or not model_path.exists():
        raise HTTPException(404, f"未找到可用的 GGUF 模型文件: {req.gguf_path or req.ollama_model}")

    # Stop any existing llama-server
    subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    cmd = [
        str(exe),
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", "8080",
        "-c", str(req.ctx_size),
        "-ngl", str(req.n_gpu_layers),
        "-t", str(req.threads),
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--jinja",
        "--alias", req.ollama_model or model_path.stem,
    ]
    # Auto-tune MoE CPU layer split per known model if caller didn't override
    entry = get_catalog_entry(req.ollama_model or model_path.name)
    use_moe_offload = req.moe_cpu_offload
    cpu_moe_layers = req.cpu_moe_layers
    if entry is not None:
        use_moe_offload = bool(entry.get("moe", True))
        cpu_moe_layers = int(entry.get("cpu_moe_layers", req.cpu_moe_layers))

    if use_moe_offload:
        # Fill 16GB RTX 5070 Ti VRAM with hot Attention + early MoE layers, offload remaining MoE layers to 64GB RAM
        if cpu_moe_layers > 0:
            cmd.extend(["--n-cpu-moe", str(cpu_moe_layers), "--load-mode", "none"])
        else:
            cmd.extend(["-ot", r".ffn_.*_exps.=CPU", "--load-mode", "none"])

    log_file = open(LOGS_DIR / "llama-server.log", "wb")
    subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS,
    )
    return {"ok": True, "cmd": " ".join(cmd), "port": 8080, "model": str(model_path)}


@app.post("/api/system/release-vram")
async def api_release_vram():
    # 1. Kill llama-server immediately
    subprocess.run(
        ["taskkill", "/F", "/IM", "llama-server.exe"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    # 2. Unload all currently loaded Ollama models from VRAM
    services = await get_services_status()
    unloaded = []
    for m in services.get("ollama", {}).get("running", []):
        name = m.get("name")
        if name:
            await unload_ollama_model(name)
            unloaded.append(name)
    await asyncio.sleep(0.8)
    return {"ok": True, "unloaded_ollama": unloaded, "gpu": get_gpu_stats(), "host": get_host_stats()}


@app.post("/api/system/stop-all")
async def api_stop_all():
    subprocess.run(
        ["taskkill", "/F", "/IM", "llama-server.exe"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    subprocess.Popen(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", r"E:\LocalAI\scripts\stop-all.ps1"],
        creationflags=subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS,
    )
    return {"ok": True, "message": "正在停止全部本地 AI 服务并释放显存..."}


@app.post("/api/llama/stop")
async def api_stop_llama_server():
    subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {"ok": True}


# -------------------- Local RAG --------------------
@app.get("/api/rag/docs")
async def api_rag_docs():
    return {"docs": list_documents(), "knowledge_dir": str(KNOWLEDGE_DIR)}


@app.post("/api/rag/scan")
async def api_rag_scan(force: bool = False):
    return await scan_directories(force=force)


@app.post("/api/rag/upload")
async def api_rag_upload(file: UploadFile = File(...)):
    safe_name = Path(file.filename or "upload.txt").name
    dest = KNOWLEDGE_DIR / safe_name
    data = await file.read()
    dest.write_bytes(data)
    res = await index_file(dest, force=True)
    return {"saved": str(dest), "index": res}


@app.delete("/api/rag/docs/{doc_id}")
async def api_rag_delete(doc_id: int):
    return {"deleted": delete_document(doc_id)}


@app.get("/api/rag/search")
async def api_rag_search(q: str, top_k: int = 6):
    return {"query": q, "hits": await hybrid_search(q, top_k=top_k)}


@app.post("/api/rag/ask")
async def api_rag_ask(req: RagQueryReq):
    return await rag_answer(req.question, model=req.model, backend=req.backend, top_k=req.top_k)


# -------------------- File Organizer --------------------
@app.get("/api/organizer/presets")
async def api_organizer_presets():
    home = Path.home()
    return {
        "presets": [
            {"label": "桌面 (Desktop)", "path": str(home / "Desktop")},
            {"label": "下载 (Downloads)", "path": str(home / "Downloads")},
            {"label": "LocalAI 收件箱", "path": str(Path(r"E:\LocalAI\inbox"))},
        ]
    }


@app.get("/api/organizer/scan")
async def api_organizer_scan(target_dir: str):
    try:
        return {"files": scan_folder(target_dir)}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/organizer/plan")
async def api_organizer_plan(req: OrganizePlanReq):
    try:
        return await generate_organize_plan(
            target_dir=req.target_dir,
            categories=req.categories,
            rename_files=req.rename_files,
            model=req.model,
            max_files=req.max_files,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/organizer/apply")
async def api_organizer_apply(req: OrganizeApplyReq):
    return apply_organize_plan(req.items)


@app.get("/api/organizer/history")
async def api_organizer_history():
    return {"history": list_history()}


@app.post("/api/organizer/undo")
async def api_organizer_undo(req: UndoReq):
    return undo_batch(req.batch_id)


# -------------------- OpenAI-Compatible Audio API (Plugs into Open WebUI!) --------------------
@app.post("/v1/audio/transcriptions")
async def openai_transcriptions(
    file: UploadFile = File(...),
    model: str = Form("whisper-1"),
    language: str | None = Form(None),
):
    raw = await file.read()
    suffix = Path(file.filename or "audio.webm").suffix or ".webm"
    res = await asyncio.to_thread(transcribe_audio_bytes, raw, suffix, language)
    return res


@app.post("/v1/audio/speech")
async def openai_speech(req: SpeechReq):
    audio_bytes, mime = await synthesize_speech(req.input, engine=req.engine, voice=req.voice)
    return Response(content=audio_bytes, media_type=mime)


@app.post("/api/voice/chat")
async def api_voice_chat(req: VoiceChatReq):
    t0 = time.perf_counter()
    if req.use_rag:
        llm_res = await rag_answer(req.text, model=req.model, backend=req.backend, top_k=4)
    else:
        llm_res = await chat_completion(
            [
                {"role": "system", "content": "你是简洁高效的本地语音助手，请用自然口语化、精炼的中文直接回复，不要使用复杂 Markdown 符号。"},
                {"role": "user", "content": req.text},
            ],
            model=req.model,
            backend=req.backend,
            temperature=0.5,
        )
    llm_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "reply": llm_res["content"],
        "model": llm_res.get("model"),
        "tokens_per_sec": llm_res.get("tokens_per_sec"),
        "llm_ms": llm_ms,
        "sources": llm_res.get("sources", []),
    }


# -------------------- Static Web UI --------------------
STATIC_DIR = HUB_DIR / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))
