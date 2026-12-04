from typing import Any, AsyncIterator
import json
import time
import httpx
from .config import load_config


async def list_ollama_models() -> list[str]:
    cfg = load_config()
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{cfg['ollama_url']}/api/tags")
            r.raise_for_status()
            return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []


async def pick_available_chat_model(preferred: str | None = None) -> str:
    cfg = load_config()
    models = await list_ollama_models()
    candidates = [m for m in models if "embed" not in m.lower() and "bge" not in m.lower()]
    target = preferred or cfg["default_chat_model"]
    if target in candidates:
        return target
    for c in candidates:
        if target.split(":")[0] in c:
            return c
    if candidates:
        return candidates[0]
    return target


async def pick_available_embed_model(preferred: str | None = None) -> str:
    cfg = load_config()
    models = await list_ollama_models()
    target = preferred or cfg["embed_model"]
    for m in models:
        if m == target or m.startswith(target + ":"):
            return m
    for m in models:
        if any(k in m.lower() for k in ("embed", "bge", "mxbai", "nomic")):
            return m
    return target


async def embed_texts(texts: list[str], model: str | None = None) -> list[list[float]]:
    if not texts:
        return []
    cfg = load_config()
    embed_model = await pick_available_embed_model(model)
    async with httpx.AsyncClient(timeout=120.0) as client:
        r = await client.post(
            f"{cfg['ollama_url']}/api/embed",
            json={"model": embed_model, "input": texts},
        )
        r.raise_for_status()
        data = r.json()
        return data["embeddings"]


async def chat_completion(
    messages: list[dict[str, str]],
    model: str | None = None,
    backend: str = "ollama",
    temperature: float = 0.4,
    format_json: bool = False,
    think: bool = False,
) -> dict[str, Any]:
    cfg = load_config()
    if backend == "llama_server":
        payload: dict[str, Any] = {
            "model": model or "local-moe",
            "messages": messages,
            "temperature": temperature,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": think},
        }
        if format_json:
            payload["response_format"] = {"type": "json_object"}
        async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=15.0)) as client:
            r = await client.post(f"{cfg['llama_server_url']}/v1/chat/completions", json=payload)
            r.raise_for_status()
            data = r.json()
            msg = data["choices"][0]["message"]
            content = (msg.get("content") or "").strip() or (msg.get("reasoning_content") or "").strip()
            tim = data.get("timings") or {}
            tps = round(tim["predicted_per_second"], 1) if tim.get("predicted_per_second") else None
            return {"content": content, "model": data.get("model", "llama-server"), "backend": "llama_server", "tokens_per_sec": tps}

    chosen = await pick_available_chat_model(model)
    payload = {
        "model": chosen,
        "messages": messages,
        "stream": False,
        "think": think,
        "options": {"temperature": temperature},
    }
    if format_json:
        payload["format"] = "json"
    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=15.0)) as client:
        r = await client.post(f"{cfg['ollama_url']}/api/chat", json=payload)
        r.raise_for_status()
        data = r.json()
        eval_count = data.get("eval_count") or 0
        eval_dur = (data.get("eval_duration") or 0) / 1e9
        tps = round(eval_count / eval_dur, 1) if eval_dur > 0 else None
        return {
            "content": data["message"]["content"],
            "model": chosen,
            "backend": "ollama",
            "tokens_per_sec": tps,
            "eval_count": eval_count,
        }


async def chat_stream(
    messages: list[dict[str, str]],
    model: str | None = None,
    backend: str = "ollama",
    temperature: float = 0.5,
    think: bool = False,
) -> AsyncIterator[dict[str, Any]]:
    cfg = load_config()
    t0 = time.perf_counter()
    token_chunks = 0

    try:
        if backend == "llama_server":
            payload: dict[str, Any] = {
                "model": model or "local-moe",
                "messages": messages,
                "temperature": temperature,
                "stream": True,
                "chat_template_kwargs": {"enable_thinking": think},
            }
            async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0)) as client:
                async with client.stream("POST", f"{cfg['llama_server_url']}/v1/chat/completions", json=payload) as r:
                    if r.status_code == 503:
                        yield {"error": "llama-server 正在加载大模型权重，请等右上角 MoE :8080 变绿后再发（约 15-30 秒）。"}
                        return
                    r.raise_for_status()
                    used_model = "llama-server"
                    final_tps = None
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == "[DONE]":
                            break
                        try:
                            ev = json.loads(raw)
                        except Exception:
                            continue
                        used_model = ev.get("model") or used_model
                        tim = ev.get("timings")
                        if tim and tim.get("predicted_per_second"):
                            final_tps = round(tim["predicted_per_second"], 1)
                        choices = ev.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        c = delta.get("content") or ""
                        rc = delta.get("reasoning_content") or ""
                        if c or rc:
                            token_chunks += 1
                            yield {"delta": c, "reasoning": rc}
                    dt = max(0.01, time.perf_counter() - t0)
                    yield {
                        "done": True,
                        "model": used_model,
                        "tokens_per_sec": final_tps or round(token_chunks / dt, 1),
                    }
            return

        chosen = await pick_available_chat_model(model)
        payload = {
            "model": chosen,
            "messages": messages,
            "stream": True,
            "think": think,
            "options": {"temperature": temperature},
        }
        async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0)) as client:
            async with client.stream("POST", f"{cfg['ollama_url']}/api/chat", json=payload) as r:
                r.raise_for_status()
                tps = None
                async for line in r.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        ev = json.loads(line)
                    except Exception:
                        continue
                    msg = ev.get("message") or {}
                    c = msg.get("content") or ""
                    rc = msg.get("thinking") or ""
                    if c or rc:
                        token_chunks += 1
                        yield {"delta": c, "reasoning": rc}
                    if ev.get("done"):
                        ec = ev.get("eval_count") or 0
                        ed = (ev.get("eval_duration") or 0) / 1e9
                        tps = round(ec / ed, 1) if ed > 0 else None
                yield {"done": True, "model": chosen, "tokens_per_sec": tps}
    except httpx.ConnectError:
        target = "llama-server (:8080)，请先在右侧点击「🚀 一键加载」" if backend == "llama_server" else "Ollama (:11434)"
        yield {"error": f"无法连接到 {target}"}
    except httpx.HTTPStatusError as exc:
        yield {"error": f"推理引擎返回错误 HTTP {exc.response.status_code}"}
    except Exception as exc:
        yield {"error": str(exc)}


async def unload_ollama_model(model_name: str) -> bool:
    cfg = load_config()
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.post(
                f"{cfg['ollama_url']}/api/generate",
                json={"model": model_name, "keep_alive": 0},
            )
            return r.status_code == 200
    except Exception:
        return False
