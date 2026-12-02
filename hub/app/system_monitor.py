import subprocess
import httpx
import psutil
from .config import load_config, GGUF_DIR, ROOT_DIR


def get_gpu_stats() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        ).strip()
        if not out:
            return {"available": False}
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "available": True,
            "name": parts[0],
            "vram_total_mb": int(float(parts[1])),
            "vram_used_mb": int(float(parts[2])),
            "vram_free_mb": int(float(parts[3])),
            "gpu_util_pct": int(float(parts[4])),
            "temp_c": int(float(parts[5])),
            "power_w": float(parts[6]) if parts[6] not in ("", "[N/A]") else None,
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def get_host_stats() -> dict:
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage(str(ROOT_DIR.anchor or "E:\\"))
    return {
        "cpu_pct": psutil.cpu_percent(interval=0.1),
        "cpu_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / (1024**3), 1),
        "ram_used_gb": round(vm.used / (1024**3), 1),
        "ram_free_gb": round(vm.available / (1024**3), 1),
        "ram_pct": vm.percent,
        "disk_root": str(ROOT_DIR.anchor or "E:\\"),
        "disk_free_gb": round(disk.free / (1024**3), 1),
        "disk_total_gb": round(disk.total / (1024**3), 1),
    }


async def get_services_status() -> dict:
    cfg = load_config()
    result = {
        "ollama": {"online": False, "models": [], "running": []},
        "llama_server": {"online": False, "models": []},
        "open_webui": {"online": False, "url": cfg["open_webui_url"]},
        "gguf_files": [
            {"name": p.name, "size_gb": round(p.stat().st_size / (1024**3), 2), "path": str(p)}
            for p in sorted(GGUF_DIR.glob("*.gguf"))
        ],
    }

    async with httpx.AsyncClient(timeout=2.5) as client:
        # Ollama tags + ps
        try:
            r = await client.get(f"{cfg['ollama_url']}/api/tags")
            if r.status_code == 200:
                result["ollama"]["online"] = True
                result["ollama"]["models"] = [
                    {
                        "name": m["name"],
                        "size_gb": round(m.get("size", 0) / (1024**3), 2),
                        "family": m.get("details", {}).get("family", ""),
                        "params": m.get("details", {}).get("parameter_size", ""),
                        "quant": m.get("details", {}).get("quantization_level", ""),
                    }
                    for m in r.json().get("models", [])
                ]
            rps = await client.get(f"{cfg['ollama_url']}/api/ps")
            if rps.status_code == 200:
                result["ollama"]["running"] = [
                    {
                        "name": m["name"],
                        "size_vram_gb": round(m.get("size_vram", 0) / (1024**3), 2),
                        "size_total_gb": round(m.get("size", 0) / (1024**3), 2),
                        "expires_at": m.get("expires_at", ""),
                    }
                    for m in rps.json().get("models", [])
                ]
        except Exception:
            pass

        # llama-server
        try:
            r = await client.get(f"{cfg['llama_server_url']}/v1/models")
            if r.status_code == 200:
                result["llama_server"]["online"] = True
                result["llama_server"]["models"] = [m.get("id", "llama-moe") for m in r.json().get("data", [])]
        except Exception:
            pass

        # Open WebUI
        try:
            r = await client.get(f"{cfg['open_webui_url']}/health")
            if r.status_code < 500:
                result["open_webui"]["online"] = True
        except Exception:
            pass

    return result
