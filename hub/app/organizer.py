import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from .config import DATA_DIR, load_config
from .llm_client import chat_completion
from .rag_engine import extract_text

HISTORY_FILE = DATA_DIR / "organizer_history.json"

FORBIDDEN_PREFIXES = [
    r"c:\windows",
    r"c:\program files",
    r"c:\program files (x86)",
    r"c:\programdata",
    r"e:\localai\bin",
    r"e:\localai\hub",
    r"e:\localai\models",
    r"e:\localai\open-webui",
    r"e:\localai\scripts",
    r"e:\localai\logs",
    r"e:\localai\knowledge",
]

DEFAULT_CATEGORIES = [
    "工作文档",
    "财务与票据",
    "学习与资料",
    "代码与项目",
    "图片与截图",
    "音视频媒体",
    "安装包与压缩包",
    "临时归档",
]


def _validate_target_dir(target_dir: str) -> Path:
    p = Path(target_dir).expanduser().resolve()
    if not p.exists() or not p.is_dir():
        raise ValueError(f"目录不存在: {p}")
    low = str(p).lower()
    for bad in FORBIDDEN_PREFIXES:
        if low == bad or low.startswith(bad + "\\"):
            raise ValueError(f"出于安全保护，禁止直接整理系统或核心目录: {p}")
    if len(p.parts) <= 1:
        raise ValueError("出于安全保护，禁止直接整理磁盘根目录，请选择具体子目录。")
    return p


def _preview_file(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in {".txt", ".md", ".pdf", ".docx", ".csv", ".json", ".py", ".log"}:
        try:
            txt = extract_text(path)
            return re.sub(r"\s+", " ", txt)[:450]
        except Exception:
            return ""
    return ""


def scan_folder(target_dir: str, max_files: int = 60) -> list[dict[str, Any]]:
    root = _validate_target_dir(target_dir)
    items = []
    for entry in sorted(root.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not entry.is_file():
            continue
        if entry.name.startswith(".") or entry.name.lower() in ("desktop.ini", "thumbs.db"):
            continue
        st = entry.stat()
        items.append(
            {
                "name": entry.name,
                "path": str(entry),
                "ext": entry.suffix.lower(),
                "size_kb": round(st.st_size / 1024, 1),
                "modified": time.strftime("%Y-%m-%d", time.localtime(st.st_mtime)),
                "preview": _preview_file(entry),
            }
        )
        if len(items) >= max_files:
            break
    return items


async def generate_organize_plan(
    target_dir: str,
    categories: list[str] | None = None,
    rename_files: bool = False,
    model: str | None = None,
    max_files: int = 40,
) -> dict[str, Any]:
    root = _validate_target_dir(target_dir)
    files = scan_folder(str(root), max_files=max_files)
    if not files:
        return {"target_dir": str(root), "plan": [], "message": "该目录顶层没有需要整理的散落文件。"}

    cats = categories or DEFAULT_CATEGORIES
    cfg = load_config()
    chosen_model = model or cfg.get("fast_utility_model")

    prompt_items = [
        {
            "name": f["name"],
            "ext": f["ext"],
            "size_kb": f["size_kb"],
            "modified": f["modified"],
            "preview": f["preview"][:240],
        }
        for f in files
    ]

    rename_rule = (
        "若原文件名杂乱无意义，可给出更清晰的新文件名（保留原扩展名）；否则保持原文件名。"
        if rename_files
        else "严格保持原文件名不变，new_name 必须等于原 name。"
    )

    messages = [
        {
            "role": "system",
            "content": (
                "你是一个严谨的本地文件整理专家。根据文件名、类型和内容预览，为每个文件分配最合适的分类子文件夹。\n"
                f"可选分类：{json.dumps(cats, ensure_ascii=False)}\n"
                f"{rename_rule}\n"
                "必须只输出合法 JSON，格式为：{\"items\": [{\"name\": \"原文件名\", \"category\": \"分类名\", \"new_name\": \"新文件名\", \"reason\": \"简短中文理由\"}]}"
            ),
        },
        {
            "role": "user",
            "content": f"请为以下 {len(prompt_items)} 个文件生成整理方案：\n{json.dumps(prompt_items, ensure_ascii=False)}",
        },
    ]

    res = await chat_completion(messages, model=chosen_model, temperature=0.1, format_json=True)
    raw = res["content"]

    parsed_map: dict[str, dict[str, str]] = {}
    try:
        # Strip possible <think> blocks from reasoning models
        cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
        m = re.search(r"\{.*\}", cleaned, flags=re.S)
        data = json.loads(m.group(0) if m else cleaned)
        for it in data.get("items", []):
            if "name" in it:
                parsed_map[it["name"]] = it
    except Exception:
        parsed_map = {}

    plan = []
    for f in files:
        ai = parsed_map.get(f["name"], {})
        cat = _sanitize_segment(ai.get("category") or _fallback_category(f["ext"]))
        new_name = _sanitize_filename(ai.get("new_name") or f["name"], f["ext"]) if rename_files else f["name"]
        dst = root / cat / new_name
        plan.append(
            {
                "src": f["path"],
                "name": f["name"],
                "category": cat,
                "new_name": new_name,
                "dst": str(dst),
                "size_kb": f["size_kb"],
                "reason": ai.get("reason") or "按文件类型归类",
                "selected": True,
            }
        )

    return {
        "target_dir": str(root),
        "model": res.get("model"),
        "tokens_per_sec": res.get("tokens_per_sec"),
        "plan": plan,
    }


def _sanitize_segment(name: str) -> str:
    clean = re.sub(r'[<>:"/\\|?*]', "_", name).strip().strip(".")
    return clean or "未分类"


def _sanitize_filename(name: str, orig_ext: str) -> str:
    clean = _sanitize_segment(name)
    if orig_ext and not clean.lower().endswith(orig_ext.lower()):
        clean = clean + orig_ext
    return clean


def _fallback_category(ext: str) -> str:
    if ext in {".pdf", ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx", ".txt", ".md"}:
        return "工作文档"
    if ext in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".svg"}:
        return "图片与截图"
    if ext in {".mp4", ".mkv", ".mov", ".mp3", ".wav", ".flac"}:
        return "音视频媒体"
    if ext in {".exe", ".msi", ".zip", ".7z", ".rar", ".iso", ".ipa", ".apk"}:
        return "安装包与压缩包"
    if ext in {".py", ".js", ".ts", ".json", ".yaml", ".yml", ".html", ".css", ".sql"}:
        return "代码与项目"
    return "临时归档"


def _load_history() -> list[dict[str, Any]]:
    if not HISTORY_FILE.exists():
        return []
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_history(history: list[dict[str, Any]]) -> None:
    HISTORY_FILE.write_text(json.dumps(history[-50:], ensure_ascii=False, indent=2), encoding="utf-8")


def apply_organize_plan(items: list[dict[str, Any]]) -> dict[str, Any]:
    moved = []
    errors = []
    batch_id = str(uuid.uuid4())[:8]

    for it in items:
        if not it.get("selected", True):
            continue
        src = Path(it["src"]).resolve()
        dst = Path(it["dst"]).resolve()
        try:
            _validate_target_dir(str(src.parent))
            if not src.exists():
                errors.append({"src": str(src), "error": "源文件已不存在"})
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            final_dst = dst
            idx = 1
            while final_dst.exists():
                final_dst = dst.with_stem(f"{dst.stem}_{idx}")
                idx += 1
            shutil.move(str(src), str(final_dst))
            moved.append({"src": str(src), "dst": str(final_dst)})
        except Exception as exc:
            errors.append({"src": str(src), "error": str(exc)})

    if moved:
        history = _load_history()
        history.append(
            {
                "batch_id": batch_id,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "count": len(moved),
                "moves": moved,
                "undone": False,
            }
        )
        _save_history(history)

    return {"batch_id": batch_id, "moved_count": len(moved), "errors": errors, "moved": moved}


def list_history() -> list[dict[str, Any]]:
    return list(reversed(_load_history()))


def undo_batch(batch_id: str | None = None) -> dict[str, Any]:
    history = _load_history()
    target = None
    for entry in reversed(history):
        if entry.get("undone"):
            continue
        if batch_id is None or entry["batch_id"] == batch_id:
            target = entry
            break
    if not target:
        return {"ok": False, "message": "没有可撤销的整理记录。"}

    restored = 0
    errors = []
    for mv in reversed(target["moves"]):
        src = Path(mv["src"])
        dst = Path(mv["dst"])
        try:
            if dst.exists():
                src.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(dst), str(src))
                restored += 1
                # Remove empty category folder if now empty
                try:
                    if dst.parent.exists() and not any(dst.parent.iterdir()):
                        dst.parent.rmdir()
                except Exception:
                    pass
        except Exception as exc:
            errors.append({"dst": str(dst), "error": str(exc)})

    target["undone"] = True
    _save_history(history)
    return {"ok": True, "batch_id": target["batch_id"], "restored": restored, "errors": errors}
