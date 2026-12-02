import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from pypdf import PdfReader
from docx import Document as DocxDocument
from openpyxl import load_workbook
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from .config import DATA_DIR, KNOWLEDGE_DIR, load_config
from .llm_client import embed_texts, chat_completion

RAG_DB_PATH = DATA_DIR / "rag.db"

SUPPORTED_EXTS = {
    ".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".yaml", ".yml",
    ".py", ".js", ".ts", ".tsx", ".jsx", ".html", ".css", ".sql", ".sh", ".ps1",
    ".pdf", ".docx", ".xlsx", ".log", ".ini", ".toml", ".xml",
}


def _init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(str(RAG_DB_PATH), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            path TEXT UNIQUE NOT NULL,
            filename TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            mtime REAL NOT NULL,
            size_bytes INTEGER NOT NULL,
            chunk_count INTEGER NOT NULL,
            indexed_at REAL NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            chunk_index INTEGER NOT NULL,
            content TEXT NOT NULL,
            embedding BLOB
        );
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            content,
            content='chunks',
            content_rowid='id',
            tokenize='unicode61'
        );
        """
    )
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
            INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
        END;
        """
    )
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, content) VALUES('delete', old.id, old.content);
        END;
        """
    )
    conn.commit()
    return conn


_DB_LOCK = threading.Lock()
_CONN = _init_db()


def extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(str(path))
        pages = []
        for i, page in enumerate(reader.pages):
            txt = (page.extract_text() or "").strip()
            if txt:
                pages.append(f"[Page {i + 1}]\n{txt}")
        return "\n\n".join(pages)
    if ext == ".docx":
        doc = DocxDocument(str(path))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    if ext == ".xlsx":
        wb = load_workbook(str(path), read_only=True, data_only=True)
        out = []
        for name in wb.sheetnames:
            ws = wb[name]
            rows = []
            for row in ws.iter_rows(values_only=True):
                vals = [str(c) for c in row if c is not None and str(c).strip()]
                if vals:
                    rows.append(" | ".join(vals))
            if rows:
                out.append(f"[Sheet: {name}]\n" + "\n".join(rows[:500]))
        return "\n\n".join(out)
    # Plain text / code / markdown
    for enc in ("utf-8", "utf-8-sig", "gb18030", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except Exception:
            continue
    return ""


def chunk_text(text: str, chunk_size: int = 750, overlap: int = 120) -> list[str]:
    text = re.sub(r"\r\n?", "\n", text).strip()
    if not text:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for para in paragraphs:
        if len(buf) + len(para) + 2 <= chunk_size:
            buf = f"{buf}\n\n{para}".strip()
        else:
            if buf:
                chunks.append(buf)
            if len(para) <= chunk_size:
                tail = buf[-overlap:] if overlap and buf else ""
                buf = f"{tail}\n{para}".strip() if tail else para
            else:
                start = 0
                while start < len(para):
                    end = start + chunk_size
                    chunks.append(para[start:end])
                    start += max(1, chunk_size - overlap)
                buf = ""
    if buf:
        chunks.append(buf)
    return chunks


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


async def index_file(path: Path, force: bool = False) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTS:
        return {"status": "skipped", "path": str(path)}
    if path.stat().st_size == 0 or path.stat().st_size > 80 * 1024 * 1024:
        return {"status": "skipped_size", "path": str(path)}

    sha = _sha256_file(path)
    stat = path.stat()

    with _DB_LOCK:
        row = _CONN.execute("SELECT id, sha256 FROM documents WHERE path = ?", (str(path),)).fetchone()
        if row and row[1] == sha and not force:
            return {"status": "unchanged", "path": str(path)}

    try:
        text = extract_text(path)
    except Exception as exc:
        return {"status": "error", "path": str(path), "error": str(exc)}

    chunks = chunk_text(text)
    if not chunks:
        return {"status": "empty", "path": str(path)}

    # Embed in batches of 32 via Ollama (fallback to FTS-only if embed server offline)
    embeddings: list[bytes | None] = [None] * len(chunks)
    embed_ok = True
    try:
        all_vecs: list[list[float]] = []
        for i in range(0, len(chunks), 32):
            batch = chunks[i : i + 32]
            vecs = await embed_texts(batch)
            all_vecs.extend(vecs)
        embeddings = [np.asarray(v, dtype=np.float32).tobytes() for v in all_vecs]
    except Exception:
        embed_ok = False

    with _DB_LOCK:
        _CONN.execute("PRAGMA foreign_keys = ON;")
        _CONN.execute("DELETE FROM documents WHERE path = ?", (str(path),))
        cur = _CONN.execute(
            """
            INSERT INTO documents (path, filename, sha256, mtime, size_bytes, chunk_count, indexed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (str(path), path.name, sha, stat.st_mtime, stat.st_size, len(chunks), time.time()),
        )
        doc_id = cur.lastrowid
        _CONN.executemany(
            "INSERT INTO chunks (doc_id, chunk_index, content, embedding) VALUES (?, ?, ?, ?)",
            [(doc_id, idx, txt, emb) for idx, (txt, emb) in enumerate(zip(chunks, embeddings))],
        )
        _CONN.commit()

    return {
        "status": "indexed",
        "path": str(path),
        "chunks": len(chunks),
        "embedded": embed_ok,
    }


async def scan_directories(dirs: list[str] | None = None, force: bool = False) -> dict[str, Any]:
    cfg = load_config()
    targets = [Path(d) for d in (dirs or cfg.get("watched_rag_dirs", [str(KNOWLEDGE_DIR)]))]
    summary = {"indexed": 0, "unchanged": 0, "skipped": 0, "errors": 0, "details": []}
    seen_paths: set[str] = set()

    for root in targets:
        if not root.exists():
            continue
        for dirpath, _, filenames in os.walk(root):
            if any(part.startswith(".") or part in ("node_modules", ".venv", "__pycache__") for part in Path(dirpath).parts):
                continue
            for fn in filenames:
                p = (Path(dirpath) / fn).resolve()
                if p.suffix.lower() not in SUPPORTED_EXTS:
                    continue
                seen_paths.add(str(p))
                res = await index_file(p, force=force)
                st = res.get("status", "skipped")
                if st == "indexed":
                    summary["indexed"] += 1
                    summary["details"].append(res)
                elif st == "unchanged":
                    summary["unchanged"] += 1
                elif st == "error":
                    summary["errors"] += 1
                    summary["details"].append(res)
                else:
                    summary["skipped"] += 1

    # Prune deleted files
    with _DB_LOCK:
        _CONN.execute("PRAGMA foreign_keys = ON;")
        rows = _CONN.execute("SELECT id, path FROM documents").fetchall()
        removed = 0
        for doc_id, p in rows:
            if not Path(p).exists():
                _CONN.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
                removed += 1
        if removed:
            _CONN.commit()
    summary["removed"] = removed
    return summary


def list_documents() -> list[dict[str, Any]]:
    with _DB_LOCK:
        rows = _CONN.execute(
            "SELECT id, path, filename, size_bytes, chunk_count, indexed_at FROM documents ORDER BY indexed_at DESC"
        ).fetchall()
    return [
        {
            "id": r[0],
            "path": r[1],
            "filename": r[2],
            "size_kb": round(r[3] / 1024, 1),
            "chunks": r[4],
            "indexed_at": r[5],
        }
        for r in rows
    ]


def delete_document(doc_id: int) -> bool:
    with _DB_LOCK:
        _CONN.execute("PRAGMA foreign_keys = ON;")
        cur = _CONN.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        _CONN.commit()
        return cur.rowcount > 0


async def hybrid_search(query: str, top_k: int = 6) -> list[dict[str, Any]]:
    query = query.strip()
    if not query:
        return []

    # 1. Dense vector search
    dense_ranks: dict[int, float] = {}
    q_vec = None
    try:
        vecs = await embed_texts([query])
        if vecs:
            q_vec = np.asarray(vecs[0], dtype=np.float32)
            q_norm = np.linalg.norm(q_vec) + 1e-10
            q_vec = q_vec / q_norm
    except Exception:
        q_vec = None

    with _DB_LOCK:
        if q_vec is not None:
            rows = _CONN.execute("SELECT id, embedding FROM chunks WHERE embedding IS NOT NULL").fetchall()
            scored = []
            for cid, blob in rows:
                v = np.frombuffer(blob, dtype=np.float32)
                if v.shape == q_vec.shape:
                    sim = float(np.dot(v, q_vec) / (np.linalg.norm(v) + 1e-10))
                    scored.append((cid, sim))
            scored.sort(key=lambda x: x[1], reverse=True)
            for rank, (cid, sim) in enumerate(scored[: top_k * 3]):
                dense_ranks[cid] = 1.0 / (60 + rank + 1) + max(0.0, sim) * 0.5

        # 2. FTS5 keyword search (also works for CJK terms via LIKE fallback)
        fts_ranks: dict[int, float] = {}
        tokens = [t for t in re.findall(r"[\w\u4e00-\u9fff]+", query) if len(t) >= 2]
        if tokens:
            fts_q = " OR ".join(f'"{t}"' for t in tokens[:8])
            try:
                frows = _CONN.execute(
                    "SELECT rowid, bm25(chunks_fts) AS score FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?",
                    (fts_q, top_k * 3),
                ).fetchall()
                for rank, (cid, _) in enumerate(frows):
                    fts_ranks[cid] = 1.0 / (60 + rank + 1)
            except Exception:
                pass

            # CJK substring boost for Chinese queries where unicode61 doesn't split words
            like_pattern = f"%{tokens[0]}%"
            lrows = _CONN.execute(
                "SELECT id FROM chunks WHERE content LIKE ? LIMIT ?", (like_pattern, top_k * 2)
            ).fetchall()
            for rank, (cid,) in enumerate(lrows):
                fts_ranks[cid] = max(fts_ranks.get(cid, 0.0), 0.8 / (60 + rank + 1))

        # 3. Combine with Reciprocal Rank Fusion
        all_ids = set(dense_ranks.keys()) | set(fts_ranks.keys())
        combined = sorted(
            ((cid, dense_ranks.get(cid, 0.0) + fts_ranks.get(cid, 0.0)) for cid in all_ids),
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]

        results = []
        for cid, score in combined:
            row = _CONN.execute(
                """
                SELECT c.id, c.chunk_index, c.content, d.filename, d.path
                FROM chunks c JOIN documents d ON c.doc_id = d.id
                WHERE c.id = ?
                """,
                (cid,),
            ).fetchone()
            if row:
                results.append(
                    {
                        "chunk_id": row[0],
                        "chunk_index": row[1],
                        "content": row[2],
                        "filename": row[3],
                        "path": row[4],
                        "score": round(score, 4),
                    }
                )
    return results


async def rag_answer(question: str, model: str | None = None, backend: str = "ollama", top_k: int = 5) -> dict[str, Any]:
    hits = await hybrid_search(question, top_k=top_k)
    if not hits:
        context_block = "（本地知识库中暂无相关文档片段，请直接基于自身知识回答并提醒用户放入文档到 E:\\LocalAI\\knowledge\\）"
    else:
        context_block = "\n\n---\n\n".join(
            f"[来源 {i + 1}: {h['filename']} (片段#{h['chunk_index'] + 1})]\n{h['content']}"
            for i, h in enumerate(hits)
        )

    messages = [
        {
            "role": "system",
            "content": (
                "你是用户的本地私有知识库助手。请优先依据下方提供的本地文档片段精准回答问题，"
                "并在引用处标注 [来源 X]。如果文档中没有答案，请明确说明，不要编造。"
            ),
        },
        {
            "role": "user",
            "content": f"【检索到的本地资料】\n{context_block}\n\n【用户问题】\n{question}",
        },
    ]
    res = await chat_completion(messages, model=model, backend=backend, temperature=0.3)
    res["sources"] = hits
    return res


class _KnowledgeWatcherHandler(FileSystemEventHandler):
    def __init__(self, loop):
        self.loop = loop

    def _schedule(self, src_path: str):
        p = Path(src_path)
        if p.suffix.lower() in SUPPORTED_EXTS:
            import asyncio
            asyncio.run_coroutine_threadsafe(index_file(p), self.loop)

    def on_created(self, event):
        if not event.is_directory:
            self._schedule(event.src_path)

    def on_modified(self, event):
        if not event.is_directory:
            self._schedule(event.src_path)


_OBSERVER: Observer | None = None


def start_watcher(loop) -> None:
    global _OBSERVER
    if _OBSERVER is not None:
        return
    cfg = load_config()
    obs = Observer()
    handler = _KnowledgeWatcherHandler(loop)
    for d in cfg.get("watched_rag_dirs", [str(KNOWLEDGE_DIR)]):
        p = Path(d)
        p.mkdir(parents=True, exist_ok=True)
        obs.schedule(handler, str(p), recursive=True)
    obs.daemon = True
    obs.start()
    _OBSERVER = obs


def stop_watcher() -> None:
    global _OBSERVER
    if _OBSERVER is not None:
        _OBSERVER.stop()
        _OBSERVER.join(timeout=2)
        _OBSERVER = None
