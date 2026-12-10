#!/usr/bin/env python3
"""
MemGate-MCP：生产级零显存 Agent 长期记忆中心
特性：
- 双模式：stdio（本地） / streamable-http（跨机共享 + Bearer 鉴权 + 同端口 REST API）
- 混合检索：纯 CPU ONNX (BAAI/bge-small-zh-v1.5) + 中英 BM25 + RRF 融合 + 时间衰减/热度/置顶
- 安全兜底：写入前语义防重 + 软删除 + 变更审计日志 + 一键回滚 + v2 错题本自动采集 + TTL 过期
"""

import argparse
import asyncio
import hmac
import json
import math
import os
import re
import sqlite3
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np
import uvicorn
from mcp.server.mcpserver import MCPServer  # mcp 2.x：FastMCP 已改名 MCPServer（mcp<2 用 from mcp.server.fastmcp import FastMCP）
from openai import OpenAI
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

# ================== 环境变量配置 ==================
DATA_DIR = Path(os.environ.get("MEMORY_DATA_DIR", Path.home() / ".local/share/memgate-mcp"))
DB_PATH = Path(os.environ.get("MEMORY_DB_PATH", DATA_DIR / "memory.db"))
BAD_CASE_PATH = Path(os.environ.get("MEMORY_BAD_CASES", DATA_DIR / "bad_cases.jsonl"))

LLM_BASE_URL = os.environ.get("MEMORY_LLM_URL", "http://127.0.0.1:8091/v1")
LLM_MODEL = os.environ.get("MEMORY_LLM_MODEL", "memory-agent-0.8b")
LLM_API_KEY = os.environ.get("MEMORY_LLM_KEY", "EMPTY")

EMBED_MODEL = os.environ.get("MEMORY_EMBED_MODEL", "BAAI/bge-small-zh-v1.5")
DISABLE_EMBED = os.environ.get("MEMORY_DISABLE_EMBED", "0") == "1"
DEDUP_THRESHOLD = float(os.environ.get("MEMORY_DEDUP_THRESHOLD", "0.92"))
HALF_LIFE_DAYS = float(os.environ.get("MEMORY_HALF_LIFE_DAYS", "60.0"))

HTTP_HOST = os.environ.get("MEMORY_HTTP_HOST", "0.0.0.0")
HTTP_PORT = int(os.environ.get("MEMORY_HTTP_PORT", "8092"))
AUTH_TOKEN = os.environ.get("MEMORY_AUTH_TOKEN", "")  # 跨机 HTTP 模式强烈建议设置

# 严格与 0.8B 微调阶段保持一致
SYSTEM_PROMPT = """你是 Agent 长期记忆管理器。根据【已有记忆】和【最新对话】，判断需要执行的记忆操作，严格只输出紧凑 JSON：{"ops":[...]}
操作格式（严格区分字段）：
- 新增：{"action":"ADD","type":"preference|fact|project|constraint","content":"原子事实","confidence":0.95}（禁止包含 target_id）
- 更新：{"action":"UPDATE","target_id":"已有id","type":"preference|fact|project|constraint","content":"更新后的原子事实","confidence":0.95}
- 删除：{"action":"DELETE","target_id":"已有id"}
规则：
1. 仅记录对未来长期有用的用户本人稳定事实、偏好、项目进展或明确约束；
2. 闲聊、翻译查词、一次性报错、假设讨论、或帮朋友/同事代问的信息一律不记，输出 {"ops":[]}；
3. 若新信息更新或推翻了【已有记忆】，必须用 UPDATE/DELETE 并写明更新后的新内容，禁止重复 ADD。"""

MEMORY_SCHEMA = {
    "type": "object",
    "properties": {
        "ops": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["ADD", "UPDATE", "DELETE"]},
                    "target_id": {"type": "string"},
                    "type": {"type": "string", "enum": ["preference", "fact", "project", "constraint"]},
                    "content": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["action"],
            },
        }
    },
    "required": ["ops"],
}


# ================== 纯 CPU 向量编码器（可优雅降级） ==================
class LocalEmbedder:
    """基于 fastembed ONNX Runtime 的纯 CPU 向量器，懒加载 + 失败自动降级"""

    def __init__(self, model_name: str, disabled: bool = False):
        self.model_name = model_name
        self.disabled = disabled
        self._model = None
        self._failed = False
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> bool:
        if self.disabled or self._failed:
            return False
        if self._model is not None:
            return True
        with self._lock:
            if self._model is not None:
                return True
            if self._failed:
                return False
            try:
                from fastembed import TextEmbedding

                print(f"[memgate] Loading CPU ONNX embedding model: {self.model_name}", file=sys.stderr)
                self._model = TextEmbedding(model_name=self.model_name)
                return True
            except Exception as e:
                print(f"[memgate] Embedding disabled (fallback to BM25 only): {e}", file=sys.stderr)
                self._failed = True
                return False

    @property
    def available(self) -> bool:
        return self._ensure_loaded()

    def encode(self, text: str, is_query: bool = False) -> Optional[np.ndarray]:
        if not text or not self._ensure_loaded():
            return None
        # BGE 中文检索官方推荐查询前缀，提升短问句召回
        inp = f"为这个句子生成表示以用于检索相关文章：{text}" if (is_query and "bge-" in self.model_name.lower()) else text
        try:
            with self._lock:
                vec = next(self._model.embed([inp]))
            arr = np.asarray(vec, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 1e-12:
                arr = arr / norm
            return arr
        except Exception as e:
            print(f"[memgate] Embed encode error: {e}", file=sys.stderr)
            return None

    @staticmethod
    def to_blob(vec: Optional[np.ndarray]) -> Optional[bytes]:
        return vec.astype(np.float32).tobytes() if vec is not None else None

    @staticmethod
    def from_blob(blob: Optional[bytes]) -> Optional[np.ndarray]:
        if not blob:
            return None
        return np.frombuffer(blob, dtype=np.float32)


def tokenize_mixed(text: str) -> list[str]:
    """中英混合分词：英文/数字/代码标识符按词切分，中文按 Bigram 切分"""
    text = (text or "").lower()
    tokens = re.findall(r"[a-z0-9_.\-/]+", text)
    for seg in re.findall(r"[一-鿿]+", text):
        if len(seg) == 1:
            tokens.append(seg)
        else:
            tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return tokens


# ================== 核心记忆存储引擎 ==================
class MemoryStore:
    def __init__(self, db_path: Path, embedder: LocalEmbedder):
        self.db_path = db_path
        self.embedder = embedder
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    mem_type TEXT NOT NULL DEFAULT 'fact',
                    content TEXT NOT NULL,
                    confidence REAL DEFAULT 0.9,
                    embedding BLOB,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    access_count INTEGER NOT NULL DEFAULT 0,
                    is_deleted INTEGER NOT NULL DEFAULT 0,
                    expires_at REAL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    last_accessed_at REAL NOT NULL
                );
                """
            )
            # 兼容从早期单文件版本平滑升级
            existing_cols = {r["name"] for r in conn.execute("PRAGMA table_info(memories)").fetchall()}
            migrations = [
                ("embedding", "BLOB"),
                ("pinned", "INTEGER NOT NULL DEFAULT 0"),
                ("access_count", "INTEGER NOT NULL DEFAULT 0"),
                ("is_deleted", "INTEGER NOT NULL DEFAULT 0"),
                ("expires_at", "REAL"),
                ("last_accessed_at", "REAL NOT NULL DEFAULT 0"),
            ]
            for col, ddl in migrations:
                if col not in existing_cols:
                    conn.execute(f"ALTER TABLE memories ADD COLUMN {col} {ddl};")

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_mem_proj_active ON memories(project_id, is_deleted, updated_at DESC);"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_id INTEGER NOT NULL,
                    project_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    old_content TEXT,
                    new_content TEXT,
                    trigger_dialog TEXT,
                    llm_input TEXT,
                    llm_output TEXT,
                    created_at REAL NOT NULL
                );
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_hist_proj ON memory_history(project_id, id DESC);")

    def _active_rows(self, conn: sqlite3.Connection, project_ids: list[str], include_embedding: bool = False) -> list[dict]:
        now = time.time()
        placeholders = ",".join("?" for _ in project_ids)
        cols = (
            "id, project_id, mem_type, content, confidence, pinned, access_count, expires_at, created_at, updated_at, last_accessed_at"
            + (", embedding" if include_embedding else "")
        )
        rows = conn.execute(
            f"""
            SELECT {cols} FROM memories
            WHERE project_id IN ({placeholders})
              AND is_deleted = 0
              AND (expires_at IS NULL OR expires_at > ?)
            ORDER BY pinned DESC, updated_at DESC
            """,
            [*project_ids, now],
        ).fetchall()
        return [dict(r) for r in rows]

    def backfill_embeddings(self, limit: int = 500) -> int:
        """为缺少向量的历史记忆补算 ONNX Embedding"""
        if not self.embedder.available:
            return 0
        updated = 0
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, content FROM memories WHERE is_deleted = 0 AND embedding IS NULL LIMIT ?",
                (limit,),
            ).fetchall()
            for r in rows:
                vec = self.embedder.encode(r["content"], is_query=False)
                if vec is not None:
                    conn.execute("UPDATE memories SET embedding = ? WHERE id = ?", (self.embedder.to_blob(vec), r["id"]))
                    updated += 1
        return updated

    def search(
        self,
        query: str,
        project_ids: list[str],
        top_k: int = 8,
        pad_recent: bool = False,
        touch_access: bool = False,
    ) -> list[dict]:
        """混合检索：BM25 + CPU 向量余弦相似度 -> RRF 融合 + 时间衰减 + 访问热度 + 置顶加成"""
        with self._connect() as conn:
            rows = self._active_rows(conn, project_ids, include_embedding=True)
        if not rows:
            return []

        now = time.time()
        n = len(rows)

        # 1. BM25 排序
        q_tokens = tokenize_mixed(query)
        bm25_scores = [0.0] * n
        if q_tokens:
            docs = [tokenize_mixed(r["content"]) for r in rows]
            avg_dl = sum(len(d) for d in docs) / max(n, 1)
            df = Counter()
            for d in docs:
                for t in set(d):
                    df[t] += 1
            k1, b = 1.5, 0.75
            for idx, d in enumerate(docs):
                tf = Counter(d)
                s = 0.0
                for t in q_tokens:
                    if t not in tf:
                        continue
                    idf = math.log((n - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
                    s += idf * (tf[t] * (k1 + 1)) / (tf[t] + k1 * (1 - b + b * len(d) / max(avg_dl, 1)))
                bm25_scores[idx] = s

        # 2. CPU ONNX 向量余弦相似度排序
        vec_scores = [0.0] * n
        q_vec = self.embedder.encode(query, is_query=True) if query.strip() else None
        if q_vec is not None:
            valid_indices = []
            mat_rows = []
            for idx, r in enumerate(rows):
                v = self.embedder.from_blob(r.get("embedding"))
                if v is not None and v.shape == q_vec.shape:
                    valid_indices.append(idx)
                    mat_rows.append(v)
            if mat_rows:
                sims = np.vstack(mat_rows) @ q_vec
                for idx, sim in zip(valid_indices, sims.tolist()):
                    vec_scores[idx] = max(float(sim), 0.0)

        # 3. 计算各自排名（仅对有分项排位）
        bm25_order = [i for i in sorted(range(n), key=lambda i: bm25_scores[i], reverse=True) if bm25_scores[i] > 0]
        vec_order = [i for i in sorted(range(n), key=lambda i: vec_scores[i], reverse=True) if vec_scores[i] > 0.25]
        bm25_rank = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
        vec_rank = {idx: rank + 1 for rank, idx in enumerate(vec_order)}

        # 4. RRF 融合 + 艾宾浩斯时间衰减 + 访问热度 + 置顶加成
        rrf_k = 60.0
        scored = []
        for idx, r in enumerate(rows):
            rrf = 0.0
            if idx in bm25_rank:
                rrf += 1.0 / (rrf_k + bm25_rank[idx])
            if idx in vec_rank:
                rrf += 1.35 / (rrf_k + vec_rank[idx])  # 语义通道略高权重

            # 即使检索词全没命中，pinned 记忆在 recall 时也会保留基础分
            if rrf == 0.0 and not r["pinned"]:
                continue

            age_days = max((now - (r["updated_at"] or now)) / 86400.0, 0.0)
            decay = 1.0 if r["pinned"] else (0.65 + 0.35 * math.exp(-math.log(2) * age_days / HALF_LIFE_DAYS))
            freq_boost = 1.0 + 0.08 * math.log1p(r["access_count"] or 0)
            pin_bonus = 0.012 if r["pinned"] else 0.0
            final_score = rrf * decay * freq_boost + pin_bonus

            clean = {k: v for k, v in r.items() if k != "embedding"}
            clean["_score"] = round(final_score, 5)
            clean["_vec_sim"] = round(vec_scores[idx], 4)
            scored.append((final_score, clean))

        scored.sort(key=lambda x: (x[0], x[1]["updated_at"]), reverse=True)
        picked = [item for _, item in scored[:top_k]]

        # 记账阶段用最新记忆补齐候选池，防止换词冲突漏检
        if pad_recent and len(picked) < top_k:
            picked_ids = {r["id"] for r in picked}
            for r in rows:
                if r["id"] not in picked_ids:
                    clean = {k: v for k, v in r.items() if k != "embedding"}
                    picked.append(clean)
                    if len(picked) >= top_k:
                        break

        # 命中记忆刷新访问热度
        if touch_access and picked:
            ids = [r["id"] for r in picked]
            ph = ",".join("?" for _ in ids)
            with self._connect() as conn:
                conn.execute(
                    f"UPDATE memories SET access_count = access_count + 1, last_accessed_at = ? WHERE id IN ({ph})",
                    [now, *ids],
                )
        return picked

    def _find_duplicate(self, conn: sqlite3.Connection, project_id: str, new_vec: Optional[np.ndarray], content: str) -> Optional[dict]:
        """写入前语义防重：先精确匹配文本，再用向量余弦查重"""
        rows = self._active_rows(conn, [project_id], include_embedding=True)
        norm_text = re.sub(r"\s+", "", content.lower())
        for r in rows:
            if re.sub(r"\s+", "", r["content"].lower()) == norm_text:
                return r
        if new_vec is None or not rows:
            return None
        best_sim, best_row = 0.0, None
        for r in rows:
            v = self.embedder.from_blob(r.get("embedding"))
            if v is not None and v.shape == new_vec.shape:
                sim = float(np.dot(v, new_vec))
                if sim > best_sim:
                    best_sim, best_row = sim, r
        return best_row if best_sim >= DEDUP_THRESHOLD else None

    def _log_history(
        self,
        conn: sqlite3.Connection,
        memory_id: int,
        project_id: str,
        action: str,
        old_content: Optional[str],
        new_content: Optional[str],
        trigger_dialog: str = "",
        llm_input: str = "",
        llm_output: str = "",
    ) -> int:
        cur = conn.execute(
            """
            INSERT INTO memory_history
            (memory_id, project_id, action, old_content, new_content, trigger_dialog, llm_input, llm_output, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (memory_id, project_id, action, old_content, new_content, trigger_dialog, llm_input, llm_output, time.time()),
        )
        return cur.lastrowid

    def apply_ops(
        self,
        project_id: str,
        ops: list[dict],
        alias_to_id: dict[str, int],
        trigger_dialog: str = "",
        llm_input: str = "",
        llm_output: str = "",
        ttl_days: Optional[float] = None,
    ) -> list[dict]:
        now = time.time()
        expires_at = (now + ttl_days * 86400.0) if (ttl_days and ttl_days > 0) else None
        applied = []

        with self._connect() as conn:
            for op in ops:
                act = op.get("action")
                if act == "ADD":
                    content = (op.get("content") or "").strip()
                    if not content:
                        continue
                    mtype = op.get("type", "fact")
                    conf = float(op.get("confidence", 0.9))
                    vec = self.embedder.encode(content, is_query=False)
                    dup = self._find_duplicate(conn, project_id, vec, content)
                    if dup:
                        # 触发语义防重：仅刷新时间戳与置信度，不重复建条
                        conn.execute(
                            "UPDATE memories SET updated_at = ?, confidence = MAX(confidence, ?) WHERE id = ?",
                            (now, conf, dup["id"]),
                        )
                        applied.append({"action": "DEDUP_SKIP", "id": dup["id"], "existing": dup["content"]})
                        continue

                    cur = conn.execute(
                        """
                        INSERT INTO memories
                        (project_id, mem_type, content, confidence, embedding, pinned, access_count, is_deleted, expires_at, created_at, updated_at, last_accessed_at)
                        VALUES (?, ?, ?, ?, ?, 0, 0, 0, ?, ?, ?, ?)
                        """,
                        (project_id, mtype, content, conf, self.embedder.to_blob(vec), expires_at, now, now, now),
                    )
                    mid = cur.lastrowid
                    hid = self._log_history(conn, mid, project_id, "ADD", None, content, trigger_dialog, llm_input, llm_output)
                    applied.append({"action": "ADD", "id": mid, "history_id": hid, "type": mtype, "content": content})

                elif act == "UPDATE":
                    real_id = alias_to_id.get(op.get("target_id", ""))
                    content = (op.get("content") or "").strip()
                    if not real_id or not content:
                        continue
                    old_row = conn.execute(
                        "SELECT content, mem_type FROM memories WHERE id = ? AND project_id = ? AND is_deleted = 0",
                        (real_id, project_id),
                    ).fetchone()
                    if not old_row:
                        continue
                    mtype = op.get("type") or old_row["mem_type"]
                    conf = float(op.get("confidence", 0.9))
                    vec = self.embedder.encode(content, is_query=False)
                    conn.execute(
                        "UPDATE memories SET content = ?, mem_type = ?, confidence = ?, embedding = ?, updated_at = ? WHERE id = ?",
                        (content, mtype, conf, self.embedder.to_blob(vec), now, real_id),
                    )
                    hid = self._log_history(
                        conn, real_id, project_id, "UPDATE", old_row["content"], content, trigger_dialog, llm_input, llm_output
                    )
                    applied.append({"action": "UPDATE", "id": real_id, "history_id": hid, "content": content})

                elif act == "DELETE":
                    real_id = alias_to_id.get(op.get("target_id", ""))
                    if not real_id:
                        continue
                    old_row = conn.execute(
                        "SELECT content FROM memories WHERE id = ? AND project_id = ? AND is_deleted = 0",
                        (real_id, project_id),
                    ).fetchone()
                    if not old_row:
                        continue
                    # 软删除，支持一键回滚
                    conn.execute("UPDATE memories SET is_deleted = 1, updated_at = ? WHERE id = ?", (now, real_id))
                    hid = self._log_history(
                        conn, real_id, project_id, "DELETE", old_row["content"], None, trigger_dialog, llm_input, llm_output
                    )
                    applied.append({"action": "DELETE", "id": real_id, "history_id": hid})
        return applied

    def upsert_manual(
        self,
        project_id: str,
        content: str,
        mem_type: str = "fact",
        pinned: bool = False,
        ttl_days: Optional[float] = None,
    ) -> dict:
        now = time.time()
        expires_at = (now + ttl_days * 86400.0) if (ttl_days and ttl_days > 0) else None
        vec = self.embedder.encode(content.strip(), is_query=False)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO memories
                (project_id, mem_type, content, confidence, embedding, pinned, access_count, is_deleted, expires_at, created_at, updated_at, last_accessed_at)
                VALUES (?, ?, ?, 1.0, ?, ?, 0, 0, ?, ?, ?, ?)
                """,
                (project_id, mem_type, content.strip(), self.embedder.to_blob(vec), int(pinned), expires_at, now, now, now),
            )
            mid = cur.lastrowid
            hid = self._log_history(conn, mid, project_id, "MANUAL_ADD", None, content.strip(), "manual_tool")
            return {"id": mid, "history_id": hid, "project_id": project_id, "pinned": pinned, "content": content.strip()}

    def list_memories(
        self, project_id: str, mem_type: Optional[str] = None, pinned_only: bool = False, limit: int = 100
    ) -> list[dict]:
        now = time.time()
        sql = """
            SELECT id, project_id, mem_type, content, confidence, pinned, access_count, expires_at, created_at, updated_at
            FROM memories
            WHERE project_id = ? AND is_deleted = 0 AND (expires_at IS NULL OR expires_at > ?)
        """
        params: list[Any] = [project_id, now]
        if mem_type:
            sql += " AND mem_type = ?"
            params.append(mem_type)
        if pinned_only:
            sql += " AND pinned = 1"
        sql += " ORDER BY pinned DESC, updated_at DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def delete_by_id(self, memory_id: int, hard_delete: bool = False) -> bool:
        with self._connect() as conn:
            old_row = conn.execute("SELECT project_id, content FROM memories WHERE id = ?", (memory_id,)).fetchone()
            if not old_row:
                return False
            if hard_delete:
                conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            else:
                conn.execute("UPDATE memories SET is_deleted = 1, updated_at = ? WHERE id = ?", (time.time(), memory_id))
                self._log_history(conn, memory_id, old_row["project_id"], "DELETE", old_row["content"], None, "manual_delete")
            return True

    def get_history(self, project_id: Optional[str] = None, limit: int = 30) -> list[dict]:
        sql = "SELECT id, memory_id, project_id, action, old_content, new_content, created_at FROM memory_history"
        params: list[Any] = []
        if project_id:
            sql += " WHERE project_id = ?"
            params.append(project_id)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def rollback(self, history_id: int, reason: str = "") -> dict:
        """一键回滚某条误操作，并自动落盘至 bad_cases.jsonl 供 v2 微调纠偏"""
        now = time.time()
        with self._connect() as conn:
            h = conn.execute("SELECT * FROM memory_history WHERE id = ?", (history_id,)).fetchone()
            if not h:
                return {"ok": False, "error": f"history_id {history_id} not found"}
            h = dict(h)
            mid, act = h["memory_id"], h["action"]

            if act in ("ADD", "MANUAL_ADD"):
                conn.execute("UPDATE memories SET is_deleted = 1, updated_at = ? WHERE id = ?", (now, mid))
                result_msg = f"已撤销新增，软删除记忆 #{mid}"
            elif act == "UPDATE":
                vec = self.embedder.encode(h["old_content"] or "", is_query=False)
                conn.execute(
                    "UPDATE memories SET content = ?, embedding = ?, is_deleted = 0, updated_at = ? WHERE id = ?",
                    (h["old_content"], self.embedder.to_blob(vec), now, mid),
                )
                result_msg = f"已将记忆 #{mid} 恢复为修改前内容"
            elif act == "DELETE":
                conn.execute("UPDATE memories SET is_deleted = 0, updated_at = ? WHERE id = ?", (now, mid))
                result_msg = f"已恢复被误删的记忆 #{mid}"
            else:
                return {"ok": False, "error": f"unsupported rollback action: {act}"}

            self._log_history(conn, mid, h["project_id"], f"ROLLBACK_{act}", h["new_content"], h["old_content"], reason)

        # 如果是 0.8B 产出的误操作，自动追加到 v2 训练错题本
        if h.get("llm_input"):
            BAD_CASE_PATH.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "timestamp": now,
                "project_id": h["project_id"],
                "rolled_back_action": act,
                "reason": reason,
                "llm_input": h["llm_input"],
                "wrong_llm_output": h["llm_output"],
            }
            with open(BAD_CASE_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        return {"ok": True, "history_id": history_id, "memory_id": mid, "detail": result_msg, "logged_for_v2": bool(h.get("llm_input"))}

    def stats(self) -> dict:
        now = time.time()
        with self._connect() as conn:
            total = conn.execute(
                "SELECT COUNT(*) FROM memories WHERE is_deleted = 0 AND (expires_at IS NULL OR expires_at > ?)", (now,)
            ).fetchone()[0]
            embedded = conn.execute(
                "SELECT COUNT(*) FROM memories WHERE is_deleted = 0 AND embedding IS NOT NULL AND (expires_at IS NULL OR expires_at > ?)",
                (now,),
            ).fetchone()[0]
            by_proj = {
                r["project_id"]: r["cnt"]
                for r in conn.execute(
                    "SELECT project_id, COUNT(*) AS cnt FROM memories WHERE is_deleted = 0 AND (expires_at IS NULL OR expires_at > ?) GROUP BY project_id",
                    (now,),
                ).fetchall()
            }
            hist_cnt = conn.execute("SELECT COUNT(*) FROM memory_history").fetchone()[0]
        return {
            "active_memories": total,
            "embedded_memories": embedded,
            "embed_model": self.embedder.model_name if not self.embedder.disabled else "disabled",
            "by_project": by_proj,
            "history_records": hist_cnt,
        }


# ================== 业务执行层（供 MCP 与 REST 复用） ==================
embedder = LocalEmbedder(EMBED_MODEL, disabled=DISABLE_EMBED)
store = MemoryStore(DB_PATH, embedder)
llm_client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)


def do_consolidate(dialog: str, project_id: str = "global", ttl_days: Optional[float] = None) -> dict:
    return consolidate_into(store, llm_client, LLM_MODEL, dialog, project_id, ttl_days)


def consolidate_into(store: MemoryStore, llm_client: OpenAI, model: str, dialog: str,
                     project_id: str, ttl_days: Optional[float] = None) -> dict:
    candidates = store.search(dialog, project_ids=[project_id], top_k=10, pad_recent=True, touch_access=False)
    alias_to_id: dict[str, int] = {}
    existing_payload = []
    for idx, row in enumerate(candidates, start=1):
        alias = f"m_{idx:02d}"
        alias_to_id[alias] = row["id"]
        existing_payload.append({"id": alias, "content": row["content"]})

    user_text = (
        f"【已有记忆】\n{json.dumps(existing_payload, ensure_ascii=False)}\n\n"
        f"【最新对话】\n{dialog.strip()}"
    )

    try:
        resp = llm_client.chat.completions.create(
            model=model,
            temperature=0.0,
            max_tokens=384,
            response_format={"type": "json_schema", "json_schema": {"name": "memory_ops", "schema": MEMORY_SCHEMA}},
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
        )
        raw = (resp.choices[0].message.content or "").strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
        ops = json.loads(raw).get("ops", [])
    except json.JSONDecodeError as e:
        return {"ok": False, "error": str(e), "error_type": "invalid_json"}
    except Exception as e:
        print(f"[memgate] LLM error: {e}", file=sys.stderr)
        return {"ok": False, "error": str(e)}

    applied = store.apply_ops(
        project_id=project_id,
        ops=ops,
        alias_to_id=alias_to_id,
        trigger_dialog=dialog.strip(),
        llm_input=user_text,
        llm_output=raw,
        ttl_days=ttl_days,
    )
    return {"ok": True, "project_id": project_id, "applied_count": len(applied), "applied": applied}


# ================== MCP 工具定义 ==================
mcp = MCPServer("memgate-hub")


@mcp.tool()
def memory_recall(
    query: str,
    project_id: str = "global",
    include_global: bool = True,
    top_k: int = 8,
) -> str:
    """混合检索（CPU BGE 向量 + 中英 BM25 + 热度/置顶加权）召回相关长期记忆。接手新任务前优先调用。"""
    scope = [project_id]
    if include_global and project_id != "global":
        scope.append("global")
    hits = store.search(query, project_ids=scope, top_k=top_k, pad_recent=False, touch_access=True)
    return json.dumps({"project_id": project_id, "count": len(hits), "memories": hits}, ensure_ascii=False, indent=2)


@mcp.tool()
def memory_consolidate(dialog: str, project_id: str = "global", ttl_days: Optional[float] = None) -> str:
    """将最新对话交给本地 0.8B 记忆闸门分析，自动完成 ADD / UPDATE / DELETE 或过滤，并写入审计日志与语义防重。"""
    res = do_consolidate(dialog=dialog, project_id=project_id, ttl_days=ttl_days)
    return json.dumps(res, ensure_ascii=False, indent=2)


@mcp.tool()
def memory_pin(
    content: str,
    project_id: str = "global",
    mem_type: str = "constraint",
    pinned: bool = True,
    ttl_days: Optional[float] = None,
) -> str:
    """绕过模型直接手动写入/置顶一条核心约束或重要事实（pinned=True 时永不衰减且优先召回）。"""
    res = store.upsert_manual(project_id=project_id, content=content, mem_type=mem_type, pinned=pinned, ttl_days=ttl_days)
    return json.dumps({"ok": True, "memory": res}, ensure_ascii=False, indent=2)


@mcp.tool()
def memory_list(project_id: str = "global", mem_type: Optional[str] = None, pinned_only: bool = False, limit: int = 50) -> str:
    """列出指定项目下所有有效记忆。"""
    rows = store.list_memories(project_id=project_id, mem_type=mem_type, pinned_only=pinned_only, limit=limit)
    return json.dumps({"project_id": project_id, "count": len(rows), "memories": rows}, ensure_ascii=False, indent=2)


@mcp.tool()
def memory_delete(memory_id: int, hard_delete: bool = False) -> str:
    """删除指定数字 ID 的记忆（默认软删除，可通过 memory_rollback 恢复）。"""
    ok = store.delete_by_id(memory_id, hard_delete=hard_delete)
    return json.dumps({"ok": ok, "deleted_id": memory_id, "hard_delete": hard_delete}, ensure_ascii=False)


@mcp.tool()
def memory_history(project_id: Optional[str] = None, limit: int = 20) -> str:
    """查看最近的记忆变更审计日志（包含 history_id，用于核查与一键回滚）。"""
    rows = store.get_history(project_id=project_id, limit=limit)
    return json.dumps({"count": len(rows), "history": rows}, ensure_ascii=False, indent=2)


@mcp.tool()
def memory_rollback(history_id: int, reason: str = "") -> str:
    """按 history_id 一键撤销误增/误改/误删，并自动将错题记入 bad_cases.jsonl 供 v2 微调。"""
    return json.dumps(store.rollback(history_id, reason=reason), ensure_ascii=False, indent=2)


@mcp.tool()
def memory_export(project_id: str = "global", fmt: str = "markdown") -> str:
    """将项目记忆导出为 markdown 或 json（方便备份或直接粘贴给无 MCP 的模型），同时附带系统统计。"""
    rows = store.list_memories(project_id=project_id, limit=500)
    if fmt == "json":
        return json.dumps({"project_id": project_id, "stats": store.stats(), "memories": rows}, ensure_ascii=False, indent=2)
    lines = [f"# Project Memory: {project_id} ({len(rows)} items)\n"]
    for r in rows:
        pin_tag = "📌 " if r["pinned"] else ""
        lines.append(f"- {pin_tag}[#{r['id']}][{r['mem_type']}] {r['content']}")
    return "\n".join(lines)


# ================== 同端口 REST API（给非 MCP 自写 Agent / 健康检查用） ==================
@mcp.custom_route("/health", methods=["GET"])
async def health_route(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "service": "memgate-mcp", "embed_ready": embedder.available, **store.stats()})


@mcp.custom_route("/api/stats", methods=["GET"])
async def stats_route(request: Request) -> JSONResponse:
    return JSONResponse(store.stats())


@mcp.custom_route("/api/memories", methods=["GET"])
async def list_route(request: Request) -> JSONResponse:
    proj = request.query_params.get("project_id", "global")
    limit = int(request.query_params.get("limit", "100"))
    rows = await asyncio.to_thread(store.list_memories, proj, None, False, limit)
    return JSONResponse({"project_id": proj, "count": len(rows), "memories": rows})


@mcp.custom_route("/api/recall", methods=["POST"])
async def recall_route(request: Request) -> JSONResponse:
    body = await request.json()
    query = body.get("query", "")
    proj = body.get("project_id", "global")
    inc_global = bool(body.get("include_global", True))
    top_k = int(body.get("top_k", 8))
    scope = [proj, "global"] if (inc_global and proj != "global") else [proj]
    hits = await asyncio.to_thread(store.search, query, scope, top_k, False, True)
    return JSONResponse({"project_id": proj, "count": len(hits), "memories": hits})


@mcp.custom_route("/api/consolidate", methods=["POST"])
async def consolidate_route(request: Request) -> JSONResponse:
    body = await request.json()
    dialog = body.get("dialog", "")
    proj = body.get("project_id", "global")
    ttl_days = body.get("ttl_days")
    res = await asyncio.to_thread(do_consolidate, dialog, proj, ttl_days)
    return JSONResponse(res, status_code=200 if res.get("ok") else 502)


# ================== 原生 ASGI Bearer Token 中间件（不破坏 SSE 流） ==================
class BearerAuthASGI:
    def __init__(self, app: ASGIApp, token: str):
        self.app = app
        self.token = token

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        # 放行 lifespan 等非 HTTP 事件以及 /health 健康检查
        if scope["type"] != "http" or not self.token or scope.get("path") == "/health":
            await self.app(scope, receive, send)
            return

        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        auth = headers.get(b"authorization", b"").decode("latin1")
        expected = f"Bearer {self.token}"
        if not hmac.compare_digest(auth, expected):
            resp = JSONResponse({"error": "Unauthorized: invalid or missing Bearer token"}, status_code=401)
            await resp(scope, receive, send)
            return

        await self.app(scope, receive, send)


def main():
    parser = argparse.ArgumentParser(description="MemGate-MCP Server")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default=HTTP_HOST)
    parser.add_argument("--port", type=int, default=HTTP_PORT)
    parser.add_argument("--reindex", action="store_true", help="启动前自动为历史记忆补算向量")
    parser.add_argument("action", nargs="?", choices=["remember", "recall"],
                        help="一次性 CLI 兜底（任何有 shell 的 agent）：remember <对话> / recall <查询>")
    parser.add_argument("text", nargs="?", help="remember 的对话文本 / recall 的查询词")
    parser.add_argument("--project", default="global", help="project_id（默认 global）")
    args = parser.parse_args()

    if args.action:
        if args.action == "remember":
            print(json.dumps(do_consolidate(args.text or "", args.project), ensure_ascii=False))
        else:
            print(json.dumps(store.search(args.text or "", [args.project], top_k=8), ensure_ascii=False, indent=2))
        return

    if args.reindex:
        n = store.backfill_embeddings()
        print(f"[memgate] Backfilled embeddings for {n} memories", file=sys.stderr)

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        # 预热 ONNX 模型避免首个 HTTP 请求冷启动超时
        _ = embedder.available
        app = mcp.streamable_http_app()
        if AUTH_TOKEN:
            app = BearerAuthASGI(app, AUTH_TOKEN)
        else:
            print("[memgate] ⚠️ MEMORY_AUTH_TOKEN 未设置，跨机部署请务必配置鉴权 Token！", file=sys.stderr)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()