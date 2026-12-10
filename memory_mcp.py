#!/usr/bin/env python3
"""
本地 Agent 长期记忆 MCP 服务（零 GPU 依赖）
后端：SQLite (WAL + 中英混合 BM25) + 本地 llama-server (Qwen3.5-0.8B-Memory)
"""

import json
import math
import os
import re
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Optional

from mcp.server.mcpserver import MCPServer  # mcp 2.x：FastMCP 已改名 MCPServer（mcp<2 用 mcp.server.fastmcp.FastMCP）
from openai import OpenAI

# ====== 配置区 ======
DB_PATH = Path(os.environ.get("MEMORY_DB_PATH", Path.home() / ".local/share/agent-memory/memory.db"))
LLM_BASE_URL = os.environ.get("MEMORY_LLM_URL", "http://127.0.0.1:8091/v1")
LLM_MODEL = os.environ.get("MEMORY_LLM_MODEL", "memory-agent-0.8b")
LLM_API_KEY = os.environ.get("MEMORY_LLM_KEY", "EMPTY")

# 严格与训练阶段保持逐字一致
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


def tokenize_mixed(text: str) -> list[str]:
    """中英混合分词：英文/数字按词切分，中文按 Bigram 切分（覆盖两字词与技术专有名词）"""
    text = (text or "").lower()
    tokens = re.findall(r"[a-z0-9_.\-]+", text)
    for seg in re.findall(r"[一-鿿]+", text):
        if len(seg) == 1:
            tokens.append(seg)
        else:
            tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return tokens


class MemoryStore:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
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
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_proj ON memories(project_id, updated_at DESC);")

    def list_memories(self, project_id: str, mem_type: Optional[str] = None, limit: int = 100) -> list[dict]:
        sql = "SELECT id, project_id, mem_type, content, confidence, updated_at FROM memories WHERE project_id = ?"
        params: list = [project_id]
        if mem_type:
            sql += " AND mem_type = ?"
            params.append(mem_type)
        sql += " ORDER BY updated_at DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def search(self, query: str, project_ids: list[str], top_k: int = 8, pad_recent: bool = False) -> list[dict]:
        placeholders = ",".join("?" for _ in project_ids)
        with self._connect() as conn:
            rows = [
                dict(r)
                for r in conn.execute(
                    f"SELECT id, project_id, mem_type, content, confidence, updated_at "
                    f"FROM memories WHERE project_id IN ({placeholders}) ORDER BY updated_at DESC",
                    project_ids,
                ).fetchall()
            ]
        if not rows:
            return []

        q_tokens = tokenize_mixed(query)
        if not q_tokens:
            return rows[:top_k]

        docs = [tokenize_mixed(r["content"]) for r in rows]
        n_docs = len(docs)
        avg_dl = sum(len(d) for d in docs) / max(n_docs, 1)
        df = Counter()
        for d in docs:
            for t in set(d):
                df[t] += 1

        k1, b = 1.5, 0.75
        scored = []
        for row, d in zip(rows, docs):
            tf = Counter(d)
            score = 0.0
            for t in q_tokens:
                if t not in tf:
                    continue
                idf = math.log((n_docs - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
                score += idf * (tf[t] * (k1 + 1)) / (tf[t] + k1 * (1 - b + b * len(d) / max(avg_dl, 1)))
            if score > 0:
                scored.append((score, row))

        scored.sort(key=lambda x: (x[0], x[1]["updated_at"]), reverse=True)
        picked = [r for _, r in scored[:top_k]]

        # 记账阶段用最近更新的记忆补足候选池，确保跨表述的冲突更新/删除也能命中
        if pad_recent and len(picked) < top_k:
            picked_ids = {r["id"] for r in picked}
            for r in rows:
                if r["id"] not in picked_ids:
                    picked.append(r)
                    if len(picked) >= top_k:
                        break
        return picked

    def apply_ops(self, project_id: str, ops: list[dict], alias_to_id: dict[str, int]) -> list[dict]:
        now = time.time()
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
                    cur = conn.execute(
                        "INSERT INTO memories (project_id, mem_type, content, confidence, created_at, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (project_id, mtype, content, conf, now, now),
                    )
                    applied.append({"action": "ADD", "id": cur.lastrowid, "type": mtype, "content": content})

                elif act == "UPDATE":
                    real_id = alias_to_id.get(op.get("target_id", ""))
                    content = (op.get("content") or "").strip()
                    if not real_id or not content:
                        continue
                    mtype = op.get("type")
                    conf = float(op.get("confidence", 0.9))
                    if mtype:
                        conn.execute(
                            "UPDATE memories SET content = ?, mem_type = ?, confidence = ?, updated_at = ? "
                            "WHERE id = ? AND project_id = ?",
                            (content, mtype, conf, now, real_id, project_id),
                        )
                    else:
                        conn.execute(
                            "UPDATE memories SET content = ?, confidence = ?, updated_at = ? "
                            "WHERE id = ? AND project_id = ?",
                            (content, conf, now, real_id, project_id),
                        )
                    applied.append({"action": "UPDATE", "id": real_id, "content": content})

                elif act == "DELETE":
                    real_id = alias_to_id.get(op.get("target_id", ""))
                    if not real_id:
                        continue
                    conn.execute("DELETE FROM memories WHERE id = ? AND project_id = ?", (real_id, project_id))
                    applied.append({"action": "DELETE", "id": real_id})
        return applied

    def delete_by_id(self, memory_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            return cur.rowcount > 0


store = MemoryStore(DB_PATH)
llm_client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
mcp = MCPServer("agent-memory-hub")


@mcp.tool()
def memory_recall(
    query: str,
    project_id: str = "global",
    include_global: bool = True,
    top_k: int = 8,
) -> str:
    """检索与当前任务相关的长期记忆。在开始新任务或需要了解用户偏好、项目历史决策时调用。"""
    scope = [project_id]
    if include_global and project_id != "global":
        scope.append("global")
    hits = store.search(query, project_ids=scope, top_k=top_k, pad_recent=False)
    return json.dumps({"project_id": project_id, "count": len(hits), "memories": hits}, ensure_ascii=False, indent=2)


@mcp.tool()
def memory_consolidate(dialog: str, project_id: str = "global") -> str:
    """将一段最新对话交给本地 0.8B 记忆模型分析，自动决定 ADD / UPDATE / DELETE 或忽略，并写入 SQLite。
    dialog 示例：'User: 以后评审不用PPT，改用Markdown一页纸\\nAssistant: 好的，已记录。'
    """
    candidates = store.search(dialog, project_ids=[project_id], top_k=10, pad_recent=True)

    # 映射为训练期最熟悉的 m_01 ~ m_10 别名格式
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
            model=LLM_MODEL,
            temperature=0.0,
            max_tokens=384,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "memory_ops", "schema": MEMORY_SCHEMA},
            },
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
        )
        raw = (resp.choices[0].message.content or "").strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
        ops = json.loads(raw).get("ops", [])
    except Exception as e:
        print(f"[memory-mcp] LLM error: {e}", file=sys.stderr)
        return json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False)

    applied = store.apply_ops(project_id, ops, alias_to_id)
    return json.dumps(
        {"ok": True, "project_id": project_id, "applied_count": len(applied), "applied": applied},
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool()
def memory_list(project_id: str = "global", mem_type: Optional[str] = None, limit: int = 50) -> str:
    """列出指定项目下的所有已存记忆，用于人工核查或调试。"""
    rows = store.list_memories(project_id=project_id, mem_type=mem_type, limit=limit)
    return json.dumps({"project_id": project_id, "count": len(rows), "memories": rows}, ensure_ascii=False, indent=2)


@mcp.tool()
def memory_delete(memory_id: int) -> str:
    """按数据库数字 ID 手动删除一条错误或过期的记忆。"""
    deleted = store.delete_by_id(memory_id)
    return json.dumps({"ok": deleted, "deleted_id": memory_id}, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="stdio")