#!/usr/bin/env python3
"""
MemGate Claude Code Stop hook — 每轮回复结束后自动记账（后台化，永不阻塞主循环）。

快路径（<1s）：读 Stop 事件 stdin → 节流检查 → 从 transcript 提取最近对话 →
spawn 分离式 worker 进程 → exit 0。
Worker 路径（--worker）：导入 memory_mcp.do_consolidate 完成 LLM 判定 + SQLite 落库。

设计要点：
- Stop 每轮都触发，90s 节流防连打；对话 <40 字符不推理
- 0.8B 闸门自带 NOOP 过滤，闲聊轮即使触发也是零写入
- project_id = cwd 目录名（仓库名），对齐 CLAUDE.md 触发规则
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# 仓库根 = 本脚本上级目录（hooks/memory_stop.py）——克隆到哪都能跑，无本机硬编码
MEMGATE_DIR = str(Path(__file__).resolve().parents[1])
STAMP = Path.home() / ".local/share/memgate-mcp/.last_auto_consolidate"
THROTTLE_SEC = 90
MIN_DIALOG_CHARS = 40
MAX_TURNS = 3          # 取最近 3 组 user+assistant
MAX_MSG_CHARS = 600    # 单条消息截断，控制 prompt 体积


def extract_dialog(transcript_path: str) -> str:
    """从 Claude Code transcript JSONL 提取最近的 User/Assistant 文本对。"""
    pairs = []
    try:
        with open(transcript_path, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                t = d.get("type")
                msg = d.get("message") or {}
                content = msg.get("content")
                if t == "user" and isinstance(content, str):
                    text = content.strip()
                    # 跳过系统注入（<command-name> 等标签开头）与工具结果回显
                    if text and not text.startswith("<"):
                        pairs.append(("User", text))
                elif t == "assistant" and isinstance(content, list):
                    text = "\n".join(
                        b.get("text", "") for b in content
                        if isinstance(b, dict) and b.get("type") == "text"
                    ).strip()
                    if text:
                        pairs.append(("Assistant", text))
    except OSError:
        return ""
    recent = pairs[-(MAX_TURNS * 2):]
    return "\n".join(f"{role}: {text[:MAX_MSG_CHARS]}" for role, text in recent)


def run_worker(payload_path: str) -> int:
    with open(payload_path, encoding="utf-8") as f:
        payload = json.load(f)
    try:
        os.unlink(payload_path)
    except OSError:
        pass
    sys.path.insert(0, MEMGATE_DIR)
    from memory_mcp import do_consolidate  # 延迟导入：快路径不付 SDK 代价
    do_consolidate(dialog=payload["dialog"], project_id=payload["project_id"])
    return 0


def main() -> int:
    if "--worker" in sys.argv:
        return run_worker(sys.argv[sys.argv.index("--worker") + 1])

    try:
        event = json.load(sys.stdin)
    except ValueError:
        return 0
    transcript = event.get("transcript_path") or ""
    if not transcript or not os.path.exists(transcript):
        return 0

    now = time.time()
    try:
        if now - float(STAMP.read_text()) < THROTTLE_SEC:
            return 0
    except (OSError, ValueError):
        pass

    dialog = extract_dialog(transcript)
    if len(dialog) < MIN_DIALOG_CHARS:
        return 0

    STAMP.parent.mkdir(parents=True, exist_ok=True)
    STAMP.write_text(str(now))

    cwd = event.get("cwd") or os.getcwd()
    project_id = Path(cwd).name or "global"
    fd, payload_path = tempfile.mkstemp(prefix="memgate-stop-")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"dialog": dialog, "project_id": project_id}, f, ensure_ascii=False)

    subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--worker", payload_path],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        sys.exit(0)  # hook 永不阻塞主循环