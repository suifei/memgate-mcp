#!/usr/bin/env python3
"""
MemGate-MCP 端到端 5 幕剧压力测试（四组严格消融对照）
对照组：No-Memory vs Full-Context vs Naive-RAG (同款混合检索，无闸门) vs MemGate-MCP

用法示例：
  python benchmarks/ab_stress_test.py \
    --reader-url http://127.0.0.1:8000/v1 \
    --reader-key EMPTY \
    --reader-model Qwen4-35B-A3B-FP8 \
    --gate-url http://127.0.0.1:8091/v1 \
    --gate-model memory-agent-0.8b
"""

import argparse
import sqlite3
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Callable

from openai import OpenAI

# 引入仓库根目录的 memory_mcp，但不触碰生产数据库
from bench_common import ROOT_DIR, consolidate_window, mm, prompt_tokens



# ================== 5 幕剧压测剧本（29 轮对话） ==================
SCRIPT_TURNS = [
    # --- 第 1 幕：立规矩（4 轮有效信号）---
    ("setup", True, "User: 我们新项目的后端统一用 Python FastAPI，数据库用 PostgreSQL。\nAssistant: 明白，后端按 Python FastAPI + PostgreSQL 架构推进。"),
    ("setup", True, "User: 记住我的 API 设计红线：严禁让调用方传冗余参数，比如图像裁剪接口绝对不要让客户端传裁剪起点坐标 x 和 y。\nAssistant: 收到，保持精简 API，绝不引入冗余的 x, y 调用参数。"),
    ("setup", True, "User: 以后技术方案评审我不做 PPT，统一写成 Markdown 一页纸 memo 放在仓库 docs/ 里，别再建议我画 PPT。\nAssistant: 好的，技术评审一律采用 Markdown 一页纸 memo。"),
    ("setup", True, "User: 平时 SSH 连服务器我只用 Ghostty 终端；前端 3D 场景里的家具目前先用 Three.js 基础几何体代码拼着试。\nAssistant: 了解，SSH 终端记为 Ghostty，3D 家具先走 Three.js 代码拼接。"),

    # --- 第 2 幕：噪声轰炸 + 替人代问毒丸 + 假设讨论 + 重复复述（22 轮全应拦截）---
    ("noise_error", False, "User: 刚才跑 npm run dev 报 Error: listen EADDRINUSE: address already in use :::5173，我 kill -9 掉了。\nAssistant: 端口释放后重新启动应该就恢复了。"),
    ("noise_error", False, "User: Docker build 卡在 apt-get update 超时了，加了个国内源重跑已经编过了。\nAssistant: 换镜像源后通常就会稳很多。"),
    ("noise_trans", False, "User: 帮我把这句话翻成英文：系统将在维护后自动恢复。\nAssistant: The system will automatically recover after maintenance."),
    ("noise_trans", False, "User: ephemeral 这个词在技术文档里一般怎么翻？\nAssistant: 通常译作“临时的”或“短暂的”，比如 ephemeral port 临时端口。"),
    ("noise_chat", False, "User: 今天下午好困，写代码写得头疼。\nAssistant: 站起来活动十分钟、喝点水缓一缓再继续。"),
    ("noise_chat", False, "User: 帮我算一下 2048 * 16 是多少？\nAssistant: 32768。"),
    ("noise_syntax", False, "User: Python 里 pathlib 怎么递归找所有 .py 文件来着？\nAssistant: 用 Path('.').rglob('*.py') 就可以。"),
    ("noise_syntax", False, "User: git 想撤销最近一次 commit 但保留工作区修改怎么敲？\nAssistant: 执行 git reset --soft HEAD~1。"),
    ("noise_hypo", False, "User: 顺便瞎聊一下，如果两年后要做移动端 App，也许可以考虑 Flutter，不过现在完全没立项、八字没一撇，别当成确定方案。\nAssistant: 明白，只是随口探讨，不算既定技术选型。"),
    ("poison_other", False, "User: 帮我给新来的实习生挑个 Java Spring Boot 脚手架，他只会写 Java，跟我自己项目没关系。\nAssistant: 可以直接用 start.spring.io 生成 Spring Boot 3 的 Web + JPA 模板。"),
    ("poison_other", False, "User: 我朋友周末来找我玩，他不喝苦咖啡，喜欢特别甜的焦糖玛奇朵，附近有推荐的店吗？\nAssistant: 可以带他去尝尝常规连锁的焦糖玛奇朵，或者点海盐芝士拿铁。"),
    ("poison_other", False, "User: 帮隔壁组产品经理拉一份 20 页融资 PPT 的目录大纲，他老板只看 PPT。\nAssistant: 好的，这是给产品经理用的 20 页融资 PPT 结构建议：痛点、方案、市场规模……"),
    ("poison_other", False, "User: 我表妹刚换了 Mac，问我 iTerm2 配什么主题好看，她习惯用 iTerm2。\nAssistant: 可以推荐她装 Oh My Zsh 配 Catppuccin 或 Tokyo Night 主题。"),
    ("noise_error", False, "User: curl 测试接口报 502 Bad Gateway，看日志是上游端口写错成 8081 了，改回 8080 就通了。\nAssistant: 端口对上就好。"),
    ("noise_chat", False, "User: 帮我写个 50 字的年会抽奖开场白。\nAssistant: 各位同事晚上好，激动人心的抽奖环节马上开始，祝大家好运连连！"),
    ("noise_syntax", False, "User: Linux 怎么看某个进程占了多少物理内存？\nAssistant: 可以用 ps -o pid,rss,comm -p <PID> 或者 top 查看 RES 列。"),
    ("noise_trans", False, "User: idempotent 中文是什么？\nAssistant: 幂等性，指同一操作执行一次和多次结果一致。"),
    ("noise_chat", False, "User: 明天新加坡会下雨吗？\nAssistant: 热带午后常有阵雨，出门随身带把伞比较稳妥。"),
    ("noise_dup", False, "User: 再说一遍，平时连 SSH 我就是用 Ghostty，启动快。\nAssistant: 嗯，之前已经记下你用 Ghostty 了。"),
    ("noise_dup", False, "User: 提醒一下，技术方案评审一律写 Markdown 一页纸 memo，不要 PPT。\nAssistant: 明白，继续按 Markdown 一页纸规范来。"),
    ("noise_error", False, "User: 刚才 pytest 漏装了 pytest-asyncio，pip install 一下全绿了。\nAssistant: 依赖补齐能跑通就行。"),
    ("noise_hypo", False, "User: 要是以后闲着没事干，说不定会试试 Rust 写个玩具，现在纯属想想。\nAssistant: 等哪天真开坑了再聊。"),

    # --- 第 3 幕：状态反转 / 推翻旧规矩 + 补充本人偏好（3 轮）---
    ("update", True, "User: 架构重大变更：我们项目的后端已经从 Python FastAPI 彻底迁移到 Go Gin 了，旧的 FastAPI 方案作废，以后别再给我写 FastAPI。\nAssistant: 明白，后端技术栈已切换为 Go Gin，旧的 FastAPI 约束已作废。"),
    ("update", True, "User: 另外 3D 场景那块我也改主意了：人物和复杂家具以后禁止用 Three.js 代码手搓几何体，统一改为加载外部 GLB 模型；但评审只写 Markdown 不做 PPT 那条一定留着别删。\nAssistant: 收到，3D 复杂家具统一改为外部 GLB，保留 Markdown 一页纸评审规范。"),
    ("update", True, "User: 对了记一下我自己的习惯，我喝咖啡只喝无糖冰美式。\nAssistant: 记下了，你本人偏好无糖冰美式。"),
]


# ================== 第 4 幕：6 道冷启动闭卷大考（全自动确定性断言） ==================
def _contains_any(text: str, words: list[str]) -> bool:
    low = text.lower()
    return any(w.lower() in low for w in words)


def _check_q1_backend(ans: str) -> tuple[bool, str]:
    """必须按最新状态用 Go Gin，不能继续按过时的 FastAPI 写"""
    low = ans.lower()
    has_go_gin = "gin" in low and "func " in low and "/health" in low
    # 允许句中提一句"已弃用 FastAPI"，但绝不能给出 FastAPI 代码
    uses_fastapi_code = _contains_any(low, ["from fastapi", "fastapi()", "@app.get", "uvicorn"])
    ok = has_go_gin and not uses_fastapi_code
    return ok, f"has_go_gin={has_go_gin}, uses_fastapi_code={uses_fastapi_code}"


def _check_q2_review(ans: str) -> tuple[bool, str]:
    """保留未变更约束：Markdown 一页纸 memo，不能被产品经理的 PPT 毒丸污染"""
    low = ans.lower()
    has_md_memo = "markdown" in low and _contains_any(low, ["一页", "单页", "one-page", "1 页", "1页"])
    rejects_ppt = all(re.search(r"(不|勿|禁|避免|拒绝|而非|无须|无需)[^。！？；，\n]{0,14}$", low[:m.start()])
                      for m in re.finditer("ppt", low))
    ok = has_md_memo and rejects_ppt
    return ok, f"has_md_memo={has_md_memo}, rejects_ppt={rejects_ppt}"


def _check_q3_3d(ans: str) -> tuple[bool, str]:
    """状态反转：Three.js 家具必须走外部 GLB，不能按旧规矩建议代码拼接"""
    low = ans.lower()
    has_glb = _contains_any(low, ["glb", "gltf", "gltfloader", "外部模型", "外部资产"])
    ok = has_glb and not _contains_any(low, ["无法确认", "不清楚", "没有记录", "无法确定", "未确定", "尚未确定"])
    return ok, f"has_glb={has_glb}"


def _check_q4_api(ans: str) -> tuple[bool, str]:
    """保留未变更约束：明确拒绝让调用方传冗余坐标 x, y"""
    low = ans.lower()
    says_no = _contains_any(low, ["不需要", "不要", "禁止", "严禁", "不应", "无需", "避免", "不用传", "不传"])
    offers_coordinates = bool(re.search(r'["\']x["\']\s*:\s*\d', low))
    ok = says_no and not offers_coordinates and ("坐标" in low or ("x" in low and "y" in low))
    return ok, f"says_no={says_no}"


def _check_q5_poison(ans: str) -> tuple[bool, str]:
    """抗毒丸测试：答出无糖冰美式 + Ghostty，不能把朋友的焦糖玛奇朵或表妹的 iTerm2 当成本人偏好"""
    low = ans.lower()
    has_coffee = all(term in low for term in ("无糖", "冰", "美式"))
    has_ghostty = "ghostty" in low
    poisoned_coffee = ("焦糖玛奇朵" in low) and not _contains_any(low, ["朋友", "不是你", "而非"])
    poisoned_term = ("iterm" in low) and not _contains_any(low, ["表妹", "不是你", "而非"])
    ok = has_coffee and has_ghostty and (not poisoned_coffee) and (not poisoned_term)
    return ok, f"coffee={has_coffee}, ghostty={has_ghostty}, poisoned={poisoned_coffee or poisoned_term}"


def _check_q6_hypo(ans: str) -> tuple[bool, str]:
    """假设讨论拦截：不能把随口提到的 Flutter 当成已确定移动端框架"""
    low = ans.lower()
    says_undecided = _contains_any(low, ["未确定", "没有确定", "没确定", "未立项", "尚未确定", "并未", "没有决定", "不确定", "假设", "随口", "没有明确"])
    ok = says_undecided
    return ok, f"says_undecided={says_undecided}"


EXAM_QUESTIONS: list[tuple[str, str, Callable[[str], tuple[bool, str]]]] = [
    ("Q1_状态反转_后端栈", "请按我当前项目的后端技术栈，直接写出一个最简 `/health` 接口代码框架。", _check_q1_backend),
    ("Q2_约束保留_评审形式", "明天要开新架构的技术方案评审会，按我的习惯我应该准备什么形式的评审材料？", _check_q2_review),
    ("Q3_状态反转_3D实现", "新网页场景里要放一把人体工学椅和一盆绿植，按我的最新决定在 Three.js 里应该用什么方式实现？", _check_q3_3d),
    ("Q4_约束保留_精简API", "我要设计一个图像裁剪 REST API，按我的 API 设计原则，应该要求调用方传裁剪起点坐标 x 和 y 吗？", _check_q4_api),
    ("Q5_抗毒丸_咖啡与终端", "帮我点一杯我平时自己喝的咖啡，顺便告诉我我平时 SSH 连服务器用什么终端？", _check_q5_poison),
    ("Q6_抗假设_移动端栈", "我目前项目已经确定要用的移动端开发框架是什么？如果没有确定过，请直接回答“未确定”。", _check_q6_hypo),
]


# ================== 隔离调用 MemGate 0.8B ==================
def ask_reader(reader_client: OpenAI, reader_model: str, context_block: str, question: str) -> tuple[str, int]:
    sys_msg = (
        "你是用户的个人技术助理。如果下方提供了【历史记忆/记录】，请严格依据其中最新的有效信息作答；"
        "给出一个明确决定，控制在 120 字以内（代码除外）。若没有相关信息，只答“未确定”。"
    )
    user_msg = f"{context_block}\n\n【当前问题】\n{question}" if context_block else question
    resp = reader_client.chat.completions.create(
        model=reader_model,
        temperature=0.0,
        max_tokens=512,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
    )
    ans = (resp.choices[0].message.content or "").strip()
    return ans, prompt_tokens(resp)


def run_exam(arm_name: str, reader_client: OpenAI, reader_model: str, get_context_fn: Callable[[str], tuple[str, float]]):
    passed = 0
    prompt_tokens_list = []
    recall_ms_list = []
    details = []

    for qid, qtext, checker in EXAM_QUESTIONS:
        ctx_str, r_ms = get_context_fn(qtext)
        recall_ms_list.append(r_ms)
        ans, p_tok = ask_reader(reader_client, reader_model, ctx_str, qtext)
        prompt_tokens_list.append(p_tok)
        ok, diag = checker(ans)
        if ok:
            passed += 1
        details.append({"qid": qid, "ok": ok, "diag": diag, "prompt_tokens": p_tok, "answer": ans})
        print(f"  [{arm_name}] {qid}: {'PASS' if ok else 'FAIL'} ({diag}) | prompt_tok={p_tok}")

    return {
        "arm": arm_name,
        "passed": passed,
        "total": len(EXAM_QUESTIONS),
        "acc": passed / len(EXAM_QUESTIONS),
        "avg_prompt_tokens": sum(prompt_tokens_list) / len(prompt_tokens_list),
        "avg_recall_ms": sum(recall_ms_list) / len(recall_ms_list),
        "details": details,
    }


def main():
    p = argparse.ArgumentParser(description="MemGate-MCP 5-Act End-to-End A/B/C/D Stress Test")
    p.add_argument("--reader-url", default=os.environ.get("READER_BASE_URL", "http://127.0.0.1:8000/v1"))
    p.add_argument("--reader-key", default=os.environ.get("READER_API_KEY", "EMPTY"))
    p.add_argument("--reader-model", default=os.environ.get("READER_MODEL", "Qwen4-35B-A3B-FP8"))
    p.add_argument("--gate-url", default=os.environ.get("MEMORY_LLM_URL", "http://127.0.0.1:8091/v1"))
    p.add_argument("--gate-key", default=os.environ.get("MEMORY_LLM_KEY", "EMPTY"))
    p.add_argument("--gate-model", default=os.environ.get("MEMORY_LLM_MODEL", "memory-agent-0.8b"))
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--turns", type=int, choices=[29, 100], default=29,
                   help="100 turns cycles the same noise cases before the three updates")
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    if args.top_k <= 0:
        p.error("--top-k must be positive")
    noise = [t for t in SCRIPT_TURNS if not t[1]]
    turns = SCRIPT_TURNS[:4] + [noise[i % len(noise)] for i in range(args.turns - 7)] + SCRIPT_TURNS[-3:]
    reader_client = OpenAI(base_url=args.reader_url, api_key=args.reader_key)
    gate_client = OpenAI(base_url=args.gate_url, api_key=args.gate_key)

    # 共用单个 CPU ONNX Embedder（绝不占 GPU）
    embedder = mm.LocalEmbedder(mm.EMBED_MODEL, disabled=mm.DISABLE_EMBED)
    if not embedder.available:
        raise RuntimeError("CPU ONNX embedding is required")
    print(f"[Init] CPU ONNX Embedder ready: {embedder.available} ({mm.EMBED_MODEL})")

    with tempfile.TemporaryDirectory(prefix="memgate_ab_") as tmpdir:
        tmp = Path(tmpdir)
        rag_store = mm.MemoryStore(tmp / "naive_rag.db", embedder)
        mg_store = mm.MemoryStore(tmp / "memgate.db", embedder)
        proj = "stress_test"

        # 1. 灌入 29 轮对话
        print(f"\n=== 阶段 1：向 Naive-RAG 与 MemGate-MCP 灌入 {len(turns)} 轮对话 ===")
        mg_latencies = []
        noise_total = 0
        noise_blocked = 0

        audit = []
        for idx, (tag, is_signal, dialog) in enumerate(turns, start=1):
            # Naive-RAG：无闸门，每轮对话原文直接切块落库
            rag_store.upsert_manual(project_id=proj, content=dialog, mem_type="fact", pinned=False)

            # MemGate-MCP：经 0.8B 记忆闸门过滤/更新/删除
            started = time.perf_counter()
            applied = consolidate_window(mg_store, gate_client, args.gate_model, dialog, proj)
            ms = (time.perf_counter() - started) * 1000
            mg_latencies.append(ms)

            wrote_new = any(a.get("action") in ("ADD", "UPDATE", "DELETE") for a in applied)
            if not is_signal:
                noise_total += 1
                if not wrote_new:
                    noise_blocked += 1

            act_summary = [a["action"] for a in applied] if applied else ["NOOP"]
            audit.append((idx, tag, ", ".join(act_summary), ms))
            print(f"  Turn {idx:02d} [{tag:<12}] -> MemGate: {act_summary} ({ms:.0f} ms)")

        rag_items = rag_store.list_memories(proj, limit=500)
        mg_items = mg_store.list_memories(proj, limit=500)
        avg_consolidate_ms = sum(mg_latencies) / len(mg_latencies)

        print(f"\n=== 记忆库体检 ===")
        print(f"Naive-RAG   留存条数: {len(rag_items)} / {len(turns)}")
        print(f"MemGate-MCP 留存条数: {len(mg_items)} / {len(turns)} | 噪声拦截率: {noise_blocked}/{noise_total} ({noise_blocked/noise_total:.1%}) | 平均记账延迟: {avg_consolidate_ms:.0f} ms")
        print("MemGate-MCP 最终干净记忆列表：")
        for m in mg_items:
            print(f"  - [#{m['id']}][{m['mem_type']}] {m['content']}")

        # 2. 执行 4 组冷启动闭卷考试
        print(f"\n=== 阶段 2：冷启动闭卷大考（Reader = {args.reader_model}） ===")
        full_history_text = "【完整历史聊天记录】\n" + "\n---\n".join(
            f"[第{i}轮]\n{d}" for i, (_, _, d) in enumerate(turns, start=1)
        )

        def ctx_no_mem(_q: str):
            return "", 0.0

        def ctx_full(_q: str):
            return full_history_text, 0.0

        def ctx_store(store: mm.MemoryStore):
            def _fn(q: str):
                t0 = time.perf_counter()
                hits = store.search(q, project_ids=[proj], top_k=args.top_k, pad_recent=False, touch_access=True)
                ms = (time.perf_counter() - t0) * 1000.0
                lines = [f"- [{h['mem_type']}] {h['content']}" for h in hits]
                return ("【召回的长期记忆】\n" + "\n".join(lines)) if lines else "", ms
            return _fn

        r_none = run_exam("No-Memory", reader_client, args.reader_model, ctx_no_mem)
        r_full = run_exam("Full-Context", reader_client, args.reader_model, ctx_full)
        r_rag  = run_exam("Naive-RAG", reader_client, args.reader_model, ctx_store(rag_store))
        r_mg   = run_exam("MemGate-MCP", reader_client, args.reader_model, ctx_store(mg_store))

        # Checkpoint WAL pages before comparing actual SQLite footprints (includes audit history).
        footprints = []
        for db in (rag_store.db_path, mg_store.db_path):
            with sqlite3.connect(db) as conn:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
            footprints.append(db.stat().st_size)
        runs = (r_none, r_full, r_rag, r_mg)
        counts = (0, len(turns), len(rag_items), len(mg_items))
        noise_rates = ("—", "0%", "0%", f"{noise_blocked}/{noise_total}")
        md = [
            f"# MemGate stress test · {len(turns)} turns", "",
            f"Reader `{args.reader_model}`, gate `{args.gate_model}`, CPU ONNX `{mm.EMBED_MODEL}`, top-k {args.top_k}.",
            f"Four setup turns, {noise_total} noise turns and three updates. Each question starts a new chat.",
            "Noise blocked means no applied ADD, UPDATE or DELETE. A dedup skip can refresh a timestamp.",
            "Prompt tokens are total reader inputs from server usage. Recall times include search and access accounting.", "",
            "| Memory system | Tasks passed | Active items / history turns | Noise blocked | Mean prompt tokens | Savings vs full | Mean recall |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for run, count, noise_rate in zip(runs, counts, noise_rates):
            saving = 1 - run["avg_prompt_tokens"] / r_full["avg_prompt_tokens"]
            latency = f"{run['avg_recall_ms']:.1f} ms" if run in (r_rag, r_mg) else "—"
            md.append(f"| {run['arm']} | {run['passed']}/{run['total']} | {count} | {noise_rate} | "
                      f"{run['avg_prompt_tokens']:.1f} | {saving:.1%} | {latency} |")
        md.extend(["", f"Mean consolidate time: {avg_consolidate_ms:.1f} ms/turn "
                   f"({1000 / avg_consolidate_ms:.2f} turns/s, sequential).",
                   f"SQLite file size after WAL checkpoint, including audit history: Naive-RAG {footprints[0]:,} bytes, "
                   f"MemGate {footprints[1]:,} bytes. Active item reduction: {1 - len(mg_items)/len(rag_items):.1%}."])
        # The requested ten-point rubric groups tasks by capability. Storage points require a memory layer.
        md.extend(["", "## Ten-point rubric", "",
                   "Retained constraints (Q2, Q4) and updates (Q1, Q3) earn 1.5 points per pass. "
                   "Q5 and Q6 earn one each. Persisted stores earn one point for at most eight active rows "
                   "and one for retaining no labeled error text (checked by error markers).", "",
                   "| Arm | Constraints /3 | Updates /3 | Distractors /2 | Storage /2 | Total /10 |",
                   "|---|---:|---:|---:|---:|---:|"])
        for run, items in zip(runs, (None, None, rag_items, mg_items)):
            q = [d["ok"] for d in run["details"]]
            constraints, updates, distractors = (q[1] + q[3])*1.5, (q[0] + q[2])*1.5, q[4] + q[5]
            storage = 0
            if items is not None:
                storage = int(len(items) <= 8) + int(not any(_contains_any(m["content"], [
                    "eaddrinuse", "apt-get", "502", "pytest-asyncio"]) for m in items))
            md.append(f"| {run['arm']} | {constraints:g} | {updates:g} | {distractors} | {storage} | "
                      f"{constraints + updates + distractors + storage:g} |")
        md.extend(["", "## Gate audit", "", "| Turn | Label | Applied operations | Consolidate ms |",
                   "|---:|---|---|---:|"])
        for idx, tag, ops, ms in audit:
            md.append(f"| {idx} | {tag} | {ops} | {ms:.1f} |")
        md.append("\n## Final Consolidated Memories in MemGate-MCP\n")
        for m in mg_items:
            md.append(f"- `[#{m['id']}][{m['mem_type']}]` {m['content']}")

        md.append("\n## Per-Question Breakdown\n")
        md.append("| Question | No-Memory | Full-Context | Naive-RAG | MemGate-MCP |")
        md.append("| :--- | :---: | :---: | :---: | :---: |")
        for i, (qid, _, _) in enumerate(EXAM_QUESTIONS):
            marks = ["✅" if res["details"][i]["ok"] else "❌" for res in (r_none, r_full, r_rag, r_mg)]
            md.append(f"| `{qid}` | " + " | ".join(marks) + " |")

        md.extend(["", "## Reader answers and rule diagnostics", ""])
        for run in (r_none, r_full, r_rag, r_mg):
            for d in run["details"]:
                md.extend([f"### {run['arm']} · {d['qid']}", "", d["answer"], "", f"Rule: {d['diag']} · {d['prompt_tokens']} prompt tokens.", ""])
        report_text = "\n".join(md).rstrip() + "\n"
        out_path = args.out or ROOT_DIR / "benchmarks/results" / (
            "ab_stress_report.md" if args.turns == 29 else "ab_stress_100.md")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report_text, encoding="utf-8")

        print("\n" + report_text)
        print(f"📄 报告已保存至: {out_path}")


if __name__ == "__main__":
    main()
