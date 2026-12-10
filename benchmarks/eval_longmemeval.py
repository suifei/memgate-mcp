#!/usr/bin/env python3
"""
LongMemEval 公开基准评测脚本（支持 MemGate-MCP vs Naive-RAG vs No-Memory）
自动拉取官方 xiaowu0162/longmemeval-cleaned (oracle / s_cleaned)，也支持本地中文版 JSON。

推荐两步跑法：
  1) 5 分钟快速摸底（Oracle 证据会话，专测 knowledge-update & abstention）：
     python benchmarks/eval_longmemeval.py --split oracle --types knowledge-update,abstention --limit 40 --modes naive-rag,memgate

  2) 正式 LongMemEval-S（每题 ~40 会话长噪声，最能体现 MemGate 抗污染优势）：
     python benchmarks/eval_longmemeval.py --split s_cleaned --types knowledge-update,abstention --limit 50 --modes naive-rag,memgate
"""

import argparse
import hashlib
import json
import os
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from huggingface_hub import hf_hub_download
from openai import OpenAI
from tqdm import tqdm

from bench_common import InvalidGateJSON, ROOT_DIR, consolidate_window, mm, prompt_tokens



# ================== 题目分类与滑窗切分 ==================
def get_category(item: dict) -> str:
    """LongMemEval 官方约定：question_id 以 _abs 结尾为拒答题（abstention）"""
    if str(item.get("question_id", "")).endswith("_abs"):
        return "abstention"
    return str(item.get("question_type", "unknown"))


def iter_session_windows(sessions: list, dates: list, pairs_per_window: int = 2):
    """将多会话历史按时间顺切片为 2 轮对话（4 条消息）的紧凑窗口，带上日期标签"""
    for s_idx, sess in enumerate(sessions):
        date_str = str(dates[s_idx]) if s_idx < len(dates) else ""
        if not sess:
            continue
        step = max(2, pairs_per_window * 2)
        for i in range(0, len(sess), step):
            chunk = sess[i : i + step]
            lines = [f"[Date: {date_str}]"] if date_str else []
            for turn in chunk:
                role = "User" if turn.get("role") == "user" else "Assistant"
                content = (turn.get("content") or "").strip()
                if len(content) > 800:
                    content = content[:800] + "..."
                lines.append(f"{role}: {content}")
            text = "\n".join(lines).strip()
            if text:
                yield text


def answer_question(reader_client: OpenAI, reader_model: str, question: str, q_date: str, memories: list[dict]) -> tuple[str, int]:
    if memories:
        mem_lines = [f"- [{m['mem_type']}] {m['content']}" for m in memories]
        context = "Retrieved long-term memories (ordered by relevance):\n" + "\n".join(mem_lines)
    else:
        context = "Retrieved long-term memories: (none)"

    sys_msg = (
        "You are a helpful personal assistant with long-term memory. "
        "Answer the user's question concisely using ONLY the retrieved memories. "
        "If the memories do not contain enough information to answer the question, explicitly say you don't have that information."
    )
    user_msg = f"{context}\n\nCurrent Date: {q_date}\nQuestion: {question}"
    resp = reader_client.chat.completions.create(
        model=reader_model,
        temperature=0.0,
        max_tokens=256,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
    )
    ans = (resp.choices[0].message.content or "").strip()
    return ans, prompt_tokens(resp)


# Official LongMemEval category prompts, reproduced under LongMemEval-LICENSE.
def get_anscheck_prompt(task, question, answer, response, abstention=False):
    if not abstention:
        if task in ['single-session-user', 'single-session-assistant', 'multi-session']:
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            prompt = template.format(question, answer, response)
        elif task == 'temporal-reasoning':
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            prompt = template.format(question, answer, response)
        elif task == 'knowledge-update':
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            prompt = template.format(question, answer, response)
        elif task == 'single-session-preference':
            template = "I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            prompt = template.format(question, answer, response)
        else:
            raise NotImplementedError
    else:
        template = "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only."
        prompt = template.format(question, answer, response)
    return prompt


def judge_answer(judge_client: OpenAI, judge_model: str, category: str, question: str, gold_answer: str, pred_answer: str) -> bool:
    prompt = get_anscheck_prompt(category, question, gold_answer, pred_answer, category == "abstention")
    resp = judge_client.chat.completions.create(
        model=judge_model,
        temperature=0.0,
        max_tokens=16,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        messages=[{"role": "user", "content": prompt}],
    )
    verdict = (resp.choices[0].message.content or "").strip().lower()
    if verdict.rstrip(".!") not in {"yes", "no"}:
        raise ValueError(f"Non-binary judge verdict: {verdict!r}")
    return verdict.startswith("yes")


def load_dataset(split: str, data_file: Optional[str]) -> tuple[list[dict], str]:
    if data_file:
        path = Path(data_file)
    else:
        fname = "longmemeval_oracle.json" if split == "oracle" else "longmemeval_s_cleaned.json"
        print(f"[Data] Downloading/loading xiaowu0162/longmemeval-cleaned :: {fname} ...")
        path = Path(hf_hub_download(repo_id="xiaowu0162/longmemeval-cleaned", filename=fname, repo_type="dataset"))
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def sample_balanced(items: list[dict], types_filter: list[str], limit: int) -> list[dict]:
    if types_filter:
        items = [it for it in items if get_category(it) in types_filter]
    if limit <= 0 or len(items) <= limit:
        return items
    # 按类别均匀抽样，确保每个关注的类别都有代表性题量
    buckets = defaultdict(list)
    for it in items:
        buckets[get_category(it)].append(it)
    out = []
    keys = sorted(buckets.keys())
    idx = 0
    while len(out) < limit:
        added = False
        for k in keys:
            if idx < len(buckets[k]) and len(out) < limit:
                out.append(buckets[k][idx])
                added = True
        if not added:
            break
        idx += 1
    return out


def eval_mode(
    mode: str,
    samples: list[dict],
    embedder: mm.LocalEmbedder,
    gate_client: OpenAI,
    gate_model: str,
    reader_client: OpenAI,
    reader_model: str,
    judge_client: OpenAI,
    judge_model: str,
    cache_file: Path,
    top_k: int,
    jobs: int,
) -> list[dict]:
    # 读取断点续跑缓存
    done_map = {}
    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_map[rec["question_id"]] = rec
        print(f"[{mode}] Resumed {len(done_map)} completed questions from {cache_file.name}")

    cache_file.parent.mkdir(parents=True, exist_ok=True)

    def evaluate(item):
        qid = str(item["question_id"])
        cat = get_category(item)
        q_text = item["question"]
        q_date = str(item.get("question_date", ""))
        gold = str(item.get("answer", ""))
        sessions = item.get("haystack_sessions", [])
        dates = item.get("haystack_dates", [])

        t0 = time.perf_counter()
        windows = list(iter_session_windows(sessions, dates, pairs_per_window=2))
        invalid_windows = []
        stored_count = 0
        hits = []

        if mode in ("memgate", "naive-rag"):
            with tempfile.TemporaryDirectory(prefix=f"lme_{mode}_") as td:
                store = mm.MemoryStore(Path(td) / "mem.db", embedder)
                proj = qid
                for index, w in enumerate(windows, start=1):
                    if mode == "naive-rag":
                        store.upsert_manual(project_id=proj, content=w, mem_type="fact", pinned=False)
                    else:
                        try:
                            consolidate_window(store, gate_client, gate_model, w, proj)
                        except InvalidGateJSON:
                            # Production returns an unsuccessful write. Keep the unmodified store,
                            # count the failure and still grade the downstream answer.
                            invalid_windows.append(index)
                stored_count = store.stats()["active_memories"]
                hits = store.search(q_text, project_ids=[proj], top_k=top_k, pad_recent=False, touch_access=False)

        pred, prompt_tokens = answer_question(reader_client, reader_model, q_text, q_date, hits)
        correct = judge_answer(judge_client, judge_model, cat, q_text, gold, pred)
        elapsed_s = round(time.perf_counter() - t0, 2)

        return {
            "mode": mode,
            "invalid_json_windows": invalid_windows,
            "question_id": qid,
            "category": cat,
            "correct": correct,
            "windows_in": len(windows),
            "stored_memories": stored_count,
            "prompt_tokens": prompt_tokens,
            "elapsed_s": elapsed_s,
            "question": q_text,
            "gold": gold,
            "pred": pred,
        }
    pending = [item for item in samples if str(item["question_id"]) not in done_map]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(evaluate, item) for item in pending]
        try:
            for future in tqdm(as_completed(futures), total=len(futures), desc=f"LongMemEval [{mode}]"):
                rec = future.result()
                with cache_file.open("a", encoding="utf-8") as cf:
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_map[rec["question_id"]] = rec
        finally:
            for future in futures:
                future.cancel()
    return [done_map[str(item["question_id"])] for item in samples]


def main():
    p = argparse.ArgumentParser(description="Evaluate MemGate-MCP on LongMemEval")
    p.add_argument("--split", choices=["oracle", "s_cleaned"], default="oracle")
    p.add_argument("--data-file", default="", help="可选：指定本地 JSON 路径（如中文版 LongMemEval-ZH）")
    p.add_argument("--types", default="knowledge-update,abstention,single-session-preference", help="逗号分隔类别，留空表示全部类别")
    p.add_argument("--limit", type=int, default=30, help="抽样题数（0 表示全量跑）")
    p.add_argument("--modes", default="naive-rag,memgate", help="可选: no-memory,naive-rag,memgate")
    p.add_argument("--jobs", type=int, default=1, help="Concurrent independent questions; windows stay sequential within each store")
    p.add_argument("--top-k", type=int, default=8)

    p.add_argument("--gate-url", default=os.environ.get("MEMORY_LLM_URL", "http://127.0.0.1:8091/v1"))
    p.add_argument("--gate-key", default=os.environ.get("MEMORY_LLM_KEY", "EMPTY"))
    p.add_argument("--gate-model", default=os.environ.get("MEMORY_LLM_MODEL", "memory-agent-0.8b"))

    p.add_argument("--reader-url", default=os.environ.get("READER_BASE_URL", "http://127.0.0.1:8000/v1"))
    p.add_argument("--reader-key", default=os.environ.get("READER_API_KEY", "EMPTY"))
    p.add_argument("--reader-model", default=os.environ.get("READER_MODEL", "Qwen4-35B-A3B-FP8"))

    p.add_argument("--judge-url", default=os.environ.get("JUDGE_BASE_URL", ""))
    p.add_argument("--judge-key", default=os.environ.get("JUDGE_API_KEY", ""))
    p.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", ""))

    p.add_argument("--out", default=str(ROOT_DIR / "benchmarks/results/longmemeval_report.md"))
    args = p.parse_args()

    raw_data, dataset_sha = load_dataset(args.split, args.data_file or None)
    types_filter = [t.strip() for t in args.types.split(",") if t.strip()]
    samples = sample_balanced(raw_data, types_filter, args.limit)
    print(f"[Data] Selected {len(samples)} questions | categories: {sorted({get_category(s) for s in samples})}")

    embedder = mm.LocalEmbedder(mm.EMBED_MODEL, disabled=mm.DISABLE_EMBED)
    if not samples or args.limit < 0 or args.top_k < 1 or args.jobs < 1:
        p.error("Check --types, --limit and --top-k: a nonempty sample is required")
    gate_client = OpenAI(base_url=args.gate_url, api_key=args.gate_key)
    reader_client = OpenAI(base_url=args.reader_url, api_key=args.reader_key)
    # Judge 默认复用 Reader，也可通过 --judge-* 单独指定更强裁判模型
    judge_client = OpenAI(
        base_url=args.judge_url or args.reader_url,
        api_key=args.judge_key or args.reader_key,
    )
    judge_model = args.judge_model or args.reader_model

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if not modes or set(modes) - {"no-memory", "naive-rag", "memgate"}:
        p.error("Unknown --modes value")
    if set(modes) - {"no-memory"} and not embedder.available:
        raise RuntimeError("CPU ONNX embedding is required")
    # Keys and local data paths are never part of saved provenance.
    protocol = hashlib.sha256()
    for file in (Path(__file__), Path(__file__).with_name("bench_common.py"), Path(mm.__file__)):
        protocol.update(file.read_bytes())
    config = [dataset_sha, args.reader_url, args.reader_model, args.judge_url or args.reader_url,
              judge_model, args.gate_url, args.gate_model, args.top_k, mm.EMBED_MODEL,
              mm.DEDUP_THRESHOLD, mm.HALF_LIFE_DAYS, protocol.hexdigest()]
    run_hash = hashlib.sha256(json.dumps(config).encode()).hexdigest()[:20]
    cache_dir = ROOT_DIR / "benchmarks/cache/longmemeval"
    all_runs = {}

    for mode in modes:
        tag = Path(args.data_file).stem if args.data_file else args.split
        cache_file = cache_dir / run_hash / f"{tag}_{mode}.jsonl"
        all_runs[mode] = eval_mode(
            mode=mode,
            samples=samples,
            embedder=embedder,
            gate_client=gate_client,
            gate_model=args.gate_model,
            reader_client=reader_client,
            reader_model=args.reader_model,
            judge_client=judge_client,
            judge_model=judge_model,
            cache_file=cache_file,
            top_k=args.top_k,
            jobs=args.jobs,
        )

    # 汇总 Markdown 报告
    categories = sorted({r["category"] for runs in all_runs.values() for r in runs})
    md = [
        f"# LongMemEval Benchmark Report (`{Path(args.data_file).name or args.split}`)\n",
        f"- **Dataset SHA256**: `{dataset_sha}`",
        f"- **Retrieval**: top {args.top_k}, four messages/window, first 800 characters/message. Stable round-robin over categories in source order.",
        f"- **Questions Evaluated**: {len(samples)}",
        f"- **Reader LLM**: `{args.reader_model}` | **Judge LLM**: `{judge_model}`",
        f"- **Memory Gate**: `{args.gate_model}` (CPU `llama-server`) + `{mm.EMBED_MODEL}` (CPU ONNX)\n",
        "## Overall Summary\n",
        "| Mode | Overall Acc | Avg Stored Memories / Q | Compression Ratio | Avg Prompt Tokens |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for mode in modes:
        recs = all_runs[mode]
        acc = sum(1 for r in recs if r["correct"]) / max(len(recs), 1)
        avg_mem = sum(r["stored_memories"] for r in recs) / max(len(recs), 1)
        avg_win = sum(r["windows_in"] for r in recs) / max(len(recs), 1)
        comp = f"{(1 - avg_mem / max(avg_win, 1)):.1%}" if mode != "no-memory" else "-"
        avg_tok = sum(r["prompt_tokens"] for r in recs) / max(len(recs), 1)
        md.append(f"| `{mode}` | **{acc:.1%}** ({sum(r['correct'] for r in recs)}/{len(recs)}) | {avg_mem:.1f} (from {avg_win:.1f} windows) | {comp} | {avg_tok:.0f} |")

    md.append("\n## Per-Category Accuracy\n")
    md.append("| Category | " + " | ".join(f"`{m}`" for m in modes) + " |")
    md.append("| :--- | " + " | ".join(":---:" for _ in modes) + " |")
    for cat in categories:
        cells = []
        for mode in modes:
            sub = [r for r in all_runs[mode] if r["category"] == cat]
            if not sub:
                cells.append("-")
            else:
                c = sum(1 for r in sub if r["correct"])
                cells.append(f"{c/len(sub):.1%} ({c}/{len(sub)})")
        md.append(f"| `{cat}` | " + " | ".join(cells) + " |")

    if "memgate" in all_runs:
        gate_runs = all_runs["memgate"]
        errors = sum(len(r["invalid_json_windows"]) for r in gate_runs)
        total_windows = sum(r["windows_in"] for r in gate_runs)
        md.append(f"\nInvalid gate JSON: {errors}/{total_windows} windows. Each failed write left the store unchanged. All questions were scored.")
    if {"naive-rag", "memgate"} <= all_runs.keys():
        baseline = sum(r["prompt_tokens"] for r in all_runs["naive-rag"])
        gated = sum(r["prompt_tokens"] for r in all_runs["memgate"])
        md.append(f"\nReader input token reduction against append-only RAG: {1 - gated/baseline:.1%}.")
    md.extend(["", "## Per-question results", "", "| ID | Category | " + " | ".join(modes) + " |", "|---|---|" + "---|" * len(modes)])
    for i, sample in enumerate(samples):
        marks = ["pass" if all_runs[m][i]["correct"] else "fail" for m in modes]
        md.append(f"| {sample['question_id']} | {get_category(sample)} | " + " | ".join(marks) + " |")
    report_text = "\n".join(md) + "\n"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report_text, encoding="utf-8")
    print("\n".join(md[:16]))
    print(f"📄 报告已保存至: {out_path}")


if __name__ == "__main__":
    main()
