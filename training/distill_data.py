# -*- coding: utf-8 -*-
"""MemGate 训练管线 · 1/3 — Teacher 蒸馏（distill_data.py）

用强模型（Teacher）批量蒸馏 3,000 条高质量中文 Agent 长期记忆管理样本：
8 大领域池 × 8 场景池（ADD/UPDATE/DELETE/NOOP/干扰旧记忆/多轮对话/代问拦截），约 35% 负样本。
产出 memory_train.jsonl / memory_val.jsonl（SFT prompt/completion 格式），支持断点续传。

运行（Colab 自动挂盘；本地先设工作目录）：
    export TEACHER_API_KEY="sk-..."                       # 必填
    export TEACHER_BASE_URL="http://localhost:8000/v1"    # 可选，默认本地 vLLM
    export TEACHER_MODEL="Qwen4-35B-A3B-FP8"              # 可选
    export MEMORY_WORK_DIR=/path/to/workdir               # 本地必填（Colab 默认 Google Drive）
    python3 distill_data.py
"""

import importlib.util
import os
import subprocess
import sys

for _pkg in ("openai",):
    if importlib.util.find_spec(_pkg) is None:
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "-U", _pkg])

try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

import hashlib
import json
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

WORK_DIR = Path(os.environ.get("MEMORY_WORK_DIR", "/content/drive/MyDrive/qwen35_memory_agent"))
WORK_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH = WORK_DIR / "distill_cache.jsonl"   # 断点续传缓存
DATA_PATH  = WORK_DIR / "memory_train.jsonl"    # train_sft.py 直接读取
VAL_PATH   = WORK_DIR / "memory_val.jsonl"      # 独立验证集（eval_memory.py）

SYSTEM_PROMPT = """你是 Agent 长期记忆管理器。根据【已有记忆】和【最新对话】，判断需要执行的记忆操作，严格只输出紧凑 JSON：{"ops":[...]}
操作格式（严格区分字段）：
- 新增：{"action":"ADD","type":"preference|fact|project|constraint","content":"原子事实","confidence":0.95}（禁止包含 target_id）
- 更新：{"action":"UPDATE","target_id":"已有id","type":"preference|fact|project|constraint","content":"更新后的原子事实","confidence":0.95}
- 删除：{"action":"DELETE","target_id":"已有id"}
规则：
1. 仅记录对未来长期有用的用户本人稳定事实、偏好、项目进展或明确约束；
2. 闲聊、翻译查词、一次性报错、假设讨论、或帮朋友/同事代问的信息一律不记，输出 {"ops":[]}；
3. 若新信息更新或推翻了【已有记忆】，必须用 UPDATE/DELETE 并写明更新后的新内容，禁止重复 ADD。"""


def to_user_text(existing, dialog):
    return f"【已有记忆】\n{json.dumps(existing, ensure_ascii=False)}\n\n【最新对话】\n{dialog}"


# ====== 配置区（密钥走环境变量，勿写死：Colab 用 userdata/secrets，本地用 shell env）======
RUN_DISTILL      = True
TEACHER_BASE_URL = os.environ.get("TEACHER_BASE_URL", "http://localhost:8000/v1")  # 教师模型 vLLM 端点
TEACHER_API_KEY  = os.environ["TEACHER_API_KEY"]                                     # 必填：教师模型 API Key
TEACHER_MODEL    = os.environ.get("TEACHER_MODEL", "Qwen4-35B-A3B-FP8")              # 教师模型名
TARGET_SAMPLES   = 3200                         # 3000 训练 + 200 验证
BATCH_SIZE       = 10                           # 每批10条比15条更不易偷懒截断
MAX_WORKERS      = 6                            # 并发线程数（若触发限流可降到 3）
# ===================

DOMAIN_POOL = [
    "后端/AI算法开发与模型训练", "前端/3D图形/桌面工具开发", "家庭网络/NAS/硬件折腾",
    "职场办公/项目管理/会议协作", "日常饮食/作息/运动习惯", "消费决策/旅行/交通偏好",
    "写作风格/沟通禁忌/汇报要求", "学习计划/外语/副业探索"
]

SCENARIO_POOL = [
    "从零新增1~2条长期偏好或技术栈事实(ADD)",
    "在5~10条干扰旧记忆中精准定位某1条做状态更新(UPDATE)",
    "用户明确弃用旧方案并切换新方案(DELETE旧id + ADD新规则)",
    "已有记忆里已经记录了相同或近义信息，绝对不要重复添加(NOOP: ops=[])",
    "帮同事、朋友、家人或客户代问需求，不能污染用户本人画像(NOOP: ops=[])",
    "纯翻译、查语法、一次性报错排查、临时调试命令(NOOP: ops=[])",
    "假设性探讨（如'如果以后做X怎么办'）尚未确定，不应落库(NOOP: ops=[])",
    "4~6轮较长对话，前几轮在闲聊排错，仅最后埋了1条真实约束或项目进展"
]


def validate_sample(item):
    """严格清洗：过滤格式非法或 target_id 凭空编造的脏样本"""
    if not isinstance(item, dict):
        return False
    existing = item.get("existing")
    dialog = item.get("dialog")
    ops = item.get("output", {}).get("ops")
    if not isinstance(existing, list) or not isinstance(dialog, str) or not isinstance(ops, list):
        return False
    valid_ids = {m.get("id") for m in existing if isinstance(m, dict) and "id" in m}
    for op in ops:
        act = op.get("action")
        if act == "ADD":
            op.pop("target_id", None)  # 强制去掉 Teacher 偶尔误带的 target_id
        if act not in ("ADD", "UPDATE", "DELETE"):
            return False
        if act in ("UPDATE", "DELETE") and op.get("target_id") not in valid_ids:
            return False
        if act in ("ADD", "UPDATE") and not op.get("content"):
            return False
    return True


# 1. 读取历史缓存（支持断线续跑）
records = []
seen_hashes = set()
if CACHE_PATH.exists():
    with open(CACHE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            try:
                it = json.loads(line)
                h = hashlib.md5(it["dialog"].encode("utf-8")).hexdigest()
                if h not in seen_hashes and validate_sample(it):
                    seen_hashes.add(h)
                    records.append(it)
            except Exception:
                pass
print(f"已从缓存恢复 {len(records)} 条有效样本")


# 2. 并发蒸馏补齐至 TARGET_SAMPLES
if RUN_DISTILL and len(records) < TARGET_SAMPLES:
    client = OpenAI(base_url=TEACHER_BASE_URL, api_key=TEACHER_API_KEY)
    lock = threading.Lock()
    need = TARGET_SAMPLES - len(records)
    num_batches = (need // BATCH_SIZE) + 12  # 多预留少量余量抵消去重和清洗损耗

    def fetch_batch(batch_idx):
        domains = random.sample(DOMAIN_POOL, 2)
        scenarios = random.sample(SCENARIO_POOL, 4)
        heavy_distractor = (batch_idx % 2 == 0)
        distractor_rule = (
            "本批至少一半样本的 existing 列表必须包含 5~10 条语义相近但无需修改的干扰旧记忆（id如 m_01~m_10），模拟真实向量库召回。"
            if heavy_distractor else
            "existing 列表可为空或包含 1~4 条旧记忆。"
        )
        prompt = f"""请合成 {BATCH_SIZE} 条高质量中文（可自然夹杂常见英文技术词）Agent 长期记忆管理训练样本。
【本批主题领域】：{domains}
【重点覆盖场景】：{scenarios}
【关键要求】：
1. 至少 3~4 条为负样本（output 严格为 {{"ops": []}}）；
2. {distractor_rule}
3. 对话风格贴近真实用户口语，部分样本包含 3~6 轮连续对话，不要像教科书；
4. 若 action 为 UPDATE 或 DELETE，target_id 必须严格存在于该样本的 existing 中。

严格输出 JSON 对象 {{"items": [...]}}，每项结构：
{{"existing": [{{"id":"m_01","content":"..."}}], "dialog": "User: ...\\nAssistant: ...", "output": {{"ops": [{{"action":"ADD|UPDATE|DELETE","target_id":"仅UPDATE/DELETE需要","type":"preference|fact|project|constraint","content":"...","confidence":0.95}}]}}}}"""

        for retry in range(3):
            try:
                resp = client.chat.completions.create(
                    model=TEACHER_MODEL,
                    temperature=0.95,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": '你是严谨的数据合成专家，只输出合法 JSON：{"items": [...]}。'},
                        {"role": "user", "content": prompt}
                    ]
                )
                raw = json.loads(resp.choices[0].message.content)
                return [it for it in raw.get("items", []) if validate_sample(it)]
            except Exception as e:
                if retry == 2:
                    print(f"[批次 {batch_idx}] 失败跳过: {e}")
                    return []
                time.sleep(2 * (retry + 1))

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(fetch_batch, i) for i in range(num_batches)]
        for fut in as_completed(futures):
            valid_items = fut.result()
            if not valid_items:
                continue
            with lock:
                if len(records) >= TARGET_SAMPLES:
                    continue
                new_lines = []
                for it in valid_items:
                    h = hashlib.md5(it["dialog"].encode("utf-8")).hexdigest()
                    if h not in seen_hashes:
                        seen_hashes.add(h)
                        records.append(it)
                        new_lines.append(json.dumps(it, ensure_ascii=False) + "\n")
                if new_lines:
                    with open(CACHE_PATH, "a", encoding="utf-8") as cf:
                        cf.writelines(new_lines)
                if len(records) % 100 < BATCH_SIZE or len(records) >= TARGET_SAMPLES:
                    noop_cnt = sum(1 for r in records if len(r["output"]["ops"]) == 0)
                    print(f"进度: {len(records)}/{TARGET_SAMPLES} | 负样本(NOOP)占比: {noop_cnt/len(records):.1%}")

# 3. 切分训练集与独立验证集（保留 200 条测真实指标）
random.seed(42)
random.shuffle(records)
val_records = records[:200]
train_records = records[200:]


def write_sft_jsonl(path, items):
    with open(path, "w", encoding="utf-8") as f:
        for r in items:
            row = {
                "system": SYSTEM_PROMPT,
                "user": to_user_text(r["existing"], r["dialog"]),
                "assistant": json.dumps(r["output"], ensure_ascii=False, separators=(",", ":"))
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


write_sft_jsonl(DATA_PATH, train_records)
write_sft_jsonl(VAL_PATH, val_records)


# 4. 打印最终分布体检
def stats(items, name):
    noop = sum(1 for r in items if not r["output"]["ops"])
    acts = {"ADD": 0, "UPDATE": 0, "DELETE": 0}
    for r in items:
        for op in r["output"]["ops"]:
            acts[op["action"]] += 1
    print(f"✅ {name}: {len(items)} 条 | NOOP={noop} ({noop/len(items):.1%}) | ops分布={acts}")


stats(train_records, "训练集 memory_train.jsonl")
stats(val_records, "验证集 memory_val.jsonl")

for i, line in enumerate(random.sample(lines := DATA_PATH.read_text(encoding="utf-8").splitlines(), 3), 1):
    row = json.loads(line)
    print(f"===== 抽查样本 {i} =====")
    print(row["user"])
    print("【期望输出】:", row["assistant"], "\n")