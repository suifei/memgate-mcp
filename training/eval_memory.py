# -*- coding: utf-8 -*-
"""MemGate 训练管线 · 3/3 — 200 条自动化评测（eval_memory.py）

evaluate_model() 在独立验证集上输出 8 项指标：
JSON 合法率 / Schema 严格合规 / target_id 幻觉率 / NOOP 拦截率(误记率) / 漏记率 /
操作类型精确匹配 / UPDATE-DELETE target_id F1 / 抽取内容 Bigram F1，
并可导出错题本 eval_bad_cases.jsonl（v2 微调纠偏素材）。

默认对 baseline（原版 Qwen3.5-0.8B）与微调版各跑一遍，产出对照报告（即 README 的 Benchmark 表）。

运行（数据来自 distill_data.py 的 memory_val.jsonl）：
    export MEMORY_WORK_DIR=/path/to/workdir   # 本地必填（Colab 默认 Google Drive）
    python3 eval_memory.py
"""

import gc
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

for _pkg in ("torch", "transformers", "tqdm"):
    if importlib.util.find_spec(_pkg) is None:
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "-U", _pkg])

try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

WORK_DIR  = Path(os.environ.get("MEMORY_WORK_DIR", "/content/drive/MyDrive/qwen35_memory_agent"))
VAL_PATH  = WORK_DIR / "memory_val.jsonl"
FINAL_DIR = str(WORK_DIR / "qwen35-0.8b-memory-v1")
BAD_CASE_PATH = WORK_DIR / "eval_bad_cases.jsonl"


def extract_existing_ids(user_text):
    """从输入文本中解析出合法的已有记忆 ID 集合，用于抓伪造 ID"""
    try:
        part = user_text.split("【已有记忆】\n", 1)[1].split("\n\n【最新对话】", 1)[0]
        arr = json.loads(part)
        return {m["id"] for m in arr if isinstance(m, dict) and "id" in m}
    except Exception:
        return set()


def char_bigram_f1(pred_str, gold_str):
    """轻量中文/混合文本内容重合度（零额外依赖）"""
    def bigrams(s):
        s = re.sub(r"\s+", "", str(s or "").lower())
        return [s[i:i+2] for i in range(len(s) - 1)] if len(s) >= 2 else ([s] if s else [])
    p_bg, g_bg = Counter(bigrams(pred_str)), Counter(bigrams(gold_str))
    if not p_bg or not g_bg:
        return 0.0
    overlap = sum((p_bg & g_bg).values())
    if overlap == 0:
        return 0.0
    prec = overlap / sum(p_bg.values())
    rec = overlap / sum(g_bg.values())
    return 2 * prec * rec / (prec + rec)


def check_schema(ops, valid_ids):
    """严格检查字段合规性与 target_id 幻觉"""
    schema_ok = True
    hallucinated_id = False
    for op in ops:
        if not isinstance(op, dict):
            return False, False
        act = op.get("action")
        if act not in ("ADD", "UPDATE", "DELETE"):
            schema_ok = False
        elif act == "ADD":
            if "target_id" in op or not op.get("content"):
                schema_ok = False
        elif act in ("UPDATE", "DELETE"):
            tid = op.get("target_id")
            if not tid:
                schema_ok = False
            elif tid not in valid_ids:
                hallucinated_id = True
            if act == "UPDATE" and not op.get("content"):
                schema_ok = False
    return schema_ok, hallucinated_id


def evaluate_model(model_path, label="Model", save_bad_cases=False):
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    eval_dtype = torch.bfloat16 if use_bf16 else torch.float32
    batch_size = 16 if use_bf16 else 4

    with open(VAL_PATH, "r", encoding="utf-8") as f:
        val_data = [json.loads(line) for line in f if line.strip()]

    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=eval_dtype, device_map="auto"
    ).eval()

    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for r in val_data
    ]

    preds_raw = []
    t0 = time.time()
    try:
        for i in tqdm(range(0, len(prompts), batch_size), desc=f"评测 [{label}]"):
            batch_prompts = prompts[i:i + batch_size]
            inputs = tok(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1536,
            ).to(model.device)
            input_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            gen_ids = out[:, input_len:]
            preds_raw.extend(tok.batch_decode(gen_ids, skip_special_tokens=True))
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    elapsed = time.time() - t0

    # 统计核心指标
    total = len(val_data)
    json_ok_cnt = 0
    schema_ok_cnt = 0
    halluc_id_cnt = 0

    gold_noop = pred_noop_on_gold_noop = 0     # NOOP 拦截准确率（1 - 误记率）
    gold_pos  = pred_noop_on_gold_pos  = 0     # 漏记率
    action_exact_cnt = 0                       # 操作类型组合完全一致

    # UPDATE / DELETE 目标 ID 精准度（微平均 F1）
    ud_tp = ud_fp = ud_fn = 0
    # 内容重合度（针对命中的 ADD / UPDATE）
    content_f1_scores = []
    bad_cases = []

    for idx, (row, raw_text) in enumerate(zip(val_data, preds_raw)):
        gold_ops = json.loads(row["assistant"])["ops"]
        valid_ids = extract_existing_ids(row["user"])
        text = raw_text.strip()

        try:
            parsed = json.loads(text)
            assert isinstance(parsed, dict) and isinstance(parsed.get("ops"), list)
            pred_ops = parsed["ops"]
            json_ok_cnt += 1
        except Exception:
            pred_ops = None
            bad_cases.append({"idx": idx, "error": "INVALID_JSON", "user": row["user"], "gold": gold_ops, "pred_raw": text})
            if len(gold_ops) == 0:
                gold_noop += 1
            else:
                gold_pos += 1
                ud_fn += sum(1 for o in gold_ops if o["action"] in ("UPDATE", "DELETE"))
            continue

        s_ok, h_id = check_schema(pred_ops, valid_ids)
        if s_ok:
            schema_ok_cnt += 1
        if h_id:
            halluc_id_cnt += 1

        # NOOP 与漏记统计
        err_tags = []
        if not s_ok:
            err_tags.append("SCHEMA_ERR")
        if h_id:
            err_tags.append("HALLUCINATED_ID")

        if len(gold_ops) == 0:
            gold_noop += 1
            if len(pred_ops) == 0:
                pred_noop_on_gold_noop += 1
            else:
                err_tags.append("FALSE_POSITIVE_WRITE")
        else:
            gold_pos += 1
            if len(pred_ops) == 0:
                pred_noop_on_gold_pos += 1
                err_tags.append("FALSE_NEGATIVE_MISS")

        # 操作类型组合完全匹配
        g_acts = Counter(o["action"] for o in gold_ops)
        p_acts = Counter(o.get("action") for o in pred_ops)
        if g_acts == p_acts:
            action_exact_cnt += 1
        elif not err_tags:
            err_tags.append("ACTION_MISMATCH")

        # UPDATE / DELETE (action, target_id) 命中统计
        g_ud = {(o["action"], o.get("target_id")) for o in gold_ops if o["action"] in ("UPDATE", "DELETE")}
        p_ud = {(o.get("action"), o.get("target_id")) for o in pred_ops if o.get("action") in ("UPDATE", "DELETE")}
        ud_tp += len(g_ud & p_ud)
        ud_fp += len(p_ud - g_ud)
        ud_fn += len(g_ud - p_ud)
        if g_ud != p_ud and "TARGET_ID_MISMATCH" not in err_tags:
            err_tags.append("TARGET_ID_MISMATCH")

        # 内容质量（ADD 与命中的 UPDATE）
        g_upd = {o.get("target_id"): o.get("content", "") for o in gold_ops if o["action"] == "UPDATE"}
        for po in pred_ops:
            if po.get("action") == "UPDATE" and po.get("target_id") in g_upd:
                content_f1_scores.append(char_bigram_f1(po.get("content", ""), g_upd[po["target_id"]]))
        g_adds = [o.get("content", "") for o in gold_ops if o["action"] == "ADD"]
        p_adds = [o.get("content", "") for o in pred_ops if o.get("action") == "ADD"]
        for pa in p_adds:
            if g_adds:
                content_f1_scores.append(max(char_bigram_f1(pa, ga) for ga in g_adds))

        if err_tags:
            bad_cases.append({
                "idx": idx, "errors": err_tags,
                "user": row["user"], "gold": gold_ops, "pred": pred_ops
            })

    ud_prec = ud_tp / (ud_tp + ud_fp) if (ud_tp + ud_fp) else 0.0
    ud_rec  = ud_tp / (ud_tp + ud_fn) if (ud_tp + ud_fn) else 0.0
    ud_f1   = 2 * ud_prec * ud_rec / (ud_prec + ud_rec) if (ud_prec + ud_rec) else 0.0
    avg_cf1 = sum(content_f1_scores) / len(content_f1_scores) if content_f1_scores else 0.0

    metrics = {
        "模型": label,
        "样本数 / 耗时": f"{total} 条 / {elapsed:.1f}s ({total/elapsed:.1f} 条/s)",
        "1. JSON 合法率": f"{json_ok_cnt/total:.1%} ({json_ok_cnt}/{total})",
        "2. Schema 严格合规率": f"{schema_ok_cnt/total:.1%} ({schema_ok_cnt}/{total})",
        "3. 伪造 target_id 率 (越低越好)": f"{halluc_id_cnt/total:.1%} ({halluc_id_cnt}/{total})",
        "4. NOOP 拦截率 / 误记率": f"{pred_noop_on_gold_noop/max(gold_noop,1):.1%} / 误记 {1 - pred_noop_on_gold_noop/max(gold_noop,1):.1%}",
        "5. 有效记忆漏记率 (越低越好)": f"{pred_noop_on_gold_pos/max(gold_pos,1):.1%}",
        "6. 操作类型精确匹配率": f"{action_exact_cnt/total:.1%}",
        "7. UPDATE/DELETE 目标ID F1": f"{ud_f1:.1%} (P={ud_prec:.1%}, R={ud_rec:.1%})",
        "8. 抽取内容 Bigram F1": f"{avg_cf1:.1%}",
    }

    print(f"\n================ 评测报告：{label} ================")
    for k, v in metrics.items():
        if k != "模型":
            print(f"{k:<32}: {v}")

    if save_bad_cases:
        with open(BAD_CASE_PATH, "w", encoding="utf-8") as bf:
            for bc in bad_cases:
                bf.write(json.dumps(bc, ensure_ascii=False) + "\n")
        err_dist = Counter(e for bc in bad_cases for e in (bc.get("errors") or [bc.get("error")]))
        print(f"\n📁 已导出 {len(bad_cases)} 条错题至 {BAD_CASE_PATH}")
        print("错题类型分布:", dict(err_dist))
        print("\n--- 抽查前 3 条典型错题 ---")
        for bc in bad_cases[:3]:
            print(f"[#{bc['idx']}] {bc.get('errors') or bc.get('error')}")
            print("  Gold:", json.dumps(bc["gold"], ensure_ascii=False))
            print("  Pred:", json.dumps(bc.get("pred", bc.get("pred_raw")), ensure_ascii=False))

    return metrics


# 1. 可选：先测未经微调的原版基线（想省 2 分钟可注释掉下面这行）
base_res = evaluate_model("Qwen/Qwen3.5-0.8B", label="原版 Qwen3.5-0.8B (Baseline)", save_bad_cases=False)

# 2. 测训好的 v1 记忆模型并导出错题本
ft_res = evaluate_model(FINAL_DIR, label="微调版 qwen35-0.8b-memory-v1", save_bad_cases=True)