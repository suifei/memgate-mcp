# -*- coding: utf-8 -*-
"""MemGate 训练管线 · 2/3 — 全量 SFT + HF 发布（train_sft.py）

TRL SFTTrainer 全量微调 Qwen/Qwen3.5-0.8B（Colab L4 24G 专属方案）：
- bf16 原生全量微调（规避 Qwen 架构 fp16/4-bit 梯度不稳）；T4/无 CUDA 自动降 FP32+Adafactor
- completion_only_loss=True 只对模型输出的 JSON 算 Loss，不浪费梯度背系统提示词
- 模板渲染显式 enable_thinking=False，杜绝 <think> 废话
- 支持断点续训；训完自动 bf16 导出 + 写 model card + 上传 HF（UPLOAD_TO_HF=0 跳过）

运行（数据来自 distill_data.py）：
    export HF_TOKEN="hf_..."                       # 上传必填
    export MEMORY_WORK_DIR=/path/to/workdir        # 本地必填（Colab 默认 Google Drive）
    python3 train_sft.py
"""

import importlib.util
import os
import subprocess
import sys

for _pkg in ("torch", "transformers", "trl", "datasets", "accelerate", "huggingface_hub"):
    if importlib.util.find_spec(_pkg) is None:
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "-U", _pkg])

try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

import json
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor
from trl import SFTConfig, SFTTrainer

WORK_DIR  = Path(os.environ.get("MEMORY_WORK_DIR", "/content/drive/MyDrive/qwen35_memory_agent"))
DATA_PATH = WORK_DIR / "memory_train.jsonl"
CKPT_DIR  = WORK_DIR / "checkpoints_v1"
FINAL_DIR = str(WORK_DIR / "qwen35-0.8b-memory-v1")
MODEL_ID  = "Qwen/Qwen3.5-0.8B"

# 自动适配显卡（A100/L4/G4 走 BF16+AdamW，T4/无 CUDA 走 FP32+Adafactor 安全路径）
if torch.cuda.is_available():
    major, minor = torch.cuda.get_device_capability(0)
    use_bf16 = major >= 8
    print(f"当前 GPU: {torch.cuda.get_device_name(0)} (sm_{major}{minor}) -> {'BF16 + AdamW' if use_bf16 else 'FP32 + Adafactor (T4兼容模式)'}")
else:
    use_bf16 = False
    print("无 CUDA（本地 Mac/CPU）-> FP32 + Adafactor 安全路径")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

rows = []
with open(DATA_PATH, "r", encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)
        prompt_str = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": item["system"]},
                {"role": "user", "content": item["user"]},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        completion_str = item["assistant"] + tokenizer.eos_token
        rows.append({"prompt": prompt_str, "completion": completion_str})

train_ds = Dataset.from_list(rows)
print(f"已加载正式训练集: {len(train_ds)} 条")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16 if use_bf16 else torch.float32,
    device_map="auto",
)
model.config.use_cache = False

sft_config = SFTConfig(
    output_dir=str(CKPT_DIR),
    num_train_epochs=2,
    per_device_train_batch_size=2 if use_bf16 else 1,
    gradient_accumulation_steps=8 if use_bf16 else 16,  # 等效 batch_size = 16，约 376 步
    learning_rate=2e-5 if use_bf16 else 5e-5,           # Adafactor 适配稍大学习率
    lr_scheduler_type="cosine",
    warmup_steps=25,
    weight_decay=0.01,
    optim="adamw_torch" if use_bf16 else "adafactor",
    bf16=use_bf16,
    fp16=False,
    gradient_checkpointing=True,
    max_length=2048 if use_bf16 else 1536,              # 容下 10 条干扰记忆 + 多轮对话
    completion_only_loss=True,
    logging_steps=10,
    save_strategy="steps",
    save_steps=80,                                      # 每 80 步自动存档防断连
    save_total_limit=2,
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    args=sft_config,
    train_dataset=train_ds,
    processing_class=tokenizer,
)

# 自动检测是否需要断点续训
has_ckpt = CKPT_DIR.exists() and any(CKPT_DIR.glob("checkpoint-*"))
print("检测到历史断点，自动续训..." if has_ckpt else "从零开始正式训练...")
trainer.train(resume_from_checkpoint=has_ckpt)

# 统一转 bf16 导出 + 补齐 Processor 配置确保本地 vLLM 可直接加载
model = model.to(torch.bfloat16 if use_bf16 else torch.float32)
AutoProcessor.from_pretrained(MODEL_ID).save_pretrained(FINAL_DIR)
model.save_pretrained(FINAL_DIR)
tokenizer.save_pretrained(FINAL_DIR)
print(f"🎉 正式版 v1 已完整导出: {FINAL_DIR}")

# ====== 发布：model card + HF 上传（唯一规范版；UPLOAD_TO_HF=0 可跳过）======
if os.environ.get("UPLOAD_TO_HF", "1") == "1":
    from huggingface_hub import HfApi

    HF_TOKEN = os.environ["HF_TOKEN"]
    HF_REPO  = "suifei/MemGate-0.8B"

    model_card = """---
library_name: transformers
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
language:
- zh
- en
tags:
- agent-memory
- mcp
- memory-management
- json-extraction
- qwen3.5
---

# MemGate-0.8B

A lightweight 0.8B Agent long-term memory controller fine-tuned from `Qwen/Qwen3.5-0.8B`.
Given retrieved existing memories and recent dialogue turns, it outputs strict, compact JSON operations (`ADD` / `UPDATE` / `DELETE` / `NOOP`) with near-zero memory pollution. Designed to run locally on CPU via `llama.cpp` as an MCP server alongside main LLMs without consuming GPU VRAM.

## Benchmark (200 Held-out Validation Samples)

| Metric | Qwen3.5-0.8B (Baseline) | MemGate-0.8B (v1) |
| :--- | :---: | :---: |
| Valid JSON Rate | 45.5% | **100.0%** |
| Strict Schema Compliance | 45.5% | **100.0%** |
| Hallucinated `target_id` Rate | 0.5% | **0.0%** |
| NOOP Interception (Anti-Pollution) | 35.4% | **100.0%** |
| False Negative (Miss Rate) | 3.3% | **0.8%** |
| UPDATE/DELETE `target_id` F1 | 31.0% | **73.4%** |

The 200 held-out examples were sampled from the same Qwen4-35B-A3B-FP8 teacher-distilled pool as the 3,000 training examples. Those metrics measure gate operations on that distribution. The six-task cross-session test measures final reader answers.

## Usage

Works with `vLLM`, `transformers`, or pure-CPU `llama-server` (recommended `Q8_0` GGUF).
Make sure to disable thinking mode (`enable_thinking=False`) and use `temperature=0.0`.

## Code & MCP Service

- **GitHub**: [suifei/memgate-mcp](https://github.com/suifei/memgate-mcp) — memory_mcp.py local MCP memory server (stdio/HTTP) + Colab training pipeline
- **Quantized derivatives**: [GGUF Q8_0/Q4_K_M](https://huggingface.co/suifei/MemGate-0.8B-GGUF) · [FP8](https://huggingface.co/suifei/MemGate-0.8B-FP8) · [NVFP4](https://huggingface.co/suifei/MemGate-0.8B-NVFP4) · [MLX](https://huggingface.co/suifei/MemGate-0.8B-MLX)

On a 30-question English LongMemEval Oracle sample, MemGate answered **13/30** correctly and append-only RAG answered **23/30**. Knowledge updates were 1/10 versus 7/10. Both systems correctly abstained on 10/10 unanswerable questions. Mean reader input fell from 2,854 to 227 tokens. The reader and judge were Qwen4-35B-A3B-FP8. [Sample, scoring and per-question outcomes](https://github.com/suifei/memgate-mcp/blob/main/benchmarks/results/longmemeval_oracle.md)

On English LongMemEval-S, the same reader answered **15/30** with MemGate and **28/30** with append-only RAG across 15 update and 15 abstention questions. The gate returned invalid JSON for 7/4003 history windows. Those writes failed and all questions were scored. On the separate 50-question English update slice (15 questions overlap), the scores were 2/50 and 43/50, respectively. An exploratory six-question Chinese translation slice scored 0/6 and 6/6. [Results and error analysis](https://github.com/suifei/memgate-mcp/blob/main/benchmarks/results/v1_report.md)

## Inference contract

Pass the following text as the **system message**, preserving the Chinese delimiters and operation names.

```text
你是 Agent 长期记忆管理器。根据【已有记忆】和【最新对话】，判断需要执行的记忆操作，严格只输出紧凑 JSON：{"ops":[...]}
操作格式（严格区分字段）：
- 新增：{"action":"ADD","type":"preference|fact|project|constraint","content":"原子事实","confidence":0.95}（禁止包含 target_id）
- 更新：{"action":"UPDATE","target_id":"已有id","type":"preference|fact|project|constraint","content":"更新后的原子事实","confidence":0.95}
- 删除：{"action":"DELETE","target_id":"已有id"}
规则：
1. 仅记录对未来长期有用的用户本人稳定事实、偏好、项目进展或明确约束；
2. 闲聊、翻译查词、一次性报错、假设讨论、或帮朋友/同事代问的信息一律不记，输出 {"ops":[]}；
3. 若新信息更新或推翻了【已有记忆】，必须用 UPDATE/DELETE 并写明更新后的新内容，禁止重复 ADD。
```

Use a separate **user message**. Supply up to ten retrieved memories as a JSON array of objects with `id` and `content`, mapping their database IDs to `m_01` through `m_10`. This example starts with an empty store.

```text
【已有记忆】
[]

【最新对话】
User: ephemeral 怎么翻译？
Assistant: 临时的。
```

Q8_0 output for this translation request:

```json
{"ops":[]}
```

Decode at `temperature=0` with `max_tokens=384`, `chat_template_kwargs={"enable_thinking": false}` and the server's `MEMORY_SCHEMA` as the JSON response format. [Runtime and schema](https://github.com/suifei/memgate-mcp/blob/main/memory_mcp.py)

## CPU latency and memory

Apple M6 (12 CPU cores, 32 GiB), Q8_0, llama.cpp `-ngl 0 -t 4 -c 8192` and CPU ONNX BGE. The memory layer runs locally with zero GPU-offloaded model layers and $0 in external inference API fees. Reader and judge compute are outside this measurement. RSS is sampled per process.

| Measurement | Sample | Result |
|---|---:|---:|
| Mean consolidation | 29 turns | 1396.5 ms |
| Sequential throughput | 29 turns | 0.72 turns/s |
| Mean hybrid recall | 6 queries, top 6, 5 active rows | 3.6 ms |
| Gate RSS | maximum of 29 post-request samples | 1153.3 MiB |
| Python process RSS (BGE, SQLite client, interpreter) | one post-recall sample | 148.2 MiB |

[CPU profile and reproduction](https://github.com/suifei/memgate-mcp/blob/main/benchmarks/results/cpu_profile.md) · [End-to-end benchmark reports](https://github.com/suifei/memgate-mcp/tree/main/benchmarks/results)
"""
    Path(FINAL_DIR, "README.md").write_text(model_card, encoding="utf-8")

    api = HfApi(token=HF_TOKEN)
    api.create_repo(repo_id=HF_REPO, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=FINAL_DIR,
        repo_id=HF_REPO,
        repo_type="model",
        commit_message="Upload MemGate-0.8B weights and model card",
    )
    print(f"✨ 已发布至 https://huggingface.co/{HF_REPO}")