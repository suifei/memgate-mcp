# MemGate — Agent Long-Term Memory Gate

<a id="english"></a>
[English](#english) | [中文](#chinese)

**MemGate** ("记忆闸门", Memory Gate) is a **0.8B** agent long-term-memory controller fine-tuned from [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B). Given [existing memories] + [latest dialogue], it emits strict JSON ops — `ADD` / `UPDATE` / `DELETE` / `NOOP` — acting as the "librarian" of a local MCP memory service. The model selects operations while SQLite stores the memories. New memories can be written without retraining.

## Six cross-session tasks after 29 turns

| Memory system | Tasks passed | Active items / history turns | Mean reader input tokens |
|---|---:|---:|---:|
| No memory | 1/6 | 0 | 103.5 |
| Full context | 5/6 | 29 turns | 1,611.5 |
| Append-only RAG | 5/6 | 29 items | 444.7 |
| MemGate | 6/6 | 5 items | 285.7 |

In this scripted run, MemGate blocked writes on 22/22 noise turns and used 82.3% fewer reader input tokens than full context. Append-only RAG selected the superseded FastAPI stack for the health endpoint. All four arms used the same Qwen4-35B reader. [Answers and rules](benchmarks/results/ab_stress_report.md) · [Reproduce](benchmarks/README.md)

The 100-turn repetition test retained five active items and blocked writes on 93/93 noise turns. Full context, append-only RAG and MemGate each passed 6/6 tasks. [100-turn results](benchmarks/results/ab_stress_100.md)

On a 30-question English LongMemEval Oracle sample, MemGate answered **13/30** correctly and append-only RAG answered **23/30**. Knowledge updates were 1/10 versus 7/10. Both systems correctly abstained on 10/10 unanswerable questions. Mean reader input fell from 2,854 to 227 tokens. The reader and judge were Qwen4-35B-A3B-FP8. [Sample, scoring and per-question outcomes](benchmarks/results/longmemeval_oracle.md)

On English LongMemEval-S, the same reader answered **15/30** with MemGate and **28/30** with append-only RAG across 15 update and 15 abstention questions. The gate returned invalid JSON for 7/4003 history windows. Those writes failed and all questions were scored. On the separate 50-question English update slice (15 questions overlap), the scores were 2/50 and 43/50, respectively. An exploratory six-question Chinese translation slice scored 0/6 and 6/6. [Scorecards and failure analysis](benchmarks/results/v1_report.md)

![Accelerated replay of gate actions and the four-arm comparison](benchmarks/results/stress-demo.gif)

## Benchmark (200 held-out validation samples)

| Metric | Qwen3.5-0.8B (baseline) | MemGate-0.8B (v1) |
| :--- | :---: | :---: |
| Valid JSON rate | 45.5% | **100.0%** |
| Strict schema compliance | 45.5% | **100.0%** |
| Hallucinated `target_id` rate | 0.5% | **0.0%** |
| NOOP interception (anti-pollution) | 35.4% | **100.0%** |
| Miss rate (false negative) | 3.3% | **0.8%** |
| UPDATE/DELETE `target_id` F1 | 31.0% | **73.4%** |

The 200 held-out examples came from the same Qwen4-35B-A3B-FP8 distillation pool as the training data. They measure operation selection and JSON compliance on that distribution. Cross-session reader accuracy is measured separately above.

## Weights (Hugging Face)

| Repo | Contents |
| :--- | :--- |
| [suifei/MemGate-0.8B](https://huggingface.co/suifei/MemGate-0.8B) | safetensors source weights (Apache-2.0) |
| [suifei/MemGate-0.8B-GGUF](https://huggingface.co/suifei/MemGate-0.8B-GGUF) | Q8_0 (774 MiB, recommended) / Q4_K_M (510 MiB) — llama.cpp builds |
| [suifei/MemGate-0.8B-FP8](https://huggingface.co/suifei/MemGate-0.8B-FP8) | FP8 E4M3 block-wise **safetensors** (1.1 GiB, vLLM-native, Qwen official recipe) |
| [suifei/MemGate-0.8B-NVFP4](https://huggingface.co/suifei/MemGate-0.8B-NVFP4) | NVFP4 **safetensors** (1.0 GiB, modelopt format) |
| [suifei/MemGate-0.8B-MLX](https://huggingface.co/suifei/MemGate-0.8B-MLX) | MLX bf16 (Apple Silicon) |

## CPU latency and memory

Apple M6 (12 CPU cores, 32 GiB), Q8_0, llama.cpp `-ngl 0 -t 4 -c 8192` and CPU ONNX BGE. The memory layer runs locally with zero GPU-offloaded model layers and $0 in external inference API fees. Reader and judge compute are outside this measurement. RSS is sampled per process.

| Measurement | Sample | Result |
|---|---:|---:|
| Mean consolidation | 29 turns | 1396.5 ms |
| Sequential throughput | 29 turns | 0.72 turns/s |
| Mean hybrid recall | 6 queries, top 6, 5 active rows | 3.6 ms |
| Gate RSS | maximum of 29 post-request samples | 1153.3 MiB |
| Python process RSS (BGE, SQLite client, interpreter) | one post-recall sample | 148.2 MiB |

[CPU profile and reproduction](benchmarks/results/cpu_profile.md) · [End-to-end benchmark reports](benchmarks/results)

## Quantization matrix — measured

All variants pass the same contract suite: ADD (no `target_id`) · 2× NOOP interception · 2× UPDATE (alias `m_01`, zero hallucination) · 1× DELETE — **behaviorally identical across every backend** (the one judgment call — "NAS upgrade" reported as DELETE instead of UPDATE — is consistent everywhere: model behavior, not quantization drift).

Measured on Apple Silicon 12C/32GB, llama.cpp `-ngl 0 -t 4 -c 8192`, same 304-token prompt, JSON outputs of 40–50 tokens:

| Variant | Format / runtime | File | Process RSS | Gen tok/s | Contract |
|---|---|---|---|---|---|
| **Q8_0** ← recommended | GGUF · llama.cpp CPU | 774 MiB | ~1.9 GB (steady ~0.3 GB) | 90–105 | ✓ |
| Q4_K_M | GGUF · llama.cpp CPU | 510 MiB | ~1.4 GB | 70–107 | ✓ |
| FP8 E4M3 | GGUF · llama.cpp CPU | 746 MiB | ~1.4 GB | 17–21 ⚠ | ✓ |
| NVFP4 | GGUF · llama.cpp CPU | 538 MiB | ~1.2 GB | 45–104 (median 75) | ✓ |
| MLX bf16 | MLX · Metal GPU | 1.4 GiB | unified memory | ~20 (end-to-end, incl. prefill) | ✓ 6/6 |
| FP8 / NVFP4 safetensors | vLLM · GPU | 1.1 / 1.0 GiB | VRAM | measure on your server | round-trip ✓ |

Notes:

- ⚠ **FP8 GGUF on CPU is slow**: the e4m3 dequant path has no optimized CPU kernel yet (flat ~19 tok/s regardless of warmth). FP8's home is GPU — use the safetensors checkpoint with vLLM. On CPU pick **Q8_0** (best speed/quality) or **NVFP4** (smallest file, near-Q8 speed).
- Speed ranges reflect warm-up stages: the first request page-faults the whole weight file; a resident server settles at the top of each range (the reference 8091 server holds 90–105 tok/s for Q8_0).
- RSS counts mmap-resident weight pages right after load; macOS compresses/reclaims inactive pages over time (the long-running Q8_0 server settles at ~0.3 GB).

## Architecture

A decoupled three-tier design — it avoids the classic pitfall of loading model weights inside the MCP stdio script:

```
[Claude Code / any MCP agent] (multiple windows OK)
            │  MCP (stdio)
            ▼
  [memory_mcp.py (ultra-light Python shell)]  ◄──►  [SQLite WAL (multi-project isolation)]
            │  HTTP (127.0.0.1:8091)
            ▼
  [llama-server resident (pure CPU / Metal)]
     └─ MemGate GGUF Q8_0 (~1 GB RAM, 0 VRAM)
```

Loading the model in-process would cost you: ① one subprocess per terminal window → 3× memory; ② cold-start on every new session → MCP handshake timeouts; ③ a single C++ log line on stdout → corrupted JSON-RPC stream.

Three engineering details baked into `memory_mcp.py`:

- **ID alias mapping** — SQLite autoincrement PKs ↔ `m_01`~`m_10` fed to the model (strictly aligned with the training-time ID distribution), mapped back to real PKs before writing. Keeps `target_id` accuracy at its ceiling.
- **Mixed zh/en BM25 retrieval** (zero dependencies) — CJK bigram + English token BM25, because SQLite FTS5 splits Chinese two-character words poorly; < 3 ms over thousands of memories. Consolidation pads the top-10 candidate pool with recent memories so cross-phrasing UPDATE/DELETE still hits.
- **SQLite WAL** — multiple Claude Code windows read/write concurrently without "database is locked".

Production hardening beyond the prototype: hybrid retrieval (BM25 + ONNX BGE vectors fused by RRF, Ebbinghaus time decay, access-frequency boost, pinned rules) · semantic dedup gate (cosine ≥ 0.92 → refresh the old entry instead of a duplicate ADD) · soft delete + full audit log (`memory_history`) + one-click rollback — LLM missteps auto-append to `bad_cases.jsonl` as free v2 finetuning data · TTL expiry · markdown/json export.

Tools: `memory_recall` / `memory_consolidate` (dedup + audit built in) / `memory_pin` (manual pinned rule, bypasses the model) / `memory_list` / `memory_delete` (soft) / `memory_history` / `memory_rollback` / `memory_export`. HTTP mode additionally serves the same engine as REST: `/health`, `/api/stats`, `/api/memories`, `/api/recall`, `/api/consolidate`.

## Quick Start

### 1. Resident inference server (llama-server, zero VRAM)

```bash
# Linux server (co-located with vLLM without touching GPU: -ngl 0 pins pure CPU)
llama-server -m memory-0.8b-q8_0.gguf \
  --host 127.0.0.1 --port 8091 -ngl 0 -c 8192 -t 4 \
  --alias memory-agent-0.8b
```

On Apple Silicon you may drop `-ngl 0` for Metal — **but measured**: at 0.8B, pure CPU is actually faster on M-series chips (same prompt: **93.5 vs 64.2 tok/s**; GPU kernel-launch overhead dominates at this size). Keep `-ngl 0` on Mac; only consider Metal at ≥7B or when concurrent prefill becomes the bottleneck.

Build llama.cpp from a recent master (Qwen3.5's hybrid linear attention needs it; older releases/brew lack the `qwen35` arch):

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
cd llama.cpp && cmake -B build && cmake --build build -j --target llama-server
```

FP8/NVFP4 quantization needs a small `llama-quantize` patch: upstream loads weight scales but never computes them.

### 2. Dependencies (no PyTorch, no heavy vector DB)

```bash
pip install -U "mcp>=1.9.0" openai numpy fastembed uvicorn starlette
```

First run downloads the CPU ONNX embedding model `BAAI/bge-small-zh-v1.5` (~35 MB from HF; in slow regions `export HF_ENDPOINT=https://hf-mirror.com`). Fully offline or minimal setup? It degrades gracefully: `MEMORY_DISABLE_EMBED=1`, or a failed download, falls back to BM25-only — no crash.

Note: mcp 2.x renamed `FastMCP` → `MCPServer` (`from mcp.server.mcpserver import MCPServer`). This repo is adapted for 2.x; on mcp 1.x swap the import back to `mcp.server.fastmcp`.

### 3. Wire into Claude Code (one command, all projects)

```bash
claude mcp add --scope user memory-hub -- python3 /absolute/path/memory_mcp.py
```

Then `claude mcp list` should show memory-hub as **✔ Connected**.

### 4. Trigger rules in your global `~/.claude/CLAUDE.md`

Without rules Claude forgets to use the tools. Append:

```markdown
## Long-term memory protocol (memory-hub MCP)
- **Before picking up a new task**: call `memory_recall` (project_id = current git repo dir name, include_global=true) to load user preferences and past architecture decisions.
- **When the user states a new preference, milestone change, architecture constraint, or overrides an old plan**: call `memory_consolidate` with the last 1–3 key turns verbatim (universal habits → project_id="global", project progress → repo name).
- **Don't call `memory_consolidate` for chit-chat or transient error chasing** (the 0.8B filters noise anyway, but restraint saves time).
```

## Multi-agent support (minimum wheels)

One memory center — SQLite DB + the 8091 inference backend — shared by every agent on the machine. No per-agent adapters: each integration is a standard MCP registration, an existing compatibility layer, or the built-in CLI.

| Agent | Integration | Status |
|---|---|---|
| **Claude Code** | MCP (user scope) + Stop-hook auto-consolidation (`hooks/memory_stop.py`) | ✅ live |
| **Codex CLI / ChatGPT.app** | `codex mcp add memory-hub -- python3 …/memory_mcp.py` + rules in global `~/.codex/AGENTS.md` | ✅ live |
| **Grok Build** | `grok mcp add memory-hub python3 …/memory_mcp.py` + shares `~/.codex/AGENTS.md` (symlink) | ✅ live |
| **dsh** | its Claude-hooks plugin reads `~/.claude/settings.json` → Stop-hook auto-consolidation works with zero extra work | ✅ by plugin |
| **ZCode** | Claude-compatible plugin `.mcp.json` convention — register per workspace when needed | 📋 documented |
| **MiniMax / any shell agent** | zero-config: `python3 memory_mcp.py remember/recall …` CLI, or HTTP transport + REST API | ✅ documented |

### Auto-consolidation (Claude Code)

A `Stop` hook fires after every finished turn: it extracts the last 3 exchanges from the session transcript, throttles to one run per 90 s, skips dialogs under 40 chars, and hands the rest to a **detached background worker** — the 0.8B gate decides ADD / UPDATE / DELETE / nothing (a chit-chat turn costs one cheap inference and lands as `{"ops":[]}`). The hook itself exits in <1 s and never blocks the loop. Mistakes are one `memory_rollback` away and auto-log to `bad_cases.jsonl` for v2 finetuning.

```bash
# Universal shell fallback (any agent that can run a command)
python3 /path/to/memory_mcp.py remember "User: …\nAssistant: …" --project <repo-name>
python3 /path/to/memory_mcp.py recall "query" --project <repo-name>
```

## Deployment: local dev machine or shared Linux server?

**Rule of thumb: one person, one machine → local. Multiple devices / team / several self-built agents → shared server.**

- **Local dev machine (Mac/Windows)** — the default for personal use: `memory_mcp.py` and `llama-server` on the same box. Each Claude Code window spawns only a light Python shell (< 100 MB); inference goes through local :8091. ~1 GB RAM total, 0 VRAM, nothing remote touched. On Mac keep `-ngl 0` (measured faster).
- **Shared Linux server** — built-in HTTP transport, no code edits: `MEMORY_AUTH_TOKEN=<secret> python3 memory_mcp.py --transport http --port 8092 --reindex` starts a standalone hub — streamable-http MCP at `/mcp` (Bearer auth via a native ASGI middleware that doesn't break SSE) plus the REST API. `llama-server -ngl 0` runs on the same host (co-located with vLLM, no VRAM). Any client machine joins with:

  ```bash
  claude mcp add --scope user --transport http memgate http://<server>:8092/mcp --header "Authorization: Bearer <secret>"
  ```

  Multi-project isolation is a DB `project_id` column + `global` namespace — the model is universal, projects never bleed into each other. For public-internet exposure put Nginx/Caddy HTTPS or Tailscale/WireGuard in front.
- Env overrides: `MEMORY_DATA_DIR` / `MEMORY_DB_PATH` / `MEMORY_BAD_CASES` / `MEMORY_LLM_URL` / `MEMORY_LLM_MODEL` / `MEMORY_LLM_KEY` / `MEMORY_EMBED_MODEL` / `MEMORY_DISABLE_EMBED` / `MEMORY_DEDUP_THRESHOLD` / `MEMORY_HALF_LIFE_DAYS` / `MEMORY_HTTP_HOST` / `MEMORY_HTTP_PORT` / `MEMORY_AUTH_TOKEN` (defaults: data dir `~/.local/share/memgate-mcp`, LLM `http://127.0.0.1:8091/v1` + `memory-agent-0.8b`, HTTP `0.0.0.0:8092`).

### Ollama fallback (skip the llama.cpp build)

Import the GGUF via a Modelfile with `PARAMETER num_gpu 0` (CPU-only), listen on 11434, set `MEMORY_LLM_URL=http://127.0.0.1:11434/v1`.

## Model contract (inference side, verbatim)

- `temperature=0`, `max_tokens=384`, `enable_thinking=false` (via `chat_template_kwargs`), `response_format=json_schema`
- SYSTEM_PROMPT identical to the training data (constant in `memory_mcp.py` — do not edit)
- Existing memories use `m_01`~`m_10` aliases; ADD never carries `target_id`; NOOP emits `{"ops":[]}`

## Repository layout

```
memgate-mcp/
├── README.md              # this file
├── LICENSE                # Apache-2.0
├── .gitignore
├── pyproject.toml         # deps: mcp, openai
├── memory_mcp.py          # local MCP service
├── benchmarks/            # reproducible stress, CPU and LongMemEval runs
└── training/
    ├── distill_data.py    # teacher distillation → 3k SFT samples (secrets via env)
    ├── train_sft.py       # Colab full SFT + model card + HF upload
    └── eval_memory.py     # 200-sample automated eval (8 metrics + bad cases)
```

Running `training/distill_data.py` (Colab or locally) requires `TEACHER_API_KEY`; optional overrides `TEACHER_BASE_URL` / `TEACHER_MODEL` for the teacher vLLM endpoint (default `http://localhost:8000/v1`); the upload stage reads `HF_TOKEN`.

Weights, GGUFs and the local test environment (`models/`, `bin/`) never enter git — binaries live on HF, see `.gitignore`.

## License

Apache-2.0

---

<a id="chinese"></a>
## 中文

**MemGate**（"记忆闸门"）是微调自 [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) 的 **0.8B** agent 长期记忆管理模型：给定【已有记忆】+【最新对话】，输出严格 JSON 操作指令（`ADD` / `UPDATE` / `DELETE` / `NOOP`），作为本地 MCP 记忆服务的"记忆管理员"。

模型决定增删改，SQLite 保存记忆文本。写入新记忆无需重新训练。

在 29 轮中文对话后的 6 道冷启动任务中，无记忆、全量历史、追加式 RAG、MemGate 分别通过 1、5、5、6 题。MemGate 拦截了 22/22 轮噪声，保留 5 条活跃记忆，Reader 平均输入 285.7 tokens，比全量历史少 82.3%。[逐题答案与规则](benchmarks/results/ab_stress_report.md) · [复现命令](benchmarks/README.md)

英文 LongMemEval Oracle 抽样 30 题，MemGate 答对 13 题，追加式 RAG 答对 23 题。两组拒答题都是 10/10，知识更新分别为 1/10 和 7/10。[公开样本逐题结果](benchmarks/results/longmemeval_oracle.md)

英文 LongMemEval-S 的 50 道知识更新题，MemGate 通过 2/50，追加式 RAG 通过 43/50。社区中文译本中六道配对题分别通过 0/6 和 6/6。[总报告与错题](benchmarks/results/v1_report.md)

### Benchmark（200 条留出验证）

| 指标 | Qwen3.5-0.8B（基线） | MemGate-0.8B（v1） |
| :--- | :---: | :---: |
| 有效 JSON 率 | 45.5% | **100.0%** |
| 严格 Schema 合规 | 45.5% | **100.0%** |
| target_id 幻觉率 | 0.5% | **0.0%** |
| NOOP 拦截（防污染） | 35.4% | **100.0%** |
| 漏记率（False Negative） | 3.3% | **0.8%** |
| UPDATE/DELETE target_id F1 | 31.0% | **73.4%** |

这 200 条样本与训练集来自同一个 Qwen4-35B-A3B-FP8 蒸馏数据池，衡量同分布下的 JSON 和操作选择能力。

### 权重（Hugging Face）

见上方表格（主权重 + GGUF/FP8/NVFP4/MLX 四个衍生库）。

在 Apple M6 的独立 CPU 测量中，Q8_0 平均记账 1,396.5 ms，混合召回 3.6 ms。闸门进程 RSS 在 29 次请求后的最大采样值为 1,153.3 MiB。记忆层使用本地推理，Reader 和 Judge 的开销另计。[CPU 测量](benchmarks/results/cpu_profile.md)

### 量化矩阵——实测

所有变体过同一契约套件：ADD（无 target_id）· NOOP 拦截×2 · UPDATE 别名×2（零幻觉）· DELETE×1——**全后端行为一致**（NAS 换代报 DELETE 而非 UPDATE 是模型自身判断，各档一致，非量化漂移）。实测环境：Apple Silicon 12C/32GB、llama.cpp `-ngl 0 -t 4`、同一 304-token 提示词、40–50 token JSON 输出：

| 变体 | 格式/后端 | 体积 | RSS | 生成 tok/s | 契约 |
|---|---|---|---|---|---|
| **Q8_0** ← 推荐 | GGUF · CPU | 774 MiB | ~1.9GB（稳态 ~0.3GB） | 90–105 | ✓ |
| Q4_K_M | GGUF · CPU | 510 MiB | ~1.4GB | 70–107 | ✓ |
| FP8 E4M3 | GGUF · CPU | 746 MiB | ~1.4GB | 17–21 ⚠ | ✓ |
| NVFP4 | GGUF · CPU | 538 MiB | ~1.2GB | 45–104（中位 75） | ✓ |
| MLX bf16 | MLX · Metal | 1.4 GiB | 统一内存 | ~20（端到端含 prefill） | ✓ 6/6 |
| FP8/NVFP4 safetensors | vLLM · GPU | 1.1/1.0 GiB | 显存 | vLLM 服务器实测 | 往返 ✓ |

要点：⚠ **FP8 GGUF 纯 CPU 慢**（e4m3 反量化内核未优化，速度不随预热变化）——FP8 的主场在 GPU（vLLM + safetensors）；纯 CPU 选 **Q8_0**（速度/质量最佳）或 **NVFP4**（体积最小、速度接近 Q8）。速度区间反映预热阶段：首请求要 page-fault 全部权重，常驻服务稳态即区间高位（8091 参照服务 Q8_0 稳在 90–105）。RSS 按加载后口径计（含 mmap 驻留权重页；macOS 会随时间压缩回收，长跑 Q8_0 稳态 ~0.3GB）。

### 架构

解耦三件套——避开"MCP stdio 脚本内直接加载模型权重"的致命深坑：

```
[Claude Code / 任意 MCP Agent]（可同时开多个窗口）
            │  MCP (stdio)
            ▼
  [memory_mcp.py（极轻量 Python 壳）]  ◄──►  [SQLite WAL 数据库（多项目隔离）]
            │  HTTP (127.0.0.1:8091)
            ▼
  [llama-server 常驻后台进程（纯 CPU / Metal）]
     └─ 加载 MemGate GGUF Q8_0（约 1GB 内存，0 显存）
```

进程内加载模型的三个坑：① 开 3 个终端窗口 = 3 个 MCP 子进程 = 内存翻 3 倍；② 每次新会话冷启动加载模型，极易触发 MCP 握手超时；③ C++ 推理引擎往 stdout 打一行日志，就冲毁了 MCP 的 JSON-RPC 协议。

`memory_mcp.py` 内置三个针对微调模型的工程细节：

- **ID 临时别名映射**：SQLite 自增主键 ↔ 喂给模型前重映射为 `m_01`~`m_10`（严格对齐训练期 ID 分布），执行完再映射回真实主键落库，把 target_id 准确率维持在最高水位
- **中英混合 BM25 召回**（零依赖）：SQLite FTS5 对中文两字词分词极差，故用纯 Python 实现 CJK Bigram + 英文词元 BM25，几千条记忆检索 < 3ms；consolidate 时用最近记忆补足 Top-10 候选池，保证跨表述的 UPDATE/DELETE 也能命中
- **SQLite WAL 模式**：多个 Claude Code 窗口并发读写，不会 database is locked

MCP 工具：`memory_recall`（混合检索）/ `memory_consolidate`（对话→0.8B 判断→落库，内置语义防重+审计）/ `memory_pin`（手动置顶，绕过模型）/ `memory_list` / `memory_delete`（软删除）/ `memory_history` / `memory_rollback`（一键回滚；LLM 误操作自动进 `bad_cases.jsonl` 攒 v2 训练集）/ `memory_export`（markdown/json）。HTTP 模式同端口另暴露 REST：`/health`、`/api/stats`、`/api/memories`、`/api/recall`、`/api/consolidate`。

### 快速开始

**1. 常驻推理服务**（llama-server，0 显存）：

```bash
# Linux 服务器（与 vLLM 同机但完全不碰 GPU：-ngl 0 锁死纯 CPU）
llama-server -m memory-0.8b-q8_0.gguf \
  --host 127.0.0.1 --port 8091 -ngl 0 -c 8192 -t 4 \
  --alias memory-agent-0.8b
```

Apple Silicon Mac 可去掉 `-ngl 0` 走 Metal，**但实测** 0.8B 小模型纯 CPU 在 M 系上反而快 46%（93.5 vs 64.2 tok/s，GPU 核函数启动开销占主导）——建议 Mac 也保持 `-ngl 0`。llama.cpp 需较新 master 分支（旧版无 qwen35 架构）；FP8/NVFP4 量化需给 `llama-quantize` 打 weight-scale 计算补丁。

**2. 依赖**（零 PyTorch、零重型向量库）：`pip install -U "mcp>=1.9.0" openai numpy fastembed uvicorn starlette`。首次运行自动下载 CPU ONNX 向量模型 `BAAI/bge-small-zh-v1.5`（~35MB；海外慢设 `export HF_ENDPOINT=https://hf-mirror.com`）；彻底离线或 `MEMORY_DISABLE_EMBED=1` 时优雅降级为纯 BM25，不崩溃。（mcp 2.x 已适配 `MCPServer`，见上。）

**3. 一键接入 Claude Code**（所有项目目录都能用）：

```bash
claude mcp add --scope user memory-hub -- python3 /绝对路径/memory_mcp.py
```

运行 `claude mcp list` 看到 memory-hub 状态为 connected 即可。

**4. 在全局 `~/.claude/CLAUDE.md` 里加触发规则**（英文版的 "Long-term memory protocol" 三条），否则 Claude 容易忘了用。

### 多 Agent 支持（最小代价，不造轮子）

一个记忆中心（SQLite + 8091 推理后端）被本机所有 agent 共享——每家的接入都是标准 MCP 注册、现成兼容层或内置 CLI，零适配层：

| Agent | 接入方式 | 状态 |
|---|---|---|
| **Claude Code** | MCP（user 级）+ Stop hook 自动记账（`hooks/memory_stop.py`） | ✅ 已上线 |
| **Codex CLI / ChatGPT.app** | `codex mcp add memory-hub -- python3 …/memory_mcp.py` + 全局 `~/.codex/AGENTS.md` 规则 | ✅ 已上线 |
| **Grok Build** | `grok mcp add memory-hub python3 …/memory_mcp.py` + symlink 共享 `~/.codex/AGENTS.md` | ✅ 已上线 |
| **dsh** | 其 Claude-hooks 插件读 `~/.claude/settings.json` → Stop hook 自动记账零成本生效 | ✅ 插件覆盖 |
| **ZCode** | Claude 兼容的插件 `.mcp.json` 约定——按需在 workspace 注册 | 📋 文档化 |
| **MiniMax / 任意 shell agent** | 零配置：`python3 memory_mcp.py remember/recall …` CLI，或 HTTP 传输 + REST | ✅ 文档化 |

**自动记账（Claude Code）**：每轮回复结束的 Stop hook 从 transcript 提取最近 3 组对话，90 秒节流、<40 字符跳过，交给**分离式后台 worker**——0.8B 闸门自行判定 ADD/UPDATE/DELETE/忽略（闲聊轮一次廉价推理即 `{"ops":[]}`）。hook 本体 <1s 退出不阻塞主循环；误记一次 `memory_rollback` 撤销并自动进 `bad_cases.jsonl`。

### 部署形态：本地开发机，还是 Linux 服务器共享？

**判断标准：单人单机 → 本地开发机；多设备 / 团队 / 多个自写 Agent → Linux 服务器共享。**

- **本地开发机（Mac/Windows）**——个人使用的默认推荐：`memory_mcp.py` 与 `llama-server` 同机。每个 Claude Code 窗口只拉起一个极轻量 Python 壳子进程（<100MB），推理统一走本机 8091；总占用 ~1GB 内存、0 显存，不碰任何远程资源。
- **Linux 服务器共享**：内置 HTTP 传输、零改码——`MEMORY_AUTH_TOKEN=<密钥> python3 memory_mcp.py --transport http --port 8092 --reindex` 即成独立中心服务：`/mcp` 走 streamable-http MCP（原生 ASGI Bearer 中间件鉴权，不破坏 SSE 流），同端口另有 REST API；`llama-server -ngl 0` 部署在同机（与 vLLM 共存不碰显存）。任意开发机一键接入：`claude mcp add --scope user --transport http memgate http://<服务器IP>:8092/mcp --header "Authorization: Bearer <密钥>"`。公网访问建议前置 Nginx/Caddy HTTPS 或 Tailscale/WireGuard。多项目隔离靠数据库 `project_id` 字段 + `global` 命名空间，模型跨项目通用。
- 环境变量：`MEMORY_DATA_DIR`（默认 `~/.local/share/memgate-mcp`）/ `MEMORY_DB_PATH` / `MEMORY_BAD_CASES` / `MEMORY_LLM_URL` / `MEMORY_LLM_MODEL` / `MEMORY_LLM_KEY` / `MEMORY_EMBED_MODEL` / `MEMORY_DISABLE_EMBED` / `MEMORY_DEDUP_THRESHOLD`（默认 0.92）/ `MEMORY_HALF_LIFE_DAYS`（默认 60）/ `MEMORY_HTTP_HOST` / `MEMORY_HTTP_PORT`（默认 8092）/ `MEMORY_AUTH_TOKEN`。

**备用懒人方案（Ollama）**：不想编译 llama.cpp？Modelfile 导入 GGUF 加一行 `PARAMETER num_gpu 0` 挂 CPU，监听 11434，`MEMORY_LLM_URL` 改成 `http://127.0.0.1:11434/v1` 即可。

### 模型契约（推理侧必须逐字遵守）

`temperature=0`、`max_tokens=384`、`enable_thinking=false`（经 `chat_template_kwargs`）、`response_format=json_schema`；SYSTEM_PROMPT 与训练逐字一致（勿改写）；已有记忆 ID 用 `m_01`~`m_10` 别名；ADD 禁带 target_id；无操作输出 `{"ops":[]}`。

### License

Apache-2.0