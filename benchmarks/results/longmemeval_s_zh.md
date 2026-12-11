# LongMemEval Benchmark Report (`longmemeval_s_cleaned_zh.json`)

- **Dataset SHA256**: `94bfa0a214aa86ca901e364b8e67c327e833914a197a1012a2e1cee186b14af3`
- **Retrieval**: top 8, four messages/window, first 800 characters/message. Stable round-robin over categories in source order.
- **Questions Evaluated**: 6
- **Reader LLM**: `Qwen4-35B-A3B-FP8` | **Judge LLM**: `Qwen4-35B-A3B-FP8`
- **Memory Gate**: `memory-agent-0.8b` (CPU `llama-server`) + `BAAI/bge-small-zh-v1.5` (CPU ONNX)

## Overall Summary

| Mode | Overall Acc | Avg Stored Memories / Q | Compression Ratio | Avg Prompt Tokens |
| :--- | :---: | :---: | :---: | :---: |
| `naive-rag` | **100.0%** (6/6) | 120.5 (from 120.5 windows) | 0.0% | 6356 |
| `memgate` | **0.0%** (0/6) | 37.2 (from 120.5 windows) | 69.2% | 455 |

## Per-Category Accuracy

| Category | `naive-rag` | `memgate` |
| :--- | :---: | :---: |
| `knowledge-update` | 100.0% (6/6) | 0.0% (0/6) |

Invalid gate JSON: 0/723 windows. Each failed write left the store unchanged. All questions were scored.

Reader input token reduction against append-only RAG: 92.8%.

## Per-question results

| ID | Category | naive-rag | memgate |
|---|---|---|---|
| 6a1eabeb | knowledge-update | pass | fail |
| 6aeb4375 | knowledge-update | pass | fail |
| 830ce83f | knowledge-update | pass | fail |
| 852ce960 | knowledge-update | pass | fail |
| 945e3d21 | knowledge-update | pass | fail |
| d7c942c3 | knowledge-update | pass | fail |
