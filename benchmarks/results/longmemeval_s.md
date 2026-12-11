# LongMemEval Benchmark Report (`s_cleaned`)

- **Dataset SHA256**: `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`
- **Retrieval**: top 8, four messages/window, first 800 characters/message. Stable round-robin over categories in source order.
- **Questions Evaluated**: 30
- **Reader LLM**: `Qwen4-35B-A3B-FP8` | **Judge LLM**: `Qwen4-35B-A3B-FP8`
- **Memory Gate**: `memory-agent-0.8b` (CPU `llama-server`) + `BAAI/bge-small-zh-v1.5` (CPU ONNX)

## Overall Summary

| Mode | Overall Acc | Avg Stored Memories / Q | Compression Ratio | Avg Prompt Tokens |
| :--- | :---: | :---: | :---: | :---: |
| `naive-rag` | **93.3%** (28/30) | 133.4 (from 133.4 windows) | 0.0% | 3985 |
| `memgate` | **50.0%** (15/30) | 36.8 (from 133.4 windows) | 72.4% | 504 |

## Per-Category Accuracy

| Category | `naive-rag` | `memgate` |
| :--- | :---: | :---: |
| `abstention` | 100.0% (15/15) | 100.0% (15/15) |
| `knowledge-update` | 86.7% (13/15) | 0.0% (0/15) |

Invalid gate JSON: 7/4003 windows. Each failed write left the store unchanged. All questions were scored.

Reader input token reduction against append-only RAG: 87.3%.

## Per-question results

| ID | Category | naive-rag | memgate |
|---|---|---|---|
| 0862e8bf_abs | abstention | pass | pass |
| 6a1eabeb | knowledge-update | pass | fail |
| 15745da0_abs | abstention | pass | pass |
| 6aeb4375 | knowledge-update | pass | fail |
| bc8a6e93_abs | abstention | pass | pass |
| 830ce83f | knowledge-update | fail | fail |
| 19b5f2b3_abs | abstention | pass | pass |
| 852ce960 | knowledge-update | fail | fail |
| 29f2956b_abs | abstention | pass | pass |
| 945e3d21 | knowledge-update | pass | fail |
| f4f1d8a4_abs | abstention | pass | pass |
| d7c942c3 | knowledge-update | pass | fail |
| 88432d0a_abs | abstention | pass | pass |
| 71315a70 | knowledge-update | pass | fail |
| 80ec1f4f_abs | abstention | pass | pass |
| 89941a93 | knowledge-update | pass | fail |
| eeda8a6d_abs | abstention | pass | pass |
| ce6d2d27 | knowledge-update | pass | fail |
| 60bf93ed_abs | abstention | pass | pass |
| 9ea5eabc | knowledge-update | pass | fail |
| edced276_abs | abstention | pass | pass |
| 07741c44 | knowledge-update | pass | fail |
| gpt4_372c3eed_abs | abstention | pass | pass |
| a1eacc2a | knowledge-update | pass | fail |
| 2311e44b_abs | abstention | pass | pass |
| 184da446 | knowledge-update | pass | fail |
| 6456829e_abs | abstention | pass | pass |
| 031748ae | knowledge-update | pass | fail |
| e5ba910e_abs | abstention | pass | pass |
| 4d6b87c8 | knowledge-update | pass | fail |
