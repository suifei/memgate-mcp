# LongMemEval Benchmark Report (`s_cleaned`)

- **Dataset SHA256**: `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`
- **Retrieval**: top 8, four messages/window, first 800 characters/message. Stable round-robin over categories in source order.
- **Questions Evaluated**: 50
- **Reader LLM**: `Qwen4-35B-A3B-FP8` | **Judge LLM**: `Qwen4-35B-A3B-FP8`
- **Memory Gate**: `memory-agent-0.8b` (CPU `llama-server`) + `BAAI/bge-small-zh-v1.5` (CPU ONNX)

## Overall Summary

| Mode | Overall Acc | Avg Stored Memories / Q | Compression Ratio | Avg Prompt Tokens |
| :--- | :---: | :---: | :---: | :---: |
| `naive-rag` | **86.0%** (43/50) | 131.1 (from 131.1 windows) | 0.0% | 4063 |
| `memgate` | **4.0%** (2/50) | 37.7 (from 131.1 windows) | 71.2% | 502 |

## Per-Category Accuracy

| Category | `naive-rag` | `memgate` |
| :--- | :---: | :---: |
| `knowledge-update` | 86.0% (43/50) | 4.0% (2/50) |

Invalid gate JSON: 12/6557 windows. Each failed write left the store unchanged. All questions were scored.

Reader input token reduction against append-only RAG: 87.6%.

## Per-question results

| ID | Category | naive-rag | memgate |
|---|---|---|---|
| 6a1eabeb | knowledge-update | pass | fail |
| 6aeb4375 | knowledge-update | pass | fail |
| 830ce83f | knowledge-update | fail | fail |
| 852ce960 | knowledge-update | fail | fail |
| 945e3d21 | knowledge-update | pass | fail |
| d7c942c3 | knowledge-update | pass | fail |
| 71315a70 | knowledge-update | pass | fail |
| 89941a93 | knowledge-update | pass | fail |
| ce6d2d27 | knowledge-update | pass | fail |
| 9ea5eabc | knowledge-update | pass | fail |
| 07741c44 | knowledge-update | pass | fail |
| a1eacc2a | knowledge-update | pass | fail |
| 184da446 | knowledge-update | pass | fail |
| 031748ae | knowledge-update | pass | fail |
| 4d6b87c8 | knowledge-update | pass | fail |
| 0f05491a | knowledge-update | fail | fail |
| 08e075c7 | knowledge-update | pass | fail |
| f9e8c073 | knowledge-update | fail | fail |
| 41698283 | knowledge-update | pass | fail |
| 2698e78f | knowledge-update | pass | fail |
| b6019101 | knowledge-update | pass | pass |
| 45dc21b6 | knowledge-update | pass | fail |
| 5a4f22c0 | knowledge-update | pass | fail |
| 6071bd76 | knowledge-update | pass | fail |
| e493bb7c | knowledge-update | pass | fail |
| 618f13b2 | knowledge-update | pass | fail |
| 72e3ee87 | knowledge-update | pass | fail |
| c4ea545c | knowledge-update | pass | fail |
| 01493427 | knowledge-update | pass | pass |
| 6a27ffc2 | knowledge-update | pass | fail |
| 2133c1b5 | knowledge-update | fail | fail |
| 18bc8abd | knowledge-update | fail | fail |
| db467c8c | knowledge-update | pass | fail |
| 7a87bd0c | knowledge-update | pass | fail |
| e61a7584 | knowledge-update | pass | fail |
| 1cea1afa | knowledge-update | pass | fail |
| ed4ddc30 | knowledge-update | pass | fail |
| 8fb83627 | knowledge-update | pass | fail |
| b01defab | knowledge-update | pass | fail |
| 22d2cb42 | knowledge-update | pass | fail |
| 0e4e4c46 | knowledge-update | pass | fail |
| 4b24c848 | knowledge-update | pass | fail |
| 7e974930 | knowledge-update | fail | fail |
| 603deb26 | knowledge-update | pass | fail |
| 59524333 | knowledge-update | pass | fail |
| 5831f84d | knowledge-update | pass | fail |
| eace081b | knowledge-update | pass | fail |
| affe2881 | knowledge-update | pass | fail |
| 50635ada | knowledge-update | pass | fail |
| e66b632c | knowledge-update | pass | fail |
