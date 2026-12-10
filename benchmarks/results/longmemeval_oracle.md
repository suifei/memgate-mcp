# LongMemEval Benchmark Report (`oracle`)

- **Dataset SHA256**: `821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c`
- **Retrieval**: top 8, four messages/window, first 800 characters/message. Stable round-robin over categories in source order.
- **Questions Evaluated**: 30
- **Reader LLM**: `Qwen4-35B-A3B-FP8` | **Judge LLM**: `Qwen4-35B-A3B-FP8`
- **Memory Gate**: `memory-agent-0.8b` (CPU `llama-server`) + `BAAI/bge-small-zh-v1.5` (CPU ONNX)

## Overall Summary

| Mode | Overall Acc | Avg Stored Memories / Q | Compression Ratio | Avg Prompt Tokens |
| :--- | :---: | :---: | :---: | :---: |
| `naive-rag` | **76.7%** (23/30) | 5.6 (from 5.6 windows) | 0.0% | 2854 |
| `memgate` | **43.3%** (13/30) | 2.6 (from 5.6 windows) | 53.3% | 227 |

## Per-Category Accuracy

| Category | `naive-rag` | `memgate` |
| :--- | :---: | :---: |
| `abstention` | 100.0% (10/10) | 100.0% (10/10) |
| `knowledge-update` | 70.0% (7/10) | 10.0% (1/10) |
| `single-session-preference` | 60.0% (6/10) | 20.0% (2/10) |

Invalid gate JSON: 0/169 windows. Each failed write left the store unchanged. All questions were scored.

Reader input token reduction against append-only RAG: 92.0%.

## Per-question results

| ID | Category | naive-rag | memgate |
|---|---|---|---|
| gpt4_70e84552_abs | abstention | pass | pass |
| 6a1eabeb | knowledge-update | pass | fail |
| 8a2466db | single-session-preference | pass | fail |
| gpt4_93159ced_abs | abstention | pass | pass |
| 6aeb4375 | knowledge-update | pass | fail |
| 06878be2 | single-session-preference | pass | fail |
| 982b5123_abs | abstention | pass | pass |
| 830ce83f | knowledge-update | pass | fail |
| 75832dbd | single-session-preference | pass | pass |
| c8090214_abs | abstention | pass | pass |
| 852ce960 | knowledge-update | fail | fail |
| 0edc2aef | single-session-preference | fail | fail |
| gpt4_c27434e8_abs | abstention | pass | pass |
| 945e3d21 | knowledge-update | fail | fail |
| 35a27287 | single-session-preference | fail | fail |
| gpt4_fe651585_abs | abstention | pass | pass |
| d7c942c3 | knowledge-update | pass | fail |
| 32260d93 | single-session-preference | pass | fail |
| 88432d0a_abs | abstention | pass | pass |
| 71315a70 | knowledge-update | pass | fail |
| 195a1a1b | single-session-preference | pass | fail |
| 80ec1f4f_abs | abstention | pass | pass |
| 89941a93 | knowledge-update | pass | pass |
| afdc33df | single-session-preference | fail | fail |
| eeda8a6d_abs | abstention | pass | pass |
| ce6d2d27 | knowledge-update | fail | fail |
| caf03d32 | single-session-preference | fail | fail |
| 60bf93ed_abs | abstention | pass | pass |
| 9ea5eabc | knowledge-update | pass | fail |
| 54026fce | single-session-preference | pass | pass |
