# Memory-layer CPU profile

Gate `memory-agent-0.8b`, embedding `BAAI/bge-small-zh-v1.5`. Sequential wall-clock measurements.
The embedder was loaded before timing. Consolidation includes candidate retrieval, inference and SQLite writes.

| Measurement | Sample | Result |
|---|---:|---:|
| Mean consolidation | 29 turns | 1396.5 ms |
| Sequential throughput | 29 turns | 0.72 turns/s |
| Mean hybrid recall | 6 queries, top 6, 5 active rows | 3.6 ms |
| Gate RSS | maximum of 29 post-request samples | 1153.3 MiB |
| Python process RSS (BGE, SQLite client, interpreter) | one post-recall sample | 148.2 MiB |
