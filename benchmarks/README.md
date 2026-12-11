# Reproducing the memory benchmarks

Run from the repository root with a resident Q8_0 gate on port 8091 (see the main README). The stress and LongMemEval readers use an OpenAI-compatible chat endpoint that returns prompt usage. Set `READER_BASE_URL`, `READER_MODEL` and, when needed, `READER_API_KEY`. The judge defaults to the same endpoint and model. Use `JUDGE_BASE_URL`, `JUDGE_MODEL` and `JUDGE_API_KEY` to change it.

```sh
python -m pip install -e '.[benchmarks]'
python benchmarks/ab_stress_test.py
python benchmarks/ab_stress_test.py --turns 100
python benchmarks/cpu_profile.py --gate-pid "$(lsof -t -iTCP:8091 -sTCP:LISTEN)"

python benchmarks/eval_longmemeval.py --split oracle \
  --types knowledge-update,abstention,single-session-preference --limit 30 \
  --out benchmarks/results/longmemeval_oracle.md

python benchmarks/eval_longmemeval.py --split s_cleaned \
  --types knowledge-update,abstention --limit 30 \
  --out benchmarks/results/longmemeval_s.md

python benchmarks/eval_longmemeval.py --split s_cleaned \
  --types knowledge-update --limit 50 \
  --out benchmarks/results/longmemeval_s_updates.md
```

## What each comparison measures

The Chinese stress script runs four memory conditions on the same six fresh chats. The two retrieval conditions share CPU BGE, BM25, top-k and access accounting. Naive-RAG appends the entire turn. MemGate applies the production consolidation path, including deduplication and auditing. The reader sees retrieved text in relevance order without turn indices in these two arms. Full-Context includes chronological turn labels. The 100-turn variant cycles the 22 noise cases before applying the same three updates. Repetition measures resistance to recurring noise.

The reports preserve model answers, rule outcomes, gate actions and SQLite size after checkpoint. Each query has one reader output. The six deterministic checks accept specific phrasing and are sensitive to wording. The ten-point rubric also scores storage hygiene. Differences can reflect the whole write policy, including retrieval input, deduplication and ordering.

[LongMemEval](https://github.com/xiaowu0162/LongMemEval) uses English multi-session histories. Oracle supplies evidence sessions, while S includes distractor sessions. The runner selects the first items in source order round-robin across the requested categories. It takes four messages at a time, tags the date and keeps the first 800 characters per message. Both retrieval arms receive identical windows. The reader sees the question date and top eight records. The judge sees the question, reference (or abstention explanation) and prediction, using the upstream category prompts. Using a different judge, windowing policy or sample changes the meaning of a score. Full-dataset headline numbers require all 500 questions.

Each question and mode gets a fresh SQLite store. The command also redirects the server module's import-time database and bad-case path into a temporary directory. Local result caches in `benchmarks/cache/` contain questions, predictions and reference answers. Completed questions are reused only with a matching protocol, dataset and model configuration. An interrupted question is rerun. Use `--data-file` for a local JSON in LongMemEval's list-of-questions format. Set `--types '' --limit 0` for all questions and categories. Use `--jobs 3` to process three independent question stores at once. A store always ingests windows in chronological order. Invalid JSON from the gate produces a counted failed write and evaluation continues with the existing store. Connectivity failures stop the run. The number of history windows determines runtime.

The official English [dataset](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) and the community [Chinese translation](https://huggingface.co/datasets/justis-xu/memory-eval-zh) are separate releases. The translated S file has 470 questions. Match question IDs when comparing languages.

To reproduce the paired Chinese sample, download the community translation and pass its path to the runner. The report pairs all six question IDs against the English update slice. The published long-history runs used three concurrent questions and sequential windows within each question.

```sh
hf download justis-xu/memory-eval-zh --type dataset \
  --revision e209267490c686980b29c1bd9571a01edcde1877 \
  --include longmemeval-s/longmemeval_s_cleaned_zh.json --local-dir benchmarks/cache/zh
python benchmarks/eval_longmemeval.py \
  --data-file benchmarks/cache/zh/longmemeval-s/longmemeval_s_cleaned_zh.json \
  --types knowledge-update --limit 6 --jobs 3 \
  --out benchmarks/results/longmemeval_s_zh.md
```
