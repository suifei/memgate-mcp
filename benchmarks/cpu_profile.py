"""Measure the memory layer without a reader. Run on the same host as the CPU gate."""
import argparse
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from ab_stress_test import EXAM_QUESTIONS, SCRIPT_TURNS
from bench_common import ROOT_DIR, consolidate_window, mm


def rss_mib(pid):
    # POSIX ps reports resident size in KiB. Gate and Python RSS are separate
    # process snapshots and may contain shared pages.
    output = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True)
    return int(output.strip()) / 1024


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gate-pid", required=True, type=int, help="PID of the local llama-server")
    p.add_argument("--out", type=Path, default=ROOT_DIR / "benchmarks/results/cpu_profile.md")
    args = p.parse_args()
    if not mm.embedder.available:
        p.error("Cannot profile hybrid recall without the ONNX embedding model")
    latencies, recalls, rss = [], [], []
    with tempfile.TemporaryDirectory(prefix="memgate_profile_") as tmp:
        store = mm.MemoryStore(Path(tmp) / "profile.db", mm.embedder)
        for _, _, dialog in SCRIPT_TURNS:
            start = time.perf_counter()
            consolidate_window(store, mm.llm_client, mm.LLM_MODEL, dialog, "profile")
            latencies.append(time.perf_counter() - start)
            rss.append(rss_mib(args.gate_pid))
        for _, query, _ in EXAM_QUESTIONS:
            start = time.perf_counter()
            store.search(query, ["profile"], top_k=6, pad_recent=False, touch_access=True)
            recalls.append(time.perf_counter() - start)
        rows = store.stats()
        if rows["embedded_memories"] != rows["active_memories"] or not rows["active_memories"]:
            raise RuntimeError("Incomplete vector index")
    report = f"""# Memory-layer CPU profile

Gate `{mm.LLM_MODEL}`, embedding `{mm.EMBED_MODEL}`. Sequential wall-clock measurements.
The embedder was loaded before timing. Consolidation includes candidate retrieval, inference and SQLite writes.

| Measurement | Sample | Result |
|---|---:|---:|
| Mean consolidation | {len(latencies)} turns | {statistics.mean(latencies)*1000:.1f} ms |
| Sequential throughput | {len(latencies)} turns | {1/statistics.mean(latencies):.2f} turns/s |
| Mean hybrid recall | {len(recalls)} queries, top 6, {rows['active_memories']} active rows | {statistics.mean(recalls)*1000:.1f} ms |
| Gate RSS | maximum of {len(rss)} post-request samples | {max(rss):.1f} MiB |
| Python process RSS (BGE, SQLite client, interpreter) | one post-recall sample | {rss_mib(os.getpid()):.1f} MiB |
"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
