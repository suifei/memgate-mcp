"""Shared benchmark runtime. The server initializes its default store at import."""
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
_runtime = tempfile.TemporaryDirectory(prefix="memgate_bench_runtime_")
_private = Path(_runtime.name)
with patch.dict(os.environ, {
    "MEMORY_DATA_DIR": str(_private),
    "MEMORY_DB_PATH": str(_private / "bootstrap.db"),
    "MEMORY_BAD_CASES": str(_private / "bad_cases.jsonl"),
}):
    import memory_mcp as mm


class InvalidGateJSON(ValueError):
    pass


def consolidate_window(store, client, model, dialog, project_id):
    result = mm.consolidate_into(store, client, model, dialog, project_id)
    if result.get("error_type") == "invalid_json":
        raise InvalidGateJSON(result["error"])
    if not result["ok"]:
        raise RuntimeError(result["error"])
    return result["applied"]


def prompt_tokens(response):
    if not response.usage or response.usage.prompt_tokens is None:
        raise ValueError("Reader must return usage.prompt_tokens for measured token counts")
    if not response.choices[0].message.content:
        raise ValueError("Reader returned empty content")
    return response.usage.prompt_tokens
