#!/usr/bin/env python3
"""Run the local MiniLM Memory v2 retrieval fixture and print aggregate metrics only."""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

from core.memory_store import MemoryStore
from core.retrieval import Retriever

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FIXTURE = ROOT / "tests" / "fixtures" / "rag_eval.jsonl"


def load(path: Path) -> tuple[list[dict], list[dict]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in rows if r.get("type") == "memory"], [r for r in rows if r.get("type") == "query"]


def run(path: Path) -> dict:
    memories, queries = load(path)
    with tempfile.TemporaryDirectory(prefix="jarvis-rag-bench-") as folder:
        store = MemoryStore(Path(folder) / "memory.db")
        for record in memories:
            store.add_memory(record["text"], "evaluation", record["kind"], record_id=record["id"],
                             importance=int(record.get("importance", 50)))
        retriever = Retriever(store)
        t0 = time.perf_counter()
        embedded = retriever.index_pending(batches=None)
        index_s = time.perf_counter() - t0
        reciprocal, recall5, negative, negative_ok, latencies = [], 0, 0, 0, []
        for query in queries:
            started = time.perf_counter()
            result = retriever.search(query["query"], limit=5, memory_only=True)
            latencies.append((time.perf_counter() - started) * 1000)
            found = [row["memory_id"] for row in result["rows"]]
            expected = set(query.get("expected", []))
            if query.get("expect_empty"):
                negative += 1
                negative_ok += int(not found)
                continue
            ranks = [found.index(rid) + 1 for rid in expected if rid in found]
            recall5 += int(bool(ranks))
            reciprocal.append(1 / min(ranks) if ranks else 0.0)
        positives = len(queries) - negative
        ordered = sorted(latencies)
        p95 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))] if ordered else 0.0
        return {
            "memories": len(memories), "queries": len(queries), "embedded": embedded,
            "index_seconds": round(index_s, 3),
            "recall_at_5": round(recall5 / positives, 3) if positives else 1.0,
            "mrr": round(statistics.mean(reciprocal), 3) if reciprocal else 1.0,
            "negative_accuracy": round(negative_ok / negative, 3) if negative else 1.0,
            "query_p50_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
            "query_p95_ms": round(p95, 1),
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture", nargs="?", type=Path, default=DEFAULT_FIXTURE)
    result = run(parser.parse_args().fixture)
    print(json.dumps(result, indent=2))
    return 0 if result["recall_at_5"] >= 0.95 and result["negative_accuracy"] >= 0.95 else 1


if __name__ == "__main__":
    raise SystemExit(main())
