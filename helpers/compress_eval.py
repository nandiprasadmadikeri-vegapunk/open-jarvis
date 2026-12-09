#!/usr/bin/env python3
"""Context size before/after prompt compression on the recall@3 eval questions (tests/fixtures/recall3_eval.jsonl).

For each question builds Retriever.context with and without `token_budget`, reports block chars/est. tokens, and
context recall@3 (an expected source among the first 3 retrieved items in the injected context) for both.
Usage: .venv/bin/python -m helpers.compress_eval [--tokens 500]
"""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
from pathlib import Path

from core import rerank
from core.memory_store import MemoryStore
from core.prompt_compress import tokens as est_tokens
from core.retrieval import Retriever
from helpers.rag_bench import DEFAULT_FIXTURE, load
from helpers.recall_eval import EVAL, ROOT


def _hit(item: dict, case: dict) -> bool:
    if item["id"] not in case["expected"]:
        return False
    needle = case.get("needle")
    return not needle or needle.casefold() in item.get("text", "").casefold()


def run(budget: int) -> dict:
    cases = [json.loads(l) for l in EVAL.read_text().splitlines() if l.strip()]
    memories, _ = load(DEFAULT_FIXTURE)
    with tempfile.TemporaryDirectory(prefix="jarvis-compress-") as folder:
        store = MemoryStore(Path(folder) / "memory.db")
        for m in memories:
            store.add_memory(m["text"], "evaluation", m["kind"], record_id=m["id"], importance=int(m.get("importance", 50)))
        project = store.ensure_project(ROOT)
        store.sync_project_documents(ROOT, project["id"])
        r = Retriever(store)
        r.index_pending(batches=None)
        if rerank.available()[0]:
            rerank.get_reranker().load()
        out = {}
        for name, tb in (("before", None), ("after", budget)):
            sizes, hits = [], 0
            for case in cases:
                r._cache.clear()
                ctx = r.context(case["q"], project_id=project["id"], token_budget=tb)
                sizes.append(len(ctx["block"]))
                retrieved = [it for it in ctx["items"] if it.get("trust") != "confirmed" or it["source"] != "memory"]
                hits += any(_hit(it, case) for it in retrieved[:3])
            out[name] = {"mean_chars": round(statistics.mean(sizes)), "mean_tokens_est": round(statistics.mean(sizes) / 4),
                         "p50_chars": round(statistics.median(sizes)), "max_chars": max(sizes),
                         "context_recall_at_3": round(hits / len(cases), 3)}
        out["reduction"] = round(1 - out["after"]["mean_chars"] / max(1, out["before"]["mean_chars"]), 3)
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=500)
    print(json.dumps(run(ap.parse_args().tokens), indent=2))
