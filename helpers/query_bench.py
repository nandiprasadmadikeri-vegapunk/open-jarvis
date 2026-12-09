#!/usr/bin/env python3
"""Deterministic, local benchmark for Jarvis request analysis."""
from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict

from core.query_analysis import analyze_query


def build_cases() -> list[dict]:
    cases: list[dict] = []

    def add(category: str, queries, **expected) -> None:
        for query in queries:
            cases.append({"category": category, "query": query, "expected": expected})

    add("intent-priority", [
        "What should I focus on first?", "What is my top priority?", "Which blocker matters most?",
        "What work is important now?", "Which deadline comes first?", "What should we optimize?",
        "Give me the highest priority", "What is blocking progress?", "Which task should I favor?",
        "Tell me the main focus",
    ], intent="priority")
    add("intent-history", [
        "What did we discuss last time?", "What did I say earlier?", "Recall our previous decision",
        "What do you remember about the migration?", "Show the conversation history",
        "What was our last decision?", "Did I say to use SQLite?", "Return to the earlier discussion",
        "What did we decide?", "Find the previous answer",
    ], intent="history")
    add("intent-profile", [
        "How do I prefer replies?", "What are my communication preferences?", "What interests me?",
        "Tell me about my style", "Do I prefer concise answers?", "What do you know about me?",
        "Use my response preference", "What is my preferred language?", "Recall my interests",
        "How should you communicate with me?",
    ], intent="profile")
    add("intent-project", [
        "What is failing in Jarvis?", "Check the repository", "What branch is the project on?",
        "Review the codebase", "Did the tests pass?", "Inspect README.md", "What changed in the build?",
        "Show the latest commit", "Find the implementation bug", "What is the project status?",
    ], intent="project")
    add("intent-general", [
        "What color is cobalt?", "Explain entropy", "How does rain form?", "Compare tea and coffee",
        "What is a mutex?", "Why is the sky blue?", "Tell me about graph theory", "Define precision",
        "How do batteries work?", "What is an index?",
    ], intent="general")

    action_examples = {
        "implement": ["Implement local search", "Build a task graph", "Create the adapter", "Add monitoring", "Upgrade retrieval"],
        "fix": ["Fix the failing test", "Repair the parser", "Debug this crash", "Resolve the timeout", "Fix that"],
        "review": ["Review the changes", "Audit the memory store", "Inspect this file", "Check the tests", "Verify the build"],
        "compare": ["Compare FTS and vectors", "SQLite versus a graph store", "RAG vs search", "Show the difference between A and B", "Compare both options"],
        "plan": ["Give me a plan", "Create a roadmap", "List the implementation steps", "Design the strategy", "Plan this feature"],
        "status": ["Give me the status", "What progress have we made?", "Where are we?", "What remains?", "Show remaining work"],
        "decide": ["Recommend an approach", "Which option should I choose?", "Decide between them", "Recommend the best design", "Choose one"],
        "find": ["Find the configuration", "Search for the handler", "Locate the database", "Where is the README?", "Look up the task"],
        "explain": ["Explain the architecture", "Why did this fail?", "How does RAG work?", "What is FTS?", "How do embeddings help?"],
        "remember": ["Remember that accuracy matters", "Save my preference", "Retain this decision", "Memorize this fact", "Remember my project"],
        "forget": ["Forget that note", "Remove from memory the old task", "Forget my previous preference", "Please forget this", "Forget the stale decision"],
    }
    for action, queries in action_examples.items():
        add(f"action-{action}", queries, action=action)

    subjects = (("voice", "memory accuracy"), ("camera", "project status"), ("email", "local tasks"),
                ("kitchen", "Jarvis retrieval"), ("deployment", "unit tests"))
    for excluded, wanted in subjects:
        add("exclusion", [
            f"Do not work on {excluded}; improve {wanted}",
            f"Avoid {excluded}, focus on {wanted}",
            f"Improve {wanted} without {excluded}",
            f"Choose {wanted} rather than {excluded}",
        ], excluded_contains=excluded, terms_contains=wanted.split()[0].casefold())

    for prefix in ("Actually", "Correction", "I meant", "Instead", "Wait, I meant"):
        add("correction", [
            f"{prefix}, focus on memory accuracy", f"{prefix}: review the Jarvis project",
            f"{prefix}, compare the local options", f"{prefix}, fix the retrieval test",
        ], correction=True)

    add("priority-critical", [
        "Fix this urgently", "This is critical", "Do it immediately", "Handle this ASAP", "Resolve it right away",
    ], importance="critical")
    add("priority-high", [
        "This is the top task", "Focus on the blocker", "The deadline is important", "Do this first", "Main priority",
    ], importance="high")
    add("priority-low", [
        "This is low priority", "Handle it later", "Do it when possible", "Eventually review it", "There is no rush",
    ], importance="low")

    add("output-implementation", ["Implement it", "Build the service", "Fix the bug", "Upgrade the parser", "Create the module"], output_mode="implementation")
    add("output-plan", ["Give me a plan", "Create a roadmap", "Plan the work", "List the steps", "Design a strategy"], output_mode="plan")
    add("output-status", ["Give me status", "Show progress", "Where are we?", "What remains?", "Show remaining work"], output_mode="status")
    add("output-comparison", ["Compare both", "A versus B", "Show the difference between them", "RAG vs FTS", "Compare these options"], output_mode="comparison")
    add("output-explanation", ["Explain it", "Why did it fail?", "How does it work?", "What is this?", "Explain the design"], output_mode="explanation")

    add("follow-up", [
        "continue", "resume", "go on", "and the tests?", "also check performance", "then verify it",
        "what about accuracy?", "how about latency?", "that one", "the same project",
    ], follow_up=True)
    add("no-retrieval", [
        "hello", "hi", "thanks", "thank you", "okay", "yes", "no", "confirm", "cancel", "stop",
        "pause", "resume", "continue", "go ahead", "never mind",
    ], retrieve=False)
    add("spelling", [
        "Improve accurecy", "Increase accurcy", "Fix the embeding pipeline", "Review the analaysis",
        "Give a recomendation", "Set the prioroty", "Improve perfomance", "Fix the responce",
        "Better communicaton", "Understand my intension",
    ], spelling_corrected=True)
    return cases


def _matches(frame, expected: dict) -> bool:
    for key, value in expected.items():
        if key == "excluded_contains":
            if value not in frame.excluded_terms and not any(value in phrase for phrase in frame.excluded_phrases):
                return False
        elif key == "terms_contains":
            if value not in frame.terms:
                return False
        elif key == "spelling_corrected":
            if bool(frame.spelling_corrections) != value:
                return False
        elif getattr(frame, key) != value:
            return False
    return True


def run() -> dict:
    cases = build_cases()
    totals, passed = defaultdict(int), defaultdict(int)
    latencies = []
    for case in cases:
        started = time.perf_counter()
        frame = analyze_query(case["query"])
        latencies.append((time.perf_counter() - started) * 1000)
        category = case["category"]
        totals[category] += 1
        passed[category] += int(_matches(frame, case["expected"]))
    correct = sum(passed.values())
    ordered = sorted(latencies)
    p95 = ordered[min(len(ordered) - 1, int(len(ordered) * .95))]
    return {
        "cases": len(cases), "accuracy": round(correct / len(cases), 4),
        "category_accuracy": {key: round(passed[key] / totals[key], 4) for key in sorted(totals)},
        "p50_ms": round(statistics.median(latencies), 3), "p95_ms": round(p95, 3),
    }


def main() -> int:
    result = run()
    print(json.dumps(result, indent=2))
    critical = ("exclusion", "correction", "priority-critical", "priority-high", "priority-low")
    passed = result["accuracy"] >= .97 and all(result["category_accuracy"].get(key, 0) >= .99 for key in critical)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
