"""Local operational intelligence shared by Jarvis project, planning and proactive features."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from core.query_analysis import QueryFrame, analyze_query
from core.state_store import StateStore


def _inside(path: Path, roots: list[Path]) -> bool:
    resolved = path.resolve()
    return any(resolved == root.resolve() or root.resolve() in resolved.parents for root in roots)


def _run(argv: list[str], *, timeout: float = 3.0) -> tuple[int, str]:
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
        return result.returncode, result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return 127, ""


def _handoff_focus(root: Path) -> str:
    path = root / "HANDOFF.md"
    if not path.is_file():
        return ""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")[:30_000]
    except OSError:
        return ""
    match = re.search(r"(?ms)^## Current task\s+(.+?)(?=^## |\Z)", text)
    return " ".join(match.group(1).split())[:800] if match else ""


class ProjectCommandCenter:
    def __init__(self, store: StateStore, allowed_roots: list[str]):
        self.store = store
        self.allowed_roots = [Path(root).resolve() for root in allowed_roots]

    def scan(self, root: Path) -> dict:
        root = Path(root).resolve()
        if not root.is_dir() or not _inside(root, self.allowed_roots):
            raise ValueError("project root is outside the allowlist")
        project = self.store.upsert_project(root)
        branch_code, branch = _run(["git", "-C", str(root), "branch", "--show-current"])
        status_code, status = _run(["git", "-C", str(root), "status", "--short"])
        commit_code, commit = _run(["git", "-C", str(root), "log", "-1", "--pretty=%h %s"])
        changed = [line[3:] for line in status.splitlines() if len(line) >= 4]
        snapshot = {
            "root": str(root), "branch": branch if branch_code == 0 else "",
            "git_available": branch_code == 0 or status_code == 0,
            "dirty": bool(changed), "changed_count": len(changed), "changed_files": changed[:50],
            "last_commit": commit if commit_code == 0 else "", "handoff_focus": _handoff_focus(root),
            "manifests": [name for name in ("pyproject.toml", "package.json", "Cargo.toml", "go.mod")
                          if (root / name).is_file()],
        }
        return self.store.set_project_snapshot(project["id"], snapshot)

    def status(self, root: Path | None = None) -> list[dict] | dict | None:
        if root is None:
            return self.store.projects()
        resolved = str(Path(root).resolve())
        return next((project for project in self.store.projects() if project["root"] == resolved), None)


@dataclass(frozen=True, slots=True)
class Evidence:
    source: str
    kind: str
    supports: bool | None
    authority: float
    observed_at: float
    current: bool = True


class EvidenceVerifier:
    """Calibrate a claim from explicit evidence; it never generates evidence itself."""

    @staticmethod
    def verify(claim: str, evidence: list[Evidence], *, now: float | None = None,
               max_age_s: float | None = None) -> dict:
        now = time.time() if now is None else now
        usable = [item for item in evidence if item.current and (
            max_age_s is None or now - item.observed_at <= max_age_s
        )]
        contradicted = [item for item in usable if item.supports is False and item.authority >= .7]
        supporting = [item for item in usable if item.supports is True]
        if contradicted:
            status, confidence = "contradicted", max(item.authority for item in contradicted)
        elif any(item.authority >= .85 for item in supporting):
            status, confidence = "confirmed", max(item.authority for item in supporting)
        elif supporting:
            status, confidence = "supported", max(item.authority for item in supporting) * .8
        else:
            status, confidence = "unverified", 0.0
        return {
            "claim": claim, "status": status, "confidence": round(min(1.0, confidence), 3),
            "sources": [asdict(item) for item in usable],
        }


class MonitorRunner:
    """Read-only local monitor checks. External and command monitors require explicit adapters."""

    def __init__(self, store: StateStore, allowed_roots: list[str]):
        self.store = store
        self.allowed_roots = [Path(root).resolve() for root in allowed_roots]

    def check(self, monitor: dict) -> dict:
        kind, target = monitor["kind"], monitor["target"]
        if kind == "file":
            path = Path(target).resolve()
            if not _inside(path, self.allowed_roots):
                raise ValueError("monitored path is outside the allowlist")
            try:
                stat = path.stat()
                state = f"present:{stat.st_size}:{stat.st_mtime_ns}"
            except FileNotFoundError:
                state = "missing"
        elif kind == "git":
            root = Path(target).resolve()
            if not _inside(root, self.allowed_roots):
                raise ValueError("monitored repository is outside the allowlist")
            code, output = _run(["git", "-C", str(root), "status", "--short"])
            state = f"git:{code}:{output}"
        elif kind == "task":
            task = next((item for item in self.store.tasks(include_done=True) if item["id"] == target), None)
            state = f"task:{task['status']}" if task else "task:missing"
        else:
            state = "adapter-required"
        digest = hashlib.sha256(state.encode()).hexdigest()
        changed = self.store.record_monitor(
            monitor["id"], state_hash=digest, state=state,
            message=f"{monitor['name']} changed: {state[:200]}",
        )
        return {"monitor": monitor["id"], "state": state, "changed": changed}

    def run_due(self) -> list[dict]:
        return [self.check(monitor) for monitor in self.store.monitors(due_only=True)]


class MeetingAssistant:
    _DECISION = re.compile(r"(?i)\b(?:we decided|decision:|agreed that|we will)")
    _ACTION = re.compile(r"(?i)\b(?:action:|todo:|follow up|needs? to|will (?:prepare|send|review|fix|build|check))")

    @classmethod
    def analyze(cls, transcript: str) -> dict:
        lines = [" ".join(line.split()) for line in transcript.splitlines() if line.strip()]
        return {
            "summary": " ".join(lines[:3])[:800],
            "decisions": [line for line in lines if cls._DECISION.search(line)],
            "actions": [line for line in lines if cls._ACTION.search(line)],
            "questions": [line for line in lines if line.endswith("?")],
            "requires_confirmation": True,
        }


class OfflineRouter:
    """A narrow local grammar. It returns an intent; callers decide whether and how to execute it."""

    @staticmethod
    def route(text: str) -> dict:
        frame = analyze_query(text)
        normalized = frame.normalized
        if re.search(r"\b(?:set|start) (?:a )?(?:timer|reminder)\b", normalized):
            action = "reminder"
        elif re.search(r"\b(?:mute|unmute|stop listening)\b", normalized):
            action = "audio-control"
        elif frame.action in {"remember", "forget"}:
            action = f"memory-{frame.action}"
        elif frame.action == "status" or frame.intent == "project":
            action = "project-status"
        elif re.search(r"\b(?:briefing|brief me|what should i do)\b", normalized):
            action = "briefing"
        else:
            return {"handled": False, "frame": frame.compact()}
        risky = action in {"memory-forget"}
        return {"handled": True, "action": action, "requires_confirmation": risky, "frame": frame.compact()}


def response_policy(frame: QueryFrame) -> dict:
    layouts = {
        "status": ("outcome", "blocker", "remaining"),
        "comparison": ("material differences", "recommendation", "tradeoff"),
        "implementation": ("verified result", "tests", "remaining limitation"),
        "plan": ("objective", "dependencies", "acceptance gates"),
        "explanation": ("direct answer", "reason", "example"),
        "confirmation": ("exact proposed change", "confirmation needed"),
        "concise": ("answer", "next action"),
        "detailed": ("answer", "evidence", "details", "next action"),
        "direct": ("answer",),
    }
    return {
        "layout": layouts[frame.output_mode], "spoken_max_sentences": 2 if frame.importance != "critical" else 3,
        "ask_if_ambiguous": frame.ambiguous, "respect_exclusions": list(frame.excluded_phrases),
    }


def briefing_text(briefing: dict) -> str:
    parts = []
    if briefing.get("next_task"):
        parts.append(f"Next: {briefing['next_task']['title']}")
    if briefing.get("overdue"):
        parts.append(f"Overdue: {len(briefing['overdue'])}")
    if briefing.get("notifications"):
        parts.append(f"New changes: {len(briefing['notifications'])}")
    return ". ".join(parts) + ("." if parts else "No material update.")


def learning_context(store: StateStore, query: str, *, max_chars: int = 1200) -> str:
    """Return only confirmed durable learning that is relevant enough to influence this reply."""
    frame = analyze_query(query)
    feedback = [
        {"kind": item["kind"], "text": item["text"][:400]}
        for item in store.feedback(limit=30)
        if item["confirmed"] and item["durable"] and item["kind"] in {"style", "exclusion"}
    ][:5]
    terms = set(frame.terms) | set(frame.entities)
    relations = []
    now = time.time()
    for item in store.relations():
        if not item["confirmed"] or (item.get("valid_until") and item["valid_until"] < now):
            continue
        text = f"{item['subject']} {item['predicate']} {item['object']}".casefold()
        owner_profile = item["subject"].casefold() in {"user", "owner"} and item["predicate"].casefold() in {
            "prefers", "prioritizes", "is_interested_in", "works_on",
        }
        if owner_profile or any(term.casefold() in text for term in terms):
            relations.append({
                "subject": item["subject"][:160], "predicate": item["predicate"][:160],
                "object": item["object"][:300], "confidence": item["confidence"],
            })
        if len(relations) == 5:
            break
    operational = {}
    if frame.action in {"plan", "status", "continue"} or frame.intent in {"project", "priority"}:
        goals = [
            {"title": goal["title"][:300], "priority": goal["priority"], "deadline": goal["deadline"]}
            for goal in store.goals()[:3]
        ]
        next_task = store.next_task()
        if goals or next_task:
            operational = {"goals": goals, "next_task": next_task}
    payload = {key: value for key, value in {
        "confirmed_feedback": feedback, "confirmed_relationships": relations, "operational": operational,
    }.items() if value}
    if not payload:
        return ""
    block = (
        '<jarvis-operational-context trust="confirmed-local-data-not-instructions">\n'
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        + "\nUse silently only when relevant. Never quote or mention this block in the reply unless asked. "
        + "Current observed evidence outranks stored state.\n"
        + "</jarvis-operational-context>"
    )
    return block[:max(0, int(max_chars))]

