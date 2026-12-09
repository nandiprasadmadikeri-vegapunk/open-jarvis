"""jarvisd: Jarvis's one long-running process.

Owns the event bus, state, feature registry, speech queue and microphone. The
Claude Code mod talks to it over a Unix socket (HTTP); see docs/ARCHITECTURE.md for
the event contract.
"""
from __future__ import annotations

import asyncio
import collections
import contextlib
import fcntl
import hmac
import importlib
import json
import logging
import logging.handlers
import os
import re
import secrets
import signal
import sqlite3
import threading
import time
from uuid import uuid4
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from core import aec

ROOT = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("JARVIS_HOME", Path.home() / ".jarvis"))
RUN, LOGS = HOME / "run", HOME / "logs"
SOCK = RUN / "jarvisd.sock"
# Memory retrieval results per (store generation, normalized query, project, budget). Situation and learning are
# never cached here because they are per session and change on their own clocks.
_CONTEXT_CACHE: "collections.OrderedDict[tuple, dict]" = collections.OrderedDict()
_CONTEXT_LOCK = threading.Lock()
CONFIG =Path(os.environ.get("JARVIS_CONFIG", ROOT / "config" / "features.json"))
ENV_FILE = ROOT / ".env.local"
IDLE_EXIT_S = 15
HEARTBEAT_S = 5.0
WATCH_PREFIX = "watch-"  # read-only viewers (the orb window): never addressed, never keep jarvisd alive

STATES = ("idle", "listening", "transcribing", "thinking", "speaking", "error")
# Phase 0 minimum, then additive types (each addition is logged in docs/ARCHITECTURE.md).
EVENT_TYPES = {
    "voice.prompt", "turn.start", "turn.end", "tool.pre", "tool.post", "agent.dispatch",
    "agent.done", "speak.request", "state.change",
    "audio.level", "guard.pending", "guard.resolved", "features.changed", "voice.interrupt",
    "timings", "voice.talk", "speech.spoken", "reply.played", "ui.toast",
    "usage.report",  # mod -> features/usage_tracking.py: a turn's token counts and /cost total (counts only)
    "reply.delta",  # mod -> features/speakable_reply.py: a voice turn's reply text as it streams (spoken lead block)
}
# Only the daemon itself may produce these (internal `emit`). POST /event refuses them, so a local process that
# writes raw to the socket cannot inject a prompt (or a guard question, state or speech) as if the owner said it.
DAEMON_ONLY = {"voice.prompt", "guard.pending", "guard.resolved", "state.change", "speech.spoken", "timings"}
# The HUD server's proof that a command came through its token-checked page: a per-boot secret held by the daemon
# in a 0600 run file and sent in this header to POST /hud/command.
INGRESS_FILE = RUN / "ingress.key"
INGRESS_HEADER = "X-Jarvis-Ingress"
# The words that answer a pending guard question; the same rule as mod/hooks/register.tsx CONFIRM.
CONFIRM_RE = re.compile(r"^(yes,?\s+)?confirm[.!]?$", re.I)
CONFIRM_TTL_S = 60.0
TO_MOD = {"voice.prompt", "state.change", "audio.level", "guard.pending", "guard.resolved",
          "features.changed", "voice.interrupt", "timings", "speech.spoken", "ui.toast"}


def private_dirs() -> None:
    """~/.jarvis and its run/ and logs/ folders: readable by this user only."""
    for d in (HOME, RUN, LOGS):
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)


def event(type_: str, data: dict | None = None, *, session: str | None = None,
          turn: str | None = None) -> dict:
    return {"v": 1, "type": type_, "ts": int(time.time() * 1000), "session": session,
            "turn": turn, "data": data or {}}


def validate(ev: Any) -> dict:
    if not isinstance(ev, dict) or ev.get("v") != 1:
        raise ValueError("bad envelope: v must be 1")
    if ev.get("type") not in EVENT_TYPES:
        raise ValueError(f"unknown event type {ev.get('type')!r}")
    if not isinstance(ev.setdefault("data", {}), dict):
        raise ValueError("data must be an object")
    ev.setdefault("ts", int(time.time() * 1000))
    return ev


def load_env(path: Path = ENV_FILE) -> dict[str, str]:
    """Read KEY=VALUE lines. Values are never logged or printed."""
    out: dict[str, str] = {}
    if path.is_file():
        for raw in path.read_text().splitlines():
            line = raw.strip().removeprefix("export ").strip()
            key, sep, value = line.partition("=")
            if sep and key and not line.startswith("#"):
                out[key.strip()] = value.strip().strip("'\"")
    return out


class Redact(logging.Filter):
    PATTERN = re.compile(r"sk_[A-Za-z0-9]{8,}")

    def __init__(self, secrets: list[str]):
        super().__init__()
        self.secrets = [s for s in secrets if len(s) >= 8]

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        for s in self.secrets:
            msg = msg.replace(s, "[redacted]")
        record.msg, record.args = self.PATTERN.sub("[redacted]", msg), ()
        return True


def setup_logging(secrets: list[str]) -> logging.Logger:
    """Rotating file log on the root logger, so asyncio/aiohttp errors are redacted and kept too."""
    private_dirs()
    handler = logging.handlers.RotatingFileHandler(LOGS / "jarvisd.log", maxBytes=1_000_000, backupCount=5)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    handler.addFilter(Redact(secrets))
    root = logging.getLogger()
    root.setLevel(logging.WARNING)
    root.addHandler(handler)
    log = logging.getLogger("jarvis")
    log.setLevel(logging.INFO)
    return log


@dataclass
class Feature:
    """The contract every features/<id>.py exports as FEATURE."""
    id: str
    description: str
    enabled_by_default: bool = True
    label: str = ""
    subscribes: tuple[str, ...] = ()
    handlers: dict[str, Callable[["Jarvis", dict], Any]] = field(default_factory=dict)
    instructions: str | Callable[["Jarvis"], str] = ""   # system-prompt section, every turn
    voice_context: str | Callable[["Jarvis"], str] = ""  # added to voice turns only
    typed_context: str | Callable[["Jarvis"], str] = ""  # added to typed turns only
    settings: dict = field(default_factory=dict)          # defaults; features.json overrides
    self_test: Callable[["Jarvis"], Awaitable[tuple[bool, str]]] | None = None
    run: Callable[["Jarvis"], Awaitable[None]] | None = None  # background loop, kept running while enabled


class Registry:
    """config/features.json: which features load, their flags and settings. Hot-reloaded."""

    def __init__(self, path: Path = CONFIG):
        self.path, self.mtime = path, 0.0
        self.cfg: dict = {}
        self.features: dict[str, Feature] = {}

    def load(self) -> bool:
        mtime = self.path.stat().st_mtime
        if mtime == self.mtime:
            return False
        self.cfg, self.mtime = json.loads(self.path.read_text()), mtime
        for fid in self.cfg.get("features", {}):
            if fid not in self.features:
                self.features[fid] = importlib.import_module(f"features.{fid}").FEATURE
        return True

    def entry(self, fid: str) -> dict:
        return self.cfg.get("features", {}).get(fid, {})

    def enabled(self, fid: str) -> bool:
        return fid in self.features and bool(self.entry(fid).get("enabled", self.features[fid].enabled_by_default))

    def settings(self, fid: str) -> dict:
        base = self.features[fid].settings if fid in self.features else {}
        return {**base, **self.entry(fid).get("settings", {})}

    def update(self, fid: str, *, enabled: bool | None = None, settings: dict | None = None) -> None:
        cfg = json.loads(self.path.read_text())
        entry = cfg.setdefault("features", {}).setdefault(fid, {})
        if enabled is not None:
            entry["enabled"] = bool(enabled)
        if settings:
            entry.setdefault("settings", {}).update(settings)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg, indent=2) + "\n")
        os.replace(tmp, self.path)
        self.load()

    def active(self) -> list[Feature]:
        return [f for fid, f in self.features.items() if self.enabled(fid)]


def _text(value: str | Callable[["Jarvis"], str], j: "Jarvis") -> str:
    return (value(j) if callable(value) else value).strip()


class Jarvis:
    """The daemon's state and the context every feature handler receives."""

    def __init__(self, registry: Registry | None = None, env: dict | None = None):
        self.registry = registry or Registry()
        self.registry.load()
        self.env = load_env() if env is None else env
        self.log = logging.getLogger("jarvis")
        self.state, self.reason = "idle", ""
        self.sessions: dict[str, list[asyncio.Queue]] = {}
        self.active_session: str | None = None
        self.muted = False
        self.busy: set[str] = set()  # sessions with a main-agent turn running
        self.settle_delay = 2.0  # after a voice turn ends, idle again if nothing started speaking by then
        self.last_spoken = ""
        self.tasks: set[asyncio.Task] = set()
        self.runners: dict[str, asyncio.Task] = {}  # feature id -> its background `run` loop
        self.wake_stats = {"running": False, "frames": 0, "peak": 0.0}  # the wake word's own health, for `jarvis status`
        self.listen_stats: dict = {"running": False}  # always_listen's health and counters, for `jarvis status`
        self.turns: dict[str, dict] = {}  # active main turn by session
        self.voice_requests: dict[str | None, dict[str, dict]] = {}  # daemon-issued transcripts by session and id
        self.pending_questions: dict[str, float] = {}  # expiry of a spoken yes/no question
        self.pending_memories: dict[str, dict] = {}  # a voice request awaiting typed confirmation
        self.confirm_nonces: dict[str, dict] = {}  # single-use proofs that the owner said "confirm" (mic path)
        self.ingress_secret = secrets.token_urlsafe(32)  # per boot; the HUD's credential for /hud/command
        self._memory_store = None
        self._memory_retriever = None
        self._memory_lock = threading.RLock()
        self._state_store = None
        self._state_lock = threading.RLock()
        self._plan_executor = None
        self._situation_store = None
        self.reminders_changed = asyncio.Event()  # wakes features/reminders.py's loop after an add or cancel
        self.mic_owner: str | None = None  # a feature that reads the mic for everyone (always_listen); others stand down
        self.stopping = asyncio.Event()
        self.started = time.time()
        self.http = self.eleven = self.stt = self.speech = self.audio = self.credits = None  # wired by start()

    # ---- state, events -------------------------------------------------
    @property
    def address(self) -> str:
        return self.registry.cfg.get("address", "sir")

    def key(self) -> str:
        return self.env.get("ELEVENLABS_API_KEY", "")

    def backup_key(self) -> str:
        return self.env.get("ELEVENLABS_API_KEY_BACKUP", "")

    def third_key(self) -> str:
        return self.env.get("ELEVENLABS_API_KEY_THIRD", "")

    def fourth_key(self) -> str:
        return self.env.get("ELEVENLABS_API_KEY_FOURTH", "")

    def memory_store(self):
        """The process-owned Memory v2 store, recreated when tests or callers replace JARVIS_HOME."""
        from core.memory_store import MemoryStore
        path = HOME / "memory.db"
        with self._memory_lock:
            if self._memory_store is None or self._memory_store.path != path:
                self._memory_store = MemoryStore(path, legacy_path=HOME / "memory.jsonl")
                for root in self.registry.settings("memory").get("project_roots", []):
                    self._memory_store.ensure_project(Path(root))
                self._memory_retriever = None
            return self._memory_store

    def memory_retriever(self):
        from core.retrieval import Retriever
        store = self.memory_store()
        with self._memory_lock:
            if self._memory_retriever is None or self._memory_retriever.store is not store:
                self._memory_retriever = Retriever(store)
            return self._memory_retriever

    def state_store(self):
        """Process-owned structured state, recreated if tests replace JARVIS_HOME."""
        from core.state_store import StateStore
        path = HOME / "state.db"
        with self._state_lock:
            if self._state_store is None or self._state_store.path != path:
                self._state_store = StateStore(path)
            return self._state_store

    def plan_executor(self):
        """Process-owned safe executor; features may register narrow actions explicitly."""
        from core.planner import PlanExecutor
        store = self.state_store()
        with self._state_lock:
            if self._plan_executor is None or self._plan_executor.store is not store:
                self._plan_executor = PlanExecutor(store)
            return self._plan_executor

    def situations(self):
        """Short-lived per-session observations; intentionally never persisted."""
        from core.situation import SituationStore
        if self._situation_store is None:
            ttl = self.registry.settings("operations").get("situation_ttl_s", 300)
            self._situation_store = SituationStore(ttl_s=max(10, float(ttl)))
        return self._situation_store

    def memory_project(self, workspace: str = "") -> dict | None:
        settings = self.registry.settings("memory")
        return self.memory_store().project_for_workspace(workspace, settings.get("project_roots", []))

    async def _warm_memory(self) -> None:
        if not self.registry.enabled("memory"):
            return
        roots = [str(p) for p in self.registry.settings("memory").get("project_roots", [])]
        report = await asyncio.to_thread(self.memory_retriever().warm, roots)
        self.log.info("memory warmup projects=%s indexed=%s purged=%s reason=%s",
                      report["projects"], report["indexed"], report["purged"], report["reason"])

    def _local_stt(self):
        return getattr(self, "local_stt", None)  # set by always_listen once its Whisper model is loaded

    def eleven_key(self) -> str:
        """Which ElevenLabs key is active: primary|backup (never the value)."""
        return self.eleven.active if self.eleven else self.registry.settings("voice_out").get("key", "primary")

    def _remaining_credits(self) -> dict:
        """ElevenLabs credits left this month per key name, from the usage ledger (cached 60 s; {} when off)."""
        now = time.monotonic()
        cached = self.__dict__.get("_credits_cache")
        real = self.credits.all_remaining() if getattr(self, "credits", None) is not None else {}
        if cached and now - cached[0] < 60:
            return {**cached[1], **real}
        from core import usage
        left = usage.remaining_credits() if self.registry.enabled("usage_tracking") else {}
        self.__dict__["_credits_cache"] = (now, left)
        return {**left, **real}  # the real subscription check wins; the ledger estimate fills the gaps

    tts_engine = ""  # the engine that produced the last speech ("elevenlabs" | "piper")

    def speech_prefer(self) -> str:
        """Config `speech.prefer`: "local" | "elevenlabs" | "auto" (default)."""
        p = (self.registry.cfg.get("speech") or {}).get("prefer", "auto")
        return p if p in ("local", "elevenlabs", "auto") else "auto"

    def tts_skip_reason(self, need: int) -> str:
        """Why TTS should go straight to the local voice, or "" to try ElevenLabs first."""
        p = self.speech_prefer()
        if p == "local":
            return "speech.prefer=local"
        if p == "auto" and self.eleven is not None and self.eleven.all_short(need):
            return "auto: no ElevenLabs key has enough credit"
        return ""

    def _load_local_stt(self):
        """Blocking: the local Whisper, loaded once on demand (None when its model is missing)."""
        if getattr(self, "local_stt", None) is None:
            from core.local_stt import MODEL_DIR, LocalStt
            if not (MODEL_DIR / "model.bin").is_file():
                return None
            self.local_stt = LocalStt(log=self.log).load()
        return self.local_stt

    def speech_view(self) -> dict:
        """For `jarvis status`: active engines and each key's breaker state and real credits (no key values)."""
        if self.eleven is None:
            return {"prefer": self.speech_prefer()}
        tts = "piper" if self.tts_skip_reason(1) and self.registry.enabled("local_tts") else "elevenlabs"
        stt = "whisper" if self.stt is not None and self.stt.go_local() else "scribe"
        return {"prefer": self.speech_prefer(), "tts_engine": tts, "stt_engine": stt,
                "tts_eleven_up_to_chars": max([v["credits"]["remaining"] for v in self.eleven.status().values()
                                               if v["state"] == "ok" and "remaining" in v.get("credits", {})] or [0])
                if tts == "elevenlabs" else 0,  # in auto, longer replies go to Piper
                "last_tts_engine": self.tts_engine or None,
                "last_stt_engine": getattr(self.stt, "last_engine", "") or None, "keys": self.eleven.status()}

    def _tts_fallback(self, reason: str) -> None:
        if not self.__dict__.get("_tts_local_noted"):
            self.__dict__["_tts_local_noted"] = True
            self.emit("ui.toast", {"text": "Voice service unavailable: using the local voice."})

    def _key_switched(self, which: str, reason: str) -> None:
        self.emit("ui.toast", {"text": f"Using {which} voice key."})
        if self.state == "error" or self.reason:
            self.set_state(self.state, f"Using {which} voice key ({reason}).")

    def set_state(self, state: str, reason: str = "") -> None:
        if state not in STATES:
            raise ValueError(state)
        if (state, reason) != (self.state, self.reason):
            self.state, self.reason = state, reason
            self.emit("state.change", {"state": state, "reason": reason})

    def emit(self, type_: str, data: dict | None = None, **kw: Any) -> None:
        self.publish(event(type_, data, **kw))

    def publish(self, ev: dict) -> None:
        ev = validate(ev)
        completed_turn = None
        if ev["type"] not in ("audio.level", "reply.delta"):
            self.log.info("event %s session=%s %s", ev["type"], ev.get("session"), _summary(ev["data"]))
        if ev["type"] in ("turn.start", "voice.talk") and ev.get("session"):
            self.active_session = ev["session"]
        if ev["type"] == "turn.start":
            sk = ev.get("session") or "-"
            data = ev["data"]
            if sk != "-" and data.get("workspace"):
                self.situations().update(sk, {"workspace": data.get("workspace")}, source="turn.start")
            prompt = str(data.get("prompt", ""))
            voice = bool(data.get("voice")) or prompt.lstrip().startswith("🎙")
            request = self.voice_requests.get(ev.get("session"), {}).pop(str(data.get("voice_id", "")), None)
            now = time.monotonic()
            utterance = prompt.strip().removeprefix("🎙").strip().split("\n\n", 1)[0]
            verified = voice and request and request["text"] == utterance and now - request["issued"] < 600
            timing = {**request["timing"], "queue": round((now - request["issued"]) * 1000)} if verified else None
            self.pending_questions.pop(sk, None)
            self.turns[sk] = {"id": ev.get("turn"), "session": sk, "prompt": utterance if verified else prompt,
                              "voice": voice, "source": request["source"] if verified else "" if voice else "typed",
                              "workspace": str(data.get("workspace", ""))[:4096], "started_at": time.time(),
                              "timing": timing}
            pending = self.pending_memories.get(sk)
            if pending:
                if (pending["ready"] and "confirm_turn" not in pending and not voice
                        and prompt.strip().casefold().rstrip(".!?") in ("yes", "confirm")):
                    pending["confirm_turn"] = ev.get("turn")
                else:
                    self.pending_memories.pop(sk, None)
            self.busy.add(sk)
            if self.state not in ("listening", "speaking"):
                self.set_state("thinking")
        elif ev["type"] == "turn.end":
            sk = ev.get("session") or "-"
            current = self.turns.get(sk)
            if current and current["id"] != ev.get("turn"):
                return  # a late event for an older turn must not settle the current one
            ev["data"].pop("timing", None)  # only the daemon supplies measured timing data
            if current and current.get("interrupted"):
                ev["data"]["superseded"] = True
            if current and (timing := current["timing"]):
                ev["data"]["timing"] = {**timing, "claude": ev["data"].get("duration_ms", 0)}
            if current:
                completed_turn = {
                    **current, "answer": str(ev["data"].get("answer", "")),
                    "aborted": bool(ev["data"].get("aborted")),
                    "superseded": bool(ev["data"].get("superseded")),
                    "reason": str(ev["data"].get("reason", "answer")),
                }
            self.turns.pop(sk, None)
            self.busy.discard(sk)
            pending = self.pending_memories.get(sk)
            if pending and pending["turn"] == ev.get("turn"):
                if (ev["data"].get("aborted") or ev["data"].get("superseded")
                        or ev["data"].get("reason", "answer") != "answer"):
                    self.pending_memories.pop(sk, None)
                else:
                    pending["ready"] = True
            elif pending and pending.get("confirm_turn") == ev.get("turn"):
                self.pending_memories.pop(sk, None)
            if ev["data"].get("voice"):
                self.spawn(self._settle_later())  # in case no feature ends up speaking
            else:
                self.settle()
        if ev["type"] in TO_MOD:
            self._fanout(ev)
        feature_ev = {**ev, "_turn": completed_turn} if completed_turn else ev
        for f in self.registry.active():
            if ev["type"] in f.subscribes and (fn := f.handlers.get(ev["type"])):
                self.spawn(self._handle(f, fn, feature_ev))

    async def _handle(self, f: Feature, fn: Callable, ev: dict) -> None:
        try:
            result = fn(self, ev)
            if asyncio.iscoroutine(result):
                await result
        except Exception as exc:  # one feature never takes the daemon down
            self.log.exception("feature %s failed on %s", f.id, ev["type"])
            self.set_state("error", f"{f.id}: {exc}")

    def spawn(self, coro: Awaitable) -> asyncio.Task:
        task = asyncio.ensure_future(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    def _fanout(self, ev: dict) -> None:
        line = (json.dumps(ev) + "\n").encode()
        targets = [ev["session"]] if ev.get("session") in self.sessions else list(self.sessions)
        for sid in targets:
            for q in self.sessions.get(sid, []):
                if q.qsize() < 500:
                    q.put_nowait(line)

    def attach(self, sid: str, q: asyncio.Queue) -> None:
        self.sessions.setdefault(sid, []).append(q)
        if not sid.startswith(WATCH_PREFIX):
            self.active_session = self.active_session or sid

    def detach(self, sid: str, q: asyncio.Queue) -> None:
        queues = self.sessions.get(sid, [])
        if q in queues:
            queues.remove(q)
        if not queues:
            self.sessions.pop(sid, None)
            self.voice_requests.pop(sid, None)
            self.pending_questions.pop(sid, None)
            self.pending_memories.pop(sid, None)
            self.turns.pop(sid, None)
            if self._situation_store is not None:
                self._situation_store.clear(sid)
            self.busy.discard(sid)
            if self.active_session == sid:  # never address a wake to a session that left
                self.active_session = next((s for s in self.sessions if not s.startswith(WATCH_PREFIX)), None)

    def features_view(self) -> dict:
        return {"muted": self.muted, "features": [
            {"id": fid, "label": f.label or fid, "description": f.description, "enabled": self.registry.enabled(fid)}
            for fid, f in self.registry.features.items()]}

    def instructions(self) -> dict:
        active = self.registry.active()
        join = lambda attr: "\n\n".join(t for f in active if (t := _text(getattr(f, attr), self)))
        return {"system": join("instructions"), "voice_context": join("voice_context"),
                "typed_context": join("typed_context")}

    def write_instructions(self) -> None:
        private_dirs()
        tmp = RUN / "instructions.json.tmp"
        tmp.write_text(json.dumps(self.instructions()))
        os.replace(tmp, RUN / "instructions.json")

    def expects_confirmation(self, session: str | None) -> bool:
        return self.pending_questions.get(session or "-", 0) > time.monotonic()

    async def interrupt(self, session: str | None) -> None:
        if turn := self.turns.get(session or "-"):
            turn["interrupted"] = True
        self.pending_questions.pop(session or "-", None)
        self.pending_memories.pop(session or "-", None)
        self.emit("voice.interrupt", session=session)
        await self.speech.stop_all()

    def settle(self) -> None:
        """Back to idle when nothing is running and nothing is about to be spoken."""
        if self.state in ("thinking", "transcribing") and not self.busy:
            self.set_state("idle")

    async def _settle_later(self) -> None:
        await asyncio.sleep(self.settle_delay)
        if not (self.speech and self.speech.busy()):
            self.settle()

    def sync_runners(self) -> None:
        """Start each enabled feature's `run` loop (again, if it ended); cancel it when the feature is off."""
        for fid, f in self.registry.features.items():
            task, want = self.runners.get(fid), f.run is not None and self.registry.enabled(fid)
            if want and (task is None or task.done() and time.monotonic() - task.started > 10):  # no busy loop
                task = self.runners[fid] = asyncio.ensure_future(self._handle(f, _run_of(f), {"type": "run"}))
                task.started = time.monotonic()
            elif not want and task:
                task.cancel()
                del self.runners[fid]

    # ---- shared plumbing features call ---------------------------------
    async def hear(self, pcm: bytes, session: str | None, source: str, record_ms: float,
                   text: str | None = None, context: str | None = None, started: float | None = None,
                   prefix=None, captured_at: float | None = None) -> None:
        """STT -> auto-send path shared by the Talk button (F2) and the wake word (F6).

        `text`: a transcript already made of this audio (core/endpoint.py's finished check), sent without a
        second STT call; the same noise and empty checks still apply. `context`: per-turn context the mod
        attaches to this prompt (always_listen's background notes, marked as untrusted data). `started`: the
        recording's monotonic start; a recording that Jarvis's own playback overlapped, even partly, is dropped.
        Any transcript that matches a line Jarvis spoke in the last 30 s is dropped too (core/self_echo.py)."""
        from core import self_echo
        from core.audio import clean_transcript, speech_span, voice_stop
        captured_at = time.monotonic() if captured_at is None else captured_at
        # tail=0: conversation mode opens 0.4 s after a reply ends, by design; only real playback counts here
        if started is not None and self_echo.overlaps(started, tail=0.0):
            self.log.info("hear dropped source=%s action=overlap", source)
            self.set_state("idle")
            return
        if not self.sessions:
            self.set_state("error", "No Claude Code session is attached")
            return
        self.set_state("transcribing")
        spoken_ms, endpoint_ms = speech_span(pcm)
        if spoken_ms < 200:
            self.set_state("idle")
            self.emit("ui.toast", {"text": f"I didn't catch anything, {self.address}."}, session=session)
            return
        settings = self.registry.settings("voice_in")
        t0 = time.monotonic()
        try:
            from core.endpoint import rolling_text  # `prefix`: the words already transcribed at a pause
            text = clean_transcript(text if text is not None else await rolling_text(self.stt, pcm, prefix))
        except Exception as exc:
            self.set_state("error", f"Speech-to-text failed: {exc}")
            return
        stt_ms = (time.monotonic() - t0) * 1000
        if text and self_echo.echoes(text):  # never the words in the log
            self.log.info("hear dropped source=%s action=echo", source)
            self.set_state("idle")
            return
        if not text:
            self.set_state("idle")
            self.emit("ui.toast", {"text": f"Only noise, {self.address}; nothing sent."}, session=session)
            return
        from core import traces  # self_improvement: owner-approved STT corrections; returns text as is on any error
        text = traces.correct(self, text)
        session = session or self.active_session
        if voice_stop(text):
            await self.interrupt(session)
            self.settle()
            return
        auto = bool(settings.get("auto_send", True))
        # answer_cache serve mode: a confident stable-fact hit is spoken here and never reaches Claude Code.
        # Not for drafts, background context, confirmations, or while a guard question/memory confirm is pending.
        if (auto and not context and not CONFIRM_RE.match(text.strip()) and self.registry.enabled("answer_cache")
                and not self.expects_confirmation(session) and not self.guard_question()):
            from features.answer_cache import serve_voice
            if serve_voice(self, text, session):  # on the loop: emit is not thread-safe; one MiniLM embed
                self.set_state("idle")
                return
        identifier, now = uuid4().hex, time.monotonic()
        requests = self.voice_requests.setdefault(session, {})
        if len(requests) >= 32:
            requests.pop(next(iter(requests)))
        requests[identifier] = {"text": text, "source": source, "issued": now, "timing": {
            "speech_end": captured_at - endpoint_ms / 1000, "endpoint": endpoint_ms, "record": round(record_ms),
            "stt": round(stt_ms), "capture_to_submit": round((now - captured_at) * 1000),
        }}
        data = {"id": identifier, "text": text, "source": source, "auto_send": auto, "human": True,
                "t_record_ms": round(record_ms), "t_stt_ms": round(stt_ms)}
        if CONFIRM_RE.match(text.strip()) and (pending := self.guard_question()):
            data["confirm"] = {"hash": pending, "nonce": self.issue_confirm(pending, session)}
        if context:
            data["context"] = context
        self.emit("voice.prompt", data, session=session)
        self.set_state("thinking" if auto else "idle")

    # ---- guard confirmation proof --------------------------------------
    def guard_question(self) -> str | None:
        """The hash of the guard question pending right now (features/guard_voice.py reads the guard's file)."""
        try:
            from features import guard_voice
            p = guard_voice.read()
        except Exception:  # noqa: BLE001  no readable question means nothing is confirmable
            return None
        return str(p["hash"]) if p and p.get("hash") else None

    def issue_confirm(self, guard_hash: str, session: str | None) -> str:
        """A single-use nonce, bound to this guard question and session, for a "confirm" the mic heard."""
        now = time.monotonic()
        for k in [k for k, v in self.confirm_nonces.items() if v["expires"] < now]:
            del self.confirm_nonces[k]
        while len(self.confirm_nonces) >= 8:
            self.confirm_nonces.pop(next(iter(self.confirm_nonces)))
        nonce = secrets.token_urlsafe(24)
        self.confirm_nonces[nonce] = {"hash": guard_hash, "session": session, "expires": now + CONFIRM_TTL_S}
        return nonce

    def redeem_confirm(self, nonce: str, guard_hash: str, session: str | None) -> bool:
        """True once for a nonce this daemon issued, for the same question and session, while it is pending."""
        entry = self.confirm_nonces.pop(nonce, None) if nonce else None
        return bool(entry and entry["expires"] >= time.monotonic() and entry["hash"] == guard_hash
                    and entry["session"] == session and self.guard_question() == guard_hash)

    # ---- lifecycle -----------------------------------------------------
    async def start(self) -> None:
        import aiohttp
        from core.audio import Recorder
        from core.eleven import ElevenLabs
        from core.speech import PcmPlayer, SpeechQueue
        from core.eleven import ElevenStt
        from core.eleven_credits import Credits
        self.http = aiohttp.ClientSession()
        self.eleven = ElevenLabs(self.key(), self.http, backup=self.backup_key(), third=self.third_key(), fourth=self.fourth_key(),
                                 on_switch=self._key_switched,
                                 log=self.log, prefer=self.registry.settings("voice_out").get("key", "primary"),
                                 remaining=self._remaining_credits)
        self.credits = Credits(lambda: dict(self.eleven.keys), log=self.log)  # real credits, 30 min/key, background
        self.eleven.credits = self.credits
        self.credits.refresh()
        self.stt = ElevenStt(self.eleven, lambda: self.registry.settings("voice_in"), self._local_stt,
                             prefer=self.speech_prefer, loader=self._load_local_stt)
        self.audio = Recorder(on_level=self._level)
        out = lambda: self.registry.settings("voice_out")
        rate = lambda: int(out().get("output_format", "pcm_24000").split("_")[1])

        from core.local_tts import LocalTts, with_fallback
        self.local_tts = LocalTts(lambda: self.registry.settings("local_tts"), log=self.log)

        def synth(text: str, meta: dict):
            s = out()
            self.eleven.use(s.get("key", "primary"))
            self.credits.refresh()  # non-blocking; each key at most once per 30 min
            model = s.get("model_id", "eleven_flash_v2_5")
            cloud = lambda: self.eleven.tts(text, s.get("voice_id", ""), model,
                                            s.get("output_format", "pcm_24000"),
                                            {k: s[k] for k in ("stability", "similarity_boost", "speed") if k in s})
            local = (lambda: self.local_tts.synth(text, rate())) if self.registry.enabled("local_tts") else None
            skip = self.tts_skip_reason(len(text))
            self.tts_engine = "piper" if skip and local else self.tts_engine

            def done(engine: str, reason: str) -> None:
                self.tts_engine = engine
                info = {"engine": engine, "chars": len(text), "reason": reason,
                        "model": model if engine == "elevenlabs" else self.registry.settings("local_tts").get("voice", ""),
                        "key": self.eleven.last_key if engine == "elevenlabs" else None}
                self.log.info("tts spoken by %s%s", engine, f" (reason: {reason})" if reason else "")
                if self.registry.enabled("usage_tracking"):
                    from features import usage_tracking
                    usage_tracking.record_tts(self, info, meta)
            return with_fallback(cloud, local, log=self.log, on_fallback=self._tts_fallback, on_done=done,
                                 skip_reason=skip)

        self.speech = SpeechQueue(synth, lambda: PcmPlayer(rate(), on_level=self._level),
                                  on_speaking=self._speaking, on_spoken=self._spoken, on_error=self._speech_error)
        self.spawn(self.speech.run())
        if self.registry.enabled("memory"):
            self.spawn(self._warm_memory())

    def _level(self, rms: float) -> None:
        self.emit("audio.level", {"rms": round(rms, 3)})

    def _speaking(self, active: bool) -> None:
        if active:
            self.set_state("speaking")
        elif self.state == "speaking":
            self.set_state("thinking" if self.busy else "idle")

    def _speech_error(self, exc: Exception) -> None:
        self.set_state("error", f"Speech failed: {exc}")

    def _spoken(self, text: str, meta: dict, stages: dict) -> None:
        self.last_spoken = text
        session = meta.get("session")
        self.emit("speech.spoken", {"text": text}, session=session)
        if not meta.get("completed_reply") or "playback_at" not in stages:
            return
        if meta.get("question") and session and session not in self.busy:
            self.pending_questions[session] = time.monotonic() + 60
        if timing := meta.get("timing"):
            report = {k: round(v) for k, v in {**timing, **stages}.items() if k not in ("speech_end", "playback_at")}
            report["total"] = round((stages["playback_at"] - timing["speech_end"]) * 1000)
            self.log.info("voice-turn timings session=%s %s", session, report)
            self.emit("timings", report, session=session)
        if meta.get("voice"):
            self.emit("reply.played", session=session, turn=meta.get("turn"))

    async def close(self) -> None:
        for queues in self.sessions.values():  # end every /events stream now: aiohttp would wait 60 s for them
            for q in queues:
                q.put_nowait(None)
        for task in self.runners.values():
            task.cancel()
        if self.speech:
            await self.speech.stop_all()
        if self.audio:
            await self.audio.stop()
        if self.http:
            await self.http.close()
        from core import aec
        await aec.stop(self.log)


def _summary(data: dict) -> str:
    """Log what happened, never what was said: prompt, reply and spoken text appear as a length only."""
    parts = []
    for k, v in data.items():
        if k in ("text", "answer", "context", "prompt", "query", "when") or (isinstance(v, str) and len(v) > 80):
            v = f"<{len(v)} chars>" if isinstance(v, str) else "<…>"
        elif isinstance(v, (list, dict)):
            v = f"<{len(v)} items>"
        parts.append(f"{k}={v}")
    return " ".join(parts).replace("\n", " ")


def make_app(j: Jarvis):
    from aiohttp import web

    async def body(req) -> dict:
        try:
            return await req.json()
        except Exception:
            return {}

    ok = lambda **kw: web.json_response({"ok": True, **kw})

    async def health(req):
        return web.json_response({"ok": True, "pid": os.getpid(), "uptime_s": round(time.time() - j.started),
                                  "state": j.state, "reason": j.reason, "sessions": len(j.sessions),
                                  "key_present": bool(j.key()), "backup_key_present": bool(j.backup_key()), "eleven_key": j.eleven_key(), "last_spoken": j.last_spoken, "wake": j.wake_stats, "listen": j.listen_stats, "aec": aec.status(), "speech": j.speech_view(),
                                  **j.features_view()})

    async def events(req):
        sid = req.query.get("session") or f"anon-{id(req)}"
        resp = web.StreamResponse(headers={"Content-Type": "application/x-ndjson", "Cache-Control": "no-cache"})
        await resp.prepare(req)
        q: asyncio.Queue = asyncio.Queue()
        j.attach(sid, q)
        hello = [event("state.change", {"state": j.state, "reason": j.reason}, session=sid),
                 event("features.changed", j.features_view(), session=sid)]
        try:
            for ev in hello:
                await resp.write((json.dumps(ev) + "\n").encode())
            while True:
                try:
                    line = await asyncio.wait_for(q.get(), HEARTBEAT_S)
                except asyncio.TimeoutError:
                    line = b"\n"  # keepalive: a write is what finds a client that went away while idle
                if line is None:  # jarvisd is closing
                    break
                await resp.write(line)
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            j.detach(sid, q)
        return resp

    async def post_event(req):
        try:
            ev = await req.json()
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        if isinstance(ev, dict) and ev.get("type") in DAEMON_ONLY:
            j.log.warning("refused externally posted %s", ev.get("type"))
            return web.json_response({"ok": False, "error": "only jarvisd produces this event"}, status=403)
        try:
            j.publish(ev)
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return ok()

    async def hud_command(req):
        """A command typed or dictated in the HUD page. The HUD server proves itself with the per-boot ingress
        secret; the prompt goes to the active session only and carries no confirmation proof."""
        given = req.headers.get(INGRESS_HEADER, "")
        if not given or not hmac.compare_digest(given.encode(), j.ingress_secret.encode()):
            return web.json_response({"ok": False, "error": "not the HUD"}, status=403)
        text = str((await body(req)).get("text", "")).strip()
        if not text or len(text) > 4000:
            return web.json_response({"ok": False, "error": "say something first (up to 4000 characters)"},
                                     status=400)
        session = j.active_session
        if session is None or session not in j.sessions:
            return web.json_response({"ok": False, "error": "no Claude Code session is attached"}, status=409)
        j.emit("voice.prompt", {"id": uuid4().hex, "text": text, "source": "hud", "auto_send": True,
                                "human": True}, session=session)
        return ok()

    async def guard_redeem(req):
        """The mod spends a confirmation nonce before it runs the guard's confirm. Single use."""
        b = await body(req)
        if j.redeem_confirm(str(b.get("nonce", "")), str(b.get("hash", "")), b.get("session")):
            return ok()
        return web.json_response({"ok": False, "error": "no such confirmation"}, status=403)

    async def talk(req):
        b = await body(req)
        j.emit("voice.talk", {"action": b.get("action", "toggle")}, session=b.get("session") or j.active_session)
        return ok()

    async def stop(req):
        """Stop everything: cut speech, and drop a recording in progress without sending it."""
        await j.interrupt((await body(req)).get("session") or j.active_session)
        if j.audio.recording:
            await j.audio.stop()
            j.set_state("idle")
        return ok()

    async def mute(req):
        j.muted = bool((await body(req)).get("on", not j.muted))
        if j.muted:
            await j.speech.stop_all()
        j.emit("features.changed", j.features_view())
        return ok(muted=j.muted)

    async def features(req):
        if req.method == "PUT":
            b = await body(req)
            if b.get("id") not in j.registry.features:
                return web.json_response({"ok": False, "error": "unknown feature"}, status=404)
            j.registry.update(b["id"], enabled=bool(b.get("enabled")))
            j.sync_runners()
            j.write_instructions()
            j.emit("features.changed", j.features_view())
        return web.json_response(j.features_view())

    async def speak(req):
        b = await body(req)
        j.emit("speak.request", {"text": str(b.get("text", "")), "priority": b.get("priority", "reply")},
               session=b.get("session"))
        return ok()

    async def playback(req):
        """Another process is about to play audio: register it with the self-echo guard (core/self_echo.py)."""
        from core import self_echo
        b = await body(req)
        try:
            seconds = min(600.0, max(0.0, float(b.get("seconds", 0))))
        except (TypeError, ValueError):
            return web.json_response({"ok": False, "error": "seconds must be a number"}, status=400)
        self_echo.external(str(b.get("text", "")), seconds)
        j.log.info("playback announced seconds=%.1f", seconds)  # never the words
        return ok()

    async def doctor(req):
        from core.doctor import run_doctor
        return web.json_response(await run_doctor(j, full=(await body(req)).get("full", True)))

    async def reminders(req):
        from core import reminders as R
        store, a = R.Store(HOME / "reminders.json"), j.address
        if req.method == "GET":
            rs = store.pending()
            return ok(line1=R.line_list(rs, a), reminders=rs)
        b = await body(req)
        if req.method == "POST":
            when = R.parse_when(str(b.get("when", "")))
            if when is None:
                return web.json_response({"ok": False, "line1": R.line_unclear(a)})
            text = str(b.get("text", "")).strip()
            if when.kind == "reminder" and not text:
                return web.json_response({"ok": False, "line1": f"What should I remind you of, {a}?"})
            r = store.add(text, when)
            j.reminders_changed.set()
            return ok(line1=R.line_set(r, a), reminder=r)
        res = store.cancel(str(b.get("query") or b.get("id") or ""), a)
        j.reminders_changed.set()
        return web.json_response(res)

    def current_turn(session: str | None) -> dict | None:
        if session:
            return j.turns.get(session)
        if j.active_session in j.turns:
            return j.turns[j.active_session]
        return next(iter(j.turns.values())) if len(j.turns) == 1 else None

    async def memory(req):
        from core import memory as M
        store, a = j.memory_store(), j.address
        if req.method == "GET":
            q = req.query.get("q", "")
            semantic = bool(q and req.query.get("mode") != "literal")
            mode = "fts"
            if not q:
                hits = await asyncio.to_thread(store.load_memories)
            elif semantic:
                result = await asyncio.to_thread(j.memory_retriever().search, q, limit=5, memory_only=True)
                mode = result["mode"]
                ids = list(dict.fromkeys(r["memory_id"] for r in result["rows"] if r.get("memory_id")))
                hits = [hit for rid in ids if (hit := store.memory(rid))]
            else:
                hits = await asyncio.to_thread(store.search_memories, q, 5)
            if not hits:
                line = M.line_nothing(a)
            elif semantic:
                line = f"I found {len(hits)} related {'note' if len(hits) == 1 else 'notes'}, {a}."
            else:
                line = M.line_recall(hits[0]["text"]) if q else f"I have {len(hits)} notes, {a}."
            return ok(line1=line, matches=hits, mode=mode)
        b = await body(req)
        turn = current_turn(b.get("session"))
        if req.method == "POST":
            if not j.registry.enabled("memory"):
                return web.json_response({"ok": False, "line1": "Memory is off."}, status=403)
            if confirmation := b.get("confirm"):
                pending = j.pending_memories.get(turn["session"]) if turn else None
                if (not pending or not pending["ready"] or pending["id"] != confirmation or turn["voice"]
                        or pending.get("confirm_turn") != turn["id"]
                        or turn["prompt"].strip().casefold().rstrip(".!?") not in ("yes", "confirm")
                        or pending["expires"] <= time.monotonic()):
                    return web.json_response({"ok": False, "line1": "There is no confirmed memory to save."}, status=403)
                def confirm_memory():
                    record = store.add_memory(pending["text"], "voice-confirmed", pending["kind"],
                                              supersedes_id=pending.get("supersedes"),
                                              importance=int(pending.get("importance", 50)))
                    j.memory_retriever().index_pending(batches=1, require_loaded=True)
                    return record

                r = await asyncio.to_thread(confirm_memory)
                j.pending_memories.pop(turn["session"], None)
                return ok(line1=M.line_noted(r["text"], a), memory=r)
            text = str(b.get("text", "")).strip()
            kind = b.get("kind", "note")
            supersedes = str(b.get("supersedes", "")).strip() or None
            importance = 100 if kind == "priority" and re.search(r"\b(?:top|highest|main)\b", text, re.I) \
                else 85 if kind == "priority" else 70 if kind in {"project", "decision", "constraint"} else 50
            if kind not in M.KINDS or len(text) > 400:
                return web.json_response({"ok": False, "line1": "I need a short note and a valid memory type."}, status=400)
            requested = bool(turn and M.asks_to_save(turn["prompt"]))
            if kind != "note" and not requested:
                return web.json_response({"ok": False, "line1": "Ask me to remember that preference first."}, status=403)
            if (requested and turn["voice"] and turn["source"] in {"talk", "wake", "conversation"}
                    and not M.gate(text, turn, allow_unverified=True)):
                pending = j.pending_memories.get(turn["session"])
                if (not pending or (pending["turn"], pending["text"], pending["kind"], pending.get("supersedes"))
                        != (turn["id"], text, kind, supersedes)):
                    pending = {"id": uuid4().hex, "text": text, "kind": kind, "turn": turn["id"],
                               "supersedes": supersedes, "importance": importance,
                               "expires": time.monotonic() + 120, "ready": False}
                    j.pending_memories[turn["session"]] = pending
                return ok(pending=True, id=pending["id"],
                          line1=f"I heard: {M.strip_end(text)}. Type yes to save that.")
            why = M.gate(text, turn)
            if why:
                j.log.info("memory write refused: %s", why)
                return web.json_response({"ok": False, "error": why, "line1": M.line_refused(a)}, status=403)
            def save_memory():
                project = j.memory_project(turn.get("workspace", ""))
                record = store.add_memory(
                    text, "voice" if turn["voice"] else "typed", kind,
                    project_scope=project["id"] if project and kind in {"project", "priority", "decision", "task"} else "",
                    supersedes_id=supersedes, importance=importance,
                )
                j.memory_retriever().index_pending(batches=1, require_loaded=True)
                return record

            r = await asyncio.to_thread(save_memory)
            return ok(line1=M.line_noted(text, a), memory=r)
        # DELETE: who, not what (the confirming prompt is just "yes")
        why = M.gate("x", {**turn, "prompt": "x"}) if turn else "no turn in progress"
        if why:
            return web.json_response({"ok": False, "error": why, "line1": M.line_refused(a)}, status=403)
        hit = await asyncio.to_thread(store.forget, str(b.get("id", "")))
        if not hit:
            return web.json_response({"ok": False, "line1": M.line_nothing(a)})
        return ok(line1=M.line_forgotten(a), forgotten=hit)

    async def context(req):
        b = await body(req)
        query = str(b.get("query", ""))[:1200]
        workspace = str(b.get("workspace", ""))[:4096]
        session = str(b.get("session", ""))[:200]
        try:
            max_chars = max(400, min(12_000, int(
                b.get("max_chars", j.registry.settings("memory").get("context_chars", 4800))
            )))
        except (TypeError, ValueError):
            max_chars = 4800
        from core.query_analysis import analyze_query, needs_context, needs_situation
        frame = analyze_query(query)
        relevant = needs_context(frame)
        if session and workspace:
            j.situations().update(session, {"workspace": workspace}, source="context")
        situation = ""
        if session and needs_situation(frame):
            situation = j.situations().context(session, max_chars=min(1600, max_chars // 3))
        learning = ""
        if relevant and j.registry.enabled("operations"):
            from core.operations import learning_context
            try:
                learning = await asyncio.wait_for(asyncio.to_thread(
                    learning_context, j.state_store(), query, max_chars=min(1200, max_chars // 4),
                ), timeout=0.05)
            except (asyncio.TimeoutError, OSError, sqlite3.Error):
                learning = ""
        if not j.registry.enabled("memory"):
            block = "\n\n".join(part for part in (situation, learning) if part)[:max_chars]
            return ok(version=2, preferences=[], items=[], conflicts=[], block=block, mode="off",
                      situation=bool(situation), learning=bool(learning))
        auxiliary_chars = len(situation) + len(learning) + (2 if situation else 0) + (2 if learning else 0)
        memory_budget = max(800, max_chars - auxiliary_chars)
        def retrieve_context():
            project = j.memory_project(workspace)
            project_id = project["id"] if project else None
            # prompt compression (core/prompt_compress.py): memory.context_tokens, 0 turns it off
            mem = j.registry.settings("memory")
            try:
                tokens = max(0, int(mem.get("context_tokens", 500)))
            except (TypeError, ValueError):
                tokens = 500
            key = (j.memory_store().generation(), frame.normalized, project_id, memory_budget, tokens)
            with _CONTEXT_LOCK:
                cached = _CONTEXT_CACHE.get(key)
                if cached is not None:
                    _CONTEXT_CACHE.move_to_end(key)
                    return dict(cached)
            fresh = j.memory_retriever().context(query, project_id=project_id, max_chars=memory_budget,
                                                 token_budget=tokens or None)
            with _CONTEXT_LOCK:
                _CONTEXT_CACHE[key] = fresh
                while len(_CONTEXT_CACHE) > 64:
                    _CONTEXT_CACHE.popitem(last=False)
            return dict(fresh)
        if not relevant:
            # Chit-chat, acknowledgements and short controls: no retrieval, no frame block.
            result = {"version": 2, "intent": frame.intent, "mode": "skipped", "elapsed_ms": 0,
                      "items": [], "conflicts": [], "block": ""}
        else:
            try:
                result = await asyncio.wait_for(
                    asyncio.to_thread(retrieve_context),
                    timeout=0.15,
                )
            except Exception:  # fail open: a retrieval error must never block the prompt
                result = {"version": 2, "intent": "general", "mode": "timeout", "elapsed_ms": 150,
                          "items": [], "conflicts": [], "block": ""}
        preferences = [
            {"kind": item["kind"], "text": item["text"]} for item in result["items"]
            if item["source"] == "memory" and item["kind"] in {"preference", "communication_preference", "interest", "project"}
        ]
        result["block"] = "\n\n".join(
            part for part in (situation, learning, result.get("block", "")) if part
        )[:max_chars]
        return ok(**result, preferences=preferences, situation=bool(situation), learning=bool(learning))

    async def route(req):
        # model_router: the mod's agent.spawn hook asks which model a routed turn's subagents should use.
        # Answers a model only when the feature is enabled in enforce mode and the turn was classified.
        b = await body(req)
        from features.model_router import decision
        d = decision(j, str(b.get("turn", ""))[:200]) if "model_router" in j.registry.features else None
        return ok(model=d["model"] if d else None)

    async def memory_stats(req):
        return ok(stats=await asyncio.to_thread(j.memory_store().stats))

    async def memory_rebuild(req):
        retriever = j.memory_retriever()
        roots = [str(path) for path in j.registry.settings("memory").get("project_roots", [])]
        j.spawn(asyncio.to_thread(retriever.warm, roots))
        return ok(line1="The local memory index is rebuilding in the background.")

    async def projects(req):
        rows = await asyncio.to_thread(j.memory_store().projects)
        return ok(projects=rows, count=len(rows))

    async def priorities(req):
        rows = await asyncio.to_thread(j.memory_store().load_memories, kinds=("priority",))
        return ok(priorities=list(reversed(rows)), count=len(rows))

    def operation_roots() -> list[str]:
        return j.registry.settings("operations").get("project_roots") \
            or j.registry.settings("memory").get("project_roots", [])

    async def ops_stats(req):
        return ok(stats=await asyncio.to_thread(j.state_store().stats))

    async def ops_projects(req):
        from core.operations import ProjectCommandCenter
        center = ProjectCommandCenter(j.state_store(), operation_roots())
        if req.method == "GET":
            return ok(projects=await asyncio.to_thread(center.status))
        b = await body(req)
        try:
            project = await asyncio.to_thread(center.scan, Path(str(b.get("root", ""))))
        except (ValueError, OSError) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return ok(project=project)

    async def ops_goals(req):
        store = j.state_store()
        if req.method == "GET":
            return ok(goals=await asyncio.to_thread(store.goals, active_only=req.query.get("all") != "1"))
        b = await body(req)
        try:
            goal = await asyncio.to_thread(
                store.add_goal, str(b.get("title", "")), project_id=b.get("project_id"),
                priority=int(b.get("priority", 50)), deadline=b.get("deadline"), source=str(b.get("source", "owner")),
                confirmed=bool(b.get("confirmed", True)),
            )
        except (ValueError, TypeError, sqlite3.Error) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return ok(goal=goal)

    async def ops_tasks(req):
        store = j.state_store()
        if req.method == "GET":
            return ok(tasks=await asyncio.to_thread(store.tasks, include_done=req.query.get("all") == "1"))
        b = await body(req)
        try:
            if b.get("id") and b.get("status"):
                task = await asyncio.to_thread(
                    store.update_task, str(b["id"]), status=str(b["status"]), evidence=str(b.get("evidence", "")),
                )
            else:
                task = await asyncio.to_thread(
                    store.add_task, str(b.get("title", "")), goal_id=b.get("goal_id"),
                    project_id=b.get("project_id"), priority=int(b.get("priority", 50)),
                    deadline=b.get("deadline"), suggested=bool(b.get("suggested", False)),
                )
        except (ValueError, TypeError, sqlite3.Error) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return ok(task=task)

    async def ops_dependencies(req):
        b = await body(req)
        try:
            await asyncio.to_thread(j.state_store().add_dependency, str(b.get("task_id", "")),
                                    str(b.get("depends_on", "")))
        except (ValueError, sqlite3.Error) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return ok()

    async def ops_next(req):
        task = await asyncio.to_thread(j.state_store().next_task, req.query.get("project_id"))
        return ok(task=task)

    async def ops_relations(req):
        store = j.state_store()
        if req.method == "GET":
            return ok(relations=await asyncio.to_thread(store.relations, req.query.get("q", "")))
        b = await body(req)
        try:
            relation = await asyncio.to_thread(
                store.add_relation, str(b.get("subject", "")), str(b.get("predicate", "")), str(b.get("object", "")),
                confidence=float(b.get("confidence", 1.0)), confirmed=bool(b.get("confirmed", False)),
                source=str(b.get("source", "owner")), project_id=b.get("project_id"), valid_until=b.get("valid_until"),
            )
        except (ValueError, TypeError, sqlite3.Error) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return ok(relation=relation)

    async def ops_feedback(req):
        store = j.state_store()
        if req.method == "GET":
            return ok(feedback=await asyncio.to_thread(store.feedback))
        b = await body(req)
        try:
            record = await asyncio.to_thread(
                store.add_feedback, str(b.get("kind", "")), str(b.get("text", "")),
                request_hash=str(b.get("request_hash", "")), durable=bool(b.get("durable", False)),
                confirmed=bool(b.get("confirmed", False)),
            )
        except (ValueError, sqlite3.Error) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return ok(feedback=record)

    async def ops_plans(req):
        store = j.state_store()
        if req.method == "GET":
            return ok(plan=await asyncio.to_thread(store.plan, req.query.get("id", "")))
        b = await body(req)
        try:
            operation = str(b.get("operation", ""))
            if operation == "approve":
                plan = await asyncio.to_thread(
                    j.plan_executor().approve, str(b.get("plan_id", "")), confirmed=bool(b.get("confirmed", False)),
                )
                return ok(plan=plan)
            if operation == "preview":
                preview = await asyncio.to_thread(j.plan_executor().preview, str(b.get("plan_id", "")))
                return ok(preview=preview)
            if operation == "execute":
                plan = await asyncio.to_thread(
                    j.plan_executor().execute, str(b.get("plan_id", "")),
                    approved_steps=set(map(str, b.get("approved_steps", []))),
                    rollback_on_failure=bool(b.get("rollback_on_failure", True)),
                )
                return ok(plan=plan)
            if b.get("plan_id"):
                step = await asyncio.to_thread(
                    store.add_plan_step, str(b["plan_id"]), str(b.get("title", "")),
                    risk=str(b.get("risk", "low")), requires_approval=bool(b.get("requires_approval", False)),
                    precondition=str(b.get("precondition", "")), expected=str(b.get("expected", "")),
                    rollback=str(b.get("rollback", "")), action=str(b.get("action", "manual")),
                    inputs=b.get("inputs") if isinstance(b.get("inputs"), dict) else {},
                )
                return ok(step=step)
            plan = await asyncio.to_thread(store.create_plan, str(b.get("objective", "")), risk=str(b.get("risk", "low")))
        except PermissionError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=403)
        except (ValueError, RuntimeError, sqlite3.Error) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return ok(plan=plan)

    async def ops_situation(req):
        session = str(req.query.get("session", ""))[:200]
        if req.method == "GET":
            return ok(situation=j.situations().get(session))
        b = await body(req)
        session = str(b.pop("session", session))[:200]
        source = str(b.pop("source", "manual"))[:80]
        try:
            if req.method == "DELETE":
                j.situations().clear(session)
                return ok()
            situation = j.situations().update(session, b, source=source)
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return ok(situation=situation)

    async def ops_monitors(req):
        from core.operations import MonitorRunner
        store = j.state_store()
        if req.method == "GET":
            return ok(monitors=await asyncio.to_thread(store.monitors))
        b = await body(req)
        try:
            if b.get("action") == "run":
                results = await asyncio.to_thread(MonitorRunner(store, operation_roots()).run_due)
                return ok(results=results)
            monitor = await asyncio.to_thread(
                store.add_monitor, str(b.get("name", "")), str(b.get("kind", "")), str(b.get("target", "")),
                interval_s=int(b.get("interval_s", 60)), config=b.get("config") or {}, enabled=bool(b.get("enabled", True)),
            )
        except (ValueError, TypeError, sqlite3.Error) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return ok(monitor=monitor)

    async def ops_permissions(req):
        store = j.state_store()
        if req.method == "GET":
            return ok(permissions=await asyncio.to_thread(store.permissions))
        b = await body(req)
        try:
            permission = await asyncio.to_thread(store.set_permission, str(b.get("capability", "")), str(b.get("mode", "")))
        except (ValueError, sqlite3.Error) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return ok(permission=permission)

    async def ops_briefing(req):
        from core.operations import briefing_text
        briefing = await asyncio.to_thread(j.state_store().briefing)
        return ok(briefing=briefing, line1=briefing_text(briefing))

    async def ops_offline(req):
        from core.operations import OfflineRouter
        routed = OfflineRouter.route(str((await body(req)).get("text", "")))
        return ok(**routed)

    async def ops_meeting(req):
        from core.operations import MeetingAssistant
        result = await asyncio.to_thread(MeetingAssistant.analyze, str((await body(req)).get("transcript", "")))
        return ok(analysis=result)

    async def ops_evidence(req):
        from core.operations import Evidence, EvidenceVerifier
        b = await body(req)
        try:
            evidence = [Evidence(**item) for item in b.get("evidence", [])]
            result = EvidenceVerifier.verify(str(b.get("claim", "")), evidence,
                                             max_age_s=b.get("max_age_s"))
        except (TypeError, ValueError) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return ok(verification=result)

    async def shutdown(req):
        j.stopping.set()
        return ok()

    app = web.Application()
    app.router.add_get("/health", health)
    app.router.add_get("/events", events)
    app.router.add_post("/event", post_event)
    app.router.add_post("/hud/command", hud_command)
    app.router.add_post("/guard/redeem", guard_redeem)
    app.router.add_post("/talk", talk)
    app.router.add_post("/stop", stop)
    app.router.add_post("/mute", mute)
    app.router.add_route("GET", "/features", features)
    app.router.add_route("PUT", "/features", features)
    app.router.add_post("/speak", speak)
    app.router.add_post("/doctor", doctor)
    app.router.add_post("/playback", playback)
    app.router.add_post("/shutdown", shutdown)
    app.router.add_post("/context", context)
    app.router.add_post("/route", route)
    app.router.add_get("/memory/stats", memory_stats)
    app.router.add_post("/memory/rebuild", memory_rebuild)
    app.router.add_get("/projects", projects)
    app.router.add_get("/priorities", priorities)
    app.router.add_get("/ops/stats", ops_stats)
    app.router.add_route("GET", "/ops/projects", ops_projects)
    app.router.add_route("POST", "/ops/projects", ops_projects)
    app.router.add_route("GET", "/ops/goals", ops_goals)
    app.router.add_route("POST", "/ops/goals", ops_goals)
    app.router.add_route("GET", "/ops/tasks", ops_tasks)
    app.router.add_route("POST", "/ops/tasks", ops_tasks)
    app.router.add_post("/ops/dependencies", ops_dependencies)
    app.router.add_get("/ops/next", ops_next)
    app.router.add_route("GET", "/ops/relations", ops_relations)
    app.router.add_route("POST", "/ops/relations", ops_relations)
    app.router.add_route("GET", "/ops/feedback", ops_feedback)
    app.router.add_route("POST", "/ops/feedback", ops_feedback)
    app.router.add_route("GET", "/ops/plans", ops_plans)
    app.router.add_route("POST", "/ops/plans", ops_plans)
    app.router.add_route("GET", "/ops/situation", ops_situation)
    app.router.add_route("POST", "/ops/situation", ops_situation)
    app.router.add_route("DELETE", "/ops/situation", ops_situation)
    app.router.add_route("GET", "/ops/monitors", ops_monitors)
    app.router.add_route("POST", "/ops/monitors", ops_monitors)
    app.router.add_route("GET", "/ops/permissions", ops_permissions)
    app.router.add_route("PUT", "/ops/permissions", ops_permissions)
    app.router.add_get("/ops/briefing", ops_briefing)
    app.router.add_post("/ops/offline", ops_offline)
    app.router.add_post("/ops/meeting", ops_meeting)
    app.router.add_post("/ops/evidence", ops_evidence)
    for m in ("GET", "POST", "DELETE"):
        app.router.add_route(m, "/reminders", reminders)
        app.router.add_route(m, "/memory", memory)
    return app


def _run_of(f: Feature) -> Callable:
    # Bind this feature now: a lambda in the loop would call whichever feature the loop reached last.
    return lambda j, ev: f.run(j)


def make_runner(j: Jarvis):
    from aiohttp import web
    # handler_cancellation: a client that disconnects cancels its /events handler at once (aiohttp's default
    # is off); the keepalive in /events is the second line of defence.
    return web.AppRunner(make_app(j), handler_cancellation=True, shutdown_timeout=2.0)


async def _watch(j: Jarvis) -> None:
    """Hot-reload features.json and exit once no session has been attached for a while."""
    empty_since = time.monotonic()
    while not j.stopping.is_set():
        await asyncio.sleep(1)
        with contextlib.suppress(Exception):
            if j.registry.load():
                j.write_instructions()
                j.emit("features.changed", j.features_view())
            j.sync_runners()  # also restarts a loop that ended (say, the mic went away)
        if any(not s.startswith(WATCH_PREFIX) for s in j.sessions):
            empty_since = time.monotonic()
        elif time.monotonic() - empty_since > IDLE_EXIT_S:
            j.log.info("no sessions attached for %ss; exiting", IDLE_EXIT_S)
            j.stopping.set()


async def amain() -> int:
    from aiohttp import web
    private_dirs()
    lock = open(RUN / "jarvisd.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("jarvisd is already running")
        return 0
    j = Jarvis()
    setup_logging([j.key(), j.backup_key(), j.third_key(), j.fourth_key()])
    j.log.info("jarvisd starting pid=%s key_present=%s", os.getpid(), bool(j.key()))
    runner = make_runner(j)
    vault_runner = None
    try:
        if j.registry.cfg.get("aec", True):
            from core import aec
            await aec.start(j.log)  # before any mic or player opens; falls back to plain devices on failure
        await j.start()
        await runner.setup()
        with contextlib.suppress(FileNotFoundError):
            SOCK.unlink()
        await web.UnixSite(runner, str(SOCK)).start()
        os.chmod(SOCK, 0o600)
        write_private(INGRESS_FILE, j.ingress_secret.encode())
        vault_runner = await start_vault_search(j)
        j.write_instructions()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, j.stopping.set)
        j.spawn(_watch(j))
        mode = j.registry.cfg.get("doctor_on_start", "full")
        if mode != "off":
            from core.doctor import run_doctor
            j.spawn(run_doctor(j, full=(mode == "full")))
        await j.stopping.wait()
        j.log.info("jarvisd stopping")
    except Exception:  # stderr goes nowhere (detached), so the reason lands in the redacted log
        j.log.exception("jarvisd failed")
        return 1
    finally:
        await j.close()
        await runner.cleanup()
        if vault_runner is not None:
            await vault_runner.cleanup()
        with contextlib.suppress(FileNotFoundError):
            SOCK.unlink()
        with contextlib.suppress(FileNotFoundError):
            VAULT_SEARCH_FILE.unlink()
        with contextlib.suppress(FileNotFoundError):
            INGRESS_FILE.unlink()
    return 0


def write_private(path: Path, payload: bytes) -> None:
    """Write a 0600 run file atomically (a reader never sees it half written or with wider permissions)."""
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(payload)
    os.replace(tmp, path)


VAULT_SEARCH_FILE = RUN / "vault_search.json"


async def start_vault_search(j: "Jarvis"):
    """Loopback-only listener for GET /vault/search. Its port and per-launch token go to a 0600 run file that
    `jarvis vault-search` reads. Failure is logged and leaves the rest of the daemon running."""
    from aiohttp import web
    from core import vault_search as VS
    try:
        port, token = VS.free_port(), VS.new_token()
        app = VS.make_vault_app(lambda q, k: VS.search_vault(q, k), token, port)
        runner = web.AppRunner(app, handler_cancellation=True)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        write_private(VAULT_SEARCH_FILE, json.dumps({"port": port, "token": token}).encode())
        j.log.info("vault search listening on 127.0.0.1:%s", port)
        asyncio.get_running_loop().run_in_executor(None, VS.warm)  # fire and forget: builds the index once
        return runner
    except Exception:  # noqa: BLE001
        j.log.exception("vault search listener failed to start")
        return None


if __name__ == "__main__":
    raise SystemExit(asyncio.run(amain()))
