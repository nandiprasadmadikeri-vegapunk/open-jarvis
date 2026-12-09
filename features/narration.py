"""Narration: short spoken status lines about work in progress, so Jarvis speaks up while it works.

Fixed templates only: no model writes these words, and nothing here is sent anywhere but the speech queue.
- the main agent sends work to background agents: "On it, sir." ("Working on three things at once." for several)
- a background agent finishes: "That's done, sir." (its report is never read out)
- the last of a parallel batch finishes: "All three are done, sir."
Spoken lines never say "agent": delegated work sounds like Jarvis doing it himself.
- a main-agent tool call runs long with nothing else said: "Still working on it, sir."
Subagents' own tool calls are never narrated. A line is dropped, not delayed, while the user is talking.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from core.jarvisd import Feature

GROUP_S = 0.5  # dispatches (or finishes) this close together are one line: "three agents"
TICK_S = 1.0   # how often a long tool call is checked
WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def number(n: int) -> str:
    return WORDS[n] if 0 <= n < len(WORDS) else str(n)


def dispatch_line(n: int, address: str) -> str:
    if n <= 1:
        return f"On it, {address}."
    return f"On it, {address}. Working on {number(n)} things at once."


def done_line(n: int, aborted: bool, address: str) -> str:
    if aborted and n <= 1:
        return f"That one was stopped, {address}."
    return f"That's done, {address}."


def all_done_line(n: int, address: str) -> str:
    return f"All {number(n)} are done, {address}."


def still_line(address: str) -> str:
    return f"Still working on it, {address}."


@dataclass
class State:
    voice: dict = field(default_factory=dict)        # session -> was its latest turn a voice turn
    agent_voice: dict = field(default_factory=dict)  # agent id -> was it dispatched from a voice turn
    open_tools: dict = field(default_factory=dict)   # session -> {token: started (monotonic)}
    watchers: dict = field(default_factory=dict)     # session -> its long-tool watch task
    last_still: dict = field(default_factory=dict)   # session -> when "still working" was last said this turn
    pending: dict = field(default_factory=dict)      # (kind, session) -> {"n", "aborted"} awaiting the group flush
    quiet_since: float = field(default_factory=time.monotonic)  # last speech requested or finished
    batch: dict = field(default_factory=dict)        # session -> {"open": set of agent ids, "size": n sent}
    seq: int = 0


def state(j) -> State:
    st = getattr(j, "_narration", None)
    if st is None:
        st = j._narration = State()
    return st


def may_speak(j, session, voice: bool) -> bool:
    """Speak only where a spoken reply would be, and never over the user."""
    if j.muted or not j.registry.enabled("voice_out"):
        return False
    if (j.audio and j.audio.recording) or j.state in ("listening", "transcribing"):
        return False
    return voice or j.registry.enabled("speak_typed")


def say(j, session, text: str, voice: bool) -> bool:
    if not may_speak(j, session, voice):
        return False
    j.emit("speak.request", {"text": text, "priority": "narration"}, session=session)
    return True


# ---- events ---------------------------------------------------------------
def on_turn_start(j, ev) -> None:
    st, s = state(j), ev.get("session")
    st.voice[s] = bool(ev["data"].get("voice"))
    st.last_still.pop(s, None)


def on_turn_end(j, ev) -> None:
    st, s = state(j), ev.get("session")
    st.open_tools.pop(s, None)  # a lost tool.post never leaves a watch running past its turn
    st.last_still.pop(s, None)


def on_speech(j, ev) -> None:
    state(j).quiet_since = time.monotonic()


def on_tool_pre(j, ev) -> None:
    if ev["data"].get("agent_id"):
        return  # a subagent's own call: too chatty to narrate
    st, s = state(j), ev.get("session")
    st.seq += 1
    st.open_tools.setdefault(s, {})[st.seq] = time.monotonic()
    w = st.watchers.get(s)
    if w is None or w.done():
        st.watchers[s] = j.spawn(watch(j, s))


def on_tool_post(j, ev) -> None:
    if ev["data"].get("agent_id"):
        return
    calls = state(j).open_tools.get(ev.get("session"))
    if calls:
        calls.pop(next(iter(calls)))  # the oldest open call: tool events carry no call id


async def watch(j, s) -> None:
    """While a main-agent tool call is open, say "still working" once it has run long in silence."""
    st = state(j)
    while st.open_tools.get(s):
        await asyncio.sleep(TICK_S)
        calls = st.open_tools.get(s)
        if not calls:
            break
        cfg, now = j.registry.settings("narration"), time.monotonic()
        long_s, repeat_s = float(cfg["still_working_s"]), float(cfg["repeat_s"])
        if (now - min(calls.values()) >= long_s and now - st.quiet_since >= long_s
                and not (j.speech and j.speech.busy()) and now - st.last_still.get(s, -1e9) >= repeat_s):
            st.last_still[s] = now  # counted even when dropped: a line said over the user later is no better
            say(j, s, still_line(j.address), st.voice.get(s, False))
    st.watchers.pop(s, None)


def on_dispatch(j, ev) -> None:
    st, s, d = state(j), ev.get("session"), ev["data"]
    voice = st.voice.get(s, False)
    if d.get("agent_id"):
        st.agent_voice[d["agent_id"]] = voice
        b = st.batch.get(s)
        if b is None or not b["open"]:
            b = st.batch[s] = {"open": set(), "size": 0}
        b["open"].add(d["agent_id"])
        b["size"] += 1
    group(j, "dispatch", s, int(d.get("n_in_step") or 1), False, voice)


def on_done(j, ev) -> None:
    st, s, d = state(j), ev.get("session"), ev["data"]
    voice = st.agent_voice.pop(d.get("agent_id"), st.voice.get(s, False))
    b = st.batch.get(s)
    if b is not None:
        b["open"].discard(d.get("agent_id"))
    group(j, "done", s, 1, bool(d.get("aborted")), voice)


def group(j, kind: str, s, n: int, aborted: bool, voice: bool) -> None:
    """Gather events that land together into one line, then speak it."""
    st, key = state(j), (kind, s)
    p = st.pending.get(key)
    if p is None:
        st.pending[key] = {"n": n, "aborted": aborted, "voice": voice}
        j.spawn(flush(j, kind, s))
    elif kind == "dispatch":
        p["n"], p["voice"] = max(p["n"] + 1, n), p["voice"] or voice
    else:
        p["n"], p["aborted"], p["voice"] = p["n"] + 1, p["aborted"] or aborted, p["voice"] or voice


async def flush(j, kind: str, s) -> None:
    await asyncio.sleep(GROUP_S)
    p = state(j).pending.pop((kind, s), None)
    if not p:
        return
    st = state(j)
    if kind == "dispatch":
        text = dispatch_line(p["n"], j.address)
    else:
        b = st.batch.get(s)
        if b is not None and not b["open"] and b["size"] > 1 and not p["aborted"]:
            text = all_done_line(b["size"], j.address)  # the last of a batch: said once, then forgotten
        else:
            text = done_line(p["n"], p["aborted"], j.address)
        if b is not None and not b["open"]:
            st.batch.pop(s, None)
    say(j, s, text, p["voice"])


FEATURE = Feature(
    id="narration", label="Narration", enabled_by_default=True,
    description="Speak up about work in progress: agents sent and finished, long tool calls",
    subscribes=("turn.start", "turn.end", "tool.pre", "tool.post", "agent.dispatch", "agent.done",
                "speak.request", "speech.spoken"),
    handlers={"turn.start": on_turn_start, "turn.end": on_turn_end, "tool.pre": on_tool_pre,
              "tool.post": on_tool_post, "agent.dispatch": on_dispatch, "agent.done": on_done,
              "speak.request": on_speech, "speech.spoken": on_speech},
    settings={"still_working_s": 12, "repeat_s": 30},
)
