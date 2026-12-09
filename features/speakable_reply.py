"""Speak the explicitly marked part of a completed turn."""
import re

from core.jarvisd import Feature
from core.speech import SentenceSplitter, normalize_for_speech

CONTRACT = (
    'In your final answer, put **Spoken answer** on its own line, a blank line, '
    'then one short plain paragraph of one to three sentences on a single line. Put this block first, so speech '
    'starts early, or after any written detail at the end. If it covers everything, it can '
    'be the whole reply. Lead with what matters to the latest '
    'request. State the verified result, the main consequence or next step, and any uncertainty that changes '
    'it. Wait for tool results before claiming success. Keep paths, code, and citations in the written detail. '
    'When a wrong assumption would change the result, ask one specific question. Use '
    '**Spoken yes/no question** as the label if you need an explicit yes or no. '
    'Use the conversation to resolve short follow-ups and prioritize the latest correction. If a previous '
    'action was interrupted, check what happened before repeating it.'
)
RULE = "Jarvis will read the marked spoken answer aloud. " + CONTRACT
SYSTEM = "Messages beginning with 🎙 are voice transcripts. For those messages: " + RULE

_BLOCK = re.compile(r'(?m)^\*\*Spoken (?P<kind>answer|yes/no question)\*\*[ \t]*\n\s*(?P<speech>[^\n<>]{1,600})\Z')  # blank line optional: replies often omit it
_LEAD = re.compile(r'\A\*\*Spoken (?P<kind>answer|yes/no question)\*\*[ \t]*\n\s*(?P<speech>[^\n<>]{1,600})(?:\n[ \t]*\n|\Z)')  # block first: blank line must follow the spoken paragraph
_FENCES = re.compile(r'(?m)^ {0,3}(`{3,}|~{3,})')
_GENERIC = re.compile(r"(?i)(?:done|completed|all done|on it|working on it)(?:,\s*[\w' -]+)?[.!]?\Z")


def completed_speech(answer: str) -> tuple[str, bool]:
    """Read one spoken block at the end, or at the start so speech can begin early. Malformed blocks are silent."""
    if not isinstance(answer, str):
        return "", False
    answer = answer.rstrip()
    match = _BLOCK.search(answer) or _LEAD.match(answer)
    if not match:
        return "", False
    prefix = answer[:match.start()]
    fence = ""
    for opening in _FENCES.findall(prefix):
        if not fence:
            fence = opening
        elif opening[0] == fence[0] and len(opening) >= len(fence):
            fence = ""
    if fence:
        return "", False
    text = normalize_for_speech(match["speech"])
    if not text or _GENERIC.fullmatch(text):
        return "", False
    return text, match["kind"] == "yes/no question" and text.endswith("?")


def say_completed(j, ev) -> None:
    d, session, turn = ev["data"], ev.get("session"), ev.get("turn")
    if (d.get("aborted") or d.get("superseded") or d.get("reason", "answer") != "answer"
            or j.muted or not j.registry.enabled("voice_out")):
        j.settle()
        return
    speech, question = completed_speech(d.get("answer", ""))
    if not speech:
        if d.get("answer"):
            j.emit("ui.toast", {"text": "See the written reply for the answer."}, session=session)
        j.settle()
        return
    j.emit("speak.request", {"text": speech, "priority": "reply", "completed_reply": True,
                             "voice": bool(d.get("voice")), "question": question,
                             "timing": d.get("timing")}, session=session, turn=turn)


MARK = "**Spoken answer**"
_MARK_LINE = re.compile(r"\*\*Spoken answer\*\*[ \t]*\n[ \t\n]*(?=\S)")


class SpokenStream:
    """Finds a lead **Spoken answer** block in a reply as it streams and yields its sentences as they complete.
    Only the lead form streams (a block at the end, or a yes/no question, is left to the completed-turn path).
    One paragraph: the first newline after it ends the block."""

    def __init__(self):
        self.key, self.buf, self.state = None, "", "head"  # head -> speak -> done | skip
        self.splitter = SentenceSplitter()
        self.held: list[str] = []  # a generic first sentence ("Done, sir.") waits to see if more follows
        self.out = 0

    def feed(self, text: str, key=None) -> list[str]:
        if self.state == "done":
            return []
        if key != self.key:
            if self.state == "speak":  # a new block began: the spoken paragraph is over
                return self.finish()
            self.key, self.buf, self.state = key, "", "head"
        if self.state == "skip":
            return []
        if self.state == "head":
            self.buf += text
            b = self.buf.lstrip()
            if not (MARK.startswith(b) or b.startswith(MARK)):
                self.state = "skip"
                return []
            m = _MARK_LINE.match(b)
            if m is None:
                if len(b) > len(MARK) and b[len(MARK):].strip(" \t\n"):
                    self.state = "skip"  # text after the label on its own line: not the block
                return []
            self.state, text = "speak", b[m.end():]
        line, newline, _ = text.partition("\n")
        sentences = self.splitter.feed(line)
        if newline:
            return self._release(sentences) + self.finish()
        return self._release(sentences)

    def finish(self) -> list[str]:
        if self.state != "speak":
            self.state = "done" if self.state == "speak" else self.state
            return []
        self.state = "done"
        rest = self._release(self.splitter.flush(), final=True)
        self.held = []
        return rest

    def _release(self, sentences: list[str], final: bool = False) -> list[str]:
        out = []
        for s in sentences:
            if self.out == 0 and not self.held and _GENERIC.fullmatch(normalize_for_speech(s)):
                self.held.append(s)
                continue
            out.extend(self.held)
            self.held = []
            out.append(s)
        if final and self.held and self.out + len(out) > 0:
            out.extend(self.held)
        self.out += len(out)
        return [s for s in out if "<" not in s and ">" not in s]


def _streams(j) -> dict:
    return j.__dict__.setdefault("_spoken_streams", {})


def on_reply_delta(j, ev) -> None:
    """A voice turn's reply text as it streams: speak the lead block's sentences as each one completes."""
    d, session, turn = ev["data"], ev.get("session") or "-", ev.get("turn")
    current = j.turns.get(session)
    if (not current or current["id"] != turn or not current.get("voice") or current.get("interrupted")
            or j.muted or not j.registry.enabled("voice_out")):
        return
    streams = _streams(j)
    if turn not in streams:
        streams.clear()  # one live turn at a time; older entries are finished
        streams[turn] = {"parser": SpokenStream(), "feed": None, "chars": 0}
    st = streams[turn]
    sentences = st["parser"].feed(str(d.get("text", "")), (d.get("step"), d.get("block")))
    _speak_sentences(j, st, sentences, ev, current)
    if st["parser"].state == "done" and st["feed"] is not None:
        st["feed"].close()


def _speak_sentences(j, st, sentences, ev, current) -> None:
    for s in sentences:
        text = normalize_for_speech(s)
        if not text:
            continue
        if st["feed"] is None:
            st["feed"] = j.speech.stream("reply", {
                "completed_reply": True, "voice": True, "question": False, "streamed": True,
                "timing": current.get("timing"), "session": ev.get("session"), "turn": ev.get("turn")})
        if st["feed"].put(text):
            st["chars"] += len(text)  # the usage ledger counts it when jarvisd's synth really speaks it


def streamed_turn(j, ev) -> bool:
    """At turn.end: finish a streamed lead block. True if it was (or is being) spoken, so the completed path skips."""
    st = _streams(j).pop(ev.get("turn"), None)
    if st is None:
        return False
    d = ev["data"]
    if d.get("aborted") or d.get("superseded") or d.get("reason", "answer") != "answer":
        if st["feed"] is not None:
            st["feed"].kill()
        return st["feed"] is not None
    _speak_sentences(j, st, st["parser"].finish(), ev, {"timing": d.get("timing")})
    if st["feed"] is not None:
        st["feed"].close()
        return True
    return False


def on_turn_end(j, ev) -> None:
    if ev["data"].get("voice"):
        if streamed_turn(j, ev):
            return
        say_completed(j, ev)


FEATURE = Feature(
    id="speakable_reply", label="Speak replies", description="Speak the answer after a voice turn completes",
    subscribes=("turn.end", "reply.delta"), handlers={"turn.end": on_turn_end, "reply.delta": on_reply_delta},
    instructions=SYSTEM, voice_context=RULE,
)
