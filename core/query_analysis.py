"""Fast, deterministic request analysis used before local retrieval.

The original user text remains authoritative.  QueryFrame is an advisory local parse: it removes explicit
exclusions from retrieval, preserves corrections and priority, and tells response policy what kind of answer the
user requested.  It has no model or network dependency and is intentionally conservative.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from functools import lru_cache

_SPACE = re.compile(r"\s+")
_TOKEN = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)
_QUOTED = re.compile(r"[\"“](.{2,80}?)[\"”]")
_PATH = re.compile(r"(?<!\w)(?:/[\w.@+~/-]+|[\w.-]+(?:/[\w.@+~-]+)+|[\w.-]+\.(?:py|md|json|toml|tsx?|jsx?|ya?ml|txt))")
_CAPITALIZED = re.compile(r"\b(?:[A-Z]{2,}|[A-Z][A-Za-z0-9_-]{2,})\b")

_SPELLING = {
    "accurecy": "accuracy", "accurcy": "accuracy", "acuracy": "accuracy",
    "embeding": "embedding", "embedings": "embeddings",
    "analaysis": "analysis", "analisys": "analysis",
    "recomend": "recommend", "recomendation": "recommendation",
    "prioroty": "priority", "priorites": "priorities",
    "perfomance": "performance", "responce": "response",
    "communicaton": "communication", "intension": "intention",
}
_ALIASES = {
    "priorities": "priority", "projects": "project", "repositories": "repository",
    "responses": "response", "replies": "reply", "embeddings": "embedding",
    "optimise": "optimize", "optimised": "optimize", "optimizing": "optimize", "optimising": "optimize",
    "implemented": "implement", "implementing": "implement", "failures": "failure", "errors": "error",
}
_STOP = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "could", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "i", "in", "is", "it", "me", "my", "of", "on", "or",
    "our", "please", "should", "that", "the", "their", "them", "there", "these", "this", "to", "was",
    "we", "were", "what", "when", "where", "which", "who", "why", "will", "with", "would", "you", "your",
    "first", "now", "today", "currently", "right", "just",
}
_QUERY_NOISE = {
    "add", "analyze", "analyse", "answer", "build", "check", "compare", "continue", "create", "explain",
    "find", "fix", "focus", "give", "implement", "improve", "inspect", "make", "optimize", "recommend",
    "review", "show", "tell", "update", "upgrade", "versus", "vs", "work",
}
_ENTITY_NOISE = {
    "actually", "add", "analyze", "analyse", "build", "check", "compare", "continue", "create", "do", "don",
    "explain", "find", "fix", "focus", "give", "hello", "how", "implement", "improve", "inspect", "review",
    "show", "tell", "update", "upgrade", "what", "when", "where", "which", "who", "why",
}

_CORRECTION = re.compile(
    r"^(?:actually|correction|i meant|instead|rather|wait[, ]+(?:no[, ]+)?i meant|no[, ]+i meant)\b[,: -]*",
    re.I,
)
_FOLLOW_UP = re.compile(
    r"^(?:and|also|then|next|continue|resume|go on|what about|how about|that|this|it|those|the same)\b", re.I,
)
_DEICTIC = re.compile(r"\b(?:it|that|this|those|them|the same|the other one)\b", re.I)
_EXCLUDE_DIRECTIVE = re.compile(
    r"(?:^|[,;]\s*|\bbut\s+)(?:do\s+not|don't|dont|not|avoid|exclude|skip|ignore)\s+"
    r"(?:(?:work|working)\s+on\s+|focus(?:ing)?\s+on\s+|optimi[sz](?:e|ing)\s+|use\s+|include\s+|"
    r"mention\s+)?(?P<value>.+?)(?=(?:[,;.]|\s+\b(?:but|instead|then|rather)\b|$))",
    re.I,
)
_WITHOUT = re.compile(r"\bwithout\s+(?P<value>.+?)(?=(?:[,;.]|\s+\b(?:but|instead|then|and)\b|$))", re.I)
_RATHER_THAN = re.compile(r"\b(?:rather\s+than|instead\s+of)\s+(?P<value>.+?)(?=(?:[,;.]|$))", re.I)
_TRAILING_EXCLUSION = re.compile(r"\b(?:for now|right now|at the moment|now|yet|today)\b\s*$", re.I)

_SOCIAL = re.compile(
    r"^(?:hi|hello|hey|good (?:morning|afternoon|evening)|thanks?|thank you|nice|great|okay|ok)[!. ]*$", re.I,
)
_LOCAL_CONTROL = re.compile(
    r"^(?:yes|no|confirm|cancel|stop|pause|resume|continue|go ahead|mute|unmute|never mind|nevermind)[!. ]*$", re.I,
)
_PRIORITY_HIGH = re.compile(r"\b(?:urgent|urgently|critical|immediately|asap|right away)\b", re.I)
_PRIORITY_STRONG = re.compile(r"\b(?:top|highest|main|most important|must|blocker|blocking)\b", re.I)
_PRIORITY_NORMAL = re.compile(r"\b(?:priority|first|deadline|focus|important)\b", re.I)
_PRIORITY_LOW = re.compile(r"\b(?:low priority|later|when possible|eventually|no rush)\b", re.I)

_INTENT_PRIORITY = re.compile(
    r"\b(?:priority|priorities|important|importance|focus|work on first|deadline|blocker|blocking|optimi[sz]e|favor|first)\b",
    re.I,
)
_INTENT_HISTORY = re.compile(
    r"\b(?:previous|earlier|last time|last decision|we discussed|we decid(?:e|ed)|did i say|conversation|remember|recall|history)\b",
    re.I,
)
_INTENT_PROFILE = re.compile(r"\b(?:prefer|preference|interest|about me|my style|communicat)\w*\b", re.I)
_INTENT_PROJECT = re.compile(
    r"\b(?:project|repository|repo|jarvis|codebase|build|implementation|bug|test|file|branch|commit)\w*\b",
    re.I,
)

_ACTION_PATTERNS = (
    ("remember", re.compile(r"\b(?:remember|save|retain|memorize|memorise)\b", re.I)),
    ("forget", re.compile(r"\b(?:forget|remove from memory)\b", re.I)),
    ("review", re.compile(r"\b(?:review|audit|inspect|check|verify)\b", re.I)),
    ("plan", re.compile(r"\b(?:plan|roadmap|steps|strategy)\b", re.I)),
    ("fix", re.compile(r"\b(?:fix|repair|debug|resolve)\b", re.I)),
    ("compare", re.compile(r"\b(?:compare|versus|vs\.?|difference between)\b", re.I)),
    ("status", re.compile(r"\b(?:status|progress|where are we|what remains|remaining)\b", re.I)),
    ("decide", re.compile(r"\b(?:decide|recommend|choose|which option)\b", re.I)),
    ("find", re.compile(r"\b(?:find|search|locate|where is|look up)\b", re.I)),
    ("explain", re.compile(r"\b(?:explain|why|how does|how do|what is)\b", re.I)),
    ("continue", re.compile(r"^(?:continue|resume|go on|next)\b", re.I)),
    ("implement", re.compile(r"\b(?:implement|build|create|add|develop|improve|upgrade|optimi[sz]e)\b", re.I)),
)


@dataclass(frozen=True, slots=True)
class QueryFrame:
    raw: str
    normalized: str
    retrieval_query: str
    intent: str
    action: str
    terms: tuple[str, ...]
    phrases: tuple[str, ...]
    entities: tuple[str, ...]
    excluded_terms: tuple[str, ...]
    excluded_phrases: tuple[str, ...]
    spelling_corrections: tuple[tuple[str, str], ...]
    correction: bool
    follow_up: bool
    priority: int
    importance: str
    output_mode: str
    ambiguous: bool
    retrieve: bool

    def compact(self) -> dict:
        """Small, JSON-safe response guidance; never repeats the full user request."""
        return {
            "intent": self.intent,
            "action": self.action,
            "targets": list(self.phrases[:4] or self.terms[:6]),
            "entities": list(self.entities[:4]),
            "excluded": list(self.excluded_phrases[:3] or self.excluded_terms[:6]),
            "correction": self.correction,
            "follow_up": self.follow_up,
            "importance": self.importance,
            "priority": self.priority,
            "output": self.output_mode,
            "ambiguous": self.ambiguous,
        }

    def as_dict(self) -> dict:
        return asdict(self)


def _dedupe(values) -> tuple:
    return tuple(dict.fromkeys(value for value in values if value))


def _correct(text: str) -> tuple[str, tuple[tuple[str, str], ...]]:
    corrections = []

    def replace(match: re.Match) -> str:
        word = match.group(0)
        corrected = _SPELLING.get(word, word)
        if corrected != word:
            corrections.append((word, corrected))
        return corrected

    return _TOKEN.sub(replace, text), tuple(corrections)


def _tokens(text: str, *, content_only: bool = False) -> list[str]:
    values = []
    for raw in _TOKEN.findall(text.casefold()):
        token = _ALIASES.get(raw, raw)
        if content_only and (len(token) < 2 or token in _STOP or token in _QUERY_NOISE):
            continue
        values.append(token)
    return values


def _clean_exclusion(value: str) -> str:
    value = _TRAILING_EXCLUSION.sub("", value).strip(" ,;:.-")
    return _SPACE.sub(" ", value)


def _remove_exclusions(text: str) -> tuple[str, tuple[str, ...]]:
    excluded = []
    spans = []
    for pattern in (_RATHER_THAN, _WITHOUT, _EXCLUDE_DIRECTIVE):
        for match in pattern.finditer(text):
            value = _clean_exclusion(match.group("value"))
            if value:
                excluded.append(value)
                spans.append(match.span())
    if not spans:
        return text, ()
    # Replace from right to left so indexes stay valid. Overlapping matches are harmless spaces.
    positive = text
    for start, end in sorted(spans, reverse=True):
        positive = positive[:start] + " " + positive[end:]
    return _SPACE.sub(" ", positive).strip(" ,;:.-"), _dedupe(excluded)


def _action(text: str) -> str:
    if (re.match(r"^(?:please\s+)?(?:implement|build|create|add|develop|improve|upgrade|optimi[sz]e)\b", text, re.I)
            and not re.search(r"\b(?:plan|roadmap|steps|strategy)\b", text, re.I)):
        return "implement"
    for action, pattern in _ACTION_PATTERNS:
        if pattern.search(text):
            return action
    return "answer"


def _intent(text: str) -> str:
    if _INTENT_PRIORITY.search(text):
        return "priority"
    if _INTENT_PROFILE.search(text):
        return "profile"
    if _INTENT_HISTORY.search(text):
        return "history"
    if _INTENT_PROJECT.search(text) or _PATH.search(text):
        return "project"
    return "general"


def _output_mode(action: str, text: str) -> str:
    if action in {"implement", "fix"}:
        return "implementation"
    if action == "plan":
        return "plan"
    if action == "status":
        return "status"
    if action == "compare":
        return "comparison"
    if action == "explain":
        return "explanation"
    if action in {"remember", "forget"}:
        return "confirmation"
    if re.search(r"\b(?:brief|short|concise|one line)\b", text, re.I):
        return "concise"
    if re.search(r"\b(?:detailed|deep|thorough|step by step)\b", text, re.I):
        return "detailed"
    return "direct"


_WORK_ACTIONS =frozenset({"plan", "status", "continue", "implement", "fix", "review", "find"})


def needs_context(frame: QueryFrame) -> bool:
    """True for project, memory, recall or work turns. Chit-chat, acknowledgements and short controls are False."""
    if not frame.retrieve:
        return False
    return bool(
        frame.intent != "general" or frame.action in _WORK_ACTIONS or frame.ambiguous or frame.correction
        or frame.follow_up or frame.excluded_terms
    )


def needs_situation(frame: QueryFrame) -> bool:
    """The workspace note only helps when the turn is about the project or refers to the current work."""
    if not (needs_context(frame) or frame.ambiguous):
        return False
    return frame.intent == "project" or frame.ambiguous or frame.action in _WORK_ACTIONS


@lru_cache(maxsize=512)
def analyze_query(raw: str) -> QueryFrame:
    raw = str(raw or "")[:1200]
    normalized = unicodedata.normalize("NFKC", raw).replace("’", "'").casefold()
    normalized = _SPACE.sub(" ", normalized).strip()
    normalized, spelling = _correct(normalized)
    correction_match = _CORRECTION.match(normalized)
    correction = bool(correction_match)
    if correction_match:
        normalized = normalized[correction_match.end():].strip()

    positive, excluded_phrases = _remove_exclusions(normalized)
    excluded_terms = _dedupe(_tokens(" ".join(excluded_phrases), content_only=True))
    positive_tokens = _tokens(positive, content_only=True)
    terms = _dedupe(positive_tokens)

    quoted = [value.casefold().strip() for value in _QUOTED.findall(raw)]
    phrases = list(quoted)
    # High-value adjacent terms are useful for exact phrase boosts without flooding the frame with n-grams.
    for width in (3, 2):
        for index in range(max(0, len(positive_tokens) - width + 1)):
            phrase = " ".join(positive_tokens[index:index + width])
            if phrase not in phrases:
                phrases.append(phrase)
            if len(phrases) >= 8:
                break
        if len(phrases) >= 8:
            break

    entities = list(_PATH.findall(raw)) + quoted + [
        value for value in _CAPITALIZED.findall(raw) if value.casefold() not in _ENTITY_NOISE
    ]
    if "jarvis" in normalized and not any(value.casefold() == "jarvis" for value in entities):
        entities.append("Jarvis")

    action = _action(positive or normalized)
    intent = _intent(positive or normalized)
    follow_up = bool(_FOLLOW_UP.search(normalized))
    if action == "continue":
        follow_up = True

    if _PRIORITY_LOW.search(normalized):
        priority = 30
    elif _PRIORITY_HIGH.search(normalized):
        priority = 100
    elif _PRIORITY_STRONG.search(normalized):
        priority = 95
    elif _PRIORITY_NORMAL.search(normalized):
        priority = 85
    else:
        priority = 50
    importance = "critical" if priority >= 100 else "high" if priority >= 80 else "low" if priority <= 30 else "normal"

    social = bool(_SOCIAL.fullmatch(normalized))
    local_control = bool(_LOCAL_CONTROL.fullmatch(normalized))
    memory_question = action in {"remember", "forget"} and (
        normalized.endswith("?") or bool(re.match(r"^(?:what|which|who|where|when|why|how|do|did|can)\b", normalized))
    )
    retrieve = not social and not local_control and action != "continue" and (
        action not in {"remember", "forget"} or memory_question
    )
    if not terms and intent != "priority":
        retrieve = False
    ambiguous = bool(_DEICTIC.search(normalized) and action not in {"continue"}) or (
        action in {"implement", "fix", "review", "find"} and not terms and not entities
    )

    retrieval_query = positive or normalized
    if terms:
        # Corrected, exclusion-free words improve both FTS and MiniLM while keeping meaningful order.
        retrieval_query = " ".join(terms)

    return QueryFrame(
        raw=raw, normalized=normalized, retrieval_query=retrieval_query, intent=intent, action=action,
        terms=terms, phrases=_dedupe(phrases), entities=_dedupe(entities),
        excluded_terms=excluded_terms, excluded_phrases=excluded_phrases, spelling_corrections=spelling,
        correction=correction, follow_up=follow_up, priority=priority, importance=importance,
        output_mode=_output_mode(action, normalized), ambiguous=ambiguous, retrieve=retrieve,
    )

