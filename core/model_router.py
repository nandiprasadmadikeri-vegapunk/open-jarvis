"""Model router: label a request simple / normal / hard and map the label to a Claude model.

Local only. A small multinomial logistic regression (numpy, no sklearn) over the all-MiniLM-L6-v2 embedding from
core/embed.py plus cheap features (length, action verbs, tool words, multi-step markers). It is trained at first
use on the hand-labelled seed set in tests/fixtures/model_router_labels.jsonl. When the embedding model is missing
the classifier runs on the cheap features alone.

Safety floor: a request that touches code edits, deploys, git or guard-relevant actions never routes below Sonnet,
whatever the classifier says.

How the choice takes effect (Claude Code has no per-prompt model setting for the main turn): the mod's
`agent.spawn` hook sets the `model` of subagents started during a routed voice turn (the delegation feature
already sends every task to subagents). The main turn itself stays on the session model. See docs/ARCHITECTURE.md.
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Callable

import numpy as np

LABELS = ("simple", "normal", "hard")
RANK = {"simple": 0, "normal": 1, "hard": 2}
SEED = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "model_router_labels.jsonl"
DEFAULT_MODELS = {"simple": "claude-haiku-5-5", "normal": "claude-sonnet-5-5", "hard": "claude-opus-5-5"}

_W = r"\b(?:{})\b"
_ACTION = re.compile(_W.format("build|write|implement|create|make|fix|debug|refactor|design|plan|migrate|deploy|"
                               "investigate|audit|review|analy[sz]e|optimi[sz]e|rewrite|trace|diagnose|research|"
                               "prepare|compare|benchmark|propose|patch"), re.I)
_TOOL = re.compile(_W.format("file|files|code|codebase|module|test|tests|suite|repo|git|commit|branch|pr|pull request|"
                             "lambda|aws|prod|staging|database|db|api|service|services|daemon|config|deploy|"
                             "dashboard|website|script|pipeline"), re.I)
_MULTI = re.compile(r"\b(?:and then|all at once|across|end to end|root cause|step by step|with (?:a|tests)|"
                    r"whole|several|three|multiple)\b", re.I)
_QUICK = re.compile(r"^\s*(?:what(?:'s| is)|when|who|how are|set|remind|stop|mute|say|thanks|good (?:morning|night)|"
                    r"open|cancel|spell|convert)\b", re.I)

# The floor. Words chosen to over-match: a false hit costs a Sonnet call, a miss could put Haiku on a risky edit.
_FLOOR = re.compile(
    r"\b(?:edit|edits|fix|patch|refactor|rewrite|implement|change the code|code change|write (?:the |some )?code|"
    r"deploy\w*|release|rollback|roll back|ship|git|commit\w*|push|pull request|pr|merge|rebase|branch|checkout|"
    r"stash|cherry.?pick|delete|remove|rm|drop|truncate|wipe|kill|restart|shutdown|reboot|install|uninstall|"
    r"chmod|chown|sudo|reset|force|send (?:an? )?(?:email|mail|message)|pay|payment|transfer|aws|terraform|"
    r"kubectl|prod|production|migrate|migration|sql|database|guard)\b", re.I)


def needs_floor(text: str) -> bool:
    """True when the request involves code edits, deploys, git or a guard-relevant action."""
    return bool(_FLOOR.search(text or ""))


def first_paragraph(prompt: str) -> str:
    """A voice prompt is '<mic> transcript' then quoted context paragraphs; only the transcript is classified."""
    head = (prompt or "").strip().split("\n\n", 1)[0]
    return head.lstrip("\U0001F399️ ").strip()


def cheap_features(text: str) -> np.ndarray:
    t = text or ""
    words = len(t.split())
    return np.array([
        np.log1p(words), np.log1p(len(t)) / 3.0,
        len(_ACTION.findall(t)), len(_TOOL.findall(t)), len(_MULTI.findall(t)),
        float(bool(_QUICK.search(t))), t.count(",") + t.count(":"), float(needs_floor(t)),
    ], dtype=np.float32)


EmbedFn = Callable[[list[str]], np.ndarray]


def default_embed() -> EmbedFn | None:
    """core/embed.py's MiniLM, or None when the model is not on disk (cheap features only)."""
    try:
        from core import embed
        ok, _ = embed.available()
        if not ok:
            return None
        e = embed.get_embedder()
        return lambda texts: np.asarray(e.embed(texts), dtype=np.float32)
    except Exception:  # noqa: BLE001
        return None


N_CHEAP = 8  # length of cheap_features(); the first N_CHEAP columns of a raw vector are standardised


class Classifier:
    """Multinomial logistic regression, L2, full-batch gradient descent. Small and deterministic.

    A raw vector is [cheap features | embedding * 4]; fitting standardises the cheap part and appends a bias.
    Router learning (core/router_learn.py) stores raw vectors of real turns and refits with sample weights."""

    def __init__(self, embed: EmbedFn | None = None, *, l2: float = 1e-2, steps: int = 600, lr: float = 0.5):
        self.embed, self.l2, self.steps, self.lr = embed, l2, steps, lr
        self.W: np.ndarray | None = None
        self.mu = self.sd = None

    def raw(self, texts: list[str]) -> np.ndarray:
        parts = [np.stack([cheap_features(t) for t in texts])]
        if self.embed is not None:
            parts.append(np.asarray(self.embed(texts), dtype=np.float32) * 4.0)  # unit vectors, scaled to compete
        return np.concatenate(parts, axis=1).astype(np.float32)

    def _norm(self, R: np.ndarray) -> np.ndarray:
        R = np.array(R, dtype=np.float32, copy=True)
        if self.mu is None:
            self.mu, self.sd = R[:, :N_CHEAP].mean(0), R[:, :N_CHEAP].std(0) + 1e-6
        R[:, :N_CHEAP] = (R[:, :N_CHEAP] - self.mu) / self.sd
        return np.concatenate([R, np.ones((len(R), 1), dtype=np.float32)], axis=1)

    def _x(self, texts: list[str]) -> np.ndarray:
        return self._norm(self.raw(texts))

    def fit(self, texts: list[str], labels: list[str]) -> "Classifier":
        return self.fit_raw(self.raw(texts), [RANK[y] for y in labels])

    def fit_raw(self, R: np.ndarray, y: list[int], weights=None) -> "Classifier":
        """Weighted fit on raw vectors. `weights` scale each example's share of the loss (default 1)."""
        self.mu = self.sd = None
        X = self._norm(R)
        Y = np.eye(len(LABELS), dtype=np.float32)[list(y)]
        w = np.ones(len(X), dtype=np.float32) if weights is None else np.asarray(weights, dtype=np.float32)
        w = (w / w.sum())[:, None]
        W = np.zeros((X.shape[1], len(LABELS)), dtype=np.float32)
        for _ in range(self.steps):
            P = _softmax(X @ W)
            W -= self.lr * (X.T @ ((P - Y) * w) + self.l2 * W)
        self.W = W
        return self

    def proba_raw(self, r: np.ndarray) -> dict[str, float]:
        if self.W is None:
            raise RuntimeError("classifier not trained")
        p = _softmax(self._norm(np.asarray(r, dtype=np.float32)[None, :]) @ self.W)[0]
        return {lab: float(p[i]) for i, lab in enumerate(LABELS)}

    def proba(self, text: str) -> dict[str, float]:
        return self.proba_raw(self.raw([text])[0])

    def predict(self, text: str) -> str:
        p = self.proba(text)
        return max(p, key=p.get)

    def dim(self) -> int | None:
        return None if self.W is None else self.W.shape[0] - 1

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, W=self.W, mu=self.mu, sd=self.sd)
        tmp.replace(path)

    def load(self, path: Path) -> "Classifier":
        with np.load(Path(path)) as z:
            self.W, self.mu, self.sd = z["W"], z["mu"], z["sd"]
        return self


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def load_seed(path: Path = SEED) -> tuple[list[str], list[str]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r["text"] for r in rows], [r["label"] for r in rows]


_shared: Classifier | None = None
_lock = threading.Lock()


def learned_path() -> Path:
    from core import jarvisd
    return jarvisd.HOME / "router_model.npz"


def shared() -> Classifier:
    """Trained once per process, on first use (never at daemon start). A model retrained from real turns
    (core/router_learn.py, ~/.jarvis/router_model.npz) is preferred when its width matches the embedder."""
    global _shared
    with _lock:
        if _shared is None:
            c = Classifier(default_embed())
            try:
                p = learned_path()
                if p.exists():
                    c.load(p)
                    if c.dim() != c.raw(["x"]).shape[1]:  # embedder appeared or vanished since the retrain
                        c = Classifier(c.embed)
            except Exception:  # noqa: BLE001  a bad file falls back to the seed model
                c = Classifier(c.embed)
            _shared = c if c.W is not None else c.fit(*load_seed())
        return _shared


def reset_shared(clf: Classifier | None = None) -> None:
    """Swap in a freshly retrained classifier (or None so the next route() reloads)."""
    global _shared
    with _lock:
        _shared = clf


def route(text: str, settings: dict | None = None, clf: Classifier | None = None, *, keep_x: bool = False) -> dict:
    """{label, raw_label, model, floor, confidence}. `raw_label` is the classifier's; `label` is after the floor.

    The floor is applied here, after whichever classifier (seed or learned), so learning cannot remove it.
    keep_x adds "x": the raw feature vector (numbers, no text) that router learning stores for retraining."""
    s = settings or {}
    models = {**DEFAULT_MODELS, **(s.get("models") or {})}
    t = first_paragraph(text)
    c = clf or shared()
    r = c.raw([t])[0]
    p = c.proba_raw(r)
    raw = max(p, key=p.get)
    floor = needs_floor(t)
    label = "normal" if floor and RANK[raw] < RANK["normal"] else raw
    d = {"label": label, "raw_label": raw, "model": models[label], "floor": floor, "confidence": round(p[raw], 3)}
    if keep_x:
        d["x"] = r
    return d
