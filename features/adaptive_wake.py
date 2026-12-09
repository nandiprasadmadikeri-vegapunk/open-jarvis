"""Adaptive wake threshold: the wake-word bar moves with the room, inside hard bounds around the configured one.

Per 80 ms frame it tracks
  * the ambient noise floor: 20th percentile of mic RMS over the last ~10 s of frames that did not score as a wake;
  * the background score distribution: mean and spread of the last ~20 s of non-wake openWakeWord scores, so a
    score can be read as a z-score ("how far above what this room normally produces");
  * optionally the speaker-ID score of the owner's voice profile (core/speaker.py), when the caller has one.

The effective threshold is the configured one, raised in noise (up to `max_up`), raised a little for a voice that
is clearly not the owner's, lowered for a confidently recognised owner (down to `max_down`), and always clamped to
[threshold - max_down, threshold + max_up]. In noise a score must also stand out from the background (z >= z_min).
In a quiet room with no speaker score the effective threshold equals the configured one, so the adaptive rule never
misses a wake the fixed one would catch there.

Modes (`wake_word.adaptive`, also `always_listen.adaptive`): "off"; "shadow" (default) logs what the adaptive rule
would have done as `wake_adaptive` trace signals and changes nothing; "on" uses it. `report()` replays those signals
against the wake outcomes the tracer already resolves (wake_accept / wake_false_accept) with the tuner's wake costs.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

MODES = ("off", "shadow", "on")
NON_WAKE = 0.1  # frames scoring below this feed the noise floor and the background distribution
QUIET_RMS = 0.005  # at or below this floor the room counts as quiet: no noise raise at all
LOUD_RMS = 0.05  # at or above this floor the full `max_up` raise applies (log scale in between)
SPEAKER_T = 0.5  # speaker-ID score of a confident owner match (cosine, core/speaker.py scale)
SPEAKER_BAND = 0.2  # owner bonus grows from SPEAKER_T to SPEAKER_T + this
STD_FLOOR = 0.01
HARD_MIN, HARD_MAX = 0.05, 0.99


@dataclass
class Decision:
    score: float
    base: float  # the configured threshold
    effective: float
    z: float
    floor: float
    noise: float  # 0 quiet .. 1 loud
    speaker: float | None
    base_accept: bool
    adaptive_accept: bool

    def meta(self) -> dict:
        d = asdict(self)
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


class AdaptiveThreshold:
    def __init__(self, threshold: float, *, max_up: float = 0.15, max_down: float = 0.1, z_min: float = 4.0,
                 floor_frames: int = 125, score_frames: int = 250, min_frames: int = 25):
        self.base = float(threshold)
        self.max_up, self.max_down, self.z_min = float(max_up), float(max_down), float(z_min)
        self.levels: deque = deque(maxlen=floor_frames)
        self.scores: deque = deque(maxlen=score_frames)
        self.min_frames = min_frames

    @classmethod
    def from_settings(cls, threshold: float, s: dict) -> "AdaptiveThreshold":
        return cls(threshold, max_up=float(s.get("adaptive_max_up", 0.15)),
                   max_down=float(s.get("adaptive_max_down", 0.1)), z_min=float(s.get("adaptive_z_min", 4.0)))

    @property
    def bounds(self) -> tuple[float, float]:
        return max(HARD_MIN, self.base - self.max_down), min(HARD_MAX, self.base + self.max_up)

    def floor(self) -> float:
        return float(np.percentile(self.levels, 20)) if len(self.levels) >= self.min_frames else 0.0

    def noise(self) -> float:
        f = self.floor()
        if f <= QUIET_RMS:
            return 0.0
        return min(1.0, math.log10(f / QUIET_RMS) / math.log10(LOUD_RMS / QUIET_RMS))

    def zscore(self, score: float) -> float:
        if len(self.scores) < self.min_frames:
            return float("inf")  # no background yet: nothing to compare with, so z never blocks
        a = np.asarray(self.scores, dtype=np.float64)
        return float((score - a.mean()) / max(STD_FLOOR, a.std()))

    def effective(self, speaker: float | None = None) -> float:
        t = self.base + self.noise() * self.max_up
        if speaker is not None:
            if speaker >= SPEAKER_T:
                t -= self.max_down * min(1.0, (speaker - SPEAKER_T) / SPEAKER_BAND)
            elif speaker < SPEAKER_T - 0.1:
                t += self.max_up * 0.5  # a voice that is clearly someone else's
        lo, hi = self.bounds
        return min(hi, max(lo, t))

    def observe(self, score: float, level: float, speaker: float | None = None) -> Decision:
        """Decide on this frame, then (for a non-wake frame) add it to the running statistics."""
        score, noise = float(score), self.noise()
        eff, z = self.effective(speaker), self.zscore(score)
        ok = score >= eff and (noise < 0.5 or z >= self.z_min)
        d = Decision(score, self.base, eff, z if math.isfinite(z) else 99.0, self.floor(), noise, speaker,
                     score >= self.base, ok)
        if score < NON_WAKE:
            self.levels.append(float(level))
            self.scores.append(score)
        return d


def mode_of(s: dict) -> str:
    m = str(s.get("adaptive", "shadow")).lower()
    return m if m in MODES else "shadow"


class ShadowLog:
    """At most one trace line per utterance: the strongest frame where either rule would accept."""

    def __init__(self, gap_frames: int = 12):
        self.best: Decision | None = None
        self.idle, self.gap = 0, gap_frames

    def push(self, d: Decision) -> Decision | None:
        if d.base_accept or d.adaptive_accept:
            if self.best is None or d.score > self.best.score:
                self.best = d
            self.idle = 0
            return None
        if self.best is None:
            return None
        self.idle += 1
        if self.idle < self.gap:
            return None
        out, self.best, self.idle = self.best, None, 0
        return out

    def flush(self) -> Decision | None:
        out, self.best, self.idle = self.best, None, 0
        return out


def note(j, d: Decision, source: str, mode: str) -> None:
    from core import traces
    traces.note(j, "wake_adaptive", score=d.score, source=source, meta={**d.meta(), "mode": mode})


# ---- evaluation (for `jarvis wake adaptive`, and the tuner's cost weights) ---------------------------------
def report(signals: list[dict], match_s: float = 2.0) -> dict:
    """Replay `wake_adaptive` signals against resolved wake outcomes. Cost = FA kept 1 + true accept lost 2,
    the weights of core/tuner.wake_cost. Rows without a resolved outcome (the base rule did not fire) are
    counted as `adaptive_only` and left out of the cost (nothing tells whether they were real)."""
    outcomes = [s for s in signals if s["kind"] in ("wake_accept", "wake_false_accept")]
    rows = {"base": 0.0, "adaptive": 0.0, "n": 0, "ta": 0, "fa": 0, "fa_avoided": 0, "ta_lost": 0,
            "adaptive_only": 0}
    for s in (s for s in signals if s["kind"] == "wake_adaptive"):
        m = s.get("meta") or {}
        hit = [o for o in outcomes if o["source"] == s["source"] and abs(o["ts"] - s["ts"]) <= match_s]
        if not hit:
            rows["adaptive_only"] += int(bool(m.get("adaptive_accept")) and not m.get("base_accept"))
            continue
        label = "ta" if hit[0]["kind"] == "wake_accept" else "fa"
        rows["n"] += 1
        rows[label] += 1
        base, ada = bool(m.get("base_accept")), bool(m.get("adaptive_accept"))
        if label == "fa":
            rows["base"] += base
            rows["adaptive"] += ada
            rows["fa_avoided"] += base and not ada
        else:
            rows["base"] += 2.0 * (not base)
            rows["adaptive"] += 2.0 * (not ada)
            rows["ta_lost"] += base and not ada
    rows["verdict"] = ("insufficient data" if rows["n"] < 10 else
                       "adaptive better" if rows["adaptive"] < rows["base"] else "no gain")
    return rows
