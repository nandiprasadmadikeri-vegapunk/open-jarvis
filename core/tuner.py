"""Data-driven optimisers behind `jarvis improve` (Phase 3). numpy only; nothing here writes a file.

Thresholds: a bounded grid per tunable, a weighted cost per replayed trace row, and Thompson sampling with a
Bayesian-bootstrap posterior (Dirichlet(1,...,1) weights over the fit rows). Every posterior draw re-weights the
same rows for every grid point, so the draw's winner is the arg-min of a sampled cost; the grid point that wins
most draws is the candidate. It is then scored on the held-out newest 20% and proposed only if it beats the
current setting there by a margin and the evidence passes minimum counts; otherwise the result says
"insufficient data" (or "no held-out gain").

Persona ("GEPA-lite"): deterministic template edits for config/persona_learned.md, scored against the recorded
bad turns with a transparent coverage heuristic, Pareto set on (fix-rate up, length down). An LLM-assisted
rewrite exists only behind `self_improvement.settings.persona_llm_rewrite` (default false).
"""
from __future__ import annotations

import itertools
import shutil
import subprocess

import numpy as np

SEED = 20261209
DRAWS = 400
MIN_ROWS = 30  # fit + held-out rows a threshold needs before it is tuned at all
MIN_HELD = 6  # held-out rows needed to judge a change
REL_MARGIN = 0.10  # held-out cost must drop by at least this share of the current cost ...
ABS_MARGIN = 1.0  # ... and by at least this much
LAT_W = 0.1  # cost of one second of added end-of-turn wait, per pause row (a cut-off costs 1)
OTHER_VOICE_W = 2.0  # letting someone else's voice in counts double (as in the original analyzer)
HELD_OUT = 0.2


def split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    rows = sorted(rows, key=lambda r: r["ts"])
    if len(rows) < 10:
        return rows, []
    cut = int(len(rows) * (1 - HELD_OUT))
    return rows[:cut], rows[cut:]


def grid(lo: float, hi: float, step: float, cur: float) -> list[float]:
    n = int(round((hi - lo) / step))
    pts = {round(lo + i * step, 3) for i in range(n + 1)} | {round(float(cur), 3)}
    return sorted(pts)


def thompson(matrix: np.ndarray, cands: list[float], cur: float, draws: int = DRAWS, seed: int = SEED):
    """matrix[i, k] = cost of fit row i under candidate k. Returns (best candidate, posterior win share)."""
    order = sorted(range(len(cands)), key=lambda k: (abs(cands[k] - cur), cands[k]))  # ties go nearest current
    m = matrix[:, order]
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(m.shape[0]), size=draws) * m.shape[0]
    wins = np.bincount(np.argmin(w @ m, axis=1), minlength=len(order))
    k = int(np.argmax(wins))  # first max = nearest the current value
    return cands[order[k]], round(float(wins[k]) / draws, 3)


def optimise(rows: list[dict], row_cost, cands: list[float], cur: float, *, errors_min: int, err_fn=None) -> dict:
    """Generic: row_cost(rows, c) -> per-row cost array (fit-dependent costs get the fit rows via closure)."""
    train, held = split(rows)
    n_err = sum(err_fn(r) for r in rows) if err_fn else len(rows)
    base = {"rows": len(rows), "fit_rows": len(train), "held_out_rows": len(held), "errors": n_err, "current": cur}
    if len(rows) < MIN_ROWS or len(held) < MIN_HELD or n_err < errors_min:
        return {**base, "status": "insufficient data",
                "why": f"need >= {MIN_ROWS} rows, >= {MIN_HELD} held out and >= {errors_min} errors"}
    cur = round(float(cur), 3)
    cands = sorted(set(cands) | {cur})
    mat = np.stack([np.asarray(row_cost(train, train, c), float) for c in cands], axis=1)
    best, share = thompson(mat, cands, cur)
    held_cur = float(np.sum(row_cost(train, held, cur)))
    held_new = float(np.sum(row_cost(train, held, best)))
    out = {**base, "best": best, "posterior_win_share": share,
           "fit_cost_current": round(float(mat[:, cands.index(round(cur, 3))].sum()), 3),
           "fit_cost_new": round(float(mat[:, cands.index(best)].sum()), 3),
           "held_out_cost_current": round(held_cur, 3), "held_out_cost_new": round(held_new, 3)}
    if best == round(cur, 3) or held_cur - held_new < max(ABS_MARGIN, REL_MARGIN * held_cur):
        return {**out, "status": "no held-out gain"}
    return {**out, "status": "propose"}


# ---- per-tunable cost models --------------------------------------------------------------------------
def wake_cost(_fit, rows, c):
    """false accept kept: 1; true accept lost: 2; retried near miss still missed: 1 (the original weights)."""
    return np.array([(r["label"] == "fa" and r["value"] >= c) * 1.0 + (r["label"] == "ta" and r["value"] < c) * 2.0
                     + (r["label"] == "fr" and r["value"] < c) * 1.0 for r in rows])


def speaker_cost(_fit, rows, c):
    """another voice let in: 2; owner rejected (retried or accepted owner below the new margin): 1."""
    return np.array([(r["label"] == "other" and r["value"] >= c) * OTHER_VOICE_W
                     + (r["label"] in ("fr", "owner") and r["value"] < c) * 1.0 for r in rows])


def learned_wait(fit_pauses, pct: float, mult: float, floor: float, cap: float = 3.0, min_pauses: int = 10,
                 default: float = 1.6) -> float:
    """Mirror of core/vad.py PauseLearner.incomplete_s."""
    if len(fit_pauses) < min_pauses:
        return min(cap, max(floor, default))
    return min(cap, max(floor, float(np.percentile(fit_pauses, pct)) * mult + 0.15))


def pause_cost(rows, wait: float):
    """a mid-sentence pause longer than the wait is a cut-off (1); every pause also pays LAT_W per second waited."""
    return np.array([(r["value"] > wait) * 1.0 + LAT_W * wait for r in rows])


# ---- persona (GEPA-lite) ------------------------------------------------------------------------------
# theme -> (keywords in negative notes, full line, compact line)
PERSONA = {
    "brevity": (("long", "verbose", "wordy", "too much", "shorter", "ramble", "concise", "waffle"),
                "- Keep the spoken first line to one short sentence (under 15 words); give detail only on screen.",
                "- Spoken line: one short sentence."),
    "certainty": (("wrong", "incorrect", "made up", "hallucinat", "guess", "not true"),
                  "- When unsure, say so plainly and name what would settle it; never present a guess as fact.",
                  "- Never present a guess as fact."),
    "tone": (("robotic", "rude", "sarcastic", "too formal", "joke", "snarky"),
             "- Use dry wit rarely; keep the tone plain, warm and direct.",
             "- Tone: plain, warm, direct."),
    "speed": (("slow", "took too long", "faster", "waiting"),
              "- For anything longer than a quick step, say \"On it, sir\" at once and report when done.",
              "- Long work: say \"On it, sir\" first."),
    "clarity": (("misunderstood", "not what i asked", "didn't understand", "did not understand", "wrong thing"),
                "- If a request could mean two things, answer the likelier one and name the other in a few words.",
                "- Ambiguous request: answer the likelier reading, name the other."),
}
STRENGTH = {"full": 1.0, "compact": 0.75}  # how much a line is credited with fixing a bad turn of its theme
LEN_PENALTY = 0.0005  # per added character when picking one point of the Pareto set


def bad_turns(d: dict, interrupts: list[dict]) -> list[dict]:
    """Each recorded bad turn with the themes it points at (transparent keyword / signal mapping)."""
    out = []
    for n in d["notes"]:
        t = n["text"].casefold()
        out.append({"ts": n["created_at"], "why": "note",
                    "themes": {k for k, (words, *_x) in PERSONA.items() if any(w in t for w in words)}})
    out += [{"ts": s["ts"], "why": s["kind"], "themes": {"brevity"}} for s in interrupts]
    out += [{"ts": t["ts"], "why": "rephrased", "themes": {"clarity"}} for t in d["turns"] if t.get("retried")]
    out += [{"ts": t["ts"], "why": "feedback_bad", "themes": set()} for t in d["turns"]
            if t.get("feedback") == -1 and not t.get("retried") and not t.get("interrupted")]
    return sorted(out, key=lambda b: b["ts"])


def fix_rate(cand: dict, bad: list[dict]) -> float:
    if not bad:
        return 0.0
    return sum(max([STRENGTH[cand["variant"]] for th in cand["themes"] if th in b["themes"]] or [0.0])
               for b in bad) / len(bad)


def persona_candidates(themes: list[str], persona_text: str) -> list[dict]:
    themes = [t for t in themes if PERSONA[t][1] not in persona_text]
    out = []
    for r in range(1, min(3, len(themes)) + 1):
        for combo in itertools.combinations(themes, r):
            for variant in ("full", "compact"):
                lines = [PERSONA[t][1 if variant == "full" else 2] for t in combo]
                out.append({"themes": list(combo), "variant": variant, "lines": lines,
                            "length": sum(len(x) for x in lines)})
    return out


def pareto(cands: list[dict]) -> list[dict]:
    return [c for c in cands if not any(o["fix_rate"] >= c["fix_rate"] and o["length"] <= c["length"]
                                        and (o["fix_rate"] > c["fix_rate"] or o["length"] < c["length"])
                                        for o in cands)]


def llm_rewrite(lines: list[str], timeout: float = 60.0) -> list[str] | None:
    """Optional, off by default: ask the local `claude` CLI to tighten the chosen lines. None on any failure."""
    exe = shutil.which("claude")
    if not exe:
        return None
    prompt = ("Rewrite these persona instructions for a voice assistant to be shorter without losing meaning. "
              "Return only the lines, each starting with '- '.\n" + "\n".join(lines))
    try:
        r = subprocess.run([exe, "-p", prompt], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    got = [ln.strip() for ln in r.stdout.splitlines() if ln.strip().startswith("- ")]
    return got if r.returncode == 0 and 0 < len(got) <= len(lines) else None


def optimise_persona(d: dict, interrupts: list[dict], persona_text: str, min_ev: int, use_llm: bool = False) -> dict:
    bad = bad_turns(d, interrupts)
    fit, held = split(bad)
    counts = {k: sum(k in b["themes"] for b in fit) for k in PERSONA}
    themes = [k for k, n in counts.items() if n >= min(2, min_ev)]
    base = {"bad_turns": len(bad), "fit": len(fit), "held_out": len(held), "theme_counts": counts}
    if len(bad) < min_ev or not themes:
        return {**base, "status": "insufficient data", "why": f"need >= {min_ev} bad turns pointing at one theme"}
    cands = persona_candidates(themes, persona_text)
    if not cands:
        return {**base, "status": "no new line", "why": "every matching line is already in persona_learned.md"}
    for c in cands:
        c["fix_rate"] = round(fix_rate(c, fit), 3)
    front = sorted(pareto(cands), key=lambda c: (-c["fix_rate"], c["length"]))
    best = max(front, key=lambda c: (c["fix_rate"] - LEN_PENALTY * c["length"], -c["length"]))
    best = dict(best, held_out_fix_rate=round(fix_rate(best, held), 3) if held else None, llm=False)
    if use_llm:
        new = llm_rewrite(best["lines"])
        if new:
            best.update(lines=new, length=sum(len(x) for x in new), llm=True)
    if best["fix_rate"] <= 0:
        return {**base, "status": "insufficient data", "why": "no candidate addresses the recorded bad turns"}
    return {**base, "status": "propose", "best": best,
            "pareto": [{k: c[k] for k in ("themes", "variant", "fix_rate", "length")} for c in front]}
