"""`jarvis improve` and `jarvis feedback`: draft, apply and revert local tuning from recorded traces.

Claude Code is the brain and cannot be tuned. Proposals touch only local tunables: the threshold keys in
config/features.json listed in TUNABLES, config/stt_vocab.json and config/persona_learned.md. Never code, hooks or
the guard. Nothing is applied automatically: `apply` needs an interactive "y" or `--yes`, backs up the file first
and records the exact change so `revert` can undo it. No cloud LLM is called unless
`self_improvement.settings.persona_llm_rewrite` is true (off by default). Optimisers: core/tuner.py.

Scoring is a deterministic replay ("GEPA-lite"): each candidate is fitted on the older 80% of traces and scored
on the newest 20% (held out), e.g. "would this keyterm or threshold have fixed past failures, and what would it
have broken?". Where a replay is impossible offline (anything that needs Claude to answer again), it says so.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from core import traces, tuner

MIN_EVIDENCE = 3
HELD_OUT = 0.2
# (feature, setting) -> (min, max, fallback default when features.json does not set it)
TUNABLES = {
    ("wake_word", "threshold"): (0.3, 0.98, 0.7),
    ("wake_word", "long_s"): (1.5, 8.0, 4.0),
    ("wake_word", "silence_s"): (0.8, 4.0, 1.8),
    ("conversation", "long_s"): (1.5, 8.0, 4.0),
    ("conversation", "silence_s"): (0.8, 4.0, 1.8),
    ("always_listen", "margin"): (0.15, 0.6, 0.33),
    ("always_listen", "wake_threshold"): (0.3, 0.98, 0.7),
    ("always_listen", "barge_wake_threshold"): (0.5, 0.99, 0.9),
    ("always_listen", "long_s"): (1.5, 8.0, 3.0),
    ("memory", "context_chars"): (1600, 8000, 4800),
    # core/vad.py: the floor under the learned mid-sentence wait when endpointing.engine is "vad"
    ("wake_word", "vad_floor_s"): (0.6, 3.0, 0.9),
    ("conversation", "vad_floor_s"): (0.6, 3.0, 0.9),
    ("always_listen", "vad_floor_s"): (0.6, 3.0, 0.9),
}
# top-level `endpointing` block (core/vad.py learned pause): key -> (min, max, default)
ENDPOINTING = {"percentile": (50, 99, 90), "margin": (1.0, 2.0, 1.25)}
THEMES = [  # negative-feedback note keywords -> one persona line (or a memory setting)
    ("brevity", ("long", "verbose", "wordy", "too much", "shorter", "ramble", "concise", "waffle"),
     "- Keep the spoken first line to one short sentence (under 15 words); give detail only on screen."),
    ("certainty", ("wrong", "incorrect", "made up", "hallucinat", "guess", "not true"),
     "- When unsure, say so plainly and name what would settle it; never present a guess as fact."),
    ("tone", ("robotic", "rude", "sarcastic", "too formal", "joke", "snarky"),
     "- Use dry wit rarely; keep the tone plain, warm and direct."),
    ("speed", ("slow", "took too long", "faster", "waiting"),
     "- For anything longer than a quick step, say \"On it, sir\" at once and report when done."),
    ("memory", ("forgot", "remember", "context", "already told", "you know this"), None),
]


def paths(config: Path | None = None) -> dict:
    from core import jarvisd
    cfg = Path(config or jarvisd.CONFIG)
    base = jarvisd.HOME / "improve"
    return {"features": cfg, "vocab": cfg.parent / traces.VOCAB_FILE, "persona": cfg.parent / "persona_learned.md",
            "skill": jarvisd.ROOT / ".claude" / "skills" / "jarvis-communication" / "SKILL.md",
            "dir": base, "applied": base / "applied", "backups": base / "backups"}


def _private_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(p, 0o700)
    return p


def _write_private(path: Path, data: bytes) -> None:
    _private_dir(path.parent)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _sha(data: bytes | None) -> str:
    return hashlib.sha256(data).hexdigest() if data is not None else "absent"


def _day(ts: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(ts))


# ---- data ----------------------------------------------------------------------------------------------
def load(config: Path | None = None, since_days: float = traces.RETENTION_DAYS) -> dict:
    since = time.time() - since_days * 86400
    db = traces.db_path()
    sig, turns, notes = [], [], []
    if db.exists():
        st = traces.store(db)
        sig, turns = st.signals(since), st.turns(since)
    try:
        from core import jarvisd
        from core.state_store import StateStore
        sp = jarvisd.HOME / "state.db"
        if sp.exists():
            notes = [f for f in StateStore(sp).feedback(limit=500)
                     if f["kind"] in ("negative", "correction", "style") and f["created_at"] >= since
                     and not f["text"].endswith("(voice)")]
    except Exception:  # noqa: BLE001  feedback notes are optional evidence
        notes = []
    cfg = json.loads(Path(paths(config)["features"]).read_text())
    return {"signals": sig, "turns": turns, "notes": notes, "config": cfg}


def split(rows: list[dict]) -> tuple[list[dict], list[dict], float]:
    """Older 80% to fit, newest 20% held out (by time, so a proposal is judged on what came after)."""
    if len(rows) < 10:
        return rows, [], 0.0
    rows = sorted(rows, key=lambda r: r["ts"])
    cut = int(len(rows) * (1 - HELD_OUT))
    return rows[:cut], rows[cut:], rows[cut]["ts"]


def current(cfg: dict, fid: str, key: str):
    s = cfg.get("features", {}).get(fid, {}).get("settings", {})
    return s[key] if key in s and s[key] is not None else TUNABLES[(fid, key)][2]


def _set_change(cfg: dict, fid: str, key: str, new) -> dict:
    s = cfg.get("features", {}).get(fid, {}).get("settings", {})
    lo, hi, _ = TUNABLES[(fid, key)]
    new = min(hi, max(lo, new))
    return {"type": "json_set", "target": "features", "path": ["features", fid, "settings", key],
            "old": s.get(key), "old_absent": key not in s, "new": round(new, 3) if isinstance(new, float) else new}


def _set_endpointing(cfg: dict, key: str, new) -> dict:
    e = cfg.get("endpointing") or {}
    lo, hi, _ = ENDPOINTING[key]
    new = min(hi, max(lo, new))
    return {"type": "json_set", "target": "features", "path": ["endpointing", key],
            "old": e.get(key), "old_absent": key not in e, "new": round(float(new), 3)}


def _json_slot(cfg: dict, path: list, create: bool = False) -> dict:
    """The dict holding the tunable: features.<fid>.settings, or the top-level endpointing block."""
    if path[0] == "endpointing":
        return cfg.setdefault("endpointing", {}) if create else cfg.get("endpointing") or {}
    if create:
        return cfg["features"][path[1]].setdefault("settings", {})
    return cfg.get("features", {}).get(path[1], {}).get("settings", {})


# ---- candidate generators ------------------------------------------------------------------------------
def vocab_candidates(d: dict, min_ev: int) -> list[dict]:
    pairs = [s for s in d["signals"] if s["kind"] in ("correction", "repeat") and s["a"] and s["b"]]
    if not pairs:
        return []
    train, held, cut = split(pairs)
    weight = Counter()
    for s in train:
        weight[(s["a"], s["b"])] += 2 if s["kind"] == "correction" else 1  # explicit corrections count double
    st = traces.store(traces.db_path())
    ok_turns = [t for t in d["turns"] if not t["retried"] and t["source"] in traces.STT_SOURCES]
    out = []
    for (a, b), w in weight.most_common():
        if w < min_ev or a in [x["a"] for x in out]:
            continue
        hs = [st.hash_token(t) for t in a.split()]
        harm = sum(1 for t in ok_turns if all(h in t["tok"].split() for h in hs))
        fixed_train = sum(1 for s in train if (s["a"], s["b"]) == (a, b))
        fixed_held = sum(1 for s in held if (s["a"], s["b"]) == (a, b))
        if harm > max(0, fixed_train + fixed_held) // 2:
            continue  # the word is usually heard right: rewriting it would break more turns than it fixes
        sel = [s for s in pairs if (s["a"], s["b"]) == (a, b)]
        out.append({
            "kind": "stt_vocab", "title": f'STT: treat "{a}" as "{b}"',
            "change": {"type": "vocab_merge", "target": "vocab", "corrections": {a: b}, "keyterms": [b]},
            "evidence": {"corrections": sum(s["kind"] == "correction" for s in sel),
                         "repeat_substitutions": sum(s["kind"] == "repeat" for s in sel),
                         "from": _day(sel[0]["ts"]), "to": _day(sel[-1]["ts"])},
            "replay": {"fit_failures_fixed": fixed_train, "held_out_failures_fixed": fixed_held,
                       "held_out_size": len(held),
                       "fine_turns_that_would_be_rewritten": harm,
                       "note": "exact replay of recorded pairs; harm counts past turns containing the word that "
                               "were not retried"},
            "_a": a,
        })
    return out


def _insufficient(d: dict, name: str, res: dict) -> None:
    d.setdefault("insufficient", []).append({"tunable": name, "status": res["status"],
                                             **{k: res[k] for k in ("why", "rows", "errors", "bad_turns",
                                                                   "held_out_cost_current", "held_out_cost_new")
                                                if k in res}})


def _threshold(d: dict, fid: str, key: str, res: dict, evidence: dict, note: str, path=None) -> dict:
    cur, best = res["current"], res["best"]
    change = _set_change(d["config"], fid, key, best) if path is None else _set_endpointing(d["config"], key, best)
    return {"kind": "threshold", "title": f"{fid}.{key}: {cur} -> {best}", "change": change,
            "evidence": evidence,
            "replay": {"algorithm": "Thompson sampling (Bayesian-bootstrap posterior) over a bounded grid",
                       "fit_errors_current": res["fit_cost_current"], "fit_errors_new": res["fit_cost_new"],
                       "held_out_errors_current": res["held_out_cost_current"],
                       "held_out_errors_new": res["held_out_cost_new"], "held_out_size": res["held_out_rows"],
                       "posterior_win_share": res["posterior_win_share"], "note": note}}


def wake_candidates(d: dict, min_ev: int) -> list[dict]:
    sig = d["signals"]
    out = []
    for source, fid, key in (("wake_word", "wake_word", "threshold"), ("always_listen", "always_listen", "wake_threshold")):
        acc = [s for s in sig if s["kind"] == "wake_accept" and s["source"] == source]
        fa = [s for s in sig if s["kind"] == "wake_false_accept" and s["source"] == source]
        near = [s for s in sig if s["kind"] == "wake_near_miss" and s["source"] == source]
        followed = lambda n: any(0 < x["ts"] - n["ts"] <= 10 for x in acc) or any(  # noqa: E731
            t["source"] == "talk" and 0 < t["ts"] - n["ts"] <= 20 for t in d["turns"])
        fr = [n for n in near if followed(n)]
        rows = [dict(s, label="ta") for s in acc] + [dict(s, label="fa") for s in fa] + [dict(s, label="fr") for s in fr]
        if not rows:
            continue
        lo, hi, _ = TUNABLES[(fid, key)]
        cur = float(current(d["config"], fid, key))
        res = tuner.optimise(rows, tuner.wake_cost, tuner.grid(lo, hi, 0.02, cur), cur, errors_min=min_ev,
                             err_fn=lambda r, cur=cur: r["label"] != "ta" or r["value"] < cur)
        if res["status"] != "propose":
            _insufficient(d, f"{fid}.{key}", res)
            continue
        out.append(_threshold(d, fid, key, res, {
            "true_accepts": len(acc), "false_accepts": len(fa), "near_misses_then_retried": len(fr),
            "false_accept_rate": round(len(fa) / max(1, len(acc) + len(fa)), 3),
            "from": _day(min(r["ts"] for r in rows)), "to": _day(max(r["ts"] for r in rows))},
            "cost = false accepts kept + 2 x true accepts lost + retried near misses still missed"))
    return out


def speaker_candidates(d: dict, min_ev: int) -> list[dict]:
    sp = [s for s in d["signals"] if s["kind"] == "speaker"]
    owner_cmd = [s for s in sp if s["a"] == "owner" and s["b"].startswith("command")]
    rows = []
    for s in sp:
        if s["a"] != "other":
            continue
        retried = any(0 < o["ts"] - s["ts"] <= 20 for o in owner_cmd)
        rows.append(dict(s, label="fr" if retried else "other"))
    rows += [dict(s, label="owner") for s in sp if s["a"] == "owner"]
    if not rows:
        return []
    lo, hi, _ = TUNABLES[("always_listen", "margin")]
    cur = float(current(d["config"], "always_listen", "margin"))
    res = tuner.optimise(rows, tuner.speaker_cost, tuner.grid(lo, hi, 0.01, cur), cur, errors_min=min_ev,
                         err_fn=lambda r: r["label"] == "fr" or (r["label"] == "other" and r["value"] >= cur))
    if res["status"] != "propose":
        _insufficient(d, "always_listen.margin", res)
        return []
    c = _threshold(d, "always_listen", "margin", res, {
        "owner_accepts": sum(r["label"] == "owner" for r in rows),
        "rejected_then_owner_retried": sum(r["label"] == "fr" for r in rows),
        "other_voice_rejections": sum(r["label"] == "other" for r in rows),
        "from": _day(min(r["ts"] for r in rows)), "to": _day(max(r["ts"] for r in rows))},
        "cost = 2 x other voice let in + owner rejected; a rejected utterance followed by an owner command within "
        "20 s is presumed the owner; voice ID is not authentication, so raising acceptance is a security trade-off")
    c["title"] = c["title"].replace("margin:", "margin (speaker ID):")
    return [c]


def _pause_rows(d: dict, source: str) -> list[dict]:
    """Mid-sentence pauses the user made: survived ones (endpoint_pause) and cut ones (gap before a continuation)."""
    return [dict(s, label="pause") for s in d["signals"] if s["source"] == source and s["value"] is not None
            and s["kind"] in ("endpoint_pause", "endpoint_continuation")]


def endpoint_candidates(d: dict, min_ev: int) -> list[dict]:
    from core import vad
    eps = {**vad.DEFAULTS, **(d["config"].get("endpointing") or {})}
    pct, mult = float(eps["percentile"]), float(eps["margin"])
    cap, mp, dflt = float(eps["incomplete_max_s"]), int(eps["min_pauses"]), float(eps["incomplete_default_s"])
    out, by_src = [], {}
    for source, fid in traces.ENDPOINT_FEATURE.items():
        rows = _pause_rows(d, source)
        if not rows:
            continue
        lo, hi, _ = TUNABLES[(fid, "vad_floor_s")]
        cur = float(current(d["config"], fid, "vad_floor_s"))
        by_src[source] = (rows, cur)

        def cost(fit, rs, floor, mp=mp):
            wait = tuner.learned_wait([r["value"] for r in fit], pct, mult, floor, cap, mp, dflt)
            return tuner.pause_cost(rs, wait)
        res = tuner.optimise(rows, cost, tuner.grid(lo, hi, 0.1, cur), cur, errors_min=min_ev,
                             err_fn=lambda r, cur=cur: r["value"] > cur)
        if res["status"] != "propose":
            _insufficient(d, f"{fid}.vad_floor_s", res)
            continue
        c = _threshold(d, fid, "vad_floor_s", res, {
            "pauses": len(rows), "cut_then_continued": sum(r["kind"] == "endpoint_continuation" for r in rows),
            "from": _day(min(r["ts"] for r in rows)), "to": _day(max(r["ts"] for r in rows))},
            f"cost = pauses longer than the wait (cut-offs) + {tuner.LAT_W} x seconds waited per pause; the wait "
            "mirrors core/vad.py (percentile x margin + 0.15 s, clamped to [floor, max])")
        c["title"] = f"{fid}.vad_floor_s (wait after an unfinished sentence): {res['current']} -> {res['best']}"
        out.append(c)
    # the shared percentile and multiplier, scored over every source at its current floor
    rows = [dict(r, _floor=cur) for rs, cur in by_src.values() for r in rs]
    if rows:
        for key, cur, (lo, hi, step) in (("percentile", pct, (50, 99, 5)), ("margin", mult, (1.0, 2.0, 0.05))):
            def cost(fit, rs, v, key=key):
                p, m = (v, mult) if key == "percentile" else (pct, v)
                waits = {}
                for r in rs:
                    if r["source"] not in waits:
                        waits[r["source"]] = tuner.learned_wait(
                            [f["value"] for f in fit if f["source"] == r["source"]], p, m, r["_floor"], cap, mp, dflt)
                return np.array([tuner.pause_cost([r], waits[r["source"]])[0] for r in rs])
            res = tuner.optimise(rows, cost, tuner.grid(lo, hi, step, cur), cur, errors_min=min_ev,
                                 err_fn=lambda r: r["kind"] == "endpoint_continuation")
            if res["status"] != "propose":
                _insufficient(d, f"endpointing.{key}", res)
                continue
            out.append(_threshold(d, "endpointing", key, res, {"pauses": len(rows)},
                                  "learned pause parameter in core/vad.py; same cost as vad_floor_s", path=True))
    return out


def persona_candidates(d: dict, min_ev: int, persona_text: str) -> list[dict]:
    out = []
    cut = [s for s in d["signals"] if s["kind"] in ("interrupt", "barge_in")
           and (s["kind"] == "barge_in" or s["meta"].get("phase") == "reply")]
    use_llm = bool(d["config"].get("features", {}).get("self_improvement", {}).get("settings", {})
                   .get("persona_llm_rewrite", False))
    res = tuner.optimise_persona(d, cut, persona_text, min_ev, use_llm=use_llm)
    if res["status"] == "propose":
        b = res["best"]
        d["llm_used"] = b["llm"]
        out.append({"kind": "persona", "title": f"Persona (GEPA-lite, {'+'.join(b['themes'])}): {b['lines'][0][2:60]}",
                    "change": {"type": "text_append", "target": "persona", "lines": b["lines"]},
                    "evidence": {"bad_turns": res["bad_turns"], "theme_counts": res["theme_counts"]},
                    "replay": {"algorithm": "template edits, Pareto set on fix-rate and length",
                               "fit_fix_rate": b["fix_rate"], "held_out_fix_rate": b["held_out_fix_rate"],
                               "added_chars": b["length"], "llm_rewrite": b["llm"], "pareto": res["pareto"],
                               "note": "heuristic: a bad turn counts as fixed when a line targets its theme "
                                       "(full line 1.0, compact 0.75); Claude is not re-run"}})
    else:
        _insufficient(d, "persona_learned.md", res)
    for name, words, text in THEMES:
        if text is not None:
            continue
        hits = [n for n in d["notes"] if any(w in n["text"].casefold() for w in words)]
        if len(hits) < min(2, min_ev) and len(hits) < min_ev:
            continue
        ev = {"negative_notes": len(hits), "theme": name, "from": _day(min(n["created_at"] for n in hits)),
              "to": _day(max(n["created_at"] for n in hits))}
        cur = int(current(d["config"], "memory", "context_chars"))
        if cur < TUNABLES[("memory", "context_chars")][1]:
            out.append({"kind": "retrieval", "title": f"memory.context_chars: {cur} -> {min(8000, cur + 1200)}",
                        "change": _set_change(d["config"], "memory", "context_chars", cur + 1200),
                        "evidence": ev, "replay": {"note": "not replayable offline: needs Claude to answer again"}})
    return out


def _persona(line: str, ev: dict, why: str) -> dict:
    return {"kind": "persona", "title": f"Persona ({why}): {line[2:60]}",
            "change": {"type": "text_append", "target": "persona", "lines": [line]},
            "evidence": ev, "replay": {"note": "not replayable offline: needs Claude to answer again; evidence only"}}


# ---- proposal files ------------------------------------------------------------------------------------
def analyze(config: Path | None = None, min_ev: int = MIN_EVIDENCE, since_days: float = traces.RETENTION_DAYS) -> dict:
    P = paths(config)
    d = load(config, since_days)
    persona_text = P["persona"].read_text() if P["persona"].exists() else ""
    vocab = json.loads(P["vocab"].read_text()) if P["vocab"].exists() else {}
    d["insufficient"], d["llm_used"] = [], False
    cands = [c for c in vocab_candidates(d, min_ev) if c.pop("_a") not in (vocab.get("corrections") or {})]
    cands += wake_candidates(d, min_ev) + speaker_candidates(d, min_ev) + endpoint_candidates(d, min_ev)
    from core import stt_vocab  # Phase 3: weighted keyterms (frequency x recency x phonetic closeness)
    cands += stt_vocab.keyterm_candidates(d, vocab, min_ev)
    cands += stt_vocab.retraction_candidates(d, vocab)  # remove corrections the owner keeps undoing
    cands += persona_candidates(d, min_ev, persona_text)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    for i, c in enumerate(cands, 1):
        c["id"] = f"{stamp}-{i}"
    ts = [s["ts"] for s in d["signals"]] + [t["ts"] for t in d["turns"]]
    return {"id": stamp, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "draft": True, "llm_used": d["llm_used"],
            "range": {"from": _day(min(ts)), "to": _day(max(ts))} if ts else None,
            "totals": {"turns": len(d["turns"]), "feedback_notes": len(d["notes"]),
                       **Counter(s["kind"] for s in d["signals"])},
            "min_evidence": min_ev, "suggestions": cands, "insufficient": d["insufficient"]}


def render(p: dict) -> str:
    rng = p["range"] or {"from": "-", "to": "-"}
    out = [f"# Jarvis self-improvement proposal {p['id']} (DRAFT)", "",
           f"Created {p['created']}. Traces {rng['from']} to {rng['to']}. Nothing has been applied.",
           "An LLM rewrite shaped the persona draft." if p.get("llm_used") else "No cloud LLM was used.",
           "Claude itself is not tuned; only local settings below.", "",
           "## Trace totals", ""] + [f"- {k}: {v}" for k, v in p["totals"].items()] + [""]
    if not p["suggestions"]:
        out += [f"No suggestion reached the evidence bar (min {p['min_evidence']} events).", ""]
    if p.get("insufficient"):
        out += ["## Not proposed", ""] + [f"- {r['tunable']}: {r['status']}" + (f" ({r['why']})" if r.get("why") else "")
                                          for r in p["insufficient"]] + [""]
    for c in p["suggestions"]:
        out += [f"## {c['id']}: {c['title']}", "", f"Kind: {c['kind']}", "", "Change:", "", "```",
                change_text(c["change"]), "```", "", "Evidence:", ""]
        out += [f"- {k}: {v}" for k, v in c["evidence"].items()] + ["", "Replay:", ""]
        out += [f"- {k}: {v}" for k, v in c["replay"].items()] + ["",
                f"Apply: `jarvis improve apply {c['id']}` (asks y/N). Revert: `jarvis improve revert {c['id']}`.", ""]
    return "\n".join(out)


def change_text(ch: dict) -> str:
    if ch["type"] == "json_set":
        old = "(unset, default used)" if ch["old_absent"] else json.dumps(ch["old"])
        return f"config/features.json {'.'.join(ch['path'])}: {old} -> {json.dumps(ch['new'])}"
    if ch["type"] == "vocab_remove":
        return f"config/stt_vocab.json\n- corrections: {json.dumps(ch['corrections'])}"
    if ch["type"] == "vocab_merge":
        return (f"config/stt_vocab.json\n+ corrections: {json.dumps(ch['corrections'])}\n"
                f"+ keyterms: {json.dumps(ch['keyterms'])}")
    return "config/persona_learned.md\n" + "\n".join("+ " + ln for ln in ch["lines"])


def write_proposal(p: dict, config: Path | None = None) -> tuple[Path, Path]:
    d = _private_dir(paths(config)["dir"])
    md, js = d / f"proposal-{p['id']}.md", d / f"proposal-{p['id']}.json"
    _write_private(md, render(p).encode())
    _write_private(js, (json.dumps(p, indent=2) + "\n").encode())
    return md, js


def all_suggestions(config: Path | None = None) -> list[dict]:
    P = paths(config)
    out = []
    for f in sorted(P["dir"].glob("proposal-*.json")) if P["dir"].exists() else []:
        try:
            out += json.loads(f.read_text())["suggestions"]
        except (json.JSONDecodeError, KeyError):
            continue
    for c in out:
        rec = _record(P, c["id"])
        c["status"] = "draft" if not rec else "reverted" if rec.get("reverted_at") else "applied"
    return out


def find(sid: str, config: Path | None = None) -> dict:
    hits = [c for c in all_suggestions(config) if c["id"] == sid] or \
           [c for c in all_suggestions(config) if c["id"].startswith(sid)]
    if len(hits) != 1:
        raise ValueError(f"no single suggestion matches {sid!r}" + (" (ambiguous)" if hits else ""))
    return hits[0]


def _record(P: dict, sid: str) -> dict | None:
    f = P["applied"] / f"{sid}.json"
    return json.loads(f.read_text()) if f.exists() else None


# ---- apply / revert ------------------------------------------------------------------------------------
def _target(P: dict, ch: dict) -> Path:
    """Only these files, and only by these change types. A tampered proposal cannot point anywhere else."""
    allowed = {("json_set", "features"), ("vocab_merge", "vocab"), ("vocab_remove", "vocab"), ("text_append", "persona"), ("text_append", "skill")}
    if (ch.get("type"), ch.get("target")) not in allowed:
        raise PermissionError(f"change type {ch.get('type')!r} on {ch.get('target')!r} is not allowed")
    path = P[ch["target"]]
    if path.is_symlink():
        raise PermissionError(f"{path} is a symlink; refusing")
    if ch["type"] == "json_set":
        p = ch.get("path", [])
        if len(p) == 2 and p[0] == "endpointing" and p[1] in ENDPOINTING:
            lo, hi, _ = ENDPOINTING[p[1]]
        elif len(p) != 4 or p[0] != "features" or p[2] != "settings" or (p[1], p[3]) not in TUNABLES:
            raise PermissionError(f"{'.'.join(map(str, p))} is not a tunable")
        else:
            lo, hi, _ = TUNABLES[(p[1], p[3])]
        if not isinstance(ch["new"], (int, float)) or not lo <= ch["new"] <= hi:
            raise ValueError(f"{ch['new']!r} is outside {lo}..{hi}")
    return path


def _new_content(path: Path, ch: dict, before: bytes | None) -> bytes:
    if ch["type"] == "json_set":
        cfg = json.loads(before)
        s = _json_slot(cfg, ch["path"])
        key = ch["path"][-1]
        if (key in s) == ch["old_absent"] or (key in s and s[key] != ch["old"]):
            raise RuntimeError(f"{'.'.join(ch['path'])} changed since the proposal; run `jarvis improve` again")
        cfg = copy.deepcopy(cfg)
        _json_slot(cfg, ch["path"], create=True)[key] = ch["new"]
        return (json.dumps(cfg, indent=2) + "\n").encode()  # the same layout Registry.update writes
    if ch["type"] == "vocab_remove":
        v = json.loads(before) if before else {}
        for a, b in ch["corrections"].items():
            if (v.get("corrections") or {}).get(a) != b:
                raise RuntimeError(f'"{a}" -> "{b}" is no longer a correction; run `jarvis improve` again')
            del v["corrections"][a]
        return (json.dumps(v, indent=2, ensure_ascii=False) + "\n").encode()
    if ch["type"] == "vocab_merge":
        v = json.loads(before) if before else {"corrections": {}, "keyterms": []}
        v.setdefault("corrections", {})
        v.setdefault("keyterms", [])
        for a, b in ch["corrections"].items():
            if a in v["corrections"]:
                raise RuntimeError(f'"{a}" already has a correction; run `jarvis improve` again')
            v["corrections"][a] = b
        v["keyterms"] += [k for k in ch["keyterms"] if k not in v["keyterms"]]
        return (json.dumps(v, indent=2, ensure_ascii=False) + "\n").encode()
    text = (before or b"").decode()
    if all(ln in text for ln in ch["lines"]):
        raise RuntimeError("those lines are already there")
    return (text.rstrip("\n") + "\n" + "\n".join(ch["lines"]) + "\n").encode()


def apply(sid: str, config: Path | None = None) -> dict:
    P = paths(config)
    c = find(sid, config)
    rec = _record(P, c["id"])
    if rec and not rec.get("reverted_at"):
        raise RuntimeError(f"{c['id']} is already applied")
    ch = c["change"]
    path = _target(P, ch)
    before = path.read_bytes() if path.exists() else None
    after = _new_content(path, ch, before)
    backup = P["backups"] / c["id"] / (path.name if before is not None else path.name + ".absent")
    _write_private(backup, before or b"")
    tmp = path.with_name(path.name + ".improve.tmp")
    tmp.write_bytes(after)
    if before is not None:
        shutil.copymode(path, tmp)
    os.replace(tmp, path)
    rec = {"id": c["id"], "file": str(path), "backup": str(backup), "existed": before is not None,
           "before_sha": _sha(before), "after_sha": _sha(after), "change": ch, "applied_at": time.time()}
    _write_private(P["applied"] / f"{c['id']}.json", (json.dumps(rec, indent=2) + "\n").encode())
    return rec


def revert(sid: str, config: Path | None = None, force: bool = False) -> dict:
    P = paths(config)
    c = find(sid, config)
    rec = _record(P, c["id"])
    if not rec or rec.get("reverted_at"):
        raise RuntimeError(f"{c['id']} is not applied")
    ch, path = rec["change"], Path(rec["file"])
    _target(P, ch)
    now = path.read_bytes() if path.exists() else None
    if _sha(now) == rec["after_sha"] or force:  # untouched since: restore the backup byte for byte
        if rec["existed"]:
            os.replace(_copy_tmp(Path(rec["backup"]), path), path)
        elif path.exists():
            path.unlink()
        how = "restored backup"
    else:  # the file changed since (another apply, or the HUD): undo only this change, exactly
        how = "undid only this change"
        if ch["type"] == "json_set":
            cfg = json.loads(now)
            s = _json_slot(cfg, ch["path"])
            key = ch["path"][-1]
            if s.get(key) != ch["new"]:
                raise RuntimeError(f"{'.'.join(ch['path'])} is now {s.get(key)!r}, not {ch['new']!r}; "
                                   "refusing (use --force to restore the backup file)")
            if ch["old_absent"]:
                del s[key]
            else:
                s[key] = ch["old"]
            data = (json.dumps(cfg, indent=2) + "\n").encode()
        elif ch["type"] == "vocab_merge":
            v = json.loads(now)
            for a, b in ch["corrections"].items():
                if v.get("corrections", {}).get(a) == b:
                    del v["corrections"][a]
            v["keyterms"] = [k for k in v.get("keyterms", []) if k not in ch["keyterms"]]
            data = (json.dumps(v, indent=2, ensure_ascii=False) + "\n").encode()
        elif ch["type"] == "vocab_remove":
            v = json.loads(now)
            v.setdefault("corrections", {})
            for a, b in ch["corrections"].items():
                if v["corrections"].get(a, b) != b:
                    raise RuntimeError(f'"{a}" now maps to {v["corrections"][a]!r}; refusing (use --force)')
                v["corrections"][a] = b
            data = (json.dumps(v, indent=2, ensure_ascii=False) + "\n").encode()
        else:
            block = "\n".join(ch["lines"]) + "\n"
            text = now.decode() if now else ""
            if block not in text:
                raise RuntimeError("the added lines are no longer in the file; refusing (use --force)")
            data = text.replace(block, "", 1).encode()
        tmp = path.with_name(path.name + ".improve.tmp")
        tmp.write_bytes(data)
        shutil.copymode(path, tmp)
        os.replace(tmp, path)
    rec["reverted_at"], rec["how"] = time.time(), how
    _write_private(P["applied"] / f"{c['id']}.json", (json.dumps(rec, indent=2) + "\n").encode())
    return rec


def _copy_tmp(src: Path, dest: Path) -> Path:
    tmp = dest.with_name(dest.name + ".improve.tmp")
    shutil.copyfile(src, tmp)
    shutil.copymode(dest, tmp) if dest.exists() else None
    return tmp


# ---- explicit feedback (reuses the ops feedback table in state.db) ---------------------------------------
def feedback(value: str, note: str = "") -> dict:
    from core import jarvisd
    from core.state_store import StateStore
    good = value == "good"
    st = traces.store()
    last = st.last_turn()
    tid = last["id"] if last else ""
    rec = StateStore(jarvisd.HOME / "state.db").add_feedback(
        "positive" if good else "negative", note.strip() or ("good" if good else "bad"),
        request_hash=f"turn:{tid}" if tid else "")
    st.add_signal("feedback_good" if good else "feedback_bad", turn_id=tid, source="cli",
                  meta={"feedback_id": rec["id"], "has_note": bool(note.strip())})
    if tid:
        st.update_turn(tid, feedback=1 if good else -1)
    return {"ok": True, "feedback": rec["id"], "turn": tid or None}


# ---- CLI -----------------------------------------------------------------------------------------------
def suspended_text(only: dict | None = None, config: Path | None = None) -> str:
    """Corrections the retraction loop has stopped applying (core/stt_vocab.py Beta reliability)."""
    from core import stt_vocab
    P = paths(config)
    try:
        corr = json.loads(P["vocab"].read_text()).get("corrections") or {} if P["vocab"].exists() else {}
        db = traces.db_path()
        sig = traces.store(db).signals(time.time() - traces.RETENTION_DAYS * 86400) if db.exists() else []
    except Exception as exc:  # noqa: BLE001
        return f"Suspended STT corrections: unavailable ({exc})"
    keys = {str(k).casefold() for k in only} if only else None
    rel = stt_vocab.reliability(sig, corr)
    rows = [f"  {k} -> {r['to']}  P(reliable)={r['mean']}  uses={r['uses']}  false_rewrites={r['false']}"
            for k, r in rel.items() if r["suspended"] and (keys is None or k in keys)]
    return "Suspended STT corrections (not applied):\n" + "\n".join(rows) if rows else \
        "Suspended STT corrections: none"


def _confirm(question: str, yes: bool) -> bool:
    if yes:
        return True
    if not sys.stdin.isatty():
        print("Not applied: confirm interactively, or add --yes.")
        return False
    return input(f"{question} [y/N] ").strip().casefold() in ("y", "yes")


def cli(cmd: str, rest: list[str]) -> int:
    if cmd == "feedback":
        ap = argparse.ArgumentParser(prog="jarvis feedback")
        ap.add_argument("value", choices=("good", "bad"))
        ap.add_argument("note", nargs="?", default="")
        a = ap.parse_args(rest)
        print(json.dumps(feedback(a.value, a.note)))
        return 0
    ap = argparse.ArgumentParser(prog="jarvis improve", description="Draft (default), list, show, apply or revert "
                                 "local tuning proposals. Nothing is applied without your confirmation.")
    sub = ap.add_subparsers(dest="action")
    run = sub.add_parser("run")
    for p in (ap, run):
        p.add_argument("--min-evidence", type=int, default=MIN_EVIDENCE)
        p.add_argument("--since-days", type=float, default=traces.RETENTION_DAYS)
    sub.add_parser("list")
    sub.add_parser("show").add_argument("id")
    for name in ("apply", "revert"):
        p = sub.add_parser(name)
        p.add_argument("id")
        p.add_argument("--yes", action="store_true", help="confirm without the y/N question")
    sub.choices["revert"].add_argument("--force", action="store_true")
    a = ap.parse_args(rest)
    try:
        if a.action in (None, "run"):
            p = analyze(min_ev=a.min_evidence, since_days=a.since_days)
            md, js = write_proposal(p)
            print(f"Draft written: {md}\nIds: {js}\n{len(p['suggestions'])} suggestion(s); nothing applied.")
            for c in p["suggestions"]:
                print(f"  {c['id']}  {c['title']}")
        elif a.action == "list":
            rows = all_suggestions()
            print("\n".join(f"{c['id']}  {c['status']:8}  {c['title']}" for c in rows) or "No proposals yet.")
            print(suspended_text())
        elif a.action == "show":
            c = find(a.id)
            print(json.dumps({k: c[k] for k in ("id", "status", "kind", "title", "evidence", "replay")}, indent=2))
            print(change_text(c["change"]))
            if c["kind"] in ("stt_vocab", "stt_vocab_retract"):
                print(suspended_text(c["change"].get("corrections")))
        elif a.action == "apply":
            c = find(a.id)
            print(f"{c['title']}\n{change_text(c['change'])}")
            if not _confirm("Apply this change?", a.yes):
                return 1
            rec = apply(c["id"])
            print(f"Applied. Backup: {rec['backup']}. Undo: jarvis improve revert {c['id']}")
            if c["change"]["target"] == "persona":
                print("Takes effect in a new Claude Code thread after `jarvis instructions` or a daemon restart.")
        elif a.action == "revert":
            c = find(a.id)
            if not _confirm(f"Revert {c['id']} ({c['title']})?", a.yes):
                return 1
            rec = revert(c["id"], force=a.force)
            print(f"Reverted ({rec['how']}).")
    except (ValueError, RuntimeError, PermissionError) as exc:
        print(f"Refused: {exc}")
        return 1
    return 0
