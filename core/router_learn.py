"""Router learning: weak labels from real turns, periodic retraining, `jarvis router report|retrain`.

Inputs (all local, no prompt text anywhere):
- ~/.jarvis/router_learn.db (0600, this module): per routed turn the classifier's raw feature vector (cheap counts
  plus the MiniLM embedding, numbers only), the turn id and the voice id. Written by features/model_router.py.
- ~/.jarvis/usage.db: `router` (shadow decision, mode) joined on turn with `queries` (model, cost, outcome).
- ~/.jarvis/traces.db (core/traces.py): `turns` joined on voice id (feedback, retried, interrupted, outcome).

Labelling rule (weak, per turn, only once it is older than SETTLE_S so late feedback can land):
- The model the turn ran on gives a rank r (haiku 0, sonnet 1, opus/fable 2). In enforce mode that is the routed
  model (subagents), otherwise the ledger's claude_model.
- Failure = `jarvis feedback bad` / voice "that was wrong" (feedback -1), a rephrase or retry (retried), an
  interrupt or barge-in (interrupted), or an aborted/superseded outcome.
- No failure on rank r: "rank r was enough". If the router's own label was above r, the label becomes r
  (weight W_CHEAP_OK: real evidence that cheap worked); else the router's label is kept as a weak confirmation
  (weight W_CONFIRM).
- Failure on rank r: the label becomes min(r + 1, hard), at least the router's label. Weight W_FAIL, or W_BAD
  when the owner said so explicitly (`jarvis feedback bad`). Failures on the cheapest model push hardest.
Seed set (tests/fixtures/model_router_labels.jsonl) stays in every fit as a prior; its per-example weight decays
with the number of real labels: SEED_W * 0.5 ** (n_real / SEED_HALF_LIFE), never below SEED_MIN_W.

The safety floor (model_router.needs_floor) is applied in route() after any classifier, so nothing learned here
can put code, git, deploy or destructive work below Sonnet. Retraining never touches config/features.json: it
cannot enable the router or switch it to enforce mode.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

import numpy as np

from core import model_router as MR

SETTLE_S = 600.0  # traces.FEEDBACK_LINK_S: voice feedback can arrive up to ten minutes later
W_CONFIRM, W_CHEAP_OK, W_FAIL, W_BAD = 0.3, 1.0, 1.5, 3.0
SEED_W, SEED_MIN_W, SEED_HALF_LIFE = 1.0, 0.1, 40.0
COOLDOWN_S = 6 * 3600.0
MIN_NEW = 5  # new labelled turns needed before an automatic retrain
FAIL_OUTCOMES = ("aborted", "superseded", "error")

SCHEMA = """
CREATE TABLE IF NOT EXISTS examples(turn TEXT PRIMARY KEY, ts REAL NOT NULL, voice_id TEXT NOT NULL DEFAULT '',
  floor INTEGER NOT NULL DEFAULT 0, dim INTEGER NOT NULL, x BLOB NOT NULL);
CREATE INDEX IF NOT EXISTS examples_ts ON examples(ts);
CREATE TABLE IF NOT EXISTS retrains(ts REAL NOT NULL, n_real INTEGER NOT NULL, n_seed INTEGER NOT NULL,
  seed_weight REAL NOT NULL, counts TEXT NOT NULL, reason TEXT NOT NULL DEFAULT '');
"""


def home() -> Path:
    from core import jarvisd
    return jarvisd.HOME


def learn_path() -> Path:
    return home() / "router_learn.db"


def connect(path: Path | None = None) -> sqlite3.Connection:
    p = Path(path or learn_path())
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.close(os.open(p, os.O_WRONLY | os.O_CREAT, 0o600))
    os.chmod(p, 0o600)
    con = sqlite3.connect(p, timeout=5)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def record(turn: str, x, *, voice_id: str = "", floor: bool = False, ts: float | None = None,
           path: Path | None = None) -> None:
    """Keep one routed turn's raw feature vector (no text) for later labelling."""
    v = np.asarray(x, dtype=np.float32)
    con = connect(path)
    try:
        with con:
            con.execute("INSERT OR REPLACE INTO examples VALUES(?,?,?,?,?,?)",
                        (turn, ts or time.time(), voice_id or "", int(bool(floor)), int(v.size), v.tobytes()))
    finally:
        con.close()


def model_rank(model: str | None) -> int | None:
    m = (model or "").lower()
    if "haiku" in m:
        return 0
    if "sonnet" in m:
        return 1
    if "opus" in m or "fable" in m:
        return 2
    return None


def _ro(path: Path) -> sqlite3.Connection | None:
    if not Path(path).exists():
        return None
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
    con.row_factory = sqlite3.Row
    return con


def _rows(path: Path, sql: str) -> list[dict]:
    con = _ro(path)
    if con is None:
        return []
    try:
        return [dict(r) for r in con.execute(sql)]
    except sqlite3.OperationalError:
        return []
    finally:
        con.close()


def label_turn(router_label: str, ran_rank: int | None, trace: dict | None, outcome: str = "") -> dict | None:
    """The labelling rule for one turn. None when nothing can be learned (model unknown)."""
    if ran_rank is None:
        return None
    t = trace or {}
    bad = int(t.get("feedback") or 0) < 0
    fail_why = [k for k in ("retried", "interrupted") if int(t.get(k) or 0)]
    out = str(t.get("outcome") or outcome or "")
    if out in FAIL_OUTCOMES:
        fail_why.append(out)
    pred = MR.RANK.get(router_label, 1)
    if bad or fail_why:
        lab = max(min(ran_rank + 1, 2), pred)
        why = "feedback_bad" if bad else "+".join(fail_why)
        w = W_BAD if bad else W_FAIL
        if ran_rank == 0:
            w *= 1.5  # a failure on the cheapest model is the clearest signal
        return {"label": MR.LABELS[lab], "weight": w, "reason": f"failed on {MR.LABELS[ran_rank]}: {why}"}
    if pred > ran_rank:
        good = int(t.get("feedback") or 0) > 0
        return {"label": MR.LABELS[ran_rank], "weight": W_CHEAP_OK * (1.5 if good else 1.0),
                "reason": f"{MR.LABELS[ran_rank]} was enough"}
    return {"label": router_label, "weight": W_CONFIRM, "reason": "confirmed"}


def collect(*, usage_db: Path | None = None, traces_db: Path | None = None, learn_db: Path | None = None,
            now: float | None = None, settle_s: float = SETTLE_S) -> list[dict]:
    """Join router decisions, the usage ledger, trace signals and stored vectors into labelled turns."""
    from core import traces, usage
    now = now or time.time()
    udb = Path(usage_db or usage.db_path())
    tdb = Path(traces_db or traces.db_path())
    ldb = Path(learn_db or learn_path())
    routes = {r["turn"]: r for r in _rows(udb, "SELECT * FROM router WHERE turn IS NOT NULL ORDER BY ts")}
    queries = {r["turn"]: r for r in _rows(udb, "SELECT * FROM queries WHERE turn IS NOT NULL")}
    tturns = {r["id"]: r for r in _rows(tdb, "SELECT * FROM turns")}
    examples = {r["turn"]: r for r in _rows(ldb, "SELECT * FROM examples")}
    out = []
    for turn, r in routes.items():
        if now - float(r["ts"]) < settle_s:
            continue
        q = queries.get(turn) or {}
        ex = examples.get(turn)
        ran = r.get("model") if r.get("mode") == "enforce" else q.get("claude_model")
        trace = tturns.get(ex["voice_id"]) if ex and ex["voice_id"] else None
        lab = label_turn(r.get("label") or "normal", model_rank(ran), trace, q.get("outcome") or "")
        out.append({"turn": turn, "ts": r["ts"], "mode": r.get("mode"), "router_label": r.get("label"),
                    "routed_model": r.get("model"), "floor": int(r.get("floor") or 0), "ran_model": ran,
                    "query": q or None, "has_trace": trace is not None, "has_vector": ex is not None,
                    "x": np.frombuffer(ex["x"], dtype=np.float32) if ex else None, **(lab or {"label": None})})
    return out


def seed_weight(n_real: int) -> float:
    return max(SEED_MIN_W, SEED_W * 0.5 ** (n_real / SEED_HALF_LIFE))


def retrain(*, clf: MR.Classifier | None = None, learned: list[dict] | None = None, save_to: Path | None = None,
            learn_db: Path | None = None, reason: str = "manual", now: float | None = None, **kw) -> dict:
    """Fit seed (decaying prior) + weakly labelled real turns; save the model and swap it into the router."""
    base = clf or MR.Classifier(MR.default_embed())
    texts, labels = MR.load_seed()
    R_seed = base.raw(texts)
    rows = learned if learned is not None else collect(learn_db=learn_db, now=now, **kw)
    real = [r for r in rows if r.get("label") and r.get("x") is not None and r["x"].size == R_seed.shape[1]]
    sw = seed_weight(len(real))
    R = np.concatenate([R_seed] + [r["x"][None, :] for r in real]) if real else R_seed
    y = [MR.RANK[l] for l in labels] + [MR.RANK[r["label"]] for r in real]
    w = [sw] * len(labels) + [r["weight"] for r in real]
    c = MR.Classifier(base.embed, l2=base.l2, steps=base.steps, lr=base.lr).fit_raw(R, y, w)
    counts = {lab: sum(1 for r in real if r["label"] == lab) for lab in MR.LABELS}
    c.save(Path(save_to or MR.learned_path()))
    MR.reset_shared(c)
    con = connect(learn_db)
    try:
        with con:
            con.execute("INSERT INTO retrains VALUES(?,?,?,?,?,?)", (now or time.time(), len(real), len(labels), sw,
                                                                   json.dumps(counts), reason))
    finally:
        con.close()
    return {"n_real": len(real), "n_seed": len(labels), "seed_weight": round(sw, 3), "counts": counts,
            "skipped": len([r for r in rows if r.get("label")]) - len(real)}


def last_retrain(learn_db: Path | None = None) -> dict | None:
    rows = _rows(Path(learn_db or learn_path()), "SELECT * FROM retrains ORDER BY ts DESC LIMIT 1")
    return rows[0] if rows else None


def due(now: float, n_labelled: int, learn_db: Path | None = None, *, cooldown_s: float = COOLDOWN_S,
        min_new: int = MIN_NEW) -> bool:
    """An automatic retrain is due when the cooldown has passed and enough new labelled turns exist."""
    last = last_retrain(learn_db)
    if last and now - float(last["ts"]) < cooldown_s:
        return False
    return n_labelled - (int(last["n_real"]) if last else 0) >= min_new


def _cost_if(pricing: dict, model: str, q: dict) -> float | None:
    from core import usage
    u = {"input_tokens": q.get("claude_input_tokens") or 0, "output_tokens": q.get("claude_output_tokens") or 0,
         "cache_read_input_tokens": q.get("claude_cache_read_tokens") or 0,
         "ephemeral_5m_input_tokens": q.get("claude_cache_write_5m_tokens") or 0,
         "ephemeral_1h_input_tokens": q.get("claude_cache_write_1h_tokens") or 0}
    v, _ = usage.price_request(pricing, model, u, summed=True)
    return v


def report(rows: list[dict] | None = None, *, pricing: dict | None = None, learn_db: Path | None = None,
           **kw) -> dict:
    """Shadow agreement (router label vs learned label), estimated saving, labels learned."""
    from core import usage
    rows = rows if rows is not None else collect(learn_db=learn_db, **kw)
    pricing = pricing if pricing is not None else usage.load_pricing()
    lab = [r for r in rows if r.get("label")]
    agree = sum(1 for r in lab if r["router_label"] == r["label"])
    under = sum(1 for r in lab if MR.RANK.get(r["router_label"], 1) < MR.RANK[r["label"]])
    saved, priced = 0.0, 0
    for r in rows:
        q = r.get("query") or {}
        actual, ran = q.get("claude_cost_usd"), q.get("claude_model")
        if actual is None or not ran or not r.get("routed_model") or r.get("mode") == "enforce":
            continue
        alt = _cost_if(pricing, r["routed_model"], q)
        base = _cost_if(pricing, ran, q)
        if alt is None or not base:
            continue
        saved += float(actual) * (1 - alt / base)  # scale the ledger's cost by the list-price ratio
        priced += 1
    counts = {l: sum(1 for r in lab if r["label"] == l) for l in MR.LABELS}
    reasons: dict[str, int] = {}
    for r in lab:
        key = r["reason"].split(":")[0]
        reasons[key] = reasons.get(key, 0) + 1
    return {"routed_turns": len(rows), "labelled": len(lab), "with_trace": sum(r["has_trace"] for r in rows),
            "with_vector": sum(r["has_vector"] for r in rows),
            "shadow_agreement": round(agree / len(lab), 3) if lab else None,
            "router_too_cheap": under, "floor_turns": sum(r["floor"] for r in rows),
            "est_saved_usd": round(saved, 4), "priced_turns": priced, "labels": counts, "reasons": reasons,
            "seed_weight_now": round(seed_weight(sum(1 for r in lab if r["has_vector"])), 3),
            "last_retrain": last_retrain(learn_db)}


def render(rep: dict) -> str:
    agree = rep["shadow_agreement"]
    lines = [f"Router learning: {rep['routed_turns']} routed turns, {rep['labelled']} labelled "
             f"({rep['with_trace']} with trace signals, {rep['with_vector']} with stored features)",
             f"Shadow agreement: {'n/a' if agree is None else f'{agree:.0%}'}; router picked too cheap on "
             f"{rep['router_too_cheap']}; safety floor hit on {rep['floor_turns']}",
             f"Estimated saving if enforced: ${rep['est_saved_usd']:.4f} over {rep['priced_turns']} priced turns",
             "Labels learned: " + ", ".join(f"{k} {v}" for k, v in rep["labels"].items()),
             "Why: " + (", ".join(f"{k} {v}" for k, v in rep["reasons"].items()) or "none yet"),
             f"Seed prior weight now: {rep['seed_weight_now']}"]
    lr = rep.get("last_retrain")
    lines.append(f"Last retrain: {time.strftime('%Y-%m-%d %H:%M', time.localtime(lr['ts']))} on {lr['n_real']} real "
                 f"turns ({lr['reason']})" if lr else "Last retrain: never (router uses the seed model)")
    return "\n".join(lines)


def cli(action: str, *, as_json: bool = False) -> int:
    if action == "report":
        rep = report()
        print(json.dumps(rep, default=str, indent=2) if as_json else render(rep))
        return 0
    if action == "retrain":
        res = retrain(reason="manual")
        print(json.dumps(res) if as_json else
              f"Retrained on {res['n_real']} real turns + {res['n_seed']} seed (seed weight {res['seed_weight']}); "
              f"labels {res['counts']}. Mode unchanged; enforce is never switched on automatically.")
        return 0
    raise SystemExit(f"unknown router action {action!r}")
