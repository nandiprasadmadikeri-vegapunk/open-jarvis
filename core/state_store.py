"""Owner-local operational state for goals, plans, monitors, feedback and capabilities.

Semantic memory stays in memory.db.  state.db contains structured operational records that should not be embedded as
free text by default.  Secrets and message bodies do not belong here.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from pathlib import Path

SCHEMA_VERSION = 2
TASK_STATES = ("suggested", "ready", "blocked", "active", "done", "cancelled")
GOAL_STATES = ("active", "paused", "done", "cancelled")
PLAN_STATES = ("draft", "approved", "running", "verifying", "complete", "failed", "rolled_back")
PERMISSION_MODES = ("deny", "read", "draft", "confirm", "allow")
_UNSET = object()


def _now() -> float:
    return time.time()


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _row(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    out = dict(row)
    for key in tuple(out):
        if key.endswith("_json"):
            try:
                out[key.removesuffix("_json")] = json.loads(out.pop(key))
            except (TypeError, json.JSONDecodeError):
                out[key.removesuffix("_json")] = None
    return out


class StateStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.path.parent, 0o700)
        if not self.path.exists():
            descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.close(descriptor)
        os.chmod(self.path, 0o600)
        self._init()

    def connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=5.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON")
        con.execute("PRAGMA busy_timeout=5000")
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=FULL")
        for path in (self.path, Path(f"{self.path}-wal"), Path(f"{self.path}-shm")):
            try:
                os.chmod(path, 0o600)
            except FileNotFoundError:
                pass
        return con

    def _init(self) -> None:
        con = self.connect()
        try:
            version = int(con.execute("PRAGMA user_version").fetchone()[0])
            if version > SCHEMA_VERSION:
                raise RuntimeError(f"state database schema {version} is newer than supported {SCHEMA_VERSION}")
            if version == 0:
                con.executescript(f"""
                BEGIN IMMEDIATE;
                CREATE TABLE projects (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, root TEXT NOT NULL UNIQUE,
                    objective TEXT NOT NULL DEFAULT '', focus TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'active',
                    snapshot_json TEXT NOT NULL DEFAULT '{{}}', verified_at REAL, created_at REAL NOT NULL, updated_at REAL NOT NULL
                );
                CREATE TABLE goals (
                    id TEXT PRIMARY KEY, project_id TEXT REFERENCES projects(id) ON DELETE SET NULL,
                    title TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN {GOAL_STATES}), priority INTEGER NOT NULL,
                    deadline REAL, source TEXT NOT NULL, confirmed INTEGER NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL
                );
                CREATE INDEX goals_status_priority ON goals(status, priority DESC, deadline);
                CREATE TABLE tasks (
                    id TEXT PRIMARY KEY, goal_id TEXT REFERENCES goals(id) ON DELETE SET NULL,
                    project_id TEXT REFERENCES projects(id) ON DELETE SET NULL, title TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN {TASK_STATES}), priority INTEGER NOT NULL, deadline REAL,
                    suggested INTEGER NOT NULL, evidence TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL, updated_at REAL NOT NULL
                );
                CREATE INDEX tasks_status_priority ON tasks(status, priority DESC, deadline);
                CREATE TABLE task_dependencies (
                    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                    depends_on TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                    PRIMARY KEY(task_id, depends_on), CHECK(task_id<>depends_on)
                );
                CREATE TABLE relations (
                    id TEXT PRIMARY KEY, subject TEXT NOT NULL, predicate TEXT NOT NULL, object TEXT NOT NULL,
                    confidence REAL NOT NULL, confirmed INTEGER NOT NULL, source TEXT NOT NULL,
                    project_id TEXT REFERENCES projects(id) ON DELETE SET NULL, valid_until REAL,
                    created_at REAL NOT NULL, updated_at REAL NOT NULL,
                    UNIQUE(subject, predicate, object, project_id)
                );
                CREATE TABLE feedback (
                    id TEXT PRIMARY KEY, request_hash TEXT NOT NULL DEFAULT '', kind TEXT NOT NULL, text TEXT NOT NULL,
                    durable INTEGER NOT NULL, confirmed INTEGER NOT NULL, created_at REAL NOT NULL
                );
                CREATE TABLE plans (
                    id TEXT PRIMARY KEY, objective TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN {PLAN_STATES}),
                    risk TEXT NOT NULL, approval TEXT NOT NULL DEFAULT 'pending', created_at REAL NOT NULL, updated_at REAL NOT NULL
                );
                CREATE TABLE plan_steps (
                    id TEXT PRIMARY KEY, plan_id TEXT NOT NULL REFERENCES plans(id) ON DELETE CASCADE, ordinal INTEGER NOT NULL,
                    title TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending', risk TEXT NOT NULL DEFAULT 'low',
                    requires_approval INTEGER NOT NULL DEFAULT 0, precondition TEXT NOT NULL DEFAULT '',
                    expected TEXT NOT NULL DEFAULT '', rollback TEXT NOT NULL DEFAULT '', evidence TEXT NOT NULL DEFAULT '',
                    idempotency_key TEXT NOT NULL UNIQUE, action TEXT NOT NULL DEFAULT 'manual',
                    input_json TEXT NOT NULL DEFAULT '{{}}', output_json TEXT NOT NULL DEFAULT '{{}}',
                    approved INTEGER NOT NULL DEFAULT 0, started_at REAL, executed_at REAL, completed_at REAL,
                    UNIQUE(plan_id, ordinal)
                );
                CREATE TABLE monitors (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL, target TEXT NOT NULL,
                    interval_s INTEGER NOT NULL, enabled INTEGER NOT NULL, config_json TEXT NOT NULL DEFAULT '{{}}',
                    last_hash TEXT NOT NULL DEFAULT '', last_state TEXT NOT NULL DEFAULT '', last_checked REAL,
                    next_check REAL NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL
                );
                CREATE TABLE notifications (
                    id TEXT PRIMARY KEY, monitor_id TEXT REFERENCES monitors(id) ON DELETE CASCADE,
                    state_hash TEXT NOT NULL, message TEXT NOT NULL, acknowledged INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL, UNIQUE(monitor_id, state_hash)
                );
                CREATE TABLE permissions (
                    capability TEXT PRIMARY KEY, mode TEXT NOT NULL CHECK(mode IN {PERMISSION_MODES}), updated_at REAL NOT NULL
                );
                CREATE TABLE connectors (
                    name TEXT PRIMARY KEY, mode TEXT NOT NULL, state TEXT NOT NULL, config_json TEXT NOT NULL DEFAULT '{{}}',
                    updated_at REAL NOT NULL
                );
                CREATE TABLE devices (
                    id TEXT PRIMARY KEY, adapter TEXT NOT NULL, label TEXT NOT NULL, capabilities_json TEXT NOT NULL,
                    risk TEXT NOT NULL, enabled INTEGER NOT NULL, updated_at REAL NOT NULL
                );
                CREATE TABLE meetings (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, started_at REAL NOT NULL, ended_at REAL,
                    transcript_path TEXT NOT NULL DEFAULT '', summary TEXT NOT NULL DEFAULT '', confirmed INTEGER NOT NULL DEFAULT 0,
                    retention_until REAL, created_at REAL NOT NULL
                );
                CREATE TABLE audit (
                    id INTEGER PRIMARY KEY, action TEXT NOT NULL, target TEXT NOT NULL, outcome TEXT NOT NULL,
                    risk TEXT NOT NULL, metadata_json TEXT NOT NULL DEFAULT '{{}}', created_at REAL NOT NULL
                );
                PRAGMA user_version={SCHEMA_VERSION};
                COMMIT;
                """)
            elif version == 1:
                con.executescript(f"""
                BEGIN IMMEDIATE;
                ALTER TABLE plan_steps ADD COLUMN action TEXT NOT NULL DEFAULT 'manual';
                ALTER TABLE plan_steps ADD COLUMN input_json TEXT NOT NULL DEFAULT '{{}}';
                ALTER TABLE plan_steps ADD COLUMN output_json TEXT NOT NULL DEFAULT '{{}}';
                ALTER TABLE plan_steps ADD COLUMN approved INTEGER NOT NULL DEFAULT 0;
                ALTER TABLE plan_steps ADD COLUMN started_at REAL;
                ALTER TABLE plan_steps ADD COLUMN executed_at REAL;
                ALTER TABLE plan_steps ADD COLUMN completed_at REAL;
                PRAGMA user_version={SCHEMA_VERSION};
                COMMIT;
                """)
        finally:
            con.close()

    def upsert_project(self, root: Path, *, name: str | None = None, objective: str = "", focus: str = "") -> dict:
        resolved = str(Path(root).resolve())
        now = _now()
        project_id = f"project_{uuid.uuid5(uuid.NAMESPACE_URL, resolved).hex[:12]}"
        with self.connect() as con:
            con.execute(
                "INSERT INTO projects(id,name,root,objective,focus,created_at,updated_at) VALUES(?,?,?,?,?,?,?) "
                "ON CONFLICT(root) DO UPDATE SET name=excluded.name,objective=CASE WHEN excluded.objective<>'' "
                "THEN excluded.objective ELSE projects.objective END,focus=CASE WHEN excluded.focus<>'' THEN excluded.focus "
                "ELSE projects.focus END,updated_at=excluded.updated_at",
                (project_id, name or Path(resolved).name, resolved, objective, focus, now, now),
            )
            row = con.execute("SELECT * FROM projects WHERE root=?", (resolved,)).fetchone()
            return _row(row)

    def projects(self) -> list[dict]:
        with self.connect() as con:
            return [_row(row) for row in con.execute("SELECT * FROM projects ORDER BY updated_at DESC")]

    def set_project_snapshot(self, project_id: str, snapshot: dict, *, verified_at: float | None = None) -> dict:
        now = _now()
        with self.connect() as con:
            con.execute(
                "UPDATE projects SET snapshot_json=?,verified_at=?,updated_at=? WHERE id=?",
                (_json(snapshot), verified_at or now, now, project_id),
            )
            return _row(con.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone())

    def add_goal(self, title: str, *, project_id: str | None = None, priority: int = 50,
                 deadline: float | None = None, source: str = "owner", confirmed: bool = True) -> dict:
        if not title.strip():
            raise ValueError("goal title is required")
        now, goal_id = _now(), _id("goal")
        with self.connect() as con:
            con.execute(
                "INSERT INTO goals VALUES(?,?,?,?,?,?,?,?,?,?)",
                (goal_id, project_id, title.strip(), "active", max(0, min(100, priority)), deadline,
                 source, int(confirmed), now, now),
            )
            return _row(con.execute("SELECT * FROM goals WHERE id=?", (goal_id,)).fetchone())

    def goals(self, *, active_only: bool = True) -> list[dict]:
        where = "WHERE status='active'" if active_only else ""
        with self.connect() as con:
            return [_row(row) for row in con.execute(
                f"SELECT * FROM goals {where} ORDER BY priority DESC,deadline IS NULL,deadline,updated_at DESC"
            )]

    def add_task(self, title: str, *, goal_id: str | None = None, project_id: str | None = None,
                 priority: int = 50, deadline: float | None = None, suggested: bool = False) -> dict:
        if not title.strip():
            raise ValueError("task title is required")
        now, task_id = _now(), _id("task")
        status = "suggested" if suggested else "ready"
        with self.connect() as con:
            con.execute(
                "INSERT INTO tasks VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (task_id, goal_id, project_id, title.strip(), status, max(0, min(100, priority)), deadline,
                 int(suggested), "", now, now),
            )
            return _row(con.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone())

    def tasks(self, *, include_done: bool = False) -> list[dict]:
        where = "" if include_done else "WHERE status NOT IN ('done','cancelled')"
        with self.connect() as con:
            return [_row(row) for row in con.execute(
                f"SELECT * FROM tasks {where} ORDER BY priority DESC,deadline IS NULL,deadline,updated_at DESC"
            )]

    def add_dependency(self, task_id: str, depends_on: str) -> None:
        if task_id == depends_on:
            raise ValueError("a task cannot depend on itself")
        with self.connect() as con:
            # Adding task->dependency is invalid when dependency already reaches task.
            cycle = con.execute(
                "WITH RECURSIVE reach(id) AS (SELECT depends_on FROM task_dependencies WHERE task_id=? "
                "UNION SELECT d.depends_on FROM task_dependencies d JOIN reach r ON d.task_id=r.id) "
                "SELECT 1 FROM reach WHERE id=?", (depends_on, task_id),
            ).fetchone()
            if cycle:
                raise ValueError("task dependency cycle")
            con.execute("INSERT OR IGNORE INTO task_dependencies(task_id,depends_on) VALUES(?,?)", (task_id, depends_on))

    def update_task(self, task_id: str, *, status: str, evidence: str = "") -> dict:
        if status not in TASK_STATES:
            raise ValueError("invalid task status")
        if status == "done" and not evidence.strip():
            raise ValueError("completion evidence is required")
        with self.connect() as con:
            con.execute("UPDATE tasks SET status=?,evidence=?,updated_at=? WHERE id=?",
                        (status, evidence.strip(), _now(), task_id))
            return _row(con.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone())

    def next_task(self, project_id: str | None = None) -> dict | None:
        scope = "AND t.project_id=?" if project_id else ""
        args = [project_id] if project_id else []
        with self.connect() as con:
            row = con.execute(
                "SELECT t.* FROM tasks t WHERE t.status='ready' " + scope +
                " AND NOT EXISTS (SELECT 1 FROM task_dependencies d JOIN tasks b ON b.id=d.depends_on "
                "WHERE d.task_id=t.id AND b.status<>'done') "
                "ORDER BY t.priority DESC,t.deadline IS NULL,t.deadline,t.created_at LIMIT 1", args,
            ).fetchone()
            return _row(row)

    def add_relation(self, subject: str, predicate: str, object_: str, *, confidence: float = 1.0,
                     confirmed: bool = True, source: str = "owner", project_id: str | None = None,
                     valid_until: float | None = None) -> dict:
        now, relation_id = _now(), _id("relation")
        with self.connect() as con:
            con.execute(
                "INSERT INTO relations VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(subject,predicate,object,project_id) "
                "DO UPDATE SET confidence=excluded.confidence,confirmed=excluded.confirmed,source=excluded.source,"
                "valid_until=excluded.valid_until,updated_at=excluded.updated_at",
                (relation_id, subject.strip(), predicate.strip(), object_.strip(), max(0.0, min(1.0, confidence)),
                 int(confirmed), source, project_id, valid_until, now, now),
            )
            return _row(con.execute(
                "SELECT * FROM relations WHERE subject=? AND predicate=? AND object=? AND project_id IS ?",
                (subject.strip(), predicate.strip(), object_.strip(), project_id),
            ).fetchone())

    def relations(self, query: str = "") -> list[dict]:
        with self.connect() as con:
            if query:
                like = f"%{query.casefold()}%"
                rows = con.execute(
                    "SELECT * FROM relations WHERE lower(subject) LIKE ? OR lower(predicate) LIKE ? OR lower(object) LIKE ? "
                    "ORDER BY confirmed DESC,confidence DESC,updated_at DESC", (like, like, like),
                )
            else:
                rows = con.execute("SELECT * FROM relations ORDER BY confirmed DESC,confidence DESC,updated_at DESC")
            return [_row(row) for row in rows]

    def add_feedback(self, kind: str, text: str, *, request_hash: str = "", durable: bool = False,
                     confirmed: bool = False) -> dict:
        if kind not in {"correction", "style", "negative", "positive", "exclusion"} or not text.strip():
            raise ValueError("invalid feedback")
        feedback_id = _id("feedback")
        with self.connect() as con:
            con.execute("INSERT INTO feedback VALUES(?,?,?,?,?,?,?)",
                        (feedback_id, request_hash, kind, text.strip(), int(durable), int(confirmed), _now()))
            return _row(con.execute("SELECT * FROM feedback WHERE id=?", (feedback_id,)).fetchone())

    def feedback(self, limit: int = 50) -> list[dict]:
        with self.connect() as con:
            return [_row(row) for row in con.execute("SELECT * FROM feedback ORDER BY created_at DESC LIMIT ?", (limit,))]

    def create_plan(self, objective: str, *, risk: str = "low") -> dict:
        if risk not in {"low", "medium", "high", "irreversible"} or not objective.strip():
            raise ValueError("invalid plan")
        plan_id, now = _id("plan"), _now()
        with self.connect() as con:
            con.execute("INSERT INTO plans VALUES(?,?,?,?,?,?,?)",
                        (plan_id, objective.strip(), "draft", risk, "pending", now, now))
            return _row(con.execute("SELECT * FROM plans WHERE id=?", (plan_id,)).fetchone())

    def add_plan_step(self, plan_id: str, title: str, *, risk: str = "low", requires_approval: bool = False,
                      precondition: str = "", expected: str = "", rollback: str = "", action: str = "manual",
                      inputs: dict | None = None) -> dict:
        if risk not in {"low", "medium", "high", "irreversible"} or not title.strip():
            raise ValueError("invalid plan step")
        action = action.strip() or "manual"
        with self.connect() as con:
            ordinal = int(con.execute("SELECT coalesce(max(ordinal),0)+1 FROM plan_steps WHERE plan_id=?",
                                      (plan_id,)).fetchone()[0])
            step_id = _id("step")
            idem = uuid.uuid5(uuid.NAMESPACE_URL, f"{plan_id}:{ordinal}:{title}").hex
            con.execute(
                "INSERT INTO plan_steps(id,plan_id,ordinal,title,risk,requires_approval,precondition,expected,rollback,"
                "idempotency_key,action,input_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (step_id, plan_id, ordinal, title.strip(), risk, int(requires_approval), precondition, expected,
                 rollback, idem, action, _json(inputs or {})),
            )
            return _row(con.execute("SELECT * FROM plan_steps WHERE id=?", (step_id,)).fetchone())

    def plan(self, plan_id: str) -> dict | None:
        with self.connect() as con:
            plan = _row(con.execute("SELECT * FROM plans WHERE id=?", (plan_id,)).fetchone())
            if not plan:
                return None
            plan["steps"] = [_row(row) for row in con.execute(
                "SELECT * FROM plan_steps WHERE plan_id=? ORDER BY ordinal", (plan_id,)
            )]
            return plan

    def set_plan_status(self, plan_id: str, status: str, *, approval: str | None = None) -> dict:
        if status not in PLAN_STATES:
            raise ValueError("invalid plan status")
        with self.connect() as con:
            if approval is None:
                con.execute("UPDATE plans SET status=?,updated_at=? WHERE id=?", (status, _now(), plan_id))
            else:
                con.execute("UPDATE plans SET status=?,approval=?,updated_at=? WHERE id=?",
                            (status, approval, _now(), plan_id))
            row = con.execute("SELECT * FROM plans WHERE id=?", (plan_id,)).fetchone()
            if not row:
                raise ValueError("unknown plan")
            return _row(row)

    def approve_plan(self, plan_id: str) -> dict:
        plan = self.plan(plan_id)
        if not plan:
            raise ValueError("unknown plan")
        if not plan["steps"]:
            raise ValueError("a plan with no steps cannot be approved")
        return self.set_plan_status(plan_id, "approved", approval="approved")

    def approve_plan_step(self, step_id: str) -> dict:
        with self.connect() as con:
            con.execute("UPDATE plan_steps SET approved=1 WHERE id=?", (step_id,))
            row = con.execute("SELECT * FROM plan_steps WHERE id=?", (step_id,)).fetchone()
            if not row:
                raise ValueError("unknown plan step")
            return _row(row)

    def update_plan_step(self, step_id: str, *, status: str, evidence: str | None = None,
                         output=_UNSET) -> dict:
        if status not in {"pending", "running", "verifying", "complete", "failed", "rolled_back"}:
            raise ValueError("invalid plan step status")
        now = _now()
        assignments, args = ["status=?"], [status]
        if evidence is not None:
            assignments.append("evidence=?")
            args.append(str(evidence)[:4000])
        if output is not _UNSET:
            assignments.extend(["output_json=?", "executed_at=coalesce(executed_at,?)"])
            args.extend([_json(output), now])
        if status == "running":
            assignments.append("started_at=coalesce(started_at,?)")
            args.append(now)
        if status in {"complete", "failed", "rolled_back"}:
            assignments.append("completed_at=?")
            args.append(now)
        args.append(step_id)
        with self.connect() as con:
            con.execute(f"UPDATE plan_steps SET {','.join(assignments)} WHERE id=?", args)
            row = con.execute("SELECT * FROM plan_steps WHERE id=?", (step_id,)).fetchone()
            if not row:
                raise ValueError("unknown plan step")
            return _row(row)

    def add_monitor(self, name: str, kind: str, target: str, *, interval_s: int = 60,
                    config: dict | None = None, enabled: bool = True) -> dict:
        if kind not in {"file", "git", "service", "task", "calendar"}:
            raise ValueError("unsupported monitor kind")
        now, monitor_id = _now(), _id("monitor")
        with self.connect() as con:
            con.execute("INSERT INTO monitors VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (monitor_id, name.strip(), kind, target, max(10, interval_s), int(enabled), _json(config or {}),
                         "", "", None, now, now, now))
            return _row(con.execute("SELECT * FROM monitors WHERE id=?", (monitor_id,)).fetchone())

    def monitors(self, *, due_only: bool = False) -> list[dict]:
        where = "WHERE enabled=1 AND next_check<=?" if due_only else ""
        args = (_now(),) if due_only else ()
        with self.connect() as con:
            return [_row(row) for row in con.execute(f"SELECT * FROM monitors {where} ORDER BY next_check", args)]

    def record_monitor(self, monitor_id: str, *, state_hash: str, state: str, message: str = "") -> bool:
        now = _now()
        with self.connect() as con:
            row = con.execute("SELECT * FROM monitors WHERE id=?", (monitor_id,)).fetchone()
            if not row:
                raise ValueError("unknown monitor")
            changed = bool(row["last_hash"] and row["last_hash"] != state_hash)
            con.execute("UPDATE monitors SET last_hash=?,last_state=?,last_checked=?,next_check=?,updated_at=? WHERE id=?",
                        (state_hash, state, now, now + row["interval_s"], now, monitor_id))
            if changed and message:
                con.execute("INSERT OR IGNORE INTO notifications VALUES(?,?,?,?,?,?)",
                            (_id("notice"), monitor_id, state_hash, message, 0, now))
            return changed

    def notifications(self, *, unacknowledged: bool = True) -> list[dict]:
        where = "WHERE acknowledged=0" if unacknowledged else ""
        with self.connect() as con:
            return [_row(row) for row in con.execute(
                f"SELECT * FROM notifications {where} ORDER BY created_at DESC"
            )]

    def acknowledge_notification(self, notification_id: str) -> None:
        with self.connect() as con:
            con.execute("UPDATE notifications SET acknowledged=1 WHERE id=?", (notification_id,))

    def set_permission(self, capability: str, mode: str) -> dict:
        if mode not in PERMISSION_MODES:
            raise ValueError("invalid permission mode")
        with self.connect() as con:
            con.execute("INSERT INTO permissions VALUES(?,?,?) ON CONFLICT(capability) DO UPDATE SET "
                        "mode=excluded.mode,updated_at=excluded.updated_at", (capability, mode, _now()))
            return _row(con.execute("SELECT * FROM permissions WHERE capability=?", (capability,)).fetchone())

    def permission(self, capability: str, default: str = "deny") -> str:
        with self.connect() as con:
            row = con.execute("SELECT mode FROM permissions WHERE capability=?", (capability,)).fetchone()
            return str(row[0]) if row else default

    def permissions(self) -> list[dict]:
        with self.connect() as con:
            return [_row(row) for row in con.execute("SELECT * FROM permissions ORDER BY capability")]

    def record_audit(self, action: str, target: str, outcome: str, *, risk: str = "low", metadata: dict | None = None) -> None:
        with self.connect() as con:
            con.execute("INSERT INTO audit(action,target,outcome,risk,metadata_json,created_at) VALUES(?,?,?,?,?,?)",
                        (action, target, outcome, risk, _json(metadata or {}), _now()))

    def briefing(self) -> dict:
        now = _now()
        goals = self.goals()[:5]
        tasks = self.tasks()[:10]
        next_task = self.next_task()
        overdue = [task for task in tasks if task.get("deadline") and task["deadline"] < now]
        return {
            "generated_at": now, "goals": goals, "next_task": next_task, "overdue": overdue,
            "notifications": self.notifications()[:10],
        }

    def stats(self) -> dict:
        with self.connect() as con:
            count = lambda table: int(con.execute(f"SELECT count(*) FROM {table}").fetchone()[0])
            return {name: count(name) for name in (
                "projects", "goals", "tasks", "relations", "feedback", "plans", "plan_steps", "monitors",
                "notifications", "permissions", "connectors", "devices", "meetings", "audit",
            )}

