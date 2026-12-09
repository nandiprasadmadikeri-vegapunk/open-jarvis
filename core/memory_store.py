"""Transactional, local-only storage for Jarvis memory and conversation history.

SQLite is canonical. FTS rows are committed with their source records, while embeddings are a rebuildable cache
filled by ``core.retrieval``. The legacy memory.jsonl file is imported once and then left untouched for rollback.
Every operation opens its own connection so background indexing and prompt retrieval can safely use worker threads.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Iterable

SCHEMA_VERSION = 1
DEFAULT_RETENTION_DAYS = 90
EMBED_MODEL = "all-MiniLM-L6-v2:384:v1"
CHUNK_PROFILE = "sentence-overlap-v2:target=80:max=108:overlap=28"
CHUNK_TARGET_WORDS = 80
CHUNK_MAX_WORDS = 108
CHUNK_OVERLAP_WORDS = 28
KINDS = (
    "note", "preference", "communication_preference", "interest", "project", "priority", "decision",
    "constraint", "fact", "task",
)
ACTIVE = "active"
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_WORD_SPAN = re.compile(r"\S+", re.UNICODE)
_SENTENCE_END = re.compile(r"[.!?](?:[\"'’”\)\]]*)$")
_SPACE = re.compile(r"\s+")
_SECRET = re.compile(
    r"(?is)(-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:password|passwd|api[_ -]?key|access[_ -]?token|secret)\s*[:=]"
    r"\s*\S+|\bsk[-_][A-Za-z0-9_-]{12,})"
)
_FTS_STOP = {
    "a", "an", "and", "are", "at", "be", "can", "did", "do", "for", "from", "how", "i", "in", "is",
    "it", "me", "my", "of", "on", "or", "that", "the", "this", "to", "was", "what", "when", "where",
    "which", "who", "with", "you",
    "response", "responses", "should",
}


def _canonical(text: str) -> str:
    return _SPACE.sub(" ", text.strip().casefold())


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _record(row: sqlite3.Row) -> dict:
    out = dict(row)
    if "created_at" in out:
        out["created"] = out["created_at"]
    out.pop("canonical_text", None)
    return out


def _fts_query(query: str) -> str:
    """Build FTS syntax only from word tokens. Raw user operators never reach MATCH."""
    terms = []
    for term in _WORD.findall(query.casefold()):
        if len(term) > 1 and term not in _FTS_STOP and term not in terms:
            terms.append(term)
    return " OR ".join(f'"{term}"' for term in terms[:24])


def _chunks(
    text: str, *, words: int = CHUNK_TARGET_WORDS, overlap: int = CHUNK_OVERLAP_WORDS,
    max_words: int | None = None,
) -> list[str]:
    """Sentence-aware sliding windows with an exact shared word boundary.

    MiniLM truncates at 256 wordpieces. An 80-word target leaves room for wordpiece expansion, while a 28-word
    overlap keeps relationships that cross a window boundary together. Paragraph or sentence endings near the
    target are preferred, but an oversized sentence always falls back to a bounded word window.
    """
    spans = list(_WORD_SPAN.finditer(text))
    if not spans:
        return []
    target = max(2, int(words))
    shared = max(0, min(int(overlap), target - 1))
    default_ceiling = CHUNK_MAX_WORDS if (
        target == CHUNK_TARGET_WORDS and shared == CHUNK_OVERLAP_WORDS
    ) else target + shared
    ceiling = max(target, int(max_words) if max_words is not None else default_ceiling)

    def clean(start: int, end: int) -> str:
        raw = text[spans[start].start():spans[end - 1].end()]
        return _SPACE.sub(" ", raw).strip()

    def boundary_after(end: int) -> bool:
        if end >= len(spans):
            return True
        gap = text[spans[end - 1].end():spans[end].start()]
        return "\n" in gap or bool(_SENTENCE_END.search(spans[end - 1].group(0)))

    if len(spans) <= ceiling:
        return [clean(0, len(spans))]

    result: list[str] = []
    start = 0
    while start < len(spans):
        hard_end = min(len(spans), start + ceiling)
        if hard_end == len(spans):
            end = hard_end
        else:
            preferred = min(hard_end, start + target)
            minimum = min(hard_end, start + max(shared + 1, target - shared))
            candidates = [end for end in range(minimum, hard_end + 1) if boundary_after(end)]
            end = min(candidates, key=lambda value: (abs(value - preferred), -value)) if candidates else preferred
            # Do not choose a late sentence boundary that leaves a nearly overlap-only tail.
            if len(spans) - end <= max(8, shared // 2) and preferred < end:
                end = preferred
        result.append(clean(start, end))
        if end >= len(spans):
            break
        start = max(start + 1, end - shared)
    return result


class MemoryStore:
    def __init__(self, path: Path, *, legacy_path: Path | None = None):
        self.path = Path(path)
        self.legacy_path = Path(legacy_path) if legacy_path else None
        self._prepare_file()
        self._init_schema()
        self._ensure_chunk_profile()
        if self.legacy_path is not None:
            self.migrate_legacy(self.legacy_path)

    def _prepare_file(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.path.parent, 0o700)
        if not self.path.exists():
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.close(fd)
        os.chmod(self.path, 0o600)

    def _secure_files(self) -> None:
        for path in (self.path, Path(str(self.path) + "-wal"), Path(str(self.path) + "-shm")):
            try:
                os.chmod(path, 0o600)
            except FileNotFoundError:
                pass

    def connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=5.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON")
        con.execute("PRAGMA busy_timeout=5000")
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=FULL")
        con.execute("PRAGMA wal_autocheckpoint=1000")
        self._secure_files()
        return con

    def _init_schema(self) -> None:
        con = self.connect()
        try:
            version = int(con.execute("PRAGMA user_version").fetchone()[0])
            if version > SCHEMA_VERSION:
                raise RuntimeError(f"memory database schema {version} is newer than supported {SCHEMA_VERSION}")
            if version == 0:
                con.executescript(f"""
                BEGIN IMMEDIATE;
                CREATE TABLE schema_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    root TEXT NOT NULL UNIQUE,
                    aliases_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'active',
                    priority INTEGER NOT NULL DEFAULT 0 CHECK(priority BETWEEN 0 AND 100),
                    goal TEXT,
                    current_focus TEXT,
                    deadline REAL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    last_seen_at REAL
                );
                CREATE TABLE turns (
                    id INTEGER PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    turn_id TEXT NOT NULL,
                    user_text TEXT NOT NULL,
                    assistant_text TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    source TEXT NOT NULL,
                    workspace TEXT,
                    project_id TEXT REFERENCES projects(id),
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    UNIQUE(session_id, turn_id)
                );
                CREATE TABLE memories (
                    id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    canonical_text TEXT NOT NULL,
                    subject_key TEXT NOT NULL DEFAULT '',
                    kind TEXT NOT NULL,
                    source TEXT NOT NULL,
                    project_scope TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'active'
                        CHECK(status IN ('active', 'superseded', 'disputed')),
                    importance INTEGER NOT NULL DEFAULT 50 CHECK(importance BETWEEN 0 AND 100),
                    confidence REAL NOT NULL DEFAULT 1.0 CHECK(confidence BETWEEN 0 AND 1),
                    confirmed INTEGER NOT NULL DEFAULT 1 CHECK(confirmed IN (0, 1)),
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    valid_from REAL,
                    valid_until REAL,
                    source_turn_row INTEGER REFERENCES turns(id) ON DELETE SET NULL,
                    supersedes_id TEXT REFERENCES memories(id)
                );
                CREATE INDEX memories_active_kind ON memories(status, kind, updated_at DESC);
                CREATE INDEX memories_scope ON memories(project_scope, status);
                CREATE TABLE documents (
                    id INTEGER PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    path TEXT NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    size INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    indexed_at REAL NOT NULL,
                    UNIQUE(project_id, path)
                );
                CREATE TABLE chunks (
                    id INTEGER PRIMARY KEY,
                    source_type TEXT NOT NULL CHECK(source_type IN ('memory', 'turn-user', 'turn-assistant', 'document')),
                    source_key TEXT NOT NULL,
                    memory_id TEXT REFERENCES memories(id) ON DELETE CASCADE,
                    turn_row_id INTEGER REFERENCES turns(id) ON DELETE CASCADE,
                    document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
                    project_id TEXT REFERENCES projects(id),
                    heading TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    authority REAL NOT NULL CHECK(authority BETWEEN 0 AND 1.5),
                    importance INTEGER NOT NULL DEFAULT 0 CHECK(importance BETWEEN 0 AND 100),
                    created_at REAL NOT NULL,
                    UNIQUE(source_type, source_key, content_hash)
                );
                CREATE INDEX chunks_source ON chunks(source_type, source_key);
                CREATE INDEX chunks_project ON chunks(project_id, created_at DESC);
                CREATE VIRTUAL TABLE chunks_fts USING fts5(
                    heading, text, content='chunks', content_rowid='id',
                    tokenize='unicode61 remove_diacritics 2'
                );
                CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
                    INSERT INTO chunks_fts(rowid, heading, text) VALUES (new.id, new.heading, new.text);
                END;
                CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, heading, text)
                    VALUES ('delete', old.id, old.heading, old.text);
                END;
                CREATE TRIGGER chunks_au AFTER UPDATE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, heading, text)
                    VALUES ('delete', old.id, old.heading, old.text);
                    INSERT INTO chunks_fts(rowid, heading, text) VALUES (new.id, new.heading, new.text);
                END;
                CREATE TABLE embeddings (
                    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
                    model_id TEXT NOT NULL,
                    dimensions INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    vector BLOB NOT NULL
                );
                CREATE TABLE memory_events (
                    id INTEGER PRIMARY KEY,
                    memory_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    happened_at REAL NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{{}}'
                );
                INSERT INTO schema_meta(key, value) VALUES ('index_generation', '0');
                INSERT INTO schema_meta(key, value) VALUES ('chunk_profile', '{CHUNK_PROFILE}');
                PRAGMA user_version={SCHEMA_VERSION};
                COMMIT;
                """)
        finally:
            con.close()
            self._secure_files()

    @staticmethod
    def _meta(con: sqlite3.Connection, key: str) -> str | None:
        row = con.execute("SELECT value FROM schema_meta WHERE key=?", (key,)).fetchone()
        return str(row[0]) if row else None

    @staticmethod
    def _set_meta(con: sqlite3.Connection, key: str, value: str) -> None:
        con.execute(
            "INSERT INTO schema_meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )

    @staticmethod
    def _bump(con: sqlite3.Connection) -> None:
        con.execute("UPDATE schema_meta SET value=CAST(value AS INTEGER)+1 WHERE key='index_generation'")

    @staticmethod
    def _insert_chunks(
        con: sqlite3.Connection, *, source_type: str, source_prefix: str, text: str,
        memory_id: str | None = None, turn_row_id: int | None = None, document_id: int | None = None,
        project_id: str | None = None, heading: str = "", authority: float, importance: int = 0,
        created_at: float,
    ) -> int:
        count = 0
        for number, chunk in enumerate(_chunks(text)):
            con.execute(
                "INSERT INTO chunks(source_type,source_key,memory_id,turn_row_id,document_id,project_id,heading,text,"
                "content_hash,authority,importance,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (source_type, f"{source_prefix}:{number}", memory_id, turn_row_id, document_id, project_id,
                 heading, chunk, _hash(chunk), authority, max(0, min(100, importance)), created_at),
            )
            count += 1
        return count

    def _ensure_chunk_profile(self) -> None:
        """Transactionally rebuild canonical sources when the overlap strategy changes.

        Embeddings cascade with their old chunks. Project documents are rebuilt from the current allowlisted files
        by the normal background warmup; durable memories and unexpired turns are reconstructed immediately.
        """
        con = self.connect()
        try:
            if self._meta(con, "chunk_profile") == CHUNK_PROFILE:
                return
            con.execute("BEGIN IMMEDIATE")
            con.execute("DELETE FROM chunks")
            con.execute("DELETE FROM documents")
            for row in con.execute("SELECT * FROM memories WHERE status='active'").fetchall():
                project_id = row["project_scope"] if row["project_scope"] and con.execute(
                    "SELECT 1 FROM projects WHERE id=?", (row["project_scope"],)
                ).fetchone() else None
                self._insert_chunks(
                    con, source_type="memory", source_prefix=f"memory:{row['id']}", text=row["text"],
                    memory_id=row["id"], project_id=project_id, heading=row["kind"],
                    authority=1.25 if row["confirmed"] else 0.5, importance=row["importance"],
                    created_at=row["created_at"],
                )
            for row in con.execute("SELECT * FROM turns WHERE expires_at>?", (time.time(),)).fetchall():
                for role, text, authority in (
                    ("turn-user", row["user_text"], 1.10),
                    ("turn-assistant", row["assistant_text"], 0.75),
                ):
                    self._insert_chunks(
                        con, source_type=role,
                        source_prefix=f"turn:{row['session_id']}:{row['turn_id']}:{role}", text=text,
                        turn_row_id=row["id"], project_id=row["project_id"],
                        heading=role.removeprefix("turn-"), authority=authority, created_at=row["created_at"],
                    )
            self._set_meta(con, "chunk_profile", CHUNK_PROFILE)
            self._bump(con)
            con.commit()
        except BaseException:
            con.rollback()
            raise
        finally:
            con.close()
            self._secure_files()

    def generation(self) -> int:
        with self.connect() as con:
            return int(self._meta(con, "index_generation") or 0)

    def migrate_legacy(self, path: Path) -> dict:
        try:
            raw = Path(path).read_bytes()
        except OSError:
            return {"imported": 0, "skipped": 0, "reason": "missing"}
        digest = hashlib.sha256(raw).hexdigest()
        con = self.connect()
        imported = skipped = 0
        try:
            previous = self._meta(con, "legacy_import_sha256")
            if previous == digest:
                return {"imported": 0, "skipped": 0, "reason": "already imported"}
            if previous is not None:
                return {"imported": 0, "skipped": 0, "reason": "legacy file changed after import"}
            con.execute("BEGIN IMMEDIATE")
            for line in raw.decode("utf-8", "replace").splitlines():
                try:
                    item = json.loads(line)
                    text = str(item["text"]).strip()
                    rid = str(item["id"])
                    if not text or not rid:
                        raise ValueError
                except (ValueError, TypeError, KeyError, json.JSONDecodeError):
                    skipped += 1
                    continue
                kind = str(item.get("kind", "note"))
                if kind not in KINDS:
                    kind = "note"
                created = float(item.get("created") or time.time())
                source = str(item.get("source") or "legacy")
                if con.execute("SELECT 1 FROM memories WHERE id=?", (rid,)).fetchone():
                    continue
                self._insert_memory(con, rid, text, source, kind, created=created)
                imported += 1
            self._set_meta(con, "legacy_import_sha256", digest)
            self._set_meta(con, "legacy_import_count", str(imported))
            self._bump(con)
            con.commit()
            return {"imported": imported, "skipped": skipped, "reason": "ok"}
        except BaseException:
            con.rollback()
            raise
        finally:
            con.close()
            self._secure_files()

    def _insert_memory(
        self, con: sqlite3.Connection, rid: str, text: str, source: str, kind: str, *, project_scope: str = "",
        importance: int = 50, confidence: float = 1.0, confirmed: bool = True, subject_key: str = "",
        created: float | None = None, valid_until: float | None = None, supersedes_id: str | None = None,
    ) -> None:
        now = time.time() if created is None else float(created)
        con.execute(
            "INSERT INTO memories(id,text,canonical_text,subject_key,kind,source,project_scope,importance,confidence,"
            "confirmed,created_at,updated_at,valid_from,valid_until,supersedes_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (rid, text.strip(), _canonical(text), subject_key, kind, source, project_scope, max(0, min(100, importance)),
             max(0.0, min(1.0, confidence)), int(confirmed), now, now, now, valid_until, supersedes_id),
        )
        project_id = project_scope if project_scope and con.execute(
            "SELECT 1 FROM projects WHERE id=?", (project_scope,)
        ).fetchone() else None
        authority = 1.25 if confirmed else 0.5
        self._insert_chunks(
            con, source_type="memory", source_prefix=f"memory:{rid}", text=text, memory_id=rid,
            project_id=project_id, heading=kind, authority=authority, importance=importance, created_at=now,
        )

    def add_memory(
        self, text: str, source: str, kind: str = "note", *, project_scope: str = "", importance: int = 50,
        confidence: float = 1.0, confirmed: bool = True, subject_key: str = "", valid_until: float | None = None,
        supersedes_id: str | None = None, record_id: str | None = None,
    ) -> dict:
        text = text.strip()
        if not text or kind not in KINDS:
            raise ValueError("invalid memory")
        con = self.connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            rid = record_id or uuid.uuid4().hex[:12]
            existing = con.execute(
                "SELECT * FROM memories WHERE kind=? AND canonical_text=? AND project_scope=? AND status='active'",
                (kind, _canonical(text), project_scope),
            ).fetchone()
            if existing:
                con.rollback()
                return _record(existing)
            if supersedes_id:
                old = con.execute("SELECT id FROM memories WHERE id=? AND status='active'", (supersedes_id,)).fetchone()
                if not old:
                    raise ValueError("memory to supersede is not active")
                con.execute("UPDATE memories SET status='superseded',updated_at=? WHERE id=?", (time.time(), supersedes_id))
                con.execute("DELETE FROM chunks WHERE memory_id=?", (supersedes_id,))
                con.execute(
                    "INSERT INTO memory_events(memory_id,action,happened_at,metadata_json) VALUES (?,?,?,?)",
                    (supersedes_id, "superseded", time.time(), json.dumps({"replacement": rid})),
                )
            self._insert_memory(
                con, rid, text, source, kind, project_scope=project_scope, importance=importance,
                confidence=confidence, confirmed=confirmed, subject_key=subject_key, valid_until=valid_until,
                supersedes_id=supersedes_id,
            )
            con.execute(
                "INSERT INTO memory_events(memory_id,action,happened_at,metadata_json) VALUES (?,?,?,?)",
                (rid, "created", time.time(), json.dumps({"kind": kind, "confirmed": bool(confirmed)})),
            )
            self._bump(con)
            row = con.execute("SELECT * FROM memories WHERE id=?", (rid,)).fetchone()
            con.commit()
            return _record(row)
        except BaseException:
            con.rollback()
            raise
        finally:
            con.close()
            self._secure_files()

    def load_memories(self, *, active_only: bool = True, kinds: Iterable[str] | None = None,
                      confirmed_only: bool = True) -> list[dict]:
        where, args = [], []
        if active_only:
            where.append("status='active' AND (valid_until IS NULL OR valid_until>?)")
            args.append(time.time())
        if confirmed_only:
            where.append("confirmed=1")
        if kinds:
            values = tuple(kinds)
            where.append("kind IN (" + ",".join("?" for _ in values) + ")")
            args.extend(values)
        sql = "SELECT * FROM memories" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY created_at"
        with self.connect() as con:
            return [_record(r) for r in con.execute(sql, args)]

    def memory(self, rid: str) -> dict | None:
        with self.connect() as con:
            row = con.execute("SELECT * FROM memories WHERE id=?", (rid,)).fetchone()
            return _record(row) if row else None

    def search_memories(self, query: str, limit: int = 5) -> list[dict]:
        if rid := self.memory(query.strip()):
            return [rid]
        match = _fts_query(query)
        if not match:
            return []
        with self.connect() as con:
            rows = con.execute(
                "SELECT DISTINCT m.*, bm25(chunks_fts) AS rank FROM chunks_fts "
                "JOIN chunks c ON c.id=chunks_fts.rowid JOIN memories m ON m.id=c.memory_id "
                "WHERE chunks_fts MATCH ? AND m.status='active' AND m.confirmed=1 "
                "AND (m.valid_until IS NULL OR m.valid_until>?) "
                "ORDER BY rank, m.updated_at DESC LIMIT ?",
                (match, time.time(), limit),
            ).fetchall()
            return [_record(r) for r in rows]

    def forget(self, rid: str) -> dict | None:
        con = self.connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute("SELECT * FROM memories WHERE id=?", (rid,)).fetchone()
            if not row:
                con.rollback()
                return None
            result = _record(row)
            con.execute("DELETE FROM memories WHERE id=?", (rid,))
            con.execute(
                "INSERT INTO memory_events(memory_id,action,happened_at,metadata_json) VALUES (?,?,?,?)",
                (rid, "forgotten", time.time(), "{}"),
            )
            self._bump(con)
            con.commit()
            return result
        except BaseException:
            con.rollback()
            raise
        finally:
            con.close()
            self._secure_files()

    def ensure_project(self, root: Path, *, name: str | None = None) -> dict:
        root = Path(root).resolve()
        now = time.time()
        pid = hashlib.sha256(str(root).encode()).hexdigest()[:12]
        con = self.connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            con.execute(
                "INSERT INTO projects(id,name,root,created_at,updated_at,last_seen_at) VALUES (?,?,?,?,?,?) "
                "ON CONFLICT(root) DO UPDATE SET last_seen_at=excluded.last_seen_at",
                (pid, name or root.name, str(root), now, now, now),
            )
            row = con.execute("SELECT * FROM projects WHERE root=?", (str(root),)).fetchone()
            con.commit()
            return dict(row)
        finally:
            con.close()
            self._secure_files()

    def project_for_workspace(self, workspace: str, roots: Iterable[str | Path]) -> dict | None:
        try:
            here = Path(workspace).resolve()
        except (OSError, TypeError, ValueError):
            return None
        matches = []
        for raw in roots:
            try:
                root = Path(raw).resolve()
                if here == root or root in here.parents:
                    matches.append(root)
            except (OSError, TypeError, ValueError):
                continue
        return self.ensure_project(max(matches, key=lambda p: len(p.parts))) if matches else None

    def projects(self) -> list[dict]:
        with self.connect() as con:
            return [dict(r) for r in con.execute("SELECT * FROM projects ORDER BY priority DESC,last_seen_at DESC,name")]

    def sync_project_documents(self, root: Path, project_id: str) -> dict:
        """Index a conservative set of project-owned documentation and manifests.

        Source code, dotfiles, dependencies, generated folders, symlinks, and environment files are outside this
        automatic allowlist. Claude can inspect live source with its normal tools when current code matters.
        """
        root = Path(root).resolve()
        names = {
            "HANDOFF.md", "JARVIS_NOTES.md", "README.md", "README.markdown", "package.json", "pyproject.toml",
        }
        prefixes = ("docs/", "config/")
        current: dict[str, tuple[Path, os.stat_result, str]] = {}
        for path in root.rglob("*"):
            if not path.is_file() or path.is_symlink():
                continue
            try:
                rel = path.relative_to(root).as_posix()
            except ValueError:
                continue
            if any(part.startswith(".") or part in {"node_modules", "__pycache__", "build", "dist", "vendor"}
                   for part in Path(rel).parts):
                continue
            if path.name.startswith(".env") or not (path.name in names or rel.startswith(prefixes)):
                continue
            if path.suffix.casefold() not in {".md", ".markdown", ".txt", ".json", ".toml"}:
                continue
            try:
                stat = path.stat()
                if stat.st_size > 2_000_000:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            current[rel] = (path, stat, text)

        con = self.connect()
        changed = removed = chunks = 0
        try:
            con.execute("BEGIN IMMEDIATE")
            known = {r["path"]: dict(r) for r in con.execute(
                "SELECT * FROM documents WHERE project_id=?", (project_id,)
            )}
            for rel in set(known) - set(current):
                con.execute("DELETE FROM documents WHERE id=?", (known[rel]["id"],))
                removed += 1
            for rel, (_path, stat, text) in current.items():
                digest = _hash(text)
                old = known.get(rel)
                if old and old["content_hash"] == digest:
                    continue
                if old:
                    con.execute("DELETE FROM documents WHERE id=?", (old["id"],))
                cur = con.execute(
                    "INSERT INTO documents(project_id,path,mtime_ns,size,content_hash,indexed_at) VALUES (?,?,?,?,?,?)",
                    (project_id, rel, stat.st_mtime_ns, stat.st_size, digest, time.time()),
                )
                document_id = int(cur.lastrowid)
                chunks += self._insert_chunks(
                    con, source_type="document", source_prefix=f"document:{rel}", text=text,
                    document_id=document_id, project_id=project_id, heading=rel, authority=1.0,
                    created_at=stat.st_mtime,
                )
                changed += 1
            if changed or removed:
                self._bump(con)
            con.commit()
            return {"changed": changed, "removed": removed, "chunks": chunks, "files": len(current)}
        except BaseException:
            con.rollback()
            raise
        finally:
            con.close()
            self._secure_files()

    def capture_turn(
        self, *, session_id: str, turn_id: str, user_text: str, assistant_text: str, modality: str, source: str,
        workspace: str = "", project_id: str | None = None, retention_days: int = DEFAULT_RETENTION_DAYS,
        created_at: float | None = None,
    ) -> bool:
        user_text, assistant_text = user_text.strip(), assistant_text.strip()
        if not session_id or not turn_id or not user_text or not assistant_text:
            return False
        if _SECRET.search(user_text) or _SECRET.search(assistant_text):
            return False
        user_text, assistant_text = user_text[:12000], assistant_text[:30000]
        now = time.time() if created_at is None else float(created_at)
        expires = now + max(1, int(retention_days)) * 86400
        con = self.connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            cur = con.execute(
                "INSERT OR IGNORE INTO turns(session_id,turn_id,user_text,assistant_text,modality,source,workspace,"
                "project_id,created_at,expires_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (session_id, turn_id, user_text, assistant_text, modality, source, workspace, project_id, now, expires),
            )
            if cur.rowcount == 0:
                con.rollback()
                return False
            turn_row = int(cur.lastrowid)
            for role, text, authority in (("turn-user", user_text, 1.10), ("turn-assistant", assistant_text, 0.75)):
                self._insert_chunks(
                    con, source_type=role, source_prefix=f"turn:{session_id}:{turn_id}:{role}", text=text,
                    turn_row_id=turn_row, project_id=project_id, heading=role.removeprefix("turn-"),
                    authority=authority, created_at=now,
                )
            self._bump(con)
            con.commit()
            return True
        except BaseException:
            con.rollback()
            raise
        finally:
            con.close()
            self._secure_files()

    def purge_expired_turns(self, now: float | None = None) -> int:
        con = self.connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            cur = con.execute("DELETE FROM turns WHERE expires_at<=?", (time.time() if now is None else now,))
            if cur.rowcount:
                self._bump(con)
            con.commit()
            return int(cur.rowcount)
        finally:
            con.close()
            self._secure_files()

    def fts_chunks(self, query: str, *, project_id: str | None = None, limit: int = 30) -> list[dict]:
        match = _fts_query(query)
        if not match:
            return []
        scope = "AND (c.project_id IS NULL OR c.project_id=?)" if project_id else ""
        args: list = [match, time.time()]
        if project_id:
            args.append(project_id)
        args.append(limit)
        with self.connect() as con:
            rows = con.execute(
                "SELECT c.*, bm25(chunks_fts) AS lexical_score, m.kind AS memory_kind, "
                "m.subject_key AS memory_subject_key, m.status AS memory_status, m.confirmed, m.valid_until, "
                "t.expires_at, p.name AS project_name "
                "FROM chunks_fts JOIN chunks c ON c.id=chunks_fts.rowid "
                "LEFT JOIN memories m ON m.id=c.memory_id LEFT JOIN turns t ON t.id=c.turn_row_id "
                "LEFT JOIN projects p ON p.id=c.project_id WHERE chunks_fts MATCH ? "
                "AND (m.id IS NULL OR (m.status='active' AND m.confirmed=1 "
                "AND (m.valid_until IS NULL OR m.valid_until>?))) "
                "AND (t.id IS NULL OR t.expires_at>strftime('%s','now')) " + scope +
                " ORDER BY lexical_score LIMIT ?",
                args,
            ).fetchall()
            return [dict(r) for r in rows]

    def priority_chunks(self, *, project_id: str | None = None, limit: int = 10) -> list[dict]:
        scope = "AND (c.project_id IS NULL OR c.project_id=?)" if project_id else ""
        args: list = [time.time()]
        if project_id:
            args.append(project_id)
        args.append(limit)
        with self.connect() as con:
            return [dict(r) for r in con.execute(
                "SELECT c.*, m.kind AS memory_kind, m.subject_key AS memory_subject_key, "
                "m.status AS memory_status, m.confirmed, m.valid_until, p.name AS project_name "
                "FROM chunks c JOIN memories m ON m.id=c.memory_id "
                "LEFT JOIN projects p ON p.id=c.project_id WHERE m.kind IN ('priority','project','task','decision','constraint') "
                "AND m.status='active' AND m.confirmed=1 AND (m.valid_until IS NULL OR m.valid_until>?) " + scope +
                " ORDER BY c.importance DESC,m.updated_at DESC LIMIT ?", args,
            )]

    def pending_chunks(self, model_id: str = EMBED_MODEL, limit: int = 256) -> list[dict]:
        with self.connect() as con:
            return [dict(r) for r in con.execute(
                "SELECT c.* FROM chunks c LEFT JOIN embeddings e ON e.chunk_id=c.id "
                "WHERE e.chunk_id IS NULL OR e.model_id<>? OR e.content_hash<>c.content_hash "
                "ORDER BY c.id LIMIT ?", (model_id, limit),
            )]

    def save_embeddings(self, rows: Iterable[tuple[int, str, int, str, bytes]]) -> int:
        values = list(rows)
        if not values:
            return 0
        con = self.connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            con.executemany(
                "INSERT INTO embeddings(chunk_id,model_id,dimensions,content_hash,vector) VALUES (?,?,?,?,?) "
                "ON CONFLICT(chunk_id) DO UPDATE SET model_id=excluded.model_id,dimensions=excluded.dimensions,"
                "content_hash=excluded.content_hash,vector=excluded.vector",
                values,
            )
            self._bump(con)
            con.commit()
            return len(values)
        finally:
            con.close()
            self._secure_files()

    def vector_rows(self, model_id: str = EMBED_MODEL) -> list[dict]:
        with self.connect() as con:
            rows = con.execute(
                "SELECT c.*, e.dimensions, e.vector, m.kind AS memory_kind, m.subject_key AS memory_subject_key, "
                "m.status AS memory_status, m.confirmed, m.valid_until, t.expires_at, p.name AS project_name "
                "FROM embeddings e JOIN chunks c ON c.id=e.chunk_id "
                "LEFT JOIN memories m ON m.id=c.memory_id LEFT JOIN turns t ON t.id=c.turn_row_id "
                "LEFT JOIN projects p ON p.id=c.project_id WHERE e.model_id=? AND e.content_hash=c.content_hash "
                "AND (m.id IS NULL OR (m.status='active' AND m.confirmed=1 "
                "AND (m.valid_until IS NULL OR m.valid_until>?))) "
                "AND (t.id IS NULL OR t.expires_at>strftime('%s','now')) ORDER BY c.id",
                (model_id, time.time()),
            ).fetchall()
            return [dict(r) for r in rows]

    def chunk(self, chunk_id: int) -> dict | None:
        with self.connect() as con:
            row = con.execute(
                "SELECT c.*, m.kind AS memory_kind, m.subject_key AS memory_subject_key, "
                "m.status AS memory_status, m.confirmed, m.valid_until, t.expires_at, p.name AS project_name "
                "FROM chunks c LEFT JOIN memories m ON m.id=c.memory_id "
                "LEFT JOIN turns t ON t.id=c.turn_row_id LEFT JOIN projects p ON p.id=c.project_id WHERE c.id=?",
                (chunk_id,),
            ).fetchone()
            return dict(row) if row else None

    def stats(self) -> dict:
        with self.connect() as con:
            count = lambda table: int(con.execute(f"SELECT count(*) FROM {table}").fetchone()[0])
            return {
                "memories": count("memories"), "turns": count("turns"), "projects": count("projects"),
                "chunks": count("chunks"), "embeddings": count("embeddings"),
                "generation": int(self._meta(con, "index_generation") or 0),
                "chunk_profile": self._meta(con, "chunk_profile") or "unknown",
            }

