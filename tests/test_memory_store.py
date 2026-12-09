import json
import os
import stat
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from core.memory_store import (
    CHUNK_MAX_WORDS,
    CHUNK_OVERLAP_WORDS,
    CHUNK_PROFILE,
    EMBED_MODEL,
    MemoryStore,
    _chunks,
)


def store(tmp_path, legacy=None):
    return MemoryStore(tmp_path / "memory.db", legacy_path=legacy)


def test_private_database_and_idempotent_legacy_migration(tmp_path):
    legacy = tmp_path / "memory.jsonl"
    legacy.write_text(
        json.dumps({"id": "old1", "text": "The car is on level 3", "created": 10, "source": "typed"})
        + "\n{bad json}\n"
    )
    db = store(tmp_path, legacy)
    assert stat.S_IMODE(os.stat(db.path).st_mode) == 0o600
    assert db.memory("old1")["created"] == 10
    assert db.migrate_legacy(legacy)["reason"] == "already imported"
    assert len(db.load_memories()) == 1
    for sidecar in (str(db.path) + "-wal", str(db.path) + "-shm"):
        if os.path.exists(sidecar):
            assert stat.S_IMODE(os.stat(sidecar).st_mode) == 0o600


def test_duplicate_supersede_forget_and_fts_are_transactional(tmp_path):
    db = store(tmp_path)
    old = db.add_memory("Jarvis accuracy is important", "typed", "priority")
    assert db.add_memory("  jarvis ACCURACY is important ", "typed", "priority")["id"] == old["id"]
    new = db.add_memory("Jarvis accuracy is the top priority", "typed", "priority", supersedes_id=old["id"])
    assert db.memory(old["id"])["status"] == "superseded"
    assert [m["id"] for m in db.search_memories("Jarvis accuracy")] == [new["id"]]
    assert db.forget(new["id"])["text"] == "Jarvis accuracy is the top priority"
    assert db.search_memories("Jarvis accuracy") == []
    with db.connect() as con:
        event = con.execute("SELECT * FROM memory_events WHERE action='forgotten'").fetchone()
        assert new["text"] not in event["metadata_json"]


def test_special_fts_syntax_never_reaches_match(tmp_path):
    db = store(tmp_path)
    db.add_memory('Use the "Jarvis" project (first)', "typed", "project")
    for query in ('"Jarvis" OR *', "Jarvis) NOT (x", "---", "what is the Jarvis project?"):
        assert isinstance(db.search_memories(query), list)


def test_sentence_windows_share_boundary_context_without_redundant_tail():
    text = " ".join(f"word{number}" for number in range(360))
    chunks = _chunks(text)
    assert len(chunks) == 6
    assert all(len(chunk.split()) <= CHUNK_MAX_WORDS for chunk in chunks)
    for previous, current in zip(chunks, chunks[1:]):
        assert previous.split()[-CHUNK_OVERLAP_WORDS:] == current.split()[:CHUNK_OVERLAP_WORDS]
        assert current.split()[-1] != previous.split()[-1]

    first_sentence = " ".join([f"first{number}" for number in range(79)] + ["finished."])
    second_sentence = " ".join([f"second{number}" for number in range(79)] + ["finished."])
    sentence_chunks = _chunks(f"{first_sentence} {second_sentence}")
    assert len(sentence_chunks[0].split()) == 80
    assert sentence_chunks[0].endswith("finished.")


def test_chunk_profile_upgrade_rebuilds_personal_sources_and_invalidates_vectors(tmp_path):
    root = tmp_path / "jarvis"
    root.mkdir()
    (root / "README.md").write_text(" ".join(f"project{number}" for number in range(240)))
    db = store(tmp_path)
    project = db.ensure_project(root)
    db.add_memory(" ".join(f"memory{number}" for number in range(240)), "typed", "fact")
    db.capture_turn(
        session_id="S", turn_id="T", user_text=" ".join(f"owner{number}" for number in range(180)),
        assistant_text=" ".join(f"answer{number}" for number in range(180)), modality="typed", source="typed",
        project_id=project["id"], workspace=project["root"],
    )
    assert db.sync_project_documents(root, project["id"])["changed"] == 1
    chunk = db.pending_chunks(limit=1)[0]
    db.save_embeddings([(chunk["id"], EMBED_MODEL, 384, chunk["content_hash"], np.ones(384, dtype="<f4").tobytes())])
    with db.connect() as con:
        con.execute("UPDATE schema_meta SET value='legacy-word-window-v1' WHERE key='chunk_profile'")

    upgraded = MemoryStore(db.path)
    assert upgraded.stats()["chunk_profile"] == CHUNK_PROFILE
    assert upgraded.stats()["embeddings"] == 0
    assert upgraded.pending_chunks()
    with upgraded.connect() as con:
        assert con.execute("SELECT count(*) FROM documents").fetchone()[0] == 0
        personal = con.execute(
            "SELECT count(*) FROM chunks WHERE source_type IN ('memory','turn-user','turn-assistant')"
        ).fetchone()[0]
    assert personal > 3
    assert upgraded.sync_project_documents(root, project["id"])["changed"] == 1
    assert upgraded.sync_project_documents(root, project["id"])["changed"] == 0

    generation = upgraded.generation()
    assert MemoryStore(db.path).generation() == generation


def test_successful_turn_is_idempotent_and_roles_have_distinct_authority(tmp_path):
    db = store(tmp_path)
    project = db.ensure_project(tmp_path / "jarvis")
    args = dict(session_id="S1", turn_id="T1", user_text="What should I focus on?",
                assistant_text="Focus on accuracy.", modality="typed", source="typed", workspace=project["root"],
                project_id=project["id"])
    assert db.capture_turn(**args)
    assert not db.capture_turn(**args)
    hits = db.fts_chunks("focus accuracy", project_id=project["id"])
    authority = {h["source_type"]: h["authority"] for h in hits}
    assert authority["turn-user"] > authority["turn-assistant"]
    assert db.stats()["turns"] == 1


def test_secret_turn_is_not_retained(tmp_path):
    db = store(tmp_path)
    assert not db.capture_turn(session_id="S", turn_id="T", user_text="password=hunter2",
                               assistant_text="Saved", modality="typed", source="typed")
    assert db.stats()["turns"] == 0


def test_ninety_day_retention_cascades_through_chunks_and_vectors(tmp_path):
    db = store(tmp_path)
    then = time.time()
    assert db.capture_turn(session_id="S", turn_id="T", user_text="old question", assistant_text="old answer",
                           modality="typed", source="typed", created_at=then)
    chunk = db.fts_chunks("old")[0]
    vector = np.ones(384, dtype="<f4").tobytes()
    db.save_embeddings([(chunk["id"], EMBED_MODEL, 384, chunk["content_hash"], vector)])
    assert db.purge_expired_turns(then + 91 * 86400) == 1
    assert db.fts_chunks("old") == [] and db.vector_rows() == []


def test_concurrent_adds_lose_no_records(tmp_path):
    db = store(tmp_path)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda n: db.add_memory(f"project fact {n}", "typed", "fact"), range(24)))
    assert len(db.load_memories()) == 24


def test_project_document_sync_is_allowlisted_and_incremental(tmp_path):
    root = tmp_path / "jarvis"
    root.mkdir()
    (root / "README.md").write_text("# Jarvis\nAccuracy first.")
    (root / "main.py").write_text("SECRET_SOURCE = 1")
    (root / ".env.local").write_text("API_KEY=secret")
    db = store(tmp_path)
    project = db.ensure_project(root)
    first = db.sync_project_documents(root, project["id"])
    second = db.sync_project_documents(root, project["id"])
    assert first["changed"] == 1 and second["changed"] == 0
    assert db.fts_chunks("accuracy", project_id=project["id"])[0]["heading"] == "README.md"
    assert db.fts_chunks("SECRET_SOURCE", project_id=project["id"]) == []

