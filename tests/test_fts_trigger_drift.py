"""F12 trigger-drift migration tests (audit 2026-12, card R4).

Two jobs:
1. Old-schema repair: a store carrying the drifted facts_au trigger
   ('AFTER UPDATE ON facts' — the pre-audit shape every live store ran
   under) is recreated as 'AFTER UPDATE OF content' at open, guarded,
   with FTS intact afterwards.
2. New-schema no-op: fresh stores are already scoped; reopening neither
   rewrites nor recreates the trigger (idempotent, once, no config).

The behavioural proof is FTS5's own integrity command: if the migration
left the external-content index desynced, the 'integrity-check' insert
raises. A scoped trigger is additionally proven by a metadata-only
update (retrieval_count) leaving FTS healthy, and a content update
still syncing.
"""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from limbic.store_sqlite import SQLiteStorage  # noqa: E402

DIMS = 8

_DRIFTED_SQL = """
    CREATE TRIGGER facts_au AFTER UPDATE ON facts BEGIN
        INSERT INTO facts_fts(facts_fts, rowid, content) VALUES('delete', old.fact_id, old.content);
        INSERT INTO facts_fts(rowid, content) VALUES (new.fact_id, new.content);
    END
"""


def _au_sql(store):
    return store._db.execute(
        "SELECT sql FROM sqlite_master WHERE type='trigger' AND name='facts_au'"
    ).fetchone()[0]


def _fts_healthy(store):
    """FTS5 integrity-check: raises when the external-content index desyncs."""
    store._db.execute("INSERT INTO facts_fts(facts_fts) VALUES('integrity-check')")


def _mkfact(store, i, content):
    return store.store(
        content,
        user_id="t",
        embedding=[float((i * 7 + j) % 11 + 1) for j in range(DIMS)],
        metadata={"trust_score": 0.5, "pinned": False},
    )


def test_old_schema_trigger_drift_repaired_at_open(tmp_path):
    """A store written under pre-audit code (facts_au = AFTER UPDATE ON
    facts) is repaired to OF content at open, and FTS stays intact."""
    path = str(tmp_path / "limbic.db")
    s = SQLiteStorage(path, dims=DIMS)
    fid = _mkfact(s, 1, "the brisbane ferry timetable")
    s._write_txn(lambda: s._db.execute("DROP TRIGGER facts_au"))
    s._write_txn(lambda: s._db.execute(_DRIFTED_SQL))
    assert "OF content" not in _au_sql(s).upper()
    s.close()

    s2 = SQLiteStorage(path, dims=DIMS)
    try:
        assert "OF content" in _au_sql(s2), "drift not recreated as OF content"
        # scoped trigger: metadata-only updates leave FTS intact
        s2.update(fid, retrieval_count=5)
        _fts_healthy(s2)
        # content updates still sync through the recreated trigger
        s2._write_txn(lambda: s2._db.execute(
            "UPDATE facts SET content = 'the citycat ferry timetable' "
            "WHERE fact_id = ?", (fid,)))
        row = s2._db.execute(
            "SELECT content FROM facts_fts WHERE facts_fts MATCH 'citycat'"
        ).fetchone()
        assert row is not None, "content update not synced after repair"
        _fts_healthy(s2)
    finally:
        s2.close()


def test_fresh_schema_scoped_and_reopen_is_noop(tmp_path):
    """Fresh stores carry the scoped trigger from day one; reopening is an
    exact no-op (trigger text byte-identical, no rewrite, no config)."""
    path = str(tmp_path / "limbic.db")
    s = SQLiteStorage(path, dims=DIMS)
    assert "OF content" in _au_sql(s)
    sql_before = _au_sql(s)
    s.close()

    s2 = SQLiteStorage(path, dims=DIMS)
    try:
        assert _au_sql(s2) == sql_before, "reopen rewrote a correct trigger"
        fid = _mkfact(s2, 1, "notes about the tomato harvest")
        s2.update(fid, retrieval_count=1)  # metadata-only write
        assert "OF content" in _au_sql(s2)
        _fts_healthy(s2)
    finally:
        s2.close()
