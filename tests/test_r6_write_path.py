"""R6 write-path speed + context budget ceilings (task t_3842a27f).

E2E on scratch homes (tmp_path): F9 (per-fact injection ceiling, directive
gating), F10/F11 (numpy bulk centroid + one batched touch transaction per
turn), F15 (hard-bounded embed cache cap).
"""
import os
import sqlite3
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))

import numpy as np  # noqa: E402

from limbic.embeddings import OnnxEmbedder  # noqa: E402
from limbic.provider import (  # noqa: E402
    SURFACE_BUDGET_TOKENS,
    LimbicMemoryProvider,
)
from limbic.store_sqlite import SQLiteStorage  # noqa: E402
from limbic.trust import TrustEngine  # noqa: E402

DIMS = 384
UID = "u1"


class FakeEmbedder:
    """Deterministic unit-norm embedder (no model downloads)."""

    def __init__(self, dims=DIMS):
        self.dims = dims

    def embed(self, content, is_query=False):
        v = [float((ord(c) % 13) + 1) for c in (content or "z")[:DIMS]]
        v += [1.0] * (self.dims - len(v))
        n = sum(x * x for x in v) ** 0.5
        n = n or 1.0
        return [x / n for x in v]


def _provider(tmp_path, uid=UID):
    """Scratch-home provider: real SQLiteStorage + TrustEngine, no network."""
    p = LimbicMemoryProvider()
    p._load_config(str(tmp_path))
    p._embedder = FakeEmbedder()
    p._nli = type("N", (), {
        "classify": staticmethod(lambda a, b: ("neutral", 0.0))})()
    p._entity_extractor = None
    p._trust = TrustEngine(str(tmp_path / "limbic_params.json"))
    p._storage = SQLiteStorage(str(tmp_path / "limbic.db"), dims=DIMS)
    p._manifest = None
    p._session_guardian_of = {}
    p._session_display_name = {}
    p._session_scope = {}
    p._get_user_id = lambda sid: uid
    p._initialised = True
    return p


def _row(fid, content, rc=0):
    return {"fact_id": fid, "content": content, "retrieval_count": rc,
            "activation": 0.4, "matured_at": None, "created_at": None,
            "relevance": 0.9, "composite_score": 0.9}


def _real_fact(store, embedder, content):
    return store.store(content, UID, embedder.embed(content), {"trust_score": 0.5})


# ── F9: injection ceiling + directive gating (E2E through prefetch) ──


def test_prefetch_trims_oversized_fact_leaves_room_one_touch_txn(tmp_path):
    p = _provider(tmp_path)
    e = FakeEmbedder()
    store = p._storage
    big_id = _real_fact(store, e, "y" * 14433)
    a_id = _real_fact(store, e, "a" * 400)
    b_id = _real_fact(store, e, "b" * 400)
    contents = {big_id: "y" * 14433, a_id: "a" * 400, b_id: "b" * 400}
    p._search = lambda query, uid, session_id="", user_message="": [
        _row(f, contents[f]) for f in (big_id, a_id, b_id)]

    # Instrument the batched touch: exactly ONE write transaction for the
    # whole turn's touches (was: one txn per fact).
    calls = []
    orig_txn = store._write_txn

    def spy_txn(body):
        calls.append(1)
        return orig_txn(body)

    store._write_txn = spy_txn
    bump_rows = []
    orig_bump = store.bump_retrievals

    def spy_bump(ids, now):
        n = len(calls)
        bump_rows.append(list(ids))
        orig_bump(ids, now)
        assert len(calls) - n == 1, "touch batch must be one transaction"

    store.bump_retrievals = spy_bump

    out = p.prefetch("anything", session_id="s1")
    assert out.startswith("<limbic-context>"), "injection happened"
    assert bump_rows == [[big_id, a_id, b_id]], "one turn = one batched touch"

    # Oversized fact trimmed to a quarter of the budget with the ellipsis…
    big_lines = [ln for ln in out.split("\n") if ln.startswith("yyy")]
    assert len(big_lines) == 1 and big_lines[0].endswith("…")
    assert len(big_lines[0]) == SURFACE_BUDGET_TOKENS // 4 * 4  # 200 tok = 800 ch
    # …and the smaller sibling facts still surfaced (budget left them room).
    body_lines = out.split("\n")
    assert "a" * 400 in body_lines and "b" * 400 in body_lines

    # Touch state really landed in the scratch SQLite home: count and stamp.
    con = sqlite3.connect(str(tmp_path / "limbic.db"))
    rows = con.execute(
        "SELECT fact_id, retrieval_count, last_retrieved FROM facts").fetchall()
    con.close()
    counts = {r[0]: (r[1], r[2]) for r in rows}
    for fid in (big_id, a_id, b_id):
        assert counts[fid] == (1, counts[fid][1]), "retrieval_count bumped once"
        assert counts[fid][1], "last_retrieved stamped"


def test_empty_turn_identity_line_stays_on_no_separation_rule(tmp_path):
    p = _provider(tmp_path)
    p._search = lambda query, uid, session_id="", user_message="": []
    out = p.prefetch("topic with no matches", session_id="s1")
    # Audit F9(a): the identity directive is deliberately ALWAYS-ON.
    assert "You're chatting with" in out
    # Audit F9(b): the user-separation rule emits only on an injected turn.
    assert "User-separation rule" not in out


# ── F10/F11: numpy bulk path ─────────────────────────────────────────


def test_matrix_bulk_matches_row_path(tmp_path):
    store = SQLiteStorage(str(tmp_path / "limbic.db"), dims=DIMS)
    e = FakeEmbedder()
    for i in range(5):
        content = f"fact {i} distinct content"
        _real_fact(store, e, content)
    m = store.get_all_embeddings_matrix(UID)
    assert m is not None and m.shape == (5, DIMS)
    assert m.dtype == np.float32
    rows = store.get_all_embeddings(UID)
    assert np.allclose(m, np.asarray(rows, dtype=np.float32), atol=1e-6)


def test_matrix_none_when_no_rows(tmp_path):
    store = SQLiteStorage(str(tmp_path / "limbic.db"), dims=DIMS)
    assert store.get_all_embeddings_matrix("nobody") is None


def test_centroid_matrix_path_matches_python_fallback(tmp_path):
    store = SQLiteStorage(str(tmp_path / "limbic.db"), dims=DIMS)
    e = FakeEmbedder()
    for i in range(6):
        _real_fact(store, e, f"fact {i} distinct enough content {i}")
    vec = e.embed("query probe vector")

    def _surprise():
        p = LimbicMemoryProvider.__new__(LimbicMemoryProvider)
        p._centroid_cache = {}
        p._centroid_write_count = {}
        p._centroid_distances = {}
        p._centroid_cache_misses = 0
        p._centroid_cache_hits = 0
        p._storage = store
        p._trust = None
        return p._compute_surprise(vec, UID)

    r_matrix = _surprise()
    store.get_all_embeddings_matrix = lambda user_id: None  # force fallback
    r_fallback = _surprise()
    # float32 vs float64 paths agree (same ordering, small numeric slack).
    assert abs(r_matrix - r_fallback) < 0.05, (r_matrix, r_fallback)


# ── F15: hard-bounded embed cache ────────────────────────────────────


def test_embed_cache_fifo_bounded_at_cap():
    e = OnnxEmbedder(cache_dir="/nonexistent-never-loaded")
    cap = OnnxEmbedder._CACHE_MAX_ENTRIES
    evict = OnnxEmbedder._CACHE_EVICT_COUNT
    for i in range(cap):
        e._store_cache(f"k{i}", [float(i)])
    assert len(e._cache) == cap
    e._store_cache("final", [0.0])
    assert len(e._cache) == cap - evict + 1, "cap never exceeded"
    assert "k0" not in e._cache and f"k{evict - 1}" not in e._cache
    assert f"k{evict}" in e._cache, "FIFO: the next-oldest slice survives"
    assert e._cache["final"] == [0.0]
