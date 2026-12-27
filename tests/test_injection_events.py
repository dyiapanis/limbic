"""W2 injection-usefulness telemetry: injection_events rows, once-only
outcomes, bounded 90d prune, per-turn counters and injection_report."""
import os
import sqlite3
import sys
from datetime import datetime, timedelta, timezone

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from limbic.provider import LimbicMemoryProvider  # noqa: E402
from limbic.store_sqlite import SQLiteStorage  # noqa: E402
from limbic.trust import TrustEngine  # noqa: E402


@pytest.fixture
def no_suppression(monkeypatch):
    """These tests re-inject one fact on consecutive turns in one session."""
    import limbic.provider as provider_mod
    monkeypatch.setattr(provider_mod, "SUPPRESSION_TURNS", 0)


DIMS = 32
UID = "u1"
FACT = "Grace drinks green tea every morning"


class FakeEmbedder:
    def __init__(self, dims=DIMS):
        self.dims = dims

    def embed(self, content, is_query=False):
        v = [float((ord(c) % 7) + 1) for c in (content or "z")[:DIMS]]
        v += [1.0] * (self.dims - len(v))
        n = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / n for x in v]


def _provider(tmp_path):
    p = LimbicMemoryProvider()
    p._load_config(str(tmp_path))
    p._embedder = FakeEmbedder()
    p._nli = type("N", (), {"classify": staticmethod(lambda a, b: ("neutral", 0.0))})()
    p._entity_extractor = None
    p._trust = TrustEngine(str(tmp_path / "limbic_params.json"))
    p._storage = SQLiteStorage(str(tmp_path / "limbic.db"), dims=DIMS)
    p._manifest = None
    p._session_guardian_of = {}
    p._session_display_name = {}
    p._session_scope = {}
    p._get_user_id = lambda sid: UID
    p._initialised = True
    return p


def _fact(p, content=FACT):
    return p._storage.store(content, UID, p._embedder.embed(content),
                            {"trust_score": 0.5})


def _row(fid, content, relevance, score=0.02, retrieval_count=0,
         created_at=None, last_retrieved=None, trust_score=0.5):
    return {"fact_id": fid, "content": content, "retrieval_count": retrieval_count,
            "activation": 0.9, "matured_at": None, "created_at": created_at,
            "last_retrieved": last_retrieved, "trust_score": trust_score,
            "relevance": relevance, "composite_score": relevance, "score": score}


def _events(db_path):
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute(
        "SELECT * FROM injection_events ORDER BY id").fetchall()]
    con.close()
    return rows


def _metrics(p):
    return p._storage.get_metrics()


def test_prefetch_logs_features_post_budget_cosine_and_turn_number(tmp_path, no_suppression):
    p = _provider(tmp_path)
    f1 = _fact(p, "Grace drinks green tea every morning")
    created = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    rows = [
        _row(f1, "Grace drinks green tea every morning", 0.9, score=0.016,
             retrieval_count=1, created_at=created, last_retrieved=None),
        _row(f1, "Grace drinks green tea every morning", 0.7, score=0.014),
        _row(f1, "Grace drinks green tea every morning", 0.5, score=0.012),
    ]
    p._search = lambda q, uid, session_id="", user_message="": list(rows)
    query = "what tea does Grace drink"
    out = p.prefetch(query, session_id="s1")
    assert out.startswith("<limbic-context>")

    ev = _events(tmp_path / "limbic.db")
    assert len(ev) == 3
    for i, e in enumerate(ev):
        assert e["session_id"] == "s1" and e["fact_id"] == f1
        assert e["rank"] == i and e["batch_size"] == 3
        assert e["gap"] == [0.2, 0.2, 0.0][i] or abs(e["gap"] - [0.2, 0.2, 0.0][i]) < 1e-9
        assert e["session_turn"] == 1
        assert e["query_chars"] == len(query)
        assert e["retrieval_count"] == [1, 0, 0][i]
        assert e["trust_at_surface"] == 0.5
        for col in ("rank", "batch_size", "gap", "recency_hours",
                    "retrieval_count", "session_turn", "query_chars"):
            assert e[col] is not None, col
        assert e["ts"] and e["outcome"] is None
    # relevance is the stored cosine, not the RRF composite `score`
    assert [e["relevance"] for e in ev] == [0.9, 0.7, 0.5]
    # recency from created_at when last_retrieved is NULL (~2h), else ~0h
    assert 1.9 <= ev[0]["recency_hours"] <= 2.1
    # second prefetch is turn 2 for the session
    p.prefetch(query, session_id="s1")
    ev2 = _events(tmp_path / "limbic.db")
    assert {e["session_turn"] for e in ev2[3:]} == {2}
    m = _metrics(p)
    assert m["prefetch_turns"] == 2
    assert m["facts_injected"] == 6
    assert m.get("prefetch_abstained", 0) == 0


def test_outcomes_once_only_and_abstain_counters(tmp_path, no_suppression):
    p = _provider(tmp_path)
    fid = _fact(p)
    row = _row(fid, FACT, 0.9)
    p._search = lambda q, uid, session_id="", user_message="": [dict(row)]

    p.prefetch("green tea every morning", session_id="s1")       # turn 1
    rows = _events(tmp_path / "limbic.db")
    assert [r["outcome"] for r in rows] == [None]

    p.prefetch("green tea every morning", session_id="s1")       # turn 2
    rows = _events(tmp_path / "limbic.db")
    assert rows[0]["outcome"] == "continuation"
    assert rows[0]["overlap"] > 0.3 and rows[0]["outcome_ts"]
    trust_after = p._storage.get(fid)["trust_score"]
    assert trust_after > 0.5

    p.prefetch("No, that is wrong: green tea every morning", session_id="s1")
    rows = _events(tmp_path / "limbic.db")
    assert rows[1]["outcome"] == "correction"
    trust_corrected = p._storage.get(fid)["trust_score"]
    assert trust_corrected < trust_after

    p.prefetch("zucchini weather forecast", session_id="s1")
    rows = _events(tmp_path / "limbic.db")
    assert rows[2]["outcome"] == "unused"
    trust_unused = p._storage.get(fid)["trust_score"]
    assert trust_unused == trust_corrected
    # the last turn's row never got a next prefetch -> unresolved, not negative
    assert rows[3]["outcome"] is None

    # Repeated prefetches with no new injection neither rewrite outcomes nor
    # re-apply the trust delta.
    p._search = lambda q, uid, session_id="", user_message="": []
    p.prefetch("anything", session_id="s1")  # evaluates row 4 (once)
    rows5 = _events(tmp_path / "limbic.db")
    assert rows5[3]["outcome"] == "unused"
    for r in rows5[:3]:
        assert r == rows[r["id"] - 1]  # resolved rows untouched, same outcome_ts
    trust_settled = p._storage.get(fid)["trust_score"]
    p.prefetch("anything", session_id="s1")
    p.prefetch("anything", session_id="s1")
    assert p._storage.get(fid)["trust_score"] == trust_settled
    assert _events(tmp_path / "limbic.db") == rows5
    m = _metrics(p)
    assert m["prefetch_turns"] == 7 and m["prefetch_abstained"] == 3

    # An unrelated session leaving rows behind never marks them later.
    p._search = lambda q, uid, session_id="", user_message="": [dict(row)]
    p.prefetch("green tea every morning", session_id="s2")  # one new row
    before = _events(tmp_path / "limbic.db")
    assert len(before) == 5 and before[-1]["outcome"] is None
    p._evaluate_trust_signals("green tea every morning", "other")
    p._maybe_prune_injection_events()
    assert _events(tmp_path / "limbic.db") == before
    assert before[-1]["outcome"] is None


def test_prune_90d_bounded_and_24h_gate_runs_before_abstain_return(tmp_path):
    p = _provider(tmp_path)
    store = p._storage
    now = datetime.now(timezone.utc)
    old_ts = (now - timedelta(days=120)).isoformat()
    fresh_ts = now.isoformat()

    def _ev(ts, n=1):
        return [{"ts": ts, "session_id": "s", "fact_id": 1, "relevance": 0.5,
                 "trust_at_surface": 0.5, "rank": 0, "batch_size": 1, "gap": 0.0,
                 "recency_hours": 0.0, "retrieval_count": 0,
                 "session_turn": 1, "query_chars": 1} for _ in range(n)]

    store.insert_injection_events(_ev(old_ts, 3) + _ev(fresh_ts))
    cutoff = (now - timedelta(days=90)).isoformat()
    assert store.prune_injection_events(cutoff, limit=2) == 2  # bounded
    assert store.prune_injection_events(cutoff, limit=2) == 1
    rows = _events(tmp_path / "limbic.db")
    assert len(rows) == 1 and rows[0]["ts"] == fresh_ts

    # Abstain-only prefetch still prunes (prune sits before the early return).
    p._search = lambda q, uid, session_id="", user_message="": [
        _row(1, "x", 0.01)]  # top relevance below recall_confidence_floor
    store.set_meta("injection_events_pruned_at", "0")
    store.insert_injection_events(_ev(old_ts))
    out = p.prefetch("anything", session_id="s1")
    assert out == ""
    rows = _events(tmp_path / "limbic.db")
    assert len(rows) == 1 and rows[0]["ts"] == fresh_ts

    # 24h gate: a fresh old row survives while the stamp is recent, then prunes.
    store.insert_injection_events(_ev(old_ts))
    p.prefetch("anything", session_id="s1")
    assert len(_events(tmp_path / "limbic.db")) == 2
    store.set_meta("injection_events_pruned_at",
                   str((now - timedelta(hours=25)).timestamp()))
    p.prefetch("anything", session_id="s1")
    assert len(_events(tmp_path / "limbic.db")) == 1
    assert _metrics(p)["prefetch_abstained"] == 3


def test_injection_report_and_recall_counters(tmp_path, no_suppression):
    p = _provider(tmp_path)
    fid = _fact(p)
    row = _row(fid, FACT, 0.9)
    p._search = lambda q, uid, session_id="", user_message="": [dict(row)]
    p.prefetch("green tea every morning", session_id="s1")
    p.prefetch("green tea every morning", session_id="s1")
    p.prefetch("No, that is wrong: green tea every morning", session_id="s1")
    p.prefetch("zucchini weather forecast", session_id="s1")

    rep = p.injection_report(days=30)
    assert rep["days"] == 30 and rep["events"] == 4
    assert rep["outcomes"] == {"continuation": 1, "correction": 1,
                               "unused": 1, "unresolved": 1}
    assert rep["mean_overlap"] is not None and rep["mean_overlap"] > 0.3
    assert rep["by_relevance"] and rep["by_trust"]
    assert rep["gate"] == {"events": 4, "gate_p": 0, "inject": 0, "abstain": 0}
    assert rep["turns"]["prefetch_turns"] == 4
    assert rep["turns"]["facts_injected"] == 4
    assert "proxy" in rep["labels"] and "not ground truth" in rep["labels"]
    doc = LimbicMemoryProvider.injection_report.__doc__
    for word in ("proxy", "not ground truth", "continuation", "correction",
                 "unused", "unresolved"):
        assert word in doc

    # recall() counters: abstain on empty and on below-floor, then success.
    p._echo_fallback = lambda *a, **k: None
    p._search = lambda q, uid, session_id="", user_message="": []
    assert p.recall("q", session_id="s1")["status"] == "no_confident_match"
    p._search = lambda q, uid, session_id="", user_message="": [
        {"fact_id": fid, "content": FACT, "relevance": 0.01, "composite_score": 0.01}]
    assert p.recall("q", session_id="s1")["status"] == "no_confident_match"
    p._search = lambda q, uid, session_id="", user_message="": [
        {"fact_id": fid, "content": FACT, "relevance": 0.99, "composite_score": 0.99}]
    assert p.recall("q", session_id="s1")["status"] == "ok"
    m = _metrics(p)
    assert m["recall_turns"] == 3 and m["recall_abstained"] == 2


def test_schema_init_is_idempotent_on_reopen(tmp_path):
    db = str(tmp_path / "limbic.db")
    s = SQLiteStorage(db, dims=DIMS)
    s.close()
    # Simulate a pre-W5 DB: drop the table, reopen -> schema migration adds it.
    con = sqlite3.connect(db)
    con.execute("DROP TABLE injection_events")
    con.commit()
    con.close()
    s2 = SQLiteStorage(db, dims=DIMS)
    try:
        ids = s2.insert_injection_events([{
            "ts": datetime.now(timezone.utc).isoformat(), "session_id": "s",
            "fact_id": 1, "relevance": 0.5, "trust_at_surface": 0.5, "rank": 0,
            "batch_size": 1, "gap": 0.0, "recency_hours": 0.0,
            "retrieval_count": 0, "session_turn": 1, "query_chars": 1}])
        assert len(ids) == 1
    finally:
        s2.close()
