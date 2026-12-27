"""Already-known suppression: prefetch drops facts surfaced in the last
SUPPRESSION_TURNS prefetches of the same session, before the surface budget."""
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from limbic.provider import LimbicMemoryProvider, SUPPRESSION_TURNS  # noqa: E402
from limbic.store_sqlite import SQLiteStorage  # noqa: E402
from limbic.trust import TrustEngine  # noqa: E402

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


def _row(fid, content, relevance=0.9):
    return {"fact_id": fid, "content": content, "retrieval_count": 0,
            "activation": 0.9, "matured_at": None, "created_at": None,
            "last_retrieved": None, "trust_score": 0.5, "relevance": relevance,
            "composite_score": relevance, "score": 0.02}


def _events(db_path):
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute(
        "SELECT * FROM injection_events ORDER BY id").fetchall()]
    con.close()
    return rows


def test_k4_window_absent_at_2_to_4_eligible_at_5(tmp_path, monkeypatch):
    monkeypatch.setattr("limbic.provider.SUPPRESSION_TURNS", 4)
    p = _provider(tmp_path)
    fid = _fact(p, FACT)
    p._search = lambda q, uid, session_id="", user_message="": [_row(fid, FACT)]
    seen = [FACT in p.prefetch("what tea does Grace drink", session_id="s1")
            for _ in range(5)]
    assert seen == [True, False, False, False, True]
    m = p._storage.get_metrics()
    assert m["prefetch_turns"] == 5
    assert m["facts_injected"] == 2
    assert m["already_known_suppressed"] == 3  # turns 2, 3, 4
    # Telemetry rows exist only for the two surfacing turns.
    ev = _events(tmp_path / "limbic.db")
    assert [e["session_turn"] for e in ev] == [1, 5]


def test_constant_override_sets_window(tmp_path, monkeypatch):
    monkeypatch.setattr("limbic.provider.SUPPRESSION_TURNS", 2)
    p = _provider(tmp_path)
    fid = _fact(p, FACT)
    p._search = lambda q, uid, session_id="", user_message="": [_row(fid, FACT)]
    seen = [FACT in p.prefetch("what tea does Grace drink", session_id="s1")
            for _ in range(3)]
    assert seen == [True, False, True]
    assert SUPPRESSION_TURNS == 4  # default module constant


def test_session_isolation(tmp_path):
    p = _provider(tmp_path)
    fid = _fact(p, FACT)
    p._search = lambda q, uid, session_id="", user_message="": [_row(fid, FACT)]
    assert FACT in p.prefetch(FACT, session_id="s1")
    assert FACT in p.prefetch(FACT, session_id="s2")   # other session unaffected
    assert FACT not in p.prefetch(FACT, session_id="s1")  # s1 turn 2 suppressed
    assert set(p._suppression_index) == {"s1", "s2"}


def test_suppressed_fact_not_charged_trust_or_retrieval(tmp_path):
    p = _provider(tmp_path)
    fid = _fact(p, FACT)
    p._search = lambda q, uid, session_id="", user_message="": [_row(fid, FACT)]
    assert FACT in p.prefetch(FACT, session_id="s1")
    before = p._storage.get(fid)
    assert before["retrieval_count"] == 1 and before["last_retrieved"]
    # A non-overlapping turn keeps _evaluate_trust_signals neutral (unused),
    # so any change would come from the suppression path itself.
    assert FACT not in p.prefetch("zucchini weather forecast", session_id="s1")
    after = p._storage.get(fid)
    assert after["trust_score"] == before["trust_score"]
    assert after["last_retrieved"] == before["last_retrieved"]
    assert after["retrieval_count"] == before["retrieval_count"]
    assert p._storage.get_metrics()["already_known_suppressed"] == 1
    assert len(_events(tmp_path / "limbic.db")) == 1


def test_lower_ranked_fact_fills_freed_budget(tmp_path):
    p = _provider(tmp_path)
    ids = [_fact(p, fam * 800) for fam in "12345"]  # 200 tokens each
    rows = [_row(fid, fam * 800, relevance=0.9 - i * 0.1)
            for i, (fid, fam) in enumerate(zip(ids, "12345"))]
    # Turn 1: only the top fact matches -> surfaced, 200 of 800 tokens.
    p._search = lambda q, uid, session_id="", user_message="": [rows[0]]
    assert "1" * 800 in p.prefetch("tea", session_id="s1")
    # Turn 2: top fact is suppressed; the next four fill the 800-token budget.
    p._search = lambda q, uid, session_id="", user_message="": list(rows)
    out = p.prefetch("tea", session_id="s1")
    lines = out.split("\n")
    assert "1" * 800 not in lines
    for fam in "2345":
        assert f"{fam}" * 800 in lines
    tokens = sum(len(ln) // 4 for ln in lines if not ln.startswith("<") and
                 "chatting with" not in ln and "User-separation" not in ln)
    assert tokens <= 800


def test_recall_targeted_lane_never_filtered(tmp_path):
    p = _provider(tmp_path)
    fid = _fact(p, FACT)
    p._echo_fallback = lambda *a, **k: None
    p._search = lambda q, uid, session_id="", user_message="": [_row(fid, FACT, 0.99)]
    assert FACT in p.prefetch(FACT, session_id="s1")
    res = p.recall("green tea", session_id="s1")
    assert res["status"] == "ok" and res["count"] == 1
    assert res["results"][0]["content"] == FACT


def test_index_pruned_over_many_turns(tmp_path, monkeypatch):
    monkeypatch.setattr("limbic.provider.SUPPRESSION_TURNS", 4)
    p = _provider(tmp_path)
    ids = [_fact(p, f"fact {i} " + "x" * 40) for i in range(30)]
    rows = [_row(fid, f"fact {i} " + "x" * 40) for i, fid in enumerate(ids)]
    p._search = lambda q, uid, session_id="", user_message="": [
        rows[(p._session_turns.get(session_id, 0)) % len(rows)]]
    for _ in range(30):
        p.prefetch("q", session_id="s1")
    idx = p._suppression_index["s1"]
    assert len(idx) <= 4
    assert min(idx.values()) >= 30 - 4 + 1


def test_index_bounded_sessions(tmp_path):
    p = _provider(tmp_path)
    p._MAX_SESSIONS = 3
    fid = _fact(p, FACT)
    p._search = lambda q, uid, session_id="", user_message="": [_row(fid, FACT)]
    for i in range(10):
        p.prefetch(FACT, session_id=f"s{i}")
    assert len(p._suppression_index) <= 3
