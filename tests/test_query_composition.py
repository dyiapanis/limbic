"""W3 query composition: opt-in bounded conversation tail for prefetch search."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from limbic.provider import LimbicMemoryProvider  # noqa: E402
from limbic.store_sqlite import SQLiteStorage  # noqa: E402
from limbic.trust import TrustEngine  # noqa: E402
import yaml  # noqa: E402

DIMS = 32
UID = "u1"


class RawMsg(str):
    """Identity sentinel for the raw current user message."""


class FakeEmbedder:
    def __init__(self, dims=DIMS):
        self.dims = dims

    def embed(self, content, is_query=False):
        v = [float((ord(c) % 7) + 1) for c in (content or "z")[:DIMS]]
        v += [1.0] * (self.dims - len(v))
        n = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / n for x in v]


def _provider(tmp_path, mode):
    p = LimbicMemoryProvider()
    p._load_config(str(tmp_path))
    p._config["query_mode"] = mode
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


def _capture(p):
    calls = []
    trust = []

    def search(q, uid, limit=20, session_id="", user_message=""):
        calls.append({"q": q, "user_message": user_message})
        return []

    p._search = search
    p._evaluate_trust_signals = lambda msg, sid: trust.append(msg)
    return calls, trust


def test_default_mode_preserves_argument_identity(tmp_path):
    p = _provider(tmp_path, "user")
    raw = RawMsg("what tea does Grace drink")
    calls, trust = _capture(p)
    p.prefetch(raw, session_id="s1")
    assert calls[0]["q"] is raw
    assert calls[0]["user_message"] is raw
    assert trust[0] is raw
    p.sync_turn("I like tea", "Noted.", session_id="s1")
    assert p._query_tails == {}


def test_user_tail_composes_search_but_keeps_raw_trust_and_user_message(tmp_path):
    p = _provider(tmp_path, "user+tail")
    p.sync_turn("I prefer tea", "Noted: tea preference", session_id="s1")
    p.sync_turn("Actually make it green tea", "Updated: green tea", session_id="s1")
    raw = RawMsg("Which drink should we buy?")
    calls, trust = _capture(p)
    p.prefetch(raw, session_id="s1")
    q = calls[0]["q"]
    assert "I prefer tea" in q and "Noted: tea preference" in q
    assert "Actually make it green tea" in q and "Updated: green tea" in q
    assert "Which drink should we buy?" in q
    assert calls[0]["user_message"] is raw
    assert trust[0] is raw


def test_correction_word_in_tail_does_not_reach_is_correction(tmp_path):
    p = _provider(tmp_path, "user+tail")
    p.sync_turn("old topic", "actually I meant the other thing", session_id="s1")
    seen = []
    p._trust.is_correction = lambda msg: seen.append(msg) or False
    raw = RawMsg("what should I buy?")
    p.prefetch(raw, session_id="s1")
    assert seen and all(msg is raw for msg in seen)


def test_first_turn_and_restart_fall_back_to_raw_query(tmp_path):
    p = _provider(tmp_path, "user+tail")
    raw = RawMsg("first question")
    calls, _ = _capture(p)
    p.prefetch(raw, session_id="s1")
    assert calls[0]["q"] is raw

    restarted = _provider(tmp_path / "restart", "user+tail")
    raw2 = RawMsg("after restart")
    calls2, _ = _capture(restarted)
    restarted.prefetch(raw2, session_id="s1")
    assert calls2[0]["q"] is raw2


def test_tail_truncation_cap_and_two_turn_ring(tmp_path):
    p = _provider(tmp_path, "user+tail")
    p.sync_turn("u" * 1000, "a" * 1000, session_id="s1")
    assert p._query_tails["s1"] == [("u" * 300, "a" * 300)]
    tail = p._query_tail_text("s1")
    assert len(tail) <= 600
    assert "a" * 300 in tail and "a" * 301 not in tail

    for n in range(3):
        p.sync_turn(f"user-{n}", f"assistant-{n}", session_id="s2")
    assert len(p._query_tails["s2"]) == 2
    assert p._query_tails["s2"][0][0] == "user-1"
    assert p._query_tails["s2"][1][0] == "user-2"


def test_repo_config_defaults_to_user_and_unknown_values_fall_back(tmp_path):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "limbic.yaml"), encoding="utf-8") as fh:
        assert yaml.safe_load(fh)["query_mode"] == "user"
    p = _provider(tmp_path, "bogus")
    p.sync_turn("should not be stored", "no tail", session_id="s1")
    assert p._query_tails == {}
    raw = RawMsg("plain query")
    calls, _ = _capture(p)
    p.prefetch(raw, session_id="s1")
    assert calls[0]["q"] is raw


def test_session_isolation_and_bounded_session_map(tmp_path):
    p = _provider(tmp_path, "user+tail")
    p._MAX_SESSIONS = 2
    p.sync_turn("alpha question", "alpha answer", session_id="sA")
    p.sync_turn("beta question", "beta answer", session_id="sB")
    raw = RawMsg("current")
    calls, _ = _capture(p)
    p.prefetch(raw, session_id="sA")
    assert "alpha question" in calls[0]["q"] and "beta question" not in calls[0]["q"]

    p.sync_turn("gamma question", "gamma answer", session_id="sC")
    assert set(p._query_tails) == {"sB", "sC"}
    calls.clear()
    p.prefetch(raw, session_id="sA")
    assert calls[0]["q"] is raw
