"""W5 learned silence gate lifecycle: floors -> shadow -> learned -> recal.

Covers auto bootstrap, shadow promotion gates, subtract-only filtering
placement, periodic recalibration, fallback, bounded queries and the
read-only diagnostic command.
"""
import hashlib
import json
import logging
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from limbic import gate  # noqa: E402
from limbic.provider import LimbicMemoryProvider  # noqa: E402
from limbic.store_sqlite import SQLiteStorage  # noqa: E402
from limbic.trust import TrustEngine  # noqa: E402

DIMS = 32
UID = "u1"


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


def _now():
    return datetime.now(timezone.utc)


def _iso(dt):
    return dt.isoformat()


def _fact_row(fid, content, relevance, *, trust_score=0.5, retrieval_count=0,
              created_at=None):
    return {"fact_id": fid, "content": content,
            "retrieval_count": retrieval_count, "activation": 0.9,
            "matured_at": None, "created_at": created_at,
            "last_retrieved": None, "trust_score": trust_score,
            "relevance": relevance, "composite_score": relevance,
            "score": relevance * 0.02}


def _seed(db_path, specs):
    """Insert labelled injection_events rows directly (commits)."""
    cols = ("ts", "session_id", "fact_id", "relevance", "trust_at_surface",
            "rank", "batch_size", "gap", "recency_hours", "retrieval_count",
            "session_turn", "query_chars", "outcome", "outcome_ts",
            "gate_p", "gate_decision")
    rows = []
    for i, spec in enumerate(specs):
        e = spec.get("extra", {})
        r = {
            "ts": spec["ts"],
            "session_id": spec.get("session_id", "seed"),
            "fact_id": spec.get("fact_id", 100000 + i),
            "relevance": spec.get("relevance", 0.5),
            "trust_at_surface": spec.get("trust_at_surface", 0.5),
            "rank": spec.get("rank", 0),
            "batch_size": spec.get("batch_size", 1),
            "gap": spec.get("gap", 0.0),
            "recency_hours": spec.get("recency_hours", 1.0),
            "retrieval_count": spec.get("retrieval_count", 0),
            "session_turn": spec.get("session_turn", 1),
            "query_chars": spec.get("query_chars", 5),
            "outcome": spec.get("outcome", "continuation"),
            "outcome_ts": spec["ts"],
            "gate_p": spec.get("gate_p"),
            "gate_decision": spec.get("gate_decision"),
        }
        # raw feature overrides (e.g. trust_at_surface for candidate learning)
        r.update(spec.get("features", {}))
        r.update(e)
        rows.append(r)
    con = sqlite3.connect(str(db_path))
    con.executemany(
        "INSERT INTO injection_events(" + ",".join(cols) + ") VALUES ("
        + ",".join(":" + c for c in cols) + ")", rows)
    con.commit()
    con.close()


def _timeline(n, start, end):
    """n ascending timestamps between start and end (inclusive-ish)."""
    span = (end - start).total_seconds()
    step = span / max(1, n)
    return [start + timedelta(seconds=step * (i + 0.5)) for i in range(n)]


def _label_rows(n, relation):
    """Feature dicts for a separable pattern (useful = i % 2 == 0)."""
    rows = []
    for i in range(n):
        useful = i % 2 == 0
        if relation == "relevance":
            rel, trust = (0.9, 0.5) if useful else (0.1, 0.5)
        elif relation == "trust_rev":
            rel, trust = (0.1, 0.9) if useful else (0.9, 0.1)
        elif relation == "reverse_relevance":
            rel, trust = (0.1, 0.5) if useful else (0.9, 0.5)
        else:
            raise ValueError(relation)
        rows.append({
            "relevance": rel, "trust_at_surface": trust, "gap": 0.0,
            "recency_hours": 1.0, "retrieval_count": 0, "rank": 0,
            "batch_size": 1, "session_turn": 1, "query_chars": 5,
            "outcome": "continuation" if useful else "unused",
        })
    return rows


def _make_model(relation="relevance", *, n=400,
                fitted_at="2026-01-01T00:00:00+00:00"):
    rows = _label_rows(n, relation)
    train, holdout = gate.split_70_30(rows)
    m = gate.fit_gate_model(train, fitted_at=fitted_at, seed=0)
    m["holdout_metrics"] = gate.evaluate_model(
        m, holdout, prior=gate.outcome_rate(train))
    return m


def _model_json(relation="relevance"):
    return gate.dump_gate_model(_make_model(relation))


def _life(p, **kw):
    store = p._storage
    raw = store.get_meta("gate_lifecycle", "")
    life = json.loads(raw) if raw else {}
    life.update(kw)
    store.set_meta("gate_lifecycle", json.dumps(life, sort_keys=True))
    return life


def _set_gate(p, *, state, model_raw="", life=None):
    store = p._storage
    store.set_metas({"gate_state": state, "gate_model": model_raw,
                     "gate_lifecycle": json.dumps(life or {}, sort_keys=True)})


def _force_maintenance(p):
    life = _life(p)
    life["last_maintenance_ts"] = _iso(_now() - timedelta(days=2))
    p._storage.set_meta("gate_lifecycle", json.dumps(life, sort_keys=True))
    p._maybe_gate_maintenance()


def _meta(p):
    store = p._storage
    raw = store.get_meta("gate_lifecycle", "")
    return {"state": store.get_meta("gate_state", ""),
            "model": store.get_meta("gate_model", ""),
            "lifecycle": json.loads(raw) if raw else {}}


def _events(p, session_id=None):
    con = sqlite3.connect(str(p._storage._db_path))
    con.row_factory = sqlite3.Row
    q = "SELECT * FROM injection_events"
    args = ()
    if session_id is not None:
        q += " WHERE session_id = ?"
        args = (session_id,)
    out = [dict(r) for r in con.execute(q + " ORDER BY id", args).fetchall()]
    con.close()
    return out


def _metrics(p):
    return p._storage.get_metrics()


# ── fresh install / floors ───────────────────────────────────────────────

def test_fresh_install_silent_floors_and_telemetry(tmp_path, caplog):
    p = _provider(tmp_path)
    content = "Grace drinks green tea every morning"
    fid = p._storage.store(content, UID, p._embedder.embed(content),
                           {"trust_score": 0.5})
    rows = [_fact_row(fid, content, 0.9)]
    p._search = lambda q, uid, session_id="", user_message="": list(rows)
    with caplog.at_level(logging.WARNING, logger="limbic"):
        out = p.prefetch("what tea does Grace drink", session_id="s1")
    assert content in out
    assert not [r for r in caplog.records
                if "gate" in r.getMessage().lower()]
    m = _meta(p)
    assert m["state"] == "floors"
    assert m["model"] == ""
    from limbic.provider import _parse_ts
    epoch = m["lifecycle"].get("gate_epoch")
    assert epoch and _parse_ts(epoch) is not None
    assert "retry_after" not in m["lifecycle"]
    ev = _events(p, "s1")
    assert len(ev) == 1
    assert ev[0]["gate_p"] is None and ev[0]["gate_decision"] is None
    assert ev[0]["batch_size"] == 1 and ev[0]["rank"] == 0
    assert ev[0]["gap"] == 0.0 and ev[0]["query_chars"] == len(
        "what tea does Grace drink")
    # "prefetch_turns" and W2 counters keep running
    assert _metrics(p).get("prefetch_turns", 0) >= 1

    # Second prefetch keeps the same gate_epoch (set once).
    p.prefetch("what tea does Grace drink", session_id="s1")
    assert _meta(p)["lifecycle"]["gate_epoch"] == epoch

    # A second provider with explicit floors state but no model/lifecycle
    # gives byte-identical output to the fresh install path.
    (tmp_path / "b").mkdir(exist_ok=True)
    p2 = _provider(tmp_path / "b")
    p2._storage.set_meta("gate_state", "floors")
    fid2 = p2._storage.store(content, UID, p2._embedder.embed(content),
                             {"trust_score": 0.5})
    p2._search = lambda q, uid, session_id="", user_message="": [
        _fact_row(fid2, content, 0.9)]
    out2 = p2.prefetch("what tea does Grace drink", session_id="s1")
    assert out2.replace(str(fid2), str(fid)) == out


def test_initial_fit_thresholds_epoch_exclusion_and_determinism(tmp_path):
    p = _provider(tmp_path)
    p._search = lambda q, uid, session_id="", user_message="": []
    p.prefetch("hello", session_id="s0")  # first maintenance writes floors/epoch
    base = _meta(p)
    assert base["state"] == "floors"
    epoch = base["lifecycle"]["gate_epoch"]
    epoch_dt = datetime.fromisoformat(epoch)

    # Reset to a 30d-old epoch so we can place pre-epoch/current rows.
    old_epoch = _iso(_now() - timedelta(days=30))
    _set_gate(p, state="floors", life={
        "gate_epoch": old_epoch,
        "last_maintenance_ts": _iso(_now() - timedelta(days=2))})

    # 300 labelled rows BEFORE the epoch and 300 unlabelled after: excluded.
    db = p._storage._db_path
    pre = _iso(_now() - timedelta(days=40))
    _seed(db, [{"ts": pre, "relevance": 0.9, "outcome": "continuation"}
               for _ in range(150)]
          + [{"ts": pre, "relevance": 0.1, "outcome": "unused"}
             for _ in range(150)])
    _seed(db, [{"ts": _iso(_now()), "relevance": 0.9, "outcome": None}
               for _ in range(300)])
    _force_maintenance(p)
    m = _meta(p)
    assert m["state"] == "floors" and m["model"] == ""
    assert "retry_after" not in m["lifecycle"]
    assert m["lifecycle"]["gate_epoch"] == old_epoch

    # 299 interleaved labelled rows -> no fit (count threshold).
    db = p._storage._db_path
    now = _now()
    total = 320
    ts_all = [_iso(now - timedelta(seconds=total - i)) for i in range(total)]
    unused_idx = sorted(set(int(i * total / 30) for i in range(30)))
    assert len(unused_idx) == 30
    step2 = unused_idx[9:10]
    step3 = unused_idx[10:]
    step1_drop = set(step2) | set(step3)
    step1 = [i for i in range(total) if i not in step1_drop]
    assert len(step1) == 299

    def spec(i):
        unused = i in unused_idx
        return {"ts": ts_all[i], "relevance": 0.1 if unused else 0.9,
                "outcome": "unused" if unused else "continuation"}

    _seed(db, [spec(i) for i in step1])
    _force_maintenance(p)
    assert _meta(p)["model"] == ""

    # 300 rows but minority class 10 <30 -> no fit.
    _seed(db, [spec(i) for i in step2])
    _force_maintenance(p)
    assert _meta(p)["model"] == ""

    # 320 rows with 30 minority (distributed chronologically) -> fits.
    _seed(db, [spec(i) for i in step3])
    _force_maintenance(p)
    m = _meta(p)
    assert m["state"] == "shadow"
    model = gate.load_gate_model(m["model"])
    assert model["fitted_at"] == m["lifecycle"]["gate_epoch"] or model["fitted_at"]
    assert model["trained_rows"] == int(320 * 0.7)
    assert model["holdout_metrics"]["rows"] == 320 - int(320 * 0.7)
    assert gate.passes_fit_gate(model["holdout_metrics"])
    assert m["lifecycle"]["shadow_started_at"]
    assert "retry_after" not in m["lifecycle"]
    assert m["lifecycle"]["gate_epoch"] == old_epoch
    # Deterministic: same training rows + timestamp -> identical JSON.
    rows = [r for r in _events(p) if r["ts"] > old_epoch
            and r["outcome"] is not None][-5000:]
    train, _ = gate.split_70_30(rows)
    a = gate.fit_gate_model(train, fitted_at=model["fitted_at"], seed=0)
    b = gate.fit_gate_model(train, fitted_at=model["fitted_at"], seed=0)
    assert gate.dump_gate_model(a) == gate.dump_gate_model(b)


def test_initial_fit_gate_failure_sets_retry_and_blocks_across_restarts(tmp_path):
    p = _provider(tmp_path)
    db = p._storage._db_path
    old_epoch = _iso(_now() - timedelta(days=10))
    _set_gate(p, state="floors", life={
        "gate_epoch": old_epoch,
        "last_maintenance_ts": _iso(_now() - timedelta(days=2))})
    # Constant features -> prior-only model fails AUC/Brier gates.
    ts = _iso(_now())
    _seed(db, [{"ts": ts, "relevance": 0.5} for _ in range(150)]
          + [{"ts": ts, "relevance": 0.5, "outcome": "unused"}
             for _ in range(150)])
    p._maybe_gate_maintenance()
    m = _meta(p)
    assert m["state"] == "floors" and m["model"] == ""
    retry = datetime.fromisoformat(m["lifecycle"]["retry_after"])
    assert timedelta(days=6) < retry - _now() < timedelta(days=8)
    assert m["lifecycle"].get("last_fit_attempt_ts")

    # Add separable rows; retry_after still blocks after a 24h interval.
    _seed(db, [{"ts": _iso(_now()), "relevance": 0.9}
               for _ in range(150)]
          + [{"ts": _iso(_now()), "relevance": 0.1, "outcome": "unused"}
             for _ in range(150)])
    _force_maintenance(p)
    assert _meta(p)["state"] == "floors" and _meta(p)["model"] == ""
    assert _meta(p)["lifecycle"]["retry_after"] == m["lifecycle"]["retry_after"]

    # retry_after persists across a provider restart.
    p2 = _provider(tmp_path)
    _force_maintenance(p2)
    assert _meta(p2)["state"] == "floors"
    assert _meta(p2)["lifecycle"]["retry_after"] == m["lifecycle"]["retry_after"]

    # Once 7d has elapsed the retry fits.
    life = _meta(p2)["lifecycle"]
    life["retry_after"] = _iso(_now() - timedelta(minutes=1))
    p2._storage.set_meta("gate_lifecycle", json.dumps(life, sort_keys=True))
    _force_maintenance(p2)
    m2 = _meta(p2)
    assert m2["state"] == "shadow"
    assert "retry_after" not in m2["lifecycle"]


# ── fallback on missing/malformed model ──────────────────────────────────

def _invalid_models():
    good = _make_model("relevance")
    return [
        "",
        "{not json",
        json.dumps(dict(good, schema_version=2)),
        json.dumps(dict(good, weights=good["weights"][:8])),
        json.dumps(dict(good, stds=[0.0] + good["stds"][1:])),
    ]


@pytest.mark.parametrize("state", ["shadow", "learned"])
@pytest.mark.parametrize("raw_index", range(5))
def test_invalid_or_missing_model_fallback_warns_once(tmp_path, caplog, state,
                                                      raw_index):
    p = _provider(tmp_path)
    raw = _invalid_models()[raw_index]
    _set_gate(p, state=state, model_raw=raw, life={
        "gate_epoch": _iso(_now() - timedelta(days=10)),
        "last_maintenance_ts": _iso(_now() - timedelta(days=2))})
    with caplog.at_level(logging.WARNING, logger="limbic"):
        p._maybe_gate_maintenance()
    warnings = [r for r in caplog.records
                if "gate fallback" in r.getMessage().lower()]
    assert len(warnings) == 1
    m = _meta(p)
    assert m["state"] == "floors" and m["model"] == ""
    retry = datetime.fromisoformat(m["lifecycle"]["retry_after"])
    assert timedelta(days=6) < retry - _now() < timedelta(days=8)
    # Once reset, later turns are silent.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="limbic"):
        _force_maintenance(p)
        p.prefetch("hello", session_id="s0")
    assert not [r for r in caplog.records
                if "gate fallback" in r.getMessage().lower()]


def test_missing_model_fresh_floors_is_silent(tmp_path, caplog):
    p = _provider(tmp_path)
    with caplog.at_level(logging.WARNING, logger="limbic"):
        for state in (None, "floors"):
            if state:
                p._storage.set_meta("gate_state", state)
            else:
                p._storage.set_meta("gate_state", "")
            assert p._gate_read_state() == ("floors", None)
    assert not [r for r in caplog.records
                if "gate" in r.getMessage().lower()]
    assert _meta(p)["lifecycle"].get("retry_after") is None


# ── shadow: records, no decision change, promotion gates ────────────────

def test_shadow_records_decision_and_agreement_counters(tmp_path):
    p = _provider(tmp_path)
    _set_gate(p, state="shadow", model_raw=_model_json("relevance"), life={
        "gate_epoch": _iso(_now() - timedelta(days=10)),
        "shadow_started_at": _iso(_now()),
        "last_maintenance_ts": _iso(_now())})
    hi = p._storage.store("hi fact", UID, p._embedder.embed("hi fact"),
                          {"trust_score": 0.5})
    lo = p._storage.store("lo fact", UID, p._embedder.embed("lo fact"),
                          {"trust_score": 0.5})
    rows = [_fact_row(hi, "hi fact", 0.9), _fact_row(lo, "lo fact", 0.1)]
    p._search = lambda q, uid, session_id="", user_message="": list(rows)
    out = p.prefetch("hi or lo", session_id="s1")
    assert "hi fact" in out and "lo fact" in out  # shadow = floors decisions
    ev = {r["fact_id"]: r for r in _events(p, "s1")}
    assert ev[hi]["gate_decision"] == "inject" and ev[hi]["gate_p"] >= 0.5
    assert ev[lo]["gate_decision"] == "abstain" and ev[lo]["gate_p"] < 0.5
    m = _metrics(p)
    assert m["gate_turns"] == 1
    assert m["gate_shadow_agree_inject"] == 1
    assert m["gate_shadow_disagree_abstain"] == 1
    buf = p._session_buffer["s1"]
    assert {e["fact_id"] for e in buf} == {hi, lo}


def _shadow_with_rows(tmp_path, started_days_ago, specs):
    p = _provider(tmp_path)
    started = _now() - timedelta(days=started_days_ago)
    _set_gate(p, state="shadow", model_raw=_model_json("relevance"), life={
        "gate_epoch": _iso(_now() - timedelta(days=60)),
        "shadow_started_at": _iso(started),
        "last_maintenance_ts": _iso(_now() - timedelta(days=2))})
    _seed(p._storage._db_path, [
        dict(spec, ts=_iso(iso)) for spec, iso in zip(
            specs, _timeline(len(specs), started + timedelta(minutes=5),
                             _now() - timedelta(minutes=5)))])
    return p, started


def test_shadow_waits_for_14_days_and_300_graded_rows(tmp_path):
    specs = ([{"relevance": 0.9} for _ in range(300)])
    p, _ = _shadow_with_rows(tmp_path / "a", 13, specs)
    p._maybe_gate_maintenance()
    assert _meta(p)["state"] == "shadow"  # <14d even with 300 rows

    specs = ([{"relevance": 0.9} for _ in range(150)])
    p, _ = _shadow_with_rows(tmp_path / "b", 15, specs)
    p._maybe_gate_maintenance()
    assert _meta(p)["state"] == "shadow"  # 14d but <300 graded rows


def test_shadow_promotes_using_candidate_scores_not_stored_decision(tmp_path):
    # 120 would-abstain rows with 0% continuation, 180 inject rows.
    # Stored gate_decision is deliberately wrong ("abstain" everywhere with
    # fabricated gate_p) to prove promotion recomputes from the candidate.
    specs = ([{"relevance": 0.1, "outcome": "unused",
               "gate_p": 0.01, "gate_decision": "abstain"} for _ in range(120)]
             + [{"relevance": 0.9, "outcome": "continuation",
                 "gate_p": 0.01, "gate_decision": "abstain"}
                for _ in range(180)])
    p, _ = _shadow_with_rows(tmp_path, 15, specs)
    before = _meta(p)
    p._maybe_gate_maintenance()
    m = _meta(p)
    assert m["state"] == "learned"
    assert m["model"] == before["model"]  # promotion does not refit
    due = datetime.fromisoformat(m["lifecycle"]["recal_due_at"])
    assert timedelta(days=29) < due - _now() < timedelta(days=31)
    assert not m["lifecycle"].get("recalibrating")


def test_shadow_promotion_failure_returns_to_floors_with_retry(tmp_path):
    # would-abstain rows: 8/40 continuation = 20% > 10% -> fail.
    specs = ([{"relevance": 0.1,
               "outcome": "continuation" if i < 8 else "unused"}
              for i in range(40)]
             + [{"relevance": 0.9, "outcome": "continuation"}
                for _ in range(260)])
    p, _ = _shadow_with_rows(tmp_path, 15, specs)
    p._maybe_gate_maintenance()
    m = _meta(p)
    assert m["state"] == "floors" and m["model"] == ""
    retry = datetime.fromisoformat(m["lifecycle"]["retry_after"])
    assert timedelta(days=6) < retry - _now() < timedelta(days=8)


# ── learned: subtract-only filter placement and safety rail ──────────────

def _learned_provider(tmp_path):
    p = _provider(tmp_path)
    _set_gate(p, state="learned", model_raw=_model_json("relevance"), life={
        "gate_epoch": _iso(_now() - timedelta(days=60)),
        "shadow_started_at": _iso(_now() - timedelta(days=40)),
        "recal_due_at": _iso(_now() + timedelta(days=20)),
        "last_maintenance_ts": _iso(_now())})
    return p


def test_learned_filter_skips_low_p_candidates_without_traces(tmp_path):
    p = _learned_provider(tmp_path)
    hi = p._storage.store("hi fact", UID, p._embedder.embed("hi fact"),
                          {"trust_score": 0.5})
    lo = p._storage.store("lo fact", UID, p._embedder.embed("lo fact"),
                          {"trust_score": 0.5})
    hi2 = p._storage.store("hi2 fact", UID, p._embedder.embed("hi2 fact"),
                           {"trust_score": 0.5})
    rows = [_fact_row(hi, "hi fact", 0.9), _fact_row(lo, "lo fact", 0.05),
            _fact_row(hi2, "hi2 fact", 0.85)]
    p._search = lambda q, uid, session_id="", user_message="": list(rows)
    bumps = []
    orig = p._storage.bump_retrievals
    p._storage.bump_retrievals = lambda ids, ts: (bumps.append(list(ids)),
                                                  orig(ids, ts))[1]
    query = "relevance test query"
    out = p.prefetch(query, session_id="s1")
    assert "hi fact" in out and "hi2 fact" in out and "lo fact" not in out
    # event rows only for surfaced candidates; no gate_p row for skipped
    ev = _events(p, "s1")
    assert [r["fact_id"] for r in ev] == [hi, hi2]
    assert all(r["gate_p"] is not None and r["gate_decision"] == "inject"
               for r in ev)
    # stored rank/batch_size/gap are W2 post-budget values (pre-gate list)
    by_id = {r["fact_id"]: r for r in ev}
    assert by_id[hi]["rank"] == 0 and by_id[hi]["batch_size"] == 3
    assert by_id[hi]["gap"] == pytest.approx(0.9 - 0.05)
    assert by_id[hi2]["rank"] == 2 and by_id[hi2]["batch_size"] == 3
    assert by_id[hi2]["gap"] == 0.0
    assert all(r["query_chars"] == len(query) for r in ev)
    # skipped candidate: no retrieval bump, no event, no buffer entry
    assert bumps == [[hi, hi2]]
    con = sqlite3.connect(str(p._storage._db_path))
    counts = dict(con.execute(
        "SELECT fact_id, retrieval_count FROM facts WHERE fact_id IN (?,?,?)",
        (hi, lo, hi2)).fetchall())
    con.close()
    assert counts[hi] == 1 and counts[hi2] == 1 and counts[lo] == 0
    assert {e["fact_id"] for e in p._session_buffer["s1"]} == {hi, hi2}
    m = _metrics(p)
    assert m["gate_turns"] == 1
    assert m["gate_skipped_candidates"] == 1
    assert m["gate_injected"] == 2
    assert m["facts_injected"] == 2

    # safety rail: all-low non-empty list keeps highest-p, earliest on tie
    lo1 = p._storage.store("lo1 fact", UID, p._embedder.embed("lo1 fact"),
                           {"trust_score": 0.5})
    lo2 = p._storage.store("lo2 fact", UID, p._embedder.embed("lo2 fact"),
                           {"trust_score": 0.5})
    p._storage.set_meta("gate_model", _model_json("reverse_relevance"))
    rows2 = [_fact_row(lo1, "lo1 fact", 0.9), _fact_row(lo2, "lo2 fact", 0.9)]
    p._search = lambda q, uid, session_id="", user_message="": list(rows2)
    out2 = p.prefetch("low only", session_id="s2")
    assert "lo1 fact" in out2 and "lo2 fact" not in out2
    assert [r["fact_id"] for r in _events(p, "s2")] == [lo1]
    assert p._session_buffer["s2"][0]["fact_id"] == lo1
    m = _metrics(p)
    assert m["gate_turns"] == 2
    assert m["gate_skipped_candidates"] == 2  # 1 + (2-1)
    assert m["gate_injected"] == 3

    # empty post-budget list: zero injected, no error, no counters
    before = _metrics(p)
    p._search = lambda q, uid, session_id="", user_message="": []
    p.prefetch("nothing", session_id="s3")
    after = _metrics(p)
    assert after.get("gate_turns") == before.get("gate_turns")
    assert after.get("gate_injected") == before.get("gate_injected")
    assert after.get("gate_skipped_candidates") == before.get(
        "gate_skipped_candidates")


# ── recalibration ────────────────────────────────────────────────────────

def _enter_recal_shadow(tmp_path, incumbent_relation="relevance"):
    p = _provider(tmp_path)
    incumbent = _model_json(incumbent_relation)
    _set_gate(p, state="learned", model_raw=incumbent, life={
        "gate_epoch": _iso(_now() - timedelta(days=60)),
        "shadow_started_at": _iso(_now() - timedelta(days=50)),
        "recal_due_at": _iso(_now() - timedelta(days=1)),
        "last_maintenance_ts": _iso(_now() - timedelta(days=2))})
    p._maybe_gate_maintenance()
    m = _meta(p)
    assert m["state"] == "shadow"
    assert m["lifecycle"].get("recalibrating") is True
    assert m["model"] == incumbent
    return p, incumbent


def _fresh_specs(n, relation, start, end):
    feature_rows = _label_rows(n, relation)
    out = []
    for feat, ts in zip(feature_rows, _timeline(n, start, end)):
        spec = {k: feat[k] for k in (
            "relevance", "trust_at_surface", "gap", "recency_hours",
            "retrieval_count", "rank", "batch_size", "session_turn",
            "query_chars", "outcome")}
        spec["ts"] = _iso(ts)
        spec["relevance"] = feat["relevance"]
        spec["trust_at_surface"] = feat["trust_at_surface"]
        out.append(spec)
    return out


def test_recal_stays_in_shadow_until_14_days_and_600_fresh_rows(tmp_path):
    p, incumbent = _enter_recal_shadow(tmp_path)
    started = _now() - timedelta(days=15)
    _life(p, shadow_started_at=_iso(started))
    _seed(p._storage._db_path, _fresh_specs(
        599, "trust_rev", started + timedelta(minutes=5),
        _now() - timedelta(minutes=5)))
    _force_maintenance(p)
    assert _meta(p)["state"] == "shadow"  # 599 graded fresh rows
    assert _meta(p)["model"] == incumbent

    # 13 days with 700 rows also stays in shadow.
    p2, inc2 = _enter_recal_shadow(tmp_path / "b")
    started2 = _now() - timedelta(days=13)
    _life(p2, shadow_started_at=_iso(started2))
    _seed(p2._storage._db_path, _fresh_specs(
        700, "trust_rev", started2 + timedelta(minutes=5),
        _now() - timedelta(minutes=5)))
    _force_maintenance(p2)
    assert _meta(p2)["state"] == "shadow"
    assert _meta(p2)["model"] == inc2


def test_recal_replaces_candidate_and_excludes_old_rows(tmp_path):
    p, incumbent = _enter_recal_shadow(tmp_path, "relevance")
    started = _now() - timedelta(days=15)
    _life(p, shadow_started_at=_iso(started))
    # Old biased rows (post-epoch but pre-shadow): must never enter train/eval.
    old_ts = _iso(_now() - timedelta(days=20))
    _seed(p._storage._db_path, [
        {"ts": old_ts, "relevance": 0.9, "outcome": "continuation"}
        for _ in range(400)]
        + [{"ts": old_ts, "relevance": 0.1, "outcome": "unused"}
           for _ in range(400)])
    _seed(p._storage._db_path, _fresh_specs(
        600, "trust_rev", started + timedelta(hours=1),
        _now() - timedelta(hours=1)))
    _force_maintenance(p)
    m = _meta(p)
    assert m["state"] == "learned"
    assert not m["lifecycle"].get("recalibrating")
    assert m["model"] != incumbent
    model = gate.load_gate_model(m["model"])
    assert model["trained_rows"] == 420  # 70% of 600 fresh rows only
    assert model["holdout_metrics"]["rows"] == 180
    assert gate.passes_fit_gate(model["holdout_metrics"])
    assert model["fitted_at"] != "2026-01-01T00:00:00+00:00"
    due = datetime.fromisoformat(m["lifecycle"]["recal_due_at"])
    assert timedelta(days=29) < due - _now() < timedelta(days=31)
    # Candidate learned the fresh evidence (trust positive, relevance negative)
    assert model["weights"][gate.FEATURE_ORDER.index("trust_at_surface")] > 0
    assert model["weights"][gate.FEATURE_ORDER.index("relevance")] < 0


def test_recal_rejects_overfit_candidate_and_restores_incumbent(tmp_path):
    p, incumbent = _enter_recal_shadow(tmp_path, "reverse_relevance")
    started = _now() - timedelta(days=15)
    _life(p, shadow_started_at=_iso(started))
    ts = _timeline(600, started + timedelta(hours=1), _now() - timedelta(hours=1))
    train_rows = _label_rows(420, "relevance")        # in-sample relation
    hold_rows = _label_rows(180, "reverse_relevance")  # flipped out-of-sample
    combined = []
    for feat, t in zip(train_rows, ts[:420]):
        d = dict(feat, ts=_iso(t))
        combined.append(d)
    for feat, t in zip(hold_rows, ts[420:]):
        d = dict(feat, ts=_iso(t))
        combined.append(d)
    _seed(p._storage._db_path, combined)

    # sanity: candidate wins in-sample but loses out-of-sample
    feat_train, feat_hold = train_rows, hold_rows
    cand = gate.fit_gate_model(feat_train, fitted_at="x", seed=0)
    assert gate.evaluate_model(
        cand, feat_train, prior=gate.outcome_rate(feat_train))["auc"] > 0.95
    assert gate.evaluate_model(
        cand, feat_hold, prior=gate.outcome_rate(feat_hold))["auc"] < 0.55

    _force_maintenance(p)
    m = _meta(p)
    assert m["state"] == "learned"
    assert not m["lifecycle"].get("recalibrating")
    assert m["model"] == incumbent  # restored unchanged
    due = datetime.fromisoformat(m["lifecycle"]["recal_due_at"])
    assert timedelta(days=29) < due - _now() < timedelta(days=31)


def test_recal_fit_failure_restores_incumbent(tmp_path):
    p, incumbent = _enter_recal_shadow(tmp_path)
    started = _now() - timedelta(days=15)
    _life(p, shadow_started_at=_iso(started))
    ts = _timeline(600, started + timedelta(hours=1), _now() - timedelta(hours=1))
    _seed(p._storage._db_path, [
        {"ts": _iso(t), "relevance": 0.5, "outcome": "continuation"}
        for t in ts])  # one class only -> candidate fit raises
    _force_maintenance(p)
    m = _meta(p)
    assert m["state"] == "learned"
    assert m["model"] == incumbent
    assert not m["lifecycle"].get("recalibrating")
    assert m["lifecycle"].get("recal_due_at")


# ── maintenance trigger, 24h gate, bounded query, fail-soft ──────────────

def test_maintenance_runs_before_abstain_return_and_gates_24h(tmp_path):
    p = _provider(tmp_path)
    content = "Grace drinks green tea every morning"
    fid = p._storage.store(content, UID, p._embedder.embed(content),
                           {"trust_score": 0.5})
    low = _fact_row(fid, content, 0.01)  # below the relevance floor -> abstain
    p._search = lambda q, uid, session_id="", user_message="": [low]
    out = p.prefetch("unrelated", session_id="s1")
    assert content not in out
    m = _meta(p)
    assert m["state"] == "floors"          # written despite abstain return
    assert m["lifecycle"].get("gate_epoch")
    assert m["lifecycle"].get("last_maintenance_ts")

    # Seed enough separable labelled rows; 24h gate blocks the fit.
    old_epoch = _iso(_now() - timedelta(days=10))
    _set_gate(p, state="floors", life={
        "gate_epoch": old_epoch,
        "last_maintenance_ts": _iso(_now())})
    now = _now()
    _seed(p._storage._db_path, [
        {"ts": _iso(now - timedelta(seconds=300 - i)),
         "relevance": 0.9 if i % 2 == 0 else 0.1,
         "outcome": "continuation" if i % 2 == 0 else "unused"}
        for i in range(300)])
    p._maybe_gate_maintenance()
    assert _meta(p)["model"] == ""          # last_maintenance < 24h ago
    _force_maintenance(p)
    assert _meta(p)["state"] == "shadow"     # 24h elapsed -> fits


def test_maintenance_bounded_to_latest_5000_rows(tmp_path):
    p = _provider(tmp_path)
    old_epoch = _iso(_now() - timedelta(days=30))
    _set_gate(p, state="floors", life={
        "gate_epoch": old_epoch,
        "last_maintenance_ts": _iso(_now() - timedelta(days=2))})
    specs = []
    for i in range(6000):
        specs.append({"ts": _iso(_now() - timedelta(minutes=6000 - i)),
                      "relevance": 0.9 if i % 2 == 0 else 0.1,
                      "outcome": "continuation" if i % 2 == 0 else "unused"})
    _seed(p._storage._db_path, specs)
    p._maybe_gate_maintenance()
    m = _meta(p)
    assert m["state"] == "shadow"
    model = gate.load_gate_model(m["model"])
    assert model["trained_rows"] == int(5000 * 0.7)
    assert model["holdout_metrics"]["rows"] == 5000 - int(5000 * 0.7)


def test_maintenance_exception_leaves_state_unchanged(tmp_path, caplog):
    p = _provider(tmp_path)
    _set_gate(p, state="floors", model_raw="", life={
        "gate_epoch": _iso(_now() - timedelta(days=10)),
        "last_maintenance_ts": _iso(_now() - timedelta(days=2))})
    before = _meta(p)

    def boom(*a, **k):
        raise RuntimeError("db hiccup")

    p._storage.injection_labelled_rows = boom
    with caplog.at_level(logging.WARNING, logger="limbic"):
        p._maybe_gate_maintenance()
    assert _meta(p) == before
    assert [r for r in caplog.records
            if "gate maintenance failed" in r.getMessage().lower()]
    # prefetch also survives (maintenance fail-soft) and still surfaces.
    content = "Grace drinks green tea every morning"
    fid = p._storage.store(content, UID, p._embedder.embed(content),
                           {"trust_score": 0.5})
    p._search = lambda q, uid, session_id="", user_message="": [
        _fact_row(fid, content, 0.9)]
    assert content in p.prefetch("tea", session_id="s1")
    assert _meta(p) == before


# ── no config keys / no new tables / read-only diagnostic ────────────────

def test_no_new_config_keys_or_gate_tables(tmp_path):
    p = _provider(tmp_path)
    assert gate.GATE_P_THRESHOLD == 0.5
    forbidden = ("gate_state", "gate_model", "gate_lifecycle", "gate_mode",
                 "query_mode", "suppression_turns", "gate_threshold",
                 "learned_gate", "gate_enabled")
    assert not [k for k in p._config.keys() if k.lower() in forbidden]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "limbic.yaml"), encoding="utf-8") as fh:
        yaml_text = fh.read().lower()
    assert not [name for name in forbidden if name in yaml_text]
    con = sqlite3.connect(str(p._storage._db_path))
    tables = [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")]
    con.close()
    assert not [t for t in tables if "gate" in t.lower()]
    assert "injection_events" in tables and "_limbic_meta" in tables


def test_diagnostic_script_reports_without_writing(tmp_path):
    p = _provider(tmp_path)
    _set_gate(p, state="learned", model_raw=_model_json("relevance"), life={
        "gate_epoch": _iso(_now() - timedelta(days=60)),
        "shadow_started_at": _iso(_now() - timedelta(days=40)),
        "recal_due_at": _iso(_now() + timedelta(days=20)),
        "last_maintenance_ts": _iso(_now())})
    _seed(p._storage._db_path,
          [{"ts": _iso(_now() - timedelta(hours=1)), "relevance": 0.9}
           for _ in range(5)])
    db_path = p._storage._db_path
    before = hashlib.sha256(open(db_path, "rb").read()).hexdigest()
    meta_before = _meta(p)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = os.path.join(root, "scripts", "fit_gate.py")
    res = subprocess.run(
        [sys.executable, script, "--db", db_path, "--dry-run"],
        capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    report = json.loads(res.stdout)
    assert report["gate_state"] == "learned"
    assert report["gate_model"]["present"] is True
    assert report["read_only"] is True and report["dry_run"] is True
    assert report["labelled_rows_after_gate_epoch"] == 5
    after = hashlib.sha256(open(db_path, "rb").read()).hexdigest()
    assert after == before
    assert _meta(p) == meta_before
