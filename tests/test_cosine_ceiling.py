"""Cosine ceiling (write path) — at ≥ 0.95 the embedding outranks the NLI label.

The audit's strongest real pair sat at cosine 0.978 with both sides stored
for months because the NLI label outranked cosine at every band. The ceiling
closes exactly that band: the write dedups against the closest fact at or
above 0.95 before the NLI is consulted, regardless of label. The 0.60→0.95
bands keep the NLI as arbiter (pinned at the boundary below, 0.94 vs 0.98).

Model-free — embedder and NLI are stubbed, so this runs on a bare checkout
without downloading the ONNX models.

Demotion at the ceiling (owner ruling 2026-12-06): a contradiction verdict
plus correction wording docks the target's trust like every other band; a
bare verdict stays record-only (evidence row on the dedup target).
"""
import math
import threading

from limbic.provider import LimbicMemoryProvider
from limbic.store_sqlite import SQLiteStorage
from limbic.trust import TrustEngine

DIMS = 8
BASE = [1.0] + [0.0] * (DIMS - 1)  # unit vector — cosine anchor


def _pairvec(t):
    """A vector whose cosine against BASE is exactly t."""
    return [t, math.sqrt(1.0 - t * t)] + [0.0] * (DIMS - 2)


class StubNLI:
    def __init__(self, label="contradiction"):
        self.label = label
        self.calls = 0

    def classify(self, a, b):
        self.calls += 1
        return self.label


class StubEmbedder:
    """Exact vectors per text. Unknown texts default to cosine 0.5 vs BASE,
    safely below every band gate."""

    def __init__(self, mapping):
        self._mapping = mapping

    def embed(self, text):
        return list(self._mapping.get(text, [0.5, math.sqrt(0.75)] + [0.0] * (DIMS - 2)))


def make_provider(tmp_path, mapping, nli_label="contradiction"):
    """Provider with real storage/trust and stubbed model layers."""
    store = SQLiteStorage(str(tmp_path / "limbic.db"), dims=DIMS)
    trust = TrustEngine(str(tmp_path / "limbic_params.json"))
    trust._set("max_corrections_per_turn", 3)
    trust._set("relevance_floor", 0.25)
    p = LimbicMemoryProvider.__new__(LimbicMemoryProvider)
    p._storage = store
    p._trust = trust
    p._nli = StubNLI(nli_label)
    p._embedder = StubEmbedder(mapping)
    p._entity_extractor = None
    p._initialised = True
    p._lock = threading.RLock()
    p._config = {}
    p._session_buffer = {}
    p._session_lock = threading.RLock()
    p._component_scores = {"embedding": [], "trust": [], "activation": []}
    p._centroid_cache = {}
    p._centroid_writes = 0
    p._centroid_cache_hits = 0
    p._centroid_cache_misses = 0
    p._atrophy_marked_count = 0
    p._atrophy_swept_count = 0
    p._get_user_id = lambda sid: "grace"
    p._detect_subject_user = lambda content, uid: None
    p._is_ephemeral_date_fact = lambda c: False
    p._compute_surprise = lambda emb, uid: 0.5
    p._check_organic_atrophy = lambda *a, **k: None
    return p, store, trust


NEW = "The deploy window for the analytics service is Sunday 03:00."
DUP98 = "The deploy window for the analytics service is Sunday 03:00. 03:00 UTC."  # 0.98 vs NEW
DUP96 = "Deploy window for the analytics service: Sunday, 03:00 UTC (0.96)"      # 0.96 vs NEW
BAND94 = "The analytics service deploy window moved to Sunday 09:00 (0.94)"      # 0.94 vs NEW
CORR98 = "The deploy window for the analytics service is actually not Sunday 03:00."  # 0.98, cue-bearing

MAPPING = {NEW: BASE, DUP98: _pairvec(0.98), DUP96: _pairvec(0.96), BAND94: _pairvec(0.94),
           CORR98: _pairvec(0.98)}

FACT_COUNT = "SELECT COUNT(*) FROM facts WHERE user_id='grace'"


def _store_raw(store, i, vec, trust=0.5):
    return store.store(
        content=f"existing fact {i}",
        user_id="grace",
        embedding=vec,
        metadata={"trust_score": trust, "created_at": "2026-09-01T00:00:00+00:00"},
    )


def test_ceiling_overrides_contradiction_label(tmp_path):
    """Regression (audit pair at cosine 0.978): at ≥ 0.95 the write dedups
    even though the NLI labelled it a contradiction — no second copy, no
    link pair (links JOIN two real facts). A BARE contradiction verdict
    writes no penalty — demotion needs the correction wording (pinned
    below). The verdict still lands on the record: its evidence (incoming
    text + cosine) is persisted on the dedup TARGET (R2 ruling — dedup
    only the write, keep the record)."""
    p, store, _ = make_provider(tmp_path, MAPPING, nli_label="contradiction")
    first = p.remember(NEW, user_id="grace")
    second = p.remember(DUP98, user_id="grace")

    assert first["status"] == "stored"
    assert second["status"] == "deduplicated"
    assert second["fact_id"] == first["fact_id"]
    assert store._db.execute(FACT_COUNT).fetchone()[0] == 1          # one retained
    assert p._nli.calls == 1            # label consulted once — for the flag
    assert second["contradicted_ids"] == [first["fact_id"]]          # flag recorded
    assert store.get(first["fact_id"])["trust_score"] == 0.5          # bare verdict docks nothing
    assert store.count_open_contradictions("grace") == 0              # no link pair
    rows = store.absorbed_contradictions(first["fact_id"])
    assert len(rows) == 1                                             # evidence persisted
    assert rows[0]["content"] == DUP98                                # full incoming text
    assert rows[0]["nli_score"] is None            # fake NLI exposes no score surface


def test_ceiling_correction_cue_demotes_target(tmp_path):
    """Owner ruling (2026-12-06): corrections demote the corrected fact —
    the ceiling band obeys the same rule as every other band. A
    correction-worded contradiction at 0.98 docks the TARGET's trust with
    the same floored penalty as the sub-ceiling band; the bare label
    without the wording stays record-only (pinned above)."""
    p, store, _ = make_provider(tmp_path, MAPPING, nli_label="contradiction")
    p._trust._set("correction_penalty", 0.2)
    p._trust._set("correction_floor", 0.30)
    first = p.remember(NEW, user_id="grace")
    second = p.remember(CORR98, user_id="grace")

    expected = max(min(0.5, 0.30), 0.5 - 0.2)
    assert second["status"] == "deduplicated"
    assert second["fact_id"] == first["fact_id"]
    assert store._db.execute(FACT_COUNT).fetchone()[0] == 1           # still one fact
    assert store.get(first["fact_id"])["trust_score"] == expected     # demoted
    assert store.count_open_contradictions("grace") == 0               # still no link pair
    rows = store.absorbed_contradictions(first["fact_id"])
    assert len(rows) == 1                                              # evidence persisted too
    assert rows[0]["content"] == CORR98


def test_ceiling_dedups_against_the_closest_fact(tmp_path):
    """Two facts above the ceiling: the write dedups against the CLOSEST
    one (0.98 > 0.96), not merely the first above 0.95 — and a non-
    contradiction label leaves no flag on the return."""
    p, store, _ = make_provider(tmp_path, MAPPING, nli_label="entailment")
    _store_raw(store, 1, _pairvec(0.96))
    closest = _store_raw(store, 2, _pairvec(0.98))
    result = p.remember(NEW, user_id="grace")

    assert result["status"] == "deduplicated"
    assert result["fact_id"] == closest
    assert "contradicted_ids" not in result          # entailment → no flag
    assert store._db.execute(FACT_COUNT).fetchone()[0] == 2           # nothing stored


def test_band_below_ceiling_keeps_contradiction_behaviour(tmp_path):
    """Band pin at the boundary: 0.94 stays inside the NLI's authority —
    contradiction stores the correction, penalises the old fact, links."""
    p, store, _ = make_provider(tmp_path, MAPPING, nli_label="contradiction")
    _store_raw(store, 1, _pairvec(0.94), trust=0.9)
    result = p.remember(NEW, user_id="grace")

    assert result["status"] == "stored"
    assert store._db.execute(FACT_COUNT).fetchone()[0] == 2
    assert p._nli.calls == 1
    assert store.count_open_contradictions("grace") == 1
