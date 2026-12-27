"""W1 write-path hardening tests: origin, admission gates, length cap,
dedupe reinforcement, write counters, and tool-layer source forwarding.
"""
import hashlib
import json
import math
import os
import sqlite3
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from limbic.identity import UserManifest  # noqa: E402
from limbic.provider import LimbicMemoryProvider  # noqa: E402
from limbic.store_sqlite import SQLiteStorage  # noqa: E402
from limbic.tools import handle_tool_call  # noqa: E402
from limbic.trust import TrustEngine  # noqa: E402

DIMS = 32
MANIFEST_USERS = {
    "grace": {"display_name": "Grace", "scope": "adult",
              "platform_ids": {"mattermost": "g" * 26}, "guardians": []},
}


def _echo_core(tmp_path, text):
    """Minimal core archive (state.db) with one owned message the echo lane reads."""
    db = sqlite3.connect(str(tmp_path / "state.db"))
    db.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, "
               "source TEXT NOT NULL, user_id TEXT, started_at REAL NOT NULL DEFAULT 0)")
    db.execute("CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, "
               "session_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT, "
               "timestamp REAL NOT NULL DEFAULT 0, active INTEGER NOT NULL DEFAULT 1, "
               "_compressed_summary INTEGER NOT NULL DEFAULT 0)")
    db.execute("CREATE TABLE IF NOT EXISTS messages_fts_src (content, tool_name, tool_calls)")
    db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(content, "
               "tool_name, tool_calls, content='messages_fts_src', content_rowid='id')")
    db.execute("INSERT INTO sessions (id, source, user_id) VALUES ('sess-g', 'mattermost', ?)",
               ("g" * 26,))
    cur = db.execute("INSERT INTO messages (session_id, role, content, timestamp) "
                     "VALUES ('sess-g', 'user', ?, 1795848796.0)", (text,))
    db.execute("INSERT INTO messages_fts(rowid, content, tool_name, tool_calls) "
               "VALUES (?,?,'','')", (cur.lastrowid, text))
    db.commit()
    db.close()


class RecordingEmbedder:
    """Deterministic hash embedding: identical text collides, distinct text
    is near-orthogonal — the property the dedupe tests rely on."""
    def __init__(self, dims=DIMS):
        self.dims = dims
        self.inputs = []

    def embed(self, content, is_query=False):
        self.inputs.append(content)
        d = hashlib.sha256((content or "").encode()).digest()
        v = [float(d[i]) - 127.5 for i in range(self.dims)]
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]


class FakeNLI:
    def classify(self, old, new):
        return "neutral", 0.0


def _provider(tmp_path):
    p = LimbicMemoryProvider()
    p._load_config(str(tmp_path))
    p._embedder = RecordingEmbedder()
    p._nli = FakeNLI()
    p._entity_extractor = None
    p._trust = TrustEngine(str(tmp_path / "limbic_params.json"))
    p._storage = SQLiteStorage(str(tmp_path / "limbic.db"), dims=DIMS)
    p._manifest = UserManifest("fixture", MANIFEST_USERS)
    p._session_guardian_of = {}
    p._current_user_id = "grace"
    p._initialised = True
    return p


def _db(tmp_path):
    return sqlite3.connect(str(tmp_path / "limbic.db"))


def _facts(tmp_path):
    con = _db(tmp_path)
    rows = con.execute(
        "SELECT fact_id, content, origin, source, trust_score, last_retrieved, "
        "split_parent_id, split_role FROM facts ORDER BY fact_id").fetchall()
    con.close()
    return rows


def _count(tmp_path):
    return len(_facts(tmp_path))


def _metrics(p):
    return p._storage.get_metrics()


def _split_blob(secret=None):
    s = secret or "sk-ABCDEFGHIJKLMNOPQRSTUV123456"
    return (
        "1. Meridian ledger snapshots run nightly against the accounting "
        f"replica at 2026-09-20 using key {s} for the finance team review and quarterly sign-off in the main vault.\n"
        "2. Nimbus queue workers drain stale uploads before the audit "
        "export each morning at 2026-09-21 and report failures to the ops desk by email each weekday morning.\n"
        "3. Orbit certificate rotation is handled by the platform squad "
        "on the first monday of 2026-09-22 with a staged rollout plan across all regions and both data centres.\n"
        "4. Pulsecard identity tokens expire after ninety days, renewed "
        "by the security group on 2026-09-23 after a compliance check of every active key in the primary rotation slot.\n"
        "5. Vertex depot access badges are reissued by the facilities office on 2026-09-24 for the night shift crew.\n"
    )


# ── provenance ────────────────────────────────────────────────────────

def test_origin_tags_for_every_caller_and_both_storage_paths(tmp_path):
    p = _provider(tmp_path)
    # remember() default -> tool (single-fact path)
    r = p.remember("Grace prefers the blue audit notebook", user_id="grace")
    assert r["status"] == "stored", r
    # seed() -> seed
    r = p.seed("grace", "Grace stores the backup rotation schedule in the vault")
    assert r["status"] == "stored", r
    # on_memory_write -> mirror
    p.on_memory_write("add", "", "Grace keeps the passport in the fireproof safe", None)
    # on_pre_compress -> compaction
    p.on_pre_compress([{"role": "user",
                        "content": "Grace schedules the quarterly fire drill for 2026-09-15."}])
    # archive -> archive (pending echo required)
    p._pending_echo["grace"] = True
    r = p.remember("Grace archives the district audit checklist every sunday",
                   user_id="grace", source="archive")
    assert r["status"] == "stored", r

    orig = {}
    for row in _facts(tmp_path):
        orig.setdefault(row[2], []).append(row[1])
    assert len(orig["tool"]) == 1
    assert len(orig["seed"]) == 1
    assert len(orig["mirror"]) == 1
    assert len(orig["compaction"]) == 1
    assert len(orig["archive"]) == 1
    arch = [r for r in _facts(tmp_path) if r[2] == "archive"][0]
    assert arch[3] == "archive"


def test_maybe_seed_tags_seed(tmp_path):
    p = _provider(tmp_path)
    p._maybe_seed("grace", {"display_name": "Grace"})
    rows = _facts(tmp_path)
    assert rows and all(r[2] == "seed" for r in rows)


def test_split_path_tags_parent_and_children(tmp_path):
    p = _provider(tmp_path)
    r = p.remember(_split_blob(), user_id="grace")
    assert r.get("status") in ("stored", "stored_split"), r
    rows = _facts(tmp_path)
    assert len(rows) >= 3
    assert all(r[2] == "tool" for r in rows)
    parent = [r for r in rows if r[6] is None and r[7] == "parent"]
    children = [r for r in rows if r[7] == "child"]
    assert len(parent) == 1 and len(children) >= 2
    assert all(len(c[1]) <= 1200 for c in children)
    # a non-tool caller on the split path tags parent and children alike
    d2 = tmp_path / "seed"
    d2.mkdir()
    p2 = _provider(d2)
    p2.seed("grace", _split_blob())
    rows2 = _facts(d2)
    assert len(rows2) >= 3 and all(r[2] == "seed" for r in rows2)


def test_write_origins_report_includes_unknown_for_null_rows(tmp_path):
    p = _provider(tmp_path)
    p.remember("Grace prefers the blue audit notebook", user_id="grace")
    # pre-attribution row written directly with NULL origin
    emb = p._embedder.embed("legacy pre-attribution record")
    p._storage.store("legacy pre-attribution record", "grace", emb, {})
    report = p.write_origins()
    by = {row["origin"]: row for row in report["origins"]}
    assert by["tool"]["facts"] == 1
    assert by["unknown"]["facts"] == 1
    assert set(by["tool"]) == {"origin", "facts", "retrieved_share", "avg_trust"}
    assert report["total_facts"] == 2
    st = p.stats()
    assert "write_origins" in st and "write_metrics" in st


# ── hook admission filters ─────────────────────────────────────────────

def test_hook_filters_before_three_slot_slice(tmp_path):
    p = _provider(tmp_path)
    msgs = [
        {"role": "user", "content": "[Cron delivery: nightly digest — rollout is 2026-09-01]"},
        {"role": "user", "content": "# Kanban task t_123: audit the deployment on 2026-09-02"},
        {"role": "user", "content": "Continue from the compressed summary: the release is 2026-09-03"},
        {"role": "user", "content": "Quartz " + " ".join(f"detail{i}" for i in range(60)) + " dated 2026-09-04"},
        {"role": "user", "content": "What is the deployment date for 2026-09-05?"},
        {"role": "user", "content": "I believe the release is scheduled for 2026-09-06"},
        {"role": "user", "content": "The quarterly picnic planning session met again this morning"},
        # four valid candidates — cap must keep only the first three
        {"role": "user", "content": "Amber audit baseline was recorded for 2026-09-10 in the operations ledger"},
        {"role": "user", "content": "Breeze backup drill completed for 2026-09-11 at the secondary site"},
        {"role": "user", "content": "Cobalt certificate renewal happened on 2026-09-12 at the main campus"},
        {"role": "user", "content": "Dune deployment freeze begins on 2026-09-13 for the holiday period"},
    ]
    assert p.on_pre_compress(msgs) == ""
    contents = [r[1] for r in _facts(tmp_path)]
    assert len(contents) == 3, contents
    assert all(c.startswith(("Amber", "Breeze", "Cobalt")) for c in contents)
    assert not any(c.startswith("Dune") for c in contents)
    assert all(r[2] == "compaction" for r in _facts(tmp_path))
    m = _metrics(p)
    assert m["write_rejected_scaffold"] == 3
    assert m["write_rejected_length"] == 1
    assert m["write_rejected_non_memory"] == 3
    assert m["write_stored"] == 3


# ── redaction before embed and split ──────────────────────────────────

def test_redaction_before_embed_and_split(tmp_path):
    p = _provider(tmp_path)
    secret = "sk-ABCDEFGHIJKLMNOPQRSTUV123456"
    r = p.remember(_split_blob(secret), user_id="grace")
    assert r.get("status") in ("stored", "stored_split"), r
    rows = _facts(tmp_path)
    assert all(secret not in row[1] for row in rows)
    assert any("«redacted»" in row[1] for row in rows)
    assert all(secret not in inp for inp in p._embedder.inputs)
    assert any("«redacted»" in inp for inp in p._embedder.inputs)


def test_single_fact_redaction_reaches_stored_text_and_embed(tmp_path):
    p = _provider(tmp_path)
    secret = "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"
    content = f"Grace configures the {secret} token for the audit roster"
    r = p.remember(content, user_id="grace")
    assert r["status"] == "stored", r
    row = [x for x in _facts(tmp_path) if x[0] == r["fact_id"]][0]
    assert secret not in row[1] and "«redacted»" in row[1]
    assert all(secret not in inp for inp in p._embedder.inputs)


# ── length cap ─────────────────────────────────────────────────────────

def test_single_blob_over_cap_rejected_with_zero_rows(tmp_path):
    p = _provider(tmp_path)
    blob = " ".join(f"record{i} entry" for i in range(220))
    assert len(blob) > 3000
    r = p.remember(blob, user_id="grace")
    assert r["status"] == "rejected_length", r
    assert _count(tmp_path) == 0
    assert _metrics(p)["write_rejected_length"] == 1


def test_oversize_split_child_rejected_with_zero_rows(tmp_path):
    p = _provider(tmp_path)
    blob = ("1. " + " ".join(f"alpha{i} note" for i in range(140))
            + "\n2. " + " ".join(f"beta{i} note" for i in range(140)))
    assert len(blob) > 2400
    r = p.remember(blob, user_id="grace")
    assert r["status"] == "rejected_length", r
    assert _count(tmp_path) == 0
    assert _metrics(p)["write_rejected_length"] == 1


def test_normal_fact_unaffected_by_cap(tmp_path):
    p = _provider(tmp_path)
    r = p.remember("Grace uses the standing desk on tuesdays", user_id="grace")
    assert r["status"] == "stored"
    assert _count(tmp_path) == 1


# ── dedupe reinforcement ───────────────────────────────────────────────

def test_dedupe_reinforces_survivor_and_saturates(tmp_path):
    p = _provider(tmp_path)
    content = "Grace rotates the audit ledger encryption keys on fridays"
    first = p.remember(content, user_id="grace")
    assert first["status"] == "stored"
    fid = first["fact_id"]
    assert p._storage.get(fid)["trust_score"] == 0.5
    assert p._storage.get(fid)["last_retrieved"] is None

    second = p.remember(content, user_id="grace")
    assert second["status"] == "deduplicated"
    assert second["fact_id"] == fid
    after = p._storage.get(fid)
    assert after["trust_score"] == pytest.approx(0.52)
    assert after["last_retrieved"] is not None
    assert _count(tmp_path) == 1
    m = _metrics(p)
    assert m["write_stored"] == 1 and m["write_dedup"] == 1 and m["write_reinforced"] == 1

    # saturation at the cap
    p._storage.update(fid, trust_score=0.94)
    p.remember(content, user_id="grace")
    assert p._storage.get(fid)["trust_score"] == pytest.approx(0.95)
    p.remember(content, user_id="grace")
    assert p._storage.get(fid)["trust_score"] == pytest.approx(0.95)
    assert _metrics(p)["write_reinforced"] == 3


def test_split_child_dedupe_reinforces_existing_fact(tmp_path):
    p = _provider(tmp_path)
    blob = _split_blob()
    sections = blob.strip().splitlines()
    # pre-store the first section verbatim (with its list marker) as an atomic fact
    pre = p.remember(sections[0], user_id="grace")
    assert pre["status"] == "stored", pre
    fid = pre["fact_id"]
    r = p.remember(blob, user_id="grace")
    assert r.get("status") in ("stored", "stored_split"), r
    assert p._storage.get(fid)["trust_score"] == pytest.approx(0.52)
    m = _metrics(p)
    assert m["write_dedup"] == 1
    assert m["write_reinforced"] == 1
    assert m["write_stored_split"] == 1


# ── echo lane + tool source forwarding ─────────────────────────────────

def test_tool_forwards_source_only_when_present(tmp_path):
    p = _provider(tmp_path)
    p._session_user_id["s1"] = "grace"
    seen = {}

    def fake_remember(content, user_id=None, session_id=None):
        seen["kwargs"] = {"user_id": user_id, "session_id": session_id}
        return {"status": "stored", "fact_id": 1}

    p.remember = fake_remember
    handle_tool_call(p, "remember", {"content": "hello there"}, session_id="s1")
    assert set(seen["kwargs"]) == {"user_id", "session_id"}

    seen2 = {}

    def fake_remember2(content, user_id=None, session_id=None, source=None):
        seen2["source"] = source
        return {"status": "stored", "fact_id": 1}

    p.remember = fake_remember2
    handle_tool_call(p, "remember", {"content": "hello there", "source": "archive"},
                     session_id="s1")
    assert seen2["source"] == "archive"


def test_tool_archive_source_requires_and_consumes_pending_echo(tmp_path):
    p = _provider(tmp_path)
    p._session_user_id["s1"] = "grace"
    _echo_core(tmp_path, "Grace archived the district roster zebra review quarterly")

    # no pending echo -> rejected at provider layer through the tool
    r = json.loads(handle_tool_call(
        p, "remember", {"content": "Grace archives the district roster monthly",
                        "source": "archive"}, session_id="s1"))
    assert r["status"] == "rejected_archive", r
    assert _count(tmp_path) == 0

    # recall on no_confident_match surfaces the archive echo and arms the flag
    out = p.recall("zebra", session_id="s1")
    assert out["status"] == "no_confident_match", out
    assert out.get("echo", {}).get("label"), out
    assert p._pending_echo.get("grace") is True

    # pending echo -> admitted once with archive provenance, then consumed
    r = json.loads(handle_tool_call(
        p, "remember", {"content": "Grace archives the district roster monthly",
                        "source": "archive"}, session_id="s1"))
    assert r.get("status") == "stored", r
    rows = _facts(tmp_path)
    assert rows[0][2] == "archive" and rows[0][3] == "archive"
    r2 = json.loads(handle_tool_call(
        p, "remember", {"content": "Grace archives a second district roster monthly",
                        "source": "archive"}, session_id="s1"))
    assert r2["status"] == "rejected_archive", r2
    assert _count(tmp_path) == 1


# ── counter sites on rejections ────────────────────────────────────────

def test_rejection_counters_without_stored_rows(tmp_path):
    p = _provider(tmp_path)
    assert p.remember("yes ok", user_id="grace")["status"] == "rejected_fragment"
    p._manifest = None  # no manifest fallback: room-shaped id survives to the shape gate
    assert p.remember("Grace fact", user_id="d" * 26)["status"] == "rejected_room_scoped"
    p._is_ephemeral_date_fact = lambda c: True
    assert p.remember("Grace records the weekly roster entry")["status"] == "rejected_ephemeral_date"
    p._is_ephemeral_date_fact = lambda c: False
    doc = "# Alpha section\n\n# Beta section\n\n" + " ".join(f"prose{i} line" for i in range(200))
    assert p.remember(doc, user_id="grace")["status"] == "rejected_not_memory"
    assert p.remember("[OUT-OF-BAND USER MESSAGE] Grace says hello there today",
                      user_id="grace")["status"] == "rejected_host_frame"
    assert _count(tmp_path) == 0
    m = _metrics(p)
    assert m["write_rejected_fragment"] == 1
    assert m["write_rejected_room"] == 1
    assert m["write_rejected_ephemeral"] == 1
    assert m["write_rejected_non_memory"] == 1
    assert m["write_rejected_scaffold"] == 1
    assert m.get("write_stored", 0) == 0
