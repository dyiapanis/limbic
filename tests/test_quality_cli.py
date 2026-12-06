"""Backup lane regression tests (`limbic backup` subcommand).

The telemetry strip (owner order 2026-12-06) removed the quality report;
the data-safety lane it carried — timestamped VACUUM INTO snapshots —
survives as its own subcommand. These tests pin the roundtrip: verified
copy, timestamped name, and CLI wiring including the missing-store exit.
"""
import importlib.util
import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

SCHEMA = """
CREATE TABLE facts (
    fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
    content TEXT NOT NULL, user_id TEXT NOT NULL,
    trust_score REAL DEFAULT 0.5, retrieval_count INTEGER DEFAULT 0, last_retrieved TEXT,
    matured_at TEXT, atrophy_marked_at TEXT,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
"""


def _iso(days_ago: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat()


def test_status_orphan_flag_never_lies_about_the_sentinel(tmp_path):
    """R7 combined-review MUST-FIX: count_orphan_vectors() returns -1 when
    the count FAILED — 'detected' must stay strictly positive, so a failed
    count is an honest sentinel, never a fake positive (or the flag would
    cry orphan on every transient SQL error)."""
    cli = _load_cli()
    assert cli._orphan_detected(-1) is False
    assert cli._orphan_detected(0) is False
    assert cli._orphan_detected(1) is True
    assert cli._orphan_detected(67) is True


def _load_cli():
    """Import cli.py without triggering limbic/__init__ (which pulls provider.py
    → agent.*, unavailable outside Hermes) — same pattern as test_model_pins."""
    if "limbic_cli" in sys.modules:
        return sys.modules["limbic_cli"]
    spec = importlib.util.spec_from_file_location("limbic_cli", REPO / "cli.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["limbic_cli"] = mod
    spec.loader.exec_module(mod)
    return mod


def _store(tmp_path: Path) -> Path:
    db = tmp_path / "limbic.db"
    con = sqlite3.connect(db)
    con.executescript(SCHEMA)
    rows = [
        ("x" * 35, "u1", 0.01, 0, None, None, _iso(100)),
        ("y" * 100, "u1", 0.15, 0, _iso(1), None, _iso(90)),
        ("z" * 700, "u1", 0.25, 3, _iso(40), None, _iso(80)),
        ("w" * 1200, "u2", 0.55, 10, _iso(1), "2026-01-01 00:00:00", _iso(70)),
        ("v" * 500, "u2", 0.90, 1, _iso(1), "2026-01-02 00:00:00", _iso(60)),
    ]
    con.executemany(
        "INSERT INTO facts (content, user_id, trust_score, retrieval_count, last_retrieved,"
        " matured_at, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?)",
        [(*r, r[6]) for r in rows],
    )
    con.commit()
    con.close()
    return db


def test_backup_store_roundtrip(tmp_path):
    cli = _load_cli()
    db = _store(tmp_path)
    out = cli.backup_store(db, tmp_path / "backups", "tprof")
    b = Path(out["path"])
    assert out["integrity"] == "ok" and out["facts"] == 5 and b.exists()
    assert b.name.startswith("tprof-limbic-") and b.suffix == ".db"
    import time
    time.sleep(1.1)
    out2 = cli.backup_store(db, tmp_path / "backups", "tprof")
    assert out2["path"] != out["path"] and Path(out2["path"]).exists()


def test_cli_backup_end_to_end(tmp_path, capsys):
    cli = _load_cli()
    home = tmp_path / "beta"
    (home / "logs").mkdir(parents=True)
    db = _store(home)
    cli.main(["--hermes-home", str(home), "backup", "--backup-dir", str(tmp_path / "bk")])
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["facts"] == 5 and Path(parsed["path"]).exists()
    assert Path(parsed["path"]).name.startswith("beta-limbic-")
    # store path is derived from --hermes-home when --db is absent
    # missing store exits 1
    missing = tmp_path / "empty-home"
    missing.mkdir()
    try:
        cli.main(["--hermes-home", str(missing), "backup",
                  "--backup-dir", str(tmp_path / "bk2")])
        raise AssertionError("missing store must exit non-zero")
    except SystemExit as e:
        assert e.code == 1
