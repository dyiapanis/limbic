#!/usr/bin/env python3
"""Read-only diagnostic for Limbic's W5 learned silence gate.

Usage:
    python scripts/fit_gate.py --db /path/to/limbic.db [--dry-run]

Prints the persisted gate state, lifecycle timestamps, model validity and
labelled-row counts. Opens the SQLite file read-only and never writes state,
activates a model, or fits/overwrites anything (--dry-run is accepted for
symmetry and is a no-op: the tool is always read-only).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sqlite3
import sys


def _load_gate_module():
    here = os.path.dirname(os.path.abspath(__file__))
    gate_path = os.path.join(os.path.dirname(here), "gate.py")
    spec = importlib.util.spec_from_file_location("_limbic_gate_diag", gate_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", required=True, help="path to <profile>/limbic.db")
    ap.add_argument("--dry-run", action="store_true",
                    help="accepted for symmetry; this tool never writes")
    args = ap.parse_args(argv)
    gate = _load_gate_module()

    path = os.path.abspath(os.path.expanduser(args.db))
    if not os.path.exists(path):
        print(f"error: database not found: {path}", file=sys.stderr)
        return 2
    try:
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
    except sqlite3.Error as e:
        print(f"error: cannot open database read-only: {e}", file=sys.stderr)
        return 2

    try:
        meta_rows = db.execute(
            "SELECT key, value FROM _limbic_meta WHERE key IN "
            "('gate_state', 'gate_model', 'gate_lifecycle')").fetchall()
        meta = {r["key"]: r["value"] for r in meta_rows}
        state = (meta.get("gate_state") or "floors").strip() or "floors"
        try:
            life = json.loads(meta.get("gate_lifecycle") or "{}")
            if not isinstance(life, dict):
                life = {}
        except Exception:
            life = {}

        model = None
        model_error = None
        try:
            model = gate.load_gate_model(meta.get("gate_model", ""))
        except gate.GateModelError as e:
            model_error = str(e)

        epoch = life.get("gate_epoch") or ""
        rows = []
        if epoch and db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' "
                "AND name='injection_events'").fetchone():
            rows = [dict(r) for r in db.execute(
                "SELECT * FROM (SELECT id, ts, outcome, relevance, gap, "
                "trust_at_surface, recency_hours, retrieval_count, rank, "
                "batch_size, session_turn, query_chars FROM injection_events "
                "WHERE ts > ? AND outcome IS NOT NULL "
                "ORDER BY ts DESC, id DESC LIMIT 5000) ORDER BY ts ASC, id ASC",
                (epoch,)).fetchall()]
    finally:
        db.close()

    cont = sum(1 for r in rows if r.get("outcome") == "continuation")
    graded = 0
    would_abstain = continuation_abstain = None
    started = life.get("shadow_started_at")
    if started:
        graded = sum(1 for r in rows if str(r.get("ts", "")) >= str(started))
    if state in ("shadow", "learned") and model is not None and rows:
        try:
            if started:
                window = [r for r in rows if str(r.get("ts", "")) >= str(started)]
                if window:
                    would_abstain, continuation_abstain = gate.abstain_stats(
                        model, window)
        except Exception:
            pass

    report = {
        "db": path,
        "gate_state": state,
        "gate_lifecycle": life,
        "gate_model": {
            "present": model is not None,
            "error": model_error,
            "fitted_at": (model or {}).get("fitted_at"),
            "trained_rows": (model or {}).get("trained_rows"),
            "holdout_metrics": (model or {}).get("holdout_metrics"),
            "seed": (model or {}).get("seed"),
        },
        "labelled_rows_after_gate_epoch": len(rows),
        "labelled_continuation": cont,
        "labelled_not_useful": len(rows) - cont,
        "graded_rows_in_shadow_window": graded if started else None,
        "would_abstain_rows": would_abstain,
        "would_abstain_continuation": continuation_abstain,
        "read_only": True,
        "dry_run": bool(args.dry_run),
    }
    print(json.dumps(report, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
