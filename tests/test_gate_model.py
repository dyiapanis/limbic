"""W5 pure gate math: logistic fit, numeric guards, validation, gates."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from limbic import gate  # noqa: E402


def _rows(n=300, *, constant_feature=False, missing=False):
    rows = []
    for i in range(n):
        useful = i % 2 == 0
        rel = 0.9 if useful else 0.1
        rows.append({
            "relevance": rel,
            "gap": 0.0,
            "trust_at_surface": 0.5,
            "recency_hours": None if (missing and i % 3 == 0) else 1.0,
            "retrieval_count": 0,
            "rank": 0 if constant_feature else i % 3,
            "batch_size": 1,
            "session_turn": 1,
            "query_chars": 5,
            "outcome": "continuation" if useful else "unused",
        })
    return rows


def test_fit_is_deterministic_and_class_balanced():
    rows = _rows(300)
    train, holdout = gate.split_70_30(rows)
    m1 = gate.fit_gate_model(train, fitted_at="2026-01-01T00:00:00+00:00", seed=0)
    m2 = gate.fit_gate_model(train, fitted_at="2026-01-01T00:00:00+00:00", seed=0)
    assert gate.dump_gate_model(m1) == gate.dump_gate_model(m2)
    assert len(m1["weights"]) == len(m1["means"]) == len(m1["stds"]) == 9
    assert m1["feature_order"] == list(gate.FEATURE_ORDER)
    assert m1["schema_version"] == gate.SCHEMA_VERSION
    assert m1["seed"] == 0
    metrics = gate.evaluate_model(m1, holdout, prior=gate.outcome_rate(train))
    assert metrics["auc"] >= 0.99
    assert gate.passes_fit_gate(metrics)
    assert metrics["brier"] < metrics["prior_brier"]


def test_constant_feature_std_clamped_zero_contribution_no_nan():
    rows = _rows(300, constant_feature=True)
    train, holdout = gate.split_70_30(rows)
    m = gate.fit_gate_model(train, fitted_at="x", seed=0)
    idx = gate.FEATURE_ORDER.index("rank")
    assert m["stds"][idx] == 1.0  # std=0 clamped to 1.0
    assert m["means"][idx] == 0.0
    assert abs(m["weights"][idx]) < 1e-12  # constant column contributes zero
    assert all(np.isfinite(v) for k in ("weights", "means", "stds")
               for v in m[k])
    assert np.isfinite(m["intercept"])
    raw = gate.dump_gate_model(m)
    assert "NaN" not in raw and "Infinity" not in raw
    # A constant-but-nonzero feature also stores std=1.0 and no NaN.
    for r in rows:
        r["query_chars"] = 7
    train, _ = gate.split_70_30(rows)
    m2 = gate.fit_gate_model(train, fitted_at="x", seed=0)
    qi = gate.FEATURE_ORDER.index("query_chars")
    assert m2["means"][qi] == 7.0 and m2["stds"][qi] == 1.0
    assert np.isfinite(gate.score_matrix(m2, holdout)).all()


def test_missing_feature_imputed_at_training_mean():
    rows = _rows(300, missing=True)
    train, holdout = gate.split_70_30(rows)
    m = gate.fit_gate_model(train, fitted_at="x", seed=0)
    idx = gate.FEATURE_ORDER.index("recency_hours")
    present = [r["recency_hours"] for r in train if r["recency_hours"] is not None]
    assert abs(m["means"][idx] - float(np.mean(present))) < 1e-12
    base = dict(holdout[0])
    with_missing = dict(base, recency_hours=None)
    with_mean = dict(base, recency_hours=m["means"][idx])
    assert gate.score_row(m, with_missing) == pytest.approx(
        gate.score_row(m, with_mean))
    # A feature column with no observed values at all: mean 0, std 1.
    for r in rows:
        r["recency_hours"] = None
    train, _ = gate.split_70_30(rows)
    m2 = gate.fit_gate_model(train, fitted_at="x", seed=0)
    assert m2["means"][idx] == 0.0 and m2["stds"][idx] == 1.0
    assert np.isfinite(gate.score_row(m2, dict(base, recency_hours=None)))


def test_load_gate_model_validation():
    rows = _rows(300)
    train, _ = gate.split_70_30(rows)
    m = gate.fit_gate_model(train, fitted_at="x", seed=0)
    raw = gate.dump_gate_model(m)
    loaded = gate.load_gate_model(raw)
    for k in ("weights", "means", "stds"):
        assert len(loaded[k]) == 9

    assert gate.dump_gate_model(loaded) == raw
    bad_cases = [
        "",
        "{}",
        "{not json",
        json.dumps(dict(m, schema_version=2)),
        json.dumps(dict(m, feature_order=list(reversed(gate.FEATURE_ORDER)))),
        json.dumps(dict(m, weights=m["weights"][:8])),
        json.dumps(dict(m, means=m["means"][:9] + [1.0])),
        json.dumps(dict(m, stds=[0.0] + m["stds"][1:])),
        json.dumps(dict(m, weights=["x"] + m["weights"][1:])),
        json.dumps(dict(m, intercept=float("nan"))),
    ]
    for raw in bad_cases:
        with pytest.raises(gate.GateModelError):
            gate.load_gate_model(raw)
    non_finite = raw.replace(json.dumps(m["weights"][0]), "NaN", 1)
    with pytest.raises(gate.GateModelError):
        gate.load_gate_model(non_finite)


def test_fit_gate_failure_cases():
    # class prior model (all features identical) -> AUC 0.5, Brier == prior.
    rows = _rows(300, constant_feature=True)
    for r in rows:
        r["relevance"] = 0.5
    train, holdout = gate.split_70_30(rows)
    m = gate.fit_gate_model(train, fitted_at="x", seed=0)
    metrics = gate.evaluate_model(m, holdout, prior=gate.outcome_rate(train))
    assert not gate.passes_fit_gate(metrics)
    assert metrics["auc"] == pytest.approx(0.5)
    # training slice missing a class fails directly
    with pytest.raises(gate.GateFitError):
        gate.fit_gate_model([dict(r, outcome="continuation") for r in rows[:10]],
                            fitted_at="x")
    with pytest.raises(gate.GateFitError):
        gate.fit_gate_model(rows[:3], fitted_at="x")
    with pytest.raises(gate.GateFitError):
        gate.fit_gate_model([dict(rows[0], outcome="bogus")]
                            + [dict(r) for r in rows[1:]], fitted_at="x")


def test_promoted_safety_gates_boundaries():
    assert not gate.promoted(29, 0, 100)
    assert gate.promoted(30, 3, 100)        # 10% continuation is allowed
    assert not gate.promoted(30, 4, 100)    # >10% continuation rejected
    assert gate.promoted(30, 0, 60)         # exactly 50% share allowed
    assert not gate.promoted(31, 0, 60)     # >50% share rejected
    assert not gate.promoted(30, 0, 0)
