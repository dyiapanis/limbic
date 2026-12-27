"""W5 learned silence gate: pure-numpy logistic combiner over W2 features.

The model is 9 standardised weights + an intercept, stored per profile as JSON
in ``_limbic_meta.gate_model``. Nothing here touches I/O, network or state;
provider.py owns the persisted lifecycle and calls these helpers.

Missing feature values are imputed with the raw training mean at fit time and
again at inference (so the z-scored value is always 0). A constant feature
(std < 1e-12) stores std=1.0 so it contributes zero instead of NaN.
"""
from __future__ import annotations

import json
import math
from typing import Iterable

import numpy as np

FEATURE_ORDER = (
    "relevance", "gap", "trust_at_surface", "recency_hours",
    "retrieval_count", "rank", "batch_size", "session_turn", "query_chars",
)
SCHEMA_VERSION = 1
GATE_P_THRESHOLD = 0.5
GATE_SEED = 0
MIN_FIT_ROWS = 300
MIN_CLASS_ROWS = 30
HOLDOUT_AUC_FLOOR = 0.55
L2_REG = 1.0
_STD_EPS = 1e-12


class GateModelError(ValueError):
    """Stored gate_model is missing or fails validation."""


class GateFitError(ValueError):
    """Training data cannot produce a valid candidate model."""


def _labels(rows: Iterable[dict]) -> np.ndarray:
    out = []
    for r in rows:
        outcome = r.get("outcome")
        if outcome == "continuation":
            out.append(1.0)
        elif outcome in ("correction", "unused"):
            out.append(0.0)
        else:
            raise GateFitError(f"unknown outcome label: {outcome!r}")
    return np.asarray(out, dtype=float)


def _raw_matrix(rows: Iterable[dict]) -> np.ndarray:
    rows = list(rows)
    x = np.full((len(rows), len(FEATURE_ORDER)), np.nan, dtype=float)
    for i, r in enumerate(rows):
        for j, name in enumerate(FEATURE_ORDER):
            v = r.get(name)
            if v is None:
                continue
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(f):
                x[i, j] = f
    return x


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def split_70_30(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Chronological 70/30 split: rows are expected oldest-first."""
    cut = int(len(rows) * 0.7)
    return list(rows[:cut]), list(rows[cut:])


def class_weights(y: np.ndarray) -> np.ndarray:
    """Class-balanced sample weights: each class carries half the weight."""
    n = len(y)
    n_pos = float(np.sum(y == 1))
    n_neg = float(n - n_pos)
    if n_pos <= 0 or n_neg <= 0:
        raise GateFitError("both classes are required")
    return np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))


def fit_gate_model(rows: list[dict], *, fitted_at: str,
                   seed: int = GATE_SEED) -> dict:
    """Fit L2-regularised class-balanced logistic regression (IRLS).

    Deterministic: no random initialisation or sampling. Raises GateFitError
    when prerequisites or numeric checks fail.
    """
    rows = list(rows)
    y = _labels(rows)
    n_pos = int(np.sum(y == 1))
    n_neg = len(y) - n_pos
    # Count thresholds (300 rows / 30 per class) belong to the lifecycle
    # before the 70/30 split; a valid slice only needs both classes present.
    if len(rows) < 4 or n_pos < 2 or n_neg < 2:
        raise GateFitError(
            f"need at least 2 rows per class, got {n_pos}/{n_neg}")

    x = _raw_matrix(rows)
    finite = np.isfinite(x)
    counts = finite.sum(axis=0)
    safe_counts = np.maximum(counts, 1)
    means = np.where(counts > 0,
                     np.where(finite, x, 0.0).sum(axis=0) / safe_counts, 0.0)
    dev = np.where(finite, x - means, 0.0)
    var = np.where(counts > 0, (dev * dev).sum(axis=0) / safe_counts, 0.0)
    means = np.where(np.isfinite(means), means, 0.0)
    stds = np.sqrt(np.maximum(var, 0.0))
    stds = np.where(np.isfinite(stds) & (stds >= _STD_EPS), stds, 1.0)
    # Impute missing at the raw training mean -> 0.0 after z-scoring.
    x = np.where(finite, x, means)
    xz = (x - means) / stds
    if not (np.all(np.isfinite(xz)) and np.all(np.isfinite(means))
            and np.all(np.isfinite(stds))):
        raise GateFitError("non-finite standardisation parameters")

    w = class_weights(y)
    a = np.hstack([np.ones((len(xz), 1)), xz])
    beta = np.zeros(a.shape[1], dtype=float)
    reg_diag = np.concatenate([[0.0], np.full(len(FEATURE_ORDER), L2_REG)])
    for _ in range(100):
        p = _sigmoid(a @ beta)
        w_eff = np.maximum(w * p * (1.0 - p), 1e-6)
        grad = a.T @ (w * (p - y)) + reg_diag * beta
        hess = (a * w_eff[:, None]).T @ a + np.diag(reg_diag)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        beta = beta - step
        if not np.all(np.isfinite(beta)):
            raise GateFitError("non-finite coefficients")
        if float(np.max(np.abs(step))) < 1e-8:
            break

    if not np.all(np.isfinite(beta)):
        raise GateFitError("non-finite coefficients")
    return {
        "schema_version": SCHEMA_VERSION,
        "feature_order": list(FEATURE_ORDER),
        "weights": [float(v) for v in beta[1:]],
        "intercept": float(beta[0]),
        "means": [float(v) for v in means],
        "stds": [float(v) for v in stds],
        "fitted_at": fitted_at,
        "trained_rows": len(rows),
        "holdout_metrics": {},
        "seed": int(seed),
    }


def load_gate_model(raw: str) -> dict:
    """Parse and validate a stored gate_model JSON string."""
    if not raw or not str(raw).strip():
        raise GateModelError("gate_model missing")
    try:
        obj = json.loads(raw)
    except Exception as e:
        raise GateModelError(f"gate_model is not valid JSON: {e}") from e
    if not isinstance(obj, dict):
        raise GateModelError("gate_model is not a JSON object")
    if obj.get("schema_version") != SCHEMA_VERSION:
        raise GateModelError(f"unknown schema_version: {obj.get('schema_version')!r}")
    order = obj.get("feature_order")
    if not isinstance(order, list) or list(order) != list(FEATURE_ORDER):
        raise GateModelError("feature_order does not match the 9-feature order")

    def _vec(name: str, *, positive: bool = False) -> list[float]:
        v = obj.get(name)
        if not isinstance(v, list) or len(v) != len(FEATURE_ORDER):
            raise GateModelError(f"{name} must have {len(FEATURE_ORDER)} values")
        out: list[float] = []
        for val in v:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise GateModelError(f"{name} contains a non-numeric value")
            f = float(val)
            if not math.isfinite(f):
                raise GateModelError(f"{name} contains a non-finite value")
            if positive and f <= 0.0:
                raise GateModelError(f"{name} must be positive")
            out.append(f)
        return out

    weights = _vec("weights")
    means = _vec("means")
    stds = _vec("stds", positive=True)
    intercept = obj.get("intercept")
    if isinstance(intercept, bool) or not isinstance(intercept, (int, float)):
        raise GateModelError("intercept must be numeric")
    intercept = float(intercept)
    if not math.isfinite(intercept):
        raise GateModelError("intercept must be finite")

    model = dict(obj)
    model.update({
        "schema_version": SCHEMA_VERSION,
        "feature_order": list(FEATURE_ORDER),
        "weights": weights,
        "intercept": intercept,
        "means": means,
        "stds": stds,
    })
    return model


def dump_gate_model(model: dict) -> str:
    """Deterministic JSON serialisation for _limbic_meta.gate_model."""
    return json.dumps(model, sort_keys=True, allow_nan=False)


def score_matrix(model: dict, rows: Iterable[dict]) -> np.ndarray:
    """P(useful) for each feature-row, imputing missing values as the mean."""
    weights = np.asarray(model["weights"], dtype=float)
    means = np.asarray(model["means"], dtype=float)
    stds = np.asarray(model["stds"], dtype=float)
    intercept = float(model["intercept"])
    x = _raw_matrix(rows)
    if x.size == 0:
        return np.zeros(0, dtype=float)
    x = np.where(np.isfinite(x), x, means)
    z = (x - means) / stds
    return _sigmoid(intercept + z @ weights)


def score_row(model: dict, row: dict) -> float:
    return float(score_matrix(model, [row])[0])


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    n_pos = int(np.sum(y == 1))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    ys = y[order]
    ranks = np.empty(len(p), dtype=float)
    i = 0
    while i < len(ps):
        j = i
        while j + 1 < len(ps) and ps[j + 1] == ps[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    rank_sum_pos = float(np.sum(ranks[ys == 1]))
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def evaluate_model(model: dict, rows: list[dict], *, prior: float) -> dict:
    """Held-out metrics: AUC, Brier, and the class-prior Brier baseline."""
    rows = list(rows)
    if not rows:
        raise GateFitError("empty evaluation set")
    y = _labels(rows)
    p = score_matrix(model, rows)
    brier = float(np.mean((p - y) ** 2))
    prior_brier = float(np.mean((float(prior) - y) ** 2))
    metrics = {
        "rows": len(rows),
        "auc": _auc(y, p),
        "brier": brier,
        "prior_brier": prior_brier,
    }
    for k in ("auc", "brier", "prior_brier"):
        if not math.isfinite(metrics[k]):
            raise GateFitError(f"non-finite holdout {k}")
    return {k: (round(v, 6) if isinstance(v, float) else v)
            for k, v in metrics.items()}


def passes_fit_gate(metrics: dict) -> bool:
    return (float(metrics["auc"]) >= HOLDOUT_AUC_FLOOR
            and float(metrics["brier"]) < float(metrics["prior_brier"]))


def promoted(would_abstain_total: int, continuation: int,
             graded_total: int) -> bool:
    """Promotion safety gates: enough abstains, low continuation rate, share."""
    if would_abstain_total < 30 or graded_total <= 0:
        return False
    if continuation / would_abstain_total > 0.10:
        return False
    if would_abstain_total / graded_total > 0.50:
        return False
    return True


def outcome_rate(rows: list[dict]) -> float:
    """Class prior (continuation share) of a labelled row set."""
    return float(np.mean(_labels(rows)))


def abstain_stats(model: dict, rows: list[dict]) -> tuple[int, int]:
    """(would-abstain count, continuation count among them) by model score."""
    p = score_matrix(model, rows)
    y = _labels(rows)
    mask = p < GATE_P_THRESHOLD
    return int(np.sum(mask)), int(np.sum(mask & (y == 1)))


def brier_score(model: dict, rows: list[dict]) -> float:
    y = _labels(rows)
    p = score_matrix(model, rows)
    return float(np.mean((p - y) ** 2))
