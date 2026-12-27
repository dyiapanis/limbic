"""Limbic memory provider — the brain.

Coordinates hippocampus (encoding), amygdala (trust), thalamus (prefetch),
maturation (activation), and reconsolidation (auto-update).

Implements the MemoryProvider ABC from Hermes.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from agent.memory_provider import MemoryProvider, RecallStatus

from .embeddings import create_embedder, LimbicEmbedder
from .gate import (
    GATE_P_THRESHOLD,
    GATE_SEED,
    MIN_CLASS_ROWS,
    MIN_FIT_ROWS,
    GateFitError,
    GateModelError,
    abstain_stats,
    brier_score,
    dump_gate_model,
    evaluate_model,
    fit_gate_model,
    load_gate_model,
    outcome_rate,
    passes_fit_gate,
    promoted,
    score_matrix,
    split_70_30,
)
from .nli import create_nli_classifier, LimbicNLI
from .splitting import split_structured
from .storage import LimbicStorage
from .trust import TrustEngine

# ── Surface budget ────────────────────────────────────────────────────
# The prefrontal surfaces only what awareness can carry. SPEC operating
# point, recalibrated per release like the gate floors — never a user
# knob. Tokens are estimated at ~4 chars/token, the same estimator the
# retrieval benchmark uses, so the budget and the measurements stay on
# one scale.
SURFACE_BUDGET_TOKENS = 800

# One fact may never take more than a quarter of the surface budget (audit
# F9): an oversized stored fact is trimmed AT INJECTION, on this same
# ~4-chars/token scale — the rest of the turn's budget stays available.
_MAX_PER_FACT_TOKENS = SURFACE_BUDGET_TOKENS // 4

# Below this many remaining tokens, a trimmed tail fact is a sliver that
# carries no information — leave it dark instead of surfacing a fragment.
_MIN_TAIL_TOKENS = 8

# Already-known suppression: a fact surfaced by prefetch stays out of this
# session's auto-injection pool for the next K prefetches (user turns), so
# repeated turns don't re-spend the budget on what the model just saw.
SUPPRESSION_TURNS = 4

# W1 write-path hardening: one stored fact caps at 1,200 chars; duplicate
# writes reinforce the surviving fact with a bounded bump toward a ceiling.
_MAX_FACT_CHARS = 1200
_REINFORCE_TRUST_BUMP = 0.02
_REINFORCE_TRUST_CAP = 0.95

# W5 learned silence gate lifecycle. Constants, not config: the gate is
# always on and self-manages (floors → shadow → learned → recalibration).
_GATE_MAINTENANCE_INTERVAL_S = 24 * 3600
_GATE_RETRY_S = 7 * 24 * 3600
_GATE_SHADOW_MIN_DAYS = 14
_GATE_SHADOW_MIN_ROWS = 300
_GATE_RECAL_MIN_ROWS = 600
_GATE_RECAL_PERIOD_S = 30 * 24 * 3600

# W3 query composition: opt-in conversation tail for retrieval queries.
_QUERY_TAIL_TURNS = 2
_QUERY_TAIL_TEXT_CHARS = 300
_QUERY_TAIL_TOTAL_CHARS = 600


def _parse_ts(value) -> datetime | None:
    """Parse a stored ISO timestamp (or datetime) to aware UTC; None if bad."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except Exception:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token); matches the eval estimator."""
    return max(1, len(text) // 4) if text else 0


def _feature_records(results: list[dict], query: str,
                     session_turn: int) -> list[dict]:
    """W2 surface-time feature snapshot rows, one per candidate.

    Also the W5 gate feature vectors: same post-budget list, same 9 values,
    so stored telemetry and gate scoring can never diverge.
    """
    now = datetime.now(timezone.utc)
    n = len(results)
    out = []
    for i, fact in enumerate(results):
        rel = fact.get("relevance")
        gap = (float(rel or 0.0) - float(results[i + 1].get("relevance") or 0.0)
               if i + 1 < n else 0.0)
        ref = fact.get("last_retrieved") or fact.get("created_at")
        try:
            if isinstance(ref, datetime):
                dt = ref if ref.tzinfo else ref.replace(tzinfo=timezone.utc)
            else:
                dt = datetime.fromisoformat(str(ref).replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
            recency_hours = max(0.0, (now - dt).total_seconds() / 3600.0)
        except Exception:
            recency_hours = 0.0
        out.append({
            "fact_id": fact.get("fact_id"),
            "relevance": float(rel) if rel is not None else None,
            "trust_at_surface": float(fact.get("trust_score", 0.5)),
            "rank": i,
            "batch_size": n,
            "gap": gap,
            "recency_hours": recency_hours,
            "retrieval_count": int(fact.get("retrieval_count", 0) or 0),
            "session_turn": session_turn,
            "query_chars": len(query or ""),
        })
    return out


def _apply_surface_budget(results: list[dict]) -> list[dict]:
    """Rank-ordered hard cap on surfaced tokens (SPEC: surface budget).

    Walks results in relevance-rank order (the order `_search` returns —
    composite-descending), keeping facts whole while they fit. The first
    fact that crosses the budget is trimmed to the remainder (marked with
    an ellipsis); everything after it stays dark. The input list and its
    dicts are never mutated.
    """
    surfaced: list[dict] = []
    remaining = SURFACE_BUDGET_TOKENS
    for fact in results:
        if remaining <= 0:
            break
        original = fact.get("content") or ""
        content = original
        cost = _estimate_tokens(content)
        if cost > _MAX_PER_FACT_TOKENS:
            # Ceiling: trim the oversized fact on this same scale and let
            # the rest of the budget keep flowing (audit F9).
            keep = _MAX_PER_FACT_TOKENS * 4 - 1
            content = content[:keep].rstrip() + "…"
            cost = _MAX_PER_FACT_TOKENS
        if cost <= remaining:
            # Never mutate the caller's dicts.
            surfaced.append({**fact, "content": content} if content != original else fact)
            remaining -= cost
            continue
        if remaining < _MIN_TAIL_TOKENS:
            break
        # Room for exactly `remaining` estimated tokens: len//4 must stay
        # <= remaining, and one character is spent on the ellipsis marker.
        keep = remaining * 4 - 1
        trimmed = {**fact, "content": content[:keep].rstrip() + "…"}
        surfaced.append(trimmed)
        break
    return surfaced


# ── Echo fallback (the archive beneath the gate) ───────────────────────
# When the confidence gate abstains on an explicit question, the raw record
# (Hermes core messages, same SQLite file) may still hold the honest moment.
# Echo surfaces ONE raw excerpt, plainly labelled — a quoted truth, never a
# distilled one. The gate's verdict is untouched: echo runs after abstention,
# on the explicit path only (SPEC: echo fallback).
_ECHO_LABEL = "no confident memory — but this is in the record:"

# Agent-internal host frames are never echo candidates (prefixes observed in
# the live record). Bracketed markers NOT in this set — compaction scaffolds,
# [OUT-OF-BAND USER MESSAGE] — carry real content and stay in the pool.
_HOST_FRAME_RE = re.compile(
    r"^\[(?:System(?: note)?|IMPORTANT|ASYNC DELEGATION|Cron delivery)\b")

# Compaction scaffolding wraps the lived record in marker paragraphs; the
# prose between the scaffolding lines IS the record (review amendment:
# compaction summaries are candidate material, never excluded) — so only the
# scaffolding lines themselves are stripped, at SURFACE time only. The rows
# stay searchable whole; nested markers strip line-by-line.
_COMPACTION_MARKER_RE = re.compile(
    r"^\[CONTEXT COMPACTION[^\]]*\][^\n]*\n?", re.M)
_COMPACTION_TAIL_RE = re.compile(
    r"^--- END OF CONTEXT SUMMARY[^\n]*\n?", re.M)
_SCAFFOLD_LINE_RE = re.compile(
    r"^\[(?:PRIOR CONTEXT|END OF PRIOR CONTEXT)[^\]]*\][^\n]*\n?", re.M)

# Secret-shape floor for the echo→surface boundary. The full redaction spec
# belongs to the reconsolidation card; this floor keeps credential shapes
# (API keys, tokens) out of surfaced excerpts from day one.
_SECRET_SHAPE_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}|xox[abprs]-[A-Za-z0-9-]{10,}"
    r"|AKIA[0-9A-Z]{16}|[Bb]earer +[A-Za-z0-9._~+/=-]{16,})")


def _strip_scaffold(text: str) -> str:
    for rx in (_COMPACTION_MARKER_RE, _COMPACTION_TAIL_RE, _SCAFFOLD_LINE_RE):
        text = rx.sub("", text)
    return text.strip()


def _redact_secrets(text: str) -> str:
    return _SECRET_SHAPE_RE.sub("«redacted»", text)


logger = logging.getLogger(__name__)


class LimbicMemoryProvider(MemoryProvider):
    """Self-organising memory provider. Opaque, adaptive, local-first."""

    @property
    def name(self) -> str:
        return "limbic"

    def is_available(self) -> bool:
        """Always available — graceful degradation handles failures."""
        return True

    # ── Lifecycle ──────────────────────────────────────────────────

    def __init__(self):
        self._config: dict = {}
        self._storage: Optional[LimbicStorage] = None
        self._embedder: Optional[LimbicEmbedder] = None
        self._nli: Optional[LimbicNLI] = None
        self._trust: Optional[TrustEngine] = None
        self._entity_extractor = None
        self._initialised = False

        # Reconsolidation write-back: uids with an echo excerpt
        # served this session. An archive-provenance remember() is admitted
        # only while its uid holds a pending echo — the proof-of-echo gate.
        self._pending_echo: dict[str, bool] = {}

        # Session state
        self._session_user_id: dict[str, str] = {}  # session_id → user_id
        self._session_buffer: dict[str, list] = {}  # session_id → last injected fact refs
        self._session_turns: dict[str, int] = {}  # session_id → prefetch sequence number
        self._suppression_index: dict[str, dict[int, int]] = {}  # session_id → {fact_id: surfaced seq}
        self._query_tails: dict[str, list[tuple[str, str]]] = {}  # session_id → completed turns
        self._session_guardian_of: dict[str, list[str]] = {}  # session_id → guarded users
        self._session_display_name: dict[str, str] = {}  # session_id → display name
        self._session_scope: dict[str, str] = {}  # session_id → scope (adult/child)
        self._session_lock = threading.Lock()
        self._current_user_id: str = "general"  # fallback for prefetch with empty session_id
        self._MAX_SESSIONS = 10_000  # cap on session-keyed maps (evict oldest)

        # Centroid cache for Bayesian surprise
        self._centroid_cache: dict[str, list[float]] = {}
        self._centroid_write_count: dict[str, int] = {}
        self._centroid_distances: dict[str, list[float]] = {}  # per-user sorted distance distribution

        # Ops health counters (drives reindex/rescue decisions)
        self._atrophy_marked_count = 0
        self._atrophy_swept_count = 0

        # In-process DB maintenance counters (replaces external cron optimize)
        self._prefetch_count = 0  # incremented every prefetch() call
        self._last_optimize_ts = 0.0  # epoch seconds of last PRAGMA optimize
        self._last_vacuum_ts = 0.0  # epoch seconds of last VACUUM
        self._embedder_stale = False  # embedder-stamp mismatch (needs reindex)

    def initialize(self, session_id: str, **kwargs) -> None:
        """Called by Hermes at session start."""
        # Non-primary contexts (cron jobs, subagents) must not read or write
        # user memory: their transcripts may be delivered to other channels
        # and their writes would be attributed to a stale current-user.
        # Upstream ABC contract: agent/memory_provider.py.
        if kwargs.get("agent_context", "primary") != "primary":
            self._initialised = False
            return
        hermes_home = kwargs.get("hermes_home", os.path.expanduser("~/.hermes"))  # default profile's home is the root, not profiles/default/
        user_id = kwargs.get("user_id", "general")
        user_profile = kwargs.get("user_profile")
        agent_identity = kwargs.get("agent_identity", "default")

        # Load config
        self._load_config(hermes_home)

        # User manifest (users.yaml) — identity subset, roles ignored.
        # Multi-user mode when present; single-user mode (loud log) when not.
        from .identity import load_manifest
        self._manifest = load_manifest(self._config, hermes_home)
        self._seen_user_ids: set = set()

        # Collection name is per-agent: limbic_<agent_identity>
        collection_name = f"limbic_{agent_identity}"
        dims = self._config.get("embedding", {}).get("dims", 384)

        # Init storage — config-driven backend selection
        # SQLite is the only storage backend
        params_path = os.path.join(hermes_home, "limbic_params.json")
        if not self._storage or getattr(self._storage, "_collection", "") != collection_name:
            from .store_sqlite import SQLiteStorage
            db_path = os.path.join(hermes_home, "limbic.db")
            self._storage = SQLiteStorage(path=db_path, dims=dims, collection_name=collection_name)

        # Init embedder
        if not self._embedder:
            # First-use UX: surface download before heavy work — check if HF cache empty
            try:
                from pathlib import Path as _P
                from .embeddings import OnnxEmbedder as _E
                if not any(_P(_E._default_cache_dir()).iterdir()) if _P(_E._default_cache_dir()).exists() else True:
                    print("Downloading models (~1GB)… first use, one-time with progress:")
            except Exception:
                pass
            self._embedder = create_embedder(self._config)
            # Warm the model NOW (one-time ~1s ONNX session load) so the first
            # prefetch doesn't pay it on the dispatch path. Steady-state embed
            # is ~17-19ms (measured 2026-10-10); the 1s was load, not inference.
            # Fire-and-forget thread: initialize stays fast, first embed re-checks.
            import threading
            threading.Thread(target=self._warm_embedder, daemon=True).start()
            # Embedder-stamp check (update mechanism): compare the running
            # embedder's identity against the DB's record. A mismatch (plugin
            # updated to a different model/quantization without reindex) marks
            # the store stale — status surfaces it, reindex clears it.
            from .model_pins import embedder_stamp
            try:
                stamp = embedder_stamp()
            except Exception:
                stamp = None
            check = getattr(self._storage, "check_embedder_stamp", None)
            if check is not None:
                self._embedder_stale = check(stamp, getattr(self._embedder, "dims", 0))

        # Init NLI classifier (reconsolidation trigger — prediction error detection)
        if not self._nli:
            try:
                self._nli = create_nli_classifier(self._config)
                logger.info("limbic: NLI classifier initialised")
            except Exception as e:
                logger.warning("limbic: NLI classifier init failed — correction detection will use regex fallback only: %s", e)
                self._nli = None

        # Init entity extractor (NLP)
        if not self._entity_extractor:
            try:
                from .entities import EntityExtractor
                languages = (
                    self._config.get("languages")
                    or self._config.get("nlp", {}).get("languages")
                    or ["en"]
                )  # canonical: languages (legacy: nlp.languages)
                # known_entities: "LABEL:pattern" strings from limbic.yaml
                patterns = []
                for entry in self._config.get("known_entities", []) or []:
                    label, _, pat = str(entry).partition(":")
                    if label and pat:
                        patterns.append({"label": label.strip(), "pattern": pat.strip()})
                self._entity_extractor = EntityExtractor(
                    languages=languages,
                    known_patterns=patterns,
                    junk_words=[str(w).strip() for w in (self._config.get("entity_junk_words") or []) if str(w).strip()],
                )
            except Exception as e:
                logger.warning("limbic: entity extractor init failed: %s", e)
                self._entity_extractor = None

        # Init trust engine
        if not self._trust:
            self._trust = TrustEngine(params_path)

        # Resolve canonical user_id and identity from the host identity system
        # Limbic is system-agnostic: identity comes from its own user
        # manifest (users.yaml) or falls back to the raw user_id.
        canonical_user_id, guardian_of, display_name, scope = self._resolve_identity(user_id, kwargs)
        
        # Set session user (map both session_id and platform user_id)
        with self._session_lock:
            # ponytail: naive LRU-by-eviction — long-lived gateways rotate
            # session ids forever; cap the maps, drop oldest first.
            for m in (self._session_user_id, self._session_guardian_of,
                      self._session_display_name, self._session_scope):
                while len(m) >= self._MAX_SESSIONS:
                    m.pop(next(iter(m)))
            self._session_user_id[session_id] = canonical_user_id
            # Also map the raw platform user_id so prefetch can find it
            if user_id and user_id != "general":
                self._session_user_id[user_id] = canonical_user_id
            # Store a fallback for empty session_id (prefetch passes session_id="")
            self._current_user_id = canonical_user_id
            # Store identity context for this session
            self._session_guardian_of[session_id] = guardian_of
            self._session_display_name[session_id] = display_name
            self._session_scope[session_id] = scope

        # Baseline seeding (genetic predisposition)
        if user_profile and canonical_user_id != "general":
            self._maybe_seed(canonical_user_id, user_profile)

        self._initialised = True
        logger.info("limbic: initialised for session=%s user=%s (canonical=%s, guardian_of=%s)", 
                    session_id, user_id, canonical_user_id, guardian_of)

    def _load_config(self, hermes_home: str):
        """Load config from $HERMES_HOME/limbic.yaml or plugin defaults."""
        import yaml as _yaml

        config_path = os.path.join(hermes_home, "limbic.yaml")
        defaults_path = os.path.join(os.path.dirname(__file__), "limbic.yaml")

        config = {}
        if os.path.exists(defaults_path):
            with open(defaults_path) as f:
                config = _yaml.safe_load(f) or {}

        if os.path.exists(config_path):
            with open(config_path) as f:
                user_config = _yaml.safe_load(f) or {}
                config.update(user_config)

        self._config = config

    # ── Encoding (Hippocampus) ─────────────────────────────────────

    # ── Ephemeral date fact filtering ──────────────────────────────

    # Patterns that indicate a date fact is ephemeral (true only on a specific
    # day) and should not be stored as a durable memory. These cause chronic
    # day-of-week confusion when re-injected in future sessions.
    _EPHEMERAL_DATE_PATTERNS = [
        re.compile(r"^(today|tomorrow|yesterday)\s+(is|was|will\s+be)\s+\w+", re.IGNORECASE),
        re.compile(r"^(today|tomorrow|yesterday)\s*[:=]\s*\w+", re.IGNORECASE),
        re.compile(r"^what\s+(the\s+)?\w*\s*is\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)", re.IGNORECASE),
    ]

    # Patterns that indicate a fact is a date-extraction artifact (from the
    # entity extractor) rather than a durable memory. These contain stale
    # date references embedded in context snippets and cause day-of-week
    # confusion when re-injected.
    _DATE_ARTIFACT_PATTERNS = [
        # Entity-extraction date fragments
        re.compile(r"^named_date:", re.IGNORECASE),
        re.compile(r"^iso_date:", re.IGNORECASE),
        # Embedded stale day-of-week references
        re.compile(r"today's\s+\w+day", re.IGNORECASE),
        re.compile(r"tomorrow(?:'s|\s+is)\s+\w+day", re.IGNORECASE),
    ]

    def _is_ephemeral_date_fact(self, content: str) -> bool:
        """Detect ephemeral date facts that are only true on a specific day.

        Examples rejected:
          "Today is Wednesday"
          "Tomorrow is Thursday"
          "Yesterday was Monday"
          "What the fuck is Thursday"
          "named_date: Jun 24 (context: ...today's Tue Jun 23...)"
          "today's Tue Jun 23, so tomorrow is Wed Jun 24"

        These accumulate as stale references and cause day-of-week confusion
        in future sessions. The system prompt already provides the current
        date, so storing these is always wrong.
        """
        stripped = content.strip().lower()
        if not stripped:
            return False
        # Short ephemeral assertions (≤60 chars)
        if len(stripped) <= 60:
            for pat in self._EPHEMERAL_DATE_PATTERNS:
                if pat.match(stripped):
                    return True
        # Date artifacts of any length (named_date: prefix, embedded "today's Xday")
        for pat in self._DATE_ARTIFACT_PATTERNS:
            if pat.search(stripped):
                return True
        return False

    # Fragment-gate C6 legs: anti-fact heuristics for the verbatim-speech
    # classes (verbatim questions, quoted user speech, sub-threshold
    # utterances) with a durable-marker escape (dates / known principals /
    # watch-style intent requests). Precision-first: a false escape leaves a
    # marginal fact stored where decay + the atrophy lane can retire it; a
    # false rejection loses a durable fact silently.
    # _CHAT_SPEECH_MAX bounds the question/quote legs: verbatim chat speech
    # is short; longer question-tailed or quote-leading dumps are paragraph
    # facts (splitter/atrophy lane), not the fragment gate's lane.
    _CHAT_SPEECH_MAX = 240

    # Reconsolidation write-back: archive-provenance facts start
    # at reduced trust and never take the surprise boost — an excerpt rescued
    # from the archive must earn maturity, not arrive pre-believed.
    _ARCHIVE_INITIAL_TRUST = 0.25

    # Temporal recall: when a query names a time (explicit patterns only),
    # fact dates join the ranking as a proximity term. Applied AFTER the
    # relevance floor gate — a time-boosted near-miss can reorder the gated
    # pool but never cross the floor, so no new false-positive path exists.
    _TEMPORAL_WEIGHT = 0.3
    _TEMPORAL_TAU_DAYS = 30.0
    _TEMPORAL_ISO_DAY_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
    _TEMPORAL_ISO_MONTH_RE = re.compile(r"\b(\d{4})-(\d{1,2})\b")
    _TEMPORAL_MONTH_YEAR_RE = re.compile(
        r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+(\d{4})\b",
        re.IGNORECASE)
    _TEMPORAL_RECENCY_RE = re.compile(r"\bwhen\b|\bhow long ago\b", re.IGNORECASE)
    _TEMPORAL_MONTHS = {ab: i for i, ab in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun",
         "jul", "aug", "sep", "oct", "nov", "dec"), start=1)}
    _DURABLE_DATE_RE = re.compile(
        r"\b(\d{4}-\d{1,2}-\d{1,2}"
        r"|\d{1,2}[./]\d{1,2}(?:[./]\d{2,4})?"
        r"|(?:19|20)\d{2}\b"
        r"|\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?"
        r"|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?(,?\s*(?:19|20)\d{2})?"
        r")",
        re.IGNORECASE,
    )
    # Durable intents phrased as questions ("Should we watch Severance
    # tonight?") escape the question leg; deictic objects ("use it") do not
    # count as durable.
    _REQUEST_INTENT_RE = re.compile(
        r"\b(?:can|should|shall|could|will)\s+(?:we|i)\s+"
        r"(?:watch|see|catch|stream|read|listen|try|buy|get|attend|book|check|use|install|plan|order)\b"
        r"(?!\s+(?:it|this|that|them|those|here)\b)",
        re.IGNORECASE,
    )
    # Raw quote-codepoints that mark content as quoted speech when they lead
    # the string: straight, curly, single and double.
    _QUOTE_OPENERS = "\"'\u201c\u201d\u2018\u2019"

    # Hook admission (W1): bare questions/requests are conversational, not
    # third-person statements. Interrogative/request openers and first/
    # second-person leads are skipped before the [:3] slice.
    _QUESTION_OR_REQUEST_RE = re.compile(
        r"^(?:who|what|when|where|why|how|which|can|could|would|should|do|does|did"
        r"|is|are|was|were|will|shall|may|might|please|let'?s?|let\s+me)\b",
        re.IGNORECASE)
    _FIRST_SECOND_PERSON_RE = re.compile(
        r"^(?:i|i'?m|i'?ve|i'?d|i'?ll|my|me|we|we'?re|we'?ve|our|us|you|you'?re|your)\b",
        re.IGNORECASE)

    # R3 (audit F4) write-path gate: verbatim non-memory artifacts — task
    # -board card text pasted as a fact, dispatcher notices, document bodies
    # (README/plugin docs) with no memory content. Audit: ~7% of the facts
    # in the largest store were these. Mechanical, high precision: refusal
    # fires on structural corroboration only, never on a bare prefix —
    #   board leg: ≥2 board-notice key lines (our own wrapper vocabulary,
    #     the same doctrine as the host-frame list: "Assignee:", "Status:",
    #     "Parent task results", …) — verbatim board text;
    #   document legs: markdown heading dumps above the split threshold with
    #     no durable marker (fragment-gate escape doctrine — an organic
    #     heading-led memory like "# Renew passport in June 2026" survives;
    #     a dump citing dates inside the artifact is still refused by the
    #     board leg when it carries board scaffolding).
    _BOARD_KEY_LINE_RE = re.compile(
        r"^[^\S\n]*#*\s*(?:Assignee:|Status:|Title:|Priority:|Acceptance"
        r"|Parent task results|Comment thread|comment from worker|comment thread"
        r"|Recent work|do NOT merge|Branch from main)",
        re.M,
    )
    _DOC_HEADING_LINE_RE = re.compile(r"^#{1,6} ", re.M)
    _KANBAN_LEAD = "[kanban] Task"

    def _make_principal_re(self):
        """Known-principal name matcher from the identity manifest.

        Manifest only — storage user_ids carry junk buckets ('6', 'general')
        that must never act as a durable-entity escape. None in single-user
        mode: without a name signal the flat band is skipped and the pair
        gate stays the sole short-string rule.
        """
        manifest = getattr(self, "_manifest", None)
        if manifest is None or not getattr(manifest, "user_count", 0):
            return None
        names = set()
        for canon in manifest.canonical_names:
            names.add(str(canon).title())
            try:
                ident = manifest.resolve_by_canonical(canon)
            except Exception:
                ident = None
            if ident and getattr(ident, "display_name", None):
                names.add(str(ident.display_name))
        if not names:
            return None
        return re.compile(
            r"\b(?:" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)) + r")\b"
        )

    @staticmethod
    def _is_self_echo(content: str, ngram: int = 5) -> bool:
        """True when the same ≥n-word sequence appears twice verbatim.

        Exact repeat on whitespace/case-normalized words — no fuzzy
        matching. A memory that hears itself talk carries no new fact.
        """
        words = " ".join(content.lower().split()).split()
        seen = set()
        for i in range(len(words) - ngram + 1):
            gram = tuple(words[i:i + ngram])
            if gram in seen:
                return True
            seen.add(gram)
        return False

    def _would_soft_split(self, content: str) -> bool:
        """True when the splitter would take this blob (atomic-lane test)."""
        frags = split_structured(
            content,
            min_total=int(self._config.get("split_threshold_chars", 700)),
            min_child=int(self._config.get("split_child_min_chars", 120)),
        )
        return bool(frags) and len(frags) >= 2

    def _has_durable_marker(self, text: str) -> bool:
        """Escape set for the fragment-gate legs: a concrete date, a known
        principal, or a watch/intent request pattern (plan §C6)."""
        if self._DURABLE_DATE_RE.search(text):
            return True
        principal = self._make_principal_re()
        if principal and principal.search(text):
            return True
        return bool(self._REQUEST_INTENT_RE.search(text))

    def _is_third_person_statement(self, text: str) -> bool:
        """W1 hook admission: a statement, not a bare question or request."""
        t = (text or "").strip()
        if not t or t.endswith("?"):
            return False
        return not (self._QUESTION_OR_REQUEST_RE.match(t)
                    or self._FIRST_SECOND_PERSON_RE.match(t))

    def _bump_metric(self, key: str, n: int = 1) -> None:
        """Write-path counter on the existing recall_metrics table (W1)."""
        bumps = getattr(self._storage, "bump_metric", None)
        if bumps is None:
            return
        try:
            bumps(key, n)
        except Exception:
            pass

    def _write_metrics(self) -> dict:
        getters = getattr(self._storage, "get_metrics", None)
        if getters is None:
            return {}
        try:
            return {k: v for k, v in getters().items() if k.startswith("write_")}
        except Exception:
            return {}

    def _reinforce_fact(self, fact_id: int | None) -> None:
        """Dedupe reinforcement: saturating trust bump toward the cap plus a
        fresh last_retrieved (decay anchor only — not a ranking feature)."""
        if fact_id is None:
            return
        try:
            fact = self._storage.get(fact_id)
            if not fact:
                return
            trust = float(fact.get("trust_score") or 0.0)
            new_trust = trust + min(_REINFORCE_TRUST_BUMP,
                                    max(0.0, _REINFORCE_TRUST_CAP - trust))
            self._storage.update(fact_id, trust_score=new_trust,
                                 last_retrieved=_now_iso())
            self._bump_metric("write_reinforced")
        except Exception as e:
            logger.debug("limbic: dedupe reinforcement failed for fact %s: %s",
                         fact_id, e)

    def _non_memory_verdict(self, content: str) -> str | None:
        """Reason string when content is a verbatim non-memory artifact.

        R3 (audit F4): mechanical, precision-first refusal of verbatim
        board scaffolding (≥2 of the gateway's own board-notice key lines —
        the host-frame doctrine applied to pasted card text) and of
        document dumps (markdown headings at/above the split threshold).
        The document legs keep the fragment-gate durable-marker escape:
        an organic heading-led memory like "# Renew passport in June
        2026" survives; only marker-free dumps at/over the split
        threshold are refused (splitter could not rescue them — they are
        one document, not multiple facts).
        """
        text = content.strip()
        if not text:
            return None
        if text.startswith(self._KANBAN_LEAD):
            return "task-dispatcher notice is verbatim host output"
        if len(self._BOARD_KEY_LINE_RE.findall(text)) >= 2:
            return "verbatim board-card text is not a fact"
        if len(text) < int(self._config.get("split_threshold_chars", 700)):
            return None
        if self._has_durable_marker(text):
            return None
        if (text.startswith("#")
                or len(self._DOC_HEADING_LINE_RE.findall(text)) >= 2):
            return "markdown document dump is not a fact"
        return None

    def remember(self, content: str, user_id: str | None = None,
                 session_id: str | None = None,
                 source: str = "agent",
                 origin: str = "tool") -> dict:
        """Store a fact. The hippocampus encodes experience into memory.

        source="archive" is the reconsolidation write-back lane:
        the calling agent distills an echo-served excerpt into an atomic fact
        and files it with archive provenance. Plugin stays no-LLM — all
        distillation is the caller's.

        origin records which write path produced the row (tool/archive/
        mirror/compaction/seed); it is provenance only, never a retrieval knob.
        """
        if not self._initialised:
            return {"error": "Limbic not initialised"}

        if source not in ("agent", "archive"):
            return {"status": "rejected_source",
                    "reason": "source must be 'agent' or 'archive'"}
        if source == "archive":
            origin = "archive"

        # Echo→write boundary defense: surface scaffolding and credential
        # shapes in context must never become permanent facts. Redact at the
        # top so every downstream gate, split and embedding derives from the
        # redacted text (W1; subsumes the archive-only pass).
        content = _redact_secrets(_strip_scaffold(content))

        uid = user_id or self._get_user_id(session_id or "")
        if uid is None:
            return {"error": "No user_id resolved"}

        # Proof-of-echo gate (trust boundary): an archive write-back is only
        # legitimate after THIS provider served that user an echo excerpt.
        # Consume on use — one excerpt, one write-back. Fail closed.
        if source == "archive" and not self._pending_echo.pop(uid, False):
            logger.info("limbic: rejected archive write-back without pending echo (uid=%s)", uid)
            return {"status": "rejected_archive",
                    "reason": "No echo excerpt was served for this user — nothing to reconsolidate."}

        manifest_ok = False
        # L3 (plan 2026-10-24): unresolved/garbage ids must not become memory
        # buckets (audit: 4 facts stored under user_id='6'). A manifest-known
        # canonical or a well-formed MXID passes; anything else resolves to
        # the current session user instead of minting a junk bucket.
        if uid and uid != "general" and not uid.startswith("@"):
            manifest = getattr(self, "_manifest", None)
            if manifest is not None:
                known = {c.lower() for c in manifest.canonical_names}
                if uid.lower() in known:
                    manifest_ok = True
                if uid.lower() not in known:
                    # Resolve the raw platform id against the manifest first:
                    # _current_user_id can itself be the unresolved raw id, and
                    # falling back to it is how an orphan bucket gets minted.
                    ident = manifest.resolve(str(uid), "")
                    fallback = ident.canonical if ident else self._current_user_id
                    if ident is not None:
                        # The manifest just resolved this id to a canonical —
                        # that claim outranks the shape heuristic even when
                        # the canonical name itself is room-shaped (the
                        # round-2 probe: mattermost id → 19-char single-word
                        # canonical → re-attribution must survive).
                        manifest_ok = True
                    if fallback:
                        logger.warning(
                            "limbic: remember uid %r not in manifest — attributing to %s",
                            uid, fallback)
                        uid = fallback

        # User-scope boundary (sprint C8): a room-shaped uid can never own a
        # fact — recall resolves principals, so a room/platform-id scope is
        # unreachable storage. L3 above re-attributes manifest-resolvable ids
        # (e.g. a since-registered platform id); a room-shaped id that
        # survives that correction is refused instead of minted — the exact
        # shape of the 2026-11-04/05 mattermost-id orphan facts. A manifest-
        # resolved canonical skips the shape check: the manifest is the
        # stronger claim (a single-word 19+ char username is a person, and the
        # review round's constantinamargaret probe would otherwise lose
        # memories silently).
        from .store_sqlite import room_shaped_user_id
        if room_shaped_user_id(uid) and not manifest_ok:
            logger.warning(
                "limbic: rejected room-scoped user_id %r — wrong-principal scope", uid)
            self._bump_metric("write_rejected_room")
            return {"status": "rejected_room_scoped",
                    "reason": "user_id names a room/platform id, not a principal"}

        # Reject ephemeral date facts — they go stale and cause confusion
        if self._is_ephemeral_date_fact(content):
            logger.info("limbic: rejected ephemeral date fact (fact_id none, len=%d)", len(content))
            self._bump_metric("write_rejected_ephemeral")
            return {"status": "rejected_ephemeral_date", "reason": "Date facts go stale — the system prompt provides the current date."}

        # L3 (plan 2026-10-24): host-frame junk gate — the gateway's own
        # session framing must never be stored as a fact. Mechanical: this is
        # OUR literal wrapper text, not a content classification.
        # C5 golden-set adjudication (sprint C5 review): ephemeral background
        # process / delegation dumps are host framing too — rejected BEFORE
        # the splitter so they never become parent+children facts.
        for frame in ("[OUT-OF-BAND USER MESSAGE", "[CONTEXT COMPACTION",
                      "delivered once at this position",
                      "[IMPORTANT: Background process",
                      "background process results arrived while this session was busy",
                      "[Background process proc_",
                      "[ASYNC DELEGATION BATCH COMPLETE",
                      "[kanban] Task"):
            if frame in content:
                logger.info("limbic: rejected host-frame text (len=%d)", len(content))
                self._bump_metric("write_rejected_scaffold")
                return {"status": "rejected_host_frame",
                        "reason": "session framing text is not a fact"}

        # R3 (audit F4) write-path gate: refuse verbatim non-memory
        # artifacts (board-card text, dispatcher notices, document bodies)
        # before the fragment gate/splitter. Structural corroboration only;
        # class rides in the reason for the post-deploy rejection-log review.
        not_memory = self._non_memory_verdict(content)
        if not_memory is not None:
            logger.info("limbic: rejected non-memory content (len=%d, class=%s)",
                        len(content), not_memory)
            self._bump_metric("write_rejected_non_memory")
            return {"status": "rejected_not_memory", "reason": not_memory}

        # Fragment gate (sprint C6 — the plan's 40-char threshold absorbed
        # into this gate, not a parallel mechanism).
        #   pair leg: len<chars AND words<words — 1-2 word acks ("yes", "ok").
        #     Dense short facts ("Grace is vegan") carry a principal and pass.
        #   question leg: a bare verbatim question is conversational, unless
        #     it carries a durable marker (date / principal / watch intent).
        #   flat leg: len<40 with no durable marker — sub-threshold chat
        #     utterances that have too many words for the pair leg. Multi-user
        #     manifests only; without entity names there is no reliable
        #     escape, so the pair leg stays the sole short-string rule.
        #   quoted-speech leg: content opening with a raw quote and no
        #     durable marker (no provenance prefix) is quoted user speech.
        # All legs return the same status; the class rides in the reason for
        # the post-deploy rejection-log review.
        gate_chars = int(self._config.get("fragment_gate_chars", 60))
        gate_words = int(self._config.get("fragment_gate_words", 3))
        gate_flat = int(self._config.get("fragment_gate_flat_chars", 40))
        stripped = content.strip()
        if len(stripped) < gate_chars and len(stripped.split()) < gate_words:
            logger.info("limbic: rejected fragment (len=%d, words=%d)",
                        len(stripped), len(stripped.split()))
            self._bump_metric("write_rejected_fragment")
            return {"status": "rejected_fragment",
                    "reason": f"Too short to be a durable fact (<{gate_chars} chars and <{gate_words} words)."}
        # Echo leg fires on the atomic lane only — structured blobs
        # legitimately repeat boilerplate across sections (the splitter's
        # sibling-exemption exists for exactly that).
        if self._is_self_echo(stripped) and not self._would_soft_split(stripped):
            logger.info("limbic: rejected fragment (len=%d, class=self_echo)",
                        len(stripped))
            self._bump_metric("write_rejected_fragment")
            return {"status": "rejected_fragment",
                    "reason": "Verbatim self-repeat carries no new fact."}
        if not self._has_durable_marker(stripped):
            if (len(stripped) < self._CHAT_SPEECH_MAX
                    and stripped.rstrip('"\'\u201d\u2019 ').endswith("?")):
                logger.info("limbic: rejected fragment (len=%d, class=verbatim_question)",
                            len(stripped))
                self._bump_metric("write_rejected_fragment")
                return {"status": "rejected_fragment",
                        "reason": "Verbatim question is conversational, not a durable fact."}
            if len(stripped) < gate_flat and self._make_principal_re() is not None:
                logger.info("limbic: rejected fragment (len=%d, words=%d, class=subthreshold)",
                            len(stripped), len(stripped.split()))
                self._bump_metric("write_rejected_fragment")
                return {"status": "rejected_fragment",
                        "reason": f"Sub-threshold utterance with no durable marker (<{gate_flat} chars)."}
            if len(stripped) < self._CHAT_SPEECH_MAX and stripped and stripped[0] in self._QUOTE_OPENERS:
                logger.info("limbic: rejected fragment (len=%d, class=quoted_speech)",
                            len(stripped))
                self._bump_metric("write_rejected_fragment")
                return {"status": "rejected_fragment",
                        "reason": "Quoted speech without provenance is conversational, not a durable fact."}

        # Guardian case: detect if the fact is about another user
        # "Bob is interested in Harry Potter" → user_id=bob, not grace
        target_user = self._detect_subject_user(content, uid)
        if target_user and target_user != uid:
            logger.info("limbic: guardian write — fact about %s stored under %s (told by %s)",
                        target_user, target_user, uid)
            uid = target_user
        # Atomic soft-split (sprint C5): long content with DETECTED structure
        # (sections/lists/paragraphs) embeds better as child facts. Single
        # narratives fall through to the whole-fact path unchanged.
        # Archive write-backs skip the splitter: the lane is atomic-facts-only
        # — a splittable blob means the caller failed to distill.
        if source == "agent":
            split_result = self._plan_soft_split(content, uid, manifest_ok=manifest_ok,
                                                 origin=origin)
            if split_result is not None:
                return split_result

        # Cap one stored fact at 1,200 chars (W1) — after the split attempt so
        # structured content can land as legal children; a single blob over
        # the cap is refused with zero rows.
        if len(content) > _MAX_FACT_CHARS:
            logger.info("limbic: rejected oversized fact (len=%d, max=%d)",
                        len(content), _MAX_FACT_CHARS)
            self._bump_metric("write_rejected_length")
            return {"status": "rejected_length",
                    "reason": f"Fact exceeds the {_MAX_FACT_CHARS}-char cap.",
                    "chars": len(content), "max_chars": _MAX_FACT_CHARS}

        # Generate embedding
        embedding = self._embedder.embed(content)
        if embedding is None:
            return {"error": "Embedding generation failed"}

        # Interference check — find similar existing facts
        similar = self._storage.search(
            embedding=embedding,
            filters={"user_id": uid},
            limit=5,
        )

        # Write-time NLI interference/correction decision (mechanism doc on
        # _nli_scan; the split path reuses the SAME helper against the
        # pre-insert store).
        scan = self._nli_scan(similar, content)
        if scan["decision"] == "dedup":
            self._bump_metric("write_dedup")
            self._reinforce_fact(scan["dedup_fact_id"])
            # Ceiling contradiction (R2): dedup ONLY the write. Owner order
            # 2026-12-06 stripped telemetry — no evidence record ships; the
            # bare flag still rides the return.
            out = {"status": "deduplicated", "fact_id": scan["dedup_fact_id"]}
            if scan["contradicted_ids"]:
                out["contradicted_ids"] = scan["contradicted_ids"]
            return out
        contradicted_ids = scan["contradicted_ids"]

        # Bayesian surprise — how novel is this fact? Archive-provenance facts
        # take neither the surprise boost nor the 0.5 default:
        # reduced initial trust so a re-asked wrong answer cannot arrive
        # pre-believed — it must earn maturity through corrections/recall.
        surprise = self._compute_surprise(embedding, uid)
        if source == "archive":
            initial_trust = self._ARCHIVE_INITIAL_TRUST
        else:
            initial_trust = 0.5
            if surprise > self._trust.surprise_percentile_value():
                initial_trust = 0.5 + self._trust.surprise_boost_value()

        # Store
        fact_id = self._storage.store(
            content=content,
            user_id=uid,
            embedding=embedding,
            metadata={
                "trust_score": initial_trust,
                "retrieval_count": 0,
                "created_at": _now_iso(),
                "source": source,
            },
            principal_vouched=manifest_ok,
            origin=origin,
        )
        self._bump_metric("write_stored")

        logger.debug("limbic: stored fact_id=%d user=%s trust=%.2f surprise=%.2f",
                     fact_id, uid, initial_trust, surprise)

        # Continuing correction: link this fact to each older fact it contradicts.
        # The write-time penalty above is one-shot; the link is what lets the tick
        # re-assert the correction if the older fact's trust recovers later.
        for older_id in contradicted_ids:
            try:
                self._storage.link_contradiction(fact_id, older_id)
            except Exception as e:
                logger.warning("limbic: could not link contradiction %d→%d: %s",
                               fact_id, older_id, e)

        # Extract entities and create graph edges (NLP)
        if self._entity_extractor and self._entity_extractor.available:
            entities = self._entity_extractor.extract(content)
            if entities:
                self._storage.store_entities(fact_id, entities)
                logger.debug("limbic: extracted %d entities from fact %d",
                             len(entities), fact_id)

        return {"status": "stored", "fact_id": fact_id}

    def _nli_scan(self, similar: list[dict], content: str) -> dict:
        """Write-time NLI interference/correction decision for ONE candidate
        fact, shared by the whole-fact path and the split path (sprint C5
        calls it per child against the PRE-insert store — siblings do not
        exist yet, which is the sibling exclusion).

        The flow runs NLI at every similarity band above 0.60 and branches
        on the label. A cosine ceiling precedes the NLI: at ≥ 0.95 the
        embedding has already answered "same memory" — the band where the
        cross-encoder is least trustworthy — so the write is treated as a
        duplicate of the closest existing fact regardless of the NLI label
        (a contradiction there only flags the dedup return). The NLI stays
        the arbiter for the 0.60→0.95 bands:

          contradiction → store correction + penalise old fact's trust
          entailment    → consistent — no penalty (store new fact normally)
          neutral       → depends on similarity band:
            >0.85  → interference penalty (high similarity, not related = replacement)
            >0.70  → deduplicate (same topic, not related = redundant)
            >0.60  → no action (related but distinct — store normally)

        Contradictions are NEVER deduplicated inside the 0.60→0.95 band.
        Penalties on pre-existing
        facts are applied immediately (same semantics as this path always
        had); the return carries the decision about the CANDIDATE only:
            {"decision": "store"} — "contradicted_ids" to link once the
                                    candidate has a fact_id
            {"decision": "dedup"} — candidate redundant; "dedup_fact_id";
                                    a ceiling pair may also carry
                                    "contradicted_ids" as a bare flag —
                                    no link pair exists (contradictions
                                    JOIN two real facts)
        """
        should_deduplicate = False
        dedup_fact_id = None
        # Older facts NLI flagged as contradicted by this write. The link cannot
        # be written here — this fact has no fact_id until store() below.
        contradicted_ids: list[int] = []
        p_entail = 0.0               # graded above tau — recorded in the evidence log

        # Correction cue is content-constant — evaluate once, not per
        # similar-fact iteration (review amendment).
        cued_correction = (self._trust is not None
                           and self._trust.is_correction(content))

        for existing in similar:
            similarity = existing.get("score", 0)  # cosine similarity from KNN
            existing_content = existing.get("content", "")
            old_trust = existing.get("trust_score", 0.5)

            if similarity <= 0.60:
                continue  # too dissimilar — no action

            # Cosine ceiling (audit F3): at ≥ 0.95 the embedding has already
            # answered "same memory" — the band where the cross-encoder is
            # least trustworthy — and duplicate pairs (cosine 0.978) were
            # stored for months because the NLI label outranked cosine. The
            # write dedups against the closest fact at or above 0.95 before
            # the NLI is consulted. One classify() is still spent: a
            # contradiction verdict PLUS an explicit correction cue demotes
            # the corrected fact (owner ruling 2026-12-06 — corrections
            # demote everywhere); a bare verdict changes nothing, because
            # near-identical text is the cross-encoder's least reliable
            # band and the same verdict below 0.95 already carries its own
            # penalty path. NLI stays sovereign in the 0.60→0.95 bands.
            if similarity >= 0.95:
                should_deduplicate = True
                dedup_fact_id = existing["fact_id"]
                if self._nli and existing_content:
                    if self._nli.classify(existing_content, content) == "contradiction":
                        contradicted_ids.append(existing["fact_id"])
                        if cued_correction and self._trust is not None:
                            # Same dock as the sub-ceiling correction band:
                            # floor-limited, and min() never raises an
                            # already-lower fact. The correction WORDING, not
                            # the bare label, is the demote trigger here.
                            new_trust = max(
                                min(old_trust, self._trust.correction_floor_value()),
                                old_trust - self._trust.correction_penalty_value(),
                            )
                            self._storage.update(existing["fact_id"], trust_score=new_trust)
                            self._check_organic_atrophy(
                                existing["fact_id"], new_trust,
                                existing.get("last_retrieved"),
                                created_at=existing.get("created_at"),
                            )
                            logger.info(
                                "limbic: cosine-ceiling correction demotes fact %d "
                                "trust %.2f → %.2f (similarity %.2f)",
                                existing["fact_id"], old_trust, new_trust, similarity,
                            )
                break

            # Run NLI for all bands above 0.60. The NLI model is noisy on
            # unrelated pairs (probed: benign pairs mislabelled contradiction),
            # so a contradiction label only counts inside a similarity band
            # where the texts actually discuss the same thing.
            #
            # Correction-cued writes open the gate one band lower: value-swap
            # corrections ("her favourite font is X" → "actually, … is Y")
            # measure 0.60-0.70 cosine on this embedder — below the normal
            # gate, where NLI never ran and the correction got NO penalty and
            # NO link (measured #19: stale-vs-correction 0.6606; query
            # cosines 0.6522/0.6564 — a 0.004 noise gap decided the order).
            # The is_correction cue is high-precision, so this widens the NLI
            # window only for writes that self-declare as corrections.
            nli_gate = 0.60 if cued_correction else 0.70
            nli_label = "neutral"
            if self._nli and existing_content and similarity > nli_gate:
                nli_label = self._nli.classify(existing_content, content)

            if nli_label == "contradiction":
                # ── Correction detected ────────────────────────────────
                # Penalise the old fact's trust so it fades. Store the new fact
                # (don't deduplicate) so the correction can mature and replace it.
                # Floored like the interference dock: repeated supersession
                # chains must not grave the fact below the correction floor,
                # and min(old, floor) never raises an already-lower fact.
                penalty = self._trust.correction_penalty_value()
                new_trust = max(
                    min(old_trust, self._trust.correction_floor_value()),
                    old_trust - penalty,
                )

                self._storage.update(existing["fact_id"], trust_score=new_trust)
                logger.debug(
                    "limbic: NLI contradiction — fact %d trust %.2f → %.2f (similarity %.2f)",
                    existing["fact_id"], old_trust, new_trust, similarity,
                )

                self._check_organic_atrophy(
                    existing["fact_id"], new_trust,
                    existing.get("last_retrieved"),
                    created_at=existing.get("created_at"),
                )

                contradicted_ids.append(existing["fact_id"])

            elif nli_label == "entailment":
                # ── Consistent fact ────────────────────────────────────
                # The new fact is consistent with or elaborates the existing one.
                # No penalty. At high similarity, this is effectively a duplicate
                # — skip storage to avoid redundancy. At lower similarity, store
                # the new fact as it adds distinct information.
                if similarity > 0.70:
                    should_deduplicate = True
                    dedup_fact_id = existing["fact_id"]
                    logger.debug(
                        "limbic: NLI entailment — fact %d entails new content (similarity %.2f), deduplicating",
                        existing["fact_id"], similarity,
                    )
                # else: store normally — the new fact adds information

            else:
                # ── Neutral (unrelated despite topic overlap) ──────────
                # Fall back to similarity-band logic:
                if similarity > 0.85:
                    # High similarity but not contradictory or entailing —
                    # the new fact is probably a newer version of the same thing.
                    # Apply interference penalty — floored (L1): a neutral-band
                    # dock is a guess, and the guess must not grave the fact.
                    # min(old, floor) keeps the dock from ever RAISING a fact
                    # already below the floor.
                    pen = self._trust.interference_penalty_value()
                    new_trust = max(
                        min(old_trust, self._trust.interference_floor_value()),
                        old_trust - pen,
                    )
                    self._storage.update(existing["fact_id"], trust_score=new_trust)
                    self._check_organic_atrophy(
                        existing["fact_id"], new_trust,
                        existing.get("last_retrieved"),
                        created_at=existing.get("created_at"),
                    )
                    logger.debug(
                        "limbic: neutral interference — fact %d trust %.2f → %.2f (similarity %.2f)",
                        existing["fact_id"], old_trust, new_trust, similarity,
                    )
                elif similarity > 0.70:
                    # Same topic, not related — redundant. Skip storage.
                    should_deduplicate = True
                    dedup_fact_id = existing["fact_id"]
                # 0.60-0.70 neutral: store normally — related but distinct
        if should_deduplicate:
            return {"decision": "dedup", "dedup_fact_id": dedup_fact_id,
                    "contradicted_ids": contradicted_ids}
        return {"decision": "store", "dedup_fact_id": None,
                "contradicted_ids": contradicted_ids}

    def _plan_soft_split(self, content: str, uid: str,
                         manifest_ok: bool = False,
                         origin: str = "tool") -> dict | None:
        """Atomic soft-split path (sprint C5); None falls through to the
        whole-fact write.

        Sibling-exempt write path — review finding on the plain-sequential
        design: siblings measure 0.70–0.85 cosine, so scanning AFTER insert
        would NLI-dedup every later child (never stored) or dock an existing
        fact as interference. Here EVERY child is embedded and similarity-
        scanned BEFORE the first insert — siblings do not exist during any
        scan and are structurally excluded. The single write (parent
        provenance row, all children, their links) is ONE transaction in
        store_split(): a mid-batch failure stores nothing.
        """
        frags = split_structured(
            content,
            min_total=int(self._config.get("split_threshold_chars", 700)),
            min_child=int(self._config.get("split_child_min_chars", 120)),
        )
        if not frags or len(frags) < 2:
            return None

        children: list[dict] = []
        for frag in frags:
            embedding = self._embedder.embed(frag)
            if embedding is None:
                return {"error": "Embedding generation failed"}
            # Scan the CURRENT store only — siblings are still uninserted, so
            # they cannot appear here; this is the sibling exclusion.
            similar = self._storage.search(
                embedding=embedding,
                filters={"user_id": uid},
                limit=5,
            )
            scan = self._nli_scan(similar, frag)
            if scan["decision"] == "dedup":
                # Redundant with a PRE-EXISTING fact (never a sibling, which
                # is not in the store yet) — dropped the way a whole write
                # would be; the parent keeps its full text.
                self._bump_metric("write_dedup")
                self._reinforce_fact(scan["dedup_fact_id"])
                continue
            children.append({
                "content": frag,
                "embedding": embedding,
                "trust_score": 0.5,
                "contradictions": scan["contradicted_ids"],
            })

        if not children:
            # Every section matched an existing fact — the split carries no
            # novel information; report it as a plain dedup instead of
            # minting a parent row for nothing.
            return {"status": "deduplicated", "deduplicated_parts": len(frags)}

        # Every child must respect the 1,200-char fact cap (W1) — checked
        # before store_split so a refusal writes zero parent/child rows.
        if any(len(ch["content"]) > _MAX_FACT_CHARS for ch in children):
            logger.info("limbic: rejected oversized split child (max=%d)", _MAX_FACT_CHARS)
            self._bump_metric("write_rejected_length")
            return {"status": "rejected_length",
                    "reason": f"Split child exceeds the {_MAX_FACT_CHARS}-char cap.",
                    "max_chars": _MAX_FACT_CHARS}

        stored = self._storage.store_split(content, uid, children,
                                           principal_vouched=manifest_ok,
                                           origin=origin)
        self._bump_metric("write_stored_split")
        logger.debug("limbic: stored split parent=%d children=%d user=%s",
                     stored["parent_fact_id"], len(stored["child_fact_ids"]), uid)

        # Entities per child — post-transaction, best effort (same posture as
        # the whole-fact path's post-store extraction).
        if self._entity_extractor and self._entity_extractor.available:
            for child_id, child in zip(stored["child_fact_ids"], children):
                try:
                    entities = self._entity_extractor.extract(child["content"])
                    if entities:
                        self._storage.store_entities(child_id, entities)
                        logger.debug("limbic: extracted %d entities from split child %d",
                                     len(entities), child_id)
                except Exception as e:
                    logger.warning("limbic: split child %d entity extraction failed: %s",
                                   child_id, e)

        return {
            "status": "stored_split",
            "parent_fact_id": stored["parent_fact_id"],
            "child_fact_ids": stored["child_fact_ids"],
        }


    def _compute_surprise(self, embedding: list[float], user_id: str) -> float:
        """Bayesian surprise — how novel is this fact relative to the user's existing facts?

        Computes the cosine distance from the new embedding to the per-user centroid
        (average of all existing fact embeddings), then ranks that distance against
        the distribution of distances from each existing fact to the centroid.

        Returns a percentile: 0.0 = completely expected, 1.0 = very surprising.

        The centroid is cached per user and recomputed every 100 writes.
        Falls back to the MVP magnitude-based stub if no existing facts or on error.
        """
        try:
            # Check if we need to recompute the centroid
            write_count = self._centroid_write_count.get(user_id, 0)
            if write_count == 0 or write_count >= 100 or user_id not in self._centroid_cache:
                # F10/F11: numpy bulk path — one query, float32 blobs into a
                # matrix, centroid + distance distribution vectorised. Any
                # unavailability (no matrix method, no numpy, ragged dims)
                # falls back to the original per-row Python path below.
                matrix = None
                bulk = getattr(self._storage, "get_all_embeddings_matrix", None)
                if bulk is not None:
                    matrix = bulk(user_id)
                if matrix is not None:
                    if matrix.shape[0] < 2:
                        # Not enough facts to compute a meaningful centroid
                        self._centroid_write_count[user_id] = 0
                        return self._compute_surprise_stub(embedding)
                    import numpy as np
                    centroid = matrix.mean(axis=0)
                    norms = np.linalg.norm(matrix, axis=1)
                    sims = (matrix @ centroid) / (np.where(norms == 0, 1.0, norms)
                                                  * (np.linalg.norm(centroid) or 1.0))
                    sims[norms == 0] = 0.0  # zero-vector rows → distance 1.0 (parity)
                    distances = sorted((1.0 - sims).tolist())
                    # Keep the local a plain list: downstream `if not centroid`
                    # treats arrays ambiguously.
                    centroid = centroid.tolist()
                    self._centroid_cache[user_id] = centroid
                    self._centroid_write_count[user_id] = 0
                    self._centroid_distances[user_id] = distances
                else:
                    # Fetch all embeddings for this user
                    embeddings = self._storage.get_all_embeddings(user_id)
                    if not embeddings or len(embeddings) < 2:
                        # Not enough facts to compute a meaningful centroid
                        self._centroid_write_count[user_id] = 0
                        return self._compute_surprise_stub(embedding)

                    # Compute centroid (element-wise average)
                    dims = len(embeddings[0])
                    centroid = [0.0] * dims
                    for emb in embeddings:
                        for i in range(dims):
                            centroid[i] += emb[i]
                    centroid = [c / len(embeddings) for c in centroid]
                    self._centroid_cache[user_id] = centroid
                    self._centroid_write_count[user_id] = 0

                    # Cache the distance distribution for percentile ranking
                    distances = [self._cosine_distance(emb, centroid) for emb in embeddings]
                    distances.sort()
                    self._centroid_distances[user_id] = distances
            else:
                centroid = self._centroid_cache.get(user_id)
                distances = self._centroid_distances.get(user_id, [])

            if not centroid or not distances:
                return self._compute_surprise_stub(embedding)

            # Compute distance from new embedding to centroid
            new_distance = self._cosine_distance(embedding, centroid)

            # Rank against the distribution (percentile)
            count = len(distances)
            rank = sum(1 for d in distances if d < new_distance)
            percentile = rank / count

            # Increment write count for cache invalidation
            self._centroid_write_count[user_id] = self._centroid_write_count.get(user_id, 0) + 1

            return percentile

        except Exception as e:
            logger.debug("limbic: surprise computation failed, using stub: %s", e)
            return self._compute_surprise_stub(embedding)

    def _compute_surprise_stub(self, embedding: list[float]) -> float:
        """Fallback: embedding magnitude as proxy for novelty."""
        magnitude = math.sqrt(sum(x * x for x in embedding))
        return min(magnitude / 10.0, 1.0)

    @staticmethod
    def _cosine_distance(a: list[float], b: list[float]) -> float:
        """Cosine distance: 0 = identical, 2 = opposite. Returns 1 - cosine_similarity."""
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0 or norm_b == 0:
            return 1.0
        return 1.0 - (dot / (norm_a * norm_b))

    @staticmethod
    def _is_newer(ts_a, ts_b) -> bool:
        """Returns True if timestamp a is more recent than timestamp b.
        Handles both ISO-format strings and datetime objects."""
        try:
            if isinstance(ts_a, datetime):
                a = ts_a if ts_a.tzinfo else ts_a.replace(tzinfo=timezone.utc)
            else:
                a = datetime.fromisoformat(str(ts_a).replace("Z", "+00:00"))
            if isinstance(ts_b, datetime):
                b = ts_b if ts_b.tzinfo else ts_b.replace(tzinfo=timezone.utc)
            else:
                b = datetime.fromisoformat(str(ts_b).replace("Z", "+00:00"))
            return a > b
        except Exception:
            return False

    @staticmethod
    def _rrf_fuse(vector_results: list[dict], fts_results: list[dict],
                  limit: int = 20, k: int = 60) -> list[dict]:
        """Reciprocal Rank Fusion — fuse vector and full-text search results.

        RRF score = 1/(k + rank_in_vector) + 1/(k + rank_in_fts)
        A fact that appears in both lists gets both contributions.
        A fact in only one list gets only that contribution.
        """
        scores = {}
        facts_by_id = {}

        for rank, r in enumerate(vector_results):
            fid = r.get("fact_id", 0)
            scores[fid] = scores.get(fid, 0) + 1.0 / (k + rank + 1)
            if fid not in facts_by_id:
                facts_by_id[fid] = r

        for rank, r in enumerate(fts_results):
            fid = r.get("fact_id", 0)
            scores[fid] = scores.get(fid, 0) + 1.0 / (k + rank + 1)
            if fid not in facts_by_id:
                facts_by_id[fid] = r

        # Sort by fused score, return top limit
        sorted_ids = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:limit]

        result = []
        for fid, rrf_score in sorted_ids:
            fact = facts_by_id.get(fid)
            if fact:
                # `score` becomes the RRF rank (~0.016-0.033 rank scale); relevance
                # stays on the cosine scale via `vector_score`, DECLARED AT THE
                # SOURCE (search rows carry the true cosine, fts/graph rows carry
                # None). Never inferred here — copying the rank into vector_score
                # would mislabel the abstain lane AND disable the gate's cosine
                # recompute for FTS-only facts (negative BM25 read as a cosine).
                fact["score"] = rrf_score  # ranking score from RRF
                result.append(fact)

        return result

    # ── Retrieval (Thalamus) ───────────────────────────────────────

    def _abstain_lane(self, query: str, user_id: str, session_id: str,
                      top_row: dict) -> str:
        """Which retrieval lane produced the near-miss — diagnostic only,
        on the rare abstention branch, so the gate can explain its own
        decision (floor vs near-miss, which lane was closest). Uses the
        same guardian-expanded access filter as _search so guarded-user
        near-misses are probed on the right lanes.
        ponytail: lane inferred from field shape + one FTS re-probe."""
        if self._storage is None:
            return "unknown"
        guardian_of = self._session_guardian_of.get(session_id, [])
        filters = ({"user_id_any": [user_id] + list(guardian_of)}
                   if guardian_of else {"user_id": user_id})
        fid = top_row.get("fact_id")
        try:
            fts_probe = self._storage.search_fts(query_text=query,
                                                 filters=filters, limit=15)
            in_fts = fid is not None and any(
                r.get("fact_id") == fid for r in fts_probe)
        except Exception:
            return "unknown"
        if top_row.get("vector_score") is not None:
            return "vector+fts" if in_fts else "vector"
        return "fts" if in_fts else "graph"

    def _echo_fallback(self, query: str, uid: str, session_id: str) -> Optional[dict]:
        """One honest moment from the archive (SPEC: echo fallback).

        Scope is inherited, not re-decided: a raw row's session must resolve
        through the SAME manifest identity that guards the store to the
        questioner (or a person this session guardians). Sessions that resolve
        to nobody, and the unattributed agent classes (kanban/subagent/cli/
        cron), are excluded fail-closed — raw rows carry no write-time
        attribution, so nothing is ever attributed to the questioner post hoc.
        Any failure degrades to None: abstention looks exactly like yesterday.
        Read-only over core tables; explicit recall only — prefetch never
        pays for this.
        """
        # initialised() wires these; bare instances (tests, single-user
        # defaults) may lack them entirely — echo declines, never crashes.
        manifest = getattr(self, "_manifest", None)
        storage = getattr(self, "_storage", None)
        embedder = getattr(self, "_embedder", None)
        if manifest is None or storage is None or embedder is None:
            return None
        try:
            rows = storage.search_raw_messages(query, limit=20)
            if not rows:
                return None
            query_vec = embedder.embed(query, is_query=True)
            if query_vec is None:
                return None
            excluded_classes = {"kanban", "subagent", "cli", "cron"}
            allowed = {uid, *getattr(self, "_session_guardian_of", {}).get(
                session_id, [])}
            candidates = []
            for lexical_rank, r in enumerate(rows):
                if (r["source"] or "") in excluded_classes or not (
                        r["user_id"] or ""):
                    continue
                ident = manifest.resolve(r["user_id"], r["source"] or "")
                if ident is None or ident.canonical not in allowed:
                    continue
                content = r["content"] or ""
                if not content or _HOST_FRAME_RE.match(content):
                    continue
                # Strip-then-select: candidates compete on what would
                # actually surface, so scaffold remnants never win RRF.
                stripped = _redact_secrets(_strip_scaffold(content))
                if not stripped:
                    continue
                vec = embedder.embed(stripped[:4000], is_query=False)
                cos = (0.0 if vec is None
                       else 1.0 - self._cosine_distance(vec, query_vec))
                candidates.append((r, cos, lexical_rank))
            if not candidates:
                return None
            # Reciprocal-rank fusion of the lexical rank (bm25 order) and the
            # cosine rank over the bounded candidate set — same fusion shape
            # as _search uses for facts.
            cos_rank = {id(c): i for i, c in enumerate(
                sorted(candidates, key=lambda c: -c[1]))}
            k = 60
            best = max(candidates, key=lambda c: (
                1.0 / (k + c[2] + 1) + 1.0 / (k + cos_rank[id(c)] + 1)))
            r = best[0]
            content_raw = r["content"] or ""
            excerpt = _redact_secrets(_strip_scaffold(content_raw))
            kept = _apply_surface_budget([{"content": excerpt}])
            if not kept or not kept[0]["content"]:
                return None
            # The served excerpt authorises exactly one archive-provenance
            # write-back for this user (consumer: remember(source="archive")).
            self._pending_echo[uid] = True
            return {
                "label": _ECHO_LABEL,
                "excerpt": kept[0]["content"],
                "role": r["role"],
                "recorded": datetime.fromtimestamp(
                    r["timestamp"], timezone.utc).isoformat(),
                "scaffold_stripped": bool(
                    r["compressed"] or _COMPACTION_MARKER_RE.search(content_raw)),
            }
        except Exception:
            # Silent degradation is the SPEC contract: any failure in the
            # echo lane leaves abstention exactly as it was.
            logger.debug("limbic: echo fallback degraded", exc_info=True)
            return None

    def recall(self, query: str, session_id: str | None = None) -> dict:
        """Search memory. The thalamus routes and gates."""
        if not self._initialised:
            return {"error": "Limbic not initialised", "results": [], "count": 0}

        uid = self._get_user_id(session_id or "")
        if uid is None:
            return {"error": "No user_id resolved", "results": [], "count": 0}

        self._bump_metric("recall_turns")
        results = self._search(query, uid, session_id=session_id or "")
        if self._trust is None:
            return {"error": "Limbic not initialised", "results": [], "count": 0}
        if not results:
            self._bump_metric("recall_abstained")
            floor = self._trust.get("recall_confidence_floor")
            resp: dict = {"results": [], "count": 0,
                          "status": "no_confident_match", "top_score": 0.0,
                          "floor": round(floor, 4) if floor is not None else None,
                          "path": "none", "best_excerpt": None}
            echo = self._echo_fallback(query, uid, session_id or "")
            if echo:
                resp["echo"] = echo
            return resp

        # Recall-confidence gate (read-side metacognition): the best fact's
        # RELEVANCE (cosine — the scale this floor is calibrated on) must clear
        # the floor, else this is a near-miss. Deliberately NOT composite:
        # composite multiplies cosine by a trust damping factor (up to -20%),
        # conflating "how relevant was the match" with "how much do we trust
        # that fact" — natural queries about low-trust (new) facts would
        # falsely abstain (measured: 5/10 natural probes abstained on the
        # composite scale, 0/10 on cosine).
        trust = self._trust
        conf_floor = trust.get("recall_confidence_floor")
        top = max(float(r.get("relevance", r.get("composite_score", 0.0)) or 0.0) for r in results)
        if top < conf_floor:
            self._bump_metric("recall_abstained")
            top_row = max(results, key=lambda r: float(
                r.get("relevance", r.get("composite_score", 0.0)) or 0.0))
            resp = {"results": [], "count": 0, "status": "no_confident_match",
                    "top_score": round(top, 4),
                    "floor": round(conf_floor, 4),
                    "path": self._abstain_lane(query, uid, session_id or "",
                                               top_row),
                    "best_excerpt": (top_row.get("content") or "")[:120]}
            echo = self._echo_fallback(query, uid, session_id or "")
            if echo:
                resp["echo"] = echo
            return resp
        # Explicit recall is a targeted read — full contents, uncapped. The
        # surface budget (and the per-fact ceiling) is the auto-INJECTION
        # path's discipline (below); a caller that asks for a fact gets the
        # whole fact (R7 combined-review: recall trimming was out of scope).
        return {
            "results": [
                {**({"parent_fact_id": r["split_parent_id"]}
                    if r.get("split_parent_id") else {}),
                 "content": r["content"],
                 **({"filed": r["filed"]} if r.get("filed") else {})}
                for r in results
            ],
            "count": len(results),
            "status": "ok",
            "top_score": round(top, 4),
        }

    def _warm_embedder(self) -> None:
        """One-time ONNX session load off the dispatch path (see initialize)."""
        try:
            self._embedder.embed("limbic: warmup", is_query=True)
            logger.info("limbic: embedder warmed (~1s ONNX load paid outside dispatch)")
        except Exception as e:
            logger.warning("limbic: embedder warmup failed (will load lazily on first embed): %s", e)

    # ── Temporal recall ────────────────────────────────────────────

    def _temporal_intent(self, query: str):
        """Conservative temporal-intent detector — explicit patterns only.

        Returns ("anchor", days) when the query names a concrete date (ISO
        day/month or month-year), ("recency", None) for "when"/"how long
        ago" questions, else None. None means the ranking path is untouched
        byte-for-byte.
        """
        if not query:
            return None
        m = self._TEMPORAL_ISO_DAY_RE.search(query)
        if m:
            try:
                dt = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)),
                              tzinfo=timezone.utc)
            except ValueError:
                dt = None
            if dt is not None:
                return ("anchor", dt.timestamp() / 86400.0)
        m = self._TEMPORAL_MONTH_YEAR_RE.search(query)
        if m and m.group(1).lower() in self._TEMPORAL_MONTHS:
            try:
                dt = datetime(int(m.group(2)), self._TEMPORAL_MONTHS[m.group(1).lower()],
                              1, tzinfo=timezone.utc)
            except ValueError:
                dt = None
            if dt is not None:
                return ("anchor", dt.timestamp() / 86400.0)
        m = self._TEMPORAL_ISO_MONTH_RE.search(query)
        if m:
            try:
                dt = datetime(int(m.group(1)), int(m.group(2)), 1,
                              tzinfo=timezone.utc)
            except ValueError:
                dt = None
            if dt is not None:
                return ("anchor", dt.timestamp() / 86400.0)
        if self._TEMPORAL_RECENCY_RE.search(query):
            return ("recency", None)
        return None

    def _temporal_proximity(self, created_at, intent, now_days: float) -> float:
        """0..1 closeness of a fact's date to the query's temporal intent."""
        try:
            dt = datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
            fact_days = dt.timestamp() / 86400.0
        except (ValueError, TypeError, OSError):
            return 0.0
        if intent[0] == "anchor" and intent[1] is not None:
            gap = abs(fact_days - float(intent[1]))
        else:
            gap = abs(now_days - fact_days)
        return math.exp(-gap / self._TEMPORAL_TAU_DAYS)

    def _filed_label(self, created_at):
        """Human timestamp for a surfaced fact, e.g. 'filed November 23'."""
        try:
            dt = datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
        except (ValueError, TypeError, OSError):
            return None
        return f"filed {dt:%B} {dt.day}"

    def _search(self, query: str, user_id: str, limit: int = 20, session_id: str = "",
                user_message: str = "") -> list[dict]:
        """Internal search — returns full fact dicts with scores.

        Silent facts (activation < 0.5) are not surfaced; they are kept only as
        a fallback for turns where nothing active clears the relevance floor.
        instead of boosted. This is organic reconsolidation: the old fact
        fades, the new fact grows, no content is ever modified.

        The KNN search over-fetches (limit * 5) so the activation gate has
        a larger pool to filter — without this, a crowd of recent silent
        facts can dominate the top-K and starve recall of active facts.
        """
        embedding = self._embedder.embed(query, is_query=True)
        if embedding is None:
            return []

        # Access control — guardian sees own + guarded, user sees own
        guardian_of = self._session_guardian_of.get(session_id, [])
        if guardian_of:
            search_filters = {"user_id_any": [user_id] + list(guardian_of)}
        else:
            search_filters = {"user_id": user_id}

        raw_results = self._storage.search(
            embedding=embedding,
            filters=search_filters,
            limit=limit * 5,  # over-fetch so the activation gate has a larger pool
        )

        # Full-text search — BM25 exact word matching
        fts_results = self._storage.search_fts(
            query_text=query,
            filters=search_filters,
            limit=limit * 5,
        )

        # Hybrid fusion — RRF combines vector + full-text rankings
        if fts_results:
            raw_results = self._rrf_fuse(raw_results, fts_results, limit=limit * 5)
        # If FTS returned nothing (no exact word matches), vector results stand alone

        # Entity graph search — extract entities from query, traverse graph
        if self._entity_extractor and self._entity_extractor.available:
            query_entities = self._entity_extractor.extract(query)
            if query_entities:
                entity_names = [e["name"] for e in query_entities]
                graph_results = self._storage.search_graph(entity_names, search_filters, limit * 5)
                if graph_results:
                    # Merge graph results with existing results, deduplicate by fact_id
                    existing_ids = {r.get("fact_id") for r in raw_results}
                    for gr in graph_results:
                        if gr.get("fact_id") not in existing_ids:
                            # Give graph results a moderate score so they pass the floor
                            gr["score"] = 0.3
                            raw_results.append(gr)

        is_correction = self._trust.is_correction(user_message) if user_message else False

        # Score and gate
        floor = self._trust.get("relevance_floor")
        scored = []
        silent_facts = []  # track high-relevance silent facts as fallback
        for fact in raw_results:
            # Skip facts already marked for atrophy — they're in grace period
            # and should not surface in context
            if fact.get("atrophy_marked_at"):
                continue
            # Activation maturation
            activation = self._trust.compute_activation(
                fact.get("created_at", _now_iso()),
                fact.get("retrieval_count", 0),
            )

            # Relevance is the COSINE similarity, not `score` — when FTS
            # matches, _rrf_fuse overwrites `score` with a rank score (~0.016-
            # 0.033, a completely different scale). Gating on `score` silently
            # dropped every highly-relevant fact on any query with keyword
            # hits. `vector_score` carries the cosine; FTS-only facts have no
            # cosine and fall back to the rank score.
            emb_score = fact.get("vector_score")
            if emb_score is None:
                emb_score = fact.get("score", 0)
            emb_score = float(emb_score or 0.0)

            # FTS-only facts (keyword hit, no vector hit) arrive with no
            # vector_score and a rank-scale `score`, which would zero them out
            # and silently drop exact keyword matches on any store big enough
            # that the vector over-fetch misses them. Compute the real cosine
            # against the query embedding so relevance stays on one scale.
            if fact.get("vector_score") is None and embedding is not None:
                stored = self._storage.get_embedding(fact.get("fact_id"))
                if stored:
                    emb_score = 1.0 - self._cosine_distance(embedding, stored)
                    emb_score = float(emb_score or 0.0)

            conf_floor = self._trust.get("recall_confidence_floor")
            if activation < 0.5:
                # Confidence rescue: a just-stored fact with activation < 0.5
                # (maturation sigmoid early, retrieval_count 0) but STRONG cosine
                # (≥ recall_confidence_floor) IS the correct answer for this
                # query — demoting it to the silent fallback pool lets stale
                # matured junk (past floor with 0.25-0.32 cosines) starve it.
                # Measured live: the true best fact (0.534) sat silent while
                # 0.28-0.32 stale facts gated as active. High relevance IS the
                # evidence of memory's answer; activation tracks repetition,
                # not correctness of the match.
                if emb_score >= conf_floor:
                    surface_as_active = True
                elif emb_score >= floor:
                    fact["composite_score"] = emb_score
                    fact["activation"] = activation
                    silent_facts.append(fact)
                    continue
                else:
                    continue
            else:
                surface_as_active = emb_score >= floor

            if not surface_as_active:
                continue

            # Composite score — relevance is MANDATORY, trust/activation only
            # modulate it. Trust is never an independent additive term: with
            # the old additive form (emb*w + trust*w + act*w) a saturated fact
            # cleared a 0.13 floor with embedding similarity of ZERO, so stale
            # facts surfaced on any topic.
            #
            trust_weight = self._trust.get("trust_weight")

            trust_score = fact.get("trust_score", 0.5)
            # Trust modulates relevance by at most `trust_weight` (0.20):
            # full trust yields raw relevance, zero trust dampens it to 0.8x.
            composite = emb_score * (1.0 - trust_weight * (1.0 - trust_score))

            fact["composite_score"] = composite
            fact["relevance"] = emb_score  # observability
            fact["effective_trust"] = trust_score  # kept for observability/logging
            fact["activation"] = activation

            scored.append(fact)

        # Relevance floor gating
        gated = [f for f in scored if f["composite_score"] >= floor]

        # Fallback: if no active facts passed the gate, use high-relevance silent facts
        # so recall isn't empty when all matching facts are still in the maturation period.
        if not gated and silent_facts:
            silent_facts.sort(key=lambda f: f["composite_score"], reverse=True)
            budget = self._config.get(
                "facts_per_turn", self._config.get("context_budget", 20)
            )
            return silent_facts[:budget]

        # Sort by composite, take top facts_per_turn
        budget = self._config.get(
            "facts_per_turn", self._config.get("context_budget", 20)
        )
        gated.sort(key=lambda f: f["composite_score"], reverse=True)

        # Temporal recall: on a time-shaped query, fact dates re-rank the
        # already-gated pool. The relevance floor gate above ran on the
        # un-boosted composite — proximity reorders, never admits.
        intent = self._temporal_intent(query)
        if intent is not None and len(gated) > 1:
            now_days = datetime.now(timezone.utc).timestamp() / 86400.0
            for f in gated:
                prox = self._temporal_proximity(f.get("created_at"), intent, now_days)
                f["temporal_score"] = f["composite_score"] + self._TEMPORAL_WEIGHT * prox
                label = self._filed_label(f.get("created_at"))
                if label:
                    f["filed"] = label
            gated.sort(key=lambda f: f["temporal_score"], reverse=True)

        # Supersession (#19): when both sides of an OPEN contradiction clear
        # the floor for THIS query, the correction wins — the older fact is
        # dropped from this turn's context. Safety valve: if the correction
        # is not in the gated pool (below floor / not retrieved), the older
        # fact still surfaces — a noisy NLI label can misorder at worst,
        # never hide. This also reverses entrenchment: the correction now
        # collects the retrieval boosts that used to reinforce the old fact.
        if len(gated) > 1 and self._storage is not None:
            supers = self._storage.open_supersessions(
                [f.get("fact_id") for f in gated])
            if supers:
                in_pool = {f.get("fact_id") for f in gated}
                gated = [f for f in gated
                         if f.get("fact_id") not in supers
                         or supers[f.get("fact_id")] not in in_pool]

        return gated[:budget]

    # ── Prefetch (Thalamus → Prefrontal Cortex) ───────────────────

    _INJECTION_RETENTION_DAYS = 90
    _PRUNE_INJECTION_INTERVAL_S = 86400

    def _next_session_turn(self, session_id: str) -> int:
        """Per-session prefetch sequence number (same for every row of a turn)."""
        turns = getattr(self, "_session_turns", None)
        if turns is None:
            self._session_turns = turns = {}
        with self._session_lock:
            if session_id not in turns and len(turns) >= self._MAX_SESSIONS:
                turns.pop(next(iter(turns)))
            turn = turns.get(session_id, 0) + 1
            turns[session_id] = turn
        return turn

    # ── W5 learned silence gate (always on, self-managing) ────────────

    def _gate_lifecycle(self, store) -> dict:
        raw = store.get_meta("gate_lifecycle", "") if store is not None else ""
        try:
            life = json.loads(raw) if raw else {}
        except Exception:
            life = {}
        return life if isinstance(life, dict) else {}

    def _gate_read_state(self):
        """(state, model); a missing/invalid model under shadow/learned falls
        back to floors with one WARNING and a persisted 7d retry."""
        store = self._storage
        if store is None or not hasattr(store, "get_meta"):
            return "floors", None
        state = str(store.get_meta("gate_state", "floors") or "floors").strip()
        if state not in ("floors", "shadow", "learned"):
            state = "floors"
        if state not in ("shadow", "learned"):
            # Absent/floors state with no model is a silent fresh install.
            return "floors", None
        raw = store.get_meta("gate_model", "")
        try:
            return state, load_gate_model(raw)
        except GateModelError as e:
            self._gate_fallback(state, str(e))
            return "floors", None

    def _gate_fallback(self, state: str, reason: str) -> None:
        store = self._storage
        logger.warning(
            "limbic: learned gate fallback to floors (state=%s): %s; "
            "clearing model and retrying in 7d", state, reason)
        if store is None or not hasattr(store, "set_metas"):
            return
        now = datetime.now(timezone.utc)
        life = self._gate_lifecycle(store)
        life["retry_after"] = (now + timedelta(
            seconds=_GATE_RETRY_S)).isoformat()
        life["recalibrating"] = False
        try:
            store.set_metas({
                "gate_model": "",
                "gate_state": "floors",
                "gate_lifecycle": json.dumps(life, sort_keys=True),
            })
        except Exception as e:
            logger.warning("limbic: gate fallback persist failed: %s", e)

    def _maybe_gate_maintenance(self) -> None:
        """W5 24h-gated automatic gate lifecycle.

        Called from prefetch() before the abstain return so abstain-only
        profiles advance. Exceptions leave persisted state unchanged.
        """
        store = self._storage
        if (store is None or not hasattr(store, "get_meta")
                or not hasattr(store, "set_metas")):
            return
        try:
            now = datetime.now(timezone.utc)
            life = self._gate_lifecycle(store)
            last = _parse_ts(life.get("last_maintenance_ts"))
            if (last is not None
                    and (now - last).total_seconds() < _GATE_MAINTENANCE_INTERVAL_S):
                return
            state, model = self._gate_read_state()
            # Re-read: _gate_read_state may have persisted a fallback reset.
            life = self._gate_lifecycle(store)
            if state in ("shadow", "learned") and model is None:
                # _gate_read_state already reset and persisted the fallback.
                life["last_maintenance_ts"] = now.isoformat()
                store.set_metas({
                    "gate_lifecycle": json.dumps(life, sort_keys=True)})
                return
            updates = self._gate_maintenance_transition(
                store, state, model, life, now)
            if updates:
                store.set_metas(updates)
        except Exception as e:
            logger.warning(
                "limbic: gate maintenance failed (state unchanged): %s", e)

    def _gate_maintenance_transition(self, store, state: str, model,
                                     life: dict, now: datetime) -> dict:
        """Compute the next lifecycle state; caller persists `updates`."""
        now_s = now.isoformat()
        updates: dict = {}
        if not life.get("gate_epoch"):
            life["gate_epoch"] = now_s  # set once; every count/fit uses ts >
        epoch = life["gate_epoch"]

        if state == "floors":
            updates["gate_state"] = "floors"
            retry = _parse_ts(life.get("retry_after"))
            if (retry is None or now >= retry) and hasattr(
                    store, "injection_labelled_rows"):
                rows = store.injection_labelled_rows(
                    epoch, inclusive=False, limit=5000)
                pos = sum(1 for r in rows if r.get("outcome") == "continuation")
                neg = len(rows) - pos
                if (len(rows) >= MIN_FIT_ROWS and pos >= MIN_CLASS_ROWS
                        and neg >= MIN_CLASS_ROWS):
                    life["last_fit_attempt_ts"] = now_s
                    train, holdout = split_70_30(rows)
                    try:
                        candidate = fit_gate_model(
                            train, fitted_at=now_s, seed=GATE_SEED)
                        metrics = evaluate_model(
                            candidate, holdout, prior=outcome_rate(train))
                        candidate["holdout_metrics"] = metrics
                        if passes_fit_gate(metrics):
                            updates["gate_model"] = dump_gate_model(candidate)
                            updates["gate_state"] = "shadow"
                            life["shadow_started_at"] = now_s
                            life["recalibrating"] = False
                            life.pop("retry_after", None)
                        else:
                            life["retry_after"] = (now + timedelta(
                                seconds=_GATE_RETRY_S)).isoformat()
                    except GateFitError as e:
                        logger.debug("limbic: gate initial fit failed: %s", e)
                        life["retry_after"] = (now + timedelta(
                            seconds=_GATE_RETRY_S)).isoformat()
        elif state == "shadow":
            recal = bool(life.get("recalibrating"))
            started = _parse_ts(life.get("shadow_started_at"))
            if started is None:
                started = now
                life["shadow_started_at"] = now_s
            elapsed_ok = (now - started).total_seconds() >= (
                _GATE_SHADOW_MIN_DAYS * 86400)
            need = _GATE_RECAL_MIN_ROWS if recal else _GATE_SHADOW_MIN_ROWS
            graded = []
            if elapsed_ok and hasattr(store, "injection_labelled_rows"):
                graded = store.injection_labelled_rows(
                    started.isoformat(), inclusive=True, limit=5000)
            if len(graded) >= need:
                if recal:
                    self._gate_recalibrate(
                        model, graded, now, life, updates)
                else:
                    total_ab, cont_ab = abstain_stats(model, graded)
                    if promoted(total_ab, cont_ab, len(graded)):
                        life["recalibrating"] = False
                        life["recal_due_at"] = (now + timedelta(
                            seconds=_GATE_RECAL_PERIOD_S)).isoformat()
                        updates["gate_state"] = "learned"
                    else:
                        updates["gate_model"] = ""
                        updates["gate_state"] = "floors"
                        life["recalibrating"] = False
                        life["retry_after"] = (now + timedelta(
                            seconds=_GATE_RETRY_S)).isoformat()
        elif state == "learned":
            due = _parse_ts(life.get("recal_due_at"))
            if due is not None and now >= due:
                updates["gate_state"] = "shadow"
                life["shadow_started_at"] = now_s
                life["recalibrating"] = True

        life["last_maintenance_ts"] = now_s
        updates["gate_lifecycle"] = json.dumps(life, sort_keys=True)
        return updates

    def _gate_recalibrate(self, model: dict, graded: list[dict],
                          now: datetime, life: dict, updates: dict) -> None:
        """Periodic recalibration on fresh shadow rows: 70% train / 30%
        holdout; replace only if the candidate beats the incumbent there."""
        now_s = now.isoformat()
        train, holdout = split_70_30(graded)
        candidate = None
        metrics = None
        try:
            candidate = fit_gate_model(train, fitted_at=now_s, seed=GATE_SEED)
            metrics = evaluate_model(candidate, holdout,
                                     prior=outcome_rate(train))
            candidate["holdout_metrics"] = metrics
        except GateFitError as e:
            logger.debug("limbic: gate recalibration fit failed: %s", e)
        accept = False
        if candidate is not None and passes_fit_gate(metrics):
            total_ab, cont_ab = abstain_stats(candidate, holdout)
            if promoted(total_ab, cont_ab, len(holdout)):
                accept = brier_score(candidate, holdout) < brier_score(
                    model, holdout)
        life["recalibrating"] = False
        if accept:
            updates["gate_model"] = dump_gate_model(candidate)
            logger.info("limbic: gate recalibrated on %d fresh rows (brier %.4f)",
                        len(graded), metrics["brier"])
        else:
            logger.info("limbic: gate recalibration rejected; incumbent kept")
        # Both branches restore the applied gate (incumbent unchanged when
        # rejected) and push the next recalibration 30d from completion.
        updates["gate_state"] = "learned"
        life["recal_due_at"] = (now + timedelta(
            seconds=_GATE_RECAL_PERIOD_S)).isoformat()

    def _apply_learned_gate(self, results: list[dict], query: str,
                            session_turn: int) -> tuple[list[dict], list[dict]]:
        """Apply the gate right after _apply_surface_budget (in place).

        Shadow records p/decision without changing decisions; learned skips
        candidates with p < 0.5 (subtract-only, safety rail keeps highest-p).
        Returns the final results and their post-budget feature records.
        """
        records = _feature_records(results, query, session_turn)
        state, model = self._gate_read_state()
        if not results or state not in ("shadow", "learned") or model is None:
            return results, records
        try:
            return self._gate_apply_state(results, records, state, model)
        except Exception as e:
            logger.warning("limbic: learned gate evaluation failed "
                           "(floors this turn): %s", e)
            return results, records

    def _gate_apply_state(self, results: list[dict], records: list[dict],
                          state: str, model: dict):
        probs = [float(p) for p in score_matrix(model, records)]
        if state == "shadow":
            n_inject = 0
            for rec, p in zip(records, probs):
                decision = "inject" if p >= GATE_P_THRESHOLD else "abstain"
                rec["gate_p"] = p
                rec["gate_decision"] = decision
                if decision == "inject":
                    n_inject += 1
            # Floors inject every candidate in shadow: gate "inject" agrees,
            # gate "abstain" disagrees (counter suffix = gate decision).
            self._bump_metric("gate_turns")
            if n_inject:
                self._bump_metric("gate_shadow_agree_inject", n_inject)
            if n_inject < len(probs):
                self._bump_metric("gate_shadow_disagree_abstain",
                                  len(probs) - n_inject)
            return results, records

        keep = [i for i, p in enumerate(probs) if p >= GATE_P_THRESHOLD]
        if not keep:
            # Safety rail: never silence a non-empty post-budget list.
            best = max(range(len(probs)), key=lambda i: (probs[i], -i))
            keep = [best]
        skipped = len(results) - len(keep)
        self._bump_metric("gate_turns")
        if skipped:
            self._bump_metric("gate_skipped_candidates", skipped)
        self._bump_metric("gate_injected", len(keep))
        kept_records = []
        for i in keep:
            rec = dict(records[i])
            rec["gate_p"] = probs[i]
            rec["gate_decision"] = ("inject" if probs[i] >= GATE_P_THRESHOLD
                                    else "abstain")
            kept_records.append(rec)
        results[:] = [results[i] for i in keep]
        return results, kept_records

    def _record_injection_events(self, results: list[dict], query: str,
                                 session_id: str, session_turn: int,
                                 ts: str,
                                 records: list[dict] | None = None) -> list[int]:
        """Snapshot surface-time features into injection_events (W2).

        One row per surfaced fact, post-budget and pre bump_retrievals so the
        offline fitter never reconstructs time-varying state. Fails soft.
        """
        if not results or self._storage is None:
            return []
        insert = getattr(self._storage, "insert_injection_events", None)
        if insert is None:
            return []
        if records is None or len(records) != len(results):
            records = _feature_records(results, query, session_turn)
        events = []
        for rec in records:
            event = {"ts": ts, "session_id": session_id}
            event.update(rec)
            events.append(event)
        try:
            return list(insert(events))
        except Exception:
            return []

    def _maybe_prune_injection_events(self) -> None:
        """Prune >90d injection_events at most once per 24h (gate in _limbic_meta)."""
        store = self._storage
        if store is None or not hasattr(store, "prune_injection_events"):
            return
        try:
            now = time.time()
            try:
                last = float(store.get_meta("injection_events_pruned_at", "0") or 0)
            except Exception:
                last = 0.0
            if now - last < self._PRUNE_INJECTION_INTERVAL_S:
                return
            cutoff = (datetime.now(timezone.utc)
                      - timedelta(days=self._INJECTION_RETENTION_DAYS)).isoformat()
            store.prune_injection_events(cutoff)
            store.set_meta("injection_events_pruned_at", str(now))
        except Exception:
            pass

    def injection_report(self, days: int = 30) -> dict:
        """Aggregate injection_events over the last `days` (read side, W2).

        Outcome labels are behavioural proxies, not ground truth, and the
        report returns class counts for all four:
          - 'continuation' (overlap > 0.3, no correction cue) is the useful proxy
          - 'correction' (correction cue + overlap > 0.3) is the harmful proxy
            (it also imposes a trust penalty in _evaluate_trust_signals)
          - 'unused' conflates topic shifts with non-use — a weak negative
          - unresolved rows (outcome NULL) are abandoned sessions, not negatives

        Includes mean overlap, relevance/trust band breakdowns, gate
        availability, and the per-turn denominators from recall_metrics.
        """
        store = self._storage
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        stats = (store.injection_event_stats(cutoff)
                 if store is not None and hasattr(store, "injection_event_stats")
                 else {})
        try:
            metrics = store.get_metrics() if store is not None else {}
        except Exception:
            metrics = {}
        outcomes = {"continuation": 0, "correction": 0, "unused": 0, "unresolved": 0}
        for k, v in (stats.get("outcomes") or {}).items():
            if k in outcomes:
                outcomes[k] = int(v)
        return {
            "days": days,
            "events": int(stats.get("events", 0)),
            "outcomes": outcomes,
            "mean_overlap": stats.get("mean_overlap"),
            "by_relevance": stats.get("by_relevance", []),
            "by_trust": stats.get("by_trust", []),
            "gate": stats.get("gate", {}),
            "turns": {k: int((metrics or {}).get(k, 0)) for k in (
                "prefetch_turns", "prefetch_abstained", "facts_injected",
                "recall_turns", "recall_abstained")},
            "labels": ("behavioural proxies, not ground truth: continuation = "
                       "useful proxy; correction = harmful proxy (also a trust "
                       "penalty); unused = weak negative; unresolved = abandoned session"),
        }

    def _query_tail_text(self, session_id: str) -> str:
        with self._session_lock:
            ring = self._query_tails.get(session_id)
            if not ring:
                return ""
            tail = "\n".join(f"{u}\n{a}" for u, a in ring)
        return tail[-_QUERY_TAIL_TOTAL_CHARS:]

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Called before each LLM call. Returns context block or empty string."""
        if not self._initialised:
            logger.warning("limbic: prefetch skipped — not initialised")
            return ""

        uid = self._get_user_id(session_id)
        if uid is None:
            logger.warning("limbic: prefetch skipped — no user_id (session=%s)", session_id)
            return ""

        # W2 retention prune runs before any abstain return so abstain-only
        # profiles still prune. Counters let a report know the denominator
        # even on turns where nothing surfaces.
        self._maybe_prune_injection_events()
        # W5 automatic gate lifecycle: runs before any abstain return so
        # abstain-only profiles still advance floors/shadow/recalibration.
        self._maybe_gate_maintenance()
        self._bump_metric("prefetch_turns")
        session_turn = self._next_session_turn(session_id)

        # Step 1: Evaluate trust signals from previous turn
        self._evaluate_trust_signals(query, session_id)

        # Step 2: Search
        search_query = query
        if self._config.get("query_mode", "user") == "user+tail":
            tail = self._query_tail_text(session_id)
            if tail:
                search_query = f"{query}\n{tail}"
        results = self._search(search_query, uid, session_id=session_id, user_message=query)

        # Top-confidence guard (same defect class as the recall gate): if even
        # the best fact's relevance (cosine) can't clear recall_confidence_floor,
        # the turn's query is a near-miss — inject nothing rather than bias the
        # LLM with tangential facts. Per-fact relevance_floor still applies below.
        trust = self._trust
        if trust is not None and results:
            top_rel = max(float(r.get("relevance", r.get("composite_score", 0.0)) or 0.0)
                          for r in results)
            if top_rel < trust.get("recall_confidence_floor"):
                logger.info("limbic: prefetch abstained (top relevance %.3f < %.3f)",
                            top_rel, trust.get("recall_confidence_floor"))
                self._bump_metric("prefetch_abstained")
                return ""

        # Already-known suppression: drop facts surfaced in the last K
        # prefetches of this session BEFORE the budget, so the next-ranked
        # fact fills the freed slot. Separate structure from _session_buffer
        # (trust-signal state); suppressed facts are not recalled, so they
        # get no retrieval/trust change and no telemetry row.
        supp = getattr(self, "_suppression_index", None)
        if supp is None:
            self._suppression_index = supp = {}
        with self._session_lock:
            index = supp.get(session_id) or {}
            if index:
                for fid in [f for f, s in index.items()
                            if session_turn - s >= SUPPRESSION_TURNS]:
                    del index[fid]
                if not index:
                    supp.pop(session_id, None)
            known = set(index)
        if known:
            kept = [r for r in results if r.get("fact_id") not in known]
            n_suppressed = len(results) - len(kept)
            if n_suppressed:
                self._bump_metric("already_known_suppressed", n_suppressed)
            results = kept

        # Surface budget: rank-ordered hard cap on surfaced tokens, cut
        # BEFORE retrieval metadata — a fact the budget kept dark was not
        # injected, and injection is what retrieval_count counts. The
        # confidence guard above ran pre-cut on the uncut pool: the budget
        # keeps the composite-order head, but under mixed trust the fact
        # the guard gated on (max relevance) is not necessarily the head.
        results = _apply_surface_budget(results)
        # W5 learned silence gate: placed immediately after the surface budget
        # and before suppression index / retrieval bumps / event rows /
        # _session_buffer / formatting (skipped facts leave no trace).
        results, feature_records = self._apply_learned_gate(
            results, query, session_turn)
        if results:
            with self._session_lock:
                if session_id not in supp and len(supp) >= self._MAX_SESSIONS:
                    supp.pop(next(iter(supp)))
                idx = supp.setdefault(session_id, {})
                for fact in results:
                    fid = fact.get("fact_id")
                    if fid is not None:
                        idx[fid] = session_turn
        if not results:
            self._bump_metric("prefetch_abstained")

        logger.info("limbic: prefetch user=%s results=%d", uid, len(results))

        # Step 3: Update retrieval metadata. NO trust boost here —
        # prefetch injection is not retrieval. Rewarding injection lets any
        # fact that surfaces once keep surfacing (rich-get-richer loop:
        # trust lifts rank → rank keeps it injected → more trust). Trust
        # moves only on real signals in _evaluate_trust_signals()
        # (continuation +0.03 / correction −0.05). retrieval_count and
        # last_retrieved still update: maturation needs the former, the
        # decay clock resets only on genuine surfacing.
        now_iso = _now_iso()

        # W2 injection-usefulness telemetry: one row per surfaced fact,
        # features snapshotted post-budget and before bump_retrievals.
        event_ids = self._record_injection_events(results, query, session_id,
                                                  session_turn, now_iso,
                                                  records=feature_records)
        if results:
            self._bump_metric("facts_injected", len(results))

        injected_ids = []
        for fact in results:
            # Detect maturation crossing for timing recording (adaptation).
            # The matured_at stamp itself is handled by the SQLite track_maturity
            # event, but we still need to detect the crossing here to record
            # hours-to-maturity for the maturation curve adaptation engine.
            activation = fact.get("activation", 0.0)
            new_retrieval_count = fact.get("retrieval_count", 0) + 1
            if activation >= 0.5 and not fact.get("matured_at") and new_retrieval_count >= 5:
                hours_to_mature = 0.0
                created_at = fact.get("created_at")
                if created_at:
                    try:
                        if isinstance(created_at, datetime):
                            created = created_at if created_at.tzinfo else created_at.replace(tzinfo=timezone.utc)
                        else:
                            created = datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
                        now_dt = datetime.now(timezone.utc)
                        hours_to_mature = (now_dt - created).total_seconds() / 3600
                        self._trust.record_maturity(hours_to_mature)
                    except Exception:
                        pass
                logger.debug("limbic: fact %d maturing (activation=%.2f, hours=%.1f)", fact["fact_id"], activation, hours_to_mature)

            injected_ids.append(fact["fact_id"])

        # F11: one batched touch transaction per turn (commit point stays at
        # the turn boundary). Backends/tests without the batch method keep
        # the original per-fact update() path.
        bump = getattr(self._storage, "bump_retrievals", None)
        if bump is not None:
            bump(injected_ids, now_iso)
        else:
            for fact in results:
                self._storage.update(
                    fact["fact_id"],
                    retrieval_count=fact.get("retrieval_count", 0) + 1,
                    last_retrieved=now_iso,
                )

        # Step 4: Store in session buffer for next-turn evaluation
        with self._session_lock:
            if len(self._session_buffer) >= self._MAX_SESSIONS:
                self._session_buffer.pop(next(iter(self._session_buffer)))
            self._session_buffer[session_id] = [
                {"fact_id": fid, "event_id": event_ids[i] if i < len(event_ids) else None}
                for i, fid in enumerate(injected_ids)
            ]

        # Step 4b: REMOVED (L2, plan 2026-10-24) — atrophy marking lives solely
        # in `_apply_temporal_decay`'s full-scan loop, which sees every fact of
        # the user; the recall-results marking here could never see facts that
        # stopped matching queries (the "sweeper blind" bug).

        # Step 5: Trust engine tick (includes atrophy sweep)
        self._trust.tick()
        self._apply_temporal_decay(uid)
        self._sweep_atrophy(uid)
        self._recheck_contradictions(uid)

        # Step 5b: Periodic in-process DB maintenance (replaces external cron)
        self._maybe_optimize()

        # Step 6: Format context block with identity directive
        display_name = self._session_display_name.get(session_id, uid)
        scope = self._session_scope.get(session_id, "adult")
        
        fact_lines = []
        for fact in results:
            # Suppress ephemeral date facts at retrieval time (defense-in-depth)
            # in case any were stored before the write-time filter was added
            if self._is_ephemeral_date_fact(fact.get("content", "")):
                logger.info("limbic: suppressed stale date fact at retrieval (fact_id=%s)",
                            fact.get("fact_id"))
                continue
            fact_lines.append(fact["content"])

        # The identity line is deliberately ALWAYS-ON (audit F9(a)); the
        # user-separation rule only emits when a fact was actually injected
        # (audit F9(b)).
        context_parts = [
            f"You're chatting with {display_name} ({scope}). Recalled user preferences shape your responses.",
        ]
        if fact_lines:
            context_parts.append(
                f"User-separation rule: You are talking to {display_name}. Do not reference, mention, or apply "
                f"other users' personal data (training, health, nutrition, schedule, preferences). "
                f"If recalled context or conversation history mentions another user, do not surface it "
                f"to {display_name}."
            )
            context_parts.extend(fact_lines)

        context = "\n".join(context_parts)

        return f"<limbic-context>\n{context}\n</limbic-context>"

    def recall_status(self) -> Optional[RecallStatus]:
        """Permanently muted — nothing to see here.

        The old "🧠 limbic — recalled N memories" chat line is redundant:
        Hermes surfaces tool calls natively. Method kept because the
        MemoryManager contract calls it; it now always returns None.
        """
        return None

    # ── Trust signals (Amygdala feedback) ──────────────────────────

    def _evaluate_trust_signals(self, user_message: str, session_id: str):
        """Evaluate continuation/correction signals on previously injected facts.

        Pops the session buffer so repeated prefetches without a new injection
        neither rewrite the W2 outcome row nor re-apply the trust delta.
        """
        with self._session_lock:
            last_injected = self._session_buffer.pop(session_id, [])

        if not last_injected:
            return

        is_correction = self._trust.is_correction(user_message)
        upd = getattr(self._storage, "update_injection_outcome", None)

        for entry in last_injected:
            # Handle both old format (int) and new format (dict)
            fact_id = entry.get("fact_id") if isinstance(entry, dict) else entry
            event_id = entry.get("event_id") if isinstance(entry, dict) else None

            fact = self._storage.get(fact_id)
            if not fact:
                continue

            overlap = self._trust.text_overlap(fact.get("content", ""), user_message)
            outcome = "unused"

            if is_correction and overlap > 0.3:
                outcome = "correction"
                # Regex-based correction — devalue trust (same correction floor
                # as the NLI dock: sibling paths inherit the bound, not the fix)
                old = fact.get("trust_score", 0.5)
                new_trust = max(min(old, self._trust.correction_floor_value()),
                                old - self._trust.correction_penalty_value())
                self._storage.update(fact_id, trust_score=new_trust)
                self._trust.record_signal(fact_id, was_continuation=False, was_correction=True)
                # Organic atrophy: evaluate the corrected fact against existing criteria
                self._check_organic_atrophy(
                    fact_id, new_trust,
                    fact.get("last_retrieved"),
                    created_at=fact.get("created_at"),
                )
            elif overlap > 0.3:
                outcome = "continuation"
                # Continuation — reinforce trust
                new_trust = min(1.0, fact.get("trust_score", 0.5) +
                               self._trust.continuation_boost_value())
                self._storage.update(fact_id, trust_score=new_trust)
                self._trust.record_signal(fact_id, was_continuation=True, was_correction=False)

            # W2 side-write: once-only outcome, never part of the trust math.
            if event_id is not None and upd is not None:
                try:
                    upd(event_id, outcome, overlap)
                except Exception:
                    pass

    # ── Reconsolidation (write-time NLI, in remember()) ────────────────
    #
    # Correction is handled at write time: a new fact contradicting an existing
    # one penalises the existing fact's trust. There is no read-time channel.
    # facts via vector similarity. If the user message is a correction, the mature
    # fact's trust is penalised — it fades naturally. No content is ever modified.
    # The _check_reconsolidation() and _blend_content() methods were removed.

    # ── Atrophy evaluation after trust penalties ────────────────────

    def _check_organic_atrophy(self, fact_id: int, trust_score: float,
                                last_retrieved, created_at=None):
        """Evaluate whether a fact qualifies for atrophy after a trust penalty.

        Uses the same is_atrophy_candidate() criteria and mark_atrophy() path
        as the search-results path. trust_score already includes temporal decay.
        """
        try:
            if self._trust.is_atrophy_candidate(
                trust_score=trust_score,
                last_retrieved=last_retrieved,
                created_at=created_at,
            ):
                self._storage.mark_atrophy(fact_id)
                self._atrophy_marked_count += 1
                logger.debug("limbic: organic atrophy mark for fact %d (trust=%.3f)",
                             fact_id, trust_score)
        except Exception as e:
            logger.debug("limbic: organic atrophy check failed: %s", e)

    # ── Continuing correction ──────────────────────────────────────

    def _recheck_contradictions(self, user_id: str):
        """Re-evaluate open contradiction links, bounded per turn.

        Write-time NLI is one-shot: it penalises the older fact once and stops.
        If that trust later recovers through continuations, the correction is
        undone with nothing to notice. This pass gives the correction a channel
        that persists after the write.

        Two terminal conditions, either of which resolves the link:
          - the correction landed: older fact's trust has reached the
            correction floor (a floored fact resolves instead of spinning —
            an un-resolvable clamp would eat the per-turn budget forever)
          - the correction is stale: NLI no longer agrees the pair contradicts
        One non-terminal case re-asserts the penalty: the older fact recovered
        above the correction floor AND NLI still confirms the contradiction.
        """
        if not self._storage or not self._trust:
            return

        max_per_turn = int(self._trust.get("max_corrections_per_turn"))
        ttl_days = int(self._trust.get("correction_link_ttl_days"))
        floor = self._trust.correction_floor_value()

        try:
            # Expire stale links first so the bounded query below spends its
            # budget on live pairs.
            cutoff = (datetime.now(timezone.utc) - timedelta(days=ttl_days)).isoformat()
            self._storage.delete_expired_contradictions(cutoff)

            links = self._storage.unresolved_contradictions(user_id, limit=max_per_turn)
            if not links:
                return

            reasserted = resolved = 0
            for link in links:
                older_id = link["older_fact_id"]
                older_trust = link.get("older_trust", 0.5)

                # Landed — the corrected fact has faded (the committed
                # measured predicate: landed when trust <= correction_floor).
                if older_trust <= floor:
                    self._storage.resolve_contradiction(link["newer_fact_id"], older_id)
                    resolved += 1
                    continue

                # Still contradictory? Only pay for NLI when the older fact has
                # recovered enough that the penalty is being outvoted.
                nli_label = "neutral"
                if self._nli and link.get("newer_content") and link.get("older_content"):
                    nli_label = self._nli.classify(link["older_content"], link["newer_content"])

                if nli_label != "contradiction":
                    # No longer true (the older fact was itself corrected, or the
                    # newer fact is stale). Stop tracking it.
                    self._storage.resolve_contradiction(link["newer_fact_id"], older_id)
                    resolved += 1
                    continue

                # Contradiction persists and the penalty has been outvoted —
                # re-assert it. Bounded: one trust write per link. The floor
                # applies here too: a persistent contradiction may pin a fact
                # at the floor but never dock it below (same clamp as the
                # write-path dock).
                penalty = self._trust.correction_penalty_value()
                floor = self._trust.correction_floor_value()
                new_trust = max(min(older_trust, floor), older_trust - penalty)
                self._storage.update(older_id, trust_score=new_trust)
                self._check_organic_atrophy(
                    older_id, new_trust,
                    None,
                    created_at=link.get("older_created_at"),
                )
                reasserted += 1
                logger.info(
                    "limbic: continuing correction — re-asserted fact %d "
                    "(trust %.2f → %.2f, contradicted by fact %d)",
                    older_id, older_trust, new_trust, link["newer_fact_id"],
                )

            if reasserted or resolved:
                logger.debug("limbic: contradiction recheck — %d re-asserted, %d resolved",
                             reasserted, resolved)
        except Exception as e:
            logger.warning("limbic: contradiction recheck failed: %s", e)

    # ── Atrophy sweep (gradual organic removal) ────────────────────

    def _apply_temporal_decay(self, user_id: str):
        """Apply Ebbinghaus temporal decay to all facts.

        Writes the decayed trust_score directly to the database. This runs
        every turn before the background scan, so trust_score always reflects
        both interaction history AND time-based forgetting.
        """
        if not self._storage or not self._trust:
            return
        try:
            # Fetch all facts with their timestamps
            rows = self._storage.decay_rows(user_id)
            if not rows:
                return
            # L1/L2 (plan 2026-10-24): this loop is the ONLY per-turn full scan
            # over the user's facts — it owns atrophy marking AND the filtered
            # heal rule, replacing the old recall-results marking and
            # _scan_and_sweep_gated_facts (both deleted; one site, one owner).
            open_ids = set(
                self._storage.open_supersessions(
                    [row["fact_id"] for row in rows]
                ).keys()
            )
            decayed = 0
            healed = 0
            marked = 0
            unmarked = 0
            for row in rows:
                old_trust = row.get("trust_score", 0.5)
                last_retrieved = row.get("last_retrieved")
                created_at = row.get("created_at")

                # decayed_at (the row's updated_at) is the previous decay
                # pass. Without it the anchor never advances and every turn
                # re-bills the whole elapsed interval — see apply_decay.
                new_trust = self._trust.apply_decay(
                    old_trust, last_retrieved, created_at=created_at,
                    decayed_at=row.get("updated_at"),
                )

                # L1 heal rule (reviewer-accepted, filtered): repair trust
                # gravestones — facts retrieved heavily but ground down by
                # pre-floor interference docks — ONLY when no contradiction
                # still stands against the fact (fact 1302 class: open link,
                # must NOT recover). Contradiction-penalized facts stay low.
                if (
                    new_trust < 0.10
                    and row.get("retrieval_count", 0) >= 10
                    and row["fact_id"] not in open_ids
                ):
                    new_trust = max(0.30, new_trust)
                    healed += 1
                    logger.info(
                        "limbic: healed gravestone fact %d → %.2f (r=%d, no open contradictions)",
                        row["fact_id"], new_trust, row.get("retrieval_count", 0),
                    )

                # L2: mark atrophy candidates here, where every fact of the
                # user is visible — the old recall-results marking could never
                # see facts that had stopped matching queries.
                if (
                    not row.get("atrophy_marked_at")
                    and self._trust.is_atrophy_candidate(
                        trust_score=new_trust,
                        last_retrieved=last_retrieved,
                        created_at=created_at,
                    )
                ):
                    self._storage.mark_atrophy(row["fact_id"])
                    marked += 1
                elif (
                    row.get("atrophy_marked_at")
                    and not self._trust.is_atrophy_candidate(
                        trust_score=new_trust,
                        last_retrieved=last_retrieved,
                        created_at=created_at,
                    )
                ):
                    # C4: the sweep does not re-check trust, so a fact that
                    # recovered above the threshold between mark and grace
                    # must leave the reap cohort — otherwise the sweep would
                    # delete a recovered fact.
                    self._storage.unmark_atrophy(row["fact_id"])
                    unmarked += 1

                # Only write if the value actually changed (avoid unnecessary DB writes)
                # Do NOT stamp last_retrieved here — decay is a metabolic process,
                # not a retrieval. The decay clock should only reset when a fact
                # actually surfaces in search results (real retrieval = reactivation).
                # mark_atrophy stamps its own atrophy_marked_at inside the store.
                if abs(new_trust - old_trust) > 0.001:
                    self._storage.update(
                        row["fact_id"],
                        trust_score=new_trust,
                    )
                    decayed += 1

            if decayed:
                logger.debug("limbic: applied temporal decay to %d facts (user=%s)", decayed, user_id)
            if healed or marked or unmarked:
                logger.info("limbic: decay pass healed=%d newly_marked=%d unmarked=%d (user=%s)",
                            healed, marked, unmarked, user_id)
        except Exception as e:
            logger.debug("limbic: temporal decay failed: %s", e)

    def _sweep_atrophy(self, user_id: str):
        """Sweep facts marked for atrophy whose grace period has elapsed.

        Runs every turn (via tick() → prefetch). Bounded by max_atrophy_per_turn.
        Facts are marked during temporal decay (and at write time) when their
        trust decays below the threshold. After a grace period they are
        physically deleted from the database — except the C4 reap-guard cohort:
        unresolved contradiction links and the configured reap_guard_excludes
        (chain-collateral facts blessed for retention) are never reaped here.
        F6 (audit 2026-12, option (b)): retrieval_count no longer exempts a
        marked fact — its count is passively injected, so it cannot buy reap
        protection; maturation still tracks the same counter.
        """
        if not self._storage:
            return
        try:
            grace_days = self._trust.atrophy_grace_days()
            max_per_turn = self._trust.max_atrophy_per_turn()
            excluded: set[int] = set()
            for x in (self._config.get("reap_guard_excludes") or []):
                try:
                    excluded.add(int(x))
                except (TypeError, ValueError):
                    pass  # a malformed entry must not kill the sweep

            # Compute cutoff ISO: now - grace_days
            from datetime import datetime, timedelta, timezone
            cutoff = datetime.now(timezone.utc) - timedelta(days=grace_days)
            cutoff_iso = cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")

            deleted = self._storage.sweep_atrophy(
                cutoff_iso, limit=max_per_turn, user_id=user_id,
                exclude_ids=excluded,
            )
            if deleted:
                self._atrophy_swept_count += deleted
                logger.info("limbic: atrophied %d facts for user=%s", deleted, user_id)
        except Exception as e:
            logger.debug("limbic: atrophy sweep failed: %s", e)

    # ── In-process DB maintenance ──────────────────────────────────

    _OPTIMIZE_INTERVAL_TURNS = 200   # PRAGMA optimize every ~200 prefetch calls
    _VACUUM_INTERVAL_S = 86400       # VACUUM at most once per 24h
    _OPTIMIZE_INTERVAL_S = 3600      # PRAGMA optimize at most once per 1h (turn gate is the primary)

    def _maybe_optimize(self) -> None:
        """Periodic SQLite maintenance — PRAGMA optimize + VACUUM.

        Runs inside prefetch() after the atrophy sweep, so it fires when
        the database has just been modified (facts deleted by atrophy).
        Replaces the external cron job (optimize_limbic.py).

        PRAGMA optimize: updates query planner stats. Fast, no exclusive
        lock needed. Gated by a turn counter (~every 200 turns).

        VACUUM: reclaims free pages from atrophied fact deletions. Needs
        a brief exclusive write lock. Gated by a 24h timestamp. If the
        gateway is mid-write, VACUUM is skipped (caught OperationalError).

        Both are no-ops if the storage backend isn't SQLite or is unset.
        """
        if not self._storage or not hasattr(self._storage, '_db'):
            return
        now = time.time()
        self._prefetch_count += 1

        # PRAGMA optimize — turn-gated (every ~200 turns) + time-gated (1h min)
        if (
            self._prefetch_count % self._OPTIMIZE_INTERVAL_TURNS == 0
            and (now - self._last_optimize_ts) >= self._OPTIMIZE_INTERVAL_S
        ):
            try:
                self._storage._db.execute("PRAGMA optimize")
                self._last_optimize_ts = now
                logger.debug("limbic: PRAGMA optimize (turn %d)", self._prefetch_count)
            except Exception as e:
                logger.debug("limbic: PRAGMA optimize failed: %s", e)

        # VACUUM — time-gated (once per 24h). Only runs if at least one
        # atrophy sweep has deleted facts since the last VACUUM (checked
        # via freelist_count — if 0 free pages, there's nothing to reclaim).
        if (now - self._last_vacuum_ts) >= self._VACUUM_INTERVAL_S:
            try:
                # Check if there are free pages to reclaim
                freelist = self._storage._db.execute(
                    "PRAGMA freelist_count"
                ).fetchone()[0]
                if freelist > 0:
                    self._storage._db.execute("VACUUM")
                    self._last_vacuum_ts = now
                    logger.info(
                        "limbic: VACUUM reclaimed %d free pages (turn %d)",
                        freelist, self._prefetch_count,
                    )
                else:
                    # No free pages — stamp the time so we don't check every turn
                    self._last_vacuum_ts = now
            except Exception as e:
                # VACUUM needs an exclusive lock; if the gateway is mid-write,
                # this will fail. Not an error — we'll try again next window.
                logger.debug("limbic: VACUUM skipped: %s", e)
                self._last_vacuum_ts = now  # don't retry every turn

    # ── Baseline seeding ───────────────────────────────────────────

    def _maybe_seed(self, user_id: str, user_profile: dict):
        """Seed baseline identity facts if none exist for this user."""
        existing = self._storage.count(user_id)
        if existing > 0:
            return  # already has data

        seed_fields = [
            ("canonical_name", "User canonical name: {value}"),
            ("display_name", "User display name: {value}"),
            ("scope", "User scope: {value}"),
            ("role", "User role: {value}"),
            ("email", "User email: {value}"),
        ]

        for field, template in seed_fields:
            value = user_profile.get(field)
            if value:
                content = template.format(value=value)
                self.remember(content, user_id=user_id, origin="seed")

        logger.info("limbic: seeded baseline identity for user=%s (%d facts)", user_id, len(seed_fields))

    # ── Operator functions ─────────────────────────────────────────

    def forget(self, user_id: str) -> dict:
        """Right to be forgotten. Removes all data for a user."""
        if not self._storage:
            return {"error": "Not initialised"}
        removed = self._storage.delete_user(user_id)
        return {"removed": removed, "status": "complete"}

    def forget_fact(self, fact_id: int, user_id: str | None = None) -> dict:
        """Remove a single fact by ID. user_id is REQUIRED (CLI resolves it).

        None user_id is only legal for operator CLI runs (root), never from
        an agent session — a factless delete-all path must not exist.
        """
        if not self._storage:
            return {"error": "Not initialised"}
        if user_id is None:
            # Trust boundary: refuse unscoped delete from non-CLI paths.
            # The CLI passes an explicit user; agent code never calls this.
            logger.warning("limbic: forget_fact called without user_id — refusing")
            return {"error": "user_id required for forget_fact"}
        fact = self._storage.get(fact_id)
        if not fact or fact.get("user_id") != user_id:
            return {"error": "fact not found for user", "fact_id": fact_id}
        ok = self._storage.delete_fact(fact_id)
        # Invariant: EVERY deletion writes a hash-only receipt — the CLI path
        # is not exempt (caught by a cleanup pass).
        self._write_deletion_receipt(user_id, fact_id, fact.get("content", ""))
        return {"removed": ok, "fact_id": fact_id}

    def forget_memory(self, query: str | None = None, fact_id: int | None = None,
                      user_id: str | None = None, session_id: str = "") -> dict:
        """Owner-initiated removal — the one manual control (see SPEC:
        Ownership boundary). Two-step by design (agent-facing `forget` tool):

        - ``forget(query=...)``: list candidate facts for review —
          nothing is deleted. Deliberately broader than recall: silent,
          fading, and superseded facts still surface here, because the
          memory an owner wants removed may be exactly one that never
          passes the recall gates.
        - ``forget(fact_id=...)``: remove that one fact (user-scoped),
          write a hash-only tombstone receipt — content is NOT retained —
          and return the removed content as confirmation.

        Mechanisms stay opaque; fact ids surface only inside this flow.
        """
        if not self._initialised or not self._storage:
            return {"error": "Limbic not initialised"}
        uid = user_id or self._get_user_id(session_id or "")
        if uid is None:
            return {"error": "No user_id resolved"}

        if query and fact_id is None:
            # Step 1: raw hybrid candidates — no activation gate, no
            # confidence floor, no supersession filtering. FTS always runs
            # (embedder optional); vector joins in when available.
            embedding = self._embedder.embed(query, is_query=True) if self._embedder else None
            filters = {"user_id": uid}
            candidates: list[dict] = []
            if embedding is not None:
                candidates = self._storage.search(embedding=embedding, filters=filters, limit=15)
            fts = self._storage.search_fts(query_text=query, filters=filters, limit=15)
            if fts:
                candidates = (self._rrf_fuse(candidates, fts, limit=15)
                              if candidates else fts)
            seen, deduped = set(), []
            for f in candidates:
                fid = f.get("fact_id")
                if fid not in seen:
                    seen.add(fid)
                    deduped.append(f)
            if not deduped:
                return {"status": "no_match", "candidates": [], "count": 0,
                        "hint": "no facts matched; try different wording"}
            out = []
            for f in deduped[:10]:
                out.append({
                    "fact_id": f.get("fact_id"),
                    "excerpt": (f.get("content") or "")[:120],
                    "created_at": f.get("created_at"),
                    "trust_score": f.get("trust_score"),
                })
            return {"status": "candidates", "candidates": out, "count": len(out),
                    "hint": "show these to the user; call forget again with the chosen fact_id"}

        if fact_id is not None and not query:
            # Step 2: delete, user-scoped, with a hash-only receipt.
            fact = self._storage.get(fact_id)
            if not fact or fact.get("user_id") != uid:
                return {"error": "fact not found for user", "fact_id": fact_id}
            content = fact.get("content") or ""
            ok = self._storage.delete_fact(fact_id)
            if ok:
                self._write_deletion_receipt(uid, fact_id, content)
            return {"removed": ok, "fact_id": fact_id, "content": content}

        return {"error": "exactly one of query / fact_id is required"}

    def _write_deletion_receipt(self, user_id: str, fact_id: int, content: str) -> None:
        """Hash-only tombstone. The receipt must never retain content —
        deleting a secret and keeping it in a log would defeat the point;
        re-remembering the same content is identifiable via the hash."""
        try:
            import hashlib
            db_path = getattr(self._storage, "_db_path", "")
            if not db_path:
                return
            receipt_path = db_path + ".deletions.jsonl"
            line = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "user_id": user_id,
                "fact_id": fact_id,
                "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                "content_chars": len(content),
            }
            with open(receipt_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(line) + "\n")
            os.chmod(receipt_path, 0o600)  # tighten every write, idempotent
        except Exception:
            logger.warning("limbic: deletion receipt write failed (delete stands)",
                           exc_info=True)

    def export(self, user_id: str) -> dict:
        """Data export. Returns all facts for a user."""
        if not self._storage:
            return {"error": "Not initialised"}
        return self._storage.export_user(user_id)

    def seed(self, user_id: str, content: str) -> dict:
        """Operator-initiated seeding without conversation."""
        return self.remember(content, user_id=user_id, origin="seed")

    def _embedder_stamp_text(self) -> str:
        """Human-readable running-embedder identity for stats."""
        try:
            from .embeddings import EMBEDDING_MODEL_NAME, EMBEDDING_DIMS
            return f"{EMBEDDING_MODEL_NAME} ({EMBEDDING_DIMS}d)"
        except Exception:
            return "bundled-onnx"

    def write_origins(self) -> dict:
        """Per-profile write-origin report (W1): facts per origin, the share
        ever retrieved, and average trust. Rows with NULL origin (written
        before attribution shipped) report as 'unknown'."""
        if not self._storage:
            return {"error": "Not initialised"}
        stats_fn = getattr(self._storage, "origin_stats", None)
        origins = stats_fn() if stats_fn is not None else []
        return {
            "origins": origins,
            "total_facts": sum(o["facts"] for o in origins),
        }

    def stats(self, user_id: str | None = None) -> dict:
        """Analytical self-evaluation — query the store for performance metrics.
        
        Returns per-user statistics: fact count, average trust,
        matured count, faded count (low trust). If user_id is None, returns
        aggregate stats across all users.
        """
        if not self._storage:
            return {"error": "Not initialised"}

        try:
            if user_id:
                # Per-user stats — use separate queries for reliability
                total = self._storage.count(user_id)
                
                avg_trust = self._storage.avg_trust(user_id)
                matured = self._storage.count_matured(user_id)
                faded = self._storage.count_faded(user_id, 0.3)

                # Atrophy metrics
                atrophy_marked = self._storage.count_atrophy_candidates()

                return {
                    "user_id": user_id,
                    "total_facts": total,
                    "avg_trust": round(avg_trust, 3),
                    "matured": matured,
                    "faded": faded,
                    "atrophy_marked": atrophy_marked,
                    "atrophy_swept": self._atrophy_swept_count,
                    "write_metrics": self._write_metrics(),
                    "write_origins": self.write_origins().get("origins", []),
                    "embedder": self._embedder_stamp_text(),
                    "stale_embedder": self._embedder_stale,
                    "entity_extraction": {
                        "enabled": bool(self._entity_extractor and self._entity_extractor.available),
                        "languages": getattr(self._entity_extractor, "_languages", None),
                    },
                }
            else:
                # Aggregate stats across all users
                users = self._storage.facts_per_user()
                per_user = []
                for u in users or []:
                    uid = u.get("user_id", "unknown")
                    count = u.get("facts", 0)
                    per_user.append({"user_id": uid, "facts": count})

                total = self._storage.count()

                return {
                    "total_facts": total,
                    "users": per_user,
                    "write_metrics": self._write_metrics(),
                    "write_origins": self.write_origins().get("origins", []),
                    "embedder": self._embedder_stamp_text(),
                    "stale_embedder": self._embedder_stale,
                    "entity_extraction": {
                        "enabled": bool(self._entity_extractor and self._entity_extractor.available),
                        "languages": getattr(self._entity_extractor, "_languages", None),
                    },
                }
        except Exception as e:
            logger.debug("limbic: stats query failed: %s", e)
            return {"error": str(e)}

    # ── Hook handlers ──────────────────────────────────────────────

    def on_pre_llm_call(self, event, **kwargs):
        """Prefetch — inject context before LLM call."""
        session_id = kwargs.get("session_id", "")
        user_message = ""

        # Extract user message from event
        if hasattr(event, "messages") and event.messages:
            for msg in reversed(event.messages):
                if msg.get("role") == "user":
                    user_message = msg.get("content", "")
                    break
        elif isinstance(event, dict):
            messages = event.get("messages", [])
            for msg in reversed(messages):
                if msg.get("role") == "user":
                    user_message = msg.get("content", "")
                    break

        if not user_message:
            return

        context = self.prefetch(user_message, session_id=session_id)
        if context:
            # Inject into system prompt or context
            if hasattr(event, "system_prompt"):
                event.system_prompt = (event.system_prompt or "") + "\n\n" + context
            elif isinstance(event, dict) and "system_prompt" in event:
                event["system_prompt"] = (event.get("system_prompt") or "") + "\n\n" + context

    def on_post_tool_call(self, event, **kwargs):
        """Track tool calls for trust signals."""
        pass  # Trust signals evaluated on next turn's prefetch

    def on_session_start(self, event, **kwargs):
        """Session start — already handled by initialize()."""
        pass

    def on_session_end(self, messages: list | None = None) -> None:
        """Session end — cleanup. No-op for Limbic."""
        pass

    def on_pre_compress(self, messages: list[dict[str, Any]]) -> str:
        """Extract salient facts before context compression discards them.

        Scans messages about to be compressed for content worth remembering.
        Auto-stores facts via remember() so they survive the compression.
        Returns empty string — does not contribute to compression summary.
        """
        if not self._initialised or not messages:
            return ""

        uid = self._get_user_id("")
        if not uid or uid == "general":
            return ""

        # Extract user and assistant utterances from messages about to be compressed.
        # Candidates stay (role, text) pairs so admission filters run before the
        # [:3] slice — a skipped candidate never consumes a slot (W1).
        candidates: list[tuple[str, str]] = []
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if not isinstance(content, str) or not content or len(content) < 20:
                continue
            if role == "user":
                stripped = content.strip()
                # Skip commands, URLs, one-word responses
                if stripped.startswith(("/", "http", "!")) or len(stripped.split()) < 3:
                    continue
                # Admission filters (W1): host scaffold, oversize turns (skip,
                # never truncate), and bare questions/requests or unmarked chat.
                if stripped.startswith(("[", "# ", "Continue from the compressed")):
                    self._bump_metric("write_rejected_scaffold")
                    continue
                if len(stripped) > 300:
                    self._bump_metric("write_rejected_length")
                    continue
                if (not self._has_durable_marker(stripped)
                        or not self._is_third_person_statement(stripped)):
                    self._bump_metric("write_rejected_non_memory")
                    continue
                candidates.append(("user", stripped))
            elif role == "assistant" and msg.get("tool_calls"):
                # Assistant tool results may contain valuable findings
                for tc in msg["tool_calls"]:
                    result = tc.get("result", "")
                    if result and len(result) > 50:
                        candidates.append(("assistant", result[:500]))  # cap length

        for role, item in candidates[:3]:  # limit auto-extraction to 3 per compression
            # Skip if too similar to existing facts (light dedup)
            try:
                existing = self._storage.search(
                    embedding=self._embedder.embed(item),
                    filters={"user_id": uid},
                    limit=1,
                )
                if existing and existing[0].get("score", 0) > 0.80:
                    self._bump_metric("write_dedup")
                    continue  # near-duplicate, skip
            except Exception:
                pass
            self.remember(item, user_id=uid, origin="compaction")

        return ""

    def on_memory_write(
        self,
        action: str,
        target: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Mirror built-in memory writes to Limbic.

        Safety net: if anything bypasses the disabled flag and writes to
        built-in memory, we capture it in Limbic too.
        """
        if not self._initialised or not content:
            return

        uid = self._get_user_id("")
        if not uid:
            uid = metadata.get("user_id", "general") if metadata else "general"

        if action in ("add", "replace"):
            self.remember(content, user_id=uid, origin="mirror")
        elif action == "remove":
            # Best-effort delete — was a no-op before 2026-08-29, which is how
            # failed cleanups degraded into "Correction: ..." garbage facts.
            if self._storage:
                deleted = self._storage.delete_fact_by_content(content, uid)
                if deleted:
                    logger.info("limbic: memory-write mirror removed one fact for user=%s", uid)

    # ── Tool dispatch ──────────────────────────────────────────────

    def handle_tool_call(self, tool_name: str, args: dict, **kwargs) -> str:
        """Called when the agent invokes remember, recall, or forget."""
        from .tools import handle_tool_call as dispatch
        session_id = kwargs.get("session_id", "")
        return dispatch(self, tool_name, args, session_id=session_id)

    def get_tool_schemas(self) -> list[dict]:
        """Return tool schemas for the agent."""
        from .tools import REMEMBER_SCHEMA, RECALL_SCHEMA, FORGET_SCHEMA
        return [REMEMBER_SCHEMA, RECALL_SCHEMA, FORGET_SCHEMA]

    def sync_turn(self, user_content: str, assistant_content: str, *,
                  session_id: str = "", messages: list | None = None) -> None:
        """Called after each turn. Trust signals are evaluated on the NEXT
        turn's prefetch; query_mode=user+tail records a bounded turn ring."""
        if self._config.get("query_mode", "user") != "user+tail":
            return
        u = str(user_content or "")[:_QUERY_TAIL_TEXT_CHARS]
        a = str(assistant_content or "")[:_QUERY_TAIL_TEXT_CHARS]
        if not (u or a):
            return
        with self._session_lock:
            if session_id not in self._query_tails and len(self._query_tails) >= self._MAX_SESSIONS:
                self._query_tails.pop(next(iter(self._query_tails)))
            ring = self._query_tails.setdefault(session_id, [])
            ring.append((u, a))
            if len(ring) > _QUERY_TAIL_TURNS:
                del ring[:-_QUERY_TAIL_TURNS]

    def system_prompt_block(self) -> str:
        """Static provider info for system prompt.

        This block replaces the built-in MEMORY_GUIDANCE (which references the
        disabled ``memory`` tool).  It mirrors the same guidance content but
        points the agent at Limbic's ``remember``/``recall``/``forget`` tools instead.

        Note: the built-in MEMORY_GUIDANCE is still injected by core
        (``system_prompt.py`` line 228) because ``memory_enabled: false`` does
        not suppress the ``memory`` tool from ``agent.valid_tool_names``.  Both
        blocks appear in the system prompt — this one in volatile_parts (later)
        and the built-in in stable_parts (earlier).  By matching the built-in
        guidance content here and explicitly naming ``remember()``, the agent
        is steered toward the correct tool.  A future upstream fix should skip
        MEMORY_GUIDANCE when a memory provider is registered.
        """
        return (
            "You have persistent memory via Limbic (SQLite-backed). "
            "Save durable facts using the `remember(content)` tool. "
            "Search prior context using the `recall(query)` tool. "
            "Remove a specific memory ONLY when the user explicitly asks — use the "
            "`forget` tool (query lists candidates; the user picks; fact_id deletes). "
            "Never delete on your own initiative.\n"
            "Memory is injected into every turn, so keep it compact and focused on facts that "
            "will still matter later.\n"
            "Prioritize what reduces future user steering — the most valuable memory is one "
            "that prevents the user from having to correct or remind you again. "
            "User preferences and recurring corrections matter more than procedural task details.\n"
            "Do NOT save task progress, session outcomes, completed-work logs, or temporary TODO "
            "state to memory; use session_search to recall those from past transcripts. "
            "Specifically: do not record PR numbers, issue numbers, commit SHAs, 'fixed bug X', "
            "'submitted PR Y', 'Phase N done', file counts, or any artifact that will be stale "
            "in 7 days. If a fact will be stale in a week, it does not belong in memory. "
            "If you've discovered a new way to do something, solved a problem that could be "
            "necessary later, save it as a skill with the skill tool.\n"
            "Write memories as declarative facts, not instructions to yourself. "
            "'User prefers concise responses' ✓ — 'Always respond concisely' ✗. "
            "'Project uses pytest with xdist' ✓ — 'Run tests with pytest -n 4' ✗. "
            "Imperative phrasing gets re-read as a directive in later sessions and can "
            "cause repeated work or override the user's current request. Procedures and "
            "workflows belong in skills, not memory."
        )

    def get_config_schema(self) -> list[dict[str, Any]]:
        """Return config fields for `hermes memory setup`.

        HONEST CONTRACT: storage/embedding are fixed by design (sqlite,
        bundled Arctic Embed 2.0 L at 1024 dims) — not advertised as options.
        Schema matches the README config block plus deployer knobs
        (known_users/known_entities/entity_junk_words).
        """
        return [
            {
                "key": "facts_per_turn",
                "description": "Max memories surfaced per turn (ceiling, not target).",
                "default": 20,
            },
            {
                "key": "languages",
                "description": "Language models for entity extraction (comma-separated, e.g. en,fr).",
                "default": "en",
            },
            {
                "key": "known_users",
                "description": "Canonical user names this deployment recognises (comma-separated). Deployments configure; plugin default is empty.",
                "default": "",
            },
            {
                "key": "known_entities",
                "description": "Extra entity patterns as 'LABEL:pattern' strings, comma-separated (e.g. 'PERSON:Grace,ORG:Acme Corp'). Deployments configure; plugin default is empty.",
                "default": "",
            },
            {
                "key": "entity_junk_words",
                "description": "Extra junk words the entity filter should reject (comma-separated, e.g. 'wombat,project-slug'). EXTENDS the defaults (numbers/units/function words/number-words); defaults are never removable.",
                "default": "",
            },
        ]

    def save_config(self, values: dict[str, Any], hermes_home: str) -> None:
        """Write non-secret config to $HERMES_HOME/limbic.yaml."""
        import yaml as _yaml

        config_path = os.path.join(hermes_home, "limbic.yaml")
        config: dict[str, Any] = {}

        # Map flat keys back to nested structure
        if "db_path" in values:
            config["db_path"] = values["db_path"]
        if any(k in values for k in ("embedding_provider", "embedding_model", "embedding_dims")):
            config["embedding"] = {}
            if "embedding_provider" in values:
                config["embedding"]["provider"] = values["embedding_provider"]
            if "embedding_model" in values:
                config["embedding"]["model"] = values["embedding_model"]
            if "embedding_dims" in values:
                config["embedding"]["dims"] = values["embedding_dims"]
        if "facts_per_turn" in values:
            config["facts_per_turn"] = values["facts_per_turn"]
        elif "context_budget" in values:  # legacy flat key
            config["facts_per_turn"] = values["context_budget"]
        if "known_users" in values:
            config["known_users"] = [u.strip() for u in str(values["known_users"]).split(",") if u.strip()]
        if "known_entities" in values:
            config["known_entities"] = [e.strip() for e in str(values["known_entities"]).split(",") if e.strip()]
        if "entity_junk_words" in values:
            config["entity_junk_words"] = [w.strip() for w in str(values["entity_junk_words"]).split(",") if w.strip()]
        if "languages" in values:
            langs = [l.strip() for l in str(values["languages"]).split(",") if l.strip()]
            config["languages"] = langs
        elif "nlp_languages" in values:  # legacy flat key
            langs = [l.strip() for l in str(values["nlp_languages"]).split(",") if l.strip()]
            config["languages"] = langs

        # Merge with existing config so we don't clobber untouched fields
        if os.path.exists(config_path):
            try:
                with open(config_path) as f:
                    existing = _yaml.safe_load(f) or {}
                if existing:
                    # Deep-merge: nested dicts get merged, top-level keys overwritten
                    def _deep_merge(base: dict, overlay: dict) -> dict:
                        for k, v in overlay.items():
                            if k in base and isinstance(base[k], dict) and isinstance(v, dict):
                                base[k] = _deep_merge(base[k], v)
                            else:
                                base[k] = v
                        return base
                    config = _deep_merge(existing, config)
            except Exception:
                pass

        with open(config_path, "w") as f:
            _yaml.dump(config, f, default_flow_style=False, sort_keys=False)

        logger.info("limbic: saved config to %s", config_path)

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        """Queue background recall. No-op — Limbic does synchronous prefetch."""
        pass

    def backup_paths(self) -> list[str]:
        """Paths to include in hermes backup. Delegates to the storage layer, which
        snapshots via VACUUM INTO (the live .db + WAL sidecars must never be copied
        file-by-file while running — torn backups)."""
        if self._storage and hasattr(self._storage, 'backup_paths'):
            try:
                return list(self._storage.backup_paths())
            except Exception as e:
                logger.warning("limbic: backup snapshot failed: %s", e)
                return []
        return []

    # ── Helpers ────────────────────────────────────────────────────

    def _get_user_id(self, session_id: str) -> str | None:
        # 2026-09-04 user-scoping audit: the gateway sets a per-message contextvar
        # holding the CURRENT turn's speaking user. Cached agents and shared chats
        # made the instance map + _current_user_id stale (user B's recall resolving
        # to user A). The contextvar is authoritative when present; the map is the
        # fallback for non-gateway contexts (CLI, cron, tests).
        try:
            from gateway.session_context import get_session_env
            raw = get_session_env("HERMES_SESSION_USER_ID", "").strip()
            platform = get_session_env("HERMES_SESSION_PLATFORM", "").strip()
        except Exception:
            raw = ""
            platform = ""
        if raw:
            # Platform is bound per-message by the gateway; passing it keeps
            # resolution exact instead of relying on the bare-value fallback.
            canonical, _, _, _ = self._resolve_identity(raw, {"platform": platform})
            if canonical:
                with self._session_lock:
                    self._current_user_id = canonical
                return canonical
        with self._session_lock:
            # Try session_id first, then fallback to current_user_id
            # (prefetch may pass session_id="" — use the last initialised user)
            uid = self._session_user_id.get(session_id)
            if uid:
                return uid
            return getattr(self, "_current_user_id", "general")

    def _detect_subject_user(self, content: str, speaker_id: str) -> str | None:
        """Detect if a fact is ABOUT another user, not about the speaker.
        
        Guardian case: "Bob is interested in Harry Potter" 
        → speaker is grace, but fact is about bob → store under bob.
        
        Heuristic: if the content starts with or prominently mentions 
        another known user's name as the subject, attribute to them.
        """
        if not content or speaker_id == "general":
            return None
        
        # Load known users — manifest first, storage scan as fallback
        known_users = self._get_known_users()
        if not known_users:
            return None
        
        content_lower = content.lower().strip()
        
        # 2026-09-04 user-scoping audit: only a GUARDIAN may write facts into
        # another user's scope. Without this, any speaker re-attributes by
        # naming a subject ("Grace is..." pollutes grace's store).
        speaker_guardian_of: list[str] = []
        manifest = getattr(self, "_manifest", None)
        if manifest is not None:
            ident = manifest.resolve_by_canonical(speaker_id)
            if ident:
                speaker_guardian_of = ident.guardian_of
        # else: no manifest → single-user mode, no guardian re-attribution
        
        # Check if content starts with another user's name as subject
        # "Bob is interested in..." → subject is Bob
        # "Carol prefers..." → subject is Carol
        for user_name in known_users:
            if user_name == speaker_id:
                continue
            # Guardian gate: skip subjects the speaker cannot access
            if user_name.lower() not in speaker_guardian_of:
                continue
            
            # Check patterns: "<Name> is/has/likes/prefers/follows/exhibits/struggles/requires..."
            # or "Bob's <something>"
            name_lower = user_name.lower()
            patterns = [
                f"{name_lower} is ",
                f"{name_lower}'s ",
                f"{name_lower} has ",
                f"{name_lower} likes ",
                f"{name_lower} prefers ",
                f"{name_lower} follows ",
                f"{name_lower} exhibits ",
                f"{name_lower} struggles ",
                f"{name_lower} requires ",
                f"{name_lower} needs ",
                f"{name_lower} was born",
                f"{name_lower} identified as",
            ]
            
            for pattern in patterns:
                if content_lower.startswith(pattern):
                    return user_name
        
        return None

    def _get_known_users(self) -> list[str]:
        """Get list of known canonical user names — manifest or storage scan."""
        # Manifest first (users.yaml — Limbic's own config)
        manifest = getattr(self, "_manifest", None)
        if manifest is not None:
            return manifest.canonical_names
        
        # Fallback: scan storage for existing user_ids
        try:
            if self._storage:
                rows = self._storage.list_user_ids()
                if rows:
                    return [u.lower() for u in rows]
        except Exception:
            pass
        
        return []

    def _resolve_identity(self, platform_user_id: str, kwargs: dict) -> tuple:
        """Resolve user identity from the host identity system.

        Resolution order:
          1. built-in user manifest (users.yaml — Limbic multi-user mode)
          2. Matrix homeserver-suffix heuristic (raw ID fallback)
          3. raw platform_user_id as-is

        Returns: (canonical_user_id, guardian_of, display_name, scope)
        """
        if not platform_user_id or platform_user_id == "general":
            return "general", [], "general", "adult"

        # 1. Built-in manifest (users.yaml) — Limbic is the identity source
        manifest = getattr(self, "_manifest", None)
        if manifest is not None:
            platform = kwargs.get("platform", "")
            ident = manifest.resolve(platform_user_id, platform)
            if ident:
                return ident.canonical, ident.guardian_of, ident.display_name, ident.scope
            # Known manifest, unknown person — fall through with a warning
            logger.warning(
                "limbic: user %s not in users.yaml (%d known users) — "
                "attributing to raw ID", platform_user_id, manifest.user_count)

        # 2. Single-user-mode guard: second distinct ID without a manifest
        seen = getattr(self, "_seen_user_ids", None)
        if seen is not None:
            seen.add(platform_user_id)
            if len(seen) > 1:
                logger.warning(
                    "limbic: MULTIPLE user IDs seen (%d) with no users.yaml — "
                    "single-user mode is misconfigured; scopes and guardian "
                    "semantics inactive; define users.yaml for multi-user mode",
                    len(seen))

        # 3. Matrix identity fallback — full lowercased MXID as the bucket.
        # Never strip the homeserver or trailing digits: @grace:hs1 and @grace42:evil.org
        # are DIFFERENT people and must not share a memory store.
        if platform_user_id.startswith("@") and ":" in platform_user_id:
            mxid = platform_user_id.lower()
            local_part = mxid.split(":")[0].lstrip("@")
            display = local_part  # display hint from the local part only (cosmetic)
            return mxid, [], display.capitalize(), "adult"

        # Last resort — use as-is
        return platform_user_id.lower(), [], platform_user_id, "adult"

    def shutdown(self) -> None:
        if self._storage:
            self._storage.close()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()