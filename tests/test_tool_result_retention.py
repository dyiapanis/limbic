"""Tool-result retention in on_pre_compress (sprint: compaction backstop).

Hermes delivers tool output as role="tool" messages; the old extraction
read tool_calls[].result — a field Hermes never populates — so tool findings
were silently dropped from what survives a compression pass. This file pins
the working path and the dead branch stays dead.

Run:
    cd <repo-checkout> && python -m pytest tests/test_tool_result_retention.py -v
"""
import hashlib
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from limbic.provider import LimbicMemoryProvider  # noqa: E402
from limbic.store_sqlite import SQLiteStorage  # noqa: E402
from limbic.trust import TrustEngine  # noqa: E402
from limbic.identity import UserManifest  # noqa: E402

DIMS = 8


class FakeEmbedder:
    """Deterministic hash-seeded vectors: identical strings collide exactly
    (dedup gate sees cos=1.0), distinct strings land near-orthogonal so the
    similarity gate only fires on real duplicates under this fixture."""

    def __init__(self, dims=DIMS):
        self.dims = dims

    def embed(self, content, is_query=False):
        h = hashlib.md5((content or "").encode()).digest()
        v = [((b % 5) - 2.0) for b in h[:self.dims]]
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]


class FakeNLI:
    def classify(self, old, new):
        return "neutral", 0.0


MANIFEST_USERS = {
    "grace": {"display_name": "Grace", "scope": "adult",
              "platform_ids": {}, "guardians": []},
}


def _provider(tmp_path):
    p = LimbicMemoryProvider()
    p._load_config(str(tmp_path))
    p._embedder = FakeEmbedder()
    p._nli = FakeNLI()
    p._entity_extractor = None
    p._trust = TrustEngine(str(tmp_path / "limbic_params.json"))
    p._storage = SQLiteStorage(str(tmp_path / "limbic.db"), dims=DIMS)
    p._manifest = UserManifest("users.yaml (test fixture)", MANIFEST_USERS)
    p._current_user_id = "grace"
    p._initialised = True
    return p


@pytest.fixture()
def provider(tmp_path):
    p = _provider(tmp_path)
    yield p
    p._storage.close()


TOOL_RESULT = ("SimpleX markdown support renders tables client-side since the "
               "1.12 release, including pipe-aligned column widths")


def test_tool_result_message_is_retained(provider):
    """A role=tool message is extracted and stored by on_pre_compress."""
    before = provider._storage.count("grace")
    provider.on_pre_compress([
        {"role": "user", "content": "check how simplex tables render please"},
        {"role": "assistant", "tool_calls": [
            {"id": "call_1", "function": {"name": "grep", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": TOOL_RESULT},
    ])
    after = provider._storage.count("grace")
    assert after == before + 1, (before, after)


def test_tool_calls_envelope_stores_nothing(provider):
    """The old dead path: tool_calls[] with no result field extracts nothing
    (tool_calls[].result is never populated by Hermes)."""
    before = provider._storage.count("grace")
    provider.on_pre_compress([
        {"role": "assistant", "tool_calls": [
            {"id": "call_1", "function": {"name": "grep", "arguments": "{}"},
             "result": TOOL_RESULT}  # even a bogus field must not drive storage now
        ]},
    ])
    assert provider._storage.count("grace") == before


def test_tool_result_dedup_keeps_single_copy(provider):
    """The same tool result reaching compaction twice stores one fact."""
    provider.on_pre_compress([{"role": "tool", "content": TOOL_RESULT}])
    after_first = provider._storage.count("grace")
    provider.on_pre_compress([{"role": "tool", "content": TOOL_RESULT}])
    assert provider._storage.count("grace") == after_first


def test_at_most_three_tool_results_per_pass(provider):
    """The 3-per-pass cap still governs the corrected path."""
    msgs = [{"role": "tool", "content": c} for c in [
        "Redis cache warm-up added 240ms tail latency under sustained load",
        "Kafka consumer lag stabilised at 3.2k msgs after the rebalance landed",
        "Nginx worker saturation began at roughly 450 rps on the staging box",
        "SQLite WAL grew unbounded when checkpoints were starved by writers",
        "The nightly cron drifted 11 minutes late after the last host reboot",
    ]]
    before = provider._storage.count("grace")
    provider.on_pre_compress(msgs)
    assert provider._storage.count("grace") == before + 3
