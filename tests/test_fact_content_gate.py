"""Fact-content gate (R3, audit F4): verbatim board/document artifacts are
refused at remember(); organic heading-led and durable memories survive.

Reject fixtures are synthetic board-doc shapes of the audited classes:
board-card text pasted as a fact (≥2 board-notice key lines), document
bodies (markdown headings at/above the split threshold with no durable
marker), and "[kanban] Task" dispatcher notices (host-frame class).
Survive fixtures pin the R3 gate-review escape: heading-led durable
memories — "# TODO: renew passport", "# Renew passport in June 2026" —
must never be eaten by the heading/document legs (durable-marker escape,
fragment-gate doctrine), and single key-line prose is not board text.

Run:
    cd <repo-checkout> && python -m pytest tests/test_fact_content_gate.py -v
"""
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

# Verbatim board text — two board-notice key lines (our wrapper vocabulary).
BOARD_DUMP = (
    "# Board card: sync rollout\n\n"
    "Assignee: workspace\nStatus: running\n\n"
    "Body: the second phase begins after the proxy restart and the smoke "
    "check turns green; handover notes follow the usual template and the "
    "release checklist stays the source of truth across the whole queue."
)
# Dispatcher notice — host-frame literal, unchanged class.
DISPATCHER_NOTICE = (
    "[kanban] Task t_deadbeef completed.\nTitle: sync rollout\n"
    "Assignee: workspace\nOutcome: green"
)
# Markdown document dump, heading-led, above the split threshold, no
# durable marker (no dates, principals, or request intents).
DOC_DUMP = (
    "# Pantry standards and the weekly rotation of stores\n\n"
    "The kitchen keeps a strict cooking style: warm spices, toasted grains "
    "and slow broths that settle overnight before any tasting. Weekly "
    "menus rotate between slow braises and quick pan work so the pantry "
    "never empties on the same day twice. Nobody writes recipes with "
    "quantities; the crew memorises them by season and adjusts on the fly "
    "when markets deliver something different than expected. Cleanliness "
    "drives the schedule: pans soak while the first round of chopping "
    "happens, boards dry upright, and every towel goes to the boil wash "
    "at close. Regulars know the seating ritual and respect the counter "
    "rule without ceremony. Stock rotation matters as much as technique: "
    "the older flour gets baked that same evening, the cold drawer "
    "empties on a set rhythm, and anything opened more than once gets a "
    "label before the next service begins."
)
# Multi-heading document body (not heading-led) — the ≥2-heading leg.
DOC_MULTI_HEADING = (
    "## Setup\n\n"
    "Setup begins with a clean bench: the cutting board washed, the knife "
    "honed, and the bowls aligned from small to large before anything "
    "touches the heat. The pantry is checked before the oven warms, since "
    "a missing staple found late costs twice the time later on.\n\n"
    "## Cleanup\n\n"
    "Cleanup runs the reverse path: the stockpot comes off first so the "
    "residue lifts while warm, boards soak in cold water, the stove top "
    "gets degreased last, and the bins go out ahead of the first delivery "
    "van each morning so odours never build up in the yard by late week. "
    "The mop hangs open to dry and the drains run hot for a full minute "
    "before the lights go off, and the door stays propped open through "
    "the whole final sweep so the room breathes again."
)


class FakeEmbedder:
    def __init__(self, dims=DIMS):
        self.dims = dims

    def embed(self, content, is_query=False):
        v = [float((ord(c) % 13) + 1) for c in (content or "x")[:DIMS]]
        v += [1.0] * (self.dims - len(v))
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]


class FakeNLI:
    def classify(self, old, new):
        return "neutral", 0.0


MANIFEST_USERS = {
    "grace": {"display_name": "Grace", "scope": "adult",
              "platform_ids": {}, "guardians": []},
    "bob": {"display_name": "Bob", "scope": "adult",
            "platform_ids": {}, "guardians": []},
}


def _provider(tmp_path, with_manifest=True):
    p = LimbicMemoryProvider()
    p._load_config(str(tmp_path))
    p._embedder = FakeEmbedder()
    p._nli = FakeNLI()
    p._entity_extractor = None
    p._trust = TrustEngine(str(tmp_path / "limbic_params.json"))
    p._storage = SQLiteStorage(str(tmp_path / "limbic.db"), dims=DIMS)
    if with_manifest:
        p._manifest = UserManifest("users.yaml (test fixture)", MANIFEST_USERS)
    p._initialised = True
    return p


@pytest.fixture()
def provider(tmp_path):
    p = _provider(tmp_path, with_manifest=True)
    yield p
    p._storage.close()


def test_board_card_dump_rejected(provider):
    """Two board-notice key lines = verbatim board text, not a fact."""
    out = provider.remember(BOARD_DUMP, user_id="grace")
    assert out.get("status") == "rejected_not_memory", out
    assert "board-card" in out["reason"], out
    assert provider._storage.count("grace") == 0


def test_dispatcher_notice_is_host_frame(provider):
    out = provider.remember(DISPATCHER_NOTICE, user_id="grace")
    assert out.get("status") == "rejected_host_frame", out
    assert provider._storage.count("grace") == 0


@pytest.mark.parametrize("dump", [DOC_DUMP, DOC_MULTI_HEADING])
def test_document_dumps_rejected(provider, dump):
    out = provider.remember(dump, user_id="grace")
    assert out.get("status") == "rejected_not_memory", out
    assert "document dump" in out["reason"], out
    assert provider._storage.count("grace") == 0


def test_heading_led_durable_memory_survives(provider):
    """R3 gate-review escape: a heading-led durable memory stores."""
    out = provider.remember("# Renew passport in June 2026", user_id="grace")
    assert "fact_id" in out, out
    assert out["status"] == "stored", out


def _assert_not_refused(out):
    """Survive contract: the content gate never refuses; storage mechanics
    (split/dedup) are the fragment gate's business."""
    refused = {"rejected_not_memory", "rejected_host_frame",
               "rejected_ephemeral_date", "rejected_room_scoped"}
    assert out.get("status") not in refused, out


def test_long_heading_led_memory_with_marker_survives(provider):
    """Above the split threshold the durable-marker escape still holds."""
    body = ("# Paris trip 12/03/2026\n\n## What we did\n\n"
            + DOC_DUMP[80:] + "\n\n" + DOC_MULTI_HEADING[10:])
    assert len(body) >= 700
    out = provider.remember(body, user_id="grace")
    _assert_not_refused(out)


def test_single_key_line_prose_is_not_board_text(provider):
    """One key line alone never fires the board leg."""
    assert provider._non_memory_verdict(
        "Status: green across the whole queue this week") is None
    out = provider.remember("Status: green across the whole queue this week",
                            user_id="grace")
    assert "fact_id" in out, out


def test_heading_led_fixture_outside_content_gate(provider):
    """'# TODO: renew passport' is not R3 junk — the content gate returns
    no verdict for it (its admission is the pre-existing fragment gate's
    business, unchanged by this card)."""
    assert provider._non_memory_verdict("# TODO: renew passport") is None


def test_short_marker_free_heading_led_still_stores_when_no_manifest(tmp_path):
    """No manifest = no flat band, so the heading-led fixture stores —
    R3 never removed that path."""
    p = _provider(tmp_path, with_manifest=False)
    try:
        out = p.remember("# TODO: renew passport", user_id="default")
        assert "fact_id" in out, out
    finally:
        p._storage.close()


def test_long_organic_memory_without_headings_stores(provider):
    """No board scaffolding, no headings → not a dump, even over the
    split threshold."""
    prose = (DOC_DUMP[80:] + " The observatory kept its winter hours "
             "through the weekend and the volunteer roster filled by early "
             "close, while the night desk ran a single lantern until the "
             "last bus of the season.")
    assert len(prose) >= 700
    out = provider.remember(prose, user_id="grace")
    _assert_not_refused(out)


def test_verdict_helper_edges(provider):
    """Unit edges: empty, sub-threshold, marker-bearing, board text."""
    assert provider._non_memory_verdict("") is None
    assert provider._non_memory_verdict(BOARD_DUMP) is not None
    assert provider._non_memory_verdict(
        "# Renew passport in June 2026") is None  # durable marker
    assert provider._non_memory_verdict(
        "Assignee: workspace\nStatus: running") is not None
