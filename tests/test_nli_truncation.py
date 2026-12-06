"""Per-side NLI truncation — the newer fact keeps its share of the pair budget.

Model-free: the trim runs over synthetic pair encodings and the cache
behaviour through classify() with fake tokenizer/session objects. No ONNX
downloads, no tokenizers dependency.
"""
import numpy as np

from limbic.nli import MAX_SEQ_LENGTH, PER_SIDE_TOKENS, LimbicNLI, _trim_pair_sides


class _FakeEnc:
    def __init__(self, ids, attention_mask, sequence_ids):
        self.ids = ids
        self.attention_mask = attention_mask
        self.sequence_ids = sequence_ids


def _pair_encoding(p_tokens: int, h_tokens: int) -> _FakeEnc:
    """Template-shaped pair: <s> premise </s> </s> hypothesis </s>."""
    n = 1 + p_tokens + 2 + h_tokens + 1
    seq = [None] + [0] * p_tokens + [None, None] + [1] * h_tokens + [None]
    return _FakeEnc(list(range(n)), [1] * n, seq)


def _kept_sides(enc: _FakeEnc, out_ids: list[int]) -> tuple[int, int]:
    kept_p = sum(1 for i in out_ids if enc.sequence_ids[i] == 0)
    kept_h = sum(1 for i in out_ids if enc.sequence_ids[i] == 1)
    return kept_p, kept_h


def test_short_hypothesis_survives_long_premise():
    """200-token premise, 5-token hypothesis: the hypothesis span must
    survive tokenization — never 0 (the audit's starvation shape)."""
    enc = _pair_encoding(p_tokens=200, h_tokens=5)
    out_ids, out_mask = _trim_pair_sides(enc.ids, enc.attention_mask, enc.sequence_ids)
    kept_p, kept_h = _kept_sides(enc, out_ids)
    assert kept_h == 5
    assert kept_p == PER_SIDE_TOKENS
    assert len(out_ids) <= MAX_SEQ_LENGTH
    assert len(out_mask) == len(out_ids)


def test_long_hypothesis_gets_its_share():
    enc = _pair_encoding(p_tokens=5, h_tokens=300)
    out_ids, _ = _trim_pair_sides(enc.ids, enc.attention_mask, enc.sequence_ids)
    kept_p, kept_h = _kept_sides(enc, out_ids)
    assert kept_h == PER_SIDE_TOKENS
    assert kept_p == 5
    assert len(out_ids) <= MAX_SEQ_LENGTH


def test_sides_over_budget_stay_within_pair_cap():
    enc = _pair_encoding(p_tokens=500, h_tokens=500)
    out_ids, _ = _trim_pair_sides(enc.ids, enc.attention_mask, enc.sequence_ids)
    kept_p, kept_h = _kept_sides(enc, out_ids)
    assert (kept_p, kept_h) == (PER_SIDE_TOKENS, PER_SIDE_TOKENS)
    assert len(out_ids) == MAX_SEQ_LENGTH


def test_small_pair_passes_through_untouched():
    enc = _pair_encoding(p_tokens=50, h_tokens=30)
    out_ids, out_mask = _trim_pair_sides(enc.ids, enc.attention_mask, enc.sequence_ids)
    assert out_ids == enc.ids
    assert out_mask == enc.attention_mask


def test_specials_pass_through():
    enc = _pair_encoding(p_tokens=500, h_tokens=500)
    out_ids, _ = _trim_pair_sides(enc.ids, enc.attention_mask, enc.sequence_ids)
    specials = sum(1 for i in out_ids if enc.sequence_ids[i] is None)
    assert specials == 4


class _FakeTok:
    """Template-shaped fake tokenizer: sides sized by text length."""

    def encode(self, premise: str, hypothesis: str) -> _FakeEnc:
        return _pair_encoding(max(1, len(premise) // 8), max(1, len(hypothesis) // 8))


class _FakeSession:
    def run(self, _, feeds):
        # 3 logits — argmax lands on index 2
        assert feeds["input_ids"].shape[1] <= MAX_SEQ_LENGTH
        return [np.array([[0.1, 0.2, 5.0]])]


def _fake_nli() -> LimbicNLI:
    c = LimbicNLI(cache_dir="/nonexistent")
    c._session = _FakeSession()
    c._tokenizer = _FakeTok()
    c._label_map = {0: "entailment", 1: "neutral", 2: "contradiction"}
    return c


def test_verdict_survives_the_fit_and_cache_serves_the_same_label():
    """A pair that overflows the budget classifies from the trimmed input,
    and the in-cache repeat serves the identical verdict (cache keyed by
    pair text, independent of input shape)."""
    c = _fake_nli()
    premise = "old fact content " * 400
    hypothesis = "the day changed to Friday."
    fresh = c.classify(premise, hypothesis)
    assert fresh == "contradiction"
    assert c.cache_misses == 1
    assert c.classify(premise, hypothesis) == fresh  # cache hit
    assert c.cache_hits == 1


def test_cache_is_per_instance_not_poisoned():
    a, b = _fake_nli(), _fake_nli()
    a.classify("x", "y")
    assert b.cache_misses == 0 and b.cache_hits == 0
    assert b._cache == {}
