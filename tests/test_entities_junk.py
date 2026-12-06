"""Entity junk filter — junk classes never leave extraction.

Fixtures of record are the junk types a live store was collecting: "One"
(number-word), "10" (pure number), "then" (function word), plus single-char
tokens and the number/quantity NE labels. Extraction-side the filter runs in
EntityExtractor.extract; config junk words only EXTEND the defaults. The
`entities --gc` sweep mirrors these classes over already-stored rows
(see test_entities_gc.py).
"""
import pytest

from limbic.entities import DEFAULT_JUNK_WORDS, EntityExtractor, is_junk_entity, junk_matcher


def test_fixture_one_is_junk():
    assert is_junk_entity("One", "CARDINAL")
    # the word-list class holds regardless of what the NE labeler said
    assert is_junk_entity("One", "PERSON")


def test_fixture_10_is_junk():
    assert is_junk_entity("10", "CARDINAL")
    # digit-no-letter class is label-agnostic (taggers split on "10")
    assert is_junk_entity("10", "DATE")


def test_fixture_then_is_junk():
    assert is_junk_entity("then", "UNKNOWN")
    assert is_junk_entity("then", "PERSON")


def test_single_char_is_junk():
    assert is_junk_entity("a", "PERSON")
    assert is_junk_entity("I", "PERSON")


def test_pure_number_price_percent_tokens_are_junk():
    for token in ("3.5", "1,000", "$40", "50%", "16:00", "22/11/2026", "100-200", "+61 7"):
        assert is_junk_entity(token, "PERSON"), token


def test_number_and_quantity_labels_are_junk():
    for label in ("CARDINAL", "ORDINAL", "MONEY", "PERCENT", "QUANTITY"):
        assert is_junk_entity("three hours", label), label


def test_durable_names_and_dates_survive():
    assert not is_junk_entity("Grace", "PERSON")
    assert not is_junk_entity("Harry Potter", "WORK_OF_ART")
    assert not is_junk_entity("Brisbane", "GPE")
    assert not is_junk_entity("November 2026", "DATE")  # durable marker escapes
    assert not is_junk_entity("wombats", "PERSON")


def test_config_words_extend_never_replace_defaults():
    matcher = junk_matcher(["Wombat", "  ", None])
    assert matcher("Wombat", "PERSON")
    assert matcher("wombat", "")
    # a config word list never lifts the default classes
    assert matcher("10", "PERSON") and matcher("then", "")


def test_function_word_and_number_word_fixtures_live_in_default_list():
    # "then" has no NE label of its own and "One" may be tagged anything —
    # the default word list is what makes both classes unconditional.
    assert "then" in DEFAULT_JUNK_WORDS
    assert "one" in DEFAULT_JUNK_WORDS


def test_extraction_never_returns_junk_even_when_labeled():
    # The EntityRuler forces the junk tokens through as PERSON — no dependence
    # on how the statistical tagger happens to treat number-words. The filter
    # must stop them anyway.
    pytest.importorskip("spacy")
    extractor = EntityExtractor(
        languages=["en"],
        known_patterns=[
            {"label": "PERSON", "pattern": [{"LOWER": "one"}]},
            {"label": "PERSON", "pattern": [{"TEXT": "10"}]},
            {"label": "PERSON", "pattern": [{"LOWER": "then"}]},
        ],
    )
    assert extractor.available
    junk = {"One", "10", "then"}
    ents = extractor.extract("One waited 10 minutes then called Grace.")
    names = {e["name"] for e in ents}
    assert not (junk & names), names  # fixture junk never leaves extraction
    assert "Grace" in names  # real entities still come through
    assert not junk & {e["name"] for e in extractor.extract("We met 10 of them, then one more.")}


def test_technical_token_classes_are_junk():
    # Audit 2026-12 F5 fixtures (live-store rows): slash lists, path-like
    # strings, env-var names, bare handles, snake identifiers, 6+ digit
    # runs, hex/long tokens, dangling fragments, quote-leading tokens.
    for token in ("Hugo/Jekyll/MkDocs", "bws_cache.json", "~/.password-store/.",
                  "MATRIX_ACCESS_TOKEN", "@Demetri", "session_id",
                  "x86_64", "video_20261010_155425.mp4",
                  "Metadata Read-Only / Content Read-Only", "non-",
                  "MacBook Pro:", "2a28eed9edb1f3bb59c0b3990f1c60b0",
                  '"Hey'):
        assert is_junk_entity(token, "PERSON"), token


def test_mxid_never_junk():
    # Review R3: `@user:server` MXIDs are identity coordinates (identity.py
    # fallback rules) — the @/underscore classes must never eat them, and
    # the discriminator is stated in the code: handle = `@name` without
    # `:server`.
    for mxid in ("@grace:hs.org", "@alice:example.com", "@u:s.co"):
        assert not is_junk_entity(mxid, "PERSON"), mxid
        assert not is_junk_entity(mxid, ""), mxid
    assert is_junk_entity("@grace", "PERSON")      # bare handle (no :server)
    assert is_junk_entity("@grace:", "PERSON")


def test_dotted_names_and_versions_survive():
    # Precision floors the dotted-suffix class: mid-name dots and hyphens
    # are legitimate in names and version strings.
    for name in ("St. Vincent", "U.S. Army", "gpt-live-1.1"):
        assert not is_junk_entity(name, "PERSON"), name


def test_mislabeled_date_entities_junk_unless_real_date():
    # Audit: 162/166 stored DATE rows were not dates. The validator keeps
    # real parses and rejects tagger noise. (Shape classes stay untouched:
    # e.g. "1080p" as PERSON is legitimate shape and only dies on the
    # DATE-typed validator.)
    for token in ("+ 12.7s", "/week", "1080p", "01:30 daily", "Tuesday",
                  "8 years old", "7-day", "macos-14 + macos-15"):
        assert is_junk_entity(token, "DATE"), token
    for name in ("October 19 2026", "12 March 2026", "Nov 2026",
                 "June 2026", "May 16, 2026"):
        assert not is_junk_entity(name, "DATE"), name
