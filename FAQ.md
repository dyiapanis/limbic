# Limbic FAQ

Answers to common follow-up questions after installing Limbic. For install steps see [README Quick Start](README.md#quick-start); for technical detail see [SPEC.md](SPEC.md).

---

## What problem does it solve?

LLM agents forget. Limbic gives an agent local, self-organising long-term memory: facts are embedded, scored for trust/relevance, and re-surfaced automatically in later sessions. No cloud, no API keys, no external vector DB — SQLite + two bundled ONNX models.

## How does it solve it?

The agent gets three tools (`remember`/`recall`/`forget`). Writes pass through a trust engine (corrections demote stale claims), write-time NLI contradiction detection, and entity linking. Reads run a hybrid recall engine — vector KNN, keyword (FTS5), and entity-graph traversal. See SPEC.md §Hippocampus/§Thalamus for mechanics.

## Does it allow for "dreaming"?

No offline dream phase. NLI runs at write time (inside `remember()`); every turn applies decay, atrophy sweeps and re-checks. Content is never modified after storage — nothing is rewritten while you sleep. The closest analogue is metabolism between conversations: time-based change with no agent present. See SPEC.md §Reconsolidation.

## How does it play with other memory modules?

Hermes loads ONE memory provider at a time (`memory.provider`). Limbic replaces the default store; it doesn't co-exist with another provider in the same profile.

## Hardware requirements?

Runs on a minimalist 2-core, non-GPU server: embedding is int8 ONNX on CPU, NLI gate only spins at write time, storage is embedded SQLite. One directory (~1 GB, mostly models, fetched lazily when first needed) + one SQLite DB. CPU-only inference (int8 ONNX) — no GPU required. See SPEC.md §Performance budget / §Scale projections for measured numbers.

## What are the dependencies for?

- **onnxruntime** — local model inference (embedder + NLI)
- **tokenizers/sentencepiece** — tokenizer runtime
- **numpy** — vector math
- **sqlite3** — storage (stdlib)
- **spacy** — entity extraction. The English pipeline ships with the plugin (vendored, no download); other languages install via `hermes limbic languages --set <langs>`.

No network calls after the one-time model download; models are sha-pinned.

## Are embeddings/NLI available via OpenRouter?

No — both models run locally as bundled ONNX (offline, no API). No remote option by design.

## Messaging group (Matrix, Telegram, Discord etc) with topics — how to keep memories separate?

Memory is per Hermes profile. For 2 or more people sharing one group:

- **One profile + a `users:` block in `limbic.yaml`** — Limbic recognises the user and scopes memories (e.g. "Grace likes tacos"). Soft separation: family-doctor model — knows all members, doesn't volunteer others' info normally.
- **Separate profiles** — dedicated agent per user, hard isolation, each agent has its own DB. Use if no leakage is acceptable.

Only bots *mentioned* in a topic saving memories are controlled by wake-words/platform filtering in Hermes, not limbic-side — Limbic stores what the profile's agent is given.

## Why didn't you remember X?

When nothing clears the confidence floor, recall stays silent on purpose — a
plausible-but-wrong near-miss is worse than no answer. The abstention carries the
numbers: the floor in force, which retrieval lane got closest, and a short
excerpt of the near-miss (truncated at 120 chars) — so you can see what almost fired. The floor's
calibration record is published in `eval/calibration.json`, and the abstention
rate is visible in `stats()` so drift is observable.

## Can I delete a specific memory?

Yes — ask the agent ("forget the fact about …"). It lists matching memories with short
excerpts, you pick one, and it's deleted (user-scoped — only your own). A tombstone receipt
with a SHA-256 hash of the removed content is kept (`limbic.db.deletions.jsonl`); the
content itself is never retained after deletion, so removing a secret isn't undone by its
own audit trail. Bulk removal ("right to be forgotten") stays an operator CLI function, and
guardians can't delete a guarded user's memories — only your own can be removed.

## Where do files go?

- Plugin code: `~/.hermes/plugins/limbic/`
- DB: `~/.hermes/profiles/<name>/limbic.db`
- Models cache: `~/.cache/huggingface/` + `~/.cache/limbic/` (or profile cache)
- Config: `~/.hermes/profiles/<name>/config.yaml` + `limbic.yaml`

No `pip install` outside Hermes — plugin manager creates its own venv and installs `pip_dependencies` there. `hermes limbic setup` downloads models with progress; no manual venv.

## What happens during `hermes update`?

Plugin code updates via `hermes plugin update`; DB is untouched. If a new version changes the embedder, `stats` shows `stale_embedder: true` — run `hermes limbic reindex` once.

## How is it backed up?

DB is a single SQLite file. `hermes backup` includes `~/.hermes/profiles/<name>/limbic.db` and `limbic.yaml`. Restore by copying back; no scripts needed. Model cache is re-downloadable.
