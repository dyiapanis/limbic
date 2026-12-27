![LIMBIC — Self-Organising Memory for AI Agents](assets/banner.png)

<h2 align="center">Limbic</h2>

<p align="center"><strong>Local, self-organising, adaptive memory for Hermes Agents.</strong></p>

<p align="center">
  <a href="https://github.com/dyiapanis/limbic/actions/workflows/tests.yml"><img src="https://github.com/dyiapanis/limbic/actions/workflows/tests.yml/badge.svg" alt="tests" valign="middle"></a>&nbsp;
  <a href="https://github.com/dyiapanis/limbic/blob/main/LICENSE"><img src="https://img.shields.io/github/license/dyiapanis/limbic" alt="license" valign="middle"></a>&nbsp;
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="python" valign="middle"></a>&nbsp;
  <a href="https://github.com/dyiapanis/limbic/actions/workflows/tests.yml"><img src="https://img.shields.io/badge/platform-linux%20%7C%20macOS%20%7C%20Windows-informational" alt="platforms" valign="middle"></a>&nbsp;
  <a href="https://hermes-agent.nousresearch.com/marketplace/limbic"><img src="https://img.shields.io/badge/hermes-plugin%20catalog-8A2BE2" alt="hermes" valign="middle"></a>
</p>

---

## How It Works

Limbic is inspired by the brain's limbic system:

- **Hippocampus** (encoding) — `remember()` embeds, resolves conflicts, and stores
- **Amygdala** (salience) — trust scoring, self-tunes from use
- **Thalamus** (retrieval) — `recall()` searches and gates by relevance
- **Atrophy** — memories superseded, contradicted and unused fade and are progressively forgotten.

The agent sees three tools (`remember`, `recall`, `forget`). The operator sees one file (`limbic.db`). Everything inside is self-organising.

**What it does:**
- Accumulates salient memories through use
- Recalls memories by meaning and relevance
- Adjusts salience dynamically so that memory remains relevant
- Atrophies and purges stale memories
- Attributes memories to a user in multi-user setups

**Beyond recall:**

- **Knows where a memory came from** — every stored fact carries `origin` (`tool`, `archive`, `mirror`, `compaction`, `seed`), so a write path can be audited instead of guessed.
- **Keeps a receipt for every injection** — one row per surfaced fact in `injection_events` (features at surface time, outcome on the next turn; ids and numbers only, 90-day retention), read back with `injection_report()`.
- **Doesn't repeat itself** — a fact surfaced in this session stays out of the next 4 turns (`SUPPRESSION_TURNS = 4`), so the next-ranked fact takes the slot.
- **Learns when to stay quiet** — a per-profile silence gate traces its own history and starts skipping low-value injections on its own: floors → shadow → learned → monthly recalibration. No activation step, no shipped model, no LLM.
- No memory-tuning knobs: write provenance, injection telemetry, suppression and the silence gate run with fixed internal thresholds — see [SPEC.md](./SPEC.md).

**Research foundations:** [HippoRAG](https://arxiv.org/abs/2405.14831) (NeurIPS 2024), Human-Inspired Memory Architecture (Microsoft 2026), StructMemEval, HEMA — see [SPEC.md](./SPEC.md) for details.

---

## Quick Start

**1 — Install** from the Hermes catalog:

```bash
hermes plugin install limbic
hermes limbic setup   # pre-downloads the ~1GB ONNX models with progress
```

First `remember()` also triggers the same download lazily — `Downloading models…` appears in chat — but `setup` pre-warms with a bar so the first use is instant.

**2 — Enable** (if not using the catalog installer) — one block in the profile's `config.yaml`; see [Configuration › Activation](#activation).

**3 — Verify:**

```bash
hermes limbic status        # shows storage, embedding, entity_extraction
```

The agent now has three tools: `remember(content)`, `recall(query)`, and `forget(fact_id)`. No indexing, no server. `setup` already enables entity extraction (English) — no extra step for single-language use.

**Notes:**

- Linux, macOS and Windows; CI-tested on all three.
- On Windows the model cache lives at `%USERPROFILE%\.cache\limbic`, and cross-process lock files are a POSIX feature — absent there, so the store initialises lock-free (WAL mode still protects the single-writer, single-user case).
- All dependencies ship prebuilt wheels for all three platforms; nothing to compile.
- One interpreter requirement: `sqlite-vec` loads through SQLite's loadable-extension API, so the Python must be built with `--enable-loadable-sqlite-extensions` — Hermes ships such a build, as do most Linux distributions, but python.org's macOS installers do not.

---

## Configuration

One optional file per Hermes profile: `limbic.yaml` in the profile directory (`~/.hermes/profiles/<name>/limbic.yaml`), with a plugin-shipped default as fallback. Everything below has working defaults.

### Activation

If not using the catalog installer, enable Limbic in the profile's `config.yaml`:

```yaml
memory:
  provider: limbic            # activates Limbic as the memory provider
  memory_enabled: false       # disables the built-in MEMORY.md store
  user_profile_enabled: false # disables the built-in USER.md store
```

### Bounds

`limbic.yaml` sets environmental bounds; the system adapts within them:

```yaml
languages: [en]    # entity-extraction languages (YAML list)
facts_per_turn: 20 # max facts surfaced per turn
```

Multilingual defaults to English (`en`). To add more:

```bash
hermes limbic languages              # lists available, marks current with *
hermes limbic languages --set it     # saves and installs the model
hermes limbic languages --set en,it  # multiple — lowest common set for multi-user
```

When no model is present, `status` shows `entity_extraction: disabled` and memory still works without entity links. Run `hermes limbic languages --set <code>` to install one. A single `languages` config covers all users in the profile.

### Multi-user mode

**How isolated should memory be?** Pick the weakest boundary that solves your problem:

- **Separate Hermes profiles** — hard isolation, different DBs and agents. Use for different products, tenants, or users who must never share context.
- **One profile + a users manifest** — one agent, one store, a separate memory bucket per user: what you store and recall is always attributed to the person speaking. The manifest adds display names and guardian semantics (a guardian may write into a ward's scope; others may not) — and its shape is the same whether there are two users or twenty.

Without a manifest the same isolation still happens: every platform account that talks to the agent gets its own bucket, keyed by their full platform ID (`@grace:hs1` ≠ `@grace42:evil.org`; a single user simply sees one bucket). Adding one later is purely additive — buckets resolve per `user_id`, never per configuration edit.

Enable multi-user mode with an inline `users:` block in `limbic.yaml` — one config file per deployment (identity only; limbic reads `display_name`, `scope`, `platform_ids`, `guardians`; roles are ignored, see access-control):

```yaml
# limbic.yaml
users:
  grace:
    display_name: Grace
    scope: adult
    platform_ids:
      matrix: "@grace:example.org"
      telegram: "123456789"
    guardians: []
  bob:
    display_name: Bob
    scope: child
    guardians: [grace]
    platform_ids:
      matrix: "@bob:example.org"
```

Nouns defined:

- `platform_ids` — every chat-platform account that belongs to one person; all of them resolve to the same memory bucket
- `scope` — a coarse audience tag carried by the memory record (e.g. `adult`, `child`). It labels records injected into context; it is **not** an access control and does not gate tools by itself
- `guardians` — other users who may *write into* this user's scope (e.g. a parent for a child); everyone else stays in their own bucket

Identity is guarded in depth: the memory boundary refuses ids that are room-shaped or host-minted (18+ character opaque ids and `!`-room ids), and re-attributes any raw id that resolves in the manifest. Short opaque ids in single-user bare mode still become their own bucket (no manifest to resolve against) — add the `users:` block for strict attribution. Resolving unregistered ids to a person, `os_uid:` mapping for local peers, and fail-closed unmapped homes are stack-level guarantees (Hermes host lane), not plugin claims.

Existing deployments may keep a `users.yaml` file instead of the inline block (the shipped `users.yaml.example` shows the shape; `users_manifest:` in `limbic.yaml` overrides the path; `$HERMES_HOME/users.yaml` takes precedence per-profile) — the inline block always wins when both are present.

---

## Operator Functions

For the human running Hermes (`hermes limbic ...`):

```
hermes limbic forget --user <user_id> --confirm          # right to be forgotten
hermes limbic forget-fact <fact_id> --user <user_id>     # remove a single wrong fact
hermes limbic export --user <user_id>                    # data export (lists fact IDs)
hermes limbic seed --user <user_id> --content "..."      # inject a fact without conversation
hermes limbic reindex                                    # re-embed this profile with bundled model
hermes limbic stats [--user <user_id>]                   # per-user or aggregate metrics
hermes limbic status                                     # provider health and config summary
hermes limbic entities                                  # entity-graph counts
hermes limbic entities --gc                             # sweep junk/orphan entities (dry run; add --apply to commit)
hermes limbic backup                                    # timestamped VACUUM INTO backup
```

### Deleting or correcting a wrong fact

When a memory is wrong, the fix depends on why it is wrong. Two paths, by intent:

- **The fact was wrong from the start** (a misheard name, a bad extraction): remove it by ID — `hermes limbic export <user_id>` lists fact IDs, `hermes limbic forget-fact <fact_id> --user <user_id>` deletes it (the ownership check refuses another user's fact). Every deletion, on every path, writes a hash-only tombstone receipt — proof of what was removed, never a copy of the content itself.
- **The world changed** (a newer value supersedes an old one): just store the correction. Write-time NLI links the pair, the old fact's trust is penalised, and recall prefers the correction whenever both are relevant to the query. The fade is still gradual — trust dynamics and maturation (~a week at the default curve) — but the correction wins from the day it is stored, not after the week.

**When a plugin upgrade changes the bundled embedder, reindexing is required.** Limbic ships its embedding model, and the store records which embedder produced its vectors (the embedder stamp). If an upgrade ships a different bundled model, `stats` reports `stale_embedder: true`, retrieval quality is degraded, and one command realigns the active profile:

```bash
hermes limbic reindex
```

To reindex every profile on the host, run the bundled script (`--all`; run it where Hermes is installed — it imports Hermes core):

```bash
python3 ~/.hermes/plugins/limbic/reindex.py --all
```

---

## Architecture

See [SPEC.md](./SPEC.md) for the full architecture — data model, lifecycle mechanisms, trust adaptation, retrieval pipeline, atrophy, and roadmap. See [FAQ.md](./FAQ.md) for common follow-up questions.

## Hardware Requirements

Hermes Agent runs at ~1 GB RAM / 1 CPU / 500 MB disk **per gateway process** — on the multiplex gateway one process serves many profiles, so base RAM does not scale per profile (measured: ~2.2 GB resident on a 16-core/13 GB host with 8 profiles in one process, before memory models load). Limbic adds:

- **RAM — paid once per running Hermes, no matter how many agents or profiles:** the model engines are loaded once and every agent and profile reuses them. Arctic embedder ~700 MB in RAM (570 MB int8 on disk), loaded on the first memory call; NLI contradiction gate ~430 MB, loaded by the first contradiction check; spaCy library stack ~565 MB, when the first entity extraction runs. Adding agents or profiles does not repeat any of these.
- **RAM — per profile with active memory:** a lean entity-extraction pipeline (~50 MB, tok2vec + ner only), its SQLite cache, and `limbic.db` growth (a few MB per 1,000 memories), created on that profile's first memory write.

**Worked example:** single Hermes install with memory fully exercised (embedder + NLI + NER all loaded): ~1 GB Hermes base + ~1.7 GB shared model stack + ~50 MB × active profiles → about **2.75 GB for one profile**, and the same ~2.75 GB for one profile running ten subagents — agent count does not move the number.
- **Disk (shared):** ~1 GB model cache, downloaded once for ALL profiles (Arctic int8 ~570 MB + NLI ~430 MB). The English NER pipeline ships inside the plugin (~15 MB, no download). Per profile, the only growth is `limbic.db` — a few MB per 1,000 memories.
- **CPU (shared):** 2 cores recommended. Embedding is ~17–19 ms int8 ONNX on CPU (measured on a minimalist non-GPU server); the NLI gate runs at write time only. No GPU.

See SPEC.md §Performance budget / §Scale projections for measured numbers.
