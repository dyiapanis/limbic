"""Limbic embeddings — bundled ONNX models. Self-contained, no external services.

The sensory input layer. Converts text to vectors.

Two ONNX models run in-process on CPU via onnxruntime:
  - Arctic Embed 2.0 L int8 (embedding) — XLM-RoBERTa, 1024 dims, 74 languages
  - MiniLMv2-L6-mnli-xnli (NLI) — see nli.py

No external embedding server. No endpoint configuration. No fastembed dependency.
Models download from HuggingFace on first use and cache locally.

Note: RAG deployments keep their own embeddings infrastructure independently;
Limbic is fully self-contained and does not
depend on it.
"""
from __future__ import annotations

import hashlib
import http.client
import logging
import os
import threading
from typing import Optional

logger = logging.getLogger(__name__)

# ── Model metadata ──────────────────────────────────────────────

EMBEDDING_MODEL_ID = "Snowflake/snowflake-arctic-embed-l-v2.0"
EMBEDDING_MODEL_SIZE_GB = 0.57  # int8 single-file download (fp32 was 2.11GB)
EMBEDDING_MODEL_NAME = "Arctic Embed 2.0 L int8"
EMBEDDING_DIMS = 1024
EMBEDDING_MAX_SEQ_LENGTH = 512  # XLM-RoBERTa supports 8192 but 512 is sufficient for facts

# Arctic Embed 2.0 uses query/passage prefixes for retrieval tasks.
# For memory facts (documents/passages), no prefix is needed.
# For queries (thalamus prefetch), the "query: " prefix is recommended.


class LimbicEmbedder:
    """Embedding interface."""

    @property
    def dims(self) -> int:
        raise NotImplementedError

    def embed(self, content: str, is_query: bool = False) -> Optional[list[float]]:
        raise NotImplementedError

    @property
    def cache_hits(self) -> int:
        return 0

    @property
    def cache_misses(self) -> int:
        return 0

    def reset_cache_counters(self):
        pass


# One loaded ONNX engine per model file, shared by every instance in this process.
# The gateway caches one agent per live session and every agent builds its own memory
# provider, so a per-instance load costs the embedder's ~570 MB (plus the NLI's ~430 MB)
# per hot session. The engine itself is stateless — InferenceSession.run is thread-safe
# and the tokenizer is configured once, at load — so sharing it is safe.
_SHARED_ENGINES: dict[tuple, tuple] = {}
# Guards both dicts below — never held across a model load. A load holds only the
# per-key lock from engine_load_lock(), so the embedder and the NLI still load in
# parallel on a cold start and a slow 570 MB download blocks same-key waiters only.
_SHARED_ENGINES_LOCK = threading.Lock()
_ENGINE_LOAD_LOCKS: dict[tuple, threading.Lock] = {}


def shared_engine_key(model_path: str) -> tuple:
    """Registry key for a model file: its resolved path, and nothing else.

    Configuration that does not change the graph stays out of the key — the embedder's
    ``dims`` is a reporting value and the output width comes from the model file, so
    keying on it would only load the same 570 MB twice. Entries are pinned for the life
    of the process: repairing a model file on disk does not invalidate a loaded session,
    restart to pick up a re-downloaded model.
    """
    return (os.path.realpath(model_path),)


def engine_load_lock(key: tuple) -> threading.Lock:
    """The per-key load lock for ``key``, created on first use."""
    with _SHARED_ENGINES_LOCK:
        lock = _ENGINE_LOAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _ENGINE_LOAD_LOCKS[key] = lock
        return lock


def shared_engine_get(key: tuple):
    """The registered engine for ``key``, or None."""
    with _SHARED_ENGINES_LOCK:
        return _SHARED_ENGINES.get(key)


def shared_engine_put(key: tuple, engine: tuple) -> None:
    """Publish a fully built engine under ``key``."""
    with _SHARED_ENGINES_LOCK:
        _SHARED_ENGINES[key] = engine


def _urlretrieve_atomic(url: str, dest: str, min_bytes: int = 1024,
                        expect_sha256: str | None = None):
    """Download to a temp file, verify, then rename into place.

    Guards the failure modes of a bare urlretrieve:
    - partial/torn writes leave no final file (temp is discarded)
    - a concurrent downloader never sees a half-written cache entry
    - a truncated-but-"complete" response (empty/tiny file) is rejected
    - content that doesn't match the pinned sha256 is rejected (when given)

    ``min_bytes`` is a torn-download heuristic, not a hard floor: files pinned
    by plain git-blob sha1 (small JSONs — some tokenizer_config.json are <1KB)
    are legitimately tiny AND sha-verified, so a pinned sha implies the caller
    already guarantees integrity. The size guard still fires for unpinned
    downloads.
    """
    import urllib.request
    if expect_sha256 is not None:
        min_bytes = 0
    # Rule-12 hardening (unattended runs fail cleanly, never hang): no global
    # socket timeout means a stalled HuggingFace connection hangs remember()
    # indefinitely under cron/gateway. 60s connect/read stall bound.
    import socket
    old_timeout = socket.getdefaulttimeout()
    if old_timeout is None:
        socket.setdefaulttimeout(60)
    # PID-unique temp name: two cold-start downloaders (gateway + cron worker)
    # sharing ONE .part name clobber each other — the loser's urlretrieve hits
    # ENOENT at rename time (seen live 2026-10-07 during the int8 rollout).
    tmp = f"{dest}.{os.getpid()}.part"
    try:
        def _hook(blocks, block_size, total):
            if total > 0:
                pct = min(100, blocks * block_size * 100 // total)
                mb_done = blocks * block_size // 1024 // 1024
                mb_total = total // 1024 // 1024
                print(f"\r  {os.path.basename(dest)} {pct}% ({mb_done}MB/{mb_total}MB)", end="", flush=True)
                if pct >= 100:
                    print()
        urllib.request.urlretrieve(url, tmp, reporthook=_hook)
        if os.path.exists(tmp) and os.path.getsize(tmp) < min_bytes:
            raise RuntimeError(f"download too small ({os.path.getsize(tmp)} bytes) — refusing to cache")
        if expect_sha256:
            import hashlib
            h = hashlib.sha256()
            with open(tmp, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 22), b""):
                    h.update(chunk)
            got = h.hexdigest()
            if got != expect_sha256:
                os.remove(tmp)
                raise RuntimeError(
                    f"sha256 mismatch for {url}: got {got}, want {expect_sha256} — refusing to cache")
        os.replace(tmp, dest)
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        logger.error("limbic: failed to download %s: %s", url, e)
        raise
    finally:
        if old_timeout is None:
            socket.setdefaulttimeout(None)


def _download_pinned(url: str, dest: str, expect: str, label: str = "") -> None:
    """Download one pinned file and verify it against its pin.

    sha1 (git-blob oid) pins mark plain, small files — some tokenizer_config.json
    are 565 bytes. The torn-download size floor in `_urlretrieve_atomic` is meant
    for unpinned downloads and would reject those as "too small", so it is off
    for them and the pin verification is the integrity check instead.

    Raises when the downloaded bytes do not match the pin; the file is removed
    first, so the caller can treat the failure as "still missing".
    """
    from .model_pins import is_sha1_blob
    sha1_pin = is_sha1_blob(expect)
    # The pin is the integrity check, so the torn-download size floor stays off
    # for both shapes (a sha256 pin forces it off inside _urlretrieve_atomic).
    _urlretrieve_atomic(
        url, dest,
        min_bytes=0,
        expect_sha256=None if sha1_pin else expect,
    )
    if sha1_pin:
        name = label or os.path.basename(dest)
        # _urlretrieve_atomic only verifies sha256; the git-blob oid is checked
        # here, and the file is removed on a mismatch.
        OnnxEmbedder._verify_cached(dest, expect, True, name)
        if not os.path.exists(dest):
            raise RuntimeError(f"sha1 blob-oid mismatch for {url} — refusing to cache")


class OnnxEmbedder(LimbicEmbedder):
    """Bundled ONNX embedding model. Runs in-process on CPU.

    Downloads Arctic Embed 2.0 L (int8-quantized ONNX) from HuggingFace on
    first use (single ~570MB file). Quantization is Snowflake's own published
    artifact; retrieval equivalence to fp32 verified on this repo's eval suite
    (identical hit rates, 18/18 rank agreement) — see model_pins.py docstring.
    Mean pooling + L2 normalisation (XLM-RoBERTa base).
    """

    # Cache layout: int8 is a single self-contained file (no external data),
    # cached under its own name so an existing fp32 cache coexists harmlessly.
    _MODEL_FILE = "model_int8.onnx"

    # Hard bounded cap (audit F15): each entry is ~8KB at 1024 dims; an
    # unbounded cache grows forever on a long-lived gateway.
    _CACHE_MAX_ENTRIES = 20_000
    _CACHE_EVICT_COUNT = 5_000

    def __init__(self, cache_dir: Optional[str] = None, dims: int = EMBEDDING_DIMS):
        self._session = None
        self._tokenizer = None
        self._dims = dims
        self._cache: dict[str, list[float]] = {}
        self._cache_hits = 0
        self._cache_misses = 0
        self._cache_dir = cache_dir or self._default_cache_dir()
        self._init_lock = threading.Lock()

    @staticmethod
    def _default_cache_dir() -> str:
        """Default cache directory — ~/.cache/limbic/embedding/"""
        return os.path.join(os.path.expanduser("~"), ".cache", "limbic", "embedding")

    def _ensure_model(self):
        """Load the ONNX model once per process and share it with every instance.

        The first instance that needs the engine loads it while holding that file's
        per-key load lock, so concurrent first use by N agents costs one load, not N,
        while a different model (the NLI) still loads in parallel. A load that raises
        assigns nothing and publishes nothing, so the next instance retries.
        """
        if self._session is not None:
            return
        with self._init_lock:
            if self._session is not None:  # re-check under lock (loader race)
                return
            key = shared_engine_key(os.path.join(self._cache_dir, self._MODEL_FILE))
            with engine_load_lock(key):
                engine = shared_engine_get(key)
                if engine is None:
                    self._load_model_locked()
                    shared_engine_put(key, (self._session, self._tokenizer))
                    self._gc_cache()  # once per process, on the instance that loaded
                    return
            self._session, self._tokenizer = engine

    def _load_model_locked(self):
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError:
            logger.error(
                "limbic: onnxruntime and tokenizers are required. "
                "Install: pip install onnxruntime tokenizers"
            )
            raise

        model_path = os.path.join(self._cache_dir, self._MODEL_FILE)
        tokenizer_path = os.path.join(self._cache_dir, "tokenizer.json")

        # Self-heal any missing pinned file, not only the ONNX engine: an aux
        # file whose download failed once (or was never retried because the
        # engine already existed) otherwise stays missing forever.
        from .model_pins import model_pin
        needed = {k.rsplit("/", 1)[-1] for k in model_pin(EMBEDDING_MODEL_ID)["files"]}
        missing = [f for f in sorted(needed)
                   if not os.path.exists(os.path.join(self._cache_dir, f))]
        if missing:
            logger.info("limbic: cache incomplete (%s) — downloading", ", ".join(missing))
            self._download_model()

        if not os.path.exists(model_path):
            raise RuntimeError(f"limbic: embedding model not found at {model_path}")

        session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"],
        )
        tokenizer = Tokenizer.from_file(tokenizer_path)
        tokenizer.enable_truncation(max_length=EMBEDDING_MAX_SEQ_LENGTH)

        logger.info(
            "limbic: embedding model loaded (%s, %d dims)",
            EMBEDDING_MODEL_NAME,
            self._dims,
        )
        # Assign last: a half-built instance would otherwise keep a session with no
        # tokenizer and answer embed() with None for the rest of the process.
        self._session = session
        self._tokenizer = tokenizer

    def _download_model(self):
        """Download ONNX model files from HuggingFace at a PINNED revision with sha256 checks.

        The int8 ONNX engine is a single self-contained file under onnx/
        (no external-data companion). Tokenizer and config files are at the
        repository root.
        """
        os.makedirs(self._cache_dir, exist_ok=True)

        from .model_pins import model_pin, file_hash, is_sha1_blob
        pin = model_pin(EMBEDDING_MODEL_ID)
        rev = pin["revision"]
        file_hashes = pin["files"]

        root_url = f"https://huggingface.co/{EMBEDDING_MODEL_ID}/resolve/{rev}"
        onnx_url = f"{root_url}/onnx"

        # ONNX engine — under onnx/ subpath (cache layout keeps the flat name)
        onnx_files = [
            self._MODEL_FILE,
        ]
        failed: list[str] = []
        for fname in onnx_files:
            dest = os.path.join(self._cache_dir, fname)
            expect = file_hashes[f"onnx/{fname}"]
            if os.path.exists(dest):
                self._verify_cached(dest, expect, is_sha1_blob(expect), fname)
                if os.path.exists(dest):
                    continue
            url = f"{onnx_url}/{fname}"
            logger.info(
                "limbic: downloading %s (%.1fGB total model)...",
                fname, EMBEDDING_MODEL_SIZE_GB,
            )
            try:
                _download_pinned(url, dest, expect, fname)
            except (OSError, RuntimeError, http.client.HTTPException) as e:
                # One unavailable file must not abort the rest of the list: the
                # engine alone is usable, the aux files are not.
                logger.error("limbic: %s not downloaded: %s", fname, e)
                failed.append(fname)

        # Tokenizer and config files — at repository root
        root_files = [
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "sentencepiece.bpe.model",
            "config.json",
        ]
        for fname in root_files:
            dest = os.path.join(self._cache_dir, fname)
            expect = file_hashes[fname]
            if os.path.exists(dest):
                self._verify_cached(dest, expect, is_sha1_blob(expect), fname)
                if os.path.exists(dest):
                    continue
            url = f"{root_url}/{fname}"
            logger.info("limbic: downloading %s...", fname)
            try:
                _download_pinned(url, dest, expect, fname)
            except (OSError, RuntimeError, http.client.HTTPException) as e:
                logger.error("limbic: %s not downloaded: %s", fname, e)
                failed.append(fname)

        if failed:
            logger.warning("limbic: %d file(s) still missing at pinned revision %s: %s",
                           len(failed), rev[:12], ", ".join(failed))
        else:
            logger.info("limbic: embedding model files verified at pinned revision %s", rev[:12])

    def _gc_cache(self):
        """Delete cache-dir files not in the pin manifest (stale orphans from a
        previous model/quantization — e.g. the fp32 model.onnx + model.onnx_data
        a 0.5.x→0.6.0 upgrader carries, ~2.27GB). Only ever touches the model
        cache dir; the DB and Limbic state live elsewhere."""
        from .model_pins import model_pin
        pin = model_pin(EMBEDDING_MODEL_ID)
        allowed = {k.rsplit("/", 1)[-1] for k in pin["files"]}
        self._gc_stale_files(self._cache_dir, allowed)

    @staticmethod
    def _gc_stale_files(cache_dir: str, allowed: set[str]):
        if not os.path.isdir(cache_dir):
            return
        for name in os.listdir(cache_dir):
            path = os.path.join(cache_dir, name)
            if os.path.isfile(path) and name not in allowed:
                size_mb = os.path.getsize(path) / (1 << 20)
                try:
                    os.remove(path)
                    logger.info("limbic: cache GC removed stale non-pinned file %s (%.0fMB)", name, size_mb)
                except OSError as e:
                    logger.warning("limbic: cache GC could not remove %s: %s", path, e)

    @staticmethod
    def _verify_cached(dest: str, expect: str, is_sha1: bool, fname: str):
        """Verify an existing cache file against its pin; delete on mismatch (self-heal
        re-downloads on next start)."""
        import hashlib
        if is_sha1:
            # HF pins non-LFS files by git BLOB oid = sha1(b"blob <size>\0" + content),
            # NOT plain sha1(content). Hash the blob form or every valid cache file
            # is rejected and re-downloaded on every start.
            h = hashlib.sha1()
            h.update(b"blob %d\x00" % os.path.getsize(dest))
            with open(dest, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != expect.removeprefix("sha1:"):
                logger.warning("limbic: cached %s fails sha1 blob-oid pin — removing for re-download", fname)
                os.remove(dest)
            return
        h = hashlib.sha256()
        with open(dest, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        got = h.hexdigest()
        if got != expect:
            logger.warning("limbic: cached %s fails sha256 pin (%s != %s) — removing",
                           fname, got[:12], expect[:12])
            os.remove(dest)

    def _store_cache(self, cache_key: str, vec: list[float]) -> None:
        """FIFO-bounded embed cache insert (audit F15): evict the oldest
        entries at the cap so the cache never exceeds _CACHE_MAX_ENTRIES."""
        if len(self._cache) >= self._CACHE_MAX_ENTRIES:
            for k in list(self._cache)[: self._CACHE_EVICT_COUNT]:
                del self._cache[k]
        self._cache[cache_key] = vec

    def embed(self, content: str, is_query: bool = False) -> Optional[list[float]]:
        """Generate embedding for a text.

        Args:
            content: Text to embed.
            is_query: If True, prepend "query: " prefix (recommended for
                retrieval queries). If False, no prefix (for stored facts).

        Returns:
            Normalised embedding vector (L2 norm = 1.0), or None on error.
        """
        if not content or not content.strip():
            return None

        prefix = "query: " if is_query else ""
        cache_key = hashlib.md5(f"{prefix}{content}".encode()).hexdigest()
        if cache_key in self._cache:
            self._cache_hits += 1
            return self._cache[cache_key]
        self._cache_misses += 1

        self._ensure_model()

        try:
            import numpy as np

            text = f"{prefix}{content}" if prefix else content
            encoding = self._tokenizer.encode(text)
            input_ids = np.array([encoding.ids], dtype=np.int64)
            attention_mask = np.array([encoding.attention_mask], dtype=np.int64)

            outputs = self._session.run(
                None,
                {"input_ids": input_ids, "attention_mask": attention_mask},
            )

            # Mean pooling — weighted by attention mask
            token_embeddings = outputs[0]  # [1, seq_len, hidden_dim]
            mask_expanded = attention_mask[:, :, None].astype(np.float32)
            summed = (token_embeddings * mask_expanded).sum(axis=1)
            counts = mask_expanded.sum(axis=1)
            counts = np.maximum(counts, 1e-9)

            embedding = (summed / counts)[0]  # [hidden_dim]

            # L2 normalise
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm

            vec = embedding.tolist()
            self._store_cache(cache_key, vec)
            return vec

        except Exception as e:
            logger.warning("limbic: embedding generation failed: %s", e)
            return None

    @property
    def dims(self) -> int:
        return self._dims

    @property
    def cache_hits(self) -> int:
        return self._cache_hits

    @property
    def cache_misses(self) -> int:
        return self._cache_misses

    def reset_cache_counters(self):
        self._cache_hits = 0
        self._cache_misses = 0


def create_embedder(config: dict) -> LimbicEmbedder:
    """Factory — creates the bundled ONNX embedder.

    Only one implementation: OnnxEmbedder (Arctic Embed 2.0 L int8).
    No endpoint option. No external services. Self-contained.
    """
    emb_config = config.get("embedding", {})
    cache_dir = emb_config.get("cache_dir")
    dims = emb_config.get("dims", EMBEDDING_DIMS)

    return OnnxEmbedder(cache_dir=cache_dir, dims=dims)