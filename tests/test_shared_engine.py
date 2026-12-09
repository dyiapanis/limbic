"""One ONNX engine per model file, shared by every instance in the process.

The gateway caches one agent per live session and every agent builds its own memory
provider, so a per-instance load costs the embedder's ~570 MB plus the NLI's ~430 MB
*per hot session* (measured in production: 3.22 GB freed when 3 cached sessions were
evicted). These tests pin the sharing contract; each sharing test fails on the old
per-instance loader, which built a fresh InferenceSession per object.
"""
import os
import sys
import threading
import time
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from limbic.embeddings import EMBEDDING_MODEL_ID, OnnxEmbedder  # noqa: E402
from limbic.model_pins import model_pin  # noqa: E402
from limbic.nli import NLI_MODEL_ID, LimbicNLI  # noqa: E402


class _FakeSession:
    def __init__(self, path, providers=None):
        self.path = path


class _FakeTokenizer:
    def __init__(self, path):
        self.path = path
        self.truncation = None

    @staticmethod
    def from_file(path):
        return _FakeTokenizer(path)

    def enable_truncation(self, max_length=None, **_):
        self.truncation = max_length


def _install_fakes(monkeypatch, loads, delay=0.0):
    """Fake onnxruntime/tokenizers so a load costs nothing and every load is counted."""

    def _session(path, providers=None):
        loads.append(path)
        if delay:
            time.sleep(delay)
        return _FakeSession(path, providers)

    ort = types.ModuleType("onnxruntime")
    ort.InferenceSession = _session
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)

    tok = types.ModuleType("tokenizers")
    tok.Tokenizer = _FakeTokenizer
    monkeypatch.setitem(sys.modules, "tokenizers", tok)


def _dummy_cache(root, model_id, name):
    """Cache dir holding every pinned file name, so no load reaches the network."""
    path = root / name
    path.mkdir()
    for key in model_pin(model_id)["files"]:
        (path / key.rsplit("/", 1)[-1]).write_bytes(b"")
    return str(path)


def test_embedders_share_one_engine(monkeypatch, tmp_path):
    loads = []
    gc_calls = []
    _install_fakes(monkeypatch, loads)
    monkeypatch.setattr(OnnxEmbedder, "_gc_cache", lambda self: gc_calls.append(1))
    cache = _dummy_cache(tmp_path, EMBEDDING_MODEL_ID, "embedding")

    instances = [OnnxEmbedder(cache_dir=cache) for _ in range(3)]
    for inst in instances:
        inst._ensure_model()

    assert len(loads) == 1, f"embedder loaded {len(loads)}x for 3 instances"
    assert len({id(i._session) for i in instances}) == 1
    assert instances[0]._tokenizer is instances[2]._tokenizer
    assert instances[0]._tokenizer.truncation == 512, "truncation must be set once, at load"
    assert len(gc_calls) == 1, "cache GC belongs to the load, not to every instance"


def test_embedders_load_once_under_concurrency(monkeypatch, tmp_path):
    """N threads, N fresh instances: the per-key load lock must collapse them to one load."""
    loads = []
    _install_fakes(monkeypatch, loads, delay=0.05)
    cache = _dummy_cache(tmp_path, EMBEDDING_MODEL_ID, "embedding")

    instances = [OnnxEmbedder(cache_dir=cache) for _ in range(4)]
    threads = [threading.Thread(target=i._ensure_model) for i in instances]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(loads) == 1, f"concurrent first use loaded {len(loads)}x"
    assert len({id(i._session) for i in instances}) == 1


def test_different_dims_share_the_same_engine(monkeypatch, tmp_path):
    """dims is a reporting value, not a graph parameter: one file, one engine.

    Keying on dims would load the same 570 MB twice for no behavioural gain — the
    vector width comes from the model file, never from the config.
    """
    loads = []
    _install_fakes(monkeypatch, loads)
    cache = _dummy_cache(tmp_path, EMBEDDING_MODEL_ID, "embedding")

    default = OnnxEmbedder(cache_dir=cache)
    other = OnnxEmbedder(cache_dir=cache, dims=768)
    default._ensure_model()
    other._ensure_model()

    assert len(loads) == 1, "a differing dims config must not duplicate the engine"
    assert default._session is other._session
    assert other.dims == 768, "the instance still reports its own configured dims"


def test_nli_instances_share_one_engine(monkeypatch, tmp_path):
    loads = []
    _install_fakes(monkeypatch, loads)
    cache = _dummy_cache(tmp_path, NLI_MODEL_ID, "nli")

    instances = [LimbicNLI(cache_dir=cache) for _ in range(3)]
    for inst in instances:
        inst._ensure_model()

    assert len(loads) == 1, f"nli loaded {len(loads)}x for 3 instances"
    assert len({id(i._session) for i in instances}) == 1
    assert instances[0]._label_map is instances[2]._label_map


def test_nli_loads_once_under_concurrency(monkeypatch, tmp_path):
    """The NLI had no loader lock at all before sharing; the per-key lock must hold it."""
    loads = []
    _install_fakes(monkeypatch, loads, delay=0.05)
    cache = _dummy_cache(tmp_path, NLI_MODEL_ID, "nli")

    instances = [LimbicNLI(cache_dir=cache) for _ in range(4)]
    threads = [threading.Thread(target=i._ensure_model) for i in instances]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(loads) == 1, f"concurrent NLI first use loaded {len(loads)}x"
    assert len({id(i._session) for i in instances}) == 1


def test_failed_load_leaves_no_registry_entry(monkeypatch, tmp_path):
    from limbic import embeddings

    _install_fakes(monkeypatch, [])
    before = len(embeddings._SHARED_ENGINES)
    broken = OnnxEmbedder(cache_dir=str(tmp_path / "absent"), dims=1)

    def _offline():
        raise RuntimeError("offline")

    broken._download_model = _offline
    with pytest.raises(RuntimeError):
        broken._ensure_model()

    assert len(embeddings._SHARED_ENGINES) == before, "a failed load poisoned the registry"
    assert broken._session is None, "a failed load must not leave a half-built instance"
