"""Cold-start story test — the guard for the "install mismatch" defect class.

Fully offline (per second-round review): live PyPI probes would page at 3am
on flaky networks — the static checks below catch every known failure mode.

1. pyproject.toml is the sole dependency authority: the expected runtime set
   with `<` upper bounds, and no spaCy model distributions — spaCy language
   models are not on PyPI (404-proven in the 2026-10-17 review), so they
   install once per environment via `hermes limbic languages --set`
   (README Quick Start is the canonical instruction).

2. Manifest hygiene: plugin.yaml declares no pip_dependencies — pyproject.toml
   is the one and only place Python dependencies are declared.

3. Canonical command presence: the README must carry the model-install flow.

4. Claim lint: no doc surface may promise auto-download for spaCy language
   models or name a fictional `spacy-model-*` package.
"""
import re
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_CLAIMS = (
    "download automatically",
    "download on first use",  # spaCy-specific wording; ONNX HF downloads are real and pinned
    "spacy-model-",
)

EXPECTED_DEPS = (
    "sqlite-vec>=0.1.3,<0.2",
    "onnxruntime>=1.20.1,<2",
    "numpy>=1.26.4,<3",
    "tokenizers>=0.20.3,<0.24",
    "pyyaml>=6.0.1,<7",
    "spacy>=3.8.1,<4",
)


def pyproject_dependencies() -> list[str]:
    with open(ROOT / "pyproject.toml", "rb") as f:
        return tomllib.load(f)["project"]["dependencies"]


def test_pyproject_declares_expected_dependency_set():
    deps = pyproject_dependencies()
    assert set(deps) == set(EXPECTED_DEPS), (
        f"pyproject.toml dependencies drifted: {sorted(set(deps) ^ set(EXPECTED_DEPS))} — "
        "pyproject.toml is the sole dependency authority; keep it exactly this set."
    )
    fictional = [d for d in deps if "spacy-model-" in d or "en-core-web" in d]
    assert fictional == [], (
        f"{fictional} — spaCy language models are NOT on PyPI (404-proven), so they "
        "can never be a runtime dependency. The English pipeline ships vendored; "
        "other languages install via `hermes limbic languages --set` (README Quick Start)."
    )


def test_uv_does_not_build_flat_plugin_tree():
    with open(ROOT / "pyproject.toml", "rb") as f:
        data = tomllib.load(f)
    assert data["project"]["version"] == "0.0.0", (
        "The inert PM placeholder avoids dynamic-version build metadata; "
        "plugin.yaml remains the public version authority"
    )
    assert "dynamic" not in data["project"], (
        "Dynamic version metadata makes uv build the flat plugin tree during lock"
    )
    assert data.get("tool", {}).get("uv", {}).get("package") is False, (
        "uv must install Limbic's dependencies without building its flat Hermes plugin tree"
    )


def test_every_requirement_has_upper_bound():
    unbounded = [d for d in pyproject_dependencies() if not re.search(r"<[\d.]+", d)]
    assert unbounded == [], (
        f"{unbounded} — an unbounded floor-only requirement lets any 0.x/1.x release "
        "break the install; every entry needs a `<` upper bound."
    )


def test_plugin_yaml_declares_no_pip_dependencies():
    spec = yaml.safe_load((ROOT / "plugin.yaml").read_text())
    assert "pip_dependencies" not in spec, (
        "plugin.yaml re-declares Python dependencies — pyproject.toml is the sole "
        "dependency authority; dependency lists must exist in exactly one place."
    )


def test_readme_carries_canonical_model_install():
    readme = (ROOT / "README.md").read_text()
    # streamlined install: auto-download via languages --set, no manual spacy command needed
    assert "hermes limbic languages" in readme, (
        "README Quick Start must document `hermes limbic languages` for model install"
    )


@pytest.mark.parametrize(
    "path",
    ["README.md", "SPEC.md", "cli.py", "entities.py", "limbic.yaml", "plugin.yaml"],
)
def test_no_auto_download_or_pip_model_claim(path):
    text = (ROOT / path).read_text(errors="replace")
    hits = [c for c in FORBIDDEN_CLAIMS if c.lower() in text.lower()]
    assert hits == [], (
        f"{path} contains {hits}: either promises spaCy auto-download or names a "
        "nonexistent spacy-model-* package. spaCy models install once per environment "
        "via `hermes limbic languages --set` — see README Quick Start. This claim "
        "shipped three times before (entities docstring, languages CLI, SPEC) and each "
        "fresh install proved it false."
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
