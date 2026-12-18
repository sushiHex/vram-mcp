"""Default registry components must not erase identically named repositories."""

import pytest

from vram_mcp.models import canonical_model


@pytest.mark.parametrize(("name", "expected"), [
    ("library", "library:latest"),
    ("registry.ollama.ai", "registry.ollama.ai:latest"),
    ("library/team/model", "library/team/model:latest"),
    ("registry.ollama.ai/library/LLAMA3", "llama3:latest"),
])
def test_default_components_are_removed_only_in_their_structural_position(name, expected):
    assert canonical_model(name) == expected


@pytest.mark.parametrize(("name", "expected"), [
    # Ollama resolves a bare name to its ":latest" tag.
    ("llama3.2", "llama3.2:latest"),
    # A name that already carries a tag keeps it: qwen3:32b is not qwen3:latest.
    ("qwen3:32b", "qwen3:32b"),
    # A colon in a registry host is a port, not a tag; only the part after the
    # last "/" can carry one.
    ("localhost:5000/library/foo", "localhost:5000/library/foo:latest"),
    ("localhost:5000/library/foo:q4", "localhost:5000/library/foo:q4"),
    ("hf.co/NousResearch/Hermes-4.3-36B-GGUF", "hf.co/nousresearch/hermes-4.3-36b-gguf:latest"),
])
def test_only_an_untagged_name_gains_the_latest_tag(name, expected):
    assert canonical_model(name) == expected
