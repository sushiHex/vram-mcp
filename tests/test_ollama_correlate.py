"""Tests for vram_mcp.ollama_correlate — pure except real tmp_path manifests."""

import json

import pytest

from _fakes import fake_winproc as _fake_winproc
from vram_mcp import ollama_correlate as oc

_REAL_DIGEST = "a3de86cd1c132c822487ededd47a324c50491393e6565cd14bafa40d0b8e686f"
_MMPROJ_DIGEST = "c" * 64


def _write_manifest(manifests_root, registry_host, namespace, name, tag, model_digest):
    """Write a manifest at the REAL Ollama on-disk depth:
    <manifests_root>/<registry_host>/<namespace>/<name>/<tag>
    (verified live: registry.ollama.ai/library/gemma3/27b and
    hf.co/NousResearch/Hermes-4.3-36B-GGUF/q4_K_M)."""
    path = manifests_root / registry_host / namespace / name / tag
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "schemaVersion": 2,
        "layers": [
            {"mediaType": "application/vnd.ollama.image.model",
             "digest": f"sha256:{model_digest}"},
            {"mediaType": "application/vnd.ollama.image.template",
             "digest": "sha256:deadbeef"},
        ],
    }))


# ---------------------------------------------------------------- digests


def test_extract_blob_digests_from_real_cmdline():
    cmdline = (
        r"C:\Ollama\llama-server.exe --model "
        rf"C:\Users\x\.ollama\models\blobs\sha256-{_REAL_DIGEST} --port 12288"
    )
    assert oc._extract_blob_digests(cmdline) == [_REAL_DIGEST]


def test_extract_blob_digests_quoted_spaced_path():
    # A username with a space plus shell quoting must not truncate the digest.
    cmdline = (
        r'"C:\Program Files\Ollama\llama-server.exe" --model '
        rf'"C:\Users\John Smith\.ollama\models\blobs\sha256-{_REAL_DIGEST}" --port 1'
    )
    assert oc._extract_blob_digests(cmdline) == [_REAL_DIGEST]


def test_extract_blob_digests_multiple_blobs_multimodal():
    # --model plus --mmproj (multimodal runner) → both digests returned, in order.
    cmdline = (
        rf"llama-server.exe --model C:\x\blobs\sha256-{_REAL_DIGEST} "
        rf"--mmproj C:\x\blobs\sha256-{_MMPROJ_DIGEST} --port 1"
    )
    assert oc._extract_blob_digests(cmdline) == [_REAL_DIGEST, _MMPROJ_DIGEST]


def test_extract_blob_digests_lowercases_and_dedupes():
    upper = _REAL_DIGEST.upper()
    cmdline = rf"exe --model /a/sha256-{upper} --draft /b/sha256-{_REAL_DIGEST}"
    assert oc._extract_blob_digests(cmdline) == [_REAL_DIGEST]


def test_extract_blob_digests_none_found():
    assert oc._extract_blob_digests("llama-server.exe --port 12288") == []


def test_extract_blob_digests_short_hash_not_matched():
    # A malformed/truncated digest (not 64 hex chars) is never extracted —
    # never guess a partial match.
    assert oc._extract_blob_digests("llama-server.exe --model /x/sha256-abc123") == []


# ---------------------------------------------------------- digest → tags


def test_digest_to_tags_library_namespace(tmp_path):
    manifests = tmp_path / "manifests"
    _write_manifest(manifests, "registry.ollama.ai", "library", "qwen3", "8b", "abc123")
    assert oc._digest_to_tags(manifests) == {"abc123": {"qwen3:8b"}}


def test_digest_to_tags_non_library_namespace(tmp_path):
    manifests = tmp_path / "manifests"
    _write_manifest(manifests, "registry.ollama.ai", "someuser", "mymodel", "latest", "abc123")
    assert oc._digest_to_tags(manifests) == {"abc123": {"someuser/mymodel:latest"}}


def test_digest_to_tags_hf_co_host_preserved(tmp_path):
    # Any non-official registry host stays in the name, as in Ollama's /api/ps
    # (verified against real hf.co manifests), here in canonical lower case.
    manifests = tmp_path / "manifests"
    _write_manifest(manifests, "hf.co", "NousResearch",
                    "Hermes-4.3-36B-GGUF", "q4_K_M", "abc123")
    assert oc._digest_to_tags(manifests) == {
        "abc123": {"hf.co/nousresearch/hermes-4.3-36b-gguf:q4_k_m"},
    }


def test_digest_to_tags_shared_digest_multimap(tmp_path):
    # One blob shared by several tags (ollama cp / re-tags / hf.co variants):
    # ALL tag names must appear under the same digest.
    manifests = tmp_path / "manifests"
    _write_manifest(manifests, "registry.ollama.ai", "library",
                    "hermes-4.3-36b-q4km-32k", "latest", _REAL_DIGEST)
    _write_manifest(manifests, "hf.co", "NousResearch",
                    "Hermes-4.3-36B-GGUF", "q4_K_M", _REAL_DIGEST)
    _write_manifest(manifests, "registry.ollama.ai", "library",
                    "qwen3", "8b", "other000")
    assert oc._digest_to_tags(manifests) == {
        _REAL_DIGEST: {"hermes-4.3-36b-q4km-32k:latest",
                       "hf.co/nousresearch/hermes-4.3-36b-gguf:q4_k_m"},
        "other000": {"qwen3:8b"},
    }


def test_digest_to_tags_missing_dir_returns_empty(tmp_path):
    assert oc._digest_to_tags(tmp_path / "nope") == {}


def test_digest_to_tags_wrong_depth_skipped(tmp_path):
    # A manifest-shaped file at the WRONG depth (3 levels, missing the
    # registry-host segment) is skipped, not guessed at.
    manifests = tmp_path / "manifests"
    path = manifests / "library" / "qwen3" / "8b"  # only 3 levels deep
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "layers": [{"mediaType": "application/vnd.ollama.image.model",
                    "digest": "sha256:abc123"}],
    }))
    assert oc._digest_to_tags(manifests) == {}


def test_digest_to_tags_unparsable_manifest_skipped(tmp_path):
    manifests = tmp_path / "manifests"
    _write_manifest(manifests, "registry.ollama.ai", "library", "qwen3", "8b", "abc123")
    bad = manifests / "registry.ollama.ai" / "library" / "broken" / "latest"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("not json {")
    assert oc._digest_to_tags(manifests) == {"abc123": {"qwen3:8b"}}


# ------------------------------------------------------------ pid mapping


def test_runner_pid_map_end_to_end_shared_digest(tmp_path):
    # One runner serving a digest shared by 2 tags → BOTH tags map to the pid.
    manifests = tmp_path / "manifests"
    _write_manifest(manifests, "registry.ollama.ai", "library",
                    "hermes-4.3-36b-q4km-32k", "latest", _REAL_DIGEST)
    _write_manifest(manifests, "hf.co", "NousResearch",
                    "Hermes-4.3-36B-GGUF", "q4_K_M", _REAL_DIGEST)

    def fake_list_processes():
        return [{"pid": 43176, "cmdline":
                 rf"llama-server.exe --model C:\x\blobs\sha256-{_REAL_DIGEST} --port 1"}]

    assert oc.runner_pid_map(
        list_processes=fake_list_processes, manifests_root=manifests
    ) == {
        "hermes-4.3-36b-q4km-32k:latest": (43176,),
        "hf.co/nousresearch/hermes-4.3-36b-gguf:q4_k_m": (43176,),
    }


def test_runner_pid_map_multiple_runners(tmp_path):
    manifests = tmp_path / "manifests"
    digest_a, digest_b = "a" * 64, "b" * 64
    _write_manifest(manifests, "registry.ollama.ai", "library", "qwen3", "8b", digest_a)
    _write_manifest(manifests, "registry.ollama.ai", "library", "gemma3", "27b", digest_b)

    def fake_list_processes():
        return [
            {"pid": 111, "cmdline": rf"llama-server.exe --model /b/sha256-{digest_a}"},
            {"pid": 222, "cmdline": rf"llama-server.exe --model /b/sha256-{digest_b}"},
        ]

    assert oc.runner_pid_map(
        list_processes=fake_list_processes, manifests_root=manifests
    ) == {"qwen3:8b": (111,), "gemma3:27b": (222,)}


@pytest.mark.parametrize("order", [("a", "b"), ("b", "a")])
def test_runner_pid_map_lists_every_runner_of_a_shared_name(monkeypatch, tmp_path, order):
    """Two manifests whose names differ only in case have one canonical name."""
    pids = {"a": 1, "b": 2}
    monkeypatch.setattr(oc, "_digest_to_tags", lambda root: {
        letter * 64: {"foo:latest"} for letter in pids})
    runners = [{"pid": pids[letter], "cmdline": f"llama-server --model /b/sha256-{letter * 64}"}
               for letter in order]
    assert oc.runner_pid_map(list_processes=lambda: runners, manifests_root=tmp_path) == {
        "foo:latest": tuple(pids[letter] for letter in order)}


def test_runner_pid_map_lists_two_servers_running_one_model(tmp_path):
    """Nothing tells which of them the configured Ollama started."""
    manifests = tmp_path / "manifests"
    _write_manifest(manifests, "registry.ollama.ai", "library", "qwen3", "8b", _REAL_DIGEST)
    cmdline = f"llama-server --model /b/sha256-{_REAL_DIGEST}"
    assert oc.runner_pid_map(
        list_processes=lambda: [{"pid": 9, "cmdline": cmdline}, {"pid": 4, "cmdline": cmdline}],
        manifests_root=manifests,
    ) == {"qwen3:8b": (9, 4)}


def test_runner_pid_map_mmproj_digest_ignored(tmp_path):
    # A projector blob digest has no model-layer manifest entry, so it
    # never matches — only the model tag appears.
    manifests = tmp_path / "manifests"
    _write_manifest(manifests, "registry.ollama.ai", "library", "gemma3", "27b", _REAL_DIGEST)

    def fake_list_processes():
        return [{"pid": 7, "cmdline": (
            rf"llama-server.exe --model C:\x\blobs\sha256-{_REAL_DIGEST} "
            rf"--mmproj C:\x\blobs\sha256-{_MMPROJ_DIGEST}")}]

    assert oc.runner_pid_map(
        list_processes=fake_list_processes, manifests_root=manifests
    ) == {"gemma3:27b": (7,)}


def test_runner_pid_map_no_processes_returns_empty(tmp_path):
    manifests = tmp_path / "manifests"
    _write_manifest(manifests, "registry.ollama.ai", "library", "qwen3", "8b", _REAL_DIGEST)
    assert oc.runner_pid_map(list_processes=lambda: [], manifests_root=manifests) == {}


def test_runner_pid_map_missing_manifests_returns_empty(tmp_path):
    def fake_list_processes():
        return [{"pid": 1, "cmdline": rf"exe --model /b/sha256-{_REAL_DIGEST}"}]

    assert oc.runner_pid_map(
        list_processes=fake_list_processes, manifests_root=tmp_path / "nope"
    ) == {}


def test_runner_pid_map_list_processes_raises_returns_empty(tmp_path):
    def boom():
        raise RuntimeError("ps exploded")

    assert oc.runner_pid_map(list_processes=boom, manifests_root=tmp_path) == {}


def test_runner_pid_map_survives_a_spaced_quoted_model_path(tmp_path):
    # The original --model\s+(\S+) regex truncated at the first space in a
    # quoted path; digest-anywhere extraction must survive it.
    manifests = tmp_path / "manifests"
    _write_manifest(manifests, "registry.ollama.ai", "library", "qwen3", "8b", _REAL_DIGEST)

    def fake_list_processes():
        return [{"pid": 314, "cmdline": (
            r'"C:\Program Files\Ollama\llama-server.exe" --model '
            rf'"C:\Users\John Smith\.ollama\models\blobs\sha256-{_REAL_DIGEST}" --port 1')}]

    assert oc.runner_pid_map(
        list_processes=fake_list_processes, manifests_root=manifests
    ) == {"qwen3:8b": (314,)}


def test_runner_pid_map_ignores_a_runner_whose_digest_matches_no_tag(tmp_path):
    manifests = tmp_path / "manifests"
    _write_manifest(manifests, "registry.ollama.ai", "library", "qwen3", "8b", _REAL_DIGEST)

    def fake_list_processes():
        return [{"pid": 1, "cmdline": rf"llama-server.exe --model /b/sha256-{'b' * 64}"}]

    assert oc.runner_pid_map(
        list_processes=fake_list_processes, manifests_root=manifests
    ) == {}


# ------------------------------------------------- windows process listing


def test_windows_lists_llama_server_processes_with_cmdlines(monkeypatch):
    cmdline = rf"C:\Ollama\llama-server.exe --model C:\x\blobs\sha256-{_REAL_DIGEST}"
    _fake_winproc(monkeypatch,
                  {7: "llama-server.exe", 8: "ollama.exe", 9: "notepad.exe"},
                  {7: cmdline, 8: "ollama.exe serve"})
    assert oc._list_llama_server_processes_windows() == [
        {"pid": 7, "cmdline": cmdline}]


def test_windows_llama_server_name_matches_case_insensitively(monkeypatch):
    _fake_winproc(monkeypatch, {7: "LLAMA-Server.EXE"}, {7: "runner"})
    assert oc._list_llama_server_processes_windows() == [
        {"pid": 7, "cmdline": "runner"}]


def test_windows_runner_without_a_command_line_is_excluded(monkeypatch):
    _fake_winproc(monkeypatch, {7: "llama-server.exe", 8: "llama-server.exe"},
                  {8: "runner"})
    assert oc._list_llama_server_processes_windows() == [
        {"pid": 8, "cmdline": "runner"}]


def test_windows_listing_degrades_to_empty_on_oserror(monkeypatch):
    def fail():
        raise OSError("Windows process APIs are unavailable")

    monkeypatch.setattr(oc.winproc, "process_names", fail)
    assert oc._list_llama_server_processes_windows() == []


def test_list_llama_server_processes_dispatches_windows_without_timeout(monkeypatch):
    monkeypatch.setattr(oc.sys, "platform", "win32")
    monkeypatch.setattr(oc, "_list_llama_server_processes_windows",
                        lambda: [{"pid": 1, "cmdline": "x"}])
    assert oc._list_llama_server_processes() == [{"pid": 1, "cmdline": "x"}]


@pytest.mark.parametrize("name", ["ollama_llama_server.exe", "Llama-Server.EXE"])
def test_the_windows_lister_knows_every_runner_name(monkeypatch, name):
    """An older Ollama's runner lost its busy protection when only one was known."""
    _fake_winproc(monkeypatch, {5: name, 6: "ollama.exe"}, {5: "runner args", 6: "serve"})
    assert oc._list_llama_server_processes_windows() == [{"pid": 5, "cmdline": "runner args"}]


def test_the_posix_lister_knows_every_runner_name(monkeypatch):
    monkeypatch.setattr(oc, "run_capture", lambda cmd, timeout: (
        "  PID COMMAND\n"
        "    5 /tmp/ollama/runners/cuda/ollama_llama_server --model /b/x\n"
        "    6 /usr/lib/ollama/llama-server --model /b/y\n"
        "    7 /usr/bin/ollama serve\n"))
    assert [p["pid"] for p in oc._list_llama_server_processes_posix()] == [5, 6]
