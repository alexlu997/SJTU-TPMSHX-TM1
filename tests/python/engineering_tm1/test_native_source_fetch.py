"""Check locked native sources during fetch and patch verification."""
import os
from pathlib import Path
import subprocess

import pytest

from engineering.scripts import build_native_dependencies as native


OVERLOAD = "fatal: remote error: GitLab is currently unable to handle this request due to load (ID test)"
RETRY_ERRORS = (
    OVERLOAD,
    "error: RPC failed; HTTP 503 curl 22 The requested URL returned error: 503",
    "fatal: unable to access 'https://eigen.googlesource.com/mirror/': The requested URL returned error: 503",
)


@pytest.fixture
def source_fetch(tmp_path, monkeypatch):
    spec = dict(repository="https://gitlab.com/libeigen/eigen.git",
                commit="fixed-revision", directory="Eigen-test")
    monkeypatch.setattr(native, "LOCK", {"sources": {"eigen": spec}})
    cache = tmp_path / "cache"
    source = cache / "src" / spec["directory"]
    state = dict(ready=False, revision=spec["commit"], errors=[], fetches=[], commands=[], dirty="")
    delays = []
    monkeypatch.setattr(native.time, "sleep", delays.append)

    def process(command, **kwargs):
        state["commands"].append(command)
        code, output = 0, ""
        if command[1] == "init":
            (Path(command[2]) / ".git").mkdir()
        elif command[1] == "remote":
            pass
        elif command[1] == "rev-parse":
            code, output = (0, state["revision"] + "\n") if state["ready"] else (1, "")
        elif "ls-files" in command:
            output = state["dirty"]
        elif command[1] == "fetch":
            state["fetches"].append(command)
            if state["errors"]:
                code, output = 128, state["errors"].pop(0)
        elif command[1] == "checkout":
            state["ready"] = True
            (source / "Eigen").mkdir()
            (source / "Eigen/SparseLU").write_text("fixed header\n")
        else:
            raise AssertionError(command)
        return subprocess.CompletedProcess(command, code, output)

    monkeypatch.setattr(native.subprocess, "run", process)
    monkeypatch.setattr(native, "_verify_checkout", lambda *args: False)
    return cache, source, spec, state, delays


@pytest.mark.parametrize("fetch_error", RETRY_ERRORS)
def test_load_retry_preserves_logs_and_reuses_completed_source(source_fetch, fetch_error):
    cache, source, spec, state, delays = source_fetch
    state["errors"] = [fetch_error, fetch_error]
    native.fetch_eigen(cache)
    assert delays == [10, 20]
    assert state["fetches"] == [["git", "fetch", "--depth", "1", spec["repository"], spec["commit"]]] * 3
    log = (cache / "logs/fetch-eigen.log").read_text()
    assert log.count(fetch_error) == 2 and log.count("exit=128") == 2
    assert (source / "Eigen/SparseLU").read_text() == "fixed header\n"
    native.fetch_eigen(cache)
    assert len(state["fetches"]) == 3


@pytest.mark.parametrize("fetch_error", RETRY_ERRORS)
def test_retry_limit_leaves_a_checkout_that_the_next_call_can_resume(source_fetch, fetch_error):
    cache, source, _, state, delays = source_fetch
    state["errors"] = [fetch_error] * 5
    with pytest.raises(RuntimeError, match="GitLab is currently unable|The requested URL returned error: 503"):
        native.fetch_eigen(cache)
    assert delays == [10, 20, 40, 80]
    assert (source / ".git").is_dir() and not state["ready"]
    assert (cache / "logs/fetch-eigen.log").read_text().count(fetch_error) == 5
    native.fetch_eigen(cache)
    assert len(state["fetches"]) == 6 and state["ready"]
    assert sum(command[1] == "init" for command in state["commands"]) == 1


def test_other_fetch_errors_are_not_retried(source_fetch):
    cache, _, _, state, delays = source_fetch
    state["errors"] = ["fatal: authentication failed"]
    with pytest.raises(RuntimeError, match="authentication failed"):
        native.fetch_eigen(cache)
    assert len(state["fetches"]) == 1 and not delays
    assert not state["ready"]


def test_wrong_source_revision_is_not_replaced(source_fetch):
    cache, source, _, state, _ = source_fetch
    (source / ".git").mkdir(parents=True)
    state.update(ready=True, revision="different-revision")
    with pytest.raises(RuntimeError, match="source commit differs from the lock"):
        native.fetch_eigen(cache)
    assert not state["fetches"] and state["revision"] == "different-revision"


def test_incomplete_source_with_local_files_is_not_reset(source_fetch):
    cache, source, _, state, _ = source_fetch
    (source / ".git").mkdir(parents=True)
    local = source / "local.txt"
    local.write_text("keep this file\n")
    state["dirty"] = "?? local.txt\n"
    with pytest.raises(RuntimeError, match="contains local changes"):
        native.fetch_eigen(cache)
    assert not state["fetches"]
    assert local.read_text() == "keep this file\n"


def _git(directory, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.check_output(["git", "-c", "core.fsmonitor=false", *args],
                                   cwd=directory, env=env, text=True).strip()


def _snapshot(directory):
    return {p.relative_to(directory): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
            for p in [directory, *directory.rglob("*")]}


@pytest.fixture
def locked_checkout(tmp_path, monkeypatch):
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "--quiet")
    _git(upstream, "config", "core.autocrlf", "false")
    (upstream / "Eigen").mkdir()
    (upstream / "Eigen/SparseLU").write_bytes(b"header\n")
    (upstream / "Eigen/.gitignore").write_bytes(b"/nested.output\n")
    (upstream / ".gitignore").write_bytes(b"*.generated\n")
    (upstream / ".gitattributes").write_bytes(b"*.c filter=local diff=local\n")
    for name in ("a.c", "b.c", "other.c"):
        (upstream / name).write_bytes(f"original {name}\n2\n3\n4\n5\n6\n".encode())
    _git(upstream, "add", ".")
    _git(upstream, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
         "commit", "--quiet", "--no-gpg-sign", "-m", "original")
    spec = {"directory": "dependency", "repository": upstream.as_uri(), "commit": _git(upstream, "rev-parse", "HEAD"),
            "scipy-version": "test", "scipy-patch-files": ["a.c", "b.c"]}
    monkeypatch.setattr(native, "LOCK", {"sources": {"superlu": spec}})
    source = native.fetch_source(tmp_path, "superlu")
    assert _git(source, "rev-parse", "--is-shallow-repository") == "true"
    assert (source / ".git/HEAD").read_text().strip() == spec["commit"]
    return source, spec


def test_superlu_verification_preserves_objects_and_index(tmp_path, monkeypatch, locked_checkout):
    source, spec = locked_checkout
    _git(source, "config", "core.autocrlf", "true")
    for name in spec["scipy-patch-files"]:
        path = source / name
        data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"original", b"corrected")
        path.write_bytes(data.replace(b"\n", b"\r\n"))
    prefix = "scipy/sparse/linalg/_dsolve/SuperLU/"
    patch = native.scipy_patch(tmp_path)
    patch.parent.mkdir()
    patch.write_text(_git(source, "diff", f"--src-prefix=a/{prefix}", f"--dst-prefix=b/{prefix}") + "\n",
                     encoding="utf-8", newline="\n")
    _git(source, "restore", "--worktree", "--", *spec["scipy-patch-files"])
    native.verify_sources(tmp_path)
    native.apply_lu_patch(tmp_path)
    for name in spec["scipy-patch-files"]:
        assert (source / name).read_bytes().startswith(f"corrected {name}\r\n".encode())

    oid = _git(source, "hash-object", "-w", "a.c")
    stored = source / ".git/objects" / oid[:2] / oid[2:]
    for target in (stored, source / ".git/index", source / "other.c"):
        os.utime(target, (1_600_000_000, 1_600_000_000))

    # Each configured helper records a call, including a server-side hook during a local clone.
    calls = tmp_path / "helper-calls"
    hook = tmp_path / "helper.sh"
    hook.write_text('#!/bin/sh\nprintf called >> "$TM1_HELPER_CALLS"\nexit 1\n',
                    encoding="utf-8", newline="\n")
    hook.chmod(0o755)
    for key in ("core.fsmonitor", "diff.external", "diff.local.textconv", "filter.local.clean"):
        _git(source, "config", key, hook.as_posix())
    _git(source, "config", "core.splitIndex", "true")
    home = tmp_path / "home"
    home.mkdir()
    _git(source, "config", "--file", home / ".gitconfig", "uploadpack.packObjectsHook", hook.as_posix())
    excludes = home / "user-ignore"
    excludes.write_bytes(b"extra.txt\n")
    _git(source, "config", "--file", home / ".gitconfig", "core.excludesFile", excludes.as_posix())
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("TM1_HELPER_CALLS", str(calls))
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "wrong.git"))
    monkeypatch.setenv("GIT_OBJECT_DIRECTORY", str(source / ".git/objects"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(tmp_path / "caller-index"))
    monkeypatch.setenv("GIT_EXTERNAL_DIFF", str(hook))

    def verify(error=None):
        before = _snapshot(source)
        if error:
            with pytest.raises(RuntimeError, match=error):
                native.verify_sources(tmp_path)
        else:
            native.verify_sources(tmp_path)
            native.apply_lu_patch(tmp_path)
        assert _snapshot(source) == before
        assert not list((tmp_path / "build").iterdir())
        assert not calls.exists()
        assert not (tmp_path / "caller-index").exists()

    generated = source / "header.generated"
    generated.write_bytes(b"generated header\n")
    (source / "Eigen/nested.output").write_bytes(b"generated output\n")
    verify()
    for name in ("a.c", "other.c"):
        path = source / name
        corrected = path.read_bytes()
        path.write_bytes(corrected + b"extra edit\r\n")
        verify(name)
        path.write_bytes(corrected)
    (source / "extra.txt").write_bytes(b"unapproved\n")
    verify("extra.txt")
    (source / "extra.txt").unlink()
    local_rules = source / "local"
    local_rules.mkdir()
    (local_rules / ".gitignore").write_bytes(b"*\n")
    (local_rules / "extra.c").write_bytes(b"extra\n")
    verify("extra.c")
    _git(source, "add", "--force", "header.generated")
    generated.unlink()
    verify("header.generated")


def test_fetched_eigen_checks_all_files_without_changing_the_index(tmp_path, monkeypatch, locked_checkout):
    source, spec = locked_checkout
    monkeypatch.setattr(native, "LOCK", {"sources": {"eigen": spec}})
    for path in (source / ".git/index", source / "Eigen/SparseLU"):
        os.utime(path, (1_600_000_000, 1_600_000_000))
    before = _snapshot(source)
    native.fetch_eigen(tmp_path)
    assert _snapshot(source) == before
    (source / "extra.c").write_bytes(b"extra\n")
    before = _snapshot(source)
    with pytest.raises(RuntimeError, match="extra.c"):
        native.verify_sources(tmp_path)
    assert _snapshot(source) == before


def test_locked_submodule_uses_private_metadata(tmp_path, monkeypatch, locked_checkout):
    _, spec = locked_checkout
    parent = tmp_path / "src/parent"
    parent.mkdir()
    _git(parent, "init", "--quiet")
    _git(parent, "-c", "protocol.file.allow=always", "submodule", "add", "--quiet", spec["repository"], "deps/headers")
    _git(parent, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
         "commit", "--quiet", "--no-gpg-sign", "-m", "pin headers")
    module = parent / "deps/headers"
    assert (module / ".git").is_file()
    parent_spec = {
        "directory": "parent",
        "commit": _git(parent, "rev-parse", "HEAD"),
        "submodules": [{"path": "deps/headers", "commit": spec["commit"]}],
    }
    monkeypatch.setattr(native, "LOCK", {"sources": {"parent": parent_spec}})

    before = _snapshot(parent)
    native.verify_sources(tmp_path)
    assert _snapshot(parent) == before
    (module / "a.c").write_bytes(b"changed header input\n")
    before = _snapshot(parent)
    with pytest.raises(RuntimeError, match="a.c"):
        native.verify_sources(tmp_path)
    assert _snapshot(parent) == before
