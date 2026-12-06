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
        elif command[1] == "status":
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


def test_superlu_verification_preserves_objects_and_index(tmp_path, monkeypatch):
    source = tmp_path / "src/SuperLU"
    source.mkdir(parents=True)

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=source, text=True).strip()

    git("init", "--quiet")
    git("config", "core.autocrlf", "false")
    files = ["a.c", "b.c"]
    for name in [*files, "other.c"]:
        (source / name).write_bytes(f"original {name}\n2\n3\n4\n5\n6\n".encode())
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "commit", "--quiet", "--no-gpg-sign", "-m", "original")
    spec = {"directory": "SuperLU", "commit": git("rev-parse", "HEAD"),
            "scipy-version": "test", "scipy-patch-files": files}
    monkeypatch.setattr(native, "LOCK", {"sources": {"superlu": spec}})
    for name in files:
        path = source / name
        path.write_bytes(path.read_bytes().replace(b"original", b"corrected"))
    prefix = "scipy/sparse/linalg/_dsolve/SuperLU/"
    patch = native.scipy_patch(tmp_path)
    patch.parent.mkdir()
    patch.write_text(git("diff", f"--src-prefix=a/{prefix}", f"--dst-prefix=b/{prefix}") + "\n",
                     encoding="utf-8", newline="\n")

    def loose_object(oid):
        return source / ".git/objects" / oid[:2] / oid[2:]

    existing = loose_object(git("hash-object", "-w", "a.c"))
    absent = loose_object(git("hash-object", "b.c"))
    os.utime(existing, (1_600_000_000, 1_600_000_000))
    # An unchanged tracked file with a new timestamp can trigger an index refresh.
    os.utime(source / "other.c", (1_600_000_000, 1_600_000_000))
    index = source / ".git/index"
    original_index = index.read_bytes()
    original_times = existing.stat().st_mtime_ns, index.stat().st_mtime_ns
    assert not absent.exists()
    native.verify_sources(tmp_path)

    for name in ("a.c", "other.c"):
        path = source / name
        corrected = path.read_bytes()
        path.write_bytes(corrected + b"extra edit\n")
        with pytest.raises(RuntimeError, match="Command failed"):
            native.verify_sources(tmp_path)
        path.write_bytes(corrected)
    assert (existing.stat().st_mtime_ns, index.stat().st_mtime_ns) == original_times
    assert index.read_bytes() == original_index
    assert not absent.exists()
