"""Explicitly fetch, build, verify, or publish the locked native libraries.

No package installation, production binding, system PATH change or runtime
download. Run with the interpreter recorded on the first line of .venv-path.
The build command is offline; only fetch commands use the network.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import filecmp
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

if __package__:
    from . import build_coolprop
else:  # Script execution puts this directory first on sys.path.
    import build_coolprop


ROOT = Path(__file__).resolve().parents[2]
LOCK = tomllib.loads((ROOT / "engineering/native_build/dependencies-lock.toml").read_text())
PREPARATION_CALLERS = (
    "preparation_kernel_smoke",
    "preparation_case_smoke",
    "preparation_case_3d_smoke",
    "quick_prepare_smoke",
)
# Published images and their build records, in publication order.
PUBLISHED_LIBRARIES = (("solver", "build.json"), ("geometry", "geometry-build.json"),
                       ("preparation", "preparation-build.json"), ("result", "result-build.json"))
# Each nanobind extension stage has its source folder and the languages of its recorded targets.
EXTENSIONS = {
    "solver": ("native/solver", {"tpmshx_solver_stage": {"CXX"}, "_tm1_solver": {"CXX"}}),
    "geometry": ("native/geometry", {"tpmshx_grid": {"CXX"}, "tpmshx_xy_fitpack": {"C"}, "tpmshx_fields": {"CXX"},
                                     "tpmshx_geometry": {"CXX"}, "_tm1_geometry": {"CXX"}}),
    "preparation": ("native/preprocess", {"tpmshx_preparation": {"CXX"},
                                          "_tm1_preparation": {"CXX"}}),
    "result": ("native/postprocess", {"tpmshx_result": {"CXX"}, "_tm1_result": {"CXX"}}),
}


def run(command: list[str | Path], log: Path, *, cwd: Path = ROOT,
        input_text: str | None = None, env: dict[str, str] | None = None,
        accepted_codes: tuple[int, ...] = (0,)) -> str:
    """Preserve complete command output, including failures, in the cache."""
    command = [str(arg) for arg in command]
    print(subprocess.list2cmdline(command), flush=True)
    result = subprocess.run(command, cwd=cwd, input=input_text, text=True, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        stream.write(subprocess.list2cmdline(command) + "\n" + result.stdout)
        stream.write(f"\nexit={result.returncode}\n")
    if result.returncode not in accepted_codes:
        raise RuntimeError(f"Command failed ({result.returncode}); see {log}\n{result.stdout[-4000:]}")
    return result.stdout


def stage_native_notices(root: Path, destination: Path) -> list[Path]:
    """Copy the native notices and keep links between distributed files valid."""
    entries = [line.split("\t") for line in (root / "engineering/native_build/notice-files.tsv")
               .read_text(encoding="utf-8").splitlines()]
    for source, installed in entries:
        path = root / source
        target = destination / installed
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix != ".md":
            shutil.copyfile(path, target)
            continue
        document = path.read_text(encoding="utf-8")
        for other, packaged in entries:
            old = os.path.relpath(root / other, path.parent).replace(os.sep, "/")
            new = os.path.relpath(destination / packaged, target.parent).replace(os.sep, "/")
            document = document.replace(f"]({old})", f"]({new})").replace(f"]({old}#", f"]({new}#")
        target.write_text(document, encoding="utf-8")
    return [destination / installed for _, installed in entries]


def platform_name() -> str:
    machine = platform.machine().lower()
    if sys.platform == "darwin" and machine == "arm64":
        return "macos-arm64"
    if sys.platform == "win32" and machine in {"amd64", "x86_64"}:
        return "windows-x64"
    if sys.platform == "linux" and machine in {"amd64", "x86_64"}:
        return "linux-x86_64"
    raise RuntimeError("Native builds support macOS arm64, Windows x64, and the Linux x86_64 result component")


def require_component(host: str, component: str) -> None:
    if host == "linux-x86_64" and component != "result":
        raise RuntimeError("Linux x86_64 supports only --component result")


def shared_library_name(host: str, component: str) -> str:
    if host == "windows-x64":
        return f"tpmshx_{component}_shared.dll"
    suffix = ".so" if host == "linux-x86_64" else ".dylib"
    return f"libtpmshx_{component}_shared{suffix}"


def image_name(host: str, component: str) -> str:
    if component in EXTENSIONS:
        return f"_tm1_{component}" + (".pyd" if host == "windows-x64" else ".abi3.so")
    return shared_library_name(host, component)


def configured_python() -> Path:
    lines = (ROOT / ".venv-path").read_text(encoding="utf-8-sig").splitlines()
    python = Path(lines[0].strip()) if lines else Path()
    if not python.is_absolute() or not python.is_file():
        raise RuntimeError(".venv-path must name an existing absolute interpreter")
    if os.path.normcase(os.path.abspath(sys.executable)) != os.path.normcase(str(python)):
        raise RuntimeError(f"Run this script with the configured interpreter: {python}")
    return python


def download(url: str, target: Path) -> None:
    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".partial")
    print(f"Download {url}", flush=True)
    with urllib.request.urlopen(url, timeout=120) as source, partial.open("wb") as output:
        shutil.copyfileobj(source, output)
    partial.replace(target)


def _git_environment(directory: Path) -> dict[str, str]:
    """Select this checkout independently of the caller's Git repository."""
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    env.update(GIT_OPTIONAL_LOCKS="0", GIT_CEILING_DIRECTORIES=str(directory.resolve().parent))
    return env


def scipy_patch(cache: Path) -> Path:
    version = LOCK["sources"]["superlu"]["scipy-version"]
    return cache / "downloads" / f"scipy-{version}-superlu-changes.patch"


def _verify_checkout(cache: Path, source: Path, commit: str, log: Path, *,
                     superlu: bool = False, require_correction: bool = False) -> bool:
    """Compare the complete working file tree in a private repository. Return true for corrected SuperLU."""
    build = cache / "build"
    build.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="verify-source-", dir=build) as temporary:
        private = Path(temporary).resolve()
        snapshot = private / "source"
        shutil.copytree(source, snapshot, symlinks=True)
        metadata = snapshot / ".git"
        if metadata.is_file():
            # Resolve a submodule's Git directory before making its private copy.
            original = source / metadata.read_text(encoding="utf-8").removeprefix("gitdir: ").strip()
            metadata = Path(shutil.copytree(original.resolve(), private / "module.git", symlinks=True))
            # The copied core.worktree path refers to the original parent checkout.
            run(["git", "config", "--file", metadata / "config", "--unset-all", "core.worktree"],
                log, cwd=private, env=_git_environment(private), accepted_codes=(0, 5))
        read_env = _git_environment(snapshot)
        source_git = ["git", f"--git-dir={metadata}"]
        checkout_options = []
        for key, default in (("core.autocrlf", "false"), ("core.eol", "native"),
                             ("core.filemode", "true"), ("core.symlinks", "true")):
            value = run([*source_git, "config", "--default", default, "--get", key],
                        log, cwd=private, env=read_env).strip()
            checkout_options.extend(["-c", f"{key}={value}"])

        # Only checkout rules for line endings and file modes apply to the private comparison.
        env = {**_git_environment(private), "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
               "GIT_ATTR_NOSYSTEM": "1"}
        repository = private / "expected.git"
        run(["git", "clone", "--bare", "--no-local", "--depth=1", "--", metadata, repository],
            log, cwd=private, env=env)
        git = ["git", "-c", f"core.attributesFile={os.devnull}", "-c", f"core.excludesFile={os.devnull}",
               *checkout_options, f"--git-dir={repository}"]

        def check(*args: str | Path, work_tree: Path = snapshot, input_text: str | None = None,
                  accepted_codes: tuple[int, ...] = (0,)) -> str:
            return run([*git, f"--work-tree={work_tree}", *args], log, cwd=work_tree, env=env,
                       input_text=input_text, accepted_codes=accepted_codes)

        actual_commit = check("rev-parse", "HEAD").strip()
        if actual_commit != commit:
            raise RuntimeError(f"{source.name}: source commit differs from the lock")

        # The copied index also records forced additions of ignored files and staged-only additions.
        for index in [metadata / "index", *metadata.glob("sharedindex.*")]:
            shutil.copyfile(index, repository / index.name)
        check("diff-index", "--cached", "--no-renames", "--diff-filter=A", "--name-status", "--exit-code", "HEAD", "--")
        (repository / "index").unlink()
        check("read-tree", "HEAD")
        others = check("ls-files", "--others", "-z")
        if others:
            # Only the lock's .gitignore files define generated outputs on a previously built checkout.
            rules = private / "ignore-rules"
            rules.mkdir()
            files = check("ls-files", "-z", "--", ":(glob)**/.gitignore")
            if files:
                check("checkout-index", f"--prefix={rules.as_posix()}/", "-z", "--stdin", input_text=files)
            ignored = check("check-ignore", "--no-index", "-z", "--stdin", work_tree=rules,
                            input_text=others, accepted_codes=(0, 1))
            extras = sorted(set(others.split("\0")) - set(ignored.split("\0")))
            if extras:
                raise RuntimeError(f"{source.name}: extra source files: {', '.join(extras)}")
        pristine = check("rev-parse", "HEAD^{tree}").strip()
        check("add", "--update", "--", ".")
        actual = check("write-tree").strip()
        if actual == pristine and not require_correction:
            return False
        expected = pristine
        if superlu:
            check("read-tree", "HEAD")
            files = LOCK["sources"]["superlu"]["scipy-patch-files"]
            check("apply", "--cached", "-p6", *[f"--include={name}" for name in files], scipy_patch(cache).resolve())
            expected = check("write-tree").strip()
        check("diff-tree", "--no-renames", "--no-commit-id", "--name-status", "--exit-code", "-r", expected, actual)
        return superlu


def verify_sources(cache: Path, *, models_only: bool = False) -> None:
    for name, spec in LOCK["sources"].items():
        if models_only and name != "coolprop" and "cpm-name" not in spec:
            continue
        source = cache / "src" / spec["directory"]
        log = cache / "logs" / f"verify-source-{name}.log"
        _verify_checkout(cache, source, spec["commit"], log, superlu=name == "superlu")
        for module in spec.get("submodules", []):
            _verify_checkout(cache, source / module["path"], module["commit"], log)


def verify_lu_patch(cache: Path) -> None:
    """Require the locked source with precisely the selected correction."""
    spec = LOCK["sources"]["superlu"]
    _verify_checkout(cache, cache / "src" / spec["directory"], spec["commit"],
                     cache / "logs/verify-superlu-corrections.log", superlu=True, require_correction=True)


def apply_lu_patch(cache: Path) -> None:
    spec = LOCK["sources"]["superlu"]
    source = cache / "src" / spec["directory"]
    log = cache / "logs" / "patch-superlu.log"
    patch = scipy_patch(cache)
    if not patch.is_file():
        raise RuntimeError("Missing locked SciPy correction; run fetch first")
    if _verify_checkout(cache, source, spec["commit"], log, superlu=True):
        return
    command = ["git", "apply", "-p6", *[f"--include={name}" for name in spec["scipy-patch-files"]]]
    env = _git_environment(source)
    run([*command, "--check", patch.resolve()], log, cwd=source, env=env)
    run([*command, patch.resolve()], log, cwd=source, env=env)
    verify_lu_patch(cache)


def fetch_source(cache: Path, name: str) -> Path:
    spec = LOCK["sources"][name]
    source = cache / "src" / spec["directory"]
    log = cache / "logs" / f"fetch-{name}.log"
    env = _git_environment(source)
    if not (source / ".git").exists():
        source.mkdir(parents=True, exist_ok=True)
        run(["git", "init", source], log, env=env)
        run(["git", "remote", "add", "origin", spec["repository"]], log, cwd=source, env=env)
    # A failed fetch leaves an initialized repository without HEAD.
    head = subprocess.run(["git", "rev-parse", "--verify", "--quiet", "HEAD"], cwd=source, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if head.returncode == 1:
        if (any(path.name != ".git" for path in source.iterdir())
                or run(["git", "-c", "core.fsmonitor=false", "ls-files", "--cached"], log, cwd=source, env=env).strip()):
            raise RuntimeError(f"Incomplete {name} source contains local changes")
        for attempt in range(5):
            try:
                run(["git", "fetch", "--depth", "1", spec["repository"], spec["commit"]], log, cwd=source, env=env)
                break
            except RuntimeError as error:
                busy = ("GitLab is currently unable to handle this request due to load" in str(error)
                        or "The requested URL returned error: 503" in str(error))
                if attempt == 4 or not busy:
                    raise
                delay = 10 * 2**attempt
                print(f"Source server is busy; retry the fixed {name} fetch in {delay} seconds", flush=True)
                time.sleep(delay)
        run(["git", "checkout", "--detach", spec["commit"]], log, cwd=source, env=env)
    actual = run(["git", "rev-parse", "HEAD"], log, cwd=source, env=env).strip()
    if actual != spec["commit"]:
        raise RuntimeError(f"{name}: source commit differs from the lock")
    return source


def fetch_eigen(cache: Path) -> None:
    """Fetch only the fixed headers used by the EOS-free thermal library."""
    source = fetch_source(cache, "eigen")
    log = cache / "logs" / "fetch-eigen.log"
    _verify_checkout(cache, source, LOCK["sources"]["eigen"]["commit"], log)
    if not (source / "Eigen/SparseLU").is_file():
        raise RuntimeError("Locked Eigen/SparseLU header is missing")


def fetch(cache: Path, host: str) -> None:
    require_component(host, "all")
    for name in LOCK["sources"]:
        fetch_source(cache, name)
    verify_sources(cache)
    superlu = LOCK["sources"]["superlu"]
    download(superlu["scipy-patch-url"], scipy_patch(cache))
    download(superlu["scipy-readme-url"],
             cache / "downloads" / f"scipy-{superlu['scipy-version']}-superlu-README")
    apply_lu_patch(cache)
    fetch_cmake(cache, host)
    fetch_nanobind(cache)


def fetch_cmake(cache: Path, host: str) -> None:
    """Fetch only the existing locked CMake tool, without solver sources."""
    spec = LOCK["cmake"][host]
    archive = cache / "downloads" / spec["url"].rsplit("/", 1)[1]
    download(spec["url"], archive)
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != spec["sha256"]:
        raise RuntimeError(f"CMake archive differs from the official SHA-256: {archive}")
    tools = cache / "tools"
    if not (tools / spec["executable"]).is_file():
        tools.mkdir(parents=True, exist_ok=True)
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as bundle:
                for name in bundle.namelist():
                    if not (tools / name).resolve().is_relative_to(tools):
                        raise RuntimeError("Unsafe path in CMake archive")
                bundle.extractall(tools)
        else:
            with tarfile.open(archive) as bundle:
                bundle.extractall(tools, filter="data")


def fetch_nanobind(cache: Path) -> None:
    """Check the source archive before extraction into the native build cache."""
    spec = LOCK["archives"]["nanobind"]
    archive = cache / "downloads" / spec["url"].rsplit("/", 1)[1]
    download(spec["url"], archive)
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
            raise RuntimeError(f"nanobind archive differs from its locked SHA-256: {archive}")
    directory = "nanobind-" + spec["version"]
    sources = cache / "src"
    sources.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as bundle:
        members = bundle.getmembers()
        files = {Path(item.name) for item in members if item.isfile()}
        if any(not Path(item.name).is_relative_to(directory) or ".." in Path(item.name).parts
               for item in members):
            raise RuntimeError("Unexpected path in the nanobind source archive")
        if any(path.suffix.lower() in {".so", ".pyd", ".dll", ".dylib", ".a", ".lib"} for path in files):
            raise RuntimeError("Compiled binary in the nanobind source archive")
        for required in ("LICENSE", "ext/robin_map/LICENSE", "cmake/nanobind-config.cmake"):
            if Path(directory, required) not in files:
                raise RuntimeError(f"Missing nanobind source or license file: {required}")
        if not (sources / directory).is_dir():
            with tempfile.TemporaryDirectory(dir=sources) as temporary:
                bundle.extractall(temporary, filter="data")
                (Path(temporary) / directory).replace(sources / directory)


def cmake_path(cache: Path, host: str) -> Path:
    executable = cache / "tools" / LOCK["cmake"][host]["executable"]
    if not executable.is_file():
        raise RuntimeError("Locked portable CMake is missing; run fetch-cmake first")
    return executable


def check_environment(cache: Path, python: Path, lock: Path) -> None:
    log = cache / "logs" / "environment.log"
    run([python, "-m", "tm1.development.runs.tools.check_locked_environment", lock], log)
    run([python, "-m", "pip", "check"], log)


def coolprop_build_dir(cache: Path, host: str, role: str) -> Path:
    return build_coolprop.coolprop_build_dir(cache, host, role)


def coolprop_library(cache: Path, host: str, role: str) -> Path:
    return build_coolprop.coolprop_library(cache, host, role)


def _request_build_metadata(build_dir: Path) -> None:
    build_coolprop.request_build_metadata(build_dir)


def _record_coolprop_build(cache: Path, host: str, role: str) -> None:
    build_coolprop.record_coolprop_build(cache, host, role, LOCK)


def coolprop_build_record(cache: Path, host: str, role: str) -> dict:
    record = build_coolprop.coolprop_build_record(cache, host, role, LOCK)
    if host == "windows-x64":
        expected_generator = LOCK["cmake"][host]["generator"]
        cmake_cache = record.get("sdk", {}).get("cmake_cache", {})
        actual_generator = cmake_cache.get("CMAKE_GENERATOR") if isinstance(cmake_cache, dict) else None
        if actual_generator != expected_generator:
            raise RuntimeError(
                f"CoolProp build record generator {actual_generator!r} differs from locked generator "
                f"{expected_generator!r}: {record['record_source']}"
            )
    return record


def build(cache: Path, host: str, python: Path, lock: Path, component: str) -> None:
    require_component(host, component)
    check_environment(cache, python, lock)
    if component in {"geometry", "result"}:
        build_extension(cache, host, python, component)
        return
    if component == "preparation":
        verify_sources(cache, models_only=True)
    else:
        verify_sources(cache)
    if component != "preparation":
        apply_lu_patch(cache)
    cmake = cmake_path(cache, host)
    generator = ["-G", LOCK["cmake"][host]["generator"]]
    if host == "windows-x64":
        generator += ["-A", "x64"]
    if component in {"all", "coolprop"}:
        build_coolprop.build_archives(cache, host, python, cmake, LOCK, run,
                                      request_metadata=_request_build_metadata, record=_record_coolprop_build)
    if component in {"all", "pilot", "preparation"}:
        generated = cache / "generated"
        run([python, "-m", "engineering.scripts.generate_native_model_coefficients", "--output",
             generated / "tpmshx/model_coefficients.hpp", "--df-output",
             generated / "tpmshx/preparation_df_data.hpp"], cache / "logs" / "generate-model-coefficients.log")
        names = ("preparation",) if component == "preparation" else ("pilot", "preparation")
        for build_name in names:
            role = "preparation" if build_name == "preparation" else "solver"
            library = coolprop_library(cache, host, role)
            coolprop_build_record(cache, host, role)
            build_dir = cache / "build" / f"{build_name}-{host}"
            options = [f"-DTPMSHX_NATIVE_DEPS_ROOT={cache}", f"-DTPMSHX_COOLPROP_LIBRARY={library}",
                       f"-DTPMSHX_MODEL_INCLUDE_DIR={generated}",
                       "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"]
            if host == "macos-arm64":
                options += ["-DCMAKE_OSX_ARCHITECTURES=arm64"]
            if build_name in {"pilot", "preparation"}:
                _request_build_metadata(build_dir)
                nanobind = cache / "src" / ("nanobind-" + LOCK["archives"]["nanobind"]["version"]) / "cmake"
                options += [f"-DPython_EXECUTABLE={python}", f"-Dnanobind_DIR={nanobind}"]
            source = "preprocess" if build_name == "preparation" else "solver"
            run([cmake, "-S", ROOT / "native" / source, "-B", build_dir,
                 *generator, *options], cache / "logs" / f"configure-{build_name}-{host}.log")
            command = [cmake, "--build", build_dir, "--config", "Release", "--parallel", "2"]
            if build_name == "preparation" and component != "preparation":
                command += ["--target", "_tm1_preparation", *PREPARATION_CALLERS]
            run(command, cache / "logs" / f"build-{build_name}-{host}.log")
            if build_name == "pilot":
                record_extension_build(cache, host, "solver")
            elif build_name == "preparation":
                record_extension_build(cache, host, "preparation")
    if component == "all":
        for stage in ("geometry", "result"):
            build_extension(cache, host, python, stage)


def build_extension(cache: Path, host: str, python: Path, stage: str) -> None:
    """Build one nanobind extension stage in its own build folder."""
    cmake = cmake_path(cache, host)
    build_dir = cache / "build" / f"{stage}-{host}"
    generator = ["-G", LOCK["cmake"][host]["generator"]]
    nanobind = cache / "src" / ("nanobind-" + LOCK["archives"]["nanobind"]["version"]) / "cmake"
    options = ["-DCMAKE_BUILD_TYPE=Release",
               f"-DPython_EXECUTABLE={python}", f"-Dnanobind_DIR={nanobind}"]
    if stage == "geometry":
        generated = cache / "generated"
        run([python, "-m", "engineering.scripts.generate_native_model_coefficients", "--output",
             generated / "tpmshx/model_coefficients.hpp"], cache / "logs" / "generate-model-coefficients.log")
        options += [f"-DTPMSHX_MODEL_INCLUDE_DIR={generated}", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"]
    if host == "windows-x64":
        generator += ["-A", "x64"]
    elif host == "macos-arm64":
        options += ["-DCMAKE_OSX_ARCHITECTURES=arm64"]
    _request_build_metadata(build_dir)
    run([cmake, "-S", ROOT / EXTENSIONS[stage][0], "-B", build_dir,
         *generator, *options], cache / "logs" / f"configure-{stage}-{host}.log")
    run([cmake, "--build", build_dir, "--config", "Release", "--parallel", "2"],
        cache / "logs" / f"build-{stage}-{host}.log")
    record_extension_build(cache, host, stage)


def record_extension_build(cache: Path, host: str, stage: str) -> None:
    """Record the compiler, options and artifacts from the actual extension build."""
    build_name = "pilot" if stage == "solver" else stage
    build_dir = cache / "build" / f"{build_name}-{host}"
    library = build_dir / image_name(host, stage)
    module = f"_tm1_{stage}"
    if not library.is_file():
        raise RuntimeError(f"{stage} build did not produce {library}")
    reply = build_dir / ".cmake/api/v1/reply"
    indices = list(reply.glob("index-*.json"))
    if not indices:
        raise RuntimeError(f"Missing actual {stage} CMake metadata: {reply}")
    index_path = max(indices, key=lambda path: path.stat().st_mtime_ns)
    index = json.loads(index_path.read_text(encoding="utf-8"))
    objects = {}
    for kind in ("codemodel", "toolchains"):
        descriptor, = (item for item in index["objects"] if item["kind"] == kind)
        objects[kind] = json.loads((reply / descriptor["jsonFile"]).read_text(encoding="utf-8"))
    configuration, = (item for item in objects["codemodel"]["configurations"] if item["name"] == "Release")
    targets = {}
    for name, languages in EXTENSIONS[stage][1].items():
        reference, = (item for item in configuration["targets"] if item["name"] == name)
        target = json.loads((reply / reference["jsonFile"]).read_text(encoding="utf-8"))
        groups = target["compileGroups"]
        if {item["language"] for item in groups} != languages or any(
                not item.get("compileCommandFragments") for item in groups):
            raise RuntimeError(f"{stage} metadata omitted required compilation options or languages for {name}: {sorted(languages)}")
        if name == module:
            for source in target["sources"]:
                if "compileGroupIndex" not in source:
                    if source.get("isGenerated") and not Path(source["path"]).suffix.lower() in {".c", ".cpp", ".cxx", ".cc"}:
                        continue
                    raise RuntimeError(f"Missing compile group for {source['path']}")
                definitions = {item["define"] for item in groups[source["compileGroupIndex"]].get("defines", [])}
                limited = {item for item in definitions if item.startswith("Py_LIMITED_API=")}
                if limited != {"Py_LIMITED_API=0x030C0000"}:
                    raise RuntimeError(f"Missing Python 3.12 stable ABI for {source['path']}: {limited}")
        targets[name] = dict(compile_groups=groups, sources=target["sources"],
                             artifacts=target.get("artifacts", []), link=target.get("link"))
    if not any((build_dir / item["path"]).resolve() == library.resolve()
               for item in targets[module]["artifacts"]):
        raise RuntimeError(f"{stage} CMake artifact differs from the built image")
    cache_values = {}
    for line in (build_dir / "CMakeCache.txt").read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"(CMAKE_[A-Z0-9_]+):[^=]+=(.*)", line)
        if match and (match[1].startswith(("CMAKE_C_FLAGS", "CMAKE_CXX_FLAGS", "CMAKE_OSX_", "CMAKE_VS_"))
                      or match[1] in ("CMAKE_SYSTEM_VERSION", "CMAKE_MSVC_RUNTIME_LIBRARY", "CMAKE_GENERATOR")):
            cache_values[match[1]] = match[2]
    sdk = dict(cmake_cache=cache_values)
    if host == "macos-arm64":
        settings = []
        for toolchain in objects["toolchains"]["toolchains"]:
            includes = toolchain.get("compiler", {}).get("implicit", {}).get("includeDirectories", [])
            for directory in includes:
                match = re.search(r"^(.+\.sdk)(?:/|$)", directory)
                if match:
                    path = Path(match[1]).resolve() / "SDKSettings.json"
                    if path.is_file() and str(path) not in {item["path"] for item in settings}:
                        data = json.loads(path.read_text(encoding="utf-8"))
                        settings.append({"path": str(path), "version": data.get("Version"),
                                         "canonical_name": data.get("CanonicalName")})
        sdk["sdk_settings"] = settings
    elif host == "windows-x64":
        project = build_dir / f"{module}.vcxproj"
        tree = ET.parse(project)
        sdk.update(visual_studio_project=str(project), windows_target_platform_versions=[
            item.text for item in tree.iter() if item.tag.rsplit("}", 1)[-1] == "WindowsTargetPlatformVersion"])
    record = dict(platform=host, library=str(library.resolve()), configuration="Release",
                  recorded_at=datetime.now(timezone.utc).isoformat(), targets=targets,
                  toolchains=objects["toolchains"]["toolchains"], sdk=sdk,
                  evidence=dict(index=str(index_path), cache=str(build_dir / "CMakeCache.txt")))
    (build_dir / f"{stage}-toolchain.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def extension_build_record(cache: Path, host: str, stage: str) -> dict:
    build_name = "pilot" if stage == "solver" else stage
    build_dir = cache / "build" / f"{build_name}-{host}"
    library = build_dir / image_name(host, stage)
    record_path = build_dir / f"{stage}-toolchain.json"
    if not library.is_file() or not record_path.is_file():
        raise RuntimeError(f"Build the {stage} image and actual toolchain metadata first: {record_path}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if (record["platform"], record["library"], record["configuration"]) != (
            host, str(library.resolve()), "Release"):
        raise RuntimeError(f"{stage} build record differs from the selected image: {record_path}")
    if not record["toolchains"] or not record["sdk"] or set(record["targets"]) != set(EXTENSIONS[stage][1]):
        raise RuntimeError(f"{stage} build record omitted actual toolchain evidence: {record_path}")
    return dict(record, record_source=str(record_path))


def verify_model_exports(build_dir: Path, host: str, component: str, log: Path) -> None:
    """Verify each image's exported symbols and dynamic library dependencies."""
    extension = component in EXTENSIONS
    folder = 'bindings' if extension else {'preparation': 'preprocess'}.get(component, component)
    expected = set((ROOT / "native" / folder / (component + '.exports')).read_text().splitlines())
    if extension:
        valid = expected == {f'_PyInit__tm1_{component}'}
    else:
        valid = bool(expected) and all(name.startswith('_tpmshx_') for name in expected)
    if not valid:
        raise RuntimeError(f'Invalid {component} C export list')
    if host == 'macos-arm64':
        library = build_dir / image_name(host, component)
        symbols = run(['nm', '-gU', library], log)
        actual = {line.split()[-1] for line in symbols.splitlines() if line.strip()}
        undefined = run(['nm', '-gu', library], log)
        if re.search(r'_Z\S*(?:8CoolProp|6tpmshx)', undefined) or (
                extension and re.search(r'\b_tpmshx_', undefined)):
            raise RuntimeError(f'{component} imports private model symbols from another image')
        if extension:
            commands = run(['otool', '-l', library], log)
            imported = re.findall(r'^\s*cmd LC_(?:LOAD|LOAD_WEAK|REEXPORT|LOAD_UPWARD)_DYLIB\s*\n'
                                  r'\s*cmdsize \d+\s*\n\s*name (.+?) \(offset \d+\)', commands, re.MULTILINE)
        else:
            dependencies = run(['otool', '-L', library], log)
            imported = [line.strip().split(' (', 1)[0] for line in dependencies.splitlines()[2:]]
        for dependency in imported:
            if not dependency.startswith(('/usr/lib/', '/System/Library/')):
                raise RuntimeError(f'{component} has a non-system dynamic dependency: {dependency}')
        if extension and not imported:
            raise RuntimeError(f'{component} has no actual system dynamic dependency listing')
    elif host == 'linux-x86_64':
        library = build_dir / image_name(host, component)
        symbols = run(['nm', '-D', '--defined-only', library], log)
        actual = {'_' + line.split()[-1] for line in symbols.splitlines() if line.strip()}
        undefined = run(['nm', '-D', '--undefined-only', library], log)
        if re.search(r'(?:_Z\S*(?:8CoolProp|6tpmshx)|\btpmshx_)', undefined):
            raise RuntimeError(f'{component} imports private model symbols from another image')
        dependencies = run(['readelf', '-d', library], log)
        imported = re.findall(r'\(NEEDED\).*\[([^\]]+)\]', dependencies)
        system = {'libstdc++.so.6', 'libm.so.6', 'libgcc_s.so.1', 'libc.so.6', 'ld-linux-x86-64.so.2'}
        if not imported or any(name not in system for name in imported):
            raise RuntimeError(f'{component} has a non-system dynamic dependency: {imported}')
    else:
        library = build_dir / image_name(host, component)
        symbols = run(['dumpbin', '/NOLOGO', '/EXPORTS', library], log)
        actual = {'_' + match for match in re.findall(
            r'^\s+\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)', symbols, re.MULTILINE)}
        if extension:
            runtime_exports = ROOT / 'native/bindings/nanobind-windows.exports'
            expected.update('_' + name for name in runtime_exports.read_text(encoding='utf-8').splitlines()
                            if name and not name.startswith('#'))
        dependencies = run(['dumpbin', '/NOLOGO', '/DEPENDENTS', library], log)
        imported = re.findall(r'^\s+([^\s]+\.(?:dll|pyd))\s*$', dependencies, re.MULTILINE | re.IGNORECASE)
        if any(re.search(r'(?:coolprop|tpmshx_(?:preparation|solver|geometry)|_tm1_(?:preparation|solver|geometry|result))', name, re.IGNORECASE)
               for name in imported):
            raise RuntimeError(f'{component} imports another numerical library image')
        if extension and ('python3.dll' not in {name.lower() for name in imported} or any(not re.fullmatch(
                r'(?:python3|KERNEL32|MSVCP140(?:_\d+)?|VCRUNTIME140(?:_\d+)?|ucrtbase|'
                r'api-ms-win-[A-Za-z0-9-]+)\.dll', name, re.IGNORECASE) for name in imported)):
            raise RuntimeError(f'{component} has a non-system dynamic dependency: {imported}')
    if actual != expected:
        raise RuntimeError(f'{component} exports differ: missing={sorted(expected-actual)}, extra={sorted(actual-expected)}')


def verify(cache: Path, host: str, component: str = "all") -> None:
    require_component(host, component)
    geometry_only = component == "geometry"
    preparation_only = component == "preparation"
    result_only = component == "result"
    if not geometry_only and not result_only:
        if preparation_only:
            verify_sources(cache, models_only=True)
        else:
            verify_sources(cache)
    build_name = component if component in {"geometry", "preparation", "result"} else "pilot"
    log = cache / "logs" / f"verify-{build_name}-{host}.log"
    version = run([cmake_path(cache, host), "--version"], log)
    if version.splitlines()[0] != f"cmake version {LOCK['cmake']['version']}":
        raise RuntimeError("Portable CMake version differs from the lock")
    build_dir = cache / "build" / f"{build_name}-{host}"
    suffix = ".exe" if host == "windows-x64" else ""
    if result_only or component == "all":
        result_dir = cache / "build" / f"result-{host}"
        for caller in ("result_kernel_smoke", "result_stage_smoke"):
            run([result_dir / f"{caller}{suffix}"], log)
        verify_model_exports(result_dir, host, "result", log)
        extension_build_record(cache, host, "result")
        if result_only:
            print(f"PASS: {host} locked CMake, independent result callers and system-only image", flush=True)
            return
    if geometry_only or component == "all":
        geometry_dir = cache / "build" / f"geometry-{host}"
        run([geometry_dir / f"geometry_kernel_smoke{suffix}"], log)
        verify_model_exports(geometry_dir, host, "geometry", log)
        extension_build_record(cache, host, "geometry")
        if geometry_only:
            print(f"PASS: {host} locked CMake, geometry kernel smoke and system-only image", flush=True)
            return
    preparation_dir = cache / "build" / f"preparation-{host}"
    for caller in PREPARATION_CALLERS:
        run([preparation_dir / f"{caller}{suffix}"], log)
    prep_image = preparation_dir / image_name(host, "preparation")
    probe = ("import importlib.util, json, sys; "
             "spec = importlib.util.spec_from_file_location('_tm1_preparation', sys.argv[1]); "
             "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
             "status, msg, _, value = mod.property_backend(); "
             "assert status == 0, msg; print(json.dumps(list(value)))")
    backend_info = json.loads(run([sys.executable, "-c", probe, prep_image], log).strip())
    spec = LOCK['sources']['coolprop']
    if backend_info != [spec['version'], spec['commit']]:
        raise RuntimeError('Preparation compiled CoolProp version/commit differs from the lock')
    verify_model_exports(preparation_dir, host, 'preparation', log)
    extension_build_record(cache, host, 'preparation')
    if preparation_only:
        print(f"PASS: {host} locked model inputs, preparation extension and independent callers", flush=True)
        return
    verify_model_exports(build_dir, host, 'solver', log)
    extension_build_record(cache, host, 'solver')
    eos = build_dir / f"eos_smoke{suffix}"
    version = run([eos, "--version"], log).strip().split("\t")
    spec = LOCK["sources"]["coolprop"]
    if version != [spec["version"], spec["commit"]]:
        raise RuntimeError("Compiled CoolProp version/commit differs from the lock")
    output = run([eos, "--tables", cache / "tables" / "verify", "--workers", "1"], log,
                 input_text="co2 HEOS CO2 TP 310 8000000\nwater HEOS Water TP 300 200000\n")
    data = "\n".join(line for line in output.splitlines() if not line.startswith("#"))
    rows = list(csv.DictReader(io.StringIO(data), delimiter="\t"))
    if len(rows) != 2 or {row["id"] for row in rows} != {"co2", "water"}:
        raise RuntimeError("EOS smoke omitted a requested state")
    for row in rows:
        if row["status"] != "0" or any(not math.isfinite(float(row[key])) or float(row[key]) <= 0
                for key in ("T_K", "rho_kg_m3", "cp_J_kgK", "mu_Pas", "k_W_mK")):
            raise RuntimeError(f"EOS smoke failed: {row}")
    pressure = json.loads(run([build_dir / f"pressure_smoke{suffix}"], log))
    if pressure["status"] != "passed":
        raise RuntimeError(f"Pressure smoke failed: {pressure}")
    for caller in ("enthalpy_driver_smoke", "conservative_energy_smoke", "conservative_energy_driver_smoke",
                   "simple_2d_smoke", "simple_3d_smoke", "simple_run_smoke", "model_h_2d_smoke", "model_h_3d_smoke",
                   "model_h_chunk_smoke", "model_h_run_smoke",
                   "temperature_driver_smoke", "temperature_staggered_smoke", "temperature_run_smoke",
                   "side_physics_smoke"):
        run([build_dir / f"{caller}{suffix}"], log)
    run([build_dir / f"conservative_energy_driver_smoke{suffix}", "8"], log)
    for storage in ("csc", "csr"):
        for case in ("allocations", "aborts", "singular", "concurrent"):
            run([build_dir / f"superlu_error_smoke{suffix}", "--case", case, "--format", storage], log)
    print(f"PASS: {host} locked sources, EOS, pressure, enthalpy/temperature/SIMPLE/model-h callers and SuperLU error boundary",
          flush=True)


def _recorded_image(record: Path, host: str, component: str) -> Path:
    """Resolve the recorded file name only inside the selected publication directory."""
    data = json.loads(record.read_text(encoding="utf-8"))
    name = Path(data.get("target_library", "")).name
    if name not in {image_name(host, component), shared_library_name(host, component)}:
        raise ValueError(f"Unexpected {component} image name in {record}: {name}")
    image = record.with_name(name)
    if not image.is_file():
        raise FileNotFoundError(f"Local image from {record} is missing: {image}")
    return image


def publish(cache: Path, host: str, python: Path, lock: Path, component: str = "all") -> Path:
    """Validate all selected libraries before replacement; retain their previous files."""
    require_component(host, component)
    selected_component = component if component in {"geometry", "preparation", "result"} else "all"
    build(cache, host, python, lock, selected_component)
    verify(cache, host, selected_component)
    destination = ROOT / "native/lib" / host
    libraries = ([(selected_component, selected_component + "-build.json")]
                 if selected_component != "all" else PUBLISHED_LIBRARIES)
    log = cache / "logs" / f"publish-{host}.log"
    source_commit = None
    source_changes = None
    # A source archive can be inside another Git checkout.
    if (ROOT / ".git").exists():
        git_env = _git_environment(ROOT)
        source_commit = run(["git", "rev-parse", "HEAD"], log, cwd=ROOT, env=git_env).strip()
        source_changes = run(["git", "status", "--porcelain", "--untracked-files=no"],
                             log, cwd=ROOT, env=git_env).splitlines()
    common = {
        "published_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": source_commit,
        "source_changes": source_changes,
        "platform": host,
        "python": str(python),
        "python_lock": str(lock),
        "cmake_version": LOCK["cmake"]["version"],
        "generator": LOCK["cmake"][host]["generator"],
        "configuration": "Release",
    }
    destination.mkdir(parents=True, exist_ok=True)
    selected = []
    staged = Path(tempfile.mkdtemp(prefix=".publish-", dir=destination))
    preserve_staged = False
    try:
        for kind, metadata_name in libraries:
            build_name = "pilot" if kind == "solver" else kind
            build_dir = cache / "build" / f"{build_name}-{host}"
            name = image_name(host, kind)
            source, target = build_dir / name, destination / name
            metadata = destination / metadata_name
            record = dict(common, component=kind, source_library=str(source), target_library=str(target),
                          dependencies=({} if kind in {"geometry", "result"} else
                                        {name: spec for name, spec in LOCK["sources"].items()
                                         if kind == "solver" or name == "coolprop" or "cpm-name" in spec}),
                          verification=("geometry kernels, stable ABI and platform dependency checks passed" if kind == "geometry"
                                        else "result kernels, stable ABI and platform dependency checks passed" if kind == "result"
                                        else "preparation kernels, stable ABI and platform dependency checks passed" if kind == "preparation"
                                        else "independent native callers and SuperLU error boundary passed"))
            if kind in EXTENSIONS:
                archive = LOCK["archives"]["nanobind"]
                record["dependencies"]["nanobind"] = {key: archive[key] for key in ("version", "sha256")}
                record[f"{kind}_build"] = extension_build_record(cache, host, kind)
            if kind in {"solver", "preparation"}:
                record["coolprop_build"] = coolprop_build_record(
                    cache, host, "preparation" if kind == "preparation" else "solver")
            with source.open("rb") as stream:
                record["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            shutil.copy2(source, staged / name)
            (staged / metadata_name).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            selected.append((kind, target, metadata))

        previous = destination / "previous"
        archived = staged / "previous"
        archived.mkdir()
        changes: list[tuple[Path | None, Path]] = []
        for kind, target, metadata in selected:
            old = _recorded_image(metadata, host, kind) if metadata.is_file() else target
            if old.is_file() and (old != target or not filecmp.cmp(staged / target.name, old, shallow=False)):
                old_record = previous / metadata.name
                if old_record.is_file():
                    older = _recorded_image(old_record, host, kind)
                    if older.name != old.name:
                        changes.append((None, older))
                shutil.copy2(old, archived / old.name)
                if metadata.is_file():
                    shutil.copy2(metadata, archived / metadata.name)
                else:
                    unknown = {"provenance": "existing library without a build record", "target_library": str(old)}
                    (archived / metadata.name).write_text(json.dumps(unknown) + "\n", encoding="utf-8")
                changes.extend([(archived / old.name, previous / old.name),
                                (archived / metadata.name, old_record)])
                if old != target:
                    changes.append((None, old))
            changes.extend([(staged / metadata.name, metadata), (staged / target.name, target)])

        backups = {}
        for _, current in changes:
            if current.is_file():
                folder = archived if current.parent == previous else staged
                backup = folder / ("old-" + current.name)
                shutil.copy2(current, backup)
                backups[current] = backup
        made_previous = not previous.exists() and any(path.parent == previous for _, path in changes)
        replaced = []
        try:
            if made_previous:
                previous.mkdir()
            for candidate, current in changes:
                replaced.append(current)
                try:
                    if candidate is None:
                        current.unlink()
                    else:
                        candidate.replace(current)
                except OSError:
                    replaced.pop()
                    raise
        except BaseException as error:
            preserve_staged = True
            rollback_errors = []
            for current in reversed(replaced):
                try:
                    if current in backups:
                        backups[current].replace(current)
                    else:
                        current.unlink(missing_ok=True)
                except OSError as rollback_error:
                    rollback_errors.append(f"{current}: {rollback_error}")
            if made_previous and previous.is_dir() and not any(previous.iterdir()):
                previous.rmdir()
            if rollback_errors:
                raise RuntimeError(f"Publication rollback failed; recovery files remain at {staged}: "
                                   + "; ".join(rollback_errors)) from error
            preserve_staged = False
            raise
    finally:
        if preserve_staged:
            print(f"Publication recovery files retained: {staged}", file=sys.stderr, flush=True)
        else:
            shutil.rmtree(staged)
    for _, target, metadata in selected:
        print(f"Published verified library: {target}\nBuild record: {metadata}", flush=True)
    return selected[0][1]


def verify_published(directory: Path, host: str, component: str, log: Path) -> None:
    """Compare the selected published images with the export manifests.

    This is a qualification check. It does not build, load or replace an image.
    A different source commit, a dirty build or a missing or unreadable build
    record is reported. It does not fail an image whose exports agree.
    """
    libraries = [(kind, record) for kind, record in PUBLISHED_LIBRARIES if component in {"all", kind}]
    print(f"Published directory: {directory}", flush=True)
    failures = []
    for kind, metadata_name in libraries:
        library = directory / image_name(host, kind)
        metadata = directory / metadata_name
        print(f"{kind}: {library}", flush=True)
        record = None
        if not metadata.is_file():
            print(f"  WARNING: build record missing ({metadata.name})", flush=True)
        else:
            try:
                record = json.loads(metadata.read_text(encoding="utf-8"))
                if not isinstance(record, dict):
                    raise ValueError("not a JSON object")
                if not isinstance(record.get("source_changes"), (list, type(None))):
                    raise ValueError("source_changes is not a list")
            except ValueError as error:
                record = None
                print(f"  WARNING: build record unreadable ({metadata.name}: {error})", flush=True)
        if record is not None:
            changes = record.get("source_changes")
            count = "unknown" if changes is None else len(changes)
            print(f"  build record: source_commit={record.get('source_commit')}, source_changes={count}",
                  flush=True)
            if changes:
                print(f"  WARNING: dirty build; the source checkout had {len(changes)} tracked changes",
                      flush=True)
        if not library.is_file():
            failures.append(kind)
            print("  exports: FAIL: the published image is missing", flush=True)
            continue
        try:
            verify_model_exports(directory, host, kind, log)
        except RuntimeError as error:
            failures.append(kind)
            print(f"  exports: FAIL: {error}", flush=True)
            continue
        print("  exports: agree with the manifest", flush=True)
    if failures:
        raise RuntimeError(f"Published image check failed for: {', '.join(failures)}")
    print(f"PASS: {host} published images agree with the export manifests", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "fetch-cmake", "fetch-nanobind", "fetch-eigen", "build", "verify", "publish",
                                           "verify-published"))
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/native-deps")
    parser.add_argument("--python-lock", type=Path, default=ROOT / "engineering/requirements/base.txt")
    parser.add_argument("--component", choices=("all", "coolprop", "pilot", "geometry", "preparation", "result"), default="all")
    parser.add_argument("--directory", type=Path,
                        help="verify-published only: published image directory (default: this checkout's host directory)")
    args = parser.parse_args()
    if args.directory is not None and args.action != "verify-published":
        parser.error("--directory applies only to verify-published")
    if args.action == "verify-published" and args.component in {"coolprop", "pilot"}:
        parser.error("verify-published accepts --component all, geometry, preparation or result")
    python, host, cache = configured_python(), platform_name(), args.cache.resolve()
    if not cache.is_relative_to(ROOT / ".cache"):
        raise RuntimeError("Native dependency outputs must remain under this worktree's .cache/")
    require_component(host, args.component)
    if host == "linux-x86_64" and args.action not in {"fetch-cmake", "fetch-nanobind", "build", "verify", "publish",
                                                      "verify-published"}:
        raise RuntimeError("Linux result builds allow only fetch-cmake, fetch-nanobind, build, verify, publish, "
                           "or verify-published")
    if args.action == "fetch":
        fetch(cache, host)
    elif args.action == "fetch-cmake":
        fetch_cmake(cache, host)
    elif args.action == "fetch-nanobind":
        fetch_nanobind(cache)
    elif args.action == "fetch-eigen":
        fetch_eigen(cache)
    elif args.action == "build":
        build(cache, host, python, args.python_lock.resolve(), args.component)
    elif args.action == "publish":
        publish(cache, host, python, args.python_lock.resolve(), args.component)
    elif args.action == "verify-published":
        directory = args.directory or ROOT / "native/lib" / host
        verify_published(directory.resolve(), host, args.component,
                         cache / "logs" / f"verify-published-{host}.log")
    else:
        check_environment(cache, python, args.python_lock.resolve())
        verify(cache, host, args.component)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as error:
        print(f"native dependency pilot: {error}", file=sys.stderr)
        raise SystemExit(1) from error
