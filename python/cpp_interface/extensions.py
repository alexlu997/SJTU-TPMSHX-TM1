"""Load one verified extension build for each native stage in this process."""
from __future__ import annotations

from dataclasses import dataclass, field
import ctypes as ct
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import threading
from types import ModuleType

from tm1.run_control.provenance import PUBLISHED_LIBRARY_DIR


_VERSIONS = {'result': 3, 'geometry': 2, 'preparation': 1, 'solver': 1}
_LOCK = threading.Lock()
_Identity = tuple[int, int, int, int]


@dataclass
class Loaded:
    module: ModuleType
    path: Path
    sha256: str
    published: dict | None
    identities: set[tuple[Path, _Identity]] = field(default_factory=set)


@dataclass
class _SplitLoaded(Loaded):
    """Temporary B5a split-stage record carrying the same-image CDLL handle until B5b."""
    cdll: ct.CDLL = field(default=None)  # type: ignore[assignment]


_loaded: dict[str, Loaded] = {}
_changed: dict[str, str] = {}


def _path(stage: str, selected: str | Path | None) -> Path:
    variable = f'TPMSHX_{stage.upper()}_EXTENSION'
    if selected is None:
        selected = os.environ.get(variable)
    if selected is None:
        machine = platform.machine().lower()
        if sys.platform == 'darwin' and machine in ('arm64', 'aarch64'):
            host = 'macos-arm64'
        elif sys.platform == 'win32' and machine in ('amd64', 'x86_64'):
            host = 'windows-x64'
        elif stage == 'result' and sys.platform == 'linux' and machine in ('amd64', 'x86_64'):
            host = 'linux-x86_64'
        else:
            raise RuntimeError(f'no default {stage} extension for {sys.platform}/{machine}; set {variable}')
        suffix = '.pyd' if sys.platform == 'win32' else '.abi3.so'
        folder = (Path(getattr(sys, '_MEIPASS')) / 'native' if getattr(sys, 'frozen', False)
                  else PUBLISHED_LIBRARY_DIR / host)
        selected = folder / f'_tm1_{stage}{suffix}'
    elif not str(selected).strip():
        raise RuntimeError(f'{variable} must name a prebuilt {stage} extension')
    return Path(selected).expanduser().resolve()


def _identity(path: Path) -> _Identity:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _record(stage: str, path: Path, digest: str) -> dict | None:
    sidecar = path.with_name('build.json' if stage == 'solver' else f'{stage}-build.json')
    try:
        record = json.loads(sidecar.read_bytes())
    except (FileNotFoundError, ValueError):
        return None
    return record if isinstance(record, dict) and record.get('sha256') == digest else None


def load(stage: str, path: str | Path | None = None) -> Loaded:
    """Return the selected build and its matching publication record."""
    version = _VERSIONS[stage]
    with _LOCK:
        if stage in _changed:
            raise RuntimeError(_changed[stage])
        selected = _path(stage, path)
        identity = _identity(selected)
        pair = selected, identity
        previous = _loaded.get(stage)
        if previous and pair in previous.identities:
            return previous
        with selected.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if previous:
            if digest != previous.sha256:
                raise RuntimeError(f'loaded {stage} extension {previous.path} differs from {selected}; use a new process')
            previous.identities.add(pair)
            return previous
        name = f'{__package__}._tm1_{stage}'
        try:
            spec = importlib.util.spec_from_file_location(name, selected)
            if spec is None or spec.loader is None:
                raise ImportError(f'cannot import {stage} extension at {selected}')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            actual = getattr(module, 'INTERFACE_VERSION', None)
            if actual != version:
                raise RuntimeError(f'unsupported {stage} interface {actual} in {selected}; expected {version}')
            published = _record(stage, selected, digest)
            cdll = ct.CDLL(str(selected)) if stage == 'preparation' else None
        finally:
            current: _Identity | None
            try:
                current = _identity(selected)
            except FileNotFoundError:
                current = None
            if identity != current:
                _changed[stage] = f'{stage} extension changed during load of {selected}; use a new process'
                raise RuntimeError(_changed[stage])
        sys.modules[name] = module
        result: Loaded = (_SplitLoaded(module, selected, digest, published, {pair}, cdll=cdll)
                          if cdll is not None else Loaded(module, selected, digest, published, {pair}))
        _loaded[stage] = result
        return result
