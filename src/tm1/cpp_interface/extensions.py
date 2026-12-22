from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import threading
from types import ModuleType
from typing import TYPE_CHECKING, Generic, Literal, TypeVar, overload

from tm1.run_control.provenance import PUBLISHED_LIBRARY_DIR

if TYPE_CHECKING:
    from . import _tm1_geometry, _tm1_preparation, _tm1_result, _tm1_solver

_ModT = TypeVar('_ModT', bound=ModuleType)
_VERSIONS = {'result': 3, 'geometry': 5, 'preparation': 5, 'solver': 3}
_LOCK = threading.Lock()
_Identity = tuple[int, int, int, int]

@dataclass
class Loaded(Generic[_ModT]):
    module: _ModT
    path: Path
    sha256: str
    published: dict | None
    identities: set[tuple[Path, _Identity]] = field(default_factory=set)

_loaded: dict[str, Loaded] = {}
_changed: dict[str, str] = {}
_resolved_paths: dict[tuple[str, str | None], Path] = {}

def _path(stage: str, selected: str | Path | None) -> Path:
    variable = f'TPMSHX_{stage.upper()}_EXTENSION'
    if selected is None:
        selected = os.environ.get(variable)
    cache_key = (stage, None if selected is None else str(selected))
    cached = _resolved_paths.get(cache_key)
    if cached is not None:
        return cached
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
    resolved = Path(selected).expanduser().resolve()
    _resolved_paths[cache_key] = resolved
    return resolved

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

@overload
def load(stage: Literal['geometry'], path: str | Path | None = None) -> Loaded[_tm1_geometry]: ...
@overload
def load(stage: Literal['preparation'], path: str | Path | None = None) -> Loaded[_tm1_preparation]: ...
@overload
def load(stage: Literal['result'], path: str | Path | None = None) -> Loaded[_tm1_result]: ...
@overload
def load(stage: Literal['solver'], path: str | Path | None = None) -> Loaded[_tm1_solver]: ...
@overload
def load(stage: str, path: str | Path | None = None) -> Loaded[ModuleType]: ...

def load(stage: str, path: str | Path | None = None) -> Loaded[ModuleType]:
    version = _VERSIONS[stage]
    with _LOCK:
        if stage in _changed:
            raise RuntimeError(_changed[stage])
        selected = _path(stage, path)
        try:
            identity = _identity(selected)
        except FileNotFoundError as problem:
            raise FileNotFoundError(
                problem.errno, f'prebuilt native {stage} extension is missing', str(selected)
            ) from problem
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
        result = Loaded(module, selected, digest, published, {pair})
        _loaded[stage] = result
        return result
