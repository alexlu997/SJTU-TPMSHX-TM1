"""Preparation extension selection remains explicit and lazy."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from tm1.cpp_interface import extensions, stage_libraries as native


class LibraryStub(SimpleNamespace):
    def __getitem__(self, name):
        return getattr(self, name)


@pytest.mark.parametrize('system,machine,host,name', [
    ('darwin', 'arm64', 'macos-arm64', '_tm1_preparation.abi3.so'),
    ('win32', 'AMD64', 'windows-x64', '_tm1_preparation.pyd')])
def test_default_and_frozen_paths(tmp_path, monkeypatch, system, machine, host, name):
    monkeypatch.delenv('TPMSHX_PREPARATION_EXTENSION', raising=False)
    monkeypatch.setattr(extensions.sys, 'platform', system)
    monkeypatch.setattr(extensions.platform, 'machine', lambda: machine)
    monkeypatch.setattr(extensions, 'PUBLISHED_LIBRARY_DIR', tmp_path / 'native/lib')
    selected = tmp_path / 'native/lib' / host / name
    selected.parent.mkdir(parents=True)
    selected.write_bytes(b'prebuilt placeholder')
    assert native.preparation_library.path() == str(selected.resolve())
    frozen = tmp_path / 'bundle/native' / name
    frozen.parent.mkdir(parents=True)
    frozen.write_bytes(b'frozen prebuilt placeholder')
    monkeypatch.setattr(extensions.sys, 'frozen', True, raising=False)
    monkeypatch.setattr(extensions.sys, '_MEIPASS', str(frozen.parent.parent), raising=False)
    assert native.preparation_library.path() == str(frozen.resolve())


def test_explicit_override_and_missing_runtime_errors(tmp_path, monkeypatch):
    selected = tmp_path / 'selected extension'
    selected.write_bytes(b'prebuilt placeholder')
    monkeypatch.setenv('TPMSHX_PREPARATION_EXTENSION', str(selected))
    assert native.preparation_library.path() == str(selected.resolve())
    monkeypatch.setenv('TPMSHX_PREPARATION_EXTENSION', '')
    with pytest.raises(RuntimeError, match='must name a prebuilt preparation extension'):
        native.preparation_library.path()
    monkeypatch.setenv('TPMSHX_PREPARATION_EXTENSION', str(tmp_path / 'absent'))
    with pytest.raises(FileNotFoundError, match='prebuilt native preparation extension is missing'):
        native.preparation_library.path()


def test_unsupported_host_does_not_select_a_solver_runtime(monkeypatch):
    monkeypatch.delenv('TPMSHX_PREPARATION_EXTENSION', raising=False)
    monkeypatch.setattr(extensions.sys, 'platform', 'linux')
    monkeypatch.setattr(extensions.platform, 'machine', lambda: 'x86_64')
    with pytest.raises(RuntimeError, match='no default preparation extension'):
        native.preparation_library.path()


def _loaded(handle):
    return extensions._SplitLoaded(
        SimpleNamespace(INTERFACE_VERSION=1), Path('/prebuilt'), '0' * 64, None, set(), cdll=handle)


@pytest.mark.parametrize('version', [0, 2, 3, 4])
def test_wrong_abi_is_rejected_before_function_binding(monkeypatch, version):
    handle = LibraryStub(tpmshx_preparation_abi_version_v1=lambda: version)
    monkeypatch.setattr(extensions, 'load', lambda stage, path=None: _loaded(handle))
    with pytest.raises(ValueError, match='unsupported native preparation ABI'):
        native.preparation_library.open('/prebuilt')


def test_missing_symbols_and_load_failure_are_explicit(monkeypatch):
    monkeypatch.setattr(extensions, 'load', lambda stage, path=None: _loaded(LibraryStub()))
    with pytest.raises(ValueError, match='lacks tpmshx_preparation_abi_version_v1'):
        native.preparation_library.open('/prebuilt')
    handle = LibraryStub(tpmshx_preparation_abi_version_v1=lambda: 5)
    monkeypatch.setattr(extensions, 'load', lambda stage, path=None: _loaded(handle))
    owner = native.preparation_library.open('/prebuilt')
    with pytest.raises(ValueError, match='lacks a_required_function'):
        owner.bind('a_required_function', [])

    def fail(stage, path=None):
        raise OSError('wrong architecture')

    monkeypatch.setattr(extensions, 'load', fail)
    with pytest.raises(OSError, match='wrong architecture'):
        native.preparation_library.open('/prebuilt')
