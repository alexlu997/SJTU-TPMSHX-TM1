"""Preparation extension selection remains explicit and lazy."""
from importlib.machinery import ModuleSpec
import sys
from types import ModuleType

import pytest

from tm1.cpp_interface import extensions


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
    assert extensions._path('preparation', None) == selected.resolve()
    frozen = tmp_path / 'bundle/native' / name
    frozen.parent.mkdir(parents=True)
    frozen.write_bytes(b'frozen prebuilt placeholder')
    monkeypatch.setattr(extensions.sys, 'frozen', True, raising=False)
    monkeypatch.setattr(extensions.sys, '_MEIPASS', str(frozen.parent.parent), raising=False)
    assert extensions._path('preparation', None) == frozen.resolve()


def test_explicit_override_and_missing_runtime_errors(tmp_path, monkeypatch):
    selected = tmp_path / 'selected extension'
    selected.write_bytes(b'prebuilt placeholder')
    monkeypatch.setenv('TPMSHX_PREPARATION_EXTENSION', str(selected))
    assert extensions._path('preparation', None) == selected.resolve()
    monkeypatch.setenv('TPMSHX_PREPARATION_EXTENSION', '')
    with pytest.raises(RuntimeError, match='must name a prebuilt preparation extension'):
        extensions._path('preparation', None)
    monkeypatch.setenv('TPMSHX_PREPARATION_EXTENSION', str(tmp_path / 'absent'))
    monkeypatch.setattr(extensions, '_loaded', {})
    monkeypatch.setattr(extensions, '_changed', {})
    with pytest.raises(FileNotFoundError, match='prebuilt native preparation extension is missing'):
        extensions.load('preparation')


def test_unsupported_host_does_not_select_a_solver_runtime(monkeypatch):
    monkeypatch.delenv('TPMSHX_PREPARATION_EXTENSION', raising=False)
    monkeypatch.setattr(extensions.sys, 'platform', 'linux')
    monkeypatch.setattr(extensions.platform, 'machine', lambda: 'x86_64')
    with pytest.raises(RuntimeError, match='no default preparation extension'):
        extensions._path('preparation', None)


@pytest.mark.parametrize('stage,version', [
    ('geometry', 0), ('geometry', 2), ('geometry', 4),
    ('preparation', 0), ('preparation', 1), ('preparation', 2), ('preparation', 4),
    ('solver', 0), ('solver', 1), ('solver', 3),
])
def test_wrong_interface_version_is_rejected(tmp_path, monkeypatch, stage, version):
    path = tmp_path / f'_tm1_{stage}.pyd'
    path.write_bytes(b'wrong interface placeholder')
    monkeypatch.setattr(extensions, '_loaded', {})
    monkeypatch.setattr(extensions, '_changed', {})
    module_name = f'tm1.cpp_interface._tm1_{stage}'
    monkeypatch.delitem(sys.modules, module_name, raising=False)

    class Loader:
        def create_module(self, spec):
            return ModuleType(spec.name)

        def exec_module(self, module):
            module.INTERFACE_VERSION = version

    monkeypatch.setattr(extensions.importlib.util, 'spec_from_file_location',
                        lambda name, loc: ModuleSpec(name, Loader()))
    with pytest.raises(RuntimeError, match=f'unsupported {stage} interface'):
        extensions.load(stage, path)
    assert stage not in extensions._loaded
    assert module_name not in sys.modules


def test_load_failure_is_explicit_and_leaves_no_partial_state(tmp_path, monkeypatch):
    path = tmp_path / '_tm1_preparation.pyd'
    path.write_bytes(b'invalid image placeholder')
    monkeypatch.setattr(extensions, '_loaded', {})
    monkeypatch.setattr(extensions, '_changed', {})
    monkeypatch.delitem(sys.modules, 'tm1.cpp_interface._tm1_preparation', raising=False)

    class Loader:
        def create_module(self, spec):
            raise OSError('wrong architecture')

        def exec_module(self, module):
            pass

    monkeypatch.setattr(extensions.importlib.util, 'spec_from_file_location',
                        lambda name, loc: ModuleSpec(name, Loader()))
    with pytest.raises(OSError, match='wrong architecture'):
        extensions.load('preparation', path)
    assert 'preparation' not in extensions._loaded
