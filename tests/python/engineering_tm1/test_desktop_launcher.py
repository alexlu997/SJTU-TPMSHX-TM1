"""The root main.py routes each mode before heavy imports and keeps GUI caches writable."""
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import subprocess
import sys

import pytest
from PySide6.QtCore import QStandardPaths

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def entry():
    spec = spec_from_file_location('tm1_root_main', ROOT / 'main.py')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# A spawned child imports main.py as __mp_main__; the CLI routes stop at argparse help.
# The top-level help ("--help" alone) lists the modes; Linux result hosts have no Qt.
# The command-line modes write UTF-8, also where a pipe uses the Windows cp1252 code page.
_CHILD = """
import runpy, sys
script, mode = sys.argv[1], sys.argv[2:]
sys.argv = [script, *dict.fromkeys([*mode, '--help'])] if mode else [script]
try:
    runpy.run_path(script, run_name='__main__' if mode else '__mp_main__')
except SystemExit as stop:
    assert stop.code == 0, stop.code
heavy = sorted(name for name in sys.modules
               if name.split('.')[0] in {'PySide6', 'vtk', 'vtkmodules', 'pyvista', 'matplotlib', 'torch'})
assert not heavy, heavy
"""


@pytest.mark.parametrize('mode', [[], ['--help'], ['mcp'], ['run'], ['resume'], ['summary'], ['design'], ['optimize']],
                         ids=lambda mode: mode[0] if mode else 'spawn-child')
def test_cli_routes_and_spawn_children_import_no_gui_or_torch(mode):
    run = subprocess.run([sys.executable, '-c', _CHILD, str(ROOT / 'main.py'), *mode],
                         cwd=ROOT, env=dict(os.environ, PYTHONIOENCODING='cp1252:strict'),
                         capture_output=True, encoding='utf-8', timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    if mode == ['--help']:
        assert all(name in run.stdout for name in ('prepare', 'summary', 'design', 'optimize', 'mcp'))


def test_mcp_needs_a_source_agent_install_and_writes_only_to_stderr(entry, monkeypatch, capsys):
    without_site = subprocess.run([sys.executable, '-S', ROOT / 'main.py', 'mcp'], cwd=ROOT,
                                  capture_output=True, encoding='utf-8', timeout=15)
    assert without_site.returncode == 2 and not without_site.stdout
    assert 'engineering/requirements/agent.txt' in without_site.stderr and 'usage:' not in without_site.stderr
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    assert entry.main(['mcp']) == 2
    captured = capsys.readouterr()
    assert not captured.out and captured.err == without_site.stderr


def test_cli_route_writes_to_a_stream_without_reconfigure(entry):
    import contextlib, io, json
    # A text buffer has no reconfigure(); a closed stream (None) has none either.
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        assert entry.main(['summary', str(ROOT / 'examples/three_module/air_2d.json'), '--dry-run', '--json']) == 0
    assert json.loads(output.getvalue())['pipeline'] == 'Pipeline2D'


def test_gui_caches_respect_explicit_paths(tmp_path, monkeypatch):
    from tm1.applications.gui import main as gui
    monkeypatch.setattr(QStandardPaths, 'writableLocation', lambda *_: str(tmp_path))
    for name in ('MPLCONFIGDIR', 'XDG_CACHE_HOME'):
        monkeypatch.delenv(name, raising=False)
    explicit = tmp_path / 'chosen-matplotlib'
    monkeypatch.setenv('MPLCONFIGDIR', str(explicit))
    gui.configure_cache()
    assert explicit.is_dir()
    assert (tmp_path / 'SJTU-TPMSHX-TM1' / 'libraries').is_dir()


def test_stage_route_preserves_status(entry, monkeypatch):
    from tm1.applications.cli import stages
    calls = []
    monkeypatch.setattr(stages, 'main', lambda args: calls.append(args) or 2)
    assert entry.main(['run', 'input.json', 'output']) == 2
    assert calls == [['run', 'input.json', 'output']]


@pytest.mark.parametrize('prefix', [[], ['gui']])
def test_gui_is_default_and_forwards_backend_and_qt_arguments(entry, monkeypatch, prefix):
    from tm1.applications.gui import main as gui
    calls = []
    monkeypatch.setattr(gui, 'main', lambda args: calls.append(args) or 0)
    args = ['--backend', 'cpp', '--native-library', '/host/solver', '-platform', 'offscreen']
    assert entry.main([*prefix, *args]) == 0
    assert calls == [args]


def test_unknown_mode_fails(entry, capsys):
    assert entry.main(['unknown']) == 2
    assert "unknown mode 'unknown'" in capsys.readouterr().err


def test_gui_app_disables_automatic_gc_with_main_thread_timer():
    import gc
    from PySide6.QtWidgets import QApplication
    from tm1.applications.gui.controllers import main_thread_gc

    app = QApplication.instance()
    assert app is not None
    assert not gc.isenabled()
    timer = main_thread_gc._timer
    assert timer is not None and timer.isActive()
    assert timer.interval() == 1000
    assert timer.thread() is app.thread()


def test_desktop_build_lock_covers_declared_builder():
    from pathlib import Path
    import tomllib
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    from tm1.development.runs.tools.check_locked_environment import read_lock
    root = Path(__file__).resolve().parents[3]
    lock = read_lock(root / 'engineering/requirements/desktop.txt')
    project = tomllib.loads((root / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    for raw in project['optional-dependencies']['desktop-build']:
        requirement = Requirement(raw)
        assert lock[canonicalize_name(requirement.name)].specifier == requirement.specifier
    assert 'macholib' in lock if sys.platform == 'darwin' else 'macholib' not in lock


def test_bundle_resource_selection_excludes_user_state_and_jit_cache():
    """Check the declared collection boundary without installing PyInstaller."""
    import ast
    from pathlib import Path, PurePath
    root = Path(__file__).resolve().parents[3]
    tree = ast.parse((root / 'engineering' / 'packaging' / 'desktop.spec').read_text(encoding='utf-8'))
    assignments = {node.targets[0].id: node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)}
    assert 'tm1.applications.mcp_server' in ast.literal_eval(assignments['excluded'])
    analysis = assignments['a']
    excludes = next(kw.value.elts for kw in analysis.keywords if kw.arg == 'excludes')
    assert any(isinstance(part, ast.Starred) and part.value.id == 'excluded' for part in excludes)
    assert any(isinstance(part, ast.Constant) and part.value == 'mcp' for part in excludes)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == 'collect_data_files']
    assert len(calls) == 1
    patterns = ast.literal_eval(next(arg.value for arg in calls[0].keywords if arg.arg == 'includes'))
    def included(name):
        return any(PurePath(name).match(pattern) for pattern in patterns)
    for resource in ('model_configs/sco2_effective_nu.json',
                     'model_configs/model_parameters_v1.json',
                     'applications/protocol/schemas/v1/public/protocol.hello.json',
                     'applications/protocol/schemas/v1/routes/run.full.json',
                     'applications/protocol/schemas/v1/private/child.ready.json',
                     'applications/protocol/schemas/v1/common/defs.json',
                     'physical_models/df_surrogate/_prebuilt/cfd_full_core_3cell_fixed_v2.csv',
                     'applications/gui/ui/assets/icons/search.svg', 'applications/gui/ui/assets/icons/LICENSE'):
        assert included(resource)
        assert (root / 'python' / resource).is_file()
    for private_file in ('.last_session.json', '.session_timeline.jsonl', '.first_run_done',
                         'applications/gui/ui/mixins/.accent', 'solvers/__pycache__/sweep.py313.1.nbc',
                         'solvers/__pycache__/sweep.py313.nbi', 'solvers/lut_Gyroid.npz'):
        assert not included(private_file)


@pytest.fixture
def desktop_spec_prefix(monkeypatch):
    """Execute prebuilt input validation without invoking a bundler."""
    import ast
    from pathlib import Path
    from types import ModuleType

    root = Path(__file__).resolve().parents[3]
    spec = root / 'engineering/packaging/desktop.spec'
    tree = ast.parse(spec.read_text(encoding='utf-8'))
    code = compile(tree, str(spec), 'exec')

    class InputsReady(Exception):
        pass

    def stop_before_build(*args, **kwargs):
        raise InputsReady

    for name in ('PyInstaller', 'PyInstaller.utils'):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    hooks = ModuleType('PyInstaller.utils.hooks')
    hooks.collect_data_files = lambda *args, **kwargs: []
    hooks.collect_submodules = lambda *args, **kwargs: []
    monkeypatch.setitem(sys.modules, hooks.__name__, hooks)

    from engineering.packaging import python_source
    monkeypatch.setattr(python_source, 'build_package', lambda root, directory: None)
    # The spec imports PyVista. Import it here under the host platform, not the simulated one.
    import pyvista  # noqa: F401

    def evaluate(platform):
        namespace = {'SPECPATH': str(spec.parent), 'Analysis': stop_before_build}
        with monkeypatch.context() as context:
            context.setattr(sys, 'platform', platform)
            context.setattr(sys, 'path', sys.path.copy())
            try:
                exec(code, namespace)
            except InputsReady:
                pass
        return namespace

    return root, evaluate


def _minimal_pe(machine: int = 0x8664, payload: bytes = b'') -> bytes:
    """Return a minimal valid PE header with the given COFF Machine value."""
    import struct

    dos = bytearray(64)
    dos[0:2] = b'MZ'
    struct.pack_into('<I', dos, 0x3C, 64)
    return bytes(dos) + b'PE\x00\x00' + struct.pack('<H', machine) + payload


@pytest.fixture(params=['darwin', 'win32'])
def desktop_prebuilt(request, tmp_path, monkeypatch):
    from engineering.packaging import windows_crt

    names = {
        'darwin': ('_tm1_solver.abi3.so', '_tm1_geometry.abi3.so', '_tm1_preparation.abi3.so', '_tm1_result.abi3.so'),
        'win32': ('_tm1_solver.pyd', '_tm1_geometry.pyd', '_tm1_preparation.pyd', '_tm1_result.pyd'),
    }[request.param]
    libraries = {}
    for component, name in zip(('SOLVER', 'GEOMETRY', 'PREPARATION', 'RESULT'), names):
        path = tmp_path / name
        path.write_bytes(b'prebuilt library placeholder')
        variable = f'TPMSHX_NATIVE_{component}_EXTENSION'
        monkeypatch.setenv(variable, str(path))
        libraries[variable] = path
    crt_files = []
    if request.param == 'win32':
        crt_dir = tmp_path / 'Microsoft.VC145.CRT'
        crt_dir.mkdir()
        for name in windows_crt.REQUIRED_CRT_DLLS:
            dll = crt_dir / name
            dll.write_bytes(_minimal_pe(0x8664, name.encode()))
            crt_files.append(dll)
        monkeypatch.setenv('TPMSHX_WINDOWS_CRT_DIR', str(crt_dir))
        monkeypatch.setattr(windows_crt, 'pe_file_version', lambda path: (14, 52, 37029, 0))
    return request.param, libraries, crt_files


def test_bundle_requires_and_collects_four_prebuilt_libraries(desktop_spec_prefix, desktop_prebuilt):
    root, evaluate = desktop_spec_prefix
    platform, libraries, crt_files = desktop_prebuilt
    namespace = evaluate(platform)
    expected = {(str(path.resolve()), 'native') for path in libraries.values()}
    expected.update((str(path.resolve()), '.') for path in crt_files)
    assert set(namespace['binaries']) == expected
    staged = root / '.cache/desktop/native-notices'
    assert (str(staged / 'THIRD_PARTY_NOTICES.md'), 'licenses/native') in namespace['data']
    assert (str(staged / 'licenses/CoolProp.txt'), 'licenses/native/licenses') in namespace['data']
    notices = (staged / 'THIRD_PARTY_NOTICES.md').read_text(encoding='utf-8')
    for record in ('preparation/sources.md', 'geometry/README.md', 'geometry/fields-sources.md', 'result/sources.md'):
        assert (staged / record).is_file()
        assert record in notices
    assert '(licenses/CoolProp.txt)' in notices
    assert (staged / 'licenses/CoolProp.txt').read_bytes() == (root / 'engineering/native_build/licenses/CoolProp.txt').read_bytes()
    assert 'tm1.development' in namespace['excluded']
    # PyVista and PyVistaQt import VTK modules through importlib, which Analysis does not see.
    # Read the module names from the installed packages, so that a new name upstream also fails.
    import re
    from pathlib import Path
    import pyvista
    from pyvista import _vtk as pyvista_vtk
    from pyvistaqt import _vtk as pyvistaqt_vtk
    direct = {name for path in Path(pyvista.__file__).parent.rglob('*.py')
              for name in re.findall(r'''(?:_VTK_ROOT\}\.|_import_from\(['"]|['"]vtkmodules\.)(vtk\w+)''',
                                     path.read_text(encoding='utf-8'))}
    assert {'vtkRenderingContextOpenGL2', 'vtkRenderingMatplotlib', 'vtkPythonContext2D'} <= direct
    requested = {*pyvista_vtk._CORE_MODULES, *pyvista_vtk._PLOTTING_MODULES, *pyvista_vtk._OPENGL_MODULES,
                 *direct, *pyvistaqt_vtk._FALLBACK_MODULES.values()}
    assert {f'vtkmodules.{name}' for name in requested} <= set(namespace['hidden'])


@pytest.mark.parametrize('component', ['SOLVER', 'GEOMETRY', 'PREPARATION', 'RESULT'])
@pytest.mark.parametrize('fault', ['unset', 'empty', 'wrong_name', 'missing_file', 'directory'])
def test_bundle_rejects_invalid_prebuilt_input(desktop_spec_prefix, desktop_prebuilt,
                                              monkeypatch, tmp_path, component, fault):
    _, evaluate = desktop_spec_prefix
    platform, libraries, _ = desktop_prebuilt
    variable = f'TPMSHX_NATIVE_{component}_EXTENSION'
    original = libraries[variable]
    expected = ValueError
    message = variable
    if fault == 'unset':
        monkeypatch.delenv(variable)
    elif fault == 'empty':
        monkeypatch.setenv(variable, '')
    else:
        parent = tmp_path / fault
        parent.mkdir()
        invalid = parent / ('wrong-library' if fault == 'wrong_name' else original.name)
        if fault == 'directory':
            invalid.mkdir()
        elif fault == 'wrong_name':
            invalid.write_bytes(b'incorrect library')
        else:
            expected = FileNotFoundError
        monkeypatch.setenv(variable, str(invalid))
        message = original.name
    with pytest.raises(expected) as error:
        evaluate(platform)
    assert message in str(error.value)


def test_windows_crt_rejects_old_version_and_reconciles_bundle_copies(tmp_path):
    from engineering.packaging.windows_crt import (
        REQUIRED_CRT_DLLS,
        collect_windows_crt,
        reconcile_windows_crt_binaries,
    )

    crt_dir = tmp_path / 'crt'
    crt_dir.mkdir()
    for name in REQUIRED_CRT_DLLS:
        (crt_dir / name).write_bytes(_minimal_pe(0x8664, name.encode()))

    with pytest.raises(ValueError, match='>= 14.52'):
        collect_windows_crt(crt_dir, read_version=lambda _: (14, 44, 35211, 0))

    collected = collect_windows_crt(crt_dir, read_version=lambda _: (14, 52, 37029, 0))
    toc = [
        ('VCRUNTIME140.dll', 'C:/Python313/VCRUNTIME140.dll', 'BINARY'),
        ('VCRUNTIME140_1.dll', 'C:/Python313/VCRUNTIME140_1.dll', 'BINARY'),
        ('PySide6\\MSVCP140.dll', 'C:/venv/PySide6/MSVCP140.dll', 'BINARY'),
        ('PySide6\\MSVCP140_1.dll', 'C:/venv/PySide6/MSVCP140_1.dll', 'BINARY'),
        ('shiboken6\\VCRUNTIME140.dll', 'C:/venv/shiboken6/VCRUNTIME140.dll', 'BINARY'),
        ('numpy.libs\\msvcp140-abc.dll', 'C:/venv/numpy.libs/msvcp140-abc.dll', 'BINARY'),
        ('native\\_tm1_solver.pyd', 'C:/build/_tm1_solver.pyd', 'BINARY'),
    ]
    reconciled = reconcile_windows_crt_binaries(toc, collected)
    names = [entry[0] for entry in reconciled]
    assert names == [
        'PySide6\\MSVCP140_1.dll',
        'numpy.libs\\msvcp140-abc.dll',
        'native\\_tm1_solver.pyd',
        'vcruntime140.dll',
        'vcruntime140_1.dll',
        'msvcp140.dll',
    ]
    assert [entry[1] for entry in reconciled[-3:]] == [src for src, _ in collected]


def test_windows_crt_rejects_mixed_x86_dll_and_replaced_collected_product(tmp_path, monkeypatch):
    import shutil
    from engineering.packaging.windows_crt import (
        REQUIRED_CRT_DLLS,
        collect_windows_crt,
        verify_collected_windows_crt,
    )

    crt_dir = tmp_path / 'explicit-crt'
    crt_dir.mkdir()
    for name in REQUIRED_CRT_DLLS:
        (crt_dir / name).write_bytes(_minimal_pe(0x8664, name.encode()))
    # Mixed x86 DLL (0x014c) with a qualifying version must be rejected for explicit CRT directory.
    (crt_dir / 'msvcp140.dll').write_bytes(_minimal_pe(0x014c, b'x86-msvcp140'))
    monkeypatch.setenv('TPMSHX_WINDOWS_CRT_DIR', str(crt_dir))
    with pytest.raises(ValueError, match='0x014c.*0x8664'):
        collect_windows_crt(read_version=lambda _: (14, 52, 37029, 0))

    # Restore valid x64 DLL and verify post-COLLECT checks.
    (crt_dir / 'msvcp140.dll').write_bytes(_minimal_pe(0x8664, b'x64-msvcp140'))
    collected = collect_windows_crt(read_version=lambda _: (14, 53, 38000, 0))
    bundle = tmp_path / 'dist' / 'SJTU-TPMSHX'
    internal = bundle / '_internal'
    internal.mkdir(parents=True)
    for src, _ in collected:
        shutil.copy2(src, internal / Path(src).name)
    # Non-matching satellite/hashed names stay allowed.
    (internal / 'PySide6').mkdir()
    (internal / 'PySide6' / 'MSVCP140_1.dll').write_bytes(_minimal_pe(0x8664, b'satellite'))
    records = verify_collected_windows_crt(bundle, collected, read_version=lambda _: (14, 53, 38000, 0))
    assert [item['rel_path'] for item in records] == [f'_internal/{name}' for name in REQUIRED_CRT_DLLS]
    assert all(item['machine'] == '0x8664' and item['version'] == '14.53.38000.0' for item in records)

    # Correct three files in _internal plus an old DLL next to the EXE must be rejected.
    exe_sibling = bundle / 'MSVCP140.DLL'
    exe_sibling.write_bytes(_minimal_pe(0x8664, b'old-14.44-msvcp140'))
    with pytest.raises(ValueError, match=r"Duplicate Windows CRT base name msvcp140\.dll.*_internal/msvcp140\.dll.*MSVCP140\.DLL"):
        verify_collected_windows_crt(
            bundle,
            collected,
            read_version=lambda path: (14, 44, 35211, 0) if path == exe_sibling else (14, 53, 38000, 0),
        )
    exe_sibling.unlink()

    # Duplicate base name under _internal/PySide6 must be rejected with paths relative to bundle_root.
    dup = internal / 'PySide6' / 'MSVCP140.dll'
    shutil.copy2(crt_dir / 'msvcp140.dll', dup)
    with pytest.raises(ValueError, match=r"Duplicate Windows CRT base name msvcp140\.dll.*_internal/msvcp140\.dll.*_internal/PySide6/MSVCP140\.dll"):
        verify_collected_windows_crt(bundle, collected, read_version=lambda _: (14, 53, 38000, 0))
    dup.unlink()

    # Replaced product file (different hash, same valid version and x64 machine) must be rejected.
    (internal / 'msvcp140.dll').write_bytes(_minimal_pe(0x8664, b'tampered-msvcp140'))
    with pytest.raises(ValueError, match=r'_internal/msvcp140\.dll SHA-256.*differs from source'):
        verify_collected_windows_crt(bundle, collected, read_version=lambda _: (14, 53, 38000, 0))

    # Misplaced CRT DLL outside _internal root (both in PySide6 and next to EXE) must be rejected.
    (internal / 'msvcp140.dll').unlink()
    shutil.copy2(crt_dir / 'msvcp140.dll', internal / 'PySide6' / 'msvcp140.dll')
    with pytest.raises(ValueError, match=r'must reside at _internal root, found _internal/PySide6/msvcp140\.dll'):
        verify_collected_windows_crt(bundle, collected, read_version=lambda _: (14, 53, 38000, 0))
    (internal / 'PySide6' / 'msvcp140.dll').unlink()
    shutil.copy2(crt_dir / 'msvcp140.dll', bundle / 'msvcp140.dll')
    with pytest.raises(ValueError, match=r'must reside at _internal root, found msvcp140\.dll'):
        verify_collected_windows_crt(bundle, collected, read_version=lambda _: (14, 53, 38000, 0))


def test_windows_crt_rejects_unreadable_bundle_subdirectory(tmp_path, monkeypatch):
    import os
    import shutil
    from engineering.packaging.windows_crt import (
        REQUIRED_CRT_DLLS,
        collect_windows_crt,
        verify_collected_windows_crt,
    )

    crt_dir = tmp_path / 'crt'
    crt_dir.mkdir()
    for name in REQUIRED_CRT_DLLS:
        (crt_dir / name).write_bytes(_minimal_pe(0x8664, name.encode()))
    collected = collect_windows_crt(crt_dir, read_version=lambda _: (14, 52, 37029, 0))

    bundle = tmp_path / 'dist' / 'SJTU-TPMSHX'
    internal = bundle / '_internal'
    internal.mkdir(parents=True)
    for src, _ in collected:
        shutil.copy2(src, internal / Path(src).name)
    plugins = bundle / 'plugins'
    plugins.mkdir()
    (plugins / 'MSVCP140.DLL').write_bytes(_minimal_pe(0x8664, b'old-14.44-msvcp140'))

    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel32.CreateFileW.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        ]
        kernel32.CreateFileW.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        invalid_handle = wintypes.HANDLE(-1).value
        handle = kernel32.CreateFileW(
            str(plugins), 0x80000000, 0, None, 3, 0x02000000, None,
        )
        assert handle != invalid_handle, f'CreateFileW failed: {ctypes.get_last_error()}'
        try:
            with pytest.raises(OSError, match=r'Cannot enumerate collected desktop directory plugins'):
                verify_collected_windows_crt(bundle, collected, read_version=lambda _: (14, 52, 37029, 0))
        finally:
            kernel32.CloseHandle(handle)
    else:
        real_scandir = os.scandir
        target = plugins.resolve()

        def fail_plugins(path='.'):
            if Path(path).resolve() == target:
                raise PermissionError(13, 'Permission denied', str(path))
            return real_scandir(path)

        with monkeypatch.context() as context:
            context.setattr(os, 'scandir', fail_plugins)
            with pytest.raises(OSError, match=r'Cannot enumerate collected desktop directory plugins'):
                verify_collected_windows_crt(bundle, collected, read_version=lambda _: (14, 52, 37029, 0))

    # Once readable again, the hidden duplicate DLL in plugins is caught.
    with pytest.raises(ValueError, match=r"Duplicate Windows CRT base name msvcp140\.dll.*_internal/msvcp140\.dll.*plugins/MSVCP140\.DLL"):
        verify_collected_windows_crt(bundle, collected, read_version=lambda _: (14, 52, 37029, 0))


def test_desktop_spec_verifies_collected_windows_crt():
    import ast

    root = Path(__file__).resolve().parents[3]
    source = (root / 'engineering/packaging/desktop.spec').read_text(encoding='utf-8')
    tree = ast.parse(source)
    calls = [
        (node.lineno, node.func.id)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id in ('COLLECT', 'verify_collected_windows_crt')
    ]
    calls.sort()
    names = [name for _, name in calls]
    assert names == ['COLLECT', 'verify_collected_windows_crt']
