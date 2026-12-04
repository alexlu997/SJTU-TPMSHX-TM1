"""Check lazy result loading, float64/int32 normalization, and fixed warning rules."""
import gc
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import warnings
import weakref

import numpy as np
import pytest

from tests.python.native_thread_support import with_python_thread
from tm1.cpp_interface import _native_result as native
from tm1.cpp_interface import extensions


ROOT = Path(__file__).resolve().parents[3]


def test_cold_import_and_archived_result_read_do_not_load_native_code(tmp_path):
    from tm1.data_types.field_result import FieldResult
    from tm1.file_io.result_io import save_result

    grid = dict(dimension=2, length_unit='m', axis_order=('x', 'y'),
                dx=np.array([.1]), dy=np.array([.2]),
                x_edges=np.array([0., .1]), y_edges=np.array([0., .2]))
    result = FieldResult('archived-result', 'case', 'cpp', grid=grid,
        fields={'Ta': np.array([[310.]])},
        field_metadata={'Ta': dict(unit='K', axes=('x', 'y'), location='cell', state='raw last return')},
        run_status={'execution': 'completed', 'converged': False}, metadata={'dimension': 2})
    path = save_result(result, tmp_path / 'archived.h5')
    environment = dict(os.environ, TPMSHX_RESULT_EXTENSION=str(tmp_path / 'absent-result-image'))
    child = subprocess.run([sys.executable, '-c', r'''
import ctypes
import sys
import h5py
import numpy


def forbidden(*args, **kwargs):
    raise AssertionError('a cold import or file read attempted CDLL loading')


ctypes.CDLL = forbidden
from tm1.postprocess.api import evaluate
from tm1.cpp_interface import _native_result as native
from tm1.file_io.result_io import load_result
result = load_result(sys.argv[1])
assert result.result_id == 'archived-result'
assert result.fields['Ta'][0, 0] == 310.
assert result.run_status['converged'] is False
from tm1.cpp_interface import extensions
assert not extensions._loaded and 'tm1.cpp_interface._tm1_result' not in sys.modules
for prefix in ('tm1.solvers', 'tm1.preprocess',
               'CoolProp', 'PySide6', 'PyQt5', 'PyQt6'):
    assert not any(name == prefix or name.startswith(prefix + '.') for name in sys.modules), prefix
''', str(path)], cwd=ROOT, env=environment, capture_output=True, text=True, timeout=30)
    assert child.returncode == 0, child.stdout + child.stderr


@pytest.mark.parametrize('system,machine,host,name', [
    ('darwin', 'arm64', 'macos-arm64', '_tm1_result.abi3.so'),
    ('win32', 'AMD64', 'windows-x64', '_tm1_result.pyd'),
    ('linux', 'x86_64', 'linux-x86_64', '_tm1_result.abi3.so'),
])
def test_default_and_frozen_paths_use_only_the_result_image(tmp_path, monkeypatch, system, machine, host, name):
    monkeypatch.delenv('TPMSHX_RESULT_EXTENSION', raising=False)
    monkeypatch.setattr(extensions.sys, 'platform', system)
    monkeypatch.setattr(extensions.platform, 'machine', lambda: machine)
    monkeypatch.setattr(extensions, 'PUBLISHED_LIBRARY_DIR', tmp_path / 'native/lib')
    monkeypatch.setattr(extensions.sys, 'frozen', False, raising=False)
    selected = tmp_path / 'native/lib' / host / name
    selected.parent.mkdir(parents=True)
    selected.write_bytes(b'path-selection fixture')
    assert extensions._path('result', None) == selected.resolve()
    frozen = tmp_path / 'bundle/native' / name
    frozen.parent.mkdir(parents=True)
    frozen.write_bytes(b'path-selection fixture')
    monkeypatch.setattr(extensions.sys, 'frozen', True, raising=False)
    monkeypatch.setattr(extensions.sys, '_MEIPASS', str(frozen.parent.parent), raising=False)
    assert extensions._path('result', None) == frozen.resolve()


@pytest.mark.parametrize('stage', ['result', 'preparation', 'solver'] if sys.platform in ('darwin', 'win32') else ['result'])
def test_selection_failures_and_two_builds_in_separate_processes(tmp_path, stage):
    import shutil

    selected = extensions.load(stage).path
    original = tmp_path / 'A' / selected.name
    retained = tmp_path / 'retained' / selected.name
    second = tmp_path / 'B' / selected.name
    for target in (original, retained, second):
        target.parent.mkdir()
        shutil.copy2(selected, target)
    # Give the second loadable image distinct bytes without changing the numerical code.
    if sys.platform == 'darwin':
        subprocess.run(['codesign', '--force', '--sign', '-', '--identifier', 'tm1.test.second', second], check=True)
    else:
        with second.open('ab') as stream:
            stream.write(b'TM1 loader qualification')
    assert original.read_bytes() != second.read_bytes()
    child = """
import os, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tm1.cpp_interface import extensions
stage = sys.argv[1]
a, retained, b = map(Path, sys.argv[2:])
os.environ['TPMSHX_' + stage.upper() + '_EXTENSION'] = ' '
try:
    extensions.load(stage)
except RuntimeError as exc:
    assert f'must name a prebuilt {stage} extension' in str(exc)
else:
    raise AssertionError('empty override')
for missing in (b.with_name('missing'), b.with_name('invalid' + b.suffix)):
    if 'invalid' in missing.name:
        missing.write_bytes(b'invalid result image')
    try:
        extensions.load(stage, missing)
    except (OSError, ImportError):
        assert f'tm1.cpp_interface._tm1_{stage}' not in sys.modules
    else:
        raise AssertionError(missing)
with ThreadPoolExecutor(max_workers=4) as pool:
    builds = list(pool.map(lambda _: extensions.load(stage, a), range(8)))
first = builds[0]
assert all(build is first for build in builds)
assert first.module is sys.modules[f'tm1.cpp_interface._tm1_{stage}']
assert extensions.load(stage, retained) is first
if stage == 'preparation':
    assert not hasattr(first, 'cdll')
if stage == 'solver':
    from tm1.cpp_interface import full_2d_stage, full_3d_stage
    from tm1.cpp_interface.quick_design import QuickSolver
    assert QuickSolver(retained).module is first.module
    assert full_2d_stage.StageDriver(retained, table_directory=None).module is first.module
    assert full_3d_stage.StageDriver(retained, table_directory=None).module is first.module
    assert not hasattr(first, 'cdll')
if os.name != 'nt':
    b.replace(a)
    b = a
try:
    extensions.load(stage, b)
except RuntimeError as exc:
    assert str(a) in str(exc) and str(b) in str(exc) and 'new process' in str(exc)
else:
    raise AssertionError('a second image loaded')
"""
    subprocess.run([sys.executable, '-c', child, stage, original, retained, second], cwd=ROOT, check=True)
    path = second if os.name == 'nt' else original
    subprocess.run([sys.executable, '-c',
        "from tm1.cpp_interface.extensions import load; import sys; "
        "assert load(sys.argv[1], sys.argv[2]).module.INTERFACE_VERSION == int(sys.argv[3])",
        stage, path, str(extensions._VERSIONS[stage])], cwd=ROOT, check=True)


@pytest.mark.parametrize('fault', ['version', 'initialization', 'replacement'])
def test_first_load_error_retention(fault, monkeypatch, tmp_path):
    from importlib.machinery import ModuleSpec
    from types import ModuleType

    path = tmp_path / '_tm1_result.abi3.so'
    path.write_bytes(b'first image')
    monkeypatch.setattr(extensions, '_loaded', {})
    monkeypatch.setattr(extensions, '_changed', {})
    monkeypatch.delitem(sys.modules, 'tm1.cpp_interface._tm1_result', raising=False)
    attempts = []

    class Loader:
        def create_module(self, spec):
            attempts.append(spec.name)
            if len(attempts) == 1 and fault == 'initialization':
                raise ImportError('PyInit failed')
            return ModuleType(spec.name)

        def exec_module(self, module):
            module.INTERFACE_VERSION = 0 if len(attempts) == 1 and fault == 'version' else 3
            if fault == 'replacement':
                path.write_bytes(b'replaced during first load')

    monkeypatch.setattr(extensions.importlib.util, 'spec_from_file_location',
                        lambda name, path: ModuleSpec(name, Loader()))
    with pytest.raises((RuntimeError, ImportError)) as first:
        extensions.load('result', path)
    assert not extensions._loaded and 'tm1.cpp_interface._tm1_result' not in sys.modules
    if fault == 'replacement':
        with pytest.raises(RuntimeError) as second:
            extensions.load('result', path)
        assert str(first.value) == str(second.value) and len(attempts) == 1
    else:
        assert extensions.load('result', path).module.INTERFACE_VERSION == 3 and len(attempts) == 2


def test_float64_array_normalization_preserves_shape_and_nonfinite_values():
    native_source = np.array([[1.25, np.nan], [np.inf, -np.inf]], dtype=np.float64)
    packed = native.array(native_source)
    assert np.shares_memory(packed, native_source) and packed.shape == (2, 2)
    np.testing.assert_array_equal(packed, native_source)

    strided = np.arange(24, dtype='>f4').reshape(4, 6)[::-1, ::2]
    packed_strided = native.array(strided)
    assert packed_strided.dtype == np.float64 and packed_strided.flags['C_CONTIGUOUS']
    np.testing.assert_array_equal(packed_strided, strided.astype(np.float64))

    scalar_array = native.array(3.5)
    assert scalar_array.ndim == 0 and scalar_array.shape == () and scalar_array[()] == 3.5

    empty = native.array(np.empty((0, 3), dtype=np.float32))
    assert empty.size == 0 and empty.shape == (0, 3)


@pytest.mark.parametrize('value', [True, np.bool_(False), np.array([True, False]),
                                   1. + 2.j, np.array([1. + 2.j]), 'text', np.array(['a']),
                                   np.array([1.], dtype=object), None])
def test_float64_array_rejects_non_real_types(value):
    with pytest.raises(TypeError):
        native.array(value)


def test_int32_labels_normalization_and_bounds():
    source = np.array([[0, 2], [-1, 5]], dtype=np.int32)
    packed = native.labels(source)
    assert np.shares_memory(packed, source)
    assert packed.shape == (2, 2)
    packed_i64 = native.labels(np.array([0, 1, 2], dtype=np.int64)[::-1])
    assert packed_i64.dtype == np.int32 and packed_i64.flags['C_CONTIGUOUS']
    np.testing.assert_array_equal(packed_i64, [2, 1, 0])
    with pytest.raises(ValueError, match='int32'):
        native.labels(np.array([2**31], dtype=np.int64))
    with pytest.raises(ValueError, match='int32'):
        native.labels(np.array([2**31], dtype=np.uint64))


@pytest.mark.parametrize('value', [True, np.array([True]), 1.5, np.array([1.0]),
                                   1. + 2.j, '0', np.array([0], dtype=object)])
def test_int32_labels_reject_non_integer_types(value):
    with pytest.raises(TypeError):
        native.labels(value)


@pytest.mark.parametrize('boolean', [True, np.bool_(True), np.array(True)])
@pytest.mark.parametrize('normalize', [native.array, native.labels])
def test_numeric_buffers_reject_boolean_elements_before_promotion(boolean, normalize):
    with pytest.raises(TypeError, match='bool'):
        normalize(([0, boolean],))


@pytest.mark.parametrize('value,expected', [
    (1.25, 1.25), (3, 3.0), (np.float32(1.5), 1.5), (np.int64(-7), -7.0),
    (np.array(2.25), 2.25), (float('inf'), float('inf')),
])
def test_scalar_normalizes_real_numbers_to_float(value, expected):
    result = native.scalar(value)
    assert type(result) is float and result == expected


def test_scalar_allows_nan_and_rejects_invalid_types():
    assert np.isnan(native.scalar(float('nan')))
    for bad in (True, np.bool_(True), 1. + 2.j, '3.5', None, object(), np.array([1.]), np.array(True)):
        with pytest.raises(TypeError):
            native.scalar(bad)


def test_fixed_warning_rule_ignores_numpy_errstate_and_underflow():
    events = [(15, 4, False), (6, 3, True)]

    calls = []
    previous_handler = np.geterrcall()
    np.seterrcall(lambda msg, flag: calls.append((msg, flag)))
    try:
        with warnings.catch_warnings(record=True) as emitted, np.errstate(all='raise'):
            warnings.simplefilter('always')
            native.notify(events, stacklevel=2)
    finally:
        np.seterrcall(previous_handler)

    assert calls == []
    assert [(item.category, str(item.message)) for item in emitted] == [
        (RuntimeWarning, 'divide by zero encountered in divide'),
        (RuntimeWarning, 'overflow encountered in divide'),
        (RuntimeWarning, 'invalid value encountered in divide'),
        (RuntimeWarning, 'overflow encountered in scalar multiply'),
    ]
    assert all(item.filename == __file__ for item in emitted)


def test_wire_fp_events_precede_the_terminal_numeric_cause(monkeypatch):
    module = SimpleNamespace(pressure_square=lambda value: (None, [(10, 3, False)], 4, 3, 0, 0, 'later numerical cause'))
    monkeypatch.setattr(extensions, 'load', lambda stage: SimpleNamespace(module=module))
    with warnings.catch_warnings(record=True) as emitted, np.errstate(all='raise'):
        warnings.simplefilter('always')
        with pytest.raises(ValueError, match='later numerical cause'):
            native.call('pressure_square', 3.)
    assert [str(item.message) for item in emitted] == [
        'overflow encountered in multiply', 'invalid value encountered in multiply']


@pytest.mark.parametrize('status,cause,number,kind', [
    (1, 0, 0, ValueError), (2, 0, 0, MemoryError), (4, 1, 0, ZeroDivisionError),
    (4, 2, 34, OverflowError), (4, 4, 0, TypeError), (4, 5, 0, IndexError),
    (4, 99, 0, RuntimeError), (99, 0, 0, RuntimeError)])
def test_primitive_status_preserves_the_python_exception(status, cause, number, kind):
    with pytest.raises(kind) as caught:
        native.check(status, cause, number, 'terminal cause')
    if number:
        assert caught.value.args == (number, os.strerror(number))


@pytest.mark.parametrize('entry', ['array_checks', 'zone_temperatures', 'query'])
def test_python_thread_runs_during_long_native_calculations(entry):
    from dataclasses import replace
    from tm1.cpp_interface import _native_result_stage as stage, result_evaluation
    from tm1.postprocess.evaluation import _declaration_dimension, _raw_field_names
    from tests.python.postprocess_tm1.test_qualification import qualified_result

    module = extensions.load('result').module
    # Use a larger array for fast scan entries so the GIL-free window exceeds OS wake latency.
    side = 640 if entry == 'zone_temperatures' else 2048
    data = np.ones((side, side))
    if entry == 'array_checks':
        args = (data,)
        ref = weakref.ref(data)
    elif entry == 'zone_temperatures':
        args = ([np.ones(n) for n in data.shape], [data] * 3, np.zeros(data.shape, dtype=np.int32),
                1, 1., 1., np.empty(0), np.empty(0))
        ref = weakref.ref(data)
    else:
        field = qualified_result(3)
        field = replace(field, fields=dict(field.fields, extra=data))
        packed = stage._Evidence()
        tree = packed.pack(field, result_evaluation.QUALIFICATION, _declaration_dimension, _raw_field_names,
                           module.saved_gate_names)
        ref = weakref.ref(tree['fields']['extra'])
        args = (tree, stage._Fault, result_evaluation.QUALIFICATION, None, {}, lambda events: None)
        del field, packed, tree
    function = getattr(module, entry)

    def exercise(call, args=args):
        result = call(function, *args)
        assert result[2] == 0
        return result

    result = with_python_thread(exercise, attempts=20)
    del exercise, args, data
    gc.collect()
    assert ref() is None
    assert result[2] == 0


def test_with_python_thread_fails_when_native_call_holds_the_gil():
    from functools import partial
    import time

    calls = 0

    def exercise_held(call):
        nonlocal calls
        calls += 1
        return call(sum, range(200_000))

    with pytest.raises(pytest.fail.Exception, match='observer did not run Python'):
        with_python_thread(exercise_held, attempts=5)
    assert calls == 5

    callback_calls = 0
    yielding_sort = partial(sorted, key=lambda value: (time.sleep(0), -value))

    def exercise_callback(call):
        nonlocal callback_calls
        callback_calls += 1
        return call(yielding_sort, range(20))

    with pytest.raises(pytest.fail.Exception, match='observer did not run Python'):
        with_python_thread(exercise_callback, attempts=3)
    assert callback_calls == 3
