"""Release native owners when an interrupt follows a successful transfer."""
import dis
import gc
from contextlib import closing
from threading import Event, Thread, get_ident
import sys
import weakref

import numpy as np
from pathlib import Path

import pytest

from tests.python.native_adapters import test_native_run_adapter as plane

from tests.python.native.shared_library import library_path
from tm1.preprocess.api import prepare_case
from tm1.run_control.module_ports import RunControl
from tm1.run_control.diagnostics import ChokedFlowError, WaterStateError
from tm1.run_control.cancellation import CancelledError
from tm1.solvers.api import run_case
from tm1.solvers import full_2d, full_3d
from tm1.cpp_interface import full_2d_stage
from tm1.cpp_interface import full_3d_stage
from tests.python import native_stage_support


@pytest.mark.parametrize('boundary', ['create', 'restore', 'snapshot', 'take_result'])
@pytest.mark.parametrize('exception', [KeyboardInterrupt, SystemExit])
def test_3d_interrupt_after_native_transfer_releases_owner(boundary, exception, monkeypatch):
    library = library_path()
    control = RunControl(native_library=str(library), cpu_threads=2)
    config = native_stage_support.volume_configuration()
    case = prepare_case(config, case_id='ownership-transfer')

    def execute(**kwargs):
        return run_case(case, control, **kwargs)

    states = []
    if boundary == 'restore':
        execute(checkpoint=states.append)
        assert states
    driver = full_3d_stage.StageDriver(library)
    module = driver.module
    original_run_type = module.Run3D
    original_close = original_run_type.close
    sentinel = exception('interrupt after native ' + boundary)
    closed, transferred = [], []

    def tracked_close(run):
        original_close(run)
        with pytest.raises(ValueError, match='closed'):
            _ = run.phase
        closed.append(id(run))

    class InterruptingRun:
        def __init__(self, *args):
            self._run = original_run_type(*args)
            if boundary in ('create', 'restore'):
                transferred.append(id(self._run))
                self._run.close()
                raise sentinel

        def drive(self, predicate=None):
            return self._run.drive(predicate)

        def snapshot(self):
            state = self._run.snapshot()
            if boundary == 'snapshot':
                transferred.append(id(self._run))
                raise sentinel
            return state

        def take_result(self, emit_audit=False):
            capture = self._run.take_result(emit_audit)
            if boundary == 'take_result':
                transferred.append(id(self._run))
                raise sentinel
            return capture

        def close(self):
            self._run.close()

    monkeypatch.setattr(original_run_type, 'close', tracked_close)
    monkeypatch.setattr(driver, 'run_type', InterruptingRun)
    monkeypatch.setattr(full_3d_stage, 'StageDriver', lambda *args, **kwargs: driver)

    def forbidden(*args, **kwargs):
        pytest.fail('an interrupted transfer must not publish a FieldResult')
    monkeypatch.setattr(full_3d, 'capture_result', forbidden)
    options = dict(checkpoint=lambda state: None, checkpoint_due=lambda: boundary == 'snapshot')
    if states:
        options['resume_state'] = states[0]
    with pytest.raises(exception) as caught:
        execute(**options)
    assert caught.value is sentinel
    assert len(transferred) == 1
    assert closed == transferred
    monkeypatch.undo()
    assert execute().run_status['execution'] == 'completed'


def test_full_2d_capture_detaches_before_release_and_survives_second_solve(monkeypatch):
    from tm1.postprocess.api import evaluate

    library = library_path()
    control = RunControl(native_library=str(library), cpu_threads=1)
    _, case_one = plane._case(False, ('air', 'water'))
    _, case_two = plane._case(True, ('water', 'sco2'))

    module = full_2d_stage.StageDriver(library).module
    original_close = module.Run2D.close
    original_capture = full_2d.capture_result
    events = []

    def tracked_close(run):
        original_close(run)
        with pytest.raises(ValueError, match='closed'):
            _ = run.phase
        events.append('release')

    def checked_capture(*args, **kwargs):
        # The native stage result must already be released before host assembly runs.
        events.append('capture')
        hv = kwargs['application_hv']
        assert isinstance(hv, tuple) and len(hv) == 2 and all(type(value) is float for value in hv)
        assert not callable(hv)
        assert kwargs['zone_summary'] is None or isinstance(kwargs['zone_summary'], dict)
        return original_capture(*args, **kwargs)

    monkeypatch.setattr(module.Run2D, 'close', tracked_close)
    monkeypatch.setattr(full_2d, 'capture_result', checked_capture)

    first = run_case(case_one, control)
    assert events == ['release', 'capture']
    snapshot_fields = {name: (arr.dtype, arr.shape, arr.tobytes()) for name, arr in first.fields.items()}
    snapshot_coeffs = dict(first.metadata['application']['coeffs'])
    first_metrics = {
        name: (metric.status, None if metric.value is None else float(metric.value))
        for name, metric in evaluate(first).metrics.items()
    }

    second = run_case(case_two, control)
    assert events == ['release', 'capture', 'release', 'capture']
    second_eval = evaluate(second)
    assert second_eval.source_result_id == second.result_id

    for name, (dtype, shape, raw_bytes) in snapshot_fields.items():
        actual = first.fields[name]
        assert actual.dtype == dtype and actual.shape == shape and actual.tobytes() == raw_bytes
    assert first.metadata['application']['coeffs'] == snapshot_coeffs
    after_metrics = {
        name: (metric.status, None if metric.value is None else float(metric.value))
        for name, metric in evaluate(first).metrics.items()
    }
    assert after_metrics == first_metrics


def test_full_3d_capture_detaches_before_release_and_survives_second_solve(monkeypatch):
    from tm1.postprocess.api import evaluate

    library = library_path()
    control = RunControl(native_library=str(library), cpu_threads=1)
    case_one = prepare_case(native_stage_support.volume_configuration(('air', 'water')), case_id='detach-3d-1')
    case_two = prepare_case(native_stage_support.volume_configuration(('water', 'sco2')), case_id='detach-3d-2')

    module = full_3d_stage.StageDriver(library).module
    original_close = module.Run3D.close
    original_capture = full_3d.capture_result
    events = []

    def tracked_close(run):
        original_close(run)
        with pytest.raises(ValueError, match='closed'):
            _ = run.phase
        events.append('release')

    def checked_capture(*args, **kwargs):
        events.append('capture')
        return original_capture(*args, **kwargs)

    monkeypatch.setattr(module.Run3D, 'close', tracked_close)
    monkeypatch.setattr(full_3d, 'capture_result', checked_capture)

    first = run_case(case_one, control)
    assert events == ['release', 'capture']
    snapshot_fields = {name: (arr.dtype, arr.shape, arr.tobytes()) for name, arr in first.fields.items()}
    first_metrics = {
        name: (metric.status, None if metric.value is None else float(metric.value))
        for name, metric in evaluate(first).metrics.items()
    }

    second = run_case(case_two, control)
    assert events == ['release', 'capture', 'release', 'capture']
    assert evaluate(second).source_result_id == second.result_id

    for name, (dtype, shape, raw_bytes) in snapshot_fields.items():
        actual = first.fields[name]
        assert actual.dtype == dtype and actual.shape == shape and actual.tobytes() == raw_bytes
    after_metrics = {
        name: (metric.status, None if metric.value is None else float(metric.value))
        for name, metric in evaluate(first).metrics.items()
    }
    assert after_metrics == first_metrics


@pytest.mark.parametrize('problem', [KeyboardInterrupt, StopIteration, MemoryError])
def test_volume_result_transfer_consumes_once_and_preserves_the_capture_error(monkeypatch, problem):
    case = prepare_case(native_stage_support.volume_configuration(), case_id='volume-take-once')
    control = RunControl(native_library=str(library_path()), cpu_threads=1)
    module, args = native_stage_support.volume_arguments(case, control)
    with closing(module.Run3D(*args)) as run:
        with pytest.raises(module.VolumeError, match='full 3D result is not available'):
            run.take_result()
        assert run.drive() == 0
        failure = problem('detaching transferred volume')
        def fail(*args):
            raise failure
        with monkeypatch.context() as patch:
            patch.setattr(np, 'frombuffer', fail)
            with pytest.raises(problem) as caught:
                run.take_result()
            assert caught.value is failure
        with pytest.raises(module.VolumeError, match='full 3D result is not available'):
            run.take_result()
    gc.collect()
    assert run_case(case, control).run_status['execution'] == 'completed'


def test_volume_run_retains_arrays_and_collects_callback_cycles():
    case = prepare_case(native_stage_support.volume_configuration(), case_id='volume-gc-cycle')
    control = RunControl(native_library=str(library_path()), cpu_threads=1)
    module, args = native_stage_support.volume_arguments(case, control)
    class Width(np.ndarray):
        pass
    width = args[0]['widths'][0].copy().view(Width)
    args[0]['widths'] = (width, args[0]['widths'][1], args[0]['widths'][2])
    def cancelled():
        return False
    args[5] = cancelled
    run = module.Run3D(*args)
    cancelled.run = run
    width.run = run
    refs = [weakref.ref(x) for x in (width, cancelled, run)]
    del args, width, cancelled
    gc.collect()
    assert all(ref() is not None for ref in refs)
    assert run.drive() == 0
    del run
    gc.collect()
    assert all(ref() is None for ref in refs)


_EXPORTER_STATE = {}


class _ObservableBufferExporter:
    def __init__(self, values, events=None):
        _EXPORTER_STATE[id(self)] = [np.ascontiguousarray(values, dtype=np.float64), 0, 0, events]

    @property
    def active(self):
        return _EXPORTER_STATE[id(self)][1]

    @property
    def released(self):
        return _EXPORTER_STATE[id(self)][2]

    def __buffer__(self, flags):
        entry = _EXPORTER_STATE[id(self)]
        entry[1] += 1
        return memoryview(entry[0])

    def __release_buffer__(self, view):
        view.release()
        entry = _EXPORTER_STATE[id(self)]
        entry[1] -= 1
        entry[2] += 1
        if entry[3] is not None:
            entry[3].append('released')
            if entry[1] == 0:
                _EXPORTER_STATE.pop(id(self), None)


class _DlpackOnlyExporter:
    def __init__(self, values):
        self._array = np.ascontiguousarray(values, dtype=np.float64)

    def __dlpack__(self, *args, **kwargs):
        return self._array.__dlpack__(*args, **kwargs)

    def __dlpack_device__(self):
        return self._array.__dlpack_device__()


def test_volume_run_holds_exported_buffer_until_close_and_resume_release():
    case = prepare_case(native_stage_support.volume_configuration(), case_id='volume-buffer-exporter')
    control = RunControl(native_library=str(library_path()), cpu_threads=1)
    module, args = native_stage_support.volume_arguments(case, control)

    try:
        first = _ObservableBufferExporter(args[0]['widths'][0])
        first_saved = dict(args[0], widths=(first, args[0]['widths'][1], args[0]['widths'][2]))
        with closing(module.Run3D(first_saved, *args[1:])) as run:
            assert (first.active, first.released) == (1, 0)
            assert run.advance() == 6
            assert (first.active, first.released) == (1, 0)
            assert run.drive(lambda: True) == -1
            assert (first.active, first.released) == (1, 0)
            state = run.snapshot()
            assert (first.active, first.released) == (1, 0)
        assert (first.active, first.released) == (0, 1)

        resumed_exporter = _ObservableBufferExporter(args[0]['widths'][0])
        resumed_saved = dict(args[0], widths=(resumed_exporter, args[0]['widths'][1], args[0]['widths'][2]))
        def cancelled():
            return False
        resumed = module.Run3D(resumed_saved, *args[1:5], cancelled, *args[6:-1], state)
        assert (resumed_exporter.active, resumed_exporter.released) == (1, 0)
        resumed_exporter.run = resumed
        cancelled.run = resumed
        refs = [weakref.ref(x) for x in (resumed_exporter, cancelled, resumed)]
        assert resumed.phase == int(state['state.phase'][0])
        assert resumed.drive() == 0
        assert (resumed_exporter.active, resumed_exporter.released) == (1, 0)
        del resumed_saved, cancelled, resumed
        gc.collect()
        assert all(ref() is not None for ref in refs)
        assert (resumed_exporter.active, resumed_exporter.released) == (1, 0)
        resumed_exporter.run.close()
        assert (resumed_exporter.active, resumed_exporter.released) == (0, 1)
        del resumed_exporter
        gc.collect()
        assert all(ref() is None for ref in refs)

        # Also prove cyclic GC breaks the cycle and releases the exported buffer without explicit close().
        events = []
        cyclic_exporter = _ObservableBufferExporter(args[0]['widths'][0], events=events)
        cyclic_saved = dict(args[0], widths=(cyclic_exporter, args[0]['widths'][1], args[0]['widths'][2]))
        cyclic_run = module.Run3D(cyclic_saved, *args[1:-1], state)
        cyclic_exporter.run = cyclic_run
        cyclic_refs = [weakref.ref(cyclic_exporter), weakref.ref(cyclic_run)]
        del cyclic_saved, cyclic_exporter, cyclic_run
        gc.collect()
        assert all(ref() is None for ref in cyclic_refs)
        assert events == ['released']
    finally:
        _EXPORTER_STATE.clear()


def test_volume_run_rejects_dlpack_only_and_raw_capsule_inputs():
    case = prepare_case(native_stage_support.volume_configuration(), case_id='volume-reject-dlpack')
    control = RunControl(native_library=str(library_path()), cpu_threads=1)
    module, args = native_stage_support.volume_arguments(case, control)

    dl_exporter = _DlpackOnlyExporter(args[0]['widths'][0])
    dl_saved = dict(args[0], widths=(dl_exporter, args[0]['widths'][1], args[0]['widths'][2]))
    with pytest.raises(TypeError, match='buffer protocol'):
        module.Run3D(dl_saved, *args[1:])

    capsule = np.array(args[0]['widths'][0], dtype=np.float64, copy=True).__dlpack__()
    cap_saved = dict(args[0], widths=(capsule, args[0]['widths'][1], args[0]['widths'][2]))
    with pytest.raises(TypeError, match='buffer protocol'):
        module.Run3D(cap_saved, *args[1:])


def test_volume_run_propagates_buffer_interrupt_without_dlpack_fallback():
    case = prepare_case(native_stage_support.volume_configuration(), case_id='volume-buffer-interrupt')
    control = RunControl(native_library=str(library_path()), cpu_threads=1)
    module, args = native_stage_support.volume_arguments(case, control)
    interrupt = KeyboardInterrupt('stop-buffer-export')
    dlpack_called = []

    class InterruptingDualExporter:
        def __init__(self, values):
            self._array = np.ascontiguousarray(values, dtype=np.float64)

        def __buffer__(self, flags):
            raise interrupt

        def __dlpack__(self, *args, **kwargs):
            dlpack_called.append(True)
            return self._array.__dlpack__(*args, **kwargs)

        def __dlpack_device__(self):
            return self._array.__dlpack_device__()

    exporter = InterruptingDualExporter(args[0]['widths'][0])
    bad_saved = dict(args[0], widths=(exporter, args[0]['widths'][1], args[0]['widths'][2]))
    with pytest.raises(KeyboardInterrupt) as caught:
        module.Run3D(bad_saved, *args[1:])
    assert caught.value is interrupt
    assert not dlpack_called


def test_volume_binding_rejects_boolean_and_invalid_inputs():
    case = prepare_case(native_stage_support.volume_configuration(), case_id='volume-type-checks')
    control = RunControl(native_library=str(library_path()), cpu_threads=1)
    module, args = native_stage_support.volume_arguments(case, control)
    with pytest.raises(TypeError, match='bool'):
        module.Run3D(*args[:4], True, *args[5:])
    bad_topology = dict(args[0], topology=True)
    with pytest.raises(TypeError, match='Boolean'):
        module.Run3D(bad_topology, *args[1:])
    bad_shape = dict(args[0], shape=(True, args[0]['shape'][1], args[0]['shape'][2]))
    with pytest.raises(TypeError, match='Boolean'):
        module.Run3D(bad_shape, *args[1:])
    bad_tol = dict(args[1], outer_tol_K=True)
    with pytest.raises(TypeError, match='Boolean'):
        module.Run3D(args[0], bad_tol, *args[2:])
    bad_count = dict(args[1], max_iter_simple=True)
    with pytest.raises(TypeError, match='Boolean'):
        module.Run3D(args[0], bad_count, *args[2:])
    with pytest.raises(module.VolumeError, match='0 or 1'):
        module.admit_volume_flow(2)
    with closing(module.Run3D(*args)) as run:
        assert run.drive() == 0
        with pytest.raises(TypeError):
            run.take_result(1)


@pytest.mark.parametrize('problem', [KeyboardInterrupt, StopIteration, MemoryError])
def test_plane_result_transfer_consumes_once_and_preserves_the_capture_error(monkeypatch, problem):
    _, case = plane._case()
    module, args = native_stage_support.plane_arguments(case, plane._control([]))
    with closing(module.Run2D(*args)) as run:
        with pytest.raises(module.PlaneError, match='full 2D result is not available'):
            run.take_result()
        assert run.drive() == 0
        failure = problem('detaching transferred plane')
        def fail(*args):
            raise failure
        with monkeypatch.context() as patch:
            patch.setattr(np, 'frombuffer', fail)
            with pytest.raises(problem) as caught:
                run.take_result()
            assert caught.value is failure
        with pytest.raises(module.PlaneError, match='full 2D result is not available'):
            run.take_result()
    gc.collect()
    assert run_case(case, plane._control([])).run_status['execution'] == 'completed'


def test_plane_run_retains_arrays_and_collects_callback_cycles():
    _, case = plane._case()
    module, args = native_stage_support.plane_arguments(case, plane._control([]))
    class Width(np.ndarray):
        pass
    width = args[0]['widths'][0].copy().view(Width)
    args[0]['widths'] = (width, args[0]['widths'][1])
    def cancelled():
        return False
    args[5] = cancelled
    run = module.Run2D(*args)
    cancelled.run = run
    width.run = run
    refs = [weakref.ref(x) for x in (width, cancelled, run)]
    del args, width, cancelled
    gc.collect()
    assert all(ref() is not None for ref in refs)
    assert run.drive() == 0
    del run
    gc.collect()
    assert all(ref() is None for ref in refs)


def _call_native(function, args):
    return function(*args)


def _with_python_thread(exercise):
    caller = get_ident()
    call_offset = next(instruction.offset for instruction in dis.get_instructions(_call_native)
                       if instruction.opname == 'CALL_FUNCTION_EX')
    step, sampled, observed, finished = Event(), Event(), Event(), Event()

    def observe():
        sampled.set()
        while True:
            step.wait()
            step.clear()
            if finished.is_set():
                return
            frame = sys._current_frames()[caller]
            # Count only the native call itself. Python callbacks have another top frame.
            if frame.f_code is _call_native.__code__ and frame.f_lasti == call_offset:
                observed.set()
            sampled.set()

    def call(function, *args):
        sampled.clear()
        step.set()
        try:
            return _call_native(function, args)
        finally:
            assert sampled.wait(5), 'The observer did not sample the native call'

    thread = Thread(target=observe)
    thread.start()
    previous = sys.getswitchinterval()
    try:
        assert sampled.wait(5), 'The observer did not start'
        sys.setswitchinterval(10.)
        for _ in range(100):
            value = exercise(call)
            if observed.is_set():
                return value
        pytest.fail('The observer did not run Python inside the native call')
    finally:
        sys.setswitchinterval(previous)
        finished.set()
        step.set()
        thread.join()


@pytest.mark.parametrize('entry', ['ports_complete', 'plane_zones', 'check_plane_mesh'])
def test_plane_array_queries_release_the_gil_and_their_inputs(entry):
    module = full_2d_stage.StageDriver(library_path()).module
    width = np.ones(131072)
    small = np.ones(2)
    widths = (small, width)
    if entry == 'ports_complete':
        args = ([np.zeros((3, width.size)), np.zeros((2, width.size + 1))], 0, (width, width))
    elif entry == 'plane_zones':
        field = np.ones((2, width.size))
        args = (widths, (field,) * 3, np.zeros(field.shape, dtype=np.int32), 1,
                2., float(width.size), np.array([.25]), np.array([.5]))
    else:
        args = (widths, (np.arange(3.), np.arange(width.size + 1.)), (10., .01, .5, .5), (), ())
    ref = weakref.ref(width)
    result = _with_python_thread(lambda call, args=args: call(getattr(module, entry), *args))
    assert result is True if entry == 'check_plane_mesh' else result[2] == 0
    del args, width, widths
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize('entry', ['create', 'restore', 'advance', 'drive', 'snapshot', 'take_result'])
def test_plane_native_work_allows_thread_progress(entry):
    _, case = plane._case()
    module, args = native_stage_support.plane_arguments(case, plane._control([]))

    def exercise(call):
        if entry == 'create':
            call(module.Run2D, *args).close()
            return
        with closing(module.Run2D(*args)) as run:
            if entry == 'advance':
                # Initialization ends at outer_boundary. Test a numerical flow step.
                assert run.advance() == 1
                assert run.advance() == 6
            if entry in ('restore', 'snapshot'):
                assert run.drive(lambda: True) == -1
            if entry == 'restore':
                call(module.Run2D, *args[:-1], run.snapshot()).close()
            else:
                if entry == 'take_result':
                    assert run.drive() == 0
                call(getattr(run, entry))

    _with_python_thread(exercise)
    gc.collect()


def test_volume_mesh_query_releases_the_gil_and_its_inputs():
    module = full_3d_stage.StageDriver(library_path()).module
    width = np.ones(131072)
    small = np.ones(2)
    widths = (small, width, small)
    edges = (np.arange(3.), np.arange(width.size + 1.), np.arange(3.))
    axes = ((1, 0, 2, 1, 0, 2), (0, 1, 2, 0, 1, 2))
    args = (widths, edges, (10., .01, .5, .5), (), (), axes)
    ref = weakref.ref(width)
    result = _with_python_thread(lambda call, args=args: call(module.check_volume_mesh, *args))
    assert result is True
    del args, width, widths, edges
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize('entry', ['create', 'restore', 'advance', 'drive', 'snapshot', 'take_result'])
def test_volume_native_work_allows_thread_progress(entry):
    case = prepare_case(native_stage_support.volume_configuration(), case_id='volume-gil-' + entry)
    control = RunControl(native_library=str(library_path()), cpu_threads=1)
    module, args = native_stage_support.volume_arguments(case, control)

    class Width(np.ndarray):
        pass

    width = args[0]['widths'][0].copy().view(Width)
    args[0]['widths'] = (width, args[0]['widths'][1], args[0]['widths'][2])
    holder_refs = [weakref.ref(width)]

    def exercise(call, run_args=args):
        if entry == 'create':
            created = call(module.Run3D, *run_args)
            holder_refs.append(weakref.ref(created))
            created.close()
            return
        with closing(module.Run3D(*run_args)) as run:
            holder_refs.append(weakref.ref(run))
            if entry == 'advance':
                assert run.advance() == 6
            if entry in ('restore', 'snapshot'):
                assert run.drive(lambda: True) == -1
            if entry == 'restore':
                restored = call(module.Run3D, *run_args[:-1], run.snapshot())
                holder_refs.append(weakref.ref(restored))
                restored.close()
            else:
                if entry == 'take_result':
                    assert run.drive() == 0
                call(getattr(run, entry))

    _with_python_thread(exercise)
    del args, width, exercise
    gc.collect()
    assert all(ref() is None for ref in holder_refs)


@pytest.mark.parametrize('branch', ['final', 'inlet_extra'])
def test_copy_applicability_and_zone_temperatures_preserve_stop_iteration(monkeypatch, branch):
    from tm1.cpp_interface import _native_result as core
    from tm1.cpp_interface import _native_result_stage as wire
    from tm1.cpp_interface.solver_library import stage_capture

    sentinel = StopIteration('native-read-stop')

    class ExplodingRow(dict):
        def items(self):
            raise sentinel

    if branch == 'final':
        saved_inlet = ()
        value = dict(
            version='applicability_evidence_v1',
            inlet_recorded=True,
            inlet=[],
            final=[ExplodingRow(captured=True)],
            required=[],
        )
    else:
        saved_inlet = (dict(captured=True),)
        value = dict(
            version='applicability_evidence_v1',
            inlet_recorded=True,
            inlet=[dict(captured=True), ExplodingRow(captured=True)],
            final=[],
            required=[],
        )

    with pytest.raises(StopIteration) as caught:
        stage_capture.copy_applicability(value, saved_inlet)
    assert caught.value is sentinel

    def interrupted(*args):
        raise sentinel

    monkeypatch.setattr(core, 'array', interrupted)
    with pytest.raises(StopIteration) as caught:
        wire._zone_temperatures(([1.], [1.]), ([300.], [300.], [300.]), [[0]], [('z0', 7., .6)], (1., 1.), ((), ()))
    assert caught.value is sentinel


@pytest.mark.parametrize('status,expected', [
    (1, ValueError), (2, WaterStateError),
    (3, FloatingPointError), (4, ChokedFlowError), (5, RuntimeError), (6, CancelledError), (99, RuntimeError)])
def test_saved_error_uses_operation_registry(status, expected):
    problem = full_2d_stage._stage_error('tpmshx_run_saved_case_2d_v6', status, 'status message')
    assert type(problem) is expected and str(problem) == 'status message'
    assert problem.diagnostic['details']['status'] == status
    assert problem.diagnostic['details']['operation'] == 'tpmshx_run_saved_case_2d_v6'


@pytest.mark.parametrize('status,code,count', [(7, 'df.experiment_unavailable', 1),
                                               (8, 'df.velocity_outside_application', 2)])
def test_native_experiment_cause_chain_survives_pickle(status, code, count):
    import pickle
    messages = ('source text without a delimiter', 'HX velocity outside application window')
    problem = full_2d_stage._stage_error('tpmshx_run_saved_case_2d_v6', status,
        'unchanged outer message', 1, [(1, message) for message in messages[:count]])
    assert type(problem) is ValueError and str(problem) == 'unchanged outer message'
    assert problem.diagnostic['code'] == code and problem.diagnostic['details']['side'] == 'B'
    assert pickle.loads(pickle.dumps(problem)).diagnostic == problem.diagnostic
    cause = problem
    for message, row in zip(messages[:count], problem.diagnostic['details']['causes'], strict=True):
        cause = cause.__cause__
        assert str(cause) == row['message'] == message
        assert row['code'] == 'stage.invalid_input'
    assert cause.__cause__ is None


def test_zone_result_warning_stacklevel_and_solver_only_image_isolation(monkeypatch, tmp_path):
    import warnings
    import numpy as np
    from tm1.cpp_interface import _native_result as core
    from tm1.cpp_interface import _native_result_stage as wire
    from tm1.physical_models.zone_config import Zone, ZoneConfig
    from tests.python.native_adapters import test_native_prepare_spatial_adapter as spatial
    from tests.python.native_preparation_abi import _configuration_fluids

    # Pin floating-point RuntimeWarning provenance across the zone_temperatures wrapper.
    def fake_call(name, widths, temperatures, labels, count, *boundaries, stacklevel):
        core.notify([(1, 4, False)], stacklevel=stacklevel)
        return ([(0, (), (), (), ())] * count, [], [])

    monkeypatch.setattr(core, 'call', fake_call)
    widths = (np.array([1., 1.]), np.array([1., 1.]))
    temps = [np.full((2, 2), 300.) for _ in range(3)]
    zone_id = np.array([[0, 0], [1, 1]], dtype=np.int32)
    zones = [Zone('a', 0., .5, 7., .6), Zone('b', .5, 1., 7., .6)]
    cfg = dict(z_axis='x', za=dict(zone_id=zone_id), zone_config=ZoneConfig(zones=zones, tpms_type='Diamond', k_s=16.),
               L=2., H=2.)
    prepared = dict(energy_dx=widths[0], energy_dy=widths[1])

    with warnings.catch_warnings(record=True) as direct_caught:
        warnings.simplefilter('always')
        wire._zone_temperatures(widths, temps, zone_id, [('a', 7., .6), ('b', 7., .6)], (2., 2.), (([.5]), ()))
    assert len(direct_caught) == 1
    assert direct_caught[0].category is RuntimeWarning
    assert str(direct_caught[0].message) == 'divide by zero encountered in divide'
    assert direct_caught[0].filename.endswith('test_native_run_ownership.py')

    with warnings.catch_warnings(record=True) as host_caught:
        warnings.simplefilter('always')
        full_2d.zone_result(cfg, prepared, temps)
    assert len(host_caught) == 1
    assert host_caught[0].category is RuntimeWarning
    assert str(host_caught[0].message) == 'divide by zero encountered in divide'
    assert Path(host_caught[0].filename).parts[-2:] == ('solvers', 'full_2d.py')

    monkeypatch.undo()

    # Verify solver-only image isolation for discrete zones, continuous zones, and experimental D-F.
    discrete_cfg = spatial.configuration(monkeypatch, tmp_path, 'x')
    native_stage_support.bound_plane_controls(discrete_cfg)
    discrete_case = prepare_case(discrete_cfg, case_id='iso-discrete')

    _, cont_case = plane._case(True, ('air', 'water'))

    exp_cfg = _configuration_fluids('Gyroid', ('air', 'water'), mode='experimental')
    exp_cfg.geometry.L_cell_mm, exp_cfg.geometry.t_wall_mm = 7., .6
    exp_cfg.geometry.L_dom_m, exp_cfg.geometry.H_dom_m = .182, .042
    exp_case = prepare_case(exp_cfg, case_id='iso-exp')

    control = RunControl(native_library=str(library_path()), cpu_threads=1)
    with monkeypatch.context() as isolated:
        isolated.setenv('TPMSHX_PREPARATION_EXTENSION', str(tmp_path / 'missing-prep'))
        isolated.setenv('TPMSHX_RESULT_EXTENSION', str(tmp_path / 'missing-result'))
        isolated.setenv('TPMSHX_GEOMETRY_EXTENSION', str(tmp_path / 'missing-geom'))
        r_disc = run_case(discrete_case, control)
        r_cont = run_case(cont_case, control)
        r_exp = run_case(exp_case, control)
    from tm1.data_types.portable_data import mutable_data
    assert r_disc.run_status['execution'] == 'completed'
    assert len(r_disc.metadata['application']['zones']['stats']) == 2
    assert r_cont.run_status['execution'] == 'completed'
    assert mutable_data(r_cont.metadata['application']['zones']) == dict(
        axis_dir='continuous', boundaries=[], boundaries_x=[], boundaries_y=[], stats=[])
    assert r_exp.run_status['execution'] == 'completed'

