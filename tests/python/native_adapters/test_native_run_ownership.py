"""Release native owners when an interrupt follows a successful transfer."""
import ctypes as ct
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
    run_type = full_3d_stage.SavedRun
    runtime = full_3d_stage.open_library(library, None)
    native = runtime[1]
    monkeypatch.setattr(full_3d_stage, 'open_library', lambda *args: runtime)

    def execute(**kwargs):
        return run_case(case, control, **kwargs)

    states = []
    if boundary == 'restore':
        execute(checkpoint=states.append)
        assert states
    prefix = 'tpmshx_stage_run_3d'
    entries = dict(run=prefix + '_release_run_v1', snapshot='tpmshx_run_state_release_v1',
                   result=prefix + '_release_v1')
    originals, released, transferred = {}, [], []

    def owner(value, kind):
        return value.value if kind == 'run' else value.owner

    def tracked(kind, function):
        def release(pointer):
            previous = owner(pointer._obj, kind)
            function(pointer)
            if previous:
                assert not owner(pointer._obj, kind)
                released.append((kind, previous))
        return release

    for kind, entry in entries.items():
        originals[kind] = getattr(native, entry)
        monkeypatch.setattr(native, entry, tracked(kind, originals[kind]))

    sentinel = exception('interrupt after native ' + boundary)
    original_call = run_type._call
    kind = 'run' if boundary in ('create', 'restore') else 'result' if boundary == 'take_result' else 'snapshot'

    def interrupted(self, function, *args):
        assert self.creation_version == 4
        original_call(self, function, *args)
        if function is getattr(self, '_' + boundary):
            value = args[-1]._obj
            transferred.append((kind, owner(value, kind), value))
            assert transferred[-1][1]
            raise sentinel

    monkeypatch.setattr(run_type, '_call', interrupted)
    def forbidden(*args, **kwargs):
        pytest.fail('an interrupted transfer must not publish a FieldResult')
    monkeypatch.setattr(full_3d, 'capture_result', forbidden)
    options = dict(checkpoint=lambda state: None, checkpoint_due=lambda: boundary == 'snapshot')
    if states:
        options['resume_state'] = states[0]
    try:
        with pytest.raises(exception) as caught:
            execute(**options)
        assert caught.value is sentinel
        assert len(transferred) == 1
        assert released.count(transferred[0][:2]) == 1
        assert not owner(transferred[0][2], kind)
        assert [name for name, _ in released].count('run') == 1
        assert len(released) == (1 if kind == 'run' else 2)
    finally:
        # Keep a failed regression from leaking its deliberately interrupted owner.
        for name, _, value in transferred:
            if owner(value, name):
                originals[name](ct.byref(value))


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


def test_fake_owner_mutation_on_release_leaves_detached_capture_intact():
    import numpy as np
    from tm1.cpp_interface._native_values import _Array
    from tm1.cpp_interface.solver_library import _result_wire as wire
    from tm1.cpp_interface.solver_library import stage_capture

    buf = (ct.c_double * 4)(10.5, 20.25, 30.75, 40.125)
    shape = (ct.c_size_t * 2)(2, 2)
    raw_array = _Array(ct.addressof(buf), 2, shape)
    name_a = ct.create_string_buffer(b'Ta')
    name_disp = ct.create_string_buffer(b'Ta_display')
    unit_k = ct.create_string_buffer(b'K')
    state_raw = ct.create_string_buffer(b'raw')
    state_disp = ct.create_string_buffer(b'display')
    named = (wire.Named * 2)(
        wire.Named(ct.cast(name_a, ct.c_char_p), raw_array),
        wire.Named(ct.cast(name_disp, ct.c_char_p), raw_array),
    )
    decls = (wire.Declaration * 2)(
        wire.Declaration(ct.cast(name_a, ct.c_char_p), ct.cast(unit_k, ct.c_char_p), ct.cast(state_raw, ct.c_char_p)),
        wire.Declaration(ct.cast(name_disp, ct.c_char_p), ct.cast(unit_k, ct.c_char_p), ct.cast(state_disp, ct.c_char_p)),
    )
    evidence = wire.Evidence(dimension=2, fields=named, field_count=2, field_metadata=decls, field_metadata_count=2)

    version = ct.create_string_buffer(b'applicability_evidence_v1')
    group = ct.create_string_buffer(b'nu')
    side = ct.create_string_buffer(b'A')
    src_text = ct.create_string_buffer(b'air')
    src_arr = (ct.c_char_p * 1)(ct.cast(src_text, ct.c_char_p))
    req = (wire.Required * 1)(wire.Required(
        ct.cast(group, ct.c_char_p), ct.cast(side, ct.c_char_p), src_arr, 1))
    app = wire.Applicability(
        version=ct.cast(version, ct.c_char_p), inlet=None, final_state=None,
        inlet_count=0, final_count=0, required=req, required_count=1, inlet_recorded=1)

    fields, metadata = stage_capture.detach_stage_fields(evidence, (2, 2))
    applicability = stage_capture.copy_applicability(ct.pointer(app), ())
    assert np.shares_memory(fields['Ta'], fields['Ta_display'])

    # Simulate native release clobbering every raw backing buffer.
    for owned in (buf, name_a, name_disp, unit_k, state_raw, state_disp, version, group, side, src_text):
        ct.memset(ct.addressof(owned), 0, ct.sizeof(owned))

    np.testing.assert_array_equal(fields['Ta'], np.array([[10.5, 20.25], [30.75, 40.125]]))
    np.testing.assert_array_equal(fields['Ta_display'], np.array([[10.5, 20.25], [30.75, 40.125]]))
    assert metadata == {
        'Ta': dict(unit='K', state='raw', axes=('x', 'y'), location='cell'),
        'Ta_display': dict(unit='K', state='display', axes=('x', 'y'), location='cell'),
    }
    assert applicability == dict(
        version='applicability_evidence_v1', inlet_recorded=True,
        inlet=[], final=[], required=[dict(group='nu', side='A', source=('air',))])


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


def _with_python_thread(fn):
    ready, go, progressed = Event(), Event(), Event()
    def worker():
        ready.set()
        go.wait()
        progressed.set()
    thread = Thread(target=worker)
    thread.start()
    ready.wait()
    previous = sys.getswitchinterval()
    try:
        sys.setswitchinterval(10.)
        go.set()
        value = fn()
        advanced = progressed.is_set()
    finally:
        sys.setswitchinterval(previous)
        go.set()
        thread.join()
    assert advanced
    return value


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
    result = _with_python_thread(lambda args=args: getattr(module, entry)(*args))
    assert result is True if entry == 'check_plane_mesh' else result[2] == 0
    del args, width, widths
    gc.collect()
    assert ref() is None


def _check_advance_thread_progress(module, args):
    # The first advance initializes the run. Arm the observer at the flow boundary.
    step, checked, observed, finished = Event(), Event(), Event(), Event()
    caller = get_ident()
    with closing(module.Run2D(*args)) as run:
        assert run.advance() == 1
        assert run.advance() == 6

        def observe():
            while True:
                step.wait()
                step.clear()
                if finished.is_set():
                    return
                try:
                    run.phase
                except ValueError as error:
                    # The caller's top Python frame excludes progress inside a callback.
                    caller_code = sys._current_frames()[caller].f_code
                    if str(error) == 'native run is active' and caller_code is _check_advance_thread_progress.__code__:
                        observed.set()
                finally:
                    checked.set()

        observer = Thread(target=observe)
        observer.start()
        try:
            while run.phase not in (3, 4) and not observed.is_set():
                checked.clear()
                step.set()
                run.advance()
                # A probe between steps does not count. Give it another numerical step.
                assert checked.wait(5), 'The observer did not finish its phase query'
        finally:
            finished.set()
            step.set()
            observer.join()
        assert observed.is_set(), 'The observer did not enter Python during Run2D.advance'


@pytest.mark.parametrize('entry', ['create', 'restore', 'advance', 'drive', 'snapshot', 'take_result'])
def test_plane_native_work_allows_thread_progress(entry):
    _, case = plane._case()
    module, args = native_stage_support.plane_arguments(case, plane._control([]))
    if entry == 'advance':
        _check_advance_thread_progress(module, args)
        gc.collect()
        return
    with closing(module.Run2D(*args)) as run:
        if entry in ('restore', 'snapshot'):
            assert run.drive(lambda: True) == -1
        if entry == 'restore':
            args[-1] = run.snapshot()
        if entry == 'take_result':
            assert run.drive() == 0
        fn = (lambda: module.Run2D(*args)) if entry in ('create', 'restore') else getattr(run, entry)
        value = _with_python_thread(fn)
        if entry in ('create', 'restore'):
            value.close()
        del value
    gc.collect()


def test_copy_applicability_and_zone_temperatures_preserve_stop_iteration(monkeypatch):
    from tm1.cpp_interface import _native_result as core
    from tm1.cpp_interface import _native_result_stage as wire
    from tm1.cpp_interface.solver_library import stage_capture

    sentinel = StopIteration('native-read-stop')

    class ExplodingBytes:
        def decode(self):
            raise sentinel

    class FakeRow:
        group = b'nu'
        side = b'A'
        source = [ExplodingBytes()]
        source_count = 1

    class FakeValue:
        version = b'applicability_evidence_v1'
        inlet_count = 0
        final_count = 0
        inlet_recorded = 1
        required = [FakeRow()]
        required_count = 1

    class FakePointer:
        contents = FakeValue()

    with pytest.raises(StopIteration) as caught:
        stage_capture.copy_applicability(FakePointer(), ())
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
        isolated.setenv('TPMSHX_PREPARATION_LIBRARY', str(tmp_path / 'missing-prep'))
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

