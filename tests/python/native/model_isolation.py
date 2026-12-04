"""Run cold model-image checks in a fresh test process."""
from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import traceback


ROOT = Path(__file__).resolve().parents[3]
EOS_CALLS = {'water_pt', 'cached_co2', 'cached_sco2', 'co2_pt', 'sco2_pt', 'sco2_hp_scalar', 'sco2_hp'}
EXCLUDED_RAW_PATHS = {'flow.0.last.pressure.solve_seconds', 'flow.1.last.pressure.solve_seconds'}
RAW_KIND = 'NativeIsolationRawV1'
SOLVE_SYMBOL = 'Run3D.drive'


@dataclass
class RawRecord:
    data: dict


def configured_python():
    lines = (ROOT / '.venv-path').read_text(encoding='utf-8').splitlines()
    assert lines and lines[0].strip(), '.venv-path must name the configured interpreter'
    python = Path(lines[0].strip())
    assert python.is_absolute() and python.is_file(), 'the configured interpreter must exist at an absolute path'
    assert Path(sys.executable).resolve() == python.resolve(), 'run tests with the configured interpreter'
    return python


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def same(actual, expected, path=''):
    import numpy as np
    if path in EXCLUDED_RAW_PATHS:
        return
    if isinstance(expected, Mapping):
        assert isinstance(actual, Mapping) and set(actual) == set(expected), (path, 'mapping keys')
        for key in expected:
            same(actual[key], expected[key], f'{path}.{key}'.lstrip('.'))
    elif isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray), (path, 'array type')
        np.testing.assert_array_equal(actual, expected, strict=True, err_msg=path)
        if expected.dtype.kind == 'f':
            zeros = (actual == 0.) & (expected == 0.)
            np.testing.assert_array_equal(np.signbit(actual)[zeros], np.signbit(expected)[zeros], err_msg=path)
    elif isinstance(expected, (list, tuple)):
        assert isinstance(actual, (list, tuple)) and len(actual) == len(expected), (path, 'sequence extent')
        for index, (left, right) in enumerate(zip(actual, expected)):
            same(left, right, f'{path}.{index}'.lstrip('.'))
    elif isinstance(expected, (float, np.floating)) and math.isnan(expected):
        assert isinstance(actual, (float, np.floating)) and math.isnan(actual), path
    else:
        assert actual == expected, (path, actual, expected)
        if isinstance(expected, (float, np.floating)) and expected == 0.:
            assert math.copysign(1., actual) == math.copysign(1., expected), (path, 'zero sign')


def encoded(value):
    import numpy as np
    array = np.asarray(value)
    return {'dtype': array.dtype.str, 'shape': list(array.shape), 'values': array.tolist()}


def rejection(function, expected_type, text):
    try:
        function()
    except expected_type as error:
        assert text.lower() in str(error).lower(), str(error)
        return {'type': type(error).__name__, 'message': str(error),
                'cause_type': type(error.__cause__).__name__ if error.__cause__ else None,
                'cause': str(error.__cause__) if error.__cause__ else None}
    raise AssertionError('an original rejected state was accepted')


class NativeTrace:
    def __init__(self, roles, version):
        self.roles, self.version = roles, version
        self.barrier = threading.Barrier(len(roles)) if len(roles) > 1 else None
        self.local, self.lock = threading.local(), threading.Lock()
        self.events, self.first, self.live_owners = [], {}, set()

    def call(self, function, symbol, source, args):
        role = getattr(self.local, 'role', None)
        assert role in self.roles, f'unexpected EOS/solve call before worker dispatch: {symbol}'
        assert role.startswith(source), (role, source, symbol)
        with self.lock:
            first = role not in self.first
            if first:
                self.first[role] = None
        if first and self.barrier:
            self.barrier.wait(timeout=60)
        event = {'role': role, 'symbol': symbol, 'image': source,
                 'native_thread_id': threading.get_native_id(), 'start_ns': time.perf_counter_ns()}
        try:
            result = function(*args)
            status = result[0] if source == 'prep' and isinstance(result, tuple) else result
            event['end_ns'], event['status'] = time.perf_counter_ns(), int(status)
            return result
        finally:
            event.setdefault('end_ns', time.perf_counter_ns())
            with self.lock:
                self.events.append(event)
                if first:
                    self.first[role] = event

    def solver_drive(self, run, predicate):
        role = getattr(self.local, 'role', None)
        assert role in self.roles, f'unexpected solve call before worker dispatch: {SOLVE_SYMBOL}'
        assert role.startswith('solver'), (role, SOLVE_SYMBOL)
        with self.lock:
            first = role not in self.first
            if first:
                self.first[role] = None
        if first and self.barrier:
            self.barrier.wait(timeout=60)
        owner = id(run)
        event = {'role': role, 'symbol': SOLVE_SYMBOL, 'image': 'solver',
                 'native_thread_id': threading.get_native_id(), 'start_ns': time.perf_counter_ns(),
                 'result_slot': owner, 'result_owner': owner}
        try:
            code = run.drive(predicate)
            event['end_ns'], event['status'] = time.perf_counter_ns(), int(code)
            if not code:
                with self.lock:
                    assert owner not in self.live_owners, 'two live runs share a result owner'
                    self.live_owners.add(owner)
            return code
        finally:
            event.setdefault('end_ns', time.perf_counter_ns())
            with self.lock:
                self.events.append(event)
                if first:
                    self.first[role] = event

    def solver_take(self, run, emit_audit):
        capture = run.take_result(emit_audit)
        assert capture['has_true_h'], 'the mixed case did not execute its EOS route'
        version = capture['true_h']['coolprop_version']
        assert version == self.version
        role = self.local.role
        with self.lock:
            self.first[role]['compiled_coolprop_version'] = version
        return capture

    def solver_close(self, run):
        owner = id(run)
        with self.lock:
            run.close()
            if owner in self.live_owners:
                self.live_owners.remove(owner)
                self.events.append({'role': self.local.role, 'release_owner': owner,
                                    'native_thread_id': threading.get_native_id()})

    def finish(self):
        assert not self.live_owners, 'a successful result owner was not released'
        assert set(self.first) == set(self.roles) and all(self.first.values())
        if not self.barrier:
            return
        first = list(self.first.values())
        assert len({event['native_thread_id'] for event in first}) == len(self.roles)
        assert all(event['status'] == 0 for event in first)
        overlap = min(event['end_ns'] for event in first) - max(event['start_ns'] for event in first)
        assert overlap > 0, 'the first C ABI call intervals did not overlap'
        if all(role.startswith('solver') for role in self.roles):
            assert len({event['result_slot'] for event in first}) == len(self.roles)
        # These intervals include FFI/GIL handoff, not internal factory entry times.


class TracedRun3D:
    def __init__(self, run, trace):
        self._run = run
        self._trace = trace

    @property
    def phase(self):
        return self._run.phase

    def drive(self, predicate=None):
        return self._trace.solver_drive(self._run, predicate)

    def snapshot(self):
        return self._run.snapshot()

    def take_result(self, emit_audit=False):
        return self._trace.solver_take(self._run, emit_audit)

    def close(self):
        self._trace.solver_close(self._run)


def oracle():
    import CoolProp.CoolProp as cp
    keys = ('D', 'V', 'L', 'C', 'H')
    values = [[cp.PropsSI(key, 'T', temperature, 'P', pressure, 'CO2')
               for temperature, pressure in ((320., 9e6), (500., 12e6))] for key in keys]
    for temperature in (300., 350.):
        state = cp.AbstractState('HEOS', 'Water')
        state.update(cp.PT_INPUTS, 2e6, temperature)
        assert state.phase() == cp.iphase_liquid
    return {'version': cp.get_global_param_string('version'),
            'revision': cp.get_global_param_string('gitrevision'), 'co2_values': values}


def backend(preparation):
    status, message, _, value = preparation.property_backend()
    assert status == 0, message
    return {'version': value[0], 'revision': value[1]}


def child(plan_file):
    configured_python()
    plan_file = Path(plan_file)
    plan = json.loads(plan_file.read_text(encoding='utf-8'))
    directory = plan_file.parent
    import tm1
    assert Path(tm1.__file__).resolve().parent == ROOT / 'python'
    os.environ['TPMSHX_PREPARATION_EXTENSION'] = plan['preparation']
    report, trace = {'state': 'running'}, None
    try:
        python_oracle = oracle() if plan['oracle_position'] == 'before' else None
        order = (['preparation'] if plan['mode'] == 'prep-reference' else ['solver']
                 if plan['mode'] == 'solver-reference' else plan['order'])
        from tm1.cpp_interface import extensions
        libraries = {}
        for name in order:
            libraries[name] = extensions.load(name, plan[name]).module
        report['load_order'] = order
        if 'preparation' in libraries:
            assert backend(libraries['preparation']) == plan['coolprop']
        if python_oracle is not None:
            assert {key: python_oracle[key] for key in ('version', 'revision')} == plan['coolprop']
        import numpy as np
        from tm1.cpp_interface import _native_properties
        roles = (['prep-0'] if plan['mode'] == 'prep-reference' else ['solver-0']
                 if plan['mode'] == 'solver-reference' else ['prep-0', 'solver-0']
                 if plan['mode'] == 'pair' else ['prep-0', 'prep-1']
                 if plan['mode'] == 'prep-pair' else ['solver-0', 'solver-1'])
        trace = NativeTrace(roles, plan['coolprop']['version'])
        original_load, original_mod = extensions.load, _native_properties._module

        def monitored_load(stage, path=None):
            if stage == 'preparation':
                assert plan['mode'] != 'solver-reference', 'solver-only execution loaded the preparation image'
                loaded = original_load(stage, path)
                assert loaded.path.resolve() == Path(plan['preparation']).resolve()
                return loaded
            return original_load(stage, path)

        class _TracedModule:
            def __init__(self, module):
                self._module = module

            def __getattr__(self, name):
                attr = getattr(self._module, name)
                if name not in EOS_CALLS:
                    return attr
                from functools import wraps
                @wraps(attr)
                def call(*args):
                    return trace.call(attr, name, 'prep', args)
                return call

        def traced_mod():
            assert plan['mode'] != 'solver-reference', 'solver-only execution loaded the preparation image'
            return _TracedModule(original_mod())

        extensions.load = monitored_load
        _native_properties._module = traced_mod
        from tm1.physical_models import fluid_props, co2_props, sco2_props
        from tm1.file_io.case_io import load_case
        from tm1.file_io.hdf5_data import write_record
        from tm1.run_control.module_ports import RunControl
        case = load_case(plan['case'])
        assert case.grid['dimension'] == 3
        assert {case.parameters['fluid_type_' + side] for side in 'AB'} == {'water', 'sco2'}
        from dataclasses import replace
        from tm1.cpp_interface import full_3d_stage
        from tm1.solvers import full_3d
        # Trace the saved-stage solve and release, and keep each worker's raw capture.
        stage_driver = full_3d_stage.StageDriver
        capture_result, captured = full_3d.capture_result, {}

        class TracedDriver(stage_driver):
            def __init__(self, library, *, table_directory=None):
                super().__init__(library, table_directory=table_directory)
                real_run = self.run_type
                self.run_type = lambda *args: TracedRun3D(real_run(*args), trace)

        def capture(case, cfg, prepared, native, *args, **kwargs):
            captured.setdefault(trace.local.role, []).append(native)
            return capture_result(case, cfg, prepared, native, *args, **kwargs)

        full_3d_stage.StageDriver = TracedDriver
        full_3d.capture_result = capture
        assert not trace.events, 'EOS or solve execution occurred during input assembly'
        if plan['oracle_position'] != 'before':
            assert not any(name == 'CoolProp' or name.startswith('CoolProp.') for name in sys.modules)
        temperatures, pressures = np.array([320., 500.]), np.array([9e6, 12e6])

        def preparation_once():
            fluid_props.check_water_state('water', np.array([300., 350.]), 2e6, where='model isolation')
            water = fluid_props.get('water')
            values = {key: encoded(getattr(water, key)(np.array([300., 350.]), 2e6))
                      for key in ('rho', 'mu', 'k', 'cp')}
            co2 = co2_props.co2_prop(('D', 'V', 'L', 'C', 'H'), temperatures, pressures)
            sco2 = sco2_props.sco2_prop(('D', 'V', 'L', 'C', 'H'), temperatures, pressures)
            return {'water_empirical': values, 'co2': encoded(np.stack(co2)), 'sco2': encoded(sco2)}

        def preparation_job():
            first = preparation_once()
            same(preparation_once(), first)
            errors = {
                'water_gas': rejection(lambda: fluid_props.check_water_state('water', [300., 350.],
                    [2e6, 10000.], where='model isolation'), fluid_props.WaterStateError, 'index=(1,)'),
                'co2_triple': rejection(lambda: co2_props.co2_prop('D', np.array([320., 210.]), 9e6), ValueError, 'CO2'),
                'sco2_bounds': rejection(lambda: sco2_props.sco2_prop('D', np.array([320., 701.]), 9e6), ValueError, '700'),
            }
            return {'kind': 'preparation', 'valid': first, 'rejected': errors}

        def solver_job(role):
            control = RunControl(backend='cpp', native_library=plan['solver'], cpu_threads=1)
            for _ in range(2):
                full_3d.run_case(case, control)
            first, second = captured[role]
            same(second, first)
            path = directory / (role + '-raw.h5')
            write_record(path, RawRecord(first), RAW_KIND)
            cfg = case.parameters
            water_side = next(side for side in 'AB' if cfg['fluid_type_' + side] == 'water')
            invalid = replace(case, parameters=dict(cfg, **{'T_in' + water_side: 500., 'P_in' + water_side: 10000.}))
            error = rejection(lambda: full_3d.run_case(invalid, control),
                              fluid_props.WaterStateError, 'water')
            return {'kind': 'solver', 'raw': str(path), 'rejected_water': error, 'abi': 2}

        def worker(role):
            trace.local.role = role
            return preparation_job() if role.startswith('prep') else solver_job(role)

        with ThreadPoolExecutor(max_workers=len(roles)) as executor:
            futures = {role: executor.submit(worker, role) for role in roles}
            results = {role: future.result() for role, future in futures.items()}
        trace.finish()
        if plan['oracle_position'] == 'after':
            python_oracle = oracle()
        elif plan['oracle_position'] == 'none':
            assert not any(name == 'CoolProp' or name.startswith('CoolProp.') for name in sys.modules)
        if python_oracle is not None:
            assert {key: python_oracle[key] for key in ('version', 'revision')} == plan['coolprop']
            expected = np.asarray(python_oracle['co2_values'])
            for result in results.values():
                if result['kind'] == 'preparation':
                    np.testing.assert_allclose(result['valid']['co2']['values'], expected, rtol=2e-13, atol=0.)
                    for row, atol in enumerate((2e-8, 2e-14, 2e-10, 2e-5, 0.)):
                        np.testing.assert_allclose(result['valid']['sco2']['values'][row], expected[row], rtol=2e-10, atol=atol)
        report.update(state='passed', results=results)
    except BaseException:
        report.update(state='failed', traceback=traceback.format_exc())
    finally:
        if trace is not None:
            report['events'] = trace.events
        write_json(directory / 'report.json', report)
    return 0 if report['state'] == 'passed' else 1


if __name__ == '__main__':
    assert len(sys.argv) == 2, 'the test child requires one plan path'
    raise SystemExit(child(sys.argv[1]))
