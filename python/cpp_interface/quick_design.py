"""Bind a saved Quick Design solve and detach its completed output."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from tm1.data_types.numeric_inputs import reject_boolean
from tm1.run_control.diagnostics import record_value
from tm1.run_control.module_ports import (
    RunControl,
    active_callback_error_observer,
    bind_callback_error_observer,
    enter_callback_error_dispatch,
    exit_callback_error_dispatch,
)
from tm1.run_control.run_warnings import RangeRecord
from . import extensions
from ._native_diagnostics import native_error
from ._native_values import real_scalar


def _model_text(refs, index, field, value):
    """Return the text of one saved ModelRef field.

    A value that is not text cannot identify a model. It gets the error that the native
    model check gives for a wrong resource at the same position.
    """
    if isinstance(value, str):
        return value
    from tm1.run_control.diagnostics import diagnosed

    if len(refs) != 3 or (index == 0 and field == 'name'):
        message = 'quick-design model resources are incomplete'
    elif index == 0 and field == 'fluid':
        message = 'quick-design closure takes no fixed parameters'
    elif field == 'version':
        message = f"unknown model resource: {'fluid' if index else 'quick_design'}@{value}"
    else:
        message = 'quick-design fluid resource disagrees with operating point'
    raise diagnosed(ValueError(message), 'stage.invalid_input')


def _quick_error(status, message, failure, shape):
    operation = 'tpmshx_run_quick_design_v3'
    if status != 3:
        return native_error('solver', operation, status, message)
    phases = ('external_warm_start', 'inlet', 'mean')
    cause = native_error('solver', operation, 2, failure.cause.decode(errors='replace'),
                         side='AB'[failure.side], eos_failure=bool(failure.eos_failure))
    samples = tuple(dict(side='AB'[side], property_pass=phases[index+1],
                         T_K=failure.evaluation_K[index][side], Re=failure.reynolds[index][side])
                    for index in range(failure.phase) for side in range(2))
    details = dict(side='AB'[failure.side], cell_index=tuple(failure.index),
                   T_K=failure.temperature_K, P_abs_Pa=failure.pressure_Pa, shape=tuple(shape),
                   layout='plane' if shape[2] == 1 else 'volume', pass_samples=samples,
                   phase='warm_start' if failure.phase == 0 else 'thermal_return')
    details['pass'] = phases[failure.phase]
    problem = native_error('solver', operation, status, message, causes=(cause.diagnostic,), **details)
    problem.details = problem.diagnostic['details']
    problem.__cause__ = cause
    return problem


_SIDE_VALUES = ('evaluation_temperature', 'rho', 'mu', 'k', 'cp', 'pr', 'reynolds', 'speed', 'hv', 'conductivity')


def _direction(value):
    reject_boolean(value)
    try:
        direction = int(value)
    except (TypeError, ValueError, OverflowError):
        direction = None
    if isinstance(value, (str, bytes)) or direction is None or direction != value or not 0 <= direction <= 0xFFFFFFFF:
        raise ValueError('quick-design flow direction disagrees with arrangement')
    return direction


def _iteration_size(value):
    if value > 2 * sys.maxsize + 1:
        raise ValueError('quick-design iteration budget exceeds native size_t')


def _field(value):
    return np.require(reject_boolean(value), dtype=np.float64, requirements=['C', 'A'])


def _ranges(run, index, side):
    rows = run.ranges(index, side)
    if not rows:
        raise RuntimeError('native Quick Design returned no pass ranges')
    records: dict[tuple, RangeRecord] = {}
    for (source, shape, context), values in rows:
        key = (*source, shape, context)
        record = RangeRecord(*values)
        records[key] = records[key].merged(record) if key in records else record
    return records


class QuickSolver:
    """Select the solver before the host reads a saved case."""

    def __init__(self, path):
        path = Path(path)
        if not path.is_absolute():
            raise ValueError('native_library must be an absolute path')
        self.module = extensions.load('solver', path).module
        self.abi = self.module.INTERFACE_VERSION

    def run(self, shape, p, op, widths, fixed, state, *, read_controls, retained_fields, new_result_id, cancel,
            report_progress, range_output, model_refs):
        widths = tuple(_field(value) for value in widths)
        fields = tuple(_field(fixed[key]) for key in ('eps', 'eps_A', 'K_ss'))
        initial = tuple(_field(value) for value in state)
        labels = tuple(value.encode('utf-8') for value in
                       (p['topology'], p['arrangement'], p['prop_model'], op.hot_fluid, op.cold_fluid))
        span, length, height, tol = (real_scalar(p[key], name=key) for key in ('s', 'Lx', 'height', 'tol'))
        operating = {key: real_scalar(getattr(op, key), name=key) for key in
                     ('mdot_h', 'mdot_c', 'T_in_h', 'T_in_c', 'P_in_h', 'P_in_c')}
        geometry = (length, span, height, real_scalar(p['L_cell_m'], name='L_cell_m'),
                    real_scalar(p['A_0'], name='A_0', allow_nonfinite=True),
                    real_scalar(p['D_h'], name='D_h', allow_nonfinite=True))
        sides = tuple((operating['T_in_' + key], operating['P_in_' + key], operating['mdot_' + key],
                       real_scalar(p['inlet_pressure_fractions'][side], name='inlet_pressure_fractions'))
                      for key, side in (('h', 'A'), ('c', 'B')))
        controls = read_controls(p, _iteration_size)
        direction = _direction(controls['dirB'])
        alpha = real_scalar(controls['alpha'], name='alpha', allow_nonfinite=True)
        qtol = controls['qtol']
        if qtol is not None:
            qtol = real_scalar(qtol, name='qtol', allow_nonfinite=True)
        result_id = new_result_id()
        models = [(*(_model_text(model_refs, index, key, value) for key, value in
                     (('name', ref.name), ('version', ref.version), ('fluid', ref.parameters.get('fluid', '')))),
                   len(ref.parameters)) for index, ref in enumerate(model_refs)]
        observer = active_callback_error_observer()

        def cancel_probe():
            if cancel is None:
                return False
            active = None
            prev_boundary = None
            obs_token = None
            if observer is not None:
                active, prev_boundary, obs_token = enter_callback_error_dispatch(observer)
            try:
                value = cancel()
            except BaseException as exc:
                if active is not None:
                    active.notify(exc, stop_at=prev_boundary)
                raise
            finally:
                if obs_token is not None:
                    exit_callback_error_dispatch(prev_boundary, obs_token)
            return bool(int(value))

        owner = getattr(report_progress, '__self__', None)
        func = getattr(report_progress, '__func__', None)
        if observer is None:
            notify_progress = report_progress
        elif isinstance(owner, RunControl) and func is not None:
            notify_progress = func.__get__(bind_callback_error_observer(owner, observer), type(owner))
        elif callable(report_progress):
            def notify_progress(percent):
                active, prev_boundary, obs_token = enter_callback_error_dispatch(observer)
                try:
                    report_progress(percent)
                except BaseException as exc:
                    if active is not None:
                        active.notify(exc, stop_at=prev_boundary)
                    raise
                finally:
                    exit_callback_error_dispatch(prev_boundary, obs_token)
        else:
            notify_progress = report_progress
        run = self.module.run_quick(labels, widths, fields, initial, geometry, sides, tol, direction,
                               controls['maxit'], controls['chunk'], alpha, qtol, models,
                               cancel_probe, notify_progress)
        if run.status:
            failure = SimpleNamespace(**run.water_failure) if run.status == 3 else None
            raise _quick_error(run.status, run.message.decode('utf-8', errors='replace'), failure, shape)
        passes = tuple(SimpleNamespace(stop=stop, iterations=iterations, residual=residual,
                       sides=tuple(SimpleNamespace(**dict(zip(_SIDE_VALUES, row))) for row in sides))
                       for stop, iterations, residual, sides in run.passes)
        scoped = range_output()
        observed = [] if scoped is None else scoped
        for index in range(len(passes)):
            for side in range(2):
                observed.append(_ranges(run, index, side))
        output = {}
        declarations = []
        for name, unit, state_label, data in run.fields:
            output[name] = retained_fields[name] if data is None else np.frombuffer(data, dtype=np.float64).reshape(shape)
            declarations.append((name, unit, state_label))
        report = json.loads(run.report)
        return SimpleNamespace(result_id=result_id, algorithm=run.algorithm, passes=passes,
                               ranges=observed, settings=record_value(report['effective_settings']),
                               decisions=tuple(report['passes']), notices=tuple(report['notices']),
                               pressure=tuple(run.pressure), fields=output, declarations=tuple(declarations))
