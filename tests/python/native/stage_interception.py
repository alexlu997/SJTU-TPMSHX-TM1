"""Run the saved production stage and keep its raw native capture for audits.

The wrapper records the arguments of ``capture_result`` and returns its public
``FieldResult`` unchanged. Tests can then compare raw native evidence with the
published result of the same run. A 3D run also copies the raw native arrays
that the application capture does not detach.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

from tm1.cpp_interface import full_2d_stage, full_3d_stage
from tm1.solvers import full_2d, full_3d
from tm1.run_control.module_ports import RunControl
from tests.python.native.shared_library import library_path

ROOT = Path(__file__).resolve().parents[3]
TABLES = ROOT / '.cache/native-deps/tables'


def stage_control(**options):
    """Return a C++ run control for the configured solver library and table cache."""
    options.setdefault('native_table_directory', str(TABLES))
    return RunControl(backend='cpp', native_library=str(library_path()), **options)


def stage_module(case):
    return full_2d if case.grid['dimension'] == 2 else full_3d


def native_3d_arrays(capture, shape, detached):
    """Extract the 3D thermal and real-axis flow arrays from detached stage output."""
    copy = full_3d_stage._copy
    fields, _ = detached['stage_fields']
    arrays = dict(
        temperature=(fields['Ta'], fields['Tb'], fields['Ts']),
        thermal_pressure=(fields.get('P_thermal_A'), fields.get('P_thermal_B')),
        hv=(fields['h_vA'], fields['h_vB']),
        conductivity=tuple([copy(value, shape) for value in capture['conductivity']]),
        flow=[],
    )
    for label, raw_flow in zip('AB', capture['flow']):
        if raw_flow is None:
            arrays['flow'].append(None)
        else:
            arrays['flow'].append(dict(
                pressure_real=fields['P_report_' + label],
                density_real=copy(raw_flow['density_real'], shape),
                velocity_real=(fields['uc' + label], fields['vc' + label], fields['wc' + label]),
            ))
    return arrays


def run_stage(case, control=None, *, resume_state=None, checkpoint=None, checkpoint_due=None):
    """Run ``case`` through ``run_case`` and return the result with its raw capture.

    The returned namespace has ``result``, ``native``, ``cfg`` and ``prepared``.
    A 3D namespace also has ``arrays`` from ``native_3d_arrays``.
    """
    module = stage_module(case)
    original = module.capture_result
    captured, arrays = [], []

    def capture(case, cfg, prepared, native, *args, **kwargs):
        captured.append(dict(cfg=cfg, prepared=prepared, native=native))
        return original(case, cfg, prepared, native, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'capture_result', capture)
        if module is full_3d:
            copy_result = full_3d_stage.copy_result

            def copied(raw_capture, case, shape, *args, **kwargs):
                output = copy_result(raw_capture, case, shape, *args, **kwargs)
                arrays.append(native_3d_arrays(raw_capture, shape, output['detached']))
                return output
            patcher.setattr(full_3d_stage, 'copy_result', copied)
        result = module.run_case(case, stage_control() if control is None else control,
                                 resume_state=resume_state, checkpoint=checkpoint,
                                 checkpoint_due=checkpoint_due)
    record, = captured
    if arrays:
        record['arrays'], = arrays
    return SimpleNamespace(result=result, **record)


def saved_2d_inputs(case):
    """Return the settings that the saved 2D stage validates before it packs ``case``."""
    driver = full_2d_stage.StageDriver(library_path())
    cfg, prepared, _ = full_2d.saved_inputs(
        case, full_2d.execution_grid(case),
        packing=driver.packing, port_windows_fit=driver.module.plane_port_windows_fit)
    return cfg, prepared, cfg['compute_cfg']


class _Paused(Exception):
    pass


def first_state(case, control=None):
    """Return the first saved-stage snapshot of ``case`` and stop before the complete solve."""
    states = []

    def pause(state):
        states.append(state)
        raise _Paused

    with pytest.raises(_Paused):
        stage_module(case).run_case(case, stage_control() if control is None else control, checkpoint=pause)
    return states[0]
