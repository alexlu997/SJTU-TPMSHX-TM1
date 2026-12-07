"""Recipe identity follows the loaded native library and portable result."""
import os
from pathlib import Path
from dataclasses import replace

import pytest


def library_path(variable):
    value = os.environ.get(variable)
    if value is None:
        pytest.skip(f'explicit candidate library required: {variable}')
    path = Path(value)
    assert path.is_absolute() and path.is_file(), path
    return path


def stage_control():
    from tm1.run_control.module_ports import RunControl
    from tests.python.native.stage_interception import TABLES
    return RunControl(backend='cpp', native_library=str(library_path('TPMSHX_NATIVE_SOLVER_EXTENSION')),
                      native_table_directory=str(TABLES))


@pytest.mark.parametrize('mode', ['model_h', 'temperature'])
def test_full_2d_identity_roundtrip(mode, tmp_path):
    from tm1.preprocess.api import prepare_case
    from tests.python.native.stage_interception import run_stage
    from tests.python.native.test_full_2d import configuration
    from tm1.file_io.result_io import save_result, load_result
    config = configuration(mode=mode, outer=2, partial=False, simple_max=3000)
    config = replace(config, fluid_A=replace(config.fluid_A, T_in_K=330.),
                     fluid_B=replace(config.fluid_B, T_in_K=330.))
    case = prepare_case(config, case_id='identity-2d')
    control = stage_control()
    stage = run_stage(case, control)
    raw, result = stage.native, stage.result
    assert raw['main']['mode'] == mode
    expected = 'shared_fv_model_h_2d_sou_newton_gmres_ilut_v1' if mode == 'model_h' else 'model_h_tface_sou_fou_strict_newton_gmres_ilut_v1'
    assert raw['effective_settings']['thermal']['algorithm'] == expected
    assert raw['native_metadata'] == dict(abi=2, algorithm=expected, red_black=False)
    assert dict(result.metadata['native']) == raw['native_metadata']
    path = tmp_path/'identity.h5'
    save_result(result, path)
    assert dict(load_result(path).metadata['native']) == raw['native_metadata']


@pytest.mark.parametrize('route,counts,options', [
    ('model_h', (4, 4, 4), {'model_h_max_iterations': 1}),
    ('cc2d', (4, 4, 1), {'variable_rho_cp': False}),
    ('cc3d', (4, 4, 4), {'variable_rho_cp': False, 'conservative_ltne': False, 'force_cc_ltne': True,
                         'model_h_max_iterations': 1}),
    ('staggered', (4, 4, 4), {'variable_rho_cp': False, 'conservative_ltne': True}),
])
def test_full_3d_identity_uses_executed_route(route, counts, options):
    from tests.python.native.stage_interception import run_stage
    from tests.python.native.test_cpp_full_3d import saved_case
    prepared = saved_case('air-air', directions=(0, 3), counts=counts, max_iter_simple=1,
                          environment=dict(TPMSHX_P_IN_SHOOT='0', TPMSHX_VAR_RHOCP=None),
                          prepared_values=dict(max_outer=1, ltne_max_iter=1), **options)
    control = stage_control()
    raw = run_stage(prepared, control).native
    assert raw['mode'] == ('model_h' if route == 'model_h' else 'temperature')
    expected = {'model_h': 'shared_fv_model_h_3d_sou_newton_gmres_ilut_v1',
                'cc2d': 'model_h_tface_sou_fou_strict_newton_gmres_ilut_v1',
                'cc3d': 'model_h_tface_sou_sou_strict_newton_gmres_ilut_v1',
                'staggered': 'shared_fv_staggered_tminmod_picard_v1'}[route]
    assert raw['native_metadata'] == dict(abi=2, algorithm=expected, red_black=False)


def test_full_3d_portable_identity_roundtrip(tmp_path):
    from tm1.solvers.full_3d import run_case
    from tests.python.native.test_cpp_full_3d import case, control
    from tm1.file_io.result_io import save_result, load_result
    prepared = case('air-air', cap=2)
    params = prepared.parameters
    prepared = replace(prepared, parameters=dict(params, max_iter_simple=1, model_h_max_iterations=1,
        _environment=dict(params['_environment'], TPMSHX_P_IN_SHOOT='0', TPMSHX_VAR_RHOCP=None),
        prepared=dict(params['prepared'], max_outer=1)))
    result = run_case(prepared, control(library_path('TPMSHX_NATIVE_SOLVER_EXTENSION')))
    assert dict(result.metadata['native']) == dict(abi=2, algorithm='shared_fv_model_h_3d_sou_newton_gmres_ilut_v1', red_black=False)
    path = tmp_path/'identity-3d.h5'
    save_result(result, path)
    assert load_result(path).metadata['native'] == result.metadata['native']
