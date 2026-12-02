"""Compare native capture scalars with the public 2D result of the same saved stage run."""
from dataclasses import replace
import math

import numpy as np
import pytest

from tm1.cpp_interface import full_2d_stage
from tm1.preprocess.api import prepare_case
from tm1.run_control.module_ports import RunControl
from tm1.solvers.api import run_case
from tests.python import native_stage_support
from tests.python.native.shared_library import library_path

def _control():
    return RunControl(cpu_threads=2, native_library=str(library_path()))


def _bits(actual, expected):
    assert type(actual) is type(expected) is float
    np.testing.assert_array_equal(np.array(actual).view(np.uint64), np.array(expected).view(np.uint64))


@pytest.mark.parametrize('spatial,pair', [
    (False, ('air', 'water')), (True, ('air', 'water')),
    (False, ('water', 'sco2')), (True, ('water', 'sco2')),
    (False, ('co2', 'air')), (True, ('co2', 'air'))])
def test_capture_matches_public_result(monkeypatch, spatial, pair):
    config = (native_stage_support.continuous_plane_configuration(pair) if spatial
              else native_stage_support.plane_configuration(pair))
    native_stage_support.bound_plane_controls(config)
    if pair == ('air', 'water'):
        config.solver.Nx = config.solver.Ny = 12
        config.bc_A.dir, config.bc_B.dir = 1, 2
        config.bc_A.in_ctr, config.bc_A.in_w = .012, .012
        config.bc_A.out_ctr, config.bc_A.out_w = .028, .016
        config.bc_B.in_ctr, config.bc_B.in_w = .045, .04
        config.bc_B.out_ctr, config.bc_B.out_w = .13, .06
    if pair == ('water', 'sco2'):
        config.sco2_nu = replace(config.sco2_nu, mode='experimental', alpha_D=1.13, alpha_G=2.27,
            parameter_version='capture-comparison', source='existing experimental selection',
            applicability='existing geometry')
    case = prepare_case(config, case_id='capture-stage')
    native, copy = [], full_2d_stage.copy_result
    def observed(capture, *args):
        native.append(capture)
        return copy(capture, *args)
    monkeypatch.setattr(full_2d_stage, 'copy_result', observed)
    expected = run_case(case, _control())
    capture, = native
    summary = capture['capture_scalars']
    diagnostics = expected.metadata['diagnostics']
    _bits(summary['q_net'], diagnostics['Q_net'])
    assert summary['pressure_clip_hits'] == diagnostics['p_clip_hits']
    assert capture['have_finite_duty'] == any(math.isfinite(diagnostics['Q_' + side]) for side in 'AB')
    assert summary['red_black'] == [False, False]
    model = diagnostics['model_h_balance']
    for level, label in enumerate(('main', 'fine')):
        record = summary['model_h'][level]
        assert (record is not None) == (model is not None and model[label] is not None)
        if record is not None:
            assert record['cell_count'] == model[label]['cell_count']
            _bits(record['area_m2'], model[label]['area_m2'])
    true_h = diagnostics['true_h_balance']
    assert (summary['pressure_ranges'] is None) == (true_h is None)
    for side, label in enumerate('AB'):
        nu = diagnostics['sco2_nu_observations'][label]
        assert bool(summary['nu'][side]) == bool(nu)
        if nu:
            for key in ('floor', 'floor_fraction'):
                _bits(summary['nu'][side][key], nu[key])
        if true_h is not None:
            for value, reference in zip(summary['pressure_ranges'][side], true_h['P_' + label + '_range_Pa']):
                _bits(value, reference)
        _bits(summary['absolute_duty'][side], diagnostics['Q_enthalpy_' + label])
    for name, values in capture['evidence']['fields'].items():
        np.testing.assert_array_equal(values.view(np.uint64), expected.fields[name].view(np.uint64))
    properties = case.parameters['static_properties']
    area, htc = ([float(properties[side][key]) for side in 'AB'] for key in ('A_0', 'H_sf'))
    module = full_2d_stage.StageDriver(library_path()).module
    for side, value in zip('AB', module.plane_application_hv(area, htc)):
        _bits(value, expected.metadata['application']['coeffs']['h_v' + side])


def test_capture_application_uses_native_ieee_values():
    module = full_2d_stage.StageDriver(library_path()).module
    for area, htc in [(0., 5.), (-0., 5.), (float('inf'), 0.), (float('nan'), 1.), (1e308, 1e308)]:
        value, _ = module.plane_application_hv((area, 3.), (htc, 7.))
        wanted = area * htc
        if math.isnan(wanted):
            assert math.isnan(value)
        else:
            _bits(value, wanted)
    with pytest.raises(ValueError, match='negative application coefficient'):
        module.plane_application_hv((0., 1.), (3., -1.))


@pytest.mark.parametrize('source', ['scalar', 'mixed-array'])
def test_plane_rejects_boolean_physical_input_at_public_entry(source):
    config = native_stage_support.plane_configuration(('air', 'water'))
    native_stage_support.bound_plane_controls(config)
    case = prepare_case(config, case_id='boolean-physical-input')
    if source == 'scalar':
        case = replace(case, parameters={**case.parameters, 'L_cell_m': np.bool_(True)})
    else:
        values = case.design_fields['K_ss_arr'].tolist()
        values[0][0] = True
        case = replace(case, design_fields={**case.design_fields, 'K_ss_arr': values})
    with pytest.raises(TypeError, match='bool'):
        run_case(case, _control())


def test_solver_rejects_implicit_arrays_and_boolean_counts():
    module = full_2d_stage.StageDriver(library_path()).module
    width = np.ones(2)
    masks = (width, width)
    with pytest.raises(TypeError):
        module.ports_complete(([[]], np.ones((2, 3))), 0, masks)
    with pytest.raises(TypeError):
        module.ports_complete((np.ones((3, 2)), np.ones((2, 3))), True, masks)
    with pytest.raises(TypeError):
        module.plane_zones((width, width), (np.ones((2, 2)),) * 3, np.ones((2, 2), dtype=np.uint32),
                           1, 2., 2., width, width)
    with pytest.raises(TypeError):
        module.plane_zones((width, width), (np.ones((2, 2)),) * 3, np.ones((2, 2), dtype=np.int32),
                           True, 2., 2., width, width)
