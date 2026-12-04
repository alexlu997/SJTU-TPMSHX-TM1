"""Ideal-gas air inlet pressure limit (< 10 MPa) across all non-GUI entry points."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tm1.applications.design.cases import DesignCase, load_cases
from tm1.applications.design.sensitivity import sweep
from tm1.applications.optimization.optimization_job import condition_inputs, study_arguments
from tm1.applications.protocol.catalog import Catalog
from tm1.applications.worker import query as worker_query
from tm1.data_types.case_data import CaseData
from tm1.data_types.compute_config import AIR_MAX_P_PA, ComputeConfig, FluidConfig, GeometryConfig, SolverConfig
from tm1.data_types.persistence_validation import validate_case
from tm1.file_io.case_io import load_case, save_case
from tm1.model_configs.model_parameters import (
    air_max_pressure_pa, air_pressure_limit_error, load_model_parameters,
)
from tm1.physical_models.tpms_calc import compute as tpms_compute
from tm1.preprocess.api import prepare_quick_design, resolve_inlet_flow_config
from tm1.preprocess.preflight import preflight_config
from tm1.preprocess.quick_design import pressure_fractions
from tm1.solvers.full_3d import validate_saved_case as validate_saved_3d
from tm1.solvers.quick_design import _saved_case as validate_saved_quick


LIMIT_PATTERN = r'10 MPa'


def _air_config(*, p_a=101325.0, p_b=101325.0, fluid_a='air', fluid_b='air', is_3d=False):
    return ComputeConfig(
        fluid_A=FluidConfig(type=fluid_a, u_mps=2.0, T_in_K=400.0, P_in_Pa=p_a),
        fluid_B=FluidConfig(type=fluid_b, u_mps=2.0, T_in_K=300.0, P_in_Pa=p_b),
        geometry=GeometryConfig(
            tpms='Gyroid', L_dom_m=0.05, H_dom_m=0.04, Lz_m=0.04 if is_3d else None,
            L_cell_mm=7.0, t_wall_mm=0.6, k_s_W_mK=16.0,
        ),
        solver=SolverConfig(Nx=8, Ny=8, Nz=4 if is_3d else 1),
    )


def _quick_case_kwargs(**overrides):
    base = dict(
        case=1, hot_fluid='air', T_in_h=450.0, P_in_h=200000.0, mdot_h=0.01,
        cold_fluid='air', T_in_c=300.0, P_in_c=200000.0, mdot_c=0.01,
        Q=500.0, dPlim_h=0.05, dPlim_c=0.05,
    )
    base.update(overrides)
    return base


def _assert_input_invalid(exc_info, *, code='input.invalid'):
    error = exc_info.value
    assert '10' in str(error) and 'MPa' in str(error)
    assert getattr(error, 'diagnostic', {}).get('code') == code


def test_single_owner_limit_and_boundary():
    assert load_model_parameters()['air']['max_pressure_Pa'] == 10_000_000.0
    assert air_max_pressure_pa() == AIR_MAX_P_PA == 10_000_000.0
    assert '10' in air_pressure_limit_error('A') and 'MPa' in air_pressure_limit_error('A')

    _air_config(p_a=AIR_MAX_P_PA - 1.0, p_b=AIR_MAX_P_PA - 1.0).validate()
    _air_config(fluid_a='sco2', p_a=12e6, fluid_b='water', p_b=2e6).validate()

    for side, kwargs in (('A', {'p_a': AIR_MAX_P_PA}), ('B', {'p_b': 12e6})):
        with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
            _air_config(**kwargs).validate()
        _assert_input_invalid(exc)
        assert f'fluid {side}' in str(exc.value)


def test_config_from_dict_and_cli_reject_high_pressure_air(tmp_path):
    from main import main as cli_main

    raw = _air_config().to_dict()
    raw['fluid_A']['P_in_Pa'] = AIR_MAX_P_PA
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        ComputeConfig.from_dict(raw)
    _assert_input_invalid(exc)

    config_file = tmp_path / 'air_10mpa.json'
    config_file.write_text(json.dumps(raw), encoding='utf-8')
    with pytest.raises(ValueError, match=LIMIT_PATTERN):
        ComputeConfig.from_json(config_file)
    with pytest.raises(ValueError, match=LIMIT_PATTERN):
        cli_main(['summary', str(config_file), '--dry-run'])
    with pytest.raises(ValueError, match=LIMIT_PATTERN):
        cli_main(['prepare', str(config_file), str(tmp_path / 'case.yaml'), '--case-id', 'air-hi'])


def test_saved_cases_reject_high_pressure_air(tmp_path):
    valid = _air_config()
    grid_2d = dict(dimension=2, length_unit='m', axis_order=('x', 'y'),
                   dx=np.array([0.025, 0.025]), x_edges=np.array([0.0, 0.025, 0.05]),
                   dy=np.array([0.02, 0.02]), y_edges=np.array([0.0, 0.02, 0.04]))
    bad_snapshot = valid.to_dict()
    bad_snapshot['fluid_B']['P_in_Pa'] = AIR_MAX_P_PA
    case_2d = CaseData(case_id='air-2d', config_snapshot=bad_snapshot, grid=grid_2d,
                       design_fields={}, parameters={}, model_refs=(), metadata={})
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        validate_case(case_2d)
    _assert_input_invalid(exc)
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        save_case(case_2d, tmp_path / 'bad.h5')
    _assert_input_invalid(exc)

    # Saved case written directly to HDF5 (e.g. from an older build) must fail on load_case.
    from tm1.file_io.hdf5_data import write_record
    h5_path = write_record(tmp_path / 'legacy_air.h5', case_2d, 'CaseData')
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        load_case(h5_path)
    _assert_input_invalid(exc)

    # In-memory 3D and Quick Design cases also fail solver-side validation.
    grid_3d = dict(dimension=3, length_unit='m', axis_order=('x', 'y', 'z'),
                   dx=np.array([0.025, 0.025]), x_edges=np.array([0.0, 0.025, 0.05]),
                   dy=np.array([0.02, 0.02]), y_edges=np.array([0.0, 0.02, 0.04]),
                   dz=np.array([0.02, 0.02]), z_edges=np.array([0.0, 0.02, 0.04]))
    case_3d = CaseData(case_id='air-3d', config_snapshot={}, grid=grid_3d, design_fields={},
                       parameters=dict(fluid_type_A='air', P_inA=AIR_MAX_P_PA), model_refs=(), metadata={})
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        validate_saved_3d(case_3d)
    _assert_input_invalid(exc)

    case_quick = CaseData(case_id='air-qd', config_snapshot={}, grid=grid_3d, design_fields={},
                          parameters=dict(operating_point=dict(hot_fluid='air', P_in_h=12e6,
                                                               cold_fluid='water', P_in_c=2e5)),
                          model_refs=(), metadata=dict(model='plug_ltne_analytic_dp_v1'))
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        validate_saved_quick(case_quick)
    _assert_input_invalid(exc)


def test_quick_design_and_cli_design_reject_high_pressure_air(tmp_path):
    from main import main as cli_main

    DesignCase(**_quick_case_kwargs(P_in_h=AIR_MAX_P_PA - 1.0, P_in_c=AIR_MAX_P_PA - 1.0))
    for field in ('P_in_h', 'P_in_c'):
        with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
            DesignCase(**_quick_case_kwargs(**{field: AIR_MAX_P_PA}))
        _assert_input_invalid(exc)

    csv_path = tmp_path / 'cases.csv'
    csv_path.write_text(
        'case,hot_fluid,T_in_h_K,P_in_h_kPa,mdot_h,cold_fluid,T_in_c_K,P_in_c_kPa,mdot_c,Q_kW,dPlim_h,dPlim_c\n'
        '1,air,450,10000,0.01,air,300,200,0.01,0.5,0.05,0.05\n',
        encoding='utf-8',
    )
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        load_cases(str(csv_path))
    _assert_input_invalid(exc)
    with pytest.raises(ValueError, match=LIMIT_PATTERN):
        cli_main(['design', '--xlsx', str(csv_path), '--out', str(tmp_path / 'out.xlsx')])

    duck = SimpleNamespace(**_quick_case_kwargs(P_in_c=AIR_MAX_P_PA))
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        pressure_fractions(duck, 'Gyroid', 7.0, 0.6, 0.04, 0.05)
    _assert_input_invalid(exc)
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        prepare_quick_design(duck, 'Gyroid', 7.0, 0.6, 0.04, 0.05, case_id='qd-hi')
    _assert_input_invalid(exc)


def test_worker_catalog_queries_and_optimization_reject_high_pressure_air():
    catalog = Catalog()
    bad_cfg = _air_config(p_a=AIR_MAX_P_PA)
    bad_dict = bad_cfg.to_dict()

    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        tpms_compute('Gyroid', 7.0, 0.6, 5.0, 400.0, AIR_MAX_P_PA, 16.0, fluid_type='air')
    _assert_input_invalid(exc)

    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        catalog.handler('model.tpms_point')(
            topology='Gyroid', L_cell_mm=7.0, t_wall_mm=0.6, u_mps=5.0, T_in_K=400.0,
            P_in_Pa=AIR_MAX_P_PA, k_s_W_mK=16.0, fluid='air',
            sco2_nu={}, co2_geometry=False, df_mode='cfd_smooth',
        )
    _assert_input_invalid(exc)

    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        preflight_config(bad_cfg)
    _assert_input_invalid(exc)
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        worker_query.preflight(bad_dict)
    _assert_input_invalid(exc)

    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        resolve_inlet_flow_config(bad_cfg)
    _assert_input_invalid(exc)
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        worker_query.resolve_inlet_flow(bad_dict)
    _assert_input_invalid(exc)

    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        sweep('Gyroid', dict(L_cell_mm=7.0, t_wall_mm=0.6, u_A_mps=5.0,
                             T_in_K=400.0, P_in_Pa=AIR_MAX_P_PA),
              'L_cell_mm', 't_wall_mm', 'Q_per_vol', 3)
    _assert_input_invalid(exc)

    good_cfg = _air_config()
    bad_rows = [dict(condition_id='c1', T_in_A_K=400.0, P_in_A_Pa=AIR_MAX_P_PA, mass_flow_A_kg_s=0.01,
                     T_in_B_K=300.0, P_in_B_Pa=200000.0, mass_flow_B_kg_s=0.01)]
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        condition_inputs(good_cfg, bad_rows)
    _assert_input_invalid(exc)
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        study_arguments(good_cfg, bad_rows, {}, 'sobol', 2, 2, 1, 0, None)
    _assert_input_invalid(exc)


def test_native_preparation_rejects_high_pressure_air():
    from tm1.cpp_interface import extensions, inlet_properties, native_preparation, quick_preparation
    from tm1.run_control.diagnostics import WaterStateError

    try:
        extensions.load('preparation')
    except (FileNotFoundError, RuntimeError):
        pytest.skip('native preparation extension is not available in this environment')

    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        inlet_properties.query_values(
            'Gyroid', 7.0, 0.6, 2.0, 400.0, AIR_MAX_P_PA, 'air', None, None,
            None, None, None, lambda *_: None, WaterStateError, records={}, exact_co2_drag=False,
        )
    _assert_input_invalid(exc, code='stage.invalid_input')
    assert exc.value.diagnostic['details'].get('side') is None

    policy = SimpleNamespace(observe_range=None, observe_notice=None, observe_event=None, chi_error=None)
    bad_2d = _air_config(p_a=AIR_MAX_P_PA)
    src_2d, _ = native_preparation.pack_input(bad_2d, None, lambda fluid: fluid.u_mps, lambda *_: None)
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        native_preparation.run_preparation(
            'prepare_flow_case', src_2d, chi=None, allow=False, validate=None,
            policy=policy, water_error=WaterStateError, finish=lambda *_: None,
        )
    _assert_input_invalid(exc, code='stage.invalid_input')
    assert exc.value.diagnostic['details'].get('side') == 'A'

    bad_3d = _air_config(p_b=AIR_MAX_P_PA, is_3d=True)
    src_3d, _ = native_preparation.pack_volume_input(bad_3d, None, lambda fluid: fluid.u_mps, 100000)
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        native_preparation.run_volume_preparation(
            'prepare_flow_case', src_3d, chi=None, allow=False, validate=None,
            policy=policy, water_error=WaterStateError,
        )
    _assert_input_invalid(exc, code='stage.invalid_input')
    assert exc.value.diagnostic['details'].get('side') == 'B'

    quick_state = SimpleNamespace(
        full=False, topo='Gyroid', arrangement='counter', prop_model='exact',
        fluids=('air', 'air'), chi=None, strict=True, init=None, l=7.0, t=0.6,
        values=(7.0, 0.6, 0.05, 0.05, 0.04, 16.0, 1e-6, 0.01, 0.01, 450.0, 300.0, AIR_MAX_P_PA, 200000.0),
    )
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        quick_preparation.run_preparation(quick_state, observe=lambda *_: None)
    _assert_input_invalid(exc, code='stage.invalid_input')
