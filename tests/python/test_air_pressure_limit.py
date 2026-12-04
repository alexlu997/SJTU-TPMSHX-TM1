"""Ideal-gas air inlet pressure limit (< 10 MPa) across all non-GUI entry points."""
from __future__ import annotations

from dataclasses import asdict
import json
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest

from tm1.applications.design import sizing
from tm1.applications.design.cases import DesignCase, load_cases
from tm1.applications.design.sensitivity import sweep
from tm1.applications.design.workflow import run_design
from tm1.applications.optimization.optimization_job import _search, condition_inputs, study_arguments
from tm1.applications.protocol.catalog import Catalog
from tm1.applications.worker import control as worker_control
from tm1.data_types.case_data import CaseData
from tm1.data_types.compute_config import (
    AIR_MAX_P_PA, ComputeConfig, FluidConfig, GeometryConfig, Sco2NuConfig, SolverConfig,
)
from tm1.data_types.persistence_validation import validate_case, validate_case_air_pressures
from tm1.file_io.case_io import load_case, save_case
from tm1.model_configs.model_parameters import (
    air_max_pressure_pa, air_pressure_limit_error, load_model_parameters,
)
from tm1.physical_models.tpms_calc import compute as tpms_compute
from tm1.preprocess.api import prepare_quick_design, resolve_inlet_flow_config
from tm1.preprocess.preflight import preflight_config
from tm1.preprocess.quick_design import pressure_fractions
from tm1.run_control.diagnostics import diagnosed
from tm1.run_control.module_ports import RunControl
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

    below = math.nextafter(AIR_MAX_P_PA, 0.0)
    _air_config(p_a=below, p_b=below).validate()
    _air_config(fluid_a='sco2', p_a=12e6, fluid_b='water', p_b=2e6).validate()

    for side, kwargs in (('A', {'p_a': AIR_MAX_P_PA}), ('B', {'p_b': 12e6})):
        with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
            _air_config(**kwargs).validate()
        _assert_input_invalid(exc)
        assert f'fluid {side}' in str(exc.value)


def test_config_from_dict_string_pressures_and_cli(tmp_path):
    from main import main as cli_main

    raw_ok = _air_config().to_dict()
    raw_ok['fluid_A']['P_in_Pa'] = '9999999'
    ok_file = tmp_path / 'air_ok_str.json'
    ok_file.write_text(json.dumps(raw_ok), encoding='utf-8')
    assert float(ComputeConfig.from_json(ok_file).fluid_A.P_in_Pa) == 9999999.0
    assert cli_main(['summary', str(ok_file), '--dry-run']) == 0

    for raw_pressure, expected_float in ((AIR_MAX_P_PA, 10_000_000.0), ('10000000', 10_000_000.0), ('12000000', 12_000_000.0)):
        raw = _air_config().to_dict()
        raw['fluid_A']['P_in_Pa'] = raw_pressure
        with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
            ComputeConfig.from_dict(raw)
        _assert_input_invalid(exc)
        assert exc.value.diagnostic['details']['P_abs_Pa'] == expected_float

        config_file = tmp_path / f'air_{expected_float:.0f}.json'
        config_file.write_text(json.dumps(raw), encoding='utf-8')
        with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
            ComputeConfig.from_json(config_file)
        _assert_input_invalid(exc)
        with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
            cli_main(['summary', str(config_file), '--dry-run'])
        _assert_input_invalid(exc)
        with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
            cli_main(['prepare', str(config_file), str(tmp_path / 'case.yaml'), '--case-id', 'air-hi'])
        _assert_input_invalid(exc)


def test_saved_cases_validate_executed_parameters_not_snapshot(tmp_path):
    from tm1.file_io.hdf5_data import write_record

    grid_2d = dict(dimension=2, length_unit='m', axis_order=('x', 'y'),
                   dx=np.array([0.025, 0.025]), x_edges=np.array([0.0, 0.025, 0.05]),
                   dy=np.array([0.02, 0.02]), y_edges=np.array([0.0, 0.02, 0.04]))
    # 2D executed parameters: omitted fluid type defaults to 'air' per FluidConfig decoding;
    # empty provenance config_snapshot must not hide the invalid executed pressure.
    bad_2d = CaseData(
        case_id='air-2d-default-type', config_snapshot={}, grid=grid_2d, design_fields={},
        parameters={'run_settings': {'fluid_A': {'P_in_Pa': AIR_MAX_P_PA}, 'fluid_B': {'P_in_Pa': 101325.0}}},
        model_refs=(), metadata={},
    )
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        validate_case(bad_2d)
    _assert_input_invalid(exc)
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        save_case(bad_2d, tmp_path / 'bad2d.h5')
    _assert_input_invalid(exc)
    h5_2d = write_record(tmp_path / 'legacy_2d.h5', bad_2d, 'CaseData')
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        load_case(h5_2d)
    _assert_input_invalid(exc)

    # 3D archive variant: provenance config_snapshot with 10 MPa must NOT false-reject a
    # valid executed 3D archive (192362 Pa), while invalid executed P_inA=10 MPa IS rejected.
    grid_3d = dict(dimension=3, length_unit='m', axis_order=('x', 'y', 'z'),
                   dx=np.array([0.025, 0.025]), x_edges=np.array([0.0, 0.025, 0.05]),
                   dy=np.array([0.02, 0.02]), y_edges=np.array([0.0, 0.02, 0.04]),
                   dz=np.array([0.02, 0.02]), z_edges=np.array([0.0, 0.02, 0.04]))
    stale_snapshot = {'fluid_A': {'type': 'air', 'P_in_Pa': AIR_MAX_P_PA}}
    valid_3d = CaseData(
        case_id='air-3d-stale-snapshot', config_snapshot=stale_snapshot, grid=grid_3d, design_fields={},
        parameters=dict(fluid_type_A='air', P_inA=192362.0, fluid_type_B='water', P_inB=200000.0),
        model_refs=(), metadata={},
    )
    validate_case(valid_3d)
    saved_3d = save_case(valid_3d, tmp_path / 'valid3d.h5')
    assert load_case(saved_3d).parameters['P_inA'] == 192362.0

    bad_3d = CaseData(
        case_id='air-3d-bad-exec', config_snapshot={}, grid=grid_3d, design_fields={},
        parameters=dict(fluid_type_A='air', P_inA=AIR_MAX_P_PA), model_refs=(), metadata={},
    )
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        validate_saved_3d(bad_3d)
    _assert_input_invalid(exc)

    # Quick Design: provenance snapshot does not false-reject; executed operating_point is enforced.
    valid_quick = CaseData(
        case_id='air-qd-stale-snapshot', config_snapshot={'hot_fluid': 'air', 'P_in_h': 12e6},
        grid=grid_3d, design_fields={},
        parameters=dict(operating_point=dict(hot_fluid='air', P_in_h=200000.0, cold_fluid='water', P_in_c=2e5)),
        model_refs=(), metadata=dict(model='plug_ltne_analytic_dp_v1'),
    )
    validate_case_air_pressures(valid_quick)

    bad_quick = CaseData(
        case_id='air-qd-bad-exec', config_snapshot={}, grid=grid_3d, design_fields={},
        parameters=dict(operating_point=dict(hot_fluid='air', P_in_h=12e6, cold_fluid='water', P_in_c=2e5)),
        model_refs=(), metadata=dict(model='plug_ltne_analytic_dp_v1'),
    )
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        validate_saved_quick(bad_quick)
    _assert_input_invalid(exc)


def test_quick_design_and_mutated_case_reject_before_work(tmp_path, monkeypatch):
    from main import main as cli_main

    below = math.nextafter(AIR_MAX_P_PA, 0.0)
    DesignCase(**_quick_case_kwargs(P_in_h=below, P_in_c=below))
    for field in ('P_in_h', 'P_in_c'):
        with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
            DesignCase(**_quick_case_kwargs(**{field: AIR_MAX_P_PA}))
        _assert_input_invalid(exc)

    # Mutated DesignCase must fail in run_design BEFORE any geometry or t_target work starts.
    mutated = DesignCase(**_quick_case_kwargs())
    mutated.P_in_c = AIR_MAX_P_PA
    calls = {'geometry': 0, 't_target': 0}

    def forbid_geometry(*args, **kwargs):
        calls['geometry'] += 1
        raise AssertionError('tpms_geometry must not be called for invalid air pressure')

    def forbid_t_target(*args, **kwargs):
        calls['t_target'] += 1
        raise AssertionError('t_target must not be called for invalid air pressure')

    monkeypatch.setattr(sizing, 'tpms_geometry', forbid_geometry)
    monkeypatch.setattr(sizing, 't_target', forbid_t_target)
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        run_design([mutated], mode='fixed', cell=('Gyroid', 7.0, 0.6))
    _assert_input_invalid(exc)
    assert calls == {'geometry': 0, 't_target': 0}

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


def test_worker_catalog_real_validation_and_optimization_outputs(tmp_path):
    catalog = Catalog()
    bad_cfg = _air_config(p_a=AIR_MAX_P_PA)
    bad_dict = bad_cfg.to_dict()

    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        tpms_compute('Gyroid', 7.0, 0.6, 5.0, 400.0, AIR_MAX_P_PA, 16.0, fluid_type='air')
    _assert_input_invalid(exc)

    # Dispatch through real v1 Catalog schema validation + handler + JSON-RPC error reply.
    queries = (
        ('model.tpms_point', dict(
            topology='Gyroid', L_cell_mm=7.0, t_wall_mm=0.6, u_mps=5.0, T_in_K=400.0,
            P_in_Pa=AIR_MAX_P_PA, k_s_W_mK=16.0, fluid='air',
            sco2_nu=asdict(Sco2NuConfig()), co2_geometry=False, df_mode='cfd_smooth',
        )),
        ('case.preflight', dict(config=bad_dict)),
        ('case.resolve_inlet_flow', dict(config=bad_dict)),
        ('design.sensitivity_sweep', dict(
            topology='Gyroid',
            fixed=dict(L_cell_mm=7.0, t_wall_mm=0.6, u_A_mps=5.0, T_in_K=400.0, P_in_Pa=AIR_MAX_P_PA),
            x_axis='L_cell_mm', y_axis='t_wall_mm', metric='Q_per_vol', steps=3,
        )),
    )
    for method, params in queries:
        catalog.validate(method, 'params', params)
        with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
            catalog.handler(method)(**params)
        _assert_input_invalid(exc)
        reply = worker_control._exception_reply(1, exc.value)
        assert reply['error']['code'] == -32000
        assert reply['error']['data']['code'] == 'input.invalid'

    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        preflight_config(bad_cfg)
    _assert_input_invalid(exc)
    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        resolve_inlet_flow_config(bad_cfg)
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

    # _search must preserve structured diagnostics AND collect any already-written input/report outputs.
    def _context(out_dir):
        return SimpleNamespace(
            output_directory=out_dir, job_directory=None, control=RunControl(),
            pause_check=lambda: False, emit=lambda *a, **k: None, cause=None,
        )

    def _fail_before_write(**_kwargs):
        raise diagnosed(ValueError('Air fluid A inlet pressure must be < 10 MPa'), 'input.invalid',
                        field='fluid_A.P_in_Pa', side='A', P_abs_Pa=AIR_MAX_P_PA, max_Pa=AIR_MAX_P_PA)

    pre_dir = tmp_path / 'bo-pre-fail'
    pre_outcome = _search(_fail_before_write, {'output_dir': str(pre_dir)}, _context(pre_dir))
    assert pre_outcome['state'] == 'failed'
    assert pre_outcome['error']['code'] == 'input.invalid'
    assert pre_outcome['outputs'] == {}

    post_dir = tmp_path / 'bo-post-fail'

    def _fail_after_write(**_kwargs):
        post_dir.mkdir(parents=True, exist_ok=True)
        (post_dir / 'optimization-input.json').write_text('{}', encoding='utf-8')
        (post_dir / 'optimization.json').write_text('{"status": "failed"}', encoding='utf-8')
        raise diagnosed(ValueError('Air fluid A inlet pressure must be < 10 MPa'), 'input.invalid',
                        field='fluid_A.P_in_Pa', side='A', P_abs_Pa=AIR_MAX_P_PA, max_Pa=AIR_MAX_P_PA)

    post_outcome = _search(_fail_after_write, {'output_dir': str(post_dir)}, _context(post_dir))
    assert post_outcome['state'] == 'failed'
    assert post_outcome['error']['code'] == 'input.invalid'
    assert set(post_outcome['outputs']) == {'input', 'report'}


def test_native_preparation_rejects_before_geometry_cache():
    from tm1.cpp_interface import extensions, inlet_properties, native_preparation, quick_preparation
    from tm1.physical_models import tpms_calc, tpms_geometry
    from tm1.run_control.diagnostics import WaterStateError

    try:
        extensions.load('preparation')
    except (FileNotFoundError, RuntimeError) as error:
        if os.environ.get('TPMSHX_REQUIRE_NATIVE_DEPS_TESTS') == '1' or 'TPMSHX_PREPARATION_EXTENSION' in os.environ:
            pytest.fail(str(error))
        pytest.skip(str(error))

    tpms_calc.compute.cache_clear()
    tpms_geometry.compute_geometry.cache_clear()
    before = tpms_geometry.compute_geometry.cache_info()
    assert before.misses == 0 and before.currsize == 0

    with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
        inlet_properties.query_values(
            'Gyroid', 7.0, 0.6, 2.0, 400.0, AIR_MAX_P_PA, 'air', None, None,
            None, None, None, lambda *_: None, WaterStateError, records={}, exact_co2_drag=False,
        )
    _assert_input_invalid(exc, code='stage.invalid_input')
    assert exc.value.diagnostic['details'].get('side') is None
    assert tpms_geometry.compute_geometry.cache_info().misses == 0
    assert tpms_geometry.compute_geometry.cache_info().currsize == 0

    # Hot water (350 K) + cold air (10 MPa) must reject BEFORE geometry cache or hot-side property work.
    for full in (False, True):
        quick_state = SimpleNamespace(
            full=full, topo='Gyroid', arrangement='counter', prop_model='exact' if not full else 'const',
            fluids=('water', 'air'), chi=None, strict=True, init=None, l=7.0, t=0.6,
            values=(7.0, 0.6, 0.05, 0.05, 0.04, 16.0, 1e-6, 0.01, 0.01, 350.0, 300.0, 200000.0, AIR_MAX_P_PA),
        )
        with pytest.raises(ValueError, match=LIMIT_PATTERN) as exc:
            quick_preparation.run_preparation(quick_state, observe=lambda *_: None)
        _assert_input_invalid(exc, code='stage.invalid_input')
        assert tpms_geometry.compute_geometry.cache_info().misses == 0
        assert tpms_geometry.compute_geometry.cache_info().currsize == 0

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
