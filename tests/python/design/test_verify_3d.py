"""Unit, contract, and negative tests for meter-scale Quick Design and Top-K 3D verification."""
from __future__ import annotations

from types import SimpleNamespace
import math

import numpy as np
import openpyxl
import pytest

from tm1.applications.design import record, report, select, sizing, verify_3d
from tm1.applications.design.cases import DesignCase
from tm1.applications.design.workflow import run_design
from tm1.applications.protocol.catalog import Catalog
from tm1.applications.records import read_record
from tm1.data_types.metric_spec import MetricSpec
from tm1.data_types.performance_result import MetricValue, PerformanceResult
from tm1.file_io.text_file import read_json
from tm1.preprocess.api import prepare_fixed_mass_flow_case
from tm1.preprocess.inlet_flow import total_inlet_mass_capacity
from tm1.run_control.cancellation import CancelledError
from tm1.run_control.module_ports import RunControl
from tm1.run_control.provenance import source_context


def _sample_case(case_id: int = 1, *, hot: str = 'air', cold: str = 'air',
                 q_w: float | None = 50_000.0, dT: float | None = None) -> DesignCase:
    return DesignCase(
        case=case_id,
        hot_fluid=hot, T_in_h=422.0, P_in_h=192_362.0, mdot_h=1.0,
        cold_fluid=cold, T_in_c=322.0, P_in_c=101_325.0, mdot_c=0.6,
        Q=q_w, dPlim_h=0.10, dPlim_c=0.10, dT=dT,
    )


def _design(topo: str = 'Gyroid', l: float = 7.0, t: float = 0.6, *,
            s: float = 0.5, Lx: float = 1.0, height: float = 0.5,
            V: float | None = None, weight: float = 100.0,
            feasible: bool = True, arrangement: str = 'cross',
            case_id: int = 1) -> sizing.Design:
    vol = s * (height or s) * Lx if V is None else V
    return sizing.Design(
        feasible=feasible, topo=topo, l=l, t=t, s=s, Lx=Lx, arrangement=arrangement,
        V=vol, weight=weight, dP_hot_max=0.05, dP_cold_max=0.05, T_out_hot_max=340.0,
        reason='' if feasible else 'dP>lim@final',
        percase=[dict(
            case=case_id, hot_fluid='air', cold_fluid='air',
            T_air_out=340.0, T_cold_out=380.0, Q_W=80_000.0, Q_cold_W=80_000.0,
            dP_hot_pa=10_000.0, dP_hot_frac=0.052, dP_cold_pa=5_000.0, dP_cold_frac=0.049,
            Re_hot=1300.0, Re_cold=1200.0, energy_imbalance_rel=1e-6,
            energy_imbalance_status='available', energy_imbalance_reason='',
            warnings=[], run_status=dict(
                execution='completed', converged=True, screening=True,
                physical_validation='not_established',
                passes=[dict(converged=True, iterations=5, residual=1e-5, delegated_to_2d=True)],
            ),
            acceptance_reasons=[], acceptance_records=(), warning_records=(),
        )] if feasible else [],
        height=height, Re_hot_max=1300.0, Re_cold_max=1200.0,
    )


def _metric(name: str, value: float, unit: str) -> MetricValue:
    return MetricValue(value, MetricSpec(name, unit, 'native_boundary_v1'), 'available', '')


def _synthetic_3d_eval(
    monkeypatch,
    *,
    q_hot: float = 85_000.0,
    q_cold_uptake: float = 85_000.0,
    dp_hot: float = 12_000.0,
    dp_cold: float = 5_800.0,
    t_out_hot: float = 327.0,
    t_out_cold: float = 390.0,
    converged: bool = True,
    design_eligible: bool = True,
    opt_passed: bool = True,
    opt_reasons: list[str] | None = None,
    checks: dict | None = None,
    df_application: dict | None = None,
    low_re_corner_case: str | None = None,
    pair: tuple[str, str] = ('air', 'water'),
    missing_metrics: tuple[str, ...] = (),
):
    """Build deterministic synthetic 3D field + performance outputs for verify_3d tests."""
    from tm1.model_configs.model_parameters import load_model_parameters
    from tm1.physical_models.fluid_props import get

    shape = (3, 1, 1)
    grid = dict(dimension=3, dx=np.array([1.0, 2.0, 3.0]), dy=np.ones(1), dz=np.ones(1))
    diameter, area, length = 1.0, 1.0, 1.0
    model_params = load_model_parameters()
    r_air = float(model_params['envelope']['r_air_default'])
    pr_air = float(model_params['nu']['pr_air'])
    p_std = float(model_params['constants']['standard_pressure_pa'])
    params = dict(
        tpms_type='Gyroid', fluid_type_A=pair[0], fluid_type_B=pair[1],
        continuous_field=False,
        P_inA=p_std, P_inB=p_std,
        thermal_geometry=dict(uniform=dict(D_h=diameter, A_0=area)),
        prepared=dict(properties={s: dict(rho=1.0, mu=1.0, k=1.0, cp=1.0) for s in 'AB'}),
        u_A=10.0, u_B=0.15,
        df_application=df_application or {},
    )
    ts = np.full(shape, 320.0, dtype=float)
    fields = {'Ts': ts}
    if checks is None:
        checks = {'inlet': [], 'final': []}
        for side, fluid in zip('AB', pair):
            bounds, allowed = ([400.0, 16000.0], [360.0, 17600.0]) if fluid == 'air' else ([90.0, 51000.0], [81.0, 56100.0])
            if low_re_corner_case == 'admitted' and fluid == 'water':
                re = np.array([12.0, 85.0, 110.0]).reshape(shape)
            elif low_re_corner_case == 'high_re_air' and fluid == 'air':
                re = np.array([500.0, 19429.0, 1000.0]).reshape(shape)
            elif low_re_corner_case == 'high_re_air' and fluid == 'water':
                re = np.array([12.0, 85.0, 110.0]).reshape(shape)
            else:
                re = np.array([1200.0, 1300.0, 1400.0]).reshape(shape)
            if fluid in ('air', 'water'):
                t_local = np.array([310.0, 330.0, 300.0] if fluid == 'water' else [340.0, 350.0, 360.0]).reshape(shape)
                p_local = np.full(shape, 120000.0 if fluid == 'air' else p_std, dtype=float)
                if fluid == 'air':
                    fields['P_thermal_' + side] = p_local
                fl_model = get(fluid)
                target_q_per_v = np.array([1.0, -1.0, 97.0 / 3.0]).reshape(shape)
                for _ in range(15):
                    mu_loc = np.asarray(fl_model.mu(t_local, p_local), dtype=float)
                    k_loc = np.asarray(fl_model.k(t_local, p_local), dtype=float)
                    if fluid == 'air':
                        rho_loc = p_local / (r_air * t_local)
                        nu = 1.28 * 0.126 * pr_air ** (1.0 / 3.0) * re ** 0.7898 * (diameter / length) ** 0.2409
                    else:
                        rho_loc = np.asarray(fl_model.rho(t_local, p_local), dtype=float)
                        cp_loc = np.asarray(fl_model.cp(t_local, p_local), dtype=float)
                        nu = 0.3941 * re ** 0.6435 * (cp_loc * mu_loc / k_loc) ** (1.0 / 3.0)
                    hv = np.maximum(nu, 4.36) * k_loc * area / diameter
                    t_local = ts - (target_q_per_v * 1e-2) / hv
                mu_loc = np.asarray(fl_model.mu(t_local, p_local), dtype=float)
                k_loc = np.asarray(fl_model.k(t_local, p_local), dtype=float)
                if fluid == 'air':
                    rho_loc = p_local / (r_air * t_local)
                    nu = 1.28 * 0.126 * pr_air ** (1.0 / 3.0) * re ** 0.7898 * (diameter / length) ** 0.2409
                else:
                    rho_loc = np.asarray(fl_model.rho(t_local, p_local), dtype=float)
                    cp_loc = np.asarray(fl_model.cp(t_local, p_local), dtype=float)
                    nu = 0.3941 * re ** 0.6435 * (cp_loc * mu_loc / k_loc) ** (1.0 / 3.0)
                hv = np.maximum(nu, 4.36) * k_loc * area / diameter
                for axis in 'uvw':
                    fields[axis + 'c' + side] = re * mu_loc / (rho_loc * diameter) - 1e-12 if axis == 'u' else np.zeros(shape)
                fields['h_v' + side] = hv
                fields['T' + side.lower()] = t_local
            else:
                nu = 0.3941 * re ** 0.6435
                hv = np.maximum(nu, 4.36) * area / diameter
                for axis in 'uvw':
                    fields[axis + 'c' + side] = re / diameter - 1e-12 if axis == 'u' else np.zeros(shape)
                fields['h_v' + side] = hv
                fields['T' + side.lower()] = np.array([-1.0, 1.0, -97.0 / 3.0]).reshape(shape) / hv
            sample = dict(side=side, quantity='Re', constraint='parameter', bounds=bounds,
                          allowed_bounds=allowed, nonfinite=0, captured=True)
            checks['inlet'].append(dict(
                sample, source=['nu', fluid, 'Gyroid'],
                minimum=[500.0, []], maximum=[500.0, []],
                status='within_original', within_limit=True,
            ))
            within = bool(re.min() >= allowed[0] and re.max() <= allowed[1])
            checks['final'].append(dict(
                sample, source=['nu_raw', fluid, 'Gyroid'],
                size=3, shape=list(shape),
                low=int((re < bounds[0]).sum()), high=int((re > bounds[1]).sum()),
                minimum=[float(re.min()), []], maximum=[float(re.max()), []],
                status='within_original' if within else 'outside_limit',
                within_limit=within,
            ))

    app_evidence = {
        'version': 'applicability_evidence_v1',
        'inlet': [
            {k: v for k, v in row.items()
             if k in ('captured', 'side', 'source', 'quantity', 'unit', 'shape', 'bounds',
                      'minimum', 'maximum', 'low', 'high', 'size', 'nonfinite')}
            for row in checks['inlet']
        ],
        'final': [
            {k: v for k, v in row.items()
             if k in ('captured', 'side', 'source', 'quantity', 'unit', 'shape', 'bounds',
                      'minimum', 'maximum', 'low', 'high', 'size', 'nonfinite')}
            for row in checks['final']
        ],
    }
    for group in ('inlet', 'final'):
        for row in app_evidence[group]:
            row.setdefault('unit', '1')
            row.setdefault('shape', [1] if group == 'inlet' else list(shape))
            row.setdefault('low', 0)
            row.setdefault('high', 0)
            row.setdefault('size', 1 if group == 'inlet' else 3)

    qual_checks = []
    for group in ('inlet', 'final'):
        for row in checks[group]:
            qual_checks.append({
                'group': group, 'side': row['side'], 'quantity': row['quantity'],
                'source': list(row['source']), 'status': row['status'],
                'within_limit': row['within_limit'],
            })

    opt_reasons_eff = list(opt_reasons) if opt_reasons is not None else ([] if opt_passed else ['applicability'])
    design_reasons_eff = [] if design_eligible else (opt_reasons_eff or ['applicability'])
    qualification = {
        'definition': 'result_qualification_v1',
        'source_result_id': 'res-synth',
        'design': {
            'status': 'eligible' if design_eligible else 'rejected',
            'eligible': design_eligible,
            'reasons': design_reasons_eff,
            'requirements': {
                'execution': True, 'convergence': converged, 'physical': True,
                'applicability': design_eligible, 'metrics': True, 'model_scope': True, 'full_solve': True,
            },
        },
        'optimization': {
            'status': 'passed' if opt_passed else 'failed',
            'passed': opt_passed,
            'reasons': opt_reasons_eff,
            'deferred': [],
        },
        'model_scope': {'passed': True},
        'applicability': {'passed': opt_passed, 'checks': qual_checks},
    }
    metrics = {
        'Q': _metric('Q', q_hot, 'W'),
        'Q_A': _metric('Q_A', q_hot, 'W'),
        'Q_B': _metric('Q_B', -q_cold_uptake, 'W'),
        'dP_A': _metric('dP_A', dp_hot, 'Pa'),
        'dP_B': _metric('dP_B', dp_cold, 'Pa'),
        'T_out_A': _metric('T_out_A', t_out_hot, 'K'),
        'T_out_B': _metric('T_out_B', t_out_cold, 'K'),
        'mass_flow_A': _metric('mass_flow_A', 1.0, 'kg/s'),
        'mass_flow_B': _metric('mass_flow_B', 0.6, 'kg/s'),
        'energy_imbalance_rel': _metric('energy_imbalance_rel', 1e-6, '1'),
    }
    for miss in missing_metrics:
        metrics.pop(miss, None)
    field = SimpleNamespace(
        case_id='case-synth',
        result_id='res-synth',
        grid=grid,
        fields=fields,
        run_status={'execution': 'completed', 'converged': converged},
        metadata=dict(
            parameters=params,
            design_fields=dict(L_field_m=length),
            applicability_evidence=app_evidence,
            df_metadata={
                'mode': 'cfd_smooth',
                'A': {'scale_K': 1.0, 'scale_F': 1.0, 'campaign': 'cfd-smooth-unit', 'scope': 'core-smooth'},
                'B': {'scale_K': 1.0, 'scale_F': 1.0, 'campaign': 'cfd-smooth-unit', 'scope': 'core-smooth'},
            },
        ),
    )
    perf = PerformanceResult('perf-synth', 'res-synth', metrics, qualification)
    monkeypatch.setattr('tm1.postprocess.api.evaluate_applicability', lambda _f: {'missing': [], 'checks': checks})
    return field, perf


def _record_bounds(cases, topo, l, t, arrangement='cross', *, rho_s=7900.0, k_s=16.0,
                   prop_model='const', height=None, control=None,
                   max_span_m=None, max_length_m=None):
    return sizing.Design(
        True, topo=topo, l=l, t=t,
        s=max_span_m or sizing.S_MAX, Lx=max_length_m or sizing.LX_MAX,
        arrangement=arrangement, V=(max_span_m or 0.45) * (max_length_m or 0.45),
    )


def test_explicit_meter_bounds_propagate_serial_loky_fixed_and_refine(monkeypatch):
    from tm1.applications.design import optimize

    cases = [_sample_case()]
    monkeypatch.setattr(select, 'size_fixed_cell', _record_bounds)
    monkeypatch.setattr(sizing, 'size_fixed_cell', _record_bounds)

    # Serial and loky parallel paths both carry explicit 2.0 m / 1.5 m caps.
    serial, _ = select.enumerate_select(
        cases, nodes=dict(topo=['Gyroid'], l=[6.0, 7.0], t=[0.5]),
        n_jobs=1, max_span_m=2.0, max_length_m=1.5,
    )
    parallel, _ = select.enumerate_select(
        cases, nodes=dict(topo=['Gyroid'], l=[6.0, 7.0], t=[0.5]),
        n_jobs=2, control=RunControl(cpu_threads=2), max_span_m=2.0, max_length_m=1.5,
    )
    assert [(d.s, d.Lx) for d in serial] == [(2.0, 1.5), (2.0, 1.5)]
    assert [(d.s, d.Lx) for d in parallel] == [(2.0, 1.5), (2.0, 1.5)]

    fixed_rows, fixed_best = run_design(
        cases, mode='fixed', cell=('Gyroid', 7.0, 0.6), max_span_m=1.8, max_length_m=1.2,
    )
    assert fixed_best is fixed_rows[0] and (fixed_best.s, fixed_best.Lx) == (1.8, 1.2)

    seen_refine = {}

    def fake_refine(cases, baseline, arrangement, **kwargs):
        seen_refine.update(kwargs)
        return baseline

    monkeypatch.setattr(optimize, 'warm_start_joint', fake_refine)
    run_design(
        cases, mode='auto', nodes=dict(topo=['Gyroid'], l=[7.0], t=[0.6]),
        refine=True, n_jobs=1, max_span_m=2.0, max_length_m=1.5,
    )
    assert seen_refine['max_span_m'] == 2.0 and seen_refine['max_length_m'] == 1.5


def test_invalid_meter_bounds_and_too_small_envelope():
    cases = [_sample_case()]
    for bad in (0.0, -0.5, math.nan, math.inf, True, '2.0'):
        with pytest.raises(ValueError, match='max_span_m'):
            run_design(cases, mode='fixed', cell=('Gyroid', 7.0, 0.6), max_span_m=bad)
        with pytest.raises(ValueError, match='max_length_m'):
            run_design(cases, mode='fixed', cell=('Gyroid', 7.0, 0.6), max_length_m=bad)
    # 15 mm span is below N_MIN * 7 mm = 28 mm: must return a clean rejected Design.
    rejected = sizing.size_fixed_cell(cases, 'Gyroid', 7.0, 0.6, max_span_m=0.015, max_length_m=0.45)
    assert not rejected.feasible and rejected.code == 'quick.cooling_unreachable'


def test_top_k_selection_deterministic_order_and_short_list():
    d_infeas = _design('Diamond', 4.0, 0.3, V=0.001, weight=1.0, feasible=False)
    d_b = _design('Gyroid', 7.0, 0.6, V=0.25, weight=50.0)
    d_a = _design('Diamond', 7.0, 0.6, V=0.25, weight=50.0)
    d_light = _design('Gyroid', 6.0, 0.5, V=0.25, weight=40.0)
    d_small = _design('Diamond', 6.0, 0.4, V=0.20, weight=60.0)
    picked = verify_3d.select_top_k_candidates([d_infeas, d_b, d_a, d_light, d_small], top_k=3)
    assert [report.cid(d) for d in picked] == ['Diamond_l6_t0.4', 'Gyroid_l6_t0.5', 'Diamond_l7_t0.6']
    assert len(verify_3d.select_top_k_candidates([d_infeas, d_small], top_k=3)) == 1

    empty_rep = verify_3d.verify_candidates_3d([d_infeas], [_sample_case()])
    assert empty_rep['status'] == 'no_feasible_candidates'
    assert empty_rep['recommendation_track'] == 'none'
    assert empty_rep['recommendation_label_zh'] == '尚无通过终验候选'
    assert empty_rep['candidates'] == []


def test_build_3d_config_ports_and_prescribed_mass_flow_conservation():
    case = _sample_case()
    meter = _design('Gyroid', 7.0, 0.6, s=0.5, Lx=1.0, height=0.5, arrangement='cross')
    cfg = verify_3d.build_3d_config(meter, case, grid=(16, 8, 8), port_template='full_open')
    assert (cfg.geometry.L_dom_m, cfg.geometry.H_dom_m, cfg.geometry.Lz_m) == (1.0, 0.5, 0.5)
    assert cfg.bc_A.dir == 0 and cfg.bc_B.dir == 3

    # Prepared fixed-mass-flow case must reproduce prescribed mdot_h and mdot_c exactly.
    prepared = prepare_fixed_mass_flow_case(
        cfg, mass_flow_A_kg_s=case.mdot_h, mass_flow_B_kg_s=case.mdot_c, case_id='mass-check-1',
    )
    for side, target in (('A', case.mdot_h), ('B', case.mdot_c)):
        actual = prepared.parameters['u_' + side] * total_inlet_mass_capacity(
            prepared.design_fields, prepared.parameters, prepared.grid, side,
        )
        assert actual == pytest.approx(target, rel=1e-12, abs=0.0)

    # Partial port template scales by L_dom and preserves total prescribed mass flow.
    partial_tpl = {
        'kind': 'partial_template',
        'side_B': {'in_ctr_frac': 0.8, 'in_w_frac': 0.25, 'out_ctr_frac': 0.2, 'out_w_frac': 0.25},
    }
    cfg_partial = verify_3d.build_3d_config(meter, case, grid=(24, 12, 8), port_template=partial_tpl)
    assert cfg_partial.bc_B.in_ctr == pytest.approx(0.8) and cfg_partial.bc_B.in_w == pytest.approx(0.25)
    prep_p = prepare_fixed_mass_flow_case(
        cfg_partial, mass_flow_A_kg_s=case.mdot_h, mass_flow_B_kg_s=case.mdot_c, case_id='mass-check-2',
    )
    actual_b = prep_p.parameters['u_B'] * total_inlet_mass_capacity(
        prep_p.design_fields, prep_p.parameters, prep_p.grid, 'B',
    )
    assert actual_b == pytest.approx(case.mdot_c, rel=1e-12, abs=0.0)
    assert prep_p.parameters['u_B'] > prepared.parameters['u_B'] * 3.5  # 4x smaller open area -> ~4x speed

    # Hot/cold direction contract rejects T_in_h <= T_in_c.
    bad_case = DesignCase(1, 'air', 300.0, 200_000.0, 0.5, 'air', 350.0, 200_000.0, 0.5, 5_000.0, 0.1, 0.1)
    with pytest.raises(ValueError, match='hot inlet temperature'):
        verify_3d.build_3d_config(meter, bad_case, grid=(16, 8, 8))

    # Shanghai staggered requires cross arrangement.
    counter_d = _design('Gyroid', 7.0, 0.6, arrangement='counter')
    with pytest.raises(ValueError, match='cross arrangement'):
        verify_3d.build_3d_config(counter_d, case, grid=(16, 8, 8), port_template='shanghai_staggered')


def test_grid_tiers_and_meter_scale_port_wall_refine_ratio_check():
    from tm1.physical_models.tpms_calc import geometry as tpms_geometry
    dh = float(tpms_geometry('Gyroid', 7.0, 0.6, 16.0)['D_h'])

    # Verified meter-scale full-open preset -> (32,16,16) / (64,32,32).
    full_ports = (
        dict(dir=0, in_ctr=0.25, in_w=0.5, out_ctr=0.25, out_w=0.5),
        dict(dir=3, in_ctr=0.5, in_w=1.0, out_ctr=0.5, out_w=1.0),
    )
    meter_plan = verify_3d.select_verification_grids(
        1.0, 0.5, 0.5, dh, full_ports, port_template_kind='full_open',
    )
    assert meter_plan['coarse_grid'] == (32, 16, 16)
    assert meter_plan['fine_grid'] == (64, 32, 32)
    assert meter_plan['port_wall_refine'] is False

    # Verified Shanghai staggered preset -> (92,14,10) / (156,26,18) with port_wall_refine=True.
    sh_ports = (
        dict(dir=0, in_ctr=0.021, in_w=0.042, out_ctr=0.021, out_w=0.042),
        dict(dir=3, in_ctr=0.154, in_w=0.042, out_ctr=0.028, out_w=0.042),
    )
    sh_plan = verify_3d.select_verification_grids(
        0.182, 0.042, 0.042, dh, sh_ports, port_template_kind='shanghai_staggered',
    )
    assert sh_plan['coarse_grid'] == (92, 14, 10)
    assert sh_plan['fine_grid'] == (156, 26, 18)
    assert sh_plan['port_wall_refine'] is True
    assert sh_plan['port_wall_refine_check']['stretch_warning'] is False

    # Meter-scale partial ports: fixed 56 um wall layer triggers stretch_warning, auto disables pwr.
    m_partial = (
        dict(dir=0, in_ctr=0.25, in_w=0.5, out_ctr=0.25, out_w=0.5),
        dict(dir=3, in_ctr=0.8, in_w=0.25, out_ctr=0.2, out_w=0.25),
    )
    mp_plan = verify_3d.select_verification_grids(
        1.0, 0.5, 0.5, dh, m_partial, port_template_kind='partial_template', port_wall_refine='auto',
    )
    assert mp_plan['port_wall_refine'] is False
    assert mp_plan['port_wall_refine_check']['stretch_warning'] is True
    assert mp_plan['fine_cells'] > mp_plan['coarse_cells']


def _patch_3d_pipeline(monkeypatch, resolver):
    """Patch prepare/solve/evaluate inside verify_3d to run deterministic contract tests."""
    def fake_prepare(config, *, mass_flow_A_kg_s, mass_flow_B_kg_s, case_id):
        return SimpleNamespace(
            case_id=case_id,
            config=config,
            parameters={'u_A': 10.0, 'u_B': 0.15},
            grid={'dimension': 3},
        )

    def fake_run(prepared, control=None):
        return resolver(prepared)

    def fake_eval(field):
        return field._perf

    monkeypatch.setattr(verify_3d, 'prepare_fixed_mass_flow_case', fake_prepare)
    monkeypatch.setattr(verify_3d, 'run_case', fake_run)
    monkeypatch.setattr(verify_3d, 'evaluate', fake_eval)


def test_cross_constraint_flip_reranks_and_selects_formal(monkeypatch):
    case = _sample_case(q_w=50_000.0)
    c1 = _design('Diamond', 6.0, 0.4, V=0.10, weight=40.0)  # screening #1, will fail 3D dP
    c2 = _design('Gyroid', 7.0, 0.6, V=0.25, weight=50.0)   # screening #2, passes 3D coarse + fine

    def resolver(prepared):
        geom = prepared.config.geometry
        is_c1 = geom.tpms == 'Diamond'
        field, perf = _synthetic_3d_eval(
            monkeypatch,
            dp_hot=30_000.0 if is_c1 else 12_000.0,  # c1: 30000/192362 = 0.156 > 0.10
            q_hot=80_000.0, q_cold_uptake=80_000.0,
            pair=('air', 'air'),
        )
        field._perf = perf
        return field

    _patch_3d_pipeline(monkeypatch, resolver)
    rep = verify_3d.verify_candidates_3d([c1, c2], [case], top_k=2)
    assert rep['recommendation_track'] == 'formal'
    assert rep['final_checked'] is True
    assert rep['recommended_config_id'] == 'Gyroid_l7_t0.6'
    assert rep['candidates'][0]['config_id'] == 'Gyroid_l7_t0.6'
    assert rep['candidates'][0]['rank_3d'] == 1
    assert rep['candidates'][1]['config_id'] == 'Diamond_l6_t0.4'
    assert rep['candidates'][1]['coarse_summary']['constraints_passed'] is False
    assert rep['physical_validation'] == 'not_established'


def test_negative_a_research_admitted_low_re_corners_never_gets_formal(monkeypatch):
    case = _sample_case(hot='air', cold='water', q_w=50_000.0)
    cand = _design('Gyroid', 7.0, 0.6, s=0.042, Lx=0.182, height=0.042)

    def resolver(prepared):
        field, perf = _synthetic_3d_eval(
            monkeypatch,
            design_eligible=False, opt_passed=False, opt_reasons=['applicability'],
            low_re_corner_case='admitted', pair=('air', 'water'),
        )
        field._perf = perf
        return field

    _patch_3d_pipeline(monkeypatch, resolver)
    # Without allow_low_re_corners -> rejected -> no recommendation.
    strict_rep = verify_3d.verify_candidates_3d([cand], [case], allow_low_re_corners=False)
    assert strict_rep['recommendation_track'] == 'none'
    assert strict_rep['recommended'] is None

    # With allow_low_re_corners=True -> exploration ONLY, NEVER formal.
    exp_rep = verify_3d.verify_candidates_3d([cand], [case], allow_low_re_corners=True, max_low_re_heat_share=0.05)
    assert exp_rep['recommendation_track'] == 'exploration'
    assert exp_rep['recommended']['design_eligible'] is False
    assert exp_rep['recommended']['exceptions_used'] == ['low_re_corners']
    assert exp_rep['recommended']['low_re_heat_share_max']['B'] == pytest.approx(0.03)
    assert exp_rep['recommended']['physical_validation'] == 'not_established'


def test_negative_b_unapproved_high_re_reject_gets_no_recommendation(monkeypatch):
    case = _sample_case(hot='air', cold='water', q_w=50_000.0)
    cand = _design('Gyroid', 7.0, 0.6, s=0.042, Lx=0.182, height=0.042)

    def resolver(prepared):
        field, perf = _synthetic_3d_eval(
            monkeypatch,
            design_eligible=False, opt_passed=False, opt_reasons=['applicability'],
            low_re_corner_case='high_re_air', pair=('air', 'water'),
        )
        field._perf = perf
        return field

    _patch_3d_pipeline(monkeypatch, resolver)
    rep = verify_3d.verify_candidates_3d([cand], [case], allow_low_re_corners=True, max_low_re_heat_share=0.05)
    assert rep['recommendation_track'] == 'none'
    assert rep['recommended'] is None
    assert rep['candidates'][0]['coarse_summary']['constraints_passed'] is True
    assert rep['candidates'][0]['coarse_summary']['unapproved_rejects']


def test_negative_transfer_flag_blocks_formal_recommendation(monkeypatch):
    case = _sample_case(hot='air', cold='air', q_w=50_000.0)
    cand = _design('Gyroid', 7.0, 0.6)

    def resolver(prepared):
        field, perf = _synthetic_3d_eval(
            monkeypatch,
            design_eligible=True, opt_passed=True,
            df_application={'A': {'transfer_policy': 'shanghai_hx_7_0p6', 'campaign': 'shanghai', 'scope': 'hx'}},
            pair=('air', 'air'),
        )
        field._perf = perf
        return field

    _patch_3d_pipeline(monkeypatch, resolver)
    rep = verify_3d.verify_candidates_3d([cand], [case])
    assert rep['recommendation_track'] != 'formal'
    assert rep['recommendation_track'] == 'none'
    assert 'A:transfer_policy=shanghai_hx_7_0p6' in rep['candidates'][0]['coarse_summary']['transfer_flags']


@pytest.mark.parametrize('flip_mode', ['constraint', 'grid_diff', 'budget_stop', 'skip_fine'])
def test_fine_grid_flip_fallback_and_pending_states(monkeypatch, flip_mode):
    case = _sample_case(hot='air', cold='air', q_w=50_000.0)
    c1 = _design('Diamond', 7.0, 0.5, V=0.20, weight=40.0)
    c2 = _design('Gyroid', 7.0, 0.6, V=0.25, weight=50.0)

    def resolver(prepared):
        is_c1 = prepared.config.geometry.tpms == 'Diamond'
        is_fine = prepared.config.solver.Nx > 40
        q_hot = 85_000.0
        dp_hot = 12_000.0
        if is_c1 and is_fine:
            if flip_mode == 'constraint' or flip_mode == 'budget_stop':
                q_hot = 40_000.0  # drops below 50 kW on fine grid
            elif flip_mode == 'grid_diff':
                dp_hot = 12_400.0  # >3% shift on fine grid
        field, perf = _synthetic_3d_eval(monkeypatch, q_hot=q_hot, q_cold_uptake=q_hot, dp_hot=dp_hot, pair=('air', 'air'))
        field._perf = perf
        return field

    _patch_3d_pipeline(monkeypatch, resolver)
    if flip_mode == 'skip_fine':
        rep = verify_3d.verify_candidates_3d([c1, c2], [case], fine_check=False)
        assert rep['recommendation_track'] == 'pending_fine_check'
        assert rep['final_checked'] is False
        assert rep['recommended'] is None
        return
    if flip_mode == 'budget_stop':
        rep = verify_3d.verify_candidates_3d([c1, c2], [case], max_fine_checks=1)
        assert rep['recommendation_track'] == 'not_final_checked'
        assert rep['final_checked'] is False
        assert rep['recommended'] is None
        return
    rep = verify_3d.verify_candidates_3d([c1, c2], [case])
    assert rep['recommendation_track'] == 'formal'
    assert rep['recommended_config_id'] == 'Gyroid_l7_t0.6'
    assert rep['candidates'][0]['fine_check_status'] == 'flipped'
    assert rep['candidates'][1]['fine_check_status'] == 'passed_formal'


def test_fatal_errors_propagate_and_all_exceed_preserves_records(monkeypatch):
    case = _sample_case(hot='air', cold='air', q_w=50_000.0)
    cand = _design('Gyroid', 7.0, 0.6)

    # All exceed -> none with preserved values.
    def all_fail(prepared):
        field, perf = _synthetic_3d_eval(monkeypatch, q_hot=10_000.0, q_cold_uptake=10_000.0, pair=('air', 'air'))
        field._perf = perf
        return field

    _patch_3d_pipeline(monkeypatch, all_fail)
    rep = verify_3d.verify_candidates_3d([cand], [case])
    assert rep['recommendation_track'] == 'none'
    assert rep['recommendation_label_zh'] == '尚无通过终验候选'
    assert rep['candidates'][0]['coarse_conditions'][0]['metrics']['Q_hot_W'] == 10_000.0

    # OSError and CancelledError must propagate out of evaluate_3d_condition.
    monkeypatch.setattr(verify_3d, 'prepare_fixed_mass_flow_case', lambda *a, **kw: (_ for _ in ()).throw(OSError('disk full')))
    with pytest.raises(OSError, match='disk full'):
        verify_3d.verify_candidates_3d([cand], [case])

    with pytest.raises(CancelledError):
        verify_3d.verify_candidates_3d([cand], [case], control=RunControl(cancel_check=lambda: True))


def test_verification_record_schema_records_reader_and_excel_sheet(monkeypatch, tmp_path):
    case = _sample_case(hot='air', cold='water', q_w=50_000.0)
    cand = _design('Gyroid', 7.0, 0.6)

    def resolver(prepared):
        field, perf = _synthetic_3d_eval(monkeypatch, pair=('air', 'water'))
        field._perf = perf
        return field

    _patch_3d_pipeline(monkeypatch, resolver)
    ver = verify_3d.verify_candidates_3d([cand], [case])

    rec_path = tmp_path / 'quick_design.json'
    options = dict(
        mode='fixed', arrangement='cross', cell=dict(topology='Gyroid', L_cell_mm=7.0, t_wall_mm=0.6),
        nodes=None, refine=False, rho_s_kg_m3=7900.0, k_s_W_mK=16.0, prop_model='mean',
        height_m=0.5, max_span_m=2.0, max_length_m=2.0, jobs=1,
        verify_3d=dict(enabled=True, top_k=3, df_mode='cfd_smooth', port_template='full_open',
                       port_wall_refine='auto', fine_check=True, allow_low_re_corners=False,
                       max_low_re_heat_share=0.05),
    )
    record.write(
        rec_path, cases_file='cases.csv', cases=[case], options=options, designs=[cand],
        termination_reason='completed', elapsed_s=1.2, provenance=source_context(),
        verification_3d=ver,
    )
    saved = read_json(rec_path)
    Catalog().validate('quick_design.search', 'record', saved)
    view = read_record(rec_path)
    assert view['body']['verification_3d']['recommendation_track'] == 'formal'
    assert view['body']['verification_3d']['accuracy_statement']['water_side']['q_validation_status'] == 'not_established'

    xlsx_path = tmp_path / 'verified.xlsx'
    assert report.write_xlsx(xlsx_path, [cand], verification_3d=ver) == (1, 1, 1)
    wb = openpyxl.load_workbook(xlsx_path, read_only=True)
    try:
        assert wb.sheetnames == ['构型汇总', '算例明细', '3D 复核对照']
        rows = list(wb['3D 复核对照'].values)
        row = dict(zip(rows[0], rows[1]))
        assert row['总推荐轨道'] == 'formal'
        assert row['实物验证状态'] == 'not_established'
        assert '热侧A低Re热量占比_pct' in row and '冷侧B低Re热量占比_pct' in row
        assert '空气低Re热量占比_pct' not in row and '水侧低Re热量占比_pct' not in row
        assert '10组中9组可算，9/9在±10%内' in row['水侧Q精度说明']
        assert '尚未建立10%实物验收' in row['水侧Q精度说明']
        assert '绝不作为双侧精度' in row['空气侧精度说明']
        assert row['热侧A阻力来源'] == 'cfd-smooth-unit / core-smooth'
    finally:
        wb.close()


def test_cli_meter_bounds_record_and_verify_3d_route_values(tmp_path):
    from tm1.applications.design.cli import route_values
    src = tmp_path / 'in.xlsx'
    out = tmp_path / 'out.xlsx'
    rec = tmp_path / 'quick_design.json'
    values, _ = route_values([
        '--xlsx', str(src), '--out', str(out), '--record', str(rec),
        '--max-span-mm', '2000', '--max-length-mm', '1500',
        '--verify-3d', '--verify-top-k', '2', '--verify-df-mode', 'cfd_smooth',
        '--verify-ports', 'shanghai_staggered', '--verify-port-wall-refine', 'off',
        '--verify-allow-low-re-corners', '--verify-max-low-re-heat-share', '0.04',
    ])
    assert values['max_span_m'] == pytest.approx(2.0)
    assert values['max_length_m'] == pytest.approx(1.5)
    assert values['record_file'] == str(rec)
    assert values['verify_3d']['top_k'] == 2
    assert values['verify_3d']['port_template'] == 'shanghai_staggered'
    assert values['verify_3d']['port_wall_refine'] is False
    assert values['verify_3d']['allow_low_re_corners'] is True
    assert values['verify_3d']['max_low_re_heat_share'] == pytest.approx(0.04)

    with pytest.raises(SystemExit):
        route_values(['--xlsx', str(src), '--out', str(out), '--record', str(out)])
    with pytest.raises(SystemExit):
        route_values(['--xlsx', str(src), '--out', str(out), '--max-span-mm', '0'])


def test_cli_main_and_worker_search_publish_record_and_3d_verification(monkeypatch, tmp_path):
    from tm1.applications.cli import design as cli
    from tm1.applications.design import workflow

    src = tmp_path / 'cases.csv'
    src.write_text(
        'case,hot_fluid,T_in_h_K,P_in_h_kPa,mdot_h,cold_fluid,T_in_c_K,P_in_c_kPa,mdot_c,Q_kW,dPlim_h,dPlim_c\n'
        '1,air,422,192.362,1.0,air,322,101.325,0.6,50,0.10,0.10\n',
        encoding='utf-8',
    )
    cand = _design('Gyroid', 7.0, 0.6)

    def fake_run_design(cases, **kwargs):
        if kwargs.get('provenance') is not None:
            kwargs['provenance'].update(source_context())
        if kwargs.get('completed') is not None:
            kwargs['completed'].append(cand)
        return [cand], cand

    def resolver(prepared):
        field, perf = _synthetic_3d_eval(monkeypatch, pair=('air', 'air'))
        field._perf = perf
        return field

    monkeypatch.setattr(workflow, 'run_design', fake_run_design)
    _patch_3d_pipeline(monkeypatch, resolver)

    out_xlsx = tmp_path / 'out.xlsx'
    out_rec = tmp_path / 'quick_design.json'
    assert cli.main([
        '--xlsx', str(src), '--out', str(out_xlsx), '--record', str(out_rec),
        '--max-span-mm', '2000', '--max-length-mm', '2000',
        '--verify-3d', '--verify-top-k', '1', '--jobs', '1',
    ]) == 0
    saved = read_json(out_rec)
    Catalog().validate('quick_design.search', 'record', saved)
    assert saved['verification_3d']['recommendation_track'] == 'formal'
    wb = openpyxl.load_workbook(out_xlsx, read_only=True)
    try:
        assert wb.sheetnames == ['构型汇总', '算例明细', '3D 复核对照']
    finally:
        wb.close()

    # Worker form with output_dir + verify_3d.
    from contextlib import ExitStack
    from tm1.applications.worker.job_child import RouteContext
    worker_args = dict(
        cases_file=str(src), mode='auto', arrangement='cross', cell=None, nodes=None,
        refine=False, rho_s_kg_m3=7900.0, k_s_W_mK=16.0, prop_model='mean', height_m=None,
        max_span_m=2.0, max_length_m=2.0, jobs=1, output_dir=str(tmp_path / 'worker_out'),
        verify_3d=dict(enabled=True, top_k=1, df_mode='cfd_smooth', port_template='full_open',
                       fine_check=True, allow_low_re_corners=False, max_low_re_heat_share=0.05),
    )
    Catalog().validate('quick_design.search', 'args', worker_args)
    with ExitStack() as stack:
        ctx = RouteContext(RunControl(), None, None, stack)
        outcome = Catalog().handler('quick_design.search')(worker_args, ctx)
    assert outcome['state'] == 'completed'
    w_rec = read_json(outcome['outputs']['record'])
    Catalog().validate('quick_design.search', 'record', w_rec)
    assert w_rec['verification_3d']['recommendation_track'] == 'formal'


def test_dt_constraint_within_margin_single_drag_basis_and_three_grid_levels(monkeypatch, tmp_path):
    dt_case = _sample_case(hot='air', cold='air', q_w=None, dT=90.0)  # T_target = 422 - 90 = 332 K
    cand = _design('Gyroid', 7.0, 0.6)

    # T_out_hot = 335 K > 332 K -> fails thermal constraint.
    def fail_dt(prepared):
        field, perf = _synthetic_3d_eval(monkeypatch, t_out_hot=335.0, pair=('air', 'air'))
        field._perf = perf
        return field

    _patch_3d_pipeline(monkeypatch, fail_dt)
    rep = verify_3d.verify_candidates_3d([cand], [dt_case])
    assert rep['recommendation_track'] == 'none'
    assert rep['candidates'][0]['coarse_conditions'][0]['constraints']['thermal']['kind'] == 'outlet_temperature'
    assert rep['candidates'][0]['coarse_conditions'][0]['constraints']['thermal']['passed'] is False

    # Single drag basis: preparation rejection under experimental does not fall back to cfd_smooth.
    seen_modes = []

    def reject_exp(config, **kwargs):
        seen_modes.append(config.df_mode)
        raise ValueError('experimental calibration unavailable on meter-scale domain')

    monkeypatch.setattr(verify_3d, 'prepare_fixed_mass_flow_case', reject_exp)
    exp_rep = verify_3d.verify_candidates_3d([cand], [dt_case], df_mode='experimental')
    assert seen_modes == ['experimental']
    assert exp_rep['recommendation_track'] == 'none'
    assert exp_rep['candidates'][0]['coarse_conditions'][0]['failure_kind'] == 'preparation'

    # measure_three_grid_levels orders grids by cell count and compares against finest.
    def grid_resolver(prepared):
        nx = prepared.config.solver.Nx
        q = 84_000.0 if nx == 16 else 84_900.0 if nx == 32 else 85_000.0
        field, perf = _synthetic_3d_eval(monkeypatch, q_hot=q, q_cold_uptake=q, t_out_hot=328.0, pair=('air', 'air'))
        field._perf = perf
        return field

    _patch_3d_pipeline(monkeypatch, grid_resolver)
    with pytest.raises(ValueError, match='at least 3'):
        verify_3d.measure_three_grid_levels(cand, dt_case, [(16, 8, 8), (32, 16, 16)])
    study = verify_3d.measure_three_grid_levels(cand, dt_case, [(48, 24, 24), (16, 8, 8), (32, 16, 16)])
    assert [lvl['grid'] for lvl in study['levels']] == [[16, 8, 8], [32, 16, 16], [48, 24, 24]]
    assert study['levels'][0]['vs_finest']['within_tolerance'] is False
    assert study['levels'][1]['vs_finest']['within_tolerance'] is True
    assert study['levels'][2]['vs_finest']['max_rel_diff'] == 0.0

    # record.read rejects an invalid verification_3d format tag.
    bad_rec = tmp_path / 'bad.json'
    bad_rec.write_text('{"format": "quick_design_record_v1", "verification_3d": {"format": "wrong"}}', encoding='utf-8')
    with pytest.raises(ValueError, match='3D verification format'):
        record.read(bad_rec)


def test_r1_01_hard_5pct_cap_and_strict_exception_matching(tmp_path):
    from tm1.applications.design.cli import route_values

    src, out = tmp_path / 'in.xlsx', tmp_path / 'out.xlsx'
    with pytest.raises(SystemExit):
        route_values(['--xlsx', str(src), '--out', str(out), '--verify-3d', '--verify-max-low-re-heat-share', '0.20'])
    with pytest.raises(ValueError, match='5%'):
        verify_3d.verify_candidates_3d([_design()], [_sample_case()], allow_low_re_corners=True, max_low_re_heat_share=0.20)
    with pytest.raises(Exception):
        Catalog().validate('quick_design.search', 'args', dict(
            cases_file=str(src), mode='auto', arrangement='cross', refine=False,
            rho_s_kg_m3=7900.0, k_s_W_mK=16.0, prop_model='mean', workbook_file=str(out),
            verify_3d=dict(enabled=True, allow_low_re_corners=True, max_low_re_heat_share=0.20),
        ))

    # Direct detect_transfer_and_extrapolation_flags boundary checks:
    # 1) 6% heat share even if corner reports passed with max_heat_share=0.20 -> rejected.
    corner_6pct = {
        'passed': True, 'max_heat_share': 0.20, 'reasons': [],
        'sides': {'A': {'heat_share': 0.0}, 'B': {'heat_share': 0.06}},
        'outside_checks': [{
            'group': 'final', 'side': 'B', 'quantity': 'Re',
            'source': ['nu_raw', 'water', 'Gyroid'], 'status': 'outside_limit',
        }],
    }
    qual_low_re = {
        'design': {'status': 'rejected', 'eligible': False, 'reasons': ['applicability'],
                   'requirements': {'applicability': False, 'model_scope': True}},
        'optimization': {'status': 'failed', 'passed': False, 'reasons': ['applicability'], 'deferred': []},
        'model_scope': {'passed': True},
    }
    claims_low_re = {
        'extrapolated': True,
        'ranges': [{
            'group': 'final', 'side': 'B', 'source': ['nu_raw', 'water', 'Gyroid'],
            'status': 'outside_limit', 'extrapolated': True,
        }],
    }
    el_6pct = verify_3d.detect_transfer_and_extrapolation_flags(
        {}, qual_low_re, claims_low_re, {'passed': True, 'strict_passed': False, 'low_re_corners': corner_6pct},
    )
    assert el_6pct['formal_eligible'] is False
    assert el_6pct['exploration_eligible'] is False
    assert any('5pct_cap' in r for r in el_6pct['unapproved_rejects'])

    # 2) sCO2 deferred model_scope with optimization.passed=True -> never exploration_eligible.
    qual_sco2 = {
        'design': {'status': 'rejected', 'eligible': False, 'reasons': ['model_scope'],
                   'requirements': {'applicability': True, 'model_scope': False}},
        'optimization': {'status': 'passed', 'passed': True, 'reasons': [], 'deferred': ['model_scope']},
        'model_scope': {'passed': False},
    }
    el_sco2 = verify_3d.detect_transfer_and_extrapolation_flags(
        {}, qual_sco2, {'extrapolated': False, 'ranges': []}, {'passed': True, 'strict_passed': True},
    )
    assert el_sco2['formal_eligible'] is False
    assert el_sco2['exploration_eligible'] is False
    assert 'deferred_qualification:model_scope' in el_sco2['unapproved_rejects']

    # 3) Undetermined design status with optimization.passed=True -> never exploration_eligible.
    qual_unverified = {
        'design': {'status': 'unverified', 'eligible': None, 'reasons': [], 'requirements': {}},
        'optimization': {'status': 'passed', 'passed': True, 'reasons': [], 'deferred': []},
        'model_scope': {'passed': True},
    }
    el_unv = verify_3d.detect_transfer_and_extrapolation_flags(
        {}, qual_unverified, {'extrapolated': False, 'ranges': []}, {'passed': True, 'strict_passed': True},
    )
    assert el_unv['formal_eligible'] is False
    assert el_unv['exploration_eligible'] is False
    assert any('unverified_design_qualification' in r for r in el_unv['unapproved_rejects'])

    # 4) Standalone within_margin extrapolation -> never formal and never exploration.
    qual_margin = {
        'design': {'status': 'eligible', 'eligible': True, 'reasons': [],
                   'requirements': {'applicability': True, 'model_scope': True}},
        'optimization': {'status': 'passed', 'passed': True, 'reasons': [], 'deferred': []},
        'model_scope': {'passed': True},
    }
    claims_margin = {
        'extrapolated': True,
        'ranges': [{
            'group': 'final', 'side': 'A', 'source': ['nu_raw', 'air', 'Gyroid'],
            'status': 'within_margin', 'extrapolated': True,
        }],
    }
    el_margin = verify_3d.detect_transfer_and_extrapolation_flags(
        {}, qual_margin, claims_margin, {'passed': True, 'strict_passed': True},
    )
    assert el_margin['formal_eligible'] is False
    assert el_margin['exploration_eligible'] is False
    assert any('within_margin' in r for r in el_margin['unapproved_rejects'])


def test_r1_02_strict_refinement_1pct_gate_cell_budgets_and_three_distinct_grids(tmp_path):
    from tm1.physical_models.tpms_calc import geometry as tpms_geometry

    dh = float(tpms_geometry('Gyroid', 7.0, 0.6, 16.0)['D_h'])
    full_ports = (
        dict(dir=0, in_ctr=0.25, in_w=0.5, out_ctr=0.25, out_w=0.5),
        dict(dir=3, in_ctr=0.5, in_w=1.0, out_ctr=0.5, out_w=1.0),
    )
    # Same grid or non-strict axis refinement must fail.
    with pytest.raises(ValueError, match='strictly refine'):
        verify_3d.select_verification_grids(1.0, 0.5, 0.5, dh, full_ports, coarse_grid=(32, 16, 16), fine_grid=(32, 16, 16))
    with pytest.raises(ValueError, match='strictly refine'):
        verify_3d.select_verification_grids(1.0, 0.5, 0.5, dh, full_ports, coarse_grid=(32, 16, 16), fine_grid=(64, 16, 32))

    # Insufficient cell budgets must raise clear ValueError rather than silently exceeding budget.
    with pytest.raises(ValueError, match='Grid budget 24|coarse_max_cells=24'):
        verify_3d.select_verification_grids(1.0, 0.5, 0.5, dh, full_ports, coarse_max_cells=24)
    with pytest.raises(ValueError, match='fine_max_cells=8192'):
        verify_3d.select_verification_grids(
            1.0, 0.5, 0.5, dh, full_ports, coarse_grid=(32, 16, 16), fine_max_cells=8192,
        )

    # 1% fine gate can only be tightened, never loosened (> 0.01 rejected).
    with pytest.raises(ValueError, match='0.01'):
        verify_3d.verify_candidates_3d([_design()], [_sample_case()], fine_metric_tol=0.02)
    with pytest.raises(ValueError, match='0.01'):
        verify_3d.compare_coarse_fine_metrics([], [], rel_tol=0.02)
    with pytest.raises(Exception):
        Catalog().validate('quick_design.search', 'args', dict(
            cases_file=str(tmp_path / 'in.xlsx'), mode='auto', arrangement='cross', refine=False,
            rho_s_kg_m3=7900.0, k_s_W_mK=16.0, prop_model='mean', workbook_file=str(tmp_path / 'out.xlsx'),
            verify_3d=dict(enabled=True, fine_metric_tol=0.02),
        ))

    # measure_three_grid_levels rejects duplicate grids or equal-cell permutations.
    with pytest.raises(ValueError, match='3 distinct'):
        verify_3d.measure_three_grid_levels(_design(), _sample_case(), [(16, 8, 8), (16, 8, 8), (32, 16, 16)])
    with pytest.raises(ValueError, match='3 distinct'):
        verify_3d.measure_three_grid_levels(_design(), _sample_case(), [(20, 10, 10), (10, 20, 10), (10, 10, 20)])


def test_r1_03_fine_grid_eligibility_flips_both_directions_remove_candidate(monkeypatch):
    case = _sample_case(hot='air', cold='water', q_w=50_000.0)
    c1 = _design('Diamond', 7.0, 0.5, V=0.20, weight=40.0)
    c2 = _design('Gyroid', 7.0, 0.6, V=0.25, weight=50.0)

    # Direction 1: coarse formal -> fine exploration removes c1 (never returns exploration when c2 unchecked).
    def formal_to_exp(prepared):
        is_c1 = prepared.config.geometry.tpms == 'Diamond'
        is_fine = prepared.config.solver.Nx > 40
        if is_c1 and is_fine:
            field, perf = _synthetic_3d_eval(
                monkeypatch, design_eligible=False, opt_passed=False, opt_reasons=['applicability'],
                low_re_corner_case='admitted', pair=('air', 'water'),
            )
        else:
            field, perf = _synthetic_3d_eval(monkeypatch, pair=('air', 'water'))
        field._perf = perf
        return field

    _patch_3d_pipeline(monkeypatch, formal_to_exp)
    rep_budget1 = verify_3d.verify_candidates_3d(
        [c1, c2], [case], allow_low_re_corners=True, max_low_re_heat_share=0.05, max_fine_checks=1,
    )
    assert rep_budget1['recommendation_track'] == 'not_final_checked'
    assert rep_budget1['final_checked'] is False
    assert rep_budget1['recommended'] is None
    assert rep_budget1['candidates'][0]['fine_check_status'] == 'flipped'
    assert rep_budget1['candidates'][0]['track'] == 'none'
    assert rep_budget1['candidates'][1]['fine_check_status'] == 'not_checked_budget'

    rep_unbounded = verify_3d.verify_candidates_3d(
        [c1, c2], [case], allow_low_re_corners=True, max_low_re_heat_share=0.05,
    )
    assert rep_unbounded['recommendation_track'] == 'formal'
    assert rep_unbounded['recommended_config_id'] == 'Gyroid_l7_t0.6'
    assert rep_unbounded['candidates'][0]['fine_check_status'] == 'flipped'
    assert rep_unbounded['candidates'][1]['fine_check_status'] == 'passed_formal'

    # Direction 2: coarse exploration -> fine formal also counts as an eligibility flip and removes c1.
    def exp_to_formal(prepared):
        is_fine = prepared.config.solver.Nx > 40
        if not is_fine:
            field, perf = _synthetic_3d_eval(
                monkeypatch, design_eligible=False, opt_passed=False, opt_reasons=['applicability'],
                low_re_corner_case='admitted', pair=('air', 'water'),
            )
        else:
            field, perf = _synthetic_3d_eval(monkeypatch, pair=('air', 'water'))
        field._perf = perf
        return field

    _patch_3d_pipeline(monkeypatch, exp_to_formal)
    rep_rev = verify_3d.verify_candidates_3d(
        [c1], [case], allow_low_re_corners=True, max_low_re_heat_share=0.05,
    )
    assert rep_rev['recommendation_track'] == 'none'
    assert rep_rev['recommended'] is None
    assert rep_rev['candidates'][0]['fine_check_status'] == 'flipped'
    assert any('exploration->formal' in r for r in rep_rev['candidates'][0]['fine_flip_reasons'])


def test_r1_04_duplicate_condition_ids_rejected_before_verification(tmp_path):
    from contextlib import ExitStack
    from tm1.applications.worker.job_child import RouteContext

    dup_cases = [_sample_case(case_id=1), _sample_case(case_id=1)]
    with pytest.raises(ValueError, match='duplicate condition IDs'):
        verify_3d.verify_candidates_3d([_design()], dup_cases)
    with pytest.raises(ValueError, match='duplicate condition IDs'):
        verify_3d.compare_coarse_fine_metrics([{'case': 1}, {'case': 1}], [{'case': 1}])

    src = tmp_path / 'dup.csv'
    src.write_text(
        'case,hot_fluid,T_in_h_K,P_in_h_kPa,mdot_h,cold_fluid,T_in_c_K,P_in_c_kPa,mdot_c,Q_kW,dPlim_h,dPlim_c\n'
        '1,air,422,192.362,1.0,air,322,101.325,0.6,50,0.10,0.10\n'
        '1,air,430,192.362,1.0,air,322,101.325,0.6,50,0.10,0.10\n',
        encoding='utf-8',
    )
    worker_args = dict(
        cases_file=str(src), mode='fixed', arrangement='cross',
        cell=dict(topology='Gyroid', L_cell_mm=7.0, t_wall_mm=0.6), nodes=None,
        refine=False, rho_s_kg_m3=7900.0, k_s_W_mK=16.0, prop_model='mean', height_m=None,
        jobs=1, output_dir=str(tmp_path / 'worker_dup'),
        verify_3d=dict(enabled=True, top_k=1, df_mode='cfd_smooth', port_template='full_open'),
    )
    with ExitStack() as stack:
        ctx = RouteContext(RunControl(), None, None, stack)
        outcome = Catalog().handler('quick_design.search')(worker_args, ctx)
    assert outcome['state'] == 'failed'
    assert 'duplicate condition IDs' in outcome['error']['message']


def test_r1_05_real_drag_sources_mixed_basis_and_experimental_partial_ports(monkeypatch):
    case = _sample_case(hot='air', cold='air', q_w=50_000.0)
    c1 = _design('Gyroid', 7.0, 0.5, s=0.042, Lx=0.182, height=0.042, V=0.00032)
    c2 = _design('Gyroid', 7.0, 0.6, s=0.042, Lx=0.182, height=0.042, V=0.00033)

    # PR 3 (Decision 1a-A): custom partial_template ports are accepted in experimental mode with port_transfer.
    partial_tpl = {'kind': 'partial_template', 'side_B': {'in_ctr_frac': 0.55, 'in_w_frac': 0.6, 'out_ctr_frac': 0.65, 'out_w_frac': 0.6}}
    cfg_partial = verify_3d.build_3d_config(c2, case, grid=(16, 8, 8), port_template=partial_tpl, df_mode='experimental')
    assert cfg_partial.df_mode == 'experimental'
    assert cfg_partial.bc_B.in_w == pytest.approx(0.6 * c2.Lx)

    # Mixed actual per-side drag sources (core-calibrated vs HX-effective) under same df_mode='experimental' -> rejected.
    def mixed_sources(prepared):
        is_t05 = math.isclose(prepared.config.geometry.t_wall_mm, 0.5)
        src = (
            {'campaign': 'air-specimen-friction', 'scope': 'core-calibrated', 'scale_F': 2.0465}
            if is_t05
            else {'campaign': 'shanghai-air-straight-3d-20260401-v3', 'scope': 'HX-effective', 'scale_F': 2.8497}
        )
        field, perf = _synthetic_3d_eval(monkeypatch, pair=('air', 'air'))
        field.metadata['df_metadata'] = {'mode': 'experimental', 'A': dict(src), 'B': dict(src)}
        field._perf = perf
        return field

    _patch_3d_pipeline(monkeypatch, mixed_sources)
    rep = verify_3d.verify_candidates_3d([c1, c2], [case], top_k=2, df_mode='experimental', port_template='full_open')
    assert rep['drag_basis_consistent'] is False
    assert rep['recommendation_track'] == 'none'
    assert rep['recommended'] is None
    assert len(rep['study_drag_sources']) == 2
    assert all(any('mixed_drag_source_in_study' in r for r in c['coarse_summary']['unapproved_rejects']) for c in rep['candidates'])


def test_r1_06_r1_07_r1_08_partial_metrics_excel_reasons_side_labels_and_record_name(monkeypatch, tmp_path):
    from tm1.applications.design.cli import route_values

    # R1-08: non-standard --record filename rejected before compute.
    src, out = tmp_path / 'in.xlsx', tmp_path / 'out.xlsx'
    with pytest.raises(SystemExit):
        route_values(['--xlsx', str(src), '--out', str(out), '--record', str(tmp_path / 'run-42.json')])

    # R1-06: missing one metric (T_out_B) preserves result_id and all remaining available metrics.
    case_rev = _sample_case(hot='water', cold='air', q_w=50_000.0)
    cand = _design('Gyroid', 7.0, 0.6)

    def missing_tout_b(prepared):
        field, perf = _synthetic_3d_eval(monkeypatch, pair=('water', 'air'), missing_metrics=('T_out_B',))
        field._perf = perf
        return field

    _patch_3d_pipeline(monkeypatch, missing_tout_b)
    row_miss = verify_3d.evaluate_3d_condition(cand, case_rev, grid=(16, 8, 8))
    assert row_miss['status'] == 'failed'
    assert row_miss['failure_kind'] == 'missing_metrics'
    assert row_miss['result_id'] == 'res-synth'
    assert row_miss['metrics']['Q_hot_W'] == 85_000.0
    assert row_miss['metrics']['T_out_cold_K'] is None
    assert 'T_out_B' in row_miss['missing_metrics']

    # R1-06 & R1-07: Excel carries failure/violation reasons and physical A/B side labels for water-hot / air-cold.
    ver_miss = verify_3d.verify_candidates_3d([cand], [case_rev], top_k=1)
    xlsx_rows = report.verification_3d_rows(ver_miss)
    assert len(xlsx_rows) == 1
    r0 = xlsx_rows[0]
    assert r0['热流体'] == 'water' and r0['冷流体'] == 'air'
    assert 'T_out_B' in r0['缺失指标原因']
    assert 'missing_metric:T_out_B' in r0['粗网失败或拒因']
    assert '热侧A低Re热量占比_pct' in r0 and '冷侧B低Re热量占比_pct' in r0
    assert '空气低Re热量占比_pct' not in r0


def test_r1_09_fine_grid_high_re_reject_with_positive_margins_gets_none(monkeypatch):
    case = _sample_case(hot='air', cold='water', q_w=50_000.0)
    cand = _design('Gyroid', 7.0, 0.6, s=0.042, Lx=0.182, height=0.042)

    # Coarse passes exploration, fine grid has positive constraint margins but unapproved high-Re air -> none.
    def fine_high_re(prepared):
        is_fine = prepared.config.solver.Nx > 40
        field, perf = _synthetic_3d_eval(
            monkeypatch,
            q_hot=85_000.0, q_cold_uptake=85_000.0,
            design_eligible=False, opt_passed=False, opt_reasons=['applicability'],
            low_re_corner_case='high_re_air' if is_fine else 'admitted',
            pair=('air', 'water'),
        )
        field._perf = perf
        return field

    _patch_3d_pipeline(monkeypatch, fine_high_re)
    rep = verify_3d.verify_candidates_3d([cand], [case], allow_low_re_corners=True, max_low_re_heat_share=0.05)
    assert rep['recommendation_track'] == 'none'
    assert rep['recommended'] is None
    assert rep['candidates'][0]['fine_summary']['constraints_passed'] is True
    assert rep['candidates'][0]['fine_summary']['unapproved_rejects']
    assert rep['candidates'][0]['fine_check_status'] == 'flipped'


def test_r2_01_failed_row_and_solve_failure_keep_drag_sources_and_block_mixed_study(monkeypatch):
    # Paired regression using real native prepare_fixed_mass_flow_case on 182x42x42 mm counter air/air:
    # Diamond still uses the specimen at t=0.5 mm and the HX at t=0.6 mm.
    case = DesignCase(
        case=1, hot_fluid='air', T_in_h=370.0, P_in_h=120_000.0, mdot_h=0.012,
        cold_fluid='air', T_in_c=300.0, P_in_c=120_000.0, mdot_c=0.012,
        Q=500.0, dPlim_h=0.20, dPlim_c=0.20,
    )
    c_thin = _design('Diamond', 7.0, 0.5, s=0.042, Lx=0.182, height=0.042, V=0.00032, arrangement='counter')
    c_thick = _design('Diamond', 7.0, 0.6, s=0.042, Lx=0.182, height=0.042, V=0.00033, arrangement='counter')

    def run_paired(thin_mode: str):
        def fake_run(prepared, control=None):
            is_thin = math.isclose(prepared.config_snapshot['geometry']['t_wall_mm'], 0.5)
            if is_thin and thin_mode == 'solve_fail':
                raise RuntimeError('solver diverged on thin candidate')
            missing = ('T_out_B',) if (is_thin and thin_mode == 'missing_tout_b') else ()
            field, perf = _synthetic_3d_eval(
                monkeypatch,
                q_hot=100.0 if is_thin else 1_200.0,
                q_cold_uptake=100.0 if is_thin else 1_200.0,
                dp_hot=10_000.0,
                dp_cold=48_000.0 if is_thin else 10_000.0,
                pair=('air', 'air'),
                df_application=dict(prepared.parameters.get('df_application') or {}),
                missing_metrics=missing,
            )
            df_app = prepared.parameters.get('df_application') or {}
            field.metadata['df_metadata'] = {
                'mode': 'experimental',
                'A': dict(df_app.get('A') or {}),
                'B': dict(df_app.get('B') or {}),
            }
            field._perf = perf
            return field

        monkeypatch.setattr(verify_3d, 'run_case', fake_run)
        monkeypatch.setattr(verify_3d, 'evaluate', lambda f: f._perf)
        return verify_3d.verify_candidates_3d(
            [c_thin, c_thick], [case], top_k=2,
            df_mode='experimental', port_template='full_open', port_wall_refine=False,
            coarse_grid=(14, 8, 4), fine_grid=(28, 16, 8),
        )

    rep_complete = run_paired('complete')
    rep_missing = run_paired('missing_tout_b')
    rep_solve_fail = run_paired('solve_fail')

    for rep in (rep_complete, rep_missing, rep_solve_fail):
        assert rep['drag_basis_consistent'] is False
        assert rep['recommendation_track'] == 'none'
        assert rep['recommended'] is None
        assert len(rep['study_drag_sources']) == 2
        sigs = {item['signature'] for item in rep['study_drag_sources']}
        assert any('air-specimen-friction' in s and 'core-calibrated' in s for s in sigs)
        assert any('HX-effective' in s for s in sigs)


def test_r2_02_real_co2_per_side_correction_overrides_generic_smooth_label(monkeypatch):
    case = DesignCase(
        case=1, hot_fluid='air', T_in_h=422.0, P_in_h=192_362.0, mdot_h=1.0,
        cold_fluid='co2', T_in_c=350.0, P_in_c=8_000_000.0, mdot_c=1.0,
        Q=50_000.0, dPlim_h=0.10, dPlim_c=0.10,
    )
    meter = _design('Gyroid', 7.0, 0.6, s=0.5, Lx=1.0, height=0.5, arrangement='cross')
    cfg = verify_3d.build_3d_config(meter, case, grid=(16, 8, 8), port_template='full_open', df_mode='cfd_smooth')
    prepared = prepare_fixed_mass_flow_case(
        cfg, mass_flow_A_kg_s=case.mdot_h, mass_flow_B_kg_s=case.mdot_c, case_id='co2-r2-02',
    )
    df_app = prepared.parameters.get('df_application') or {}
    assert df_app['B']['scope'] == 'CO2-user-fixed'
    assert df_app['B']['scale_K'] == pytest.approx(0.4)
    assert df_app['B']['scale_F'] == pytest.approx(2.5)

    # Even when df_metadata carries generic smooth labels (as full_3d.py does in cfd_smooth),
    # real per-side CO2 correction from df_application must take priority.
    field_meta = {
        'parameters': {'df_mode': 'cfd_smooth', 'df_application': df_app},
        'df_metadata': {
            'mode': 'cfd_smooth',
            'A': {'scale_K': 1.0, 'scale_F': 1.0, 'campaign': 'water-sco2-cfd-fixed-v2', 'scope': 'CFD-smooth-wall'},
            'B': {'scale_K': 1.0, 'scale_F': 1.0, 'campaign': 'water-sco2-cfd-fixed-v2', 'scope': 'CFD-smooth-wall'},
        },
    }
    qual = {
        'design': {'status': 'eligible', 'eligible': True, 'reasons': [], 'requirements': {}},
        'optimization': {'status': 'passed', 'passed': True, 'reasons': [], 'deferred': []},
        'model_scope': {'passed': True},
    }
    el = verify_3d.detect_transfer_and_extrapolation_flags(
        field_meta, qual, {'extrapolated': False, 'ranges': []}, {'passed': True, 'strict_passed': True},
    )
    assert el['drag_sources']['A']['scope'] == 'CFD-smooth-wall'
    assert el['drag_sources']['A']['scale_F'] == pytest.approx(1.0)
    assert el['drag_sources']['B']['scope'] == 'CO2-user-fixed'
    assert el['drag_sources']['B']['campaign'] == 'co2-fixed-factors-20261009-v1'
    assert el['drag_sources']['B']['scale_K'] == pytest.approx(0.4)
    assert el['drag_sources']['B']['scale_F'] == pytest.approx(2.5)


def test_r2_03_deferred_fine_grid_selection_fine_check_off_and_per_candidate_budget(monkeypatch):
    case = _sample_case(hot='air', cold='air', q_w=50_000.0)
    meter = _design('Gyroid', 7.0, 0.6, s=0.5, Lx=1.0, height=0.5)

    def ok_resolver(prepared):
        field, perf = _synthetic_3d_eval(monkeypatch, pair=('air', 'air'))
        field._perf = perf
        return field

    _patch_3d_pipeline(monkeypatch, ok_resolver)
    # 1) coarse_grid=(64,32,32) with fine_check=False finishes coarse stage without failing default fine budget.
    rep_off = verify_3d.verify_candidates_3d([meter], [case], coarse_grid=(64, 32, 32), fine_check=False)
    assert rep_off['recommendation_track'] == 'pending_fine_check'
    assert rep_off['final_checked'] is False
    assert rep_off['candidates'][0]['grid_plan']['coarse_grid'] == [64, 32, 32]
    assert rep_off['candidates'][0]['grid_plan']['fine_grid'] is None

    # 2) Non-shortlisted #1/#2 needing >9000 fine cells do not abort coarse stage; shortlisted #3 fits 9000.
    c1 = _design('Diamond', 7.0, 0.4, s=0.781, Lx=0.510, height=0.781, V=0.311)
    c2 = _design('Diamond', 8.0, 0.6, s=0.775, Lx=0.519, height=0.775, V=0.312)
    c3 = _design('Diamond', 8.0, 0.5, s=0.761, Lx=0.543, height=0.761, V=0.314)

    def p6_like(prepared):
        is_c3 = math.isclose(prepared.config.geometry.t_wall_mm, 0.5)
        field, perf = _synthetic_3d_eval(
            monkeypatch,
            dp_cold=5_000.0 if is_c3 else 20_000.0,  # c1/c2 fail dP_cold > 0.10
            pair=('air', 'air'),
        )
        field._perf = perf
        return field

    _patch_3d_pipeline(monkeypatch, p6_like)
    rep_9k = verify_3d.verify_candidates_3d([c1, c2, c3], [case], top_k=3, fine_max_cells=9000, fine_check=True)
    assert rep_9k['recommendation_track'] == 'formal'
    assert rep_9k['recommended_config_id'] == 'Diamond_l8_t0.5'
    assert rep_9k['candidates'][0]['grid_plan']['fine_cells'] <= 9000

    # 3) When shortlisted candidate cannot fit fine_max_cells, keep coarse results + exact reason -> not_final_checked.
    _patch_3d_pipeline(monkeypatch, ok_resolver)
    rep_unavail = verify_3d.verify_candidates_3d(
        [meter], [case], coarse_grid=(32, 16, 16), fine_max_cells=1000, fine_check=True,
    )
    assert rep_unavail['recommendation_track'] == 'not_final_checked'
    assert rep_unavail['final_checked'] is False
    assert rep_unavail['candidates'][0]['coarse_conditions'][0]['status'] == 'completed'
    assert rep_unavail['candidates'][0]['fine_check_status'] == 'fine_grid_unavailable'
    assert any('fine_max_cells=1000' in r for r in rep_unavail['candidates'][0]['fine_flip_reasons'])


def test_r2_04_missing_metric_still_evaluates_available_constraints(monkeypatch):
    case = DesignCase(
        case=1, hot_fluid='air', T_in_h=370.0, P_in_h=120_000.0, mdot_h=0.012,
        cold_fluid='air', T_in_c=300.0, P_in_c=120_000.0, mdot_c=0.012,
        Q=10_000.0, dPlim_h=0.20, dPlim_c=0.20,
    )
    cand = _design('Gyroid', 7.0, 0.5, s=0.042, Lx=0.182, height=0.042)

    def missing_with_violations(prepared):
        field, perf = _synthetic_3d_eval(
            monkeypatch,
            q_hot=100.0, q_cold_uptake=100.0,
            dp_hot=10_000.0, dp_cold=48_000.0,  # dP_cold_frac = 0.40 > 0.20
            pair=('air', 'air'), missing_metrics=('T_out_B',),
        )
        field._perf = perf
        return field

    _patch_3d_pipeline(monkeypatch, missing_with_violations)
    ver = verify_3d.verify_candidates_3d([cand], [case], top_k=1)
    cond = ver['candidates'][0]['coarse_conditions'][0]
    assert cond['status'] == 'failed'
    assert cond['failure_kind'] == 'missing_metrics'
    assert cond['result_id'] == 'res-synth'
    assert cond['constraints']['passed'] is False
    viols = cond['constraints']['violations']
    assert any('Q_hot=100.00W < target=10000.00W' in v for v in viols)
    assert any('dP_cold_frac=0.40000 > limit=0.20000' in v for v in viols)
    assert any('missing_metric:T_out_B' in v for v in viols)

    xlsx_rows = report.verification_3d_rows(ver)
    reason_col = xlsx_rows[0]['粗网失败或拒因']
    assert 'Q_hot=100.00W < target=10000.00W' in reason_col
    assert 'dP_cold_frac=0.40000 > limit=0.20000' in reason_col
    assert 'missing_metric:T_out_B' in reason_col


def test_r2_low_exact_hard_caps_and_three_level_axis_refinement():
    cand = _design()
    case = _sample_case()
    # Exact hard caps: no 1e-15 slack above 0.05 or 0.01.
    with pytest.raises(ValueError, match='5%'):
        verify_3d.verify_candidates_3d(
            [cand], [case], allow_low_re_corners=True, max_low_re_heat_share=0.05000000000000001,
        )
    with pytest.raises(ValueError, match='0.01'):
        verify_3d.verify_candidates_3d([cand], [case], fine_metric_tol=0.0100000000000005)
    with pytest.raises(ValueError, match='0.01'):
        verify_3d.compare_coarse_fine_metrics([], [], rel_tol=0.0100000000000005)

    # Three-level helper rejects grids where the finest reference coarsens any axis.
    with pytest.raises(ValueError, match='not a refinement on every axis'):
        verify_3d.measure_three_grid_levels(
            cand, case, [(8, 10, 12), (16, 11, 6), (32, 12, 4)],
        )


def test_r3_01_upfront_fine_param_validation_and_per_candidate_explicit_fine_grid(monkeypatch):
    case = _sample_case(hot='air', cold='air', q_w=50_000.0)
    c1 = _design('Diamond', 7.0, 0.4, s=0.781, Lx=0.510, height=0.781, V=0.311)
    c2 = _design('Diamond', 8.0, 0.6, s=0.775, Lx=0.519, height=0.775, V=0.312)
    c3 = _design('Diamond', 8.0, 0.5, s=0.761, Lx=0.543, height=0.761, V=0.314)

    calls = {'count': 0}

    def counting_resolver(prepared):
        calls['count'] += 1
        field, perf = _synthetic_3d_eval(monkeypatch, pair=('air', 'air'))
        field._perf = perf
        return field

    _patch_3d_pipeline(monkeypatch, counting_resolver)

    # Global invalid fine parameters and global contradictions must raise BEFORE any coarse run.
    for bad_kwargs in (
        dict(fine_max_cells=-1),
        dict(fine_max_cells=10),
        dict(fine_grid=(1, 16, 16)),
        dict(fine_grid=(64, 32, 32), fine_max_cells=1000),
        dict(coarse_grid=(32, 16, 16), fine_grid=(32, 16, 16)),
    ):
        with pytest.raises(ValueError):
            verify_3d.verify_candidates_3d([c1], [case], fine_check=True, **bad_kwargs)
    assert calls['count'] == 0

    # Valid explicit fine_grid=(40, 25, 12) incompatible with auto-coarse c1 (44x22x8) and c2 (42x20x9),
    # compatible with c3 (33x24x9): preserves all 3 coarse records and completes c3 on fine grid.
    rep = verify_3d.verify_candidates_3d([c1, c2, c3], [case], top_k=3, fine_grid=(40, 25, 12), fine_check=True)
    assert rep['recommendation_track'] == 'formal'
    assert rep['recommended_config_id'] == 'Diamond_l8_t0.5'
    by_id = {c['config_id']: c for c in rep['candidates']}
    assert by_id['Diamond_l7_t0.4']['coarse_conditions'][0]['status'] == 'completed'
    assert by_id['Diamond_l7_t0.4']['fine_check_status'] == 'fine_grid_unavailable'
    assert by_id['Diamond_l8_t0.6']['coarse_conditions'][0]['status'] == 'completed'
    assert by_id['Diamond_l8_t0.6']['fine_check_status'] == 'fine_grid_unavailable'
    assert by_id['Diamond_l8_t0.5']['fine_check_status'] == 'passed_formal'
    assert by_id['Diamond_l8_t0.5']['grid_plan']['fine_grid'] == [40, 25, 12]

    # Valid explicit fine_grid incompatible with ALL shortlisted candidates -> preserves coarse, not_final_checked.
    rep_none_fit = verify_3d.verify_candidates_3d([c1], [case], top_k=1, fine_grid=(20, 12, 6), fine_check=True)
    assert rep_none_fit['recommendation_track'] == 'not_final_checked'
    assert rep_none_fit['final_checked'] is False
    assert rep_none_fit['candidates'][0]['coarse_conditions'][0]['status'] == 'completed'
    assert rep_none_fit['candidates'][0]['fine_check_status'] == 'fine_grid_unavailable'


def test_r3_02_shared_per_side_drag_check_ignores_unknown_side_after_solve_failure(monkeypatch):
    # Two conditions on one candidate (co2 hot / water cold, cfd_smooth) with real native prepare:
    # condition 1 completes (A=CO2-user-fixed, B=CFD-smooth-wall); condition 2 fails in solve
    # (retains prepared A=CO2-user-fixed, B unknown). Neither candidate nor study may report mixed drag.
    c1 = DesignCase(
        case=1, hot_fluid='co2', T_in_h=420.0, P_in_h=8_000_000.0, mdot_h=1.0,
        cold_fluid='water', T_in_c=310.0, P_in_c=200_000.0, mdot_c=1.0,
        Q=20_000.0, dPlim_h=0.20, dPlim_c=0.20,
    )
    c2 = DesignCase(
        case=2, hot_fluid='co2', T_in_h=430.0, P_in_h=8_000_000.0, mdot_h=1.0,
        cold_fluid='water', T_in_c=310.0, P_in_c=200_000.0, mdot_c=1.0,
        Q=20_000.0, dPlim_h=0.20, dPlim_c=0.20,
    )
    cand = _design('Gyroid', 7.0, 0.6, s=0.5, Lx=1.0, height=0.5, arrangement='cross')

    def run_co2_pair(prepared, control=None):
        t_in_a = float(prepared.config_snapshot['fluid_A']['T_in_K'])
        if math.isclose(t_in_a, 430.0):
            raise RuntimeError('controlled solve failure on condition 2')
        df_app = dict(prepared.parameters.get('df_application') or {})
        field, perf = _synthetic_3d_eval(monkeypatch, pair=('co2', 'water'), df_application=df_app)
        field.metadata['df_metadata'] = {
            'mode': 'cfd_smooth',
            'A': {'scale_K': 1.0, 'scale_F': 1.0, 'campaign': 'water-sco2-cfd-fixed-v2', 'scope': 'CFD-smooth-wall'},
            'B': {'scale_K': 1.0, 'scale_F': 1.0, 'campaign': 'water-sco2-cfd-fixed-v2', 'scope': 'CFD-smooth-wall'},
        }
        field._perf = perf
        return field

    monkeypatch.setattr(verify_3d, 'run_case', run_co2_pair)
    monkeypatch.setattr(verify_3d, 'evaluate', lambda f: f._perf)
    rep = verify_3d.verify_candidates_3d([cand], [c1, c2], top_k=1, df_mode='cfd_smooth', coarse_grid=(14, 8, 4))
    assert rep['drag_basis_consistent'] is True
    assert len(rep['study_drag_sources']) == 1
    assert rep['study_drag_sources'][0]['A']['scope'] == 'CO2-user-fixed'
    assert rep['study_drag_sources'][0]['B']['scope'] == 'CFD-smooth-wall'
    cs = rep['candidates'][0]['coarse_summary']
    assert not any('mixed_drag_source' in r for r in cs['unapproved_rejects'])
    assert 'solve_failed' in cs['unapproved_rejects']

    # Conversely, two known and different sources on the SAME side A still flag a mix even if B is unknown.
    row_a = {
        'status': 'completed',
        'constraints': {'passed': True, 'worst_margin_norm': 0.1},
        'eligibility': {
            'design_eligible': True, 'formal_eligible': True, 'exploration_eligible': False,
            'research_admitted': True, 'exceptions_used': [], 'transfer_flags': [],
            'transfer_sources': [], 'extrapolation_flags': [], 'unapproved_rejects': [],
            'low_re_heat_share': {'A': None, 'B': None},
            'drag_sources': {
                'A': {'mode': 'experimental', 'campaign': 'camp-1', 'scope': 'core-calibrated'},
                'B': {'mode': 'cfd_smooth', 'campaign': 'water-sco2-cfd-fixed-v2', 'scope': 'CFD-smooth-wall'},
            },
        },
        'timings_s': {'input_ready_s': 1.0},
    }
    row_b = {
        'status': 'failed',
        'constraints': {'passed': False, 'worst_margin_norm': None},
        'eligibility': {
            'design_eligible': False, 'formal_eligible': False, 'exploration_eligible': False,
            'research_admitted': False, 'exceptions_used': [], 'transfer_flags': [],
            'transfer_sources': [], 'extrapolation_flags': [], 'unapproved_rejects': ['solve_failed'],
            'low_re_heat_share': {'A': None, 'B': None},
            'drag_sources': {
                'A': {'mode': 'experimental', 'campaign': 'camp-2', 'scope': 'HX-effective'},
                'B': {'mode': 'cfd_smooth'},
            },
        },
        'timings_s': {'input_ready_s': 1.0},
    }
    summary_mix = verify_3d.summarize_stage_conditions([row_a, row_b])
    assert any('mixed_drag_source_within_candidate' in r for r in summary_mix['unapproved_rejects'])


def test_followup_item1_quick_design_dp_2pct_and_validation():
    """Item 1: Quick Design shares the 2% dP ceiling and validates fine_dp_metric_tol upfront."""
    cand = _design()
    case = _sample_case()
    assert verify_3d.FINE_DP_METRIC_TOL == 0.02
    for bad in (0.0200000000000005, 0.03, 0.0, -0.01, True):
        with pytest.raises(ValueError, match='fine_dp_metric_tol'):
            verify_3d.verify_candidates_3d([cand], [case], fine_dp_metric_tol=bad)
    coarse = [{'case': 1, 'status': 'completed', 'metrics': {
        'Q_hot_W': 1000.0, 'dP_hot_Pa': 5075.0, 'dP_cold_Pa': 2030.0, 'T_out_hot_K': 330.0, 'T_out_cold_K': 380.0,
    }}]
    fine = [{'case': 1, 'status': 'completed', 'metrics': {
        'Q_hot_W': 1000.0, 'dP_hot_Pa': 5000.0, 'dP_cold_Pa': 2000.0, 'T_out_hot_K': 330.0, 'T_out_cold_K': 380.0,
    }}]
    res_ok = verify_3d.compare_coarse_fine_metrics(coarse, fine)
    assert res_ok['within_tolerance'] is True
    assert res_ok['dp_tolerance_rel'] == 0.02
    coarse_q_bad = [{'case': 1, 'status': 'completed', 'metrics': {
        'Q_hot_W': 1011.0, 'dP_hot_Pa': 5075.0, 'dP_cold_Pa': 2030.0, 'T_out_hot_K': 330.0, 'T_out_cold_K': 380.0,
    }}]
    res_bad = verify_3d.compare_coarse_fine_metrics(coarse_q_bad, fine)
    assert res_bad['within_tolerance'] is False
    assert res_bad['limiting_metric'] == 'Q_hot_W'
