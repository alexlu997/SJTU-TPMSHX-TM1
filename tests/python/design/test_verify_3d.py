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
):
    """Build deterministic synthetic 3D field + performance outputs for verify_3d tests."""
    shape = (3, 1, 1)
    grid = dict(dimension=3, dx=np.array([1.0, 2.0, 3.0]), dy=np.ones(1), dz=np.ones(1))
    diameter, area, length = 1.0, 1.0, 1.0
    params = dict(
        tpms_type='Gyroid', fluid_type_A=pair[0], fluid_type_B=pair[1],
        continuous_field=False,
        thermal_geometry=dict(uniform=dict(D_h=diameter, A_0=area)),
        prepared=dict(properties={s: dict(rho=1.0, mu=1.0, k=1.0, cp=1.0) for s in 'AB'}),
        u_A=10.0, u_B=0.15,
        df_application=df_application or {},
    )
    fields = {'Ts': np.zeros(shape)}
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
            nu = (
                1.28 * 0.126 * 0.72 ** (1.0 / 3.0) * re ** 0.7898 * (diameter / length) ** 0.2409
                if fluid == 'air' else 0.3941 * re ** 0.6435
            )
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
            df_metadata={'mode': 'cfd_smooth'},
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
    from tm1.applications.design import optimize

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
        assert '尚未建立10%实物验收' in row['水侧Q精度说明']
        assert '绝不作为双侧精度' in row['空气侧精度说明']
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

