from __future__ import annotations

from dataclasses import replace
import itertools
import numpy as np
import pytest

from tm1.applications.optimization import parametric_objectives as po, parametric_space as ps
from tm1.data_types.compute_config import (
    ComputeConfig, ExtrapPolicy, FeatureFlags, FluidConfig, GeometryConfig, PartialBCConfig, SolverConfig,
)
from tm1.data_types.field_result import FieldResult
from tm1.data_types.metric_spec import MetricSpec, full_metric_version
from tm1.data_types.performance_result import MetricValue, PerformanceResult
from tm1.physical_models import tpms_geometry
from tm1.postprocess.api import evaluate
from tm1.preprocess.api import prepare_fixed_mass_flow_case

_PARTIAL_SHANGHAI_TPL = {
    'kind': 'partial_template',
    'side_B': {'dir': 3, 'in_ctr_frac': 154.0 / 182.0, 'out_ctr_frac': 28.0 / 182.0,
               'in_w_frac': 42.0 / 182.0, 'out_w_frac': 42.0 / 182.0},
}

def _full_bc(direction: int, span: float, Lz_m: float) -> PartialBCConfig:
    return PartialBCConfig(
        dir=direction, in_ctr=0.5 * span, in_w=span, out_ctr=0.5 * span, out_w=span,
        in_z_ctr=0.5 * Lz_m, in_z_w=Lz_m, out_z_ctr=0.5 * Lz_m, out_z_w=Lz_m,
    )

def _air_air_3d_config(
    *, tpms: str = 'Gyroid', df_mode: str = 'experimental',
    L_dom_m: float = 1.0, H_dom_m: float = 0.5, Lz_m: float = 0.48,
    L_cell_mm: float = 7.0, t_wall_mm: float = 0.6, grid: tuple[int, int, int] = (32, 16, 16),
    fluid_a: str = 'air', fluid_b: str = 'air', T_in_a: float = 422.0, T_in_b: float = 322.0,
    P_in_a: float = 192_362.0, P_in_b: float = 101_325.0, delta_levelset: float = 0.0,
) -> ComputeConfig:
    return ComputeConfig(
        fluid_A=FluidConfig(type=fluid_a, u_mps=1.0, T_in_K=T_in_a, P_in_Pa=P_in_a),
        fluid_B=FluidConfig(type=fluid_b, u_mps=1.0, T_in_K=T_in_b, P_in_Pa=P_in_b),
        geometry=GeometryConfig(tpms=tpms, L_cell_mm=L_cell_mm, t_wall_mm=t_wall_mm, k_s_W_mK=16.0,
                                L_dom_m=L_dom_m, H_dom_m=H_dom_m, Lz_m=Lz_m, delta_levelset=delta_levelset),
        solver=SolverConfig(Nx=grid[0], Ny=grid[1], Nz=grid[2]),
        bc_A=_full_bc(0, H_dom_m, Lz_m), bc_B=_full_bc(3, L_dom_m, Lz_m),
        extrap=ExtrapPolicy(allow=True), flags=FeatureFlags(port_wall_refine=False, variable_rho_cp=True),
        envelope_mode='raise', df_mode=df_mode,
    )

def _metric(name: str, value: float, unit: str) -> MetricValue:
    return MetricValue(value, MetricSpec(name, unit, full_metric_version(name)), 'available', '')

def _summary_for(
    cfg: ComputeConfig, *, q_hot_w: float, q_cold_uptake_w: float, dp_a_pa: float, dp_b_pa: float,
    t_out_a_k: float = 330.0, t_out_b_k: float = 390.0, p_out_a_pa: float = 175_000.0, p_out_b_pa: float = 95_000.0,
) -> dict:
    items = (
        ('Q', q_hot_w, 'W'), ('Q_A', q_hot_w, 'W'), ('Q_B', -q_cold_uptake_w, 'W'),
        ('dP_A', dp_a_pa, 'Pa'), ('dP_B', dp_b_pa, 'Pa'),
        ('T_out_A', t_out_a_k, 'K'), ('T_out_B', t_out_b_k, 'K'),
        ('P_out_A', p_out_a_pa, 'Pa'), ('P_out_B', p_out_b_pa, 'Pa'), ('energy_imbalance_rel', 1e-5, '1'),
    )
    perf = PerformanceResult(
        result_id='perf-1', source_result_id='res-1', metrics={k: _metric(k, v, u) for k, v, u in items},
        qualification={'definition': 'result_qualification_v1', 'source_result_id': 'res-1'},
    )
    return {'config_snapshot': cfg.to_dict(), 'performance': perf}

def test_rejection_across_different_real_drag_rules_and_nonzero_offset():
    c1_diamond = [('C1', _air_air_3d_config(tpms='Diamond', df_mode='experimental', L_cell_mm=7.0, t_wall_mm=0.6), 0.877528, 1.211560)]
    with pytest.raises(ValueError, match='different real drag rules'):
        ps.build_parametric_space(c1_diamond, variables=('L_dom_m', 't_wall_mm'), bounds=((0.7, 1.3), (0.5, 0.6)))
    with pytest.raises(ValueError, match='unsupported'):
        ps.build_parametric_space(c1_diamond, variables=('L_dom_m', 'L_cell_mm', 't_wall_mm'), bounds=((0.7, 1.3), (4.0, 5.0), (0.3, 0.4)))
    cfg_offset = _air_air_3d_config(tpms='Gyroid', df_mode='experimental', delta_levelset=0.1)
    with pytest.raises(ValueError, match='delta_levelset'):
        ps.build_parametric_space([('C1', cfg_offset, 0.877528, 1.211560)], variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)))
    cfd_src = {'mode': 'cfd_smooth', 'campaign': 'water-sco2-cfd-fixed-v2', 'scope': 'CFD-smooth-wall'}
    exp_src = {'mode': 'experimental', 'campaign': 'shanghai-air-straight-3d-20260401-v3', 'scope': 'HX-effective'}
    assert ps.check_study_drag_basis_consistency([
        {'drag_sources': {'A': cfd_src, 'B': cfd_src}}, {'drag_sources': {'A': exp_src, 'B': exp_src}},
    ])['consistent'] is False

def test_analytic_per_side_speed_matches_native_preparation_and_1c_window_switch():
    cfg = _air_air_3d_config(tpms='Gyroid', df_mode='experimental', Lz_m=0.48, grid=(16, 8, 8))
    conditions = [('C1', cfg, 0.877528, 1.211560), ('C2', cfg, 0.6142696, 0.848092)]
    vars_5d = ('L_dom_m', 'H_dom_m', 'Lz_m', 'L_cell_mm', 't_wall_mm')
    bounds_5d = ((0.7, 1.3), (0.35, 0.65), (0.35, 0.65), (5.0, 8.0), (0.3, 0.6))
    space_off = ps.build_parametric_space(conditions, variables=vars_5d, bounds=bounds_5d, allow_df_speed_admission=False)
    space_on = ps.build_parametric_space(conditions, variables=vars_5d, bounds=bounds_5d, allow_df_speed_admission=True)
    x_ok = [1.0, 0.5, 0.48, 6.0, 0.4]
    res_off = space_off.check_analytic_feasibility(x_ok)
    assert res_off['feasible'] is False and res_off['speed_window_used'] == 'runtime_u_mps'
    assert any('runtime_u_mps' in r for r in res_off['reasons'])
    res_on = space_on.check_analytic_feasibility(x_ok)
    assert res_on['feasible'] is True and res_on['speed_window_used'] == 'application_u_mps' and res_on['speed_extrapolation_flags']
    built = space_on.build_condition_configs(x_ok)[0]
    prep = prepare_fixed_mass_flow_case(built[1], mass_flow_A_kg_s=built[2], mass_flow_B_kg_s=built[3], case_id='check-p2-c1')
    assert np.isclose(res_on['inlet_speeds_mps']['C1']['A'], prep.parameters['u_A'], rtol=1e-12, atol=0.0)
    assert np.isclose(res_on['inlet_speeds_mps']['C1']['B'], prep.parameters['u_B'], rtol=1e-12, atol=0.0)
    eps_total = tpms_geometry.compute_geometry('Gyroid', 6.0, 0.4)['epsilon']
    naive_u = built[2] / (prep.parameters['prepared']['properties']['A']['rho'] * 0.5 * 0.48 * eps_total)
    assert res_on['inlet_speeds_mps']['C1']['A'] == pytest.approx(2.0 * naive_u, rel=1e-9)
    res_hard = space_on.check_analytic_feasibility([1.0, 0.5, 0.50, 6.0, 0.4])
    assert res_hard['feasible'] is False and any('application_u_mps' in r for r in res_hard['reasons'])

def test_analytic_partial_port_speed_and_discrete_mask_span_lt2_reject():
    cfg = _air_air_3d_config(
        tpms='Gyroid', df_mode='experimental', L_dom_m=0.182, H_dom_m=0.042, Lz_m=0.042, L_cell_mm=7.0, t_wall_mm=0.6,
        grid=(24, 12, 8), fluid_a='air', fluid_b='water', T_in_a=422.06, T_in_b=300.04, P_in_a=192_362.0, P_in_b=101_973.0,
    )
    space = ps.build_parametric_space(
        [('G08', cfg, 0.02276915, 0.08603349)], variables=('L_dom_m', 'H_dom_m', 'Lz_m', 'w_frac'),
        bounds=((0.14, 0.30), (0.036, 0.056), (0.036, 0.056), (0.02, 0.28)),
        port_template=_PARTIAL_SHANGHAI_TPL, allow_df_speed_admission=False,
    )
    x_nom = [0.182, 0.042, 0.042, 42.0 / 182.0]
    res_nom = space.check_analytic_feasibility(x_nom)
    assert res_nom['feasible'] is True and res_nom['port_mask_spans']['B']['inlet_cells'] >= 2
    built = space.build_condition_configs(x_nom)[0]
    prep = prepare_fixed_mass_flow_case(built[1], mass_flow_A_kg_s=built[2], mass_flow_B_kg_s=built[3], case_id='check-shanghai-g08')
    assert np.isclose(res_nom['inlet_speeds_mps']['G08']['A'], prep.parameters['u_A'], rtol=1e-12, atol=0.0)
    assert np.isclose(res_nom['inlet_speeds_mps']['G08']['B'], prep.parameters['u_B'], rtol=1e-12, atol=0.0)
    res_one = space.check_analytic_feasibility([0.28, 0.042, 0.042, 0.02])
    assert res_one['feasible'] is False and any('discrete_port_span_lt2' in r for r in res_one['reasons'])

def test_zero_degree_of_freedom_and_policy_locks():
    cond = [('C1', _air_air_3d_config(df_mode='cfd_smooth'), 0.8, 1.0)]
    partial_tpl = {'kind': 'partial_template', 'side_B': {'dir': 3, 'in_ctr_frac': 0.8, 'out_ctr_frac': 0.2, 'in_w_frac': 0.2, 'out_w_frac': 0.2}}
    dom_kw = dict(variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)))
    cell_kw = dict(variables=('L_cell_mm', 't_wall_mm'), bounds=((5.0, 8.0), (0.3, 0.6)))
    build = lambda **kw: ps.build_parametric_space(cond, **kw)
    with pytest.raises(ValueError, match='zero degrees of freedom'):
        build(**cell_kw, objective_mode='min_volume')
    with pytest.raises(ValueError, match='zero degrees of freedom'):
        build(variables=('w_frac', 'in_ctr_frac'), bounds=((0.15, 0.25), (0.7, 0.85)), port_template=partial_tpl, objective_mode='min_mass')
    assert build(**cell_kw, objective_mode='min_mass').objective_mode == 'min_mass'
    with pytest.raises(ValueError, match='forbidden'):
        build(**dom_kw, allow_nu_re_extrapolation=True)
    assert build(**dom_kw, allow_low_re_corners=True).max_low_re_heat_share == 1.0
    assert build(**dom_kw, allow_low_re_corners=True, max_low_re_heat_share=0.05).max_low_re_heat_share == 0.05
    for bad_share in (1.01, -0.01, True):
        with pytest.raises(ValueError, match='fraction from 0 to 1'):
            build(**dom_kw, allow_low_re_corners=True, max_low_re_heat_share=bad_share)  # type: ignore[arg-type]

def test_analytic_box_mass_matches_native_nonuniform_3d_field_integral():
    dx, dy, dz = (np.array(a, dtype=np.float64) for a in ([0.05, 0.12, 0.23, 0.60], [0.08, 0.17, 0.25], [0.10, 0.15, 0.23]))
    L_dom, H_dom, Lz = float(dx.sum()), float(dy.sum()), float(dz.sum())
    shape = (len(dx), len(dy), len(dz))
    for tpms, l_mm, t_mm, density in (('Gyroid', 7.0, 0.6, po.DEFAULT_SOLID_DENSITY_KG_M3), ('Gyroid', 6.0, 0.4, 7980.0), ('Diamond', 5.5, 0.35, 8000.0)):
        geom = tpms_geometry.compute_geometry(tpms, l_mm, t_mm)
        field = FieldResult(
            case_id='mass-check', result_id='mass-check-res', backend_id='cpp',
            grid={'dimension': 3, 'axis_order': ('x', 'y', 'z'), 'length_unit': 'm', 'dx': dx, 'dy': dy, 'dz': dz},
            fields={}, run_status={'execution': 'completed', 'converged': True}, model_refs=(),
            metadata={'mode': 'full', 'dimension': 3, 'quantity_basis': 'total', 'solid_density_kg_m3': density,
                      'design_fields': {'eps_arr': np.full(shape, geom['epsilon'], dtype=np.float64)}},
        )
        native_mass = evaluate(field, MetricSpec('mass', 'kg')).metrics['mass']
        assert native_mass.status == 'available' and native_mass.value is not None
        analytic = po.core_solid_mass_kg(tpms, l_mm, t_mm, L_dom, H_dom, Lz, solid_density_kg_m3=density)
        assert np.isclose(analytic['core_mass_kg'], native_mass.value, rtol=1e-13, atol=0.0) and analytic['solid_density_kg_m3'] == density
        assert not np.isclose(analytic['core_mass_kg'], (1.0 - geom['epsilon_A']) * density * L_dom * H_dom * Lz, rtol=1e-2)

def test_parametric_objectives_s2_1_a_s2_3_a_modes_and_constraints():
    assert po.DEFAULT_SOLID_DENSITY_KG_M3 == 7900.0
    cfg = _air_air_3d_config(df_mode='cfd_smooth', L_dom_m=1.0, H_dom_m=0.5, Lz_m=0.5)
    summaries = {
        'C1': _summary_for(cfg, q_hot_w=85_000.0, q_cold_uptake_w=84_500.0, dp_a_pa=20_000.0, dp_b_pa=6_000.0),
        'C2': _summary_for(cfg, q_hot_w=54_000.0, q_cold_uptake_w=54_000.0, dp_a_pa=9_000.0, dp_b_pa=9_000.0),
    }
    conds = {'C1': {'Q_min_W': 65_000.0, 'dP_A_max_Pa': 25_000.0, 'dP_B_max_Pa': 15_000.0},
             'C2': {'Q_min_W': 45_000.0, 'dP_A_max_Pa': 15_000.0, 'dP_B_max_Pa': 10_000.0}}
    val = lambda payload: po.validate_parametric_requirements(payload, ('C1', 'C2'))
    req_m2 = val({'objective_mode': 'pareto_q_dp', 'conditions': conds})
    assert req_m2['solid_density_kg_m3'] == 7900.0 and po.extra_constraint_keys(req_m2) == ()
    assert po.parametric_reference_point(req_m2) == [0.95, -1.05] and po.parametric_reference_point(req_m2, n_completed=0) is None
    obj_m2, checks_m2 = po.evaluate_parametric_observation(summaries, req_m2)
    assert obj_m2['U'] == pytest.approx(1.20, rel=1e-12) and obj_m2['R'] == pytest.approx(0.90, rel=1e-12)
    assert (obj_m2['governing_heat_condition'], obj_m2['governing_dp_condition'], obj_m2['governing_dp_side']) == ('C2', 'C2', 'B')
    assert obj_m2['feasible'] is True and checks_m2['C1']['feasible'] is True and checks_m2['C2']['feasible'] is True
    assert po.parametric_model_observation(obj_m2, req_m2) == pytest.approx([1.20, -0.90], rel=1e-12)

    req_m1 = val({'objective_mode': 'pareto_q_dp', 'heat_aggregation': 'mean_ratio', 'conditions': req_m2['conditions']})
    assert po.extra_constraint_keys(req_m1) == ('heat_shortfall',)
    obj_m1, _ = po.evaluate_parametric_observation(summaries, req_m1)
    assert obj_m1['U'] == pytest.approx(1.25, rel=1e-12)
    assert po.parametric_model_observation(obj_m1, req_m1) == pytest.approx([1.25, -0.90, -0.20], rel=1e-12)

    no_q = {k: {mk: mv for mk, mv in v.items() if mk != 'Q_min_W'} for k, v in conds.items()}
    req_no_q = val({'objective_mode': 'pareto_q_dp', 'conditions': no_q})
    assert po.parametric_reference_point(req_no_q) == [0.0, -1.05]
    obj_no_q, _ = po.evaluate_parametric_observation(summaries, req_no_q)
    assert obj_no_q['U'] == pytest.approx(0.5 * (84_500.0 + 54_000.0), rel=1e-12) and obj_no_q['heat_objective_unit'] == 'W'
    bad_dir = {'C1': _summary_for(cfg, q_hot_w=-100.0, q_cold_uptake_w=-100.0, dp_a_pa=10_000.0, dp_b_pa=5_000.0), 'C2': summaries['C2']}
    obj_bad, checks_bad = po.evaluate_parametric_observation(bad_dir, req_no_q)
    assert obj_bad['feasible'] is False and checks_bad['C1']['positive_cold_heat'] is False
    with pytest.raises(ValueError, match='all conditions or omitted'):
        val({'objective_mode': 'pareto_q_dp', 'conditions': {'C1': conds['C1'], 'C2': no_q['C2']}})

    req_mass = val({'objective_mode': 'min_mass', 'solid_density_kg_m3': 8000.0, 'material_label': '316L stainless steel', 'conditions': req_m2['conditions']})
    obj_mass, _ = po.evaluate_parametric_observation(summaries, req_mass)
    assert obj_mass['core_mass_kg'] == pytest.approx(obj_m2['core_mass_kg'] * (8000.0 / 7900.0), rel=1e-12)
    y_mass = po.parametric_model_observation(obj_mass, req_mass)
    assert y_mass[0] == pytest.approx(-obj_mass['core_mass_kg'], rel=1e-12) and y_mass[1:] == pytest.approx([-0.20, -0.20, -0.10], rel=1e-12)
    req_vol = val({'objective_mode': 'min_volume', 'conditions': req_m2['conditions']})
    assert po.parametric_model_observation(po.evaluate_parametric_observation(summaries, req_vol)[0], req_vol)[0] == pytest.approx(-0.25, rel=1e-12)

def test_fixed_envelope_5_variable_space_passes_analytic_checks():
    vars5 = ('L_cell_mm', 't_wall_mm', 'w_frac', 'in_ctr_frac', 'out_ctr_frac')
    bounds5 = ((6.0, 8.0), (0.3, 0.6), (0.18, 0.28), (0.65, 0.85), (0.15, 0.35))
    nominal, base = [7.0, 0.6, 42.0 / 182.0, 154.0 / 182.0, 28.0 / 182.0], ComputeConfig()
    g08, g10 = (422.06, 192362.0, 300.04, 101973.0), (404.39, 220467.0, 304.04, 103117.0)
    cases = [
        ((0.182, 0.042, 0.042), (52, 24, 9), (2, 12, 24, 12, 2), [('G08', g08, 0.02276915, 0.08603349), ('G10', g10, 0.02732298, 0.10754187)]),
        ((1.00, 0.25, 0.25), (48, 22, 10), (2, 11, 22, 11, 2), [('C1_G08_scaled', g08, 0.347305, 2.962215), ('C2_G10_scaled', g10, 0.415441, 3.275891)]),
    ]
    bad_prefixes = ('port_', 'discrete_', 'coarse_grid_', 'below_min_cells', 'cell_out_of_cfd')
    span_keys = ('inlet_cross1_cells', 'inlet_cross2_cells', 'outlet_cross1_cells', 'outlet_cross2_cells')
    for (L, H, Lz), (nx, ny, nz), fpx, rows in cases:
        conds = [(cid, ComputeConfig(
            geometry=GeometryConfig(tpms='Gyroid', L_dom_m=L, H_dom_m=H, Lz_m=Lz, L_cell_mm=7.0, t_wall_mm=0.6, k_s_W_mK=16.0, delta_levelset=0.0),
            fluid_A=FluidConfig(type='air', T_in_K=t_a, P_in_Pa=p_a, u_mps=10.0),
            fluid_B=FluidConfig(type='water', T_in_K=t_b, P_in_Pa=p_b, u_mps=0.15),
            solver=SolverConfig(Nx=nx, Ny=ny, Nz=nz), flags=replace(base.flags, port_wall_refine=False, fixed_port_x_cells=fpx),
            df_mode='experimental'), ma, mb) for cid, (t_a, p_a, t_b, p_b), ma, mb in rows]
        space = ps.build_parametric_space(
            conds, variables=vars5, bounds=bounds5, port_template=_PARTIAL_SHANGHAI_TPL,
            arrangement='cross', allow_low_re_corners=True, allow_df_speed_admission=False, allow_calibration_transfer=True,
        )
        assert space.dim == 5 and space.max_low_re_heat_share == 1.0 and space.allow_nu_re_extrapolation is False
        assert space.to_dict()['variables'] == list(vars5)
        nom_chk = space.check_analytic_feasibility(nominal)
        assert nom_chk['feasible'] is True and (nom_chk['params']['L_dom_m'], nom_chk['params']['H_dom_m'], nom_chk['params']['Lz_m']) == (L, H, Lz)
        corners = list(itertools.product(*bounds5))
        for corner in corners:
            chk = space.check_analytic_feasibility(corner)
            assert (chk['params']['L_dom_m'], chk['params']['H_dom_m'], chk['params']['Lz_m']) == (L, H, Lz)
            assert not any(r.startswith(bad_prefixes) for r in chk['reasons'])
            assert all(chk['port_mask_spans'][s][k] >= 2 for s in ('A', 'B') for k in span_keys)
        batch = np.asarray([nominal, *corners], dtype=np.float64)
        assert np.array_equal(space.screen_candidates(batch), np.asarray([space.check_analytic_feasibility(r)['feasible'] for r in batch], dtype=bool))
