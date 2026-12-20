"""Unit, contract, and negative tests for parametric_space, parametric_objectives, and multi_condition retention (PR 4a)."""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
import pytest

from tm1.applications.optimization import (
    multi_condition,
    parametric_objectives as po,
    parametric_space as ps,
)
from tm1.data_types.compute_config import (
    ComputeConfig,
    ExtrapPolicy,
    FeatureFlags,
    FluidConfig,
    GeometryConfig,
    PartialBCConfig,
    SolverConfig,
)
from tm1.data_types.field_result import FieldResult
from tm1.data_types.metric_spec import MetricSpec, full_metric_version
from tm1.data_types.performance_result import MetricValue, PerformanceResult
from tm1.physical_models import tpms_geometry
from tm1.postprocess.api import evaluate
from tm1.preprocess.api import prepare_fixed_mass_flow_case
from tm1.run_control.diagnostics import ChokedFlowError
from tm1.run_control.module_ports import RunControl


def _air_air_3d_config(
    *,
    tpms: str = 'Gyroid',
    df_mode: str = 'experimental',
    L_dom_m: float = 1.0,
    H_dom_m: float = 0.5,
    Lz_m: float = 0.48,
    L_cell_mm: float = 7.0,
    t_wall_mm: float = 0.6,
    grid: tuple[int, int, int] = (32, 16, 16),
    fluid_a: str = 'air',
    fluid_b: str = 'air',
    T_in_a: float = 422.0,
    T_in_b: float = 322.0,
    P_in_a: float = 192_362.0,
    P_in_b: float = 101_325.0,
    delta_levelset: float = 0.0,
) -> ComputeConfig:
    return ComputeConfig(
        fluid_A=FluidConfig(type=fluid_a, u_mps=1.0, T_in_K=T_in_a, P_in_Pa=P_in_a),
        fluid_B=FluidConfig(type=fluid_b, u_mps=1.0, T_in_K=T_in_b, P_in_Pa=P_in_b),
        geometry=GeometryConfig(
            tpms=tpms,
            L_cell_mm=L_cell_mm,
            t_wall_mm=t_wall_mm,
            k_s_W_mK=16.0,
            L_dom_m=L_dom_m,
            H_dom_m=H_dom_m,
            Lz_m=Lz_m,
            delta_levelset=delta_levelset,
        ),
        solver=SolverConfig(Nx=grid[0], Ny=grid[1], Nz=grid[2]),
        bc_A=PartialBCConfig(
            dir=0,
            in_ctr=0.5 * H_dom_m, in_w=H_dom_m,
            out_ctr=0.5 * H_dom_m, out_w=H_dom_m,
            in_z_ctr=0.5 * Lz_m, in_z_w=Lz_m,
            out_z_ctr=0.5 * Lz_m, out_z_w=Lz_m,
        ),
        bc_B=PartialBCConfig(
            dir=3,
            in_ctr=0.5 * L_dom_m, in_w=L_dom_m,
            out_ctr=0.5 * L_dom_m, out_w=L_dom_m,
            in_z_ctr=0.5 * Lz_m, in_z_w=Lz_m,
            out_z_ctr=0.5 * Lz_m, out_z_w=Lz_m,
        ),
        extrap=ExtrapPolicy(allow=True),
        flags=FeatureFlags(port_wall_refine=False, variable_rho_cp=True),
        envelope_mode='raise',
        df_mode=df_mode,
    )


def _metric(name: str, value: float, unit: str) -> MetricValue:
    return MetricValue(value, MetricSpec(name, unit, full_metric_version(name)), 'available', '')


def _summary_for(
    cfg: ComputeConfig,
    *,
    q_hot_w: float,
    q_cold_uptake_w: float,
    dp_a_pa: float,
    dp_b_pa: float,
    t_out_a_k: float = 330.0,
    t_out_b_k: float = 390.0,
    p_out_a_pa: float = 175_000.0,
    p_out_b_pa: float = 95_000.0,
) -> dict:
    perf = PerformanceResult(
        result_id='perf-1',
        source_result_id='res-1',
        metrics={
            'Q': _metric('Q', q_hot_w, 'W'),
            'Q_A': _metric('Q_A', q_hot_w, 'W'),
            'Q_B': _metric('Q_B', -q_cold_uptake_w, 'W'),
            'dP_A': _metric('dP_A', dp_a_pa, 'Pa'),
            'dP_B': _metric('dP_B', dp_b_pa, 'Pa'),
            'T_out_A': _metric('T_out_A', t_out_a_k, 'K'),
            'T_out_B': _metric('T_out_B', t_out_b_k, 'K'),
            'P_out_A': _metric('P_out_A', p_out_a_pa, 'Pa'),
            'P_out_B': _metric('P_out_B', p_out_b_pa, 'Pa'),
            'energy_imbalance_rel': _metric('energy_imbalance_rel', 1e-5, '1'),
        },
        qualification={'definition': 'result_qualification_v1', 'source_result_id': 'res-1'},
    )
    return {
        'config_snapshot': cfg.to_dict(),
        'performance': perf,
    }


def test_pr525_rule_c_hookup_no_copied_table_values_and_single_gyroid_basis():
    """Gyroid air experimental box uses PR 525 rule C natively with one HX-effective key."""
    src = Path(ps.__file__).resolve().read_text(encoding='utf-8')
    assert '2.849716' not in src
    assert '2.847519' not in src
    assert '2.0465' not in src
    assert '1.3924' not in src
    assert '1.3914' not in src
    assert not re.search(r'2\.5951|2\.6654|2\.7426|1\.4331|1\.4103|1\.3503', src)

    cfg = _air_air_3d_config(tpms='Gyroid', df_mode='experimental')
    conditions = [
        ('C1', cfg, 0.877528, 1.211560),
        ('C2', cfg, 0.6142696, 0.848092),
    ]
    space = ps.build_parametric_space(
        conditions,
        variables=('L_dom_m', 'H_dom_m', 'Lz_m', 'L_cell_mm', 't_wall_mm'),
        bounds=((0.7, 1.3), (0.35, 0.65), (0.35, 0.65), (5.0, 8.0), (0.3, 0.6)),
        allow_df_speed_admission=True,
        allow_low_re_corners=True,
        max_low_re_heat_share=0.05,
    )
    assert space.to_dict()['format'] == 'parametric_v1'
    assert space.drag_basis['consistent'] is True
    for side in ('A', 'B'):
        assert space.drag_basis['sides'][side]['scope'] == 'HX-effective'
        assert space.drag_basis['sides'][side]['campaign'] == 'shanghai-air-straight-3d-20260401-v3'
        assert space.drag_basis['sides'][side]['geometry_transfer_possible'] is True


def test_rejection_across_different_real_drag_rules_and_nonzero_offset():
    """Mixing different real drag rules across the parameter box or study rows MUST reject."""
    # Diamond air at L=7.0, t in [0.5, 0.6] mixes air-specimen-friction/core-calibrated (7/0.5)
    # with water-air-hx-7-6/HX-effective (7/0.6).
    cfg_diamond = _air_air_3d_config(tpms='Diamond', df_mode='experimental', L_cell_mm=7.0, t_wall_mm=0.6)
    with pytest.raises(ValueError, match='different real drag rules'):
        ps.build_parametric_space(
            [('C1', cfg_diamond, 0.877528, 1.211560)],
            variables=('L_dom_m', 't_wall_mm'),
            bounds=((0.7, 1.3), (0.5, 0.6)),
        )

    # Diamond air at [4.0, 5.0] x [0.3, 0.4] is wholly outside the specimen table and 7/0.6 HX.
    with pytest.raises(ValueError, match='unsupported'):
        ps.build_parametric_space(
            [('C1', cfg_diamond, 0.877528, 1.211560)],
            variables=('L_dom_m', 'L_cell_mm', 't_wall_mm'),
            bounds=((0.7, 1.3), (4.0, 5.0), (0.3, 0.4)),
        )

    # Nonzero delta_levelset is rejected in parametric_v1.
    cfg_offset = _air_air_3d_config(tpms='Gyroid', df_mode='experimental', delta_levelset=0.1)
    with pytest.raises(ValueError, match='delta_levelset'):
        ps.build_parametric_space(
            [('C1', cfg_offset, 0.877528, 1.211560)],
            variables=('L_dom_m', 'H_dom_m'),
            bounds=((0.7, 1.3), (0.35, 0.65)),
        )

    # Study-level drag basis check rejects mixing real cfd_smooth and real experimental HX rules.
    consistency = ps.check_study_drag_basis_consistency([
        {'drag_sources': {
            'A': {'mode': 'cfd_smooth', 'campaign': 'water-sco2-cfd-fixed-v2', 'scope': 'CFD-smooth-wall'},
            'B': {'mode': 'cfd_smooth', 'campaign': 'water-sco2-cfd-fixed-v2', 'scope': 'CFD-smooth-wall'},
        }},
        {'drag_sources': {
            'A': {'mode': 'experimental', 'campaign': 'shanghai-air-straight-3d-20260401-v3', 'scope': 'HX-effective'},
            'B': {'mode': 'experimental', 'campaign': 'shanghai-air-straight-3d-20260401-v3', 'scope': 'HX-effective'},
        }},
    ])
    assert consistency['consistent'] is False


def test_analytic_per_side_speed_matches_native_preparation_and_1c_window_switch():
    """Analytic pre-screen uses per-side prepare_inlet_mass_capacities and respects the 1c switch."""
    # P-2 experimental arm: 1.0 x 0.5 x 0.48 m, 6/0.4 -> C1 u~5.803 m/s, C2 u~4.062 m/s
    # (inside application_u_mps [3.9128, 24.5492], outside runtime_u_mps [8.0097, 22.4457]).
    cfg = _air_air_3d_config(tpms='Gyroid', df_mode='experimental', Lz_m=0.48, grid=(16, 8, 8))
    conditions = [
        ('C1', cfg, 0.877528, 1.211560),
        ('C2', cfg, 0.6142696, 0.848092),
    ]
    vars_5d = ('L_dom_m', 'H_dom_m', 'Lz_m', 'L_cell_mm', 't_wall_mm')
    bounds_5d = ((0.7, 1.3), (0.35, 0.65), (0.35, 0.65), (5.0, 8.0), (0.3, 0.6))

    space_1c_off = ps.build_parametric_space(
        conditions, variables=vars_5d, bounds=bounds_5d, allow_df_speed_admission=False,
    )
    space_1c_on = ps.build_parametric_space(
        conditions, variables=vars_5d, bounds=bounds_5d, allow_df_speed_admission=True,
    )

    x_ok_1c = [1.0, 0.5, 0.48, 6.0, 0.4]
    res_off = space_1c_off.check_analytic_feasibility(x_ok_1c)
    assert res_off['feasible'] is False
    assert res_off['speed_window_used'] == 'runtime_u_mps'
    assert any('runtime_u_mps' in r for r in res_off['reasons'])

    res_on = space_1c_on.check_analytic_feasibility(x_ok_1c)
    assert res_on['feasible'] is True
    assert res_on['speed_window_used'] == 'application_u_mps'
    assert res_on['speed_extrapolation_flags']

    # Verify analytic speeds match native prepare_fixed_mass_flow_case to rtol=1e-12.
    built_c1 = space_1c_on.build_condition_configs(x_ok_1c)[0]
    prepared_c1 = prepare_fixed_mass_flow_case(
        built_c1[1], mass_flow_A_kg_s=built_c1[2], mass_flow_B_kg_s=built_c1[3], case_id='check-p2-c1',
    )
    assert np.isclose(res_on['inlet_speeds_mps']['C1']['A'], prepared_c1.parameters['u_A'], rtol=1e-12, atol=0.0)
    assert np.isclose(res_on['inlet_speeds_mps']['C1']['B'], prepared_c1.parameters['u_B'], rtol=1e-12, atol=0.0)

    # Confirm per-side porosity (NOT total porosity): total-porosity estimate would be half as large.
    eps_total = tpms_geometry.compute_geometry('Gyroid', 6.0, 0.4)['epsilon']
    rho_a = prepared_c1.parameters['prepared']['properties']['A']['rho']
    naive_total_eps_u = built_c1[2] / (rho_a * 0.5 * 0.48 * eps_total)
    assert res_on['inlet_speeds_mps']['C1']['A'] == pytest.approx(2.0 * naive_total_eps_u, rel=1e-9)

    # 1c hard preparation window negative: Lz=0.50 m, 6/0.4 C2 gives u=3.8995 < 3.9128 m/s -> MUST reject even with 1c=True.
    x_hard_neg = [1.0, 0.5, 0.50, 6.0, 0.4]
    res_hard = space_1c_on.check_analytic_feasibility(x_hard_neg)
    assert res_hard['feasible'] is False
    assert any('application_u_mps' in r for r in res_hard['reasons'])


def test_analytic_partial_port_speed_and_discrete_mask_span_lt2_reject():
    """Partial-port pre-screen matches native fixed-flow speed and rejects discrete port span < 2 cells."""
    cfg = _air_air_3d_config(
        tpms='Gyroid', df_mode='experimental',
        L_dom_m=0.182, H_dom_m=0.042, Lz_m=0.042,
        L_cell_mm=7.0, t_wall_mm=0.6,
        grid=(24, 12, 8),
        fluid_a='air', fluid_b='water',
        T_in_a=422.06, T_in_b=300.04, P_in_a=192_362.0, P_in_b=101_973.0,
    )
    partial_tpl = {
        'kind': 'partial_template',
        'side_B': {
            'dir': 3,
            'in_ctr_frac': 154.0 / 182.0,
            'out_ctr_frac': 28.0 / 182.0,
            'in_w_frac': 42.0 / 182.0,
            'out_w_frac': 42.0 / 182.0,
        },
    }
    space = ps.build_parametric_space(
        [('G08', cfg, 0.02276915, 0.08603349)],
        variables=('L_dom_m', 'H_dom_m', 'Lz_m', 'w_frac'),
        bounds=((0.14, 0.30), (0.036, 0.056), (0.036, 0.056), (0.02, 0.28)),
        port_template=partial_tpl,
        allow_df_speed_admission=False,
    )
    x_nom = [0.182, 0.042, 0.042, 42.0 / 182.0]
    res_nom = space.check_analytic_feasibility(x_nom)
    assert res_nom['feasible'] is True
    assert res_nom['port_mask_spans']['B']['inlet_cells'] >= 2
    built = space.build_condition_configs(x_nom)[0]
    prepared = prepare_fixed_mass_flow_case(
        built[1], mass_flow_A_kg_s=built[2], mass_flow_B_kg_s=built[3], case_id='check-shanghai-g08',
    )
    assert np.isclose(res_nom['inlet_speeds_mps']['G08']['A'], prepared.parameters['u_A'], rtol=1e-12, atol=0.0)
    assert np.isclose(res_nom['inlet_speeds_mps']['G08']['B'], prepared.parameters['u_B'], rtol=1e-12, atol=0.0)

    # w_frac=0.02 on Nx=24 with L_dom=0.28 gives physical width 5.6 mm >= 5 mm,
    # centered at 154/182 = 0.84615 -> [0.83615, 0.85615] strictly inside cell 20 [0.83333, 0.875] -> 1 cell!
    x_one_cell = [0.28, 0.042, 0.042, 0.02]
    res_one = space.check_analytic_feasibility(x_one_cell)
    assert res_one['feasible'] is False
    assert any('discrete_port_span_lt2' in r for r in res_one['reasons'])


def test_zero_degree_of_freedom_and_policy_locks():
    """Zero-DOF objective modes and forbidden high-Re / >5% low-Re policies MUST reject."""
    cfg = _air_air_3d_config(df_mode='cfd_smooth')
    partial_tpl = {
        'kind': 'partial_template',
        'side_B': {'dir': 3, 'in_ctr_frac': 0.8, 'out_ctr_frac': 0.2, 'in_w_frac': 0.2, 'out_w_frac': 0.2},
    }

    # min_volume with all macro dims frozen -> blocked.
    with pytest.raises(ValueError, match='zero degrees of freedom'):
        ps.build_parametric_space(
            [('C1', cfg, 0.8, 1.0)],
            variables=('L_cell_mm', 't_wall_mm'),
            bounds=((5.0, 8.0), (0.3, 0.6)),
            objective_mode='min_volume',
        )

    # min_mass with macro dims and (L, t) frozen (only port vars active) -> blocked.
    with pytest.raises(ValueError, match='zero degrees of freedom'):
        ps.build_parametric_space(
            [('C1', cfg, 0.8, 1.0)],
            variables=('w_frac', 'in_ctr_frac'),
            bounds=((0.15, 0.25), (0.7, 0.85)),
            port_template=partial_tpl,
            objective_mode='min_mass',
        )

    # min_mass with (L_cell_mm, t_wall_mm) active IS allowed (porosity varies mass).
    space_mass = ps.build_parametric_space(
        [('C1', cfg, 0.8, 1.0)],
        variables=('L_cell_mm', 't_wall_mm'),
        bounds=((5.0, 8.0), (0.3, 0.6)),
        objective_mode='min_mass',
    )
    assert space_mass.objective_mode == 'min_mass'

    # Forbidden high-Re expert switch and out-of-range low-Re share MUST reject; uncapped [0, 1] defaults to 1.0.
    with pytest.raises(ValueError, match='forbidden'):
        ps.build_parametric_space(
            [('C1', cfg, 0.8, 1.0)],
            variables=('L_dom_m', 'H_dom_m'),
            bounds=((0.7, 1.3), (0.35, 0.65)),
            allow_nu_re_extrapolation=True,
        )
    space_default_low_re = ps.build_parametric_space(
        [('C1', cfg, 0.8, 1.0)],
        variables=('L_dom_m', 'H_dom_m'),
        bounds=((0.7, 1.3), (0.35, 0.65)),
        allow_low_re_corners=True,
    )
    assert space_default_low_re.max_low_re_heat_share == 1.0
    space_pr4b_cap = ps.build_parametric_space(
        [('C1', cfg, 0.8, 1.0)],
        variables=('L_dom_m', 'H_dom_m'),
        bounds=((0.7, 1.3), (0.35, 0.65)),
        allow_low_re_corners=True,
        max_low_re_heat_share=0.05,
    )
    assert space_pr4b_cap.max_low_re_heat_share == 0.05
    for bad_share in (1.01, -0.01, True):
        with pytest.raises(ValueError, match='fraction from 0 to 1'):
            ps.build_parametric_space(
                [('C1', cfg, 0.8, 1.0)],
                variables=('L_dom_m', 'H_dom_m'),
                bounds=((0.7, 1.3), (0.35, 0.65)),
                allow_low_re_corners=True,
                max_low_re_heat_share=bad_share,  # type: ignore[arg-type]
            )


def test_analytic_box_mass_matches_native_nonuniform_3d_field_integral():
    """Analytic native box mass MUST match native 3D field integral on a non-uniform grid and use total porosity."""
    dx = np.array([0.05, 0.12, 0.23, 0.60], dtype=np.float64)  # sum = 1.00 m
    dy = np.array([0.08, 0.17, 0.25], dtype=np.float64)        # sum = 0.50 m
    dz = np.array([0.10, 0.15, 0.23], dtype=np.float64)        # sum = 0.48 m
    L_dom, H_dom, Lz = float(dx.sum()), float(dy.sum()), float(dz.sum())

    for tpms, l_mm, t_mm, density in (
        ('Gyroid', 7.0, 0.6, po.DEFAULT_SOLID_DENSITY_KG_M3),
        ('Gyroid', 6.0, 0.4, 7980.0),
        ('Diamond', 5.5, 0.35, 8000.0),
    ):
        geom = tpms_geometry.compute_geometry(tpms, l_mm, t_mm)
        eps_total = geom['epsilon']
        eps_a = geom['epsilon_A']
        shape = (len(dx), len(dy), len(dz))
        field = FieldResult(
            case_id='mass-check',
            result_id='mass-check-res',
            backend_id='cpp',
            grid={
                'dimension': 3,
                'axis_order': ('x', 'y', 'z'),
                'length_unit': 'm',
                'dx': dx,
                'dy': dy,
                'dz': dz,
            },
            fields={},
            run_status={'execution': 'completed', 'converged': True},
            model_refs=(),
            metadata={
                'mode': 'full',
                'dimension': 3,
                'quantity_basis': 'total',
                'solid_density_kg_m3': density,
                'design_fields': {
                    'eps_arr': np.full(shape, eps_total, dtype=np.float64),
                },
            },
        )
        native_mass = evaluate(field, MetricSpec('mass', 'kg')).metrics['mass']
        assert native_mass.status == 'available'
        assert native_mass.value is not None

        analytic = po.core_solid_mass_kg(tpms, l_mm, t_mm, L_dom, H_dom, Lz, solid_density_kg_m3=density)
        assert np.isclose(analytic['core_mass_kg'], native_mass.value, rtol=1e-13, atol=0.0)
        assert analytic['solid_density_kg_m3'] == density
        # Verify total porosity epsilon is used, never single-side epsilon_A.
        wrong_single_side_mass = (1.0 - eps_a) * density * L_dom * H_dom * Lz
        assert not np.isclose(analytic['core_mass_kg'], wrong_single_side_mass, rtol=1e-2)


def test_parametric_objectives_s2_1_a_s2_3_a_modes_and_constraints():
    """Verify [U, -R], M2/M1/unbounded Q_min, -m/-V, default 7900 kg/m3 editable density, and all-or-none Q_min."""
    assert po.DEFAULT_SOLID_DENSITY_KG_M3 == 7900.0
    cfg = _air_air_3d_config(df_mode='cfd_smooth', L_dom_m=1.0, H_dom_m=0.5, Lz_m=0.5)
    summaries = {
        'C1': _summary_for(cfg, q_hot_w=85_000.0, q_cold_uptake_w=84_500.0, dp_a_pa=20_000.0, dp_b_pa=6_000.0),
        'C2': _summary_for(cfg, q_hot_w=54_000.0, q_cold_uptake_w=54_000.0, dp_a_pa=9_000.0, dp_b_pa=9_000.0),
    }

    # Mode B (pareto_q_dp) with M2 worst_ratio (S2-1 = A default):
    req_m2 = po.validate_parametric_requirements(
        {
            'objective_mode': 'pareto_q_dp',
            'conditions': {
                'C1': {'Q_min_W': 65_000.0, 'dP_A_max_Pa': 25_000.0, 'dP_B_max_Pa': 15_000.0},
                'C2': {'Q_min_W': 45_000.0, 'dP_A_max_Pa': 15_000.0, 'dP_B_max_Pa': 10_000.0},
            },
        },
        ('C1', 'C2'),
    )
    assert req_m2['solid_density_kg_m3'] == 7900.0
    assert po.extra_constraint_keys(req_m2) == ()
    assert po.parametric_reference_point(req_m2) == [0.95, -1.05]
    assert po.parametric_reference_point(req_m2, n_completed=0) is None

    obj_m2, checks_m2 = po.evaluate_parametric_observation(summaries, req_m2)
    # C1 Q/Q_min = 84500/65000 = 1.30; C2 Q/Q_min = 54000/45000 = 1.20 -> worst U = 1.20 (C2).
    # C1 dP ratios = (0.80, 0.40); C2 dP ratios = (0.60, 0.90) -> worst R = 0.90 (C2, side B).
    assert obj_m2['U'] == pytest.approx(1.20, rel=1e-12)
    assert obj_m2['R'] == pytest.approx(0.90, rel=1e-12)
    assert obj_m2['governing_heat_condition'] == 'C2'
    assert obj_m2['governing_dp_condition'] == 'C2'
    assert obj_m2['governing_dp_side'] == 'B'
    assert obj_m2['feasible'] is True
    assert checks_m2['C1']['feasible'] is True and checks_m2['C2']['feasible'] is True
    model_y_m2 = po.parametric_model_observation(obj_m2, req_m2)
    assert model_y_m2 == pytest.approx([1.20, -0.90], rel=1e-12)

    # M1 mean_ratio adds explicit worst heat_shortfall column without duplicating dP.
    req_m1 = po.validate_parametric_requirements(
        {
            'objective_mode': 'pareto_q_dp',
            'heat_aggregation': 'mean_ratio',
            'conditions': req_m2['conditions'],
        },
        ('C1', 'C2'),
    )
    assert po.extra_constraint_keys(req_m1) == ('heat_shortfall',)
    obj_m1, _ = po.evaluate_parametric_observation(summaries, req_m1)
    assert obj_m1['U'] == pytest.approx(1.25, rel=1e-12)
    assert po.parametric_model_observation(obj_m1, req_m1) == pytest.approx([1.25, -0.90, -0.20], rel=1e-12)

    # Pure exploration without Q_min_W: U = mean Q [W], ref_point = [0.0, -1.05], rejects negative -Q_B.
    req_no_q = po.validate_parametric_requirements(
        {
            'objective_mode': 'pareto_q_dp',
            'conditions': {
                'C1': {'dP_A_max_Pa': 25_000.0, 'dP_B_max_Pa': 15_000.0},
                'C2': {'dP_A_max_Pa': 15_000.0, 'dP_B_max_Pa': 10_000.0},
            },
        },
        ('C1', 'C2'),
    )
    assert po.parametric_reference_point(req_no_q) == [0.0, -1.05]
    obj_no_q, _ = po.evaluate_parametric_observation(summaries, req_no_q)
    assert obj_no_q['U'] == pytest.approx(0.5 * (84_500.0 + 54_000.0), rel=1e-12)
    assert obj_no_q['heat_objective_unit'] == 'W'
    bad_dir_summaries = {
        'C1': _summary_for(cfg, q_hot_w=-100.0, q_cold_uptake_w=-100.0, dp_a_pa=10_000.0, dp_b_pa=5_000.0),
        'C2': summaries['C2'],
    }
    obj_bad_dir, checks_bad_dir = po.evaluate_parametric_observation(bad_dir_summaries, req_no_q)
    assert obj_bad_dir['feasible'] is False
    assert checks_bad_dir['C1']['positive_cold_heat'] is False

    # Mixed Q_min_W (present on C1, omitted on C2) MUST raise.
    with pytest.raises(ValueError, match='all conditions or omitted'):
        po.validate_parametric_requirements(
            {
                'objective_mode': 'pareto_q_dp',
                'conditions': {
                    'C1': {'Q_min_W': 65_000.0, 'dP_A_max_Pa': 25_000.0, 'dP_B_max_Pa': 15_000.0},
                    'C2': {'dP_A_max_Pa': 15_000.0, 'dP_B_max_Pa': 10_000.0},
                },
            },
            ('C1', 'C2'),
        )

    # Single-objective min_mass (-m) with edited density 8000 kg/m3 and min_volume (-V):
    req_mass = po.validate_parametric_requirements(
        {
            'objective_mode': 'min_mass',
            'solid_density_kg_m3': 8000.0,
            'material_label': '316L stainless steel',
            'conditions': req_m2['conditions'],
        },
        ('C1', 'C2'),
    )
    obj_mass, _ = po.evaluate_parametric_observation(summaries, req_mass)
    assert obj_mass['core_mass_kg'] == pytest.approx(obj_m2['core_mass_kg'] * (8000.0 / 7900.0), rel=1e-12)
    y_mass = po.parametric_model_observation(obj_mass, req_mass)
    assert y_mass[0] == pytest.approx(-obj_mass['core_mass_kg'], rel=1e-12)
    assert y_mass[1:] == pytest.approx([-0.20, -0.20, -0.10], rel=1e-12)

    req_vol = po.validate_parametric_requirements(
        {'objective_mode': 'min_volume', 'conditions': req_m2['conditions']},
        ('C1', 'C2'),
    )
    obj_vol, _ = po.evaluate_parametric_observation(summaries, req_vol)
    y_vol = po.parametric_model_observation(obj_vol, req_vol)
    assert y_vol[0] == pytest.approx(-0.25, rel=1e-12)


def test_multi_condition_retains_full_eligibility_scope_and_df_application_before_release(
    tmp_path: Path, monkeypatch,
):
    """multi_condition retains eligibility, scope, claims, and df_application for completed and failed rows."""
    fake_lib = tmp_path / '_fake_solver.pyd'
    fake_lib.write_bytes(b'fake')
    cfg = _air_air_3d_config(tpms='Gyroid', df_mode='experimental', Lz_m=0.48, L_cell_mm=6.0, t_wall_mm=0.4, grid=(8, 6, 6))
    conditions = [('C1', cfg, 0.877528, 1.211560)]

    # 1. Prepared-but-failed row (solve raises ChokedFlowError after prepare_fixed_mass_flow_case succeeds).
    def _fail_solve(case, config, directory, control, update, checkpoint_file=None, pause_check=None):
        update(stage='solve')
        raise ChokedFlowError('simulated choke during solve')

    monkeypatch.setattr(multi_condition, '_solve_condition', _fail_solve)
    out_fail = tmp_path / 'batch_prepared_failed'
    res_fail = multi_condition.evaluate_compact_condition_batch(
        conditions,
        output_dir=out_fail,
        control=RunControl(backend='cpp', native_library=str(fake_lib), cpu_threads=1),
        workers=1,
        allow_df_speed_admission=True,
        allow_calibration_transfer=True,
    )
    assert res_fail['status'] == 'failed'
    saved_fail = json.loads((out_fail / 'batch.json').read_text(encoding='utf-8'))
    row_fail = saved_fail['conditions'][0]
    assert row_fail['status'] == 'failed'
    assert row_fail['failure_kind'] == 'choked_flow'
    assert row_fail['df_mode'] == 'experimental'
    assert row_fail['df_application']['A']['campaign'] == 'shanghai-air-straight-3d-20260401-v3'
    assert row_fail['df_application']['A']['geometry_application'] == 'gyroid-air-geometry-transfer'
    assert row_fail['drag_sources']['A']['scope'] == 'HX-effective'
    assert row_fail['eligibility']['formal_eligible'] is False
    assert row_fail['eligibility']['exploration_eligible'] is False
    assert row_fail['eligibility']['drag_sources']['A']['campaign'] == 'shanghai-air-straight-3d-20260401-v3'
    assert row_fail['scope']['experimental_validation'] == 'not_established'
    assert row_fail['resolved_inlet_u_mps']['A'] > 0.0

    # 2. Completed row retains full eligibility, scope, claims, and df_application in batch.json and summaries.
    def _ok_solve(case, config, directory, control, update, checkpoint_file=None, pause_check=None):
        run_dir = directory / 'run'
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / 'results.h5').write_bytes(b'stub')
        update(stage='postprocess', result_file=f'{directory.name}/run/results.h5')
        qual = {
            'definition': 'result_qualification_v1',
            'source_result_id': 'res-ok',
            'design': {
                'status': 'rejected',
                'eligible': False,
                'reasons': ['calibration_transfer', 'speed_extrapolation'],
                'requirements': {
                    'execution': True, 'convergence': True, 'physical': True,
                    'applicability': True, 'metrics': True, 'model_scope': True, 'full_solve': True,
                },
            },
            'optimization': {
                'status': 'failed',
                'passed': False,
                'reasons': ['calibration_transfer', 'speed_extrapolation'],
                'deferred': [],
            },
            'model_scope': {'passed': True},
            'applicability': {
                'passed': True,
                'checks': [
                    {
                        'group': 'inlet', 'side': side, 'quantity': 'inlet u',
                        'source': ['df-experimental', 'air', 'Gyroid'],
                        'status': 'outside_limit', 'within_limit': False,
                    }
                    for side in ('A', 'B')
                ],
            },
        }
        inlet_rows = [
            {
                'captured': True, 'side': side, 'source': ['df-experimental', 'air', 'Gyroid'],
                'quantity': 'inlet u', 'unit': 'm/s', 'shape': [1],
                'bounds': [8.009702850800005, 22.44565081891314],
                'minimum': [float(case.parameters['u_' + side]), [0]],
                'maximum': [float(case.parameters['u_' + side]), [0]],
                'low': 1, 'high': 0, 'size': 1, 'nonfinite': 0,
            }
            for side in ('A', 'B')
        ]
        field = FieldResult(
            case_id=case.case_id,
            result_id='res-ok',
            backend_id='cpp',
            grid=case.grid,
            fields={},
            run_status={'execution': 'completed', 'converged': True},
            model_refs=case.model_refs,
            metadata={
                'dimension': 3,
                'quantity_basis': 'total',
                'mode': 'full',
                'thermal_mode': 'model_h',
                'design_mode': 'uniform',
                'parameters': case.parameters,
                'df_metadata': {'mode': 'experimental', 'A': case.parameters['df_application']['A'], 'B': case.parameters['df_application']['B']},
                'applicability_evidence': {
                    'version': 'applicability_evidence_v1',
                    'inlet': inlet_rows,
                    'final': [],
                },
            },
        )
        perf = PerformanceResult(
            result_id='perf-ok',
            source_result_id='res-ok',
            metrics={
                'Q': _metric('Q', 85_000.0, 'W'),
                'Q_A': _metric('Q_A', 85_000.0, 'W'),
                'Q_B': _metric('Q_B', -85_000.0, 'W'),
                'dP_A': _metric('dP_A', 49_000.0, 'Pa'),
                'dP_B': _metric('dP_B', 22_000.0, 'Pa'),
            },
            qualification=qual,
        )
        return field, perf

    monkeypatch.setattr(multi_condition, '_solve_condition', _ok_solve)
    from tm1.postprocess import api as post_api
    monkeypatch.setattr(
        post_api, 'evaluate_applicability', lambda field: {
            'passed': False,
            'missing': [],
            'checks': {
                'inlet': [
                    {
                        'side': side, 'quantity': 'inlet u',
                        'source': ['df-experimental', 'air', 'Gyroid'],
                        'status': 'outside_limit', 'within_limit': False,
                        'bounds': [8.009702850800005, 22.44565081891314],
                        'allowed_bounds': [7.208732565720005, 24.690215900804455],
                        'minimum': [float(field.metadata['parameters']['u_' + side]), [0]],
                        'maximum': [float(field.metadata['parameters']['u_' + side]), [0]],
                    }
                    for side in ('A', 'B')
                ],
                'final': [],
            },
        },
    )
    monkeypatch.setattr(
        post_api, 'evaluate_qualification', lambda field, metrics: {
            'definition': 'result_qualification_v1',
            'source_result_id': field.result_id,
            'design': {
                'status': 'rejected',
                'eligible': False,
                'reasons': ['calibration_transfer', 'speed_extrapolation'],
                'requirements': {
                    'execution': True, 'convergence': True, 'physical': True,
                    'applicability': False, 'metrics': True, 'model_scope': True, 'full_solve': True,
                },
            },
            'optimization': {
                'status': 'failed',
                'passed': False,
                'reasons': ['applicability', 'calibration_transfer', 'speed_extrapolation'],
                'deferred': [],
            },
            'model_scope': {'passed': True},
            'applicability': {
                'passed': False,
                'checks': [
                    {
                        'group': 'inlet', 'side': side, 'quantity': 'inlet u',
                        'source': ['df-experimental', 'air', 'Gyroid'],
                        'status': 'outside_limit', 'within_limit': False,
                    }
                    for side in ('A', 'B')
                ],
            },
        },
    )

    out_ok = tmp_path / 'batch_completed_transfer'
    res_ok = multi_condition.evaluate_compact_condition_batch(
        conditions,
        output_dir=out_ok,
        control=RunControl(backend='cpp', native_library=str(fake_lib), cpu_threads=1),
        workers=1,
        allow_df_speed_admission=True,
        allow_calibration_transfer=True,
    )
    assert res_ok['status'] == 'completed'
    summary = res_ok['summaries']['C1']
    assert summary['df_application']['A']['campaign'] == 'shanghai-air-straight-3d-20260401-v3'
    assert summary['eligibility']['formal_eligible'] is False
    assert summary['eligibility']['exploration_eligible'] is True
    assert 'air_geometry_transfer' in summary['eligibility']['exceptions_used']
    assert 'size_transfer' in summary['eligibility']['exceptions_used']
    assert 'df_speed_admission' in summary['eligibility']['exceptions_used']
    assert summary['scope']['model_scope'] == {'passed': True}
    assert summary['scope']['experimental_validation'] == 'not_established'

    saved_ok = json.loads((out_ok / 'batch.json').read_text(encoding='utf-8'))
    assert saved_ok['conditions'][0]['eligibility'] == summary['eligibility']
    assert saved_ok['conditions'][0]['df_application'] == summary['df_application']
    assert saved_ok['conditions'][0]['scope'] == summary['scope']

    # 3. Qualification-rejected row (1c OFF) still retains full eligibility, scope, and df_application before field release.
    out_rej = tmp_path / 'batch_qual_rejected'
    res_rej = multi_condition.evaluate_compact_condition_batch(
        conditions,
        output_dir=out_rej,
        control=RunControl(backend='cpp', native_library=str(fake_lib), cpu_threads=1),
        workers=1,
        allow_df_speed_admission=False,
        allow_calibration_transfer=True,
    )
    assert res_rej['status'] == 'failed'
    saved_rej = json.loads((out_rej / 'batch.json').read_text(encoding='utf-8'))
    row_rej = saved_rej['conditions'][0]
    assert row_rej['status'] == 'failed'
    assert row_rej['failure_kind'] == 'applicability'
    assert row_rej['df_application']['A']['campaign'] == 'shanghai-air-straight-3d-20260401-v3'
    assert row_rej['eligibility']['formal_eligible'] is False
    assert row_rej['eligibility']['exploration_eligible'] is False
    assert row_rej['eligibility']['drag_sources']['A']['scope'] == 'HX-effective'
    assert row_rej['scope']['model_scope'] == {'passed': True}


def test_r1_01_sco2_vs_plain_co2_core_mass_matches_native_preparation():
    """R1-01: sCO2 uses tpms_geometry while plain CO2 uses co2_correlations, matching native preparation."""
    from tm1.preprocess.api import prepare_case

    cfg_sco2 = _air_air_3d_config(
        tpms='Gyroid', df_mode='cfd_smooth',
        L_dom_m=0.06, H_dom_m=0.03, Lz_m=0.03,
        L_cell_mm=7.0, t_wall_mm=0.6, grid=(8, 6, 4),
        fluid_a='sco2', fluid_b='water',
        T_in_a=450.0, T_in_b=310.0, P_in_a=8_500_000.0, P_in_b=200_000.0,
    )
    cfg_co2 = _air_air_3d_config(
        tpms='Gyroid', df_mode='cfd_smooth',
        L_dom_m=0.06, H_dom_m=0.03, Lz_m=0.03,
        L_cell_mm=7.0, t_wall_mm=0.6, grid=(8, 6, 4),
        fluid_a='co2', fluid_b='water',
        T_in_a=450.0, T_in_b=310.0, P_in_a=8_500_000.0, P_in_b=200_000.0,
    )
    prep_sco2 = prepare_case(cfg_sco2, case_id='r1-01-sco2')
    prep_co2 = prepare_case(cfg_co2, case_id='r1-01-co2')
    vol = 0.06 * 0.03 * 0.03
    ref_eps_sco2 = float(prep_sco2.design_fields['eps_arr'].flat[0])
    ref_eps_co2 = float(prep_co2.design_fields['eps_arr'].flat[0])
    ref_mass_sco2 = (1.0 - ref_eps_sco2) * 7900.0 * vol
    ref_mass_co2 = (1.0 - ref_eps_co2) * 7900.0 * vol
    assert ref_mass_co2 < 0.11225 < ref_mass_sco2

    # Pre-screen at M_max_kg = 0.11225 MUST reject sCO2 and accept plain CO2.
    space_sco2 = ps.build_parametric_space(
        [('C1', cfg_sco2, 0.01, 0.01)],
        variables=('L_dom_m', 'H_dom_m'),
        bounds=((0.04, 0.10), (0.02, 0.05)),
        M_max_kg=0.11225,
    )
    res_sco2 = space_sco2.check_analytic_feasibility([0.06, 0.03])
    assert res_sco2['core_mass_kg'] == pytest.approx(ref_mass_sco2, rel=1e-13)
    assert res_sco2['feasible'] is False
    assert any('exceeds_M_max_kg' in r for r in res_sco2['reasons'])

    space_co2 = ps.build_parametric_space(
        [('C1', cfg_co2, 0.01, 0.01)],
        variables=('L_dom_m', 'H_dom_m'),
        bounds=((0.04, 0.10), (0.02, 0.05)),
        M_max_kg=0.11225,
    )
    res_co2 = space_co2.check_analytic_feasibility([0.06, 0.03])
    assert res_co2['core_mass_kg'] == pytest.approx(ref_mass_co2, rel=1e-13)
    assert res_co2['feasible'] is True

    # Observation evaluation (both snapshot and explicit design_geometry paths) MUST agree.
    req = {
        'objective_mode': 'min_mass',
        'M_max_kg': 0.11225,
        'conditions': {'C1': {'Q_min_W': 0.01, 'dP_A_max_Pa': 1e8, 'dP_B_max_Pa': 1e8}},
    }
    sum_sco2 = {'C1': _summary_for(cfg_sco2, q_hot_w=10.0, q_cold_uptake_w=10.0, dp_a_pa=100.0, dp_b_pa=100.0)}
    sum_co2 = {'C1': _summary_for(cfg_co2, q_hot_w=10.0, q_cold_uptake_w=10.0, dp_a_pa=100.0, dp_b_pa=100.0)}

    obj_sco2, _ = po.evaluate_parametric_observation(sum_sco2, req)
    assert obj_sco2['epsilon'] == pytest.approx(ref_eps_sco2, rel=1e-13)
    assert obj_sco2['core_mass_kg'] == pytest.approx(ref_mass_sco2, rel=1e-13)
    assert obj_sco2['feasible'] is False

    obj_co2, _ = po.evaluate_parametric_observation(sum_co2, req)
    assert obj_co2['epsilon'] == pytest.approx(ref_eps_co2, rel=1e-13)
    assert obj_co2['core_mass_kg'] == pytest.approx(ref_mass_co2, rel=1e-13)
    assert obj_co2['feasible'] is True

    # Multi-condition observation MUST reject inconsistent geometry or fluid models across conditions.
    req_2 = {
        'objective_mode': 'min_mass',
        'conditions': {
            'C1': {'Q_min_W': 0.01, 'dP_A_max_Pa': 1e8, 'dP_B_max_Pa': 1e8},
            'C2': {'Q_min_W': 0.01, 'dP_A_max_Pa': 1e8, 'dP_B_max_Pa': 1e8},
        },
    }
    with pytest.raises(ValueError, match='disagrees'):
        po.evaluate_parametric_observation({'C1': sum_sco2['C1'], 'C2': sum_co2['C1']}, req_2)


def test_r1_02_second_transverse_port_axis_and_mask_degeneration():
    """R1-02: Both transverse port axes check min width & >=2 cells; full mask distinguishes partial overlaps and degeneration."""
    from tm1.cpp_interface import _native_grid

    cfg = _air_air_3d_config(
        tpms='Gyroid', df_mode='cfd_smooth',
        L_dom_m=0.06, H_dom_m=0.03, Lz_m=0.03,
        L_cell_mm=7.0, t_wall_mm=0.6, grid=(8, 6, 4),
    )

    def _space_with_out_z(out_z_ctr_frac: float, out_z_w_frac: float) -> ps.ParametricSpace:
        return ps.build_parametric_space(
            [('C1', cfg, 0.0053, 0.0145)],
            variables=('L_dom_m', 'H_dom_m'),
            bounds=((0.04, 0.10), (0.02, 0.05)),
            port_template={
                'kind': 'partial_template',
                'side_B': {
                    'dir': 3,
                    'out_z_ctr_frac': out_z_ctr_frac,
                    'out_z_w_frac': out_z_w_frac,
                },
            },
        )

    # Negative 1: 0.10 -> 3 mm (< 5 mm) and 8 x 1 native mask (overlap 0.4 on single z-cell).
    res_010 = _space_with_out_z(0.375, 0.10).check_analytic_feasibility([0.06, 0.03])
    assert res_010['feasible'] is False
    assert any('port_z_below_min_width' in r for r in res_010['reasons'])
    assert any('discrete_port_span_lt2:B_outlet_cross2(1 < 2)' in r for r in res_010['reasons'])
    assert res_010['port_mask_spans']['B']['outlet_cross1_cells'] == 8
    assert res_010['port_mask_spans']['B']['outlet_cross2_cells'] == 1

    # Negative 2: 0.20 -> 6 mm (>= 5 mm) but still 8 x 1 native mask (overlap 0.8 on single z-cell).
    res_020 = _space_with_out_z(0.375, 0.20).check_analytic_feasibility([0.06, 0.03])
    assert res_020['feasible'] is False
    assert not any('port_z_below_min_width' in r for r in res_020['reasons'])
    assert any('discrete_port_span_lt2:B_outlet_cross2(1 < 2)' in r for r in res_020['reasons'])

    # Independent native partial_masks check: 0.4 vs 0.8 have same support (8x1) but different full mask!
    dx = np.full(8, 0.06 / 8.0)
    dz = np.full(4, 0.03 / 4.0)
    _, out_m1 = _native_grid.partial_masks(
        {'dir': 3, 'in_ctr': 0.03, 'in_w': 0.06, 'out_ctr': 0.03, 'out_w': 0.06,
         'in_z_ctr': 0.015, 'in_z_w': 0.03, 'out_z_ctr': 0.375 * 0.03, 'out_z_w': 0.10 * 0.03},
        dx, dz, 4,
    )
    _, out_m2 = _native_grid.partial_masks(
        {'dir': 3, 'in_ctr': 0.03, 'in_w': 0.06, 'out_ctr': 0.03, 'out_w': 0.06,
         'in_z_ctr': 0.015, 'in_z_w': 0.03, 'out_z_ctr': 0.375 * 0.03, 'out_z_w': 0.20 * 0.03},
        dx, dz, 4,
    )
    assert np.isclose(out_m1.max(), 0.4, rtol=1e-12)
    assert np.isclose(out_m2.max(), 0.8, rtol=1e-12)
    assert res_010['port_mask_support_signature'] == res_020['port_mask_support_signature']
    assert res_010['port_mask_signature'] != res_020['port_mask_signature']

    # Positive 2-axis partial port: 0.60 -> 18 mm, spans 4 z-cells (>= 2 on both axes).
    res_ok = _space_with_out_z(0.50, 0.60).check_analytic_feasibility([0.06, 0.03])
    assert res_ok['feasible'] is True
    assert res_ok['port_mask_spans']['B']['outlet_cross1_cells'] == 8
    assert res_ok['port_mask_spans']['B']['outlet_cross2_cells'] >= 2

    # R2-01: Identical port ratios across different domain sizes MUST NOT trigger degeneration.
    import math
    space_port = ps.build_parametric_space(
        [('C1', cfg, 0.0053, 0.0145)],
        variables=('L_dom_m', 'w_frac'),
        bounds=((0.04, 0.10), (0.30, 0.60)),
        port_template={'kind': 'partial_template', 'side_B': {'dir': 3, 'in_ctr_frac': 0.5, 'out_ctr_frac': 0.5, 'in_w_frac': 0.4, 'out_w_frac': 0.4}},
    )
    res_51 = space_port.check_analytic_feasibility([0.051, 0.4])
    res_56 = space_port.check_analytic_feasibility(
        [0.056, 0.4],
        observed_port_masks=[(res_51['port_fraction_state'], res_51['port_mask_signature'])],
    )
    assert res_51['feasible'] is True
    assert res_56['feasible'] is True
    assert res_51['port_fraction_state'] == res_56['port_fraction_state']
    same_ratio_diff_len = space_port.check_port_mask_degeneration([0.051, 0.4], [0.056, 0.4])
    assert same_ratio_diff_len['ports_differ'] is False
    assert same_ratio_diff_len['same_full_mask'] is True
    assert same_ratio_diff_len['degenerate'] is False

    # Frozen-port space varying (L_dom_m, H_dom_m) MUST also keep both sizes feasible.
    space_frozen_port = ps.build_parametric_space(
        [('C1', cfg, 0.0053, 0.0145)],
        variables=('L_dom_m', 'H_dom_m'),
        bounds=((0.04, 0.10), (0.02, 0.05)),
        port_template={'kind': 'partial_template', 'side_B': {'dir': 3, 'in_ctr_frac': 0.5, 'out_ctr_frac': 0.5, 'in_w_frac': 0.4, 'out_w_frac': 0.4}},
    )
    f_51 = space_frozen_port.check_analytic_feasibility([0.051, 0.03])
    f_56 = space_frozen_port.check_analytic_feasibility(
        [0.056, 0.03],
        observed_port_masks=[(f_51['port_fraction_state'], f_51['port_mask_signature'])],
    )
    assert f_51['feasible'] is True and f_56['feasible'] is True

    # Distinct port widths with genuinely different native masks are non-degenerate.
    non_deg = space_port.check_port_mask_degeneration([0.06, 0.35], [0.06, 0.45])
    assert non_deg['ports_differ'] is True
    assert non_deg['same_full_mask'] is False
    assert non_deg['degenerate'] is False

    # Real identical-mask degeneration control: at L=0.053 m, w_frac=0.4 vs nextafter(0.4, 1.0)
    # have distinct port fractions yet produce bit-identical native partial_masks.
    w_next = math.nextafter(0.4, 1.0)
    dx_53 = np.full(8, 0.053 / 8.0)
    in_m_base, out_m_base = _native_grid.partial_masks(
        {'dir': 3, 'in_ctr': 0.5 * 0.053, 'in_w': 0.4 * 0.053,
         'out_ctr': 0.5 * 0.053, 'out_w': 0.4 * 0.053,
         'in_z_ctr': 0.015, 'in_z_w': 0.03, 'out_z_ctr': 0.015, 'out_z_w': 0.03},
        dx_53, dz, 4,
    )
    in_m_next, out_m_next = _native_grid.partial_masks(
        {'dir': 3, 'in_ctr': 0.5 * 0.053, 'in_w': w_next * 0.053,
         'out_ctr': 0.5 * 0.053, 'out_w': w_next * 0.053,
         'in_z_ctr': 0.015, 'in_z_w': 0.03, 'out_z_ctr': 0.015, 'out_z_w': 0.03},
        dx_53, dz, 4,
    )
    assert np.array_equal(in_m_base, in_m_next) and np.array_equal(out_m_base, out_m_next)

    deg = space_port.check_port_mask_degeneration([0.053, 0.4], [0.053, w_next])
    assert deg['ports_differ'] is True
    assert deg['same_full_mask'] is True
    assert deg['degenerate'] is True

    res_53 = space_port.check_analytic_feasibility([0.053, 0.4])
    res_53_deg = space_port.check_analytic_feasibility(
        [0.053, w_next],
        observed_port_masks=[(res_53['port_fraction_state'], res_53['port_mask_signature'])],
    )
    assert res_53['feasible'] is True
    assert res_53_deg['feasible'] is False
    assert any('port_mask_degenerate' in r for r in res_53_deg['reasons'])


def test_r1_03_solve_failure_retains_prepared_transfer_extrapolation_and_ranges_serial_parallel_resume(
    tmp_path: Path, monkeypatch,
):
    """R1-03: Solve failure retains prepared transfer/extrapolation flags and ranges in serial, parallel, and resumed batches."""
    import concurrent.futures
    from tm1.postprocess.verification_policy import detect_transfer_and_extrapolation_flags

    fake_lib = tmp_path / '_fake_solver.pyd'
    fake_lib.write_bytes(b'fake')
    cfg = _air_air_3d_config(
        tpms='Gyroid', df_mode='experimental',
        L_dom_m=1.0, H_dom_m=0.5, Lz_m=0.48,
        L_cell_mm=6.0, t_wall_mm=0.4, grid=(8, 6, 6),
    )
    conditions = [('C1', cfg, 0.877528, 1.211560)]

    # Independent reference directly from native prepare_fixed_mass_flow_case.
    prepared = prepare_fixed_mass_flow_case(cfg, mass_flow_A_kg_s=0.877528, mass_flow_B_kg_s=1.211560, case_id='ref-r1-03')
    ref_el = detect_transfer_and_extrapolation_flags({'parameters': prepared.parameters}, {}, {}, {})
    assert len(ref_el['transfer_flags']) == 4
    assert len(ref_el['extrapolation_flags']) == 2

    def _fail_solve(case, config, directory, control, update, checkpoint_file=None, pause_check=None):
        update(stage='solve')
        raise ChokedFlowError('simulated choke during solve')

    monkeypatch.setattr(multi_condition, '_solve_condition', _fail_solve)

    # 1. Serial path (workers=1).
    out_serial = tmp_path / 'serial_fail'
    res_serial = multi_condition.evaluate_compact_condition_batch(
        conditions, output_dir=out_serial,
        control=RunControl(backend='cpp', native_library=str(fake_lib), cpu_threads=1),
        workers=1, allow_df_speed_admission=True, allow_calibration_transfer=True,
    )
    assert res_serial['status'] == 'failed'

    # 2. Resume saved failed batch (keep_failed=True).
    res_resumed = multi_condition.evaluate_compact_condition_batch(
        conditions, output_dir=out_serial,
        control=RunControl(backend='cpp', native_library=str(fake_lib), cpu_threads=1),
        workers=1, resume_saved=True, allow_df_speed_admission=True, allow_calibration_transfer=True,
    )
    assert res_resumed['status'] == 'failed'

    # 3. Parallel path (workers=2): execute _run_native_condition + run_parallel parent merge in-process.
    class _SyncFuture:
        def __init__(self, fn, args, kwargs):
            self._fn, self._args, self._kwargs = fn, args, kwargs
            self._done = False
            self._val = None
            self._exc = None
            try:
                self._val = fn(*args, **kwargs)
            except BaseException as exc:  # pragma: no cover
                self._exc = exc
            self._done = True

        def result(self):
            if self._exc is not None:
                raise self._exc
            return self._val

        def cancel(self):
            return False

    class _SyncPool:
        def __init__(self, *args, initializer=None, initargs=(), **kwargs):
            import threading
            from types import SimpleNamespace
            self._shutdown_lock = threading.Lock()
            self._processes = {}
            self._executor_manager_thread_wakeup = SimpleNamespace(wakeup=lambda: None)
            if initializer is not None:
                initializer(*initargs)

        def submit(self, fn, *args, **kwargs):
            return _SyncFuture(fn, args, kwargs)

        def shutdown(self, wait=True, cancel_futures=False):
            pass

    monkeypatch.setattr(concurrent.futures, 'ProcessPoolExecutor', _SyncPool)
    monkeypatch.setattr(concurrent.futures, 'wait', lambda futs, **kw: (set(futs), set()))
    monkeypatch.setattr(multi_condition, 'register_runtime_snapshot', lambda lib: None)
    out_parallel = tmp_path / 'parallel_fail'
    res_parallel = multi_condition.evaluate_compact_condition_batch(
        [('C1', cfg, 0.877528, 1.211560), ('C2', cfg, 0.877528, 1.211560)],
        output_dir=out_parallel,
        control=RunControl(backend='cpp', native_library=str(fake_lib), cpu_threads=2),
        workers=2, allow_df_speed_admission=True, allow_calibration_transfer=True,
    )
    assert res_parallel['status'] == 'failed'

    for label, row in (
        ('serial', json.loads((out_serial / 'batch.json').read_text(encoding='utf-8'))['conditions'][0]),
        ('resumed', res_resumed['conditions'][0]),
        ('parallel', json.loads((out_parallel / 'batch.json').read_text(encoding='utf-8'))['conditions'][0]),
    ):
        assert row['status'] == 'failed', label
        assert row['failure_kind'] == 'choked_flow', label
        assert row['eligibility']['formal_eligible'] is False, label
        assert row['eligibility']['exploration_eligible'] is False, label
        assert row['eligibility']['transfer_flags'] == [
            'A:size_transfer',
            'A:geometry_extrapolation',
            'B:size_transfer',
            'B:geometry_extrapolation',
        ], label
        assert row['eligibility']['transfer_flags'] == ref_el['transfer_flags'], label
        assert row['eligibility']['transfer_sources'] == ref_el['transfer_sources'], label
        assert row['eligibility']['extrapolation_flags'] == [
            'A:df_velocity_extrapolated',
            'B:df_velocity_extrapolated',
        ], label
        assert row['eligibility']['extrapolation_flags'] == ref_el['extrapolation_flags'], label
        assert row['eligibility']['low_re_heat_share'] == {'A': None, 'B': None}, label
        assert row['scope']['extrapolated'] is True, label
        assert len(row['scope']['ranges']) > 0, label
        assert any(r['quantity'] == 'inlet u' and r['status'] == 'outside_limit' for r in row['scope']['ranges']), label


def test_r1_04_per_side_drag_sources_consistent_for_co2_and_real_prepared_cross_rule_reject(
    tmp_path: Path, monkeypatch,
):
    """R1-04: Plain CO2 keeps CO2-user-fixed from space through prepared/completed rows; real prepared smooth vs exp fails consistency."""
    from tm1.physical_models import co2_correlations
    from tm1.postprocess.verification_policy import known_side_source_key

    # 1. Plain CO2 + water under cfd_smooth: space, prepared row, and completed field evidence MUST agree.
    cfg_co2 = _air_air_3d_config(
        tpms='Gyroid', df_mode='cfd_smooth',
        L_dom_m=0.06, H_dom_m=0.03, Lz_m=0.03,
        L_cell_mm=7.0, t_wall_mm=0.6, grid=(8, 6, 4),
        fluid_a='co2', fluid_b='water',
        T_in_a=450.0, T_in_b=310.0, P_in_a=8_500_000.0, P_in_b=200_000.0,
    )
    space_co2 = ps.build_parametric_space(
        [('C1', cfg_co2, 0.01, 0.01)],
        variables=('L_dom_m', 'H_dom_m'),
        bounds=((0.04, 0.10), (0.02, 0.05)),
    )
    prep_co2 = prepare_fixed_mass_flow_case(cfg_co2, mass_flow_A_kg_s=0.01, mass_flow_B_kg_s=0.01, case_id='r1-04-co2')
    prep_ev = multi_condition._prepared_df_evidence(prep_co2, cfg_co2)
    field_co2 = FieldResult(
        case_id=prep_co2.case_id,
        result_id='res-co2',
        backend_id='cpp',
        grid=prep_co2.grid,
        fields={},
        run_status={'execution': 'completed', 'converged': True},
        model_refs=prep_co2.model_refs,
        metadata={'parameters': prep_co2.parameters, 'dimension': 3, 'quantity_basis': 'total', 'mode': 'full'},
    )
    comp_ev = multi_condition._field_evidence_before_release(
        field_co2, {}, None, fallback_df_application=prep_ev['df_application'], fallback_df_mode='cfd_smooth',
    )

    exp_key_a = ('cfd_smooth', co2_correlations.APPLICATION_VERSION, 'CO2-user-fixed')
    exp_key_b = ('cfd_smooth', 'water-sco2-cfd-fixed-v2', 'CFD-smooth-wall')
    for src in (space_co2.drag_basis['sides'], prep_ev['drag_sources'], comp_ev['drag_sources']):
        assert known_side_source_key(src['A']) == exp_key_a
        assert known_side_source_key(src['B']) == exp_key_b
        assert src['A']['scale_K'] == pytest.approx(0.4)
        assert src['A']['scale_F'] == pytest.approx(2.5)

    # 2. Real prepared solve-failure rows: smooth air vs experimental air HX MUST reject consistency (no hand-filled keys!).
    fake_lib = tmp_path / '_fake_solver.pyd'
    fake_lib.write_bytes(b'fake')

    def _fail_solve(case, config, directory, control, update, checkpoint_file=None, pause_check=None):
        update(stage='solve')
        raise ChokedFlowError('simulated choke')

    monkeypatch.setattr(multi_condition, '_solve_condition', _fail_solve)
    cfg_smooth = _air_air_3d_config(tpms='Gyroid', df_mode='cfd_smooth', grid=(8, 6, 6), Lz_m=0.48)
    cfg_exp = _air_air_3d_config(tpms='Gyroid', df_mode='experimental', grid=(8, 6, 6), Lz_m=0.48)
    res_smooth = multi_condition.evaluate_compact_condition_batch(
        [('C1', cfg_smooth, 0.877528, 1.211560)],
        output_dir=tmp_path / 'smooth_fail',
        control=RunControl(backend='cpp', native_library=str(fake_lib), cpu_threads=1),
        workers=1,
    )
    res_exp = multi_condition.evaluate_compact_condition_batch(
        [('C1', cfg_exp, 0.877528, 1.211560)],
        output_dir=tmp_path / 'exp_fail',
        control=RunControl(backend='cpp', native_library=str(fake_lib), cpu_threads=1),
        workers=1,
    )
    row_smooth = res_smooth['conditions'][0]
    row_exp = res_exp['conditions'][0]
    assert known_side_source_key(row_smooth['drag_sources']['A']) == ('cfd_smooth', 'water-sco2-cfd-fixed-v2', 'CFD-smooth-wall')
    assert known_side_source_key(row_exp['drag_sources']['A']) == ('experimental', 'shanghai-air-straight-3d-20260401-v3', 'HX-effective')
    consistency = ps.check_study_drag_basis_consistency([row_smooth, row_exp])
    assert consistency['consistent'] is False


def test_r1_06_bo_requires_native_q_a_energy_imbalance_and_normalizes_raw_requirements():
    """R1-06 & schema normalization: BO rejects missing Q_A or missing/stale energy_imbalance_rel, and normalizes raw requirements."""
    cfg = _air_air_3d_config(df_mode='cfd_smooth', L_dom_m=1.0, H_dom_m=0.5, Lz_m=0.5)
    raw_req = {
        'objective_mode': 'pareto_q_dp',
        'conditions': {
            'C1': {'Q_min_W': 950.0, 'dP_A_max_Pa': 100.0, 'dP_B_max_Pa': 100.0},
        },
    }
    validated_req = po.validate_parametric_requirements(raw_req, ('C1',))

    # Raw requirements without has_q_min MUST match validated requirements across all entry points.
    assert po.parametric_model_schema(raw_req) == po.parametric_model_schema(validated_req)
    assert po.parametric_reference_point(raw_req) == [0.95, -1.05]
    assert po.extra_constraint_keys(raw_req) == po.extra_constraint_keys(validated_req)
    schema = po.parametric_model_schema(raw_req)
    assert schema['has_q_min'] is True
    assert any(d['formula'] == '1.0 - Z[..., 0]' for d in schema['derived_constraints'])

    # Missing Q_A (even when unsigned Q and signed Q_B exist) MUST raise.
    base_summary = _summary_for(cfg, q_hot_w=1000.0, q_cold_uptake_w=1000.0, dp_a_pa=50.0, dp_b_pa=20.0)
    no_qa_metrics = {k: v for k, v in base_summary['performance'].metrics.items() if k != 'Q_A'}
    no_qa_summary = {
        **base_summary,
        'performance': PerformanceResult(
            result_id='p-no-qa', source_result_id='res-1', metrics=no_qa_metrics,
            qualification=base_summary['performance'].qualification,
        ),
    }
    with pytest.raises(ValueError, match='Q_A'):
        po.evaluate_parametric_observation({'C1': no_qa_summary}, raw_req)

    # Missing energy_imbalance_rel MUST raise.
    no_imb_metrics = {k: v for k, v in base_summary['performance'].metrics.items() if k != 'energy_imbalance_rel'}
    no_imb_summary = {
        **base_summary,
        'performance': PerformanceResult(
            result_id='p-no-imb', source_result_id='res-1', metrics=no_imb_metrics,
            qualification=base_summary['performance'].qualification,
        ),
    }
    with pytest.raises(ValueError, match='energy_imbalance_rel'):
        po.evaluate_parametric_observation({'C1': no_imb_summary}, raw_req)

    # Stale definition_version on energy_imbalance_rel MUST raise.
    stale_imb_metrics = dict(base_summary['performance'].metrics)
    stale_imb_metrics['energy_imbalance_rel'] = MetricValue(
        1e-5, MetricSpec('energy_imbalance_rel', '1', 'v0'), 'available', '',
    )
    stale_imb_summary = {
        **base_summary,
        'performance': PerformanceResult(
            result_id='p-stale-imb', source_result_id='res-1', metrics=stale_imb_metrics,
            qualification=base_summary['performance'].qualification,
        ),
    }
    with pytest.raises(ValueError, match='energy_imbalance_rel'):
        po.evaluate_parametric_observation({'C1': stale_imb_summary}, raw_req)

    # Wrong unit on energy_imbalance_rel MUST raise even with current version.
    from types import SimpleNamespace
    bad_unit_metrics = dict(base_summary['performance'].metrics)
    bad_unit_metrics['energy_imbalance_rel'] = SimpleNamespace(
        value=1e-5,
        status='available',
        spec=SimpleNamespace(
            name='energy_imbalance_rel', unit='%',
            definition_version=full_metric_version('energy_imbalance_rel'),
        ),
    )
    bad_unit_summary = {
        **base_summary,
        'performance': SimpleNamespace(metrics=bad_unit_metrics),
    }
    with pytest.raises(ValueError, match='energy_imbalance_rel'):
        po.evaluate_parametric_observation({'C1': bad_unit_summary}, raw_req)

    # Complete valid observation works with raw_req in parametric_model_observation too.
    obj, checks = po.evaluate_parametric_observation({'C1': base_summary}, raw_req)
    assert checks['C1']['energy_imbalance_rel'] == pytest.approx(1e-5)
    assert po.parametric_model_observation(obj, raw_req) == po.parametric_model_observation(obj, validated_req)


def test_fixed_envelope_5_variable_space_passes_analytic_checks():
    """Recommended fixed-envelope 5-variable spaces (F-1 Shanghai, F-2 P-3) pass all analytic checks."""
    from dataclasses import replace
    import itertools

    vars5 = ('L_cell_mm', 't_wall_mm', 'w_frac', 'in_ctr_frac', 'out_ctr_frac')
    bounds5 = ((6.0, 8.0), (0.3, 0.6), (0.18, 0.28), (0.65, 0.85), (0.15, 0.35))
    nominal = [7.0, 0.6, 42.0 / 182.0, 154.0 / 182.0, 28.0 / 182.0]
    port_tpl = {
        'kind': 'partial_template',
        'side_B': {
            'dir': 3,
            'in_ctr_frac': 154.0 / 182.0,
            'out_ctr_frac': 28.0 / 182.0,
            'in_w_frac': 42.0 / 182.0,
            'out_w_frac': 42.0 / 182.0,
        },
    }
    base = ComputeConfig()
    cases = [
        (
            (0.182, 0.042, 0.042),
            (52, 24, 9),
            (2, 12, 24, 12, 2),
            [
                ('G08', (422.06, 192362.0, 300.04, 101973.0), 0.02276915, 0.08603349),
                ('G10', (404.39, 220467.0, 304.04, 103117.0), 0.02732298, 0.10754187),
            ],
        ),
        (
            (1.00, 0.25, 0.25),
            (48, 22, 10),
            (2, 11, 22, 11, 2),
            [
                ('C1_G08_scaled', (422.06, 192362.0, 300.04, 101973.0), 0.347305, 2.962215),
                ('C2_G10_scaled', (404.39, 220467.0, 304.04, 103117.0), 0.415441, 3.275891),
            ],
        ),
    ]
    for (L, H, Lz), (nx, ny, nz), fpx, rows in cases:
        conds = [
            (
                cid,
                ComputeConfig(
                    geometry=GeometryConfig(
                        tpms='Gyroid', L_dom_m=L, H_dom_m=H, Lz_m=Lz,
                        L_cell_mm=7.0, t_wall_mm=0.6, k_s_W_mK=16.0, delta_levelset=0.0,
                    ),
                    fluid_A=FluidConfig(type='air', T_in_K=t_a, P_in_Pa=p_a, u_mps=10.0),
                    fluid_B=FluidConfig(type='water', T_in_K=t_b, P_in_Pa=p_b, u_mps=0.15),
                    solver=SolverConfig(Nx=nx, Ny=ny, Nz=nz),
                    flags=replace(base.flags, port_wall_refine=False, fixed_port_x_cells=fpx),
                    df_mode='experimental',
                ),
                ma,
                mb,
            )
            for cid, (t_a, p_a, t_b, p_b), ma, mb in rows
        ]
        space = ps.build_parametric_space(
            conds,
            variables=vars5,
            bounds=bounds5,
            port_template=port_tpl,
            arrangement='cross',
            allow_low_re_corners=True,
            allow_df_speed_admission=False,
            allow_calibration_transfer=True,
        )
        assert space.dim == 5
        assert space.max_low_re_heat_share == 1.0
        assert space.allow_nu_re_extrapolation is False
        assert space.to_dict()['variables'] == list(vars5)

        nom_chk = space.check_analytic_feasibility(nominal)
        assert nom_chk['feasible'] is True
        assert nom_chk['params']['L_dom_m'] == L
        assert nom_chk['params']['H_dom_m'] == H
        assert nom_chk['params']['Lz_m'] == Lz

        corners = list(itertools.product(*bounds5))
        for corner in corners:
            chk = space.check_analytic_feasibility(corner)
            assert chk['params']['L_dom_m'] == L
            assert chk['params']['H_dom_m'] == H
            assert chk['params']['Lz_m'] == Lz
            assert not any(
                reason.startswith(('port_', 'discrete_', 'coarse_grid_', 'below_min_cells', 'cell_out_of_cfd'))
                for reason in chk['reasons']
            )
            for side in ('A', 'B'):
                spans = chk['port_mask_spans'][side]
                assert spans['inlet_cross1_cells'] >= 2
                assert spans['inlet_cross2_cells'] >= 2
                assert spans['outlet_cross1_cells'] >= 2
                assert spans['outlet_cross2_cells'] >= 2

        batch = np.asarray([nominal, *corners], dtype=np.float64)
        mask = space.screen_candidates(batch)
        expected = np.asarray([space.check_analytic_feasibility(row)['feasible'] for row in batch], dtype=bool)
        assert np.array_equal(mask, expected)
