"""PR 4d automated tests for Layer 1 (L1-a/b/c) pre-screen and water subcooling extraction.

Covers Plan Rev 2.3 section 6 items 1 through 4 without requiring Torch or BoTorch,
so the full suite runs in both the Base and BO environments.
"""
from __future__ import annotations

from dataclasses import replace
import inspect
import math
from types import SimpleNamespace

import numpy as np
import pytest

from tm1.applications.optimization import multi_condition
from tm1.applications.optimization import parametric_fine_check as pfc
from tm1.applications.optimization import parametric_rounding as prnd
from tm1.applications.optimization.parametric_space import (
    PRESCREEN_REJECTION_STAGES,
    ParametricSpace,
    build_parametric_space,
    resolve_preparation_extrap_allow,
)
from tm1.cpp_interface import _native_df, _native_properties
from tm1.data_types.compute_config import (
    ComputeConfig,
    ExtrapPolicy,
    FeatureFlags,
    FluidConfig,
    GeometryConfig,
    PartialBCConfig,
    SolverConfig,
)
from tm1.preprocess.api import prepare_fixed_mass_flow_case


# ---------------------------------------------------------------------------
# Reference study builders
# ---------------------------------------------------------------------------


def _make_config(
    *,
    fluid_a: FluidConfig,
    fluid_b: FluidConfig,
    tpms: str = 'Gyroid',
    L_cell_mm: float = 7.0,
    t_wall_mm: float = 0.6,
    L_dom_m: float = 1.0,
    H_dom_m: float = 0.5,
    Lz_m: float = 0.5,
    Nx: int = 16,
    Ny: int = 8,
    Nz: int = 8,
    df_mode: str = 'cfd_smooth',
    fixed_port_x_cells: tuple[int, ...] | None = None,
    extrap_allow: bool = False,
) -> ComputeConfig:
    return ComputeConfig(
        geometry=GeometryConfig(
            tpms=tpms,
            L_cell_mm=L_cell_mm,
            t_wall_mm=t_wall_mm,
            k_s_W_mK=16.0,
            L_dom_m=L_dom_m,
            H_dom_m=H_dom_m,
            Lz_m=Lz_m,
            delta_levelset=0.0,
        ),
        fluid_A=fluid_a,
        fluid_B=fluid_b,
        bc_A=PartialBCConfig(dir=1),
        bc_B=PartialBCConfig(dir=3),
        solver=SolverConfig(Nx=Nx, Ny=Ny, Nz=Nz),
        flags=FeatureFlags(
            port_wall_refine=False,
            variable_rho_cp=True,
            temp_unit='K',
            fixed_port_x_cells=fixed_port_x_cells,
        ),
        df_mode=df_mode,
        extrap=ExtrapPolicy(allow=extrap_allow),
    )


def _f1_space(*, L_bounds: tuple[float, float] = (4.0, 8.0), out_bounds: tuple[float, float] = (0.15, 0.35)) -> ParametricSpace:
    c1 = _make_config(
        fluid_a=FluidConfig(type='air', T_in_K=422.06, P_in_Pa=192362.0),
        fluid_b=FluidConfig(type='water', T_in_K=300.04, P_in_Pa=101973.0),
        L_dom_m=0.182, H_dom_m=0.042, Lz_m=0.042,
        Nx=52, Ny=24, Nz=9, df_mode='experimental',
        fixed_port_x_cells=(2, 12, 24, 12, 2),
    )
    c2 = _make_config(
        fluid_a=FluidConfig(type='air', T_in_K=404.39, P_in_Pa=220467.0),
        fluid_b=FluidConfig(type='water', T_in_K=304.04, P_in_Pa=103117.0),
        L_dom_m=0.182, H_dom_m=0.042, Lz_m=0.042,
        Nx=52, Ny=24, Nz=9, df_mode='experimental',
        fixed_port_x_cells=(2, 12, 24, 12, 2),
    )
    return build_parametric_space(
        [('G08', c1, 0.02276915, 0.08603349), ('G10', c2, 0.02732298, 0.10754187)],
        variables=('L_cell_mm', 't_wall_mm', 'w_frac', 'in_ctr_frac', 'out_ctr_frac'),
        bounds=(L_bounds, (0.3, 0.6), (0.18, 0.28), (0.65, 0.85), out_bounds),
        port_template={'kind': 'partial_template', 'side_B': {'dir': 3}},
        arrangement='cross',
        allow_calibration_transfer=True,
        allow_low_re_corners=True,
    )


def _f2_space(*, L_bounds: tuple[float, float] = (4.0, 8.0), out_bounds: tuple[float, float] = (0.15, 0.35)) -> ParametricSpace:
    c1 = _make_config(
        fluid_a=FluidConfig(type='air', T_in_K=422.06, P_in_Pa=192362.0),
        fluid_b=FluidConfig(type='water', T_in_K=300.04, P_in_Pa=101973.0),
        L_dom_m=1.0, H_dom_m=0.25, Lz_m=0.25,
        Nx=48, Ny=22, Nz=10, df_mode='experimental',
        fixed_port_x_cells=(2, 11, 22, 11, 2),
    )
    c2 = _make_config(
        fluid_a=FluidConfig(type='air', T_in_K=404.39, P_in_Pa=220467.0),
        fluid_b=FluidConfig(type='water', T_in_K=304.04, P_in_Pa=103117.0),
        L_dom_m=1.0, H_dom_m=0.25, Lz_m=0.25,
        Nx=48, Ny=22, Nz=10, df_mode='experimental',
        fixed_port_x_cells=(2, 11, 22, 11, 2),
    )
    return build_parametric_space(
        [('C1_G08_scaled', c1, 0.347305, 2.962215), ('C2_G10_scaled', c2, 0.415441, 3.275891)],
        variables=('L_cell_mm', 't_wall_mm', 'w_frac', 'in_ctr_frac', 'out_ctr_frac'),
        bounds=(L_bounds, (0.3, 0.6), (0.18, 0.28), (0.65, 0.85), out_bounds),
        port_template={'kind': 'partial_template', 'side_B': {'dir': 3}},
        arrangement='cross',
        allow_calibration_transfer=True,
        allow_low_re_corners=True,
    )


def _p2_space(*, df_mode: str = 'experimental', allow_low_re: bool = True) -> ParametricSpace:
    c1 = _make_config(
        fluid_a=FluidConfig(type='air', T_in_K=422.0, P_in_Pa=192362.0),
        fluid_b=FluidConfig(type='air', T_in_K=322.0, P_in_Pa=101325.0),
        L_dom_m=1.0, H_dom_m=0.5, Lz_m=0.48 if df_mode == 'experimental' else 0.5,
        Nx=32, Ny=16, Nz=16, df_mode=df_mode,
    )
    c2 = _make_config(
        fluid_a=FluidConfig(type='air', T_in_K=422.0, P_in_Pa=192362.0),
        fluid_b=FluidConfig(type='air', T_in_K=322.0, P_in_Pa=101325.0),
        L_dom_m=1.0, H_dom_m=0.5, Lz_m=0.48 if df_mode == 'experimental' else 0.5,
        Nx=32, Ny=16, Nz=16, df_mode=df_mode,
    )
    return build_parametric_space(
        [('C1_rated', c1, 0.877528, 1.21156), ('C2_70pct', c2, 0.6142696, 0.848092)],
        variables=('L_dom_m', 'H_dom_m', 'Lz_m', 'L_cell_mm', 't_wall_mm'),
        bounds=((0.7, 1.3), (0.35, 0.65), (0.35, 0.65), (5.0, 8.0), (0.3, 0.6)),
        port_template='full_open',
        arrangement='cross',
        allow_calibration_transfer=(df_mode == 'experimental'),
        allow_df_speed_admission=(df_mode == 'experimental'),
        allow_low_re_corners=allow_low_re,
        max_low_re_heat_share=0.05,
        M_max_kg=650.0,
    )


# ---------------------------------------------------------------------------
# 1. L1-a: Air 1D compressible Darcy-Forchheimer hard screen
# ---------------------------------------------------------------------------


def test_l1a_exact_boundary_nextafter_and_sF_scaling_against_native_quick_design():
    """Verify exact no_positive_outlet boundary, nextafter, and sF != 1 match native Quick Design."""
    from tm1.physical_models import fluid_props, tpms_geometry
    from tm1.preprocess.quick_design import pressure_fractions

    # 1. Compare _native_df.pressure(sF*G, L_flow/sF) with native Quick Design preparation (sF != 1).
    sel = _native_df.quick_side_selection('Gyroid', 'air', 7.0, 0.6)
    sF = float(sel['scale_F'])
    assert sF > 1.5  # experimental Gyroid air has sF ~ 2.8475
    mu = float(fluid_props.get('air').mu(422.06, 192362.0))
    eps_side = 0.5 * float(tpms_geometry.compute_geometry('Gyroid', 7.0, 0.6)['epsilon'])
    G = 0.02276915 / (eps_side * 0.042 * 0.042)
    dp_direct, _out_sq, _no_pos = _native_df.pressure(
        'Gyroid', 7.0, 0.6, sF * G, 422.06, 192362.0, mu, 0.182 / sF, compressible=True, strict=False,
    )
    dp_direct = float(dp_direct)
    qd_case = SimpleNamespace(
        hot_fluid='air', cold_fluid='water',
        T_in_h=422.06, T_in_c=300.04,
        P_in_h=192362.0, P_in_c=101973.0,
        mdot_h=0.02276915, mdot_c=0.08603349,
    )
    frac_a, _frac_b = pressure_fractions(
        qd_case, 'Gyroid', 7.0, 0.6, 0.042, 0.182, 'cross',
        height=0.042, df_mode='experimental',
    )
    # Native Quick Design preparation computes the exact same scaled DF inlet pressure drop fraction.
    dp_qd = float(frac_a) * 192362.0
    assert dp_direct == pytest.approx(dp_qd, rel=1e-12, abs=1e-9)

    # 2. Exact boundary and nextafter on L_dom_m where native_df.pressure transitions to no_positive_outlet.
    cfg_lim = _make_config(
        fluid_a=FluidConfig(type='air', T_in_K=422.0, P_in_Pa=192362.0),
        fluid_b=FluidConfig(type='water', T_in_K=300.0, P_in_Pa=101325.0),
        L_dom_m=1.0, H_dom_m=0.50, Lz_m=0.50,
        Nx=16, Ny=8, Nz=8, df_mode='experimental',
        extrap_allow=True,
    )
    sp = build_parametric_space(
        [('C1', cfg_lim, 0.877528, 15.0)],
        variables=('L_dom_m', 'L_cell_mm'),
        bounds=((0.3, 4.0), (5.0, 8.0)),
        port_template='full_open',
        arrangement='counter',
        allow_calibration_transfer=True,
        allow_df_speed_admission=True,
        screen_rounded=False,
        screen_inlet_re=False,
        preparation_extrap_allow=True,
    )
    # Bisect L_dom_m to find the exact float64 transition of no_positive_outlet on side A.
    lo_L, hi_L = 0.3, 4.0
    assert sp._check_raw_analytic_feasibility([lo_L, 6.0])['feasible'] is True
    assert sp._check_raw_analytic_feasibility([hi_L, 6.0])['feasible'] is False
    for _ in range(80):
        mid = 0.5 * (lo_L + hi_L)
        if mid == lo_L or mid == hi_L:
            break
        res = sp._check_raw_analytic_feasibility([mid, 6.0])
        if res['feasible']:
            lo_L = mid
        else:
            hi_L = mid
    v_ok = sp._check_raw_analytic_feasibility([lo_L, 6.0])
    v_bad = sp._check_raw_analytic_feasibility([hi_L, 6.0])
    assert v_ok['feasible'] is True
    assert v_bad['feasible'] is False
    assert v_bad['rejection_stage'] == 'l1a_air_df'
    assert any('air_1d_pressure_collapse_risk' in r for r in v_bad['reasons'])
    assert math.nextafter(lo_L, math.inf) == hi_L

    # 3. quick_side_selection scale_F <= 3D prepared scale_F on air (Gyroid & Diamond, experimental & cfd_smooth).
    for tpms, L_c, t_w in (('Gyroid', 7.0, 0.6), ('Gyroid', 6.0, 0.4), ('Diamond', 7.0, 0.6), ('Diamond', 6.5, 0.4)):
        for df_mode in ('experimental', 'cfd_smooth'):
            c_case = _make_config(
                fluid_a=FluidConfig(type='air', T_in_K=422.06, P_in_Pa=192362.0),
                fluid_b=FluidConfig(type='water', T_in_K=300.04, P_in_Pa=101973.0),
                tpms=tpms, L_cell_mm=L_c, t_wall_mm=t_w,
                L_dom_m=0.182, H_dom_m=0.042, Lz_m=0.042,
                Nx=8, Ny=6, Nz=6, df_mode=df_mode, extrap_allow=True,
            )
            sF_l1a = float(_native_df.quick_side_selection(tpms, 'air', L_c, t_w)['scale_F']) if df_mode == 'experimental' else 1.0
            prepared = prepare_fixed_mass_flow_case(
                c_case, mass_flow_A_kg_s=0.015, mass_flow_B_kg_s=0.08603349, case_id='l1a-sf-check',
            )
            df_app = prepared.parameters.get('df_application') or {}
            df_a_sf = float((df_app.get('A') or {}).get('scale_F', 1.0))
            assert sF_l1a <= df_a_sf + 1e-12


def test_l1a_swapped_sides_partial_co2_water_counterexample_historical_and_batch_parity():
    """Verify swapped A/B, partial vs full_open, plain CO2, water non-rejection, historical hits, and batch parity."""
    # 1. Swapped sides: hot water on A, cool air on B -> L1-a checks B, never rejects water on A.
    #    Keep air velocity inside runtime_u_mps ([8.01, 22.44] m/s) while long H_dom_m=2.5 chokes 1D DF.
    c_swap = _make_config(
        fluid_a=FluidConfig(type='water', T_in_K=360.0, P_in_Pa=200000.0),
        fluid_b=FluidConfig(type='air', T_in_K=310.0, P_in_Pa=150000.0),
        L_dom_m=0.25, H_dom_m=2.50, Lz_m=0.25,
        Nx=12, Ny=12, Nz=8, df_mode='experimental', extrap_allow=True,
    )
    sp_swap = build_parametric_space(
        [('C1', c_swap, 28.0, 0.45)],
        variables=('L_cell_mm', 't_wall_mm'),
        bounds=((4.0, 8.0), (0.3, 0.6)),
        port_template='full_open',
        arrangement='cross',
        allow_calibration_transfer=True,
        screen_rounded=False,
        screen_inlet_re=False,
        preparation_extrap_allow=True,
    )
    v_choke_b = sp_swap._check_raw_analytic_feasibility([4.1, 0.58])
    assert v_choke_b['feasible'] is False and v_choke_b['rejection_stage'] == 'l1a_air_df'
    assert any('C1:B:air_1d_pressure_collapse_risk' in r for r in v_choke_b['reasons'])

    # 2. Partial-port vs full_open air side (D4-A1 applies to ALL air sides).
    c_part = _make_config(
        fluid_a=FluidConfig(type='air', T_in_K=422.06, P_in_Pa=192362.0),
        fluid_b=FluidConfig(type='water', T_in_K=300.04, P_in_Pa=101973.0),
        L_dom_m=1.0, H_dom_m=0.25, Lz_m=0.25,
        Nx=48, Ny=22, Nz=10, df_mode='experimental', extrap_allow=True,
    )
    sp_part = build_parametric_space(
        [('C1', c_part, 0.415441, 3.0)],
        variables=('L_cell_mm', 't_wall_mm', 'w_frac', 'in_ctr_frac', 'out_ctr_frac'),
        bounds=((4.0, 8.0), (0.3, 0.6), (0.18, 0.28), (0.65, 0.85), (0.15, 0.35)),
        port_template={'kind': 'partial_template', 'side_A': {'dir': 1}},
        arrangement='cross',
        allow_calibration_transfer=True,
        screen_rounded=False,
        screen_inlet_re=False,
        preparation_extrap_allow=True,
    )
    v_part = sp_part._check_raw_analytic_feasibility([5.5, 0.55, 0.22, 0.75, 0.25])
    assert v_part['feasible'] is False and v_part['rejection_stage'] == 'l1a_air_df'

    # 3. Plain CO2 paired with air uses co2_correlations shared geometry on both sides.
    c_co2 = _make_config(
        fluid_a=FluidConfig(type='air', T_in_K=422.0, P_in_Pa=192362.0),
        fluid_b=FluidConfig(type='co2', T_in_K=310.0, P_in_Pa=8_000_000.0),
        L_dom_m=0.30, H_dom_m=0.10, Lz_m=0.10,
        Nx=12, Ny=8, Nz=8, df_mode='cfd_smooth', extrap_allow=True,
    )
    sp_co2 = build_parametric_space(
        [('C1', c_co2, 0.06, 0.15)],
        variables=('L_cell_mm', 't_wall_mm'),
        bounds=((4.0, 8.0), (0.3, 0.6)),
        port_template='full_open',
        arrangement='cross',
        screen_rounded=False,
        screen_inlet_re=False,
        preparation_extrap_allow=True,
    )
    v_co2 = sp_co2.check_analytic_feasibility([7.0, 0.5])
    assert v_co2['feasible'] is True and 'C1.A' in v_co2['air_1d_df']

    # 4. Water counterexample: water-water with high mass flow / huge pressure drop MUST NOT trigger L1-a.
    c_ww = _make_config(
        fluid_a=FluidConfig(type='water', T_in_K=350.0, P_in_Pa=200000.0),
        fluid_b=FluidConfig(type='water', T_in_K=300.0, P_in_Pa=101325.0),
        L_dom_m=1.0, H_dom_m=0.10, Lz_m=0.10,
        Nx=12, Ny=8, Nz=8, df_mode='cfd_smooth', extrap_allow=True,
    )
    sp_ww = build_parametric_space(
        [('C1', c_ww, 5.0, 5.0)],
        variables=('L_cell_mm', 't_wall_mm'),
        bounds=((4.0, 8.0), (0.3, 0.6)),
        port_template='full_open',
        arrangement='cross',
        screen_rounded=False,
        screen_inlet_re=False,
        preparation_extrap_allow=True,
    )
    v_ww = sp_ww.check_analytic_feasibility([4.0, 0.6])
    assert v_ww['feasible'] is True and v_ww['air_1d_df'] == {}

    # 5. Concrete historical failures intercepted by L1-a: F-1 L=4.08, F-2 idx 2, P-2 exp idx 4.
    f1_sp = _f1_space()
    v_f1 = f1_sp.check_analytic_feasibility([4.08, 0.35, 0.22, 0.75, 0.25])
    assert v_f1['feasible'] is False and v_f1['rejection_stage'] == 'l1a_air_df'

    f2_sp = _f2_space()
    v_f2_idx2 = f2_sp.check_analytic_feasibility(
        [6.271177573129535, 0.5650071856565773, 0.23114580215886238, 0.8424364555627107, 0.2692863384447992]
    )
    assert v_f2_idx2['feasible'] is False and v_f2_idx2['rejection_stage'] == 'l1a_air_df'

    p2_exp_sp = _p2_space(df_mode='experimental')
    v_p2_idx4 = p2_exp_sp.check_analytic_feasibility(
        [1.2011190045624973, 0.3679589989595115, 0.37026024935767055, 6.054034918546677, 0.33936113845556976]
    )
    assert v_p2_idx4['feasible'] is False and v_p2_idx4['rejection_stage'] == 'l1a_air_df'

    # 6. Vectorized vs scalar exact parity across 256 random candidates on F-1, F-2, and P-2 exp.
    rng = np.random.default_rng(20261215)
    for sp_chk in (f1_sp, f2_sp, p2_exp_sp):
        u = rng.random((256, sp_chk.dim))
        pts = sp_chk.lower + u * (sp_chk.upper - sp_chk.lower)
        mask, stats = sp_chk.screen_candidates_with_stats(pts)
        stage_codes = stats['stage_codes']
        for i in range(pts.shape[0]):
            sc = sp_chk.check_analytic_feasibility(pts[i])
            assert bool(mask[i]) is bool(sc['feasible']), f'mismatch at row {i}: {sc}'
            if not sc['feasible']:
                assert PRESCREEN_REJECTION_STAGES[int(stage_codes[i]) - 1] == sc['rejection_stage']
        assert sum(stats['rejection_counts'].values()) == int(np.count_nonzero(~mask))


# ---------------------------------------------------------------------------
# 2. L1-b: Rounded-design pre-screen (D1-A)
# ---------------------------------------------------------------------------


def test_l1b_rounding_ties_clamping_zero_grid_ports_and_f2_examples():
    """Verify half-up ties, nextafter, clamping, zero-grid-step, paired/z/fixed ports, F-2, and PR 4c parity."""
    # 1. Half-up ties and nextafter on outer dims (1 mm), L_cell_mm (0.1 mm), t_wall_mm (0.05 mm).
    c_fo = _make_config(
        fluid_a=FluidConfig(type='air', T_in_K=422.0, P_in_Pa=192362.0),
        fluid_b=FluidConfig(type='air', T_in_K=322.0, P_in_Pa=101325.0),
        L_dom_m=1.0, H_dom_m=0.5, Lz_m=0.5,
        Nx=16, Ny=8, Nz=8, df_mode='cfd_smooth',
    )
    sp_fo = build_parametric_space(
        [('C1', c_fo, 0.877528, 1.21156)],
        variables=('L_dom_m', 'H_dom_m', 'Lz_m', 'L_cell_mm', 't_wall_mm'),
        bounds=((0.7, 1.3), (0.35, 0.65), (0.35, 0.65), (5.0, 8.0), (0.3, 0.6)),
        port_template='full_open',
        arrangement='cross',
    )
    # Exact half-up ties: 1.0005 -> 1.001, 6.05 -> 6.1, 0.325 -> 0.35; below tie -> down.
    rx_up, _, _, ok_up, _ = prnd.round_parametric_geometry(sp_fo, [1.0005, 0.5005, 0.5005, 6.05, 0.325])
    assert ok_up and rx_up == [1.001, 0.501, 0.501, 6.1, 0.35]
    rx_dn, _, _, ok_dn, _ = prnd.round_parametric_geometry(
        sp_fo,
        [math.nextafter(1.0005, -math.inf), 0.5, 0.5, math.nextafter(6.05, -math.inf), math.nextafter(0.325, -math.inf)],
    )
    assert ok_dn and rx_dn == [1.0, 0.5, 0.5, 6.0, 0.3]

    # 2. Inward clamping when half-up exceeds upper bound: L_cell in [6.0, 7.04] with x=7.039 -> rounds to 7.0 (in-box).
    sp_clamp = build_parametric_space(
        [('C1', c_fo, 0.877528, 1.21156)],
        variables=('L_cell_mm', 't_wall_mm'),
        bounds=((6.0, 7.04), (0.31, 0.54)),
        port_template='full_open',
        arrangement='cross',
    )
    det_c = prnd.round_parametric_geometry_details(sp_clamp, [7.039, 0.324])
    assert det_c['ok'] is True and det_c['rounded_x_decision'] == [7.0, 0.35]
    assert 't_wall_mm' in det_c['bound_clamped_variables']

    # 3. Zero-grid-step interval [7.01, 7.04] has no 0.1 mm step inside -> rejected at L1-b!
    sp_zgs = build_parametric_space(
        [('C1', c_fo, 0.877528, 1.21156)],
        variables=('L_cell_mm', 't_wall_mm'),
        bounds=((7.01, 7.04), (0.35, 0.55)),
        port_template='full_open',
        arrangement='cross',
    )
    v_zgs = sp_zgs.check_analytic_feasibility([7.025, 0.45])
    assert v_zgs['feasible'] is False and v_zgs['rejection_stage'] == 'l1b_rounded'
    mask_zgs, st_zgs = sp_zgs.screen_candidates_with_stats(np.array([[7.025, 0.45], [7.03, 0.40]]))
    assert not np.any(mask_zgs) and st_zgs['rejection_counts']['l1b_rounded'] == 2

    # 4. Paired ports with unequal independent rounded widths -> selects equal-width in-box pair.
    f2_sp = _f2_space()
    # Pick edges where inlet rounds to width W1 and outlet rounds to width W2 != W1 (on 1000 mm span).
    x_unequal = [7.0, 0.45, 0.2006, 0.7501, 0.2505]
    det_un = prnd.round_parametric_geometry_details(f2_sp, x_unequal)
    assert det_un['ok'] is True
    pl_un = det_un['rounded_port_lengths_mm']
    assert (pl_un['in_hi_mm'] - pl_un['in_lo_mm']) == (pl_un['out_hi_mm'] - pl_un['out_lo_mm'])

    # 5. Concrete F-2 example: (7.441, 0.3195) passes raw but rounds to (7.4, 0.30) whose
    #    inlet velocity drops below runtime_u_mps (8.005 < 8.0097) -> rejected at L1-b, while (7.441, 0.34) passes!
    x_f2_bad = [7.441, 0.3195, 0.23, 0.75, 0.25]
    x_f2_good = [7.441, 0.34, 0.23, 0.75, 0.25]
    assert f2_sp._check_raw_analytic_feasibility(x_f2_bad)['feasible'] is True
    v_bad_f2 = f2_sp.check_analytic_feasibility(x_f2_bad)
    v_good_f2 = f2_sp.check_analytic_feasibility(x_f2_good)
    assert v_bad_f2['feasible'] is False and v_bad_f2['rejection_stage'] == 'l1b_rounded'
    assert v_good_f2['feasible'] is True
    # Verify exact agreement between parametric_rounding and PR 4c round_parametric_design on all three!
    for x_pt in (x_f2_bad, x_f2_good, x_unequal):
        r4c = pfc.round_parametric_design(f2_sp, x_pt)
        v4d = f2_sp.check_analytic_feasibility(x_pt)
        if f2_sp._check_raw_analytic_feasibility(x_pt)['feasible']:
            assert bool(r4c['analytic_feasible']) is bool(v4d['feasible'])

    # 6. Fixed partial template with varying outer envelope + local z-port + partial active variables.
    c_var_p = _make_config(
        fluid_a=FluidConfig(type='air', T_in_K=422.0, P_in_Pa=192362.0),
        fluid_b=FluidConfig(type='air', T_in_K=322.0, P_in_Pa=101325.0),
        L_dom_m=0.80, H_dom_m=0.45, Lz_m=0.45,
        Nx=16, Ny=10, Nz=10, df_mode='cfd_smooth',
    )
    sp_fixed_tpl = build_parametric_space(
        [('C1', c_var_p, 0.55, 0.55)],
        variables=('L_dom_m', 'H_dom_m', 'L_cell_mm'),
        bounds=((0.7, 1.1), (0.4, 0.6), (6.0, 8.0)),
        port_template={'kind': 'partial_template', 'side_B': {'dir': 3, 'in_w_frac': 0.30, 'in_ctr_frac': 0.75, 'out_w_frac': 0.30, 'out_ctr_frac': 0.25}},
        arrangement='cross',
    )
    sp_z_port = build_parametric_space(
        [('C1', c_var_p, 0.55, 0.55)],
        variables=('L_dom_m', 'Lz_m', 'w_frac', 'in_ctr_frac', 'out_ctr_frac'),
        bounds=((0.7, 1.1), (0.4, 0.6), (0.20, 0.40), (0.65, 0.80), (0.20, 0.35)),
        port_template={'kind': 'partial_template', 'side_B': {'dir': 5}},
        arrangement='cross',
    )
    rng = np.random.default_rng(99)
    for sp_b in (sp_fixed_tpl, sp_z_port, sp_fo):
        pts = sp_b.lower + rng.random((128, sp_b.dim)) * (sp_b.upper - sp_b.lower)
        mask, stats = sp_b.screen_candidates_with_stats(pts)
        for i in range(pts.shape[0]):
            sc = sp_b.check_analytic_feasibility(pts[i])
            assert bool(mask[i]) is bool(sc['feasible'])
            r4c = pfc.round_parametric_design(sp_b, pts[i])
            if sp_b._check_raw_analytic_feasibility(pts[i])['feasible']:
                assert bool(r4c['analytic_feasible']) is bool(sc['feasible'])


# ---------------------------------------------------------------------------
# 3. L1-c: Inlet Re and CO2 Pr screening + 4-fluid parity with native preparation
# ---------------------------------------------------------------------------


def test_l1c_extrap_allow_env_and_p2_smooth_idx9(monkeypatch):
    """Verify extrap.allow, lowercase TPMSHX_ALLOW_EXTRAP, and P-2 smooth idx 9 rejection."""
    # 1. resolve_preparation_extrap_allow honors config.extrap.allow and lowercase env values.
    c_false = _make_config(
        fluid_a=FluidConfig(type='air', T_in_K=422.0, P_in_Pa=192362.0),
        fluid_b=FluidConfig(type='air', T_in_K=322.0, P_in_Pa=101325.0),
        extrap_allow=False,
    )
    c_true = replace(c_false, extrap=ExtrapPolicy(allow=True))

    for val, expected in (('', False), ('0', False), ('false', False), ('on', False), ('1', True), ('true', True), ('yes', True), ('TRUE', True)):
        monkeypatch.setenv('TPMSHX_ALLOW_EXTRAP', val)
        assert resolve_preparation_extrap_allow(c_false) is expected
        assert resolve_preparation_extrap_allow(c_true) is True

    monkeypatch.setenv('TPMSHX_ALLOW_EXTRAP', '')

    # 2. P-2 smooth idx 9 is rejected by L1-c even when allow_low_re_corners=True!
    p2_sm = _p2_space(df_mode='cfd_smooth', allow_low_re=True)
    x_idx9 = [1.2461611298844217, 0.5241376859135926, 0.6477423910982907, 5.586692879907787, 0.3343020706437528]
    v_idx9 = p2_sm.check_analytic_feasibility(x_idx9)
    assert v_idx9['feasible'] is False and v_idx9['rejection_stage'] == 'l1c_inlet_re'
    assert any('inlet_re_outside_window' in r for r in v_idx9['reasons'])

    # With effective_preparation_extrap_allow=True, L1-c does not reject the same point.
    p2_sm_extrap = replace(p2_sm, preparation_extrap_allow=True)
    v_idx9_ex = p2_sm_extrap.check_analytic_feasibility(x_idx9)
    assert v_idx9_ex['rejection_stage'] != 'l1c_inlet_re'


def test_l1c_four_fluid_bounds_nextafter_and_native_preparation_parity(monkeypatch):
    """Verify both bounds + nextafter and exact parity with native prepare_fixed_mass_flow_case across 4 fluids."""
    monkeypatch.setenv('TPMSHX_ALLOW_EXTRAP', '')

    # Test all 4 fluids (air, water [90, 51000], sco2, co2 including Pr) against native prepare_fixed_mass_flow_case.
    fluid_specs = [
        (
            'air',
            FluidConfig(type='air', T_in_K=422.0, P_in_Pa=192362.0),
            FluidConfig(type='water', T_in_K=300.0, P_in_Pa=101325.0),
            'A',
            400.0,
            16000.0,
            0.05,  # side B water flow (keeps water Re in-window)
        ),
        (
            'water',
            FluidConfig(type='air', T_in_K=422.0, P_in_Pa=192362.0),
            FluidConfig(type='water', T_in_K=300.0, P_in_Pa=101325.0),
            'B',
            90.0,
            51000.0,
            0.015,  # side A air flow (keeps air Re in-window)
        ),
        (
            'sco2',
            FluidConfig(type='sco2', T_in_K=400.0, P_in_Pa=10_000_000.0),
            FluidConfig(type='water', T_in_K=300.0, P_in_Pa=101325.0),
            'A',
            2600.0,
            128000.0,
            0.05,
        ),
        (
            'co2',
            FluidConfig(type='co2', T_in_K=340.0, P_in_Pa=8_000_000.0),
            FluidConfig(type='water', T_in_K=300.0, P_in_Pa=101325.0),
            'A',
            3000.0,
            60000.0,
            0.05,
        ),
    ]

    for label, fl_a, fl_b, test_side, re_lo, re_hi, other_mdot in fluid_specs:
        cfg0 = _make_config(
            fluid_a=fl_a, fluid_b=fl_b,
            L_dom_m=0.10, H_dom_m=0.05, Lz_m=0.05,
            Nx=6, Ny=4, Nz=4, df_mode='cfd_smooth', extrap_allow=False,
        )
        # Measure reference Re at unit mass flow for test_side so we can hit exact bounds.
        ma0, mb0 = (0.05, other_mdot) if test_side == 'A' else (other_mdot, 0.05)
        sp0 = build_parametric_space(
            [('C1', cfg0, ma0, mb0)],
            variables=('L_cell_mm', 't_wall_mm'),
            bounds=((6.0, 8.0), (0.3, 0.6)),
            port_template='full_open',
            arrangement='cross',
            screen_rounded=False,
            screen_air_1d_df=False,
        )
        v0 = sp0._check_raw_analytic_feasibility([7.0, 0.6])
        re_ref = float(v0['inlet_re']['C1'][test_side])
        assert re_ref > 0.0

        # Check lower-below, lower-inside, upper-inside, upper-above around [re_lo, re_hi].
        for scale_target, should_pass in (
            (re_lo * 0.995, False),
            (re_lo * 1.005, True),
            (re_hi * 0.995, True),
            (re_hi * 1.005, False),
        ):
            mdot_test = 0.05 * (scale_target / re_ref)
            ma, mb = (mdot_test, other_mdot) if test_side == 'A' else (other_mdot, mdot_test)
            sp_t = build_parametric_space(
                [('C1', cfg0, ma, mb)],
                variables=('L_cell_mm', 't_wall_mm'),
                bounds=((6.0, 8.0), (0.3, 0.6)),
                port_template='full_open',
                arrangement='cross',
                screen_rounded=False,
                screen_air_1d_df=False,
            )
            verdict = sp_t._check_raw_analytic_feasibility([7.0, 0.6])
            assert verdict['feasible'] is should_pass, (
                f'{label} side={test_side} target_Re={scale_target}: expected feasible={should_pass}, got {verdict}'
            )
            if not should_pass:
                assert verdict['rejection_stage'] == 'l1c_inlet_re'

            # Native parity: prepare_fixed_mass_flow_case MUST agree on admission vs rejection!
            if should_pass:
                case = prepare_fixed_mass_flow_case(cfg0, mass_flow_A_kg_s=ma, mass_flow_B_kg_s=mb, case_id=f'p-{label}')
                assert case is not None
            else:
                with pytest.raises(ValueError):
                    prepare_fixed_mass_flow_case(cfg0, mass_flow_A_kg_s=ma, mass_flow_B_kg_s=mb, case_id=f'p-{label}')

    # Exact CO2 Pr out-of-window rejection parity (high temperature -> Pr < 1.01372).
    cfg_co2_pr = _make_config(
        fluid_a=FluidConfig(type='co2', T_in_K=420.0, P_in_Pa=8_000_000.0),
        fluid_b=FluidConfig(type='water', T_in_K=300.0, P_in_Pa=101325.0),
        L_dom_m=0.10, H_dom_m=0.05, Lz_m=0.05,
        Nx=6, Ny=4, Nz=4, df_mode='cfd_smooth', extrap_allow=False,
    )
    sp_co2_pr = build_parametric_space(
        [('C1', cfg_co2_pr, 0.05, 0.05)],
        variables=('L_cell_mm', 't_wall_mm'),
        bounds=((6.0, 8.0), (0.3, 0.6)),
        port_template='full_open',
        arrangement='cross',
        screen_rounded=False,
        screen_air_1d_df=False,
    )
    v_pr = sp_co2_pr._check_raw_analytic_feasibility([7.0, 0.6])
    assert v_pr['feasible'] is False and v_pr['rejection_stage'] == 'l1c_inlet_re'
    assert any('inlet_pr_outside_window' in r for r in v_pr['reasons'])
    with pytest.raises(ValueError):
        prepare_fixed_mass_flow_case(cfg_co2_pr, mass_flow_A_kg_s=0.05, mass_flow_B_kg_s=0.05, case_id='co2-pr-bad')


# ---------------------------------------------------------------------------
# 4. Water subcooling margin extraction (multi_condition.py)
# ---------------------------------------------------------------------------


def test_water_subcooling_iapws_references_low_pressure_high_pressure_and_coolprop():
    """Verify IAPWS saturation accuracy (<= 0.02 K), low-P non-hottest cell, 22 MPa, and 22.06 MPa."""
    # 1. Fixed IAPWS-IF97 saturation references at 3 pressures (<= 0.02 K).
    iapws_refs = (
        (101325.0, 373.1243),
        (200000.0, 393.3618),
        (1_000_000.0, 453.0356),
    )
    for p_pa, t_sat_ref in iapws_refs:
        lo, hi = multi_condition._native_water_tsat_bounds(300.0, p_pa)
        assert hi > lo and (hi - lo) <= 0.011
        assert abs(lo - t_sat_ref) <= 0.02
        assert abs(hi - t_sat_ref) <= 0.02

    # 2. Low-pressure two-cell field: min is at non-hottest cell (275 K @ 800 Pa), bracket in [1.91, 1.92] K.
    res_lp = multi_condition.exact_field_subcooling_margin_K(
        np.array([275.0, 281.0], dtype=np.float64),
        np.array([800.0, 101325.0], dtype=np.float64),
    )
    assert res_lp['margin_min_lo_K'] == pytest.approx(1.91, abs=1e-6)
    assert res_lp['margin_min_hi_K'] == pytest.approx(1.92, abs=1e-6)
    assert res_lp['margin_min_hi_K'] > res_lp['margin_min_lo_K']
    assert res_lp['bracket_width_K'] <= 0.011
    assert res_lp['tmax_K'] == pytest.approx(281.0)
    assert res_lp['p_min_Pa'] == pytest.approx(800.0)

    # 3. Aligned (300.2 K) and non-aligned (300.5 K) near-critical 22 MPa, plus 301.0 K @ 22.06 MPa.
    for t_start in (300.2, 300.5):
        lo_22, hi_22 = multi_condition._native_water_tsat_bounds(t_start, 22_000_000.0)
        assert (646.85 - 1e-6) <= lo_22 <= (646.86 + 1e-6)
        assert (646.85 - 1e-6) <= hi_22 <= (646.87 + 1e-6)
        assert hi_22 > lo_22 and (hi_22 - lo_22) <= 0.011

    lo_2206, hi_2206 = multi_condition._native_water_tsat_bounds(301.0, 22_060_000.0)
    assert (647.08 - 1e-6) <= lo_2206 <= (647.09 + 1e-6)
    assert (647.08 - 1e-6) <= hi_2206 <= (647.10 + 1e-6)
    assert hi_2206 > lo_2206 and (hi_2206 - lo_2206) <= 0.011

    # 4. Exact ties (T_j == tsat_pmin_lo - m_upper and duplicate min cells).
    res_tie = multi_condition.exact_field_subcooling_margin_K(
        np.array([350.0, 350.0, 320.0], dtype=np.float64),
        np.array([101325.0, 101325.0, 101325.0], dtype=np.float64),
    )
    assert abs(res_tie['margin_min_lo_K'] - (373.1243 - 350.0)) <= 0.02

    # Optional CoolProp check when installed (allowed importorskip).
    cp = pytest.importorskip('CoolProp.CoolProp')
    for p_pa, _ in iapws_refs:
        t_cp = float(cp.PropsSI('T', 'P', p_pa, 'Q', 0, 'Water'))
        lo, hi = multi_condition._native_water_tsat_bounds(300.0, p_pa)
        assert abs(lo - t_cp) <= 0.02


def test_water_subcooling_exhaustion_diagnostics_unconverged_solve_b_and_d1_isolation(monkeypatch):
    """Verify Stage-1/Stage-2 exhaustion, non-boiling reason==6 routing, unconverged exclusion, solve_b=False, and D1 unchanged."""
    # 1. Independent Stage-1 exhaustion (t_max_scan=350 K @ 101325 Pa).
    with pytest.raises(ValueError, match='Stage-1 coarse scan exhausted'):
        multi_condition._native_water_tsat_bounds(300.0, 101325.0, t_max_scan=350.0)

    # 2. Independent Stage-2 exhaustion (injected liquid response on Stage-2 fine grid).
    real_paired = _native_properties.paired_state
    calls = {'n': 0}

    def _inject_stage2_liquid(fluid, t_k, p_pa):
        calls['n'] += 1
        # Call 1: initial liquid check; Call 2: Stage-1 coarse sweep; Call 3: Stage-2 fine sweep.
        if calls['n'] >= 3:
            t_arr = np.asarray(t_k, dtype=np.float64)
            return real_paired(fluid, np.full_like(t_arr, 350.0), p_pa)
        return real_paired(fluid, t_k, p_pa)

    with monkeypatch.context() as mp:
        mp.setattr(_native_properties, 'paired_state', _inject_stage2_liquid)
        with pytest.raises(ValueError, match='Stage-2 fine scan exhausted'):
            multi_condition._native_water_tsat_bounds(300.0, 101325.0)

    ok_status = {'execution': 'completed', 'converged': True}
    # 3. Non-boiling reason==6 (supercritical pressure > P_crit or freezing T < 273.15 K) stays diagnostic, never raises!
    field_hp = SimpleNamespace(
        run_status=ok_status,
        metadata={'parameters': {'fluid_type_A': 'water', 'fluid_type_B': 'air'}},
        fields={
            'Ta': np.array([300.0, 310.0], dtype=np.float64),
            'P_report_A': np.array([25_000_000.0, 25_000_000.0], dtype=np.float64),
        },
    )
    wm_hp = multi_condition.extract_water_subcooling_margins(field_hp)
    assert wm_hp['B'] is None
    assert wm_hp['A']['status'] == 'diagnostic_unavailable'
    assert wm_hp['A']['margin_min_lo_K'] is None
    assert wm_hp['A']['bracket_width_K'] is None
    assert wm_hp['A']['diagnostic_error']

    field_freeze = SimpleNamespace(
        run_status=ok_status,
        metadata={'parameters': {'fluid_type_A': 'water', 'fluid_type_B': 'air'}},
        fields={
            'Ta': np.array([250.0, 260.0], dtype=np.float64),
            'P_report_A': np.array([101325.0, 101325.0], dtype=np.float64),
        },
    )
    wm_freeze = multi_condition.extract_water_subcooling_margins(field_freeze)
    assert wm_freeze['A']['status'] == 'diagnostic_unavailable'
    assert wm_freeze['A']['margin_min_lo_K'] is None

    # 4. solve_b=False fallback to fluid_B.P_in_Pa.
    field_no_pb = SimpleNamespace(
        run_status=ok_status,
        metadata={
            'parameters': {'fluid_type_A': 'air', 'fluid_type_B': 'water', 'fluid_B_cfg': None, 'P_inB': 101325.0},
            'run_settings': {'fluid_B': {'type': 'water', 'P_in_Pa': 101325.0}},
        },
        fields={
            'Tb': np.array([300.0, 330.0], dtype=np.float64),
        },
    )
    wm_no_pb = multi_condition.extract_water_subcooling_margins(field_no_pb)
    assert wm_no_pb['A'] is None
    assert wm_no_pb['B']['status'] == 'available'
    assert wm_no_pb['B']['pressure_field'] == 'fluid_B.P_in_Pa'
    assert abs(wm_no_pb['B']['margin_min_lo_K'] - (373.1243 - 330.0)) <= 0.02

    # 5. Unconverged field with valid arrays MUST be excluded in extract_water_subcooling_margins AND _field_evidence_before_release.
    field_unconv = SimpleNamespace(
        run_status={'execution': 'completed', 'converged': False},
        metadata={
            'parameters': {'fluid_type_A': 'air', 'fluid_type_B': 'water', 'df_mode': 'cfd_smooth'},
            'df_metadata': {'mode': 'cfd_smooth'},
            'applicability_evidence': {'version': 'applicability_evidence_v1', 'inlet': [], 'final': []},
        },
        fields={
            'Tb': np.array([300.0, 340.0], dtype=np.float64),
            'P_report_B': np.array([101325.0, 101325.0], dtype=np.float64),
        },
    )
    assert multi_condition.extract_water_subcooling_margins(field_unconv) == {'A': None, 'B': None}

    field_conv_vs_unconv = SimpleNamespace(
        run_status=ok_status,
        metadata=field_unconv.metadata,
        fields=field_unconv.fields,
    )
    def _mk_qual(conv_ok: bool) -> dict:
        return {
            'definition': 'result_qualification_v1',
            'execution': {'passed': True},
            'convergence': {'passed': conv_ok},
            'physical': {'passed': True},
            'applicability': {'passed': True, 'checks': []},
            'metrics': {'passed': True},
            'model_scope': {'passed': True},
            'design': {
                'status': 'eligible' if conv_ok else 'rejected',
                'eligible': conv_ok,
                'reasons': [] if conv_ok else ['convergence'],
                'requirements': {
                    'execution': True,
                    'convergence': conv_ok,
                    'physical': True,
                    'applicability': True,
                    'metrics': True,
                    'model_scope': True,
                    'full_solve': True,
                },
            },
            'optimization': {
                'status': 'passed' if conv_ok else 'failed',
                'passed': conv_ok,
                'reasons': [] if conv_ok else ['convergence'],
                'deferred': [],
            },
        }

    qual_unconv = _mk_qual(False)
    acc_unconv = {'passed': False, 'strict_passed': False, 'nu_re_extrapolated': False, 'extrapolation_checks': []}
    ev_unconv = multi_condition._field_evidence_before_release(
        field_conv_vs_unconv, qual_unconv, acc_unconv,
        collect_water_subcooling_margin=True,
    )
    assert ev_unconv['water_subcooling_margin'] == {'A': None, 'B': None}

    # 6. Converged field with collect_water_subcooling_margin=False leaves D1 output keys completely unchanged.
    qual_conv = _mk_qual(True)
    acc_conv = {'passed': True, 'strict_passed': True, 'nu_re_extrapolated': False, 'extrapolation_checks': []}
    ev_d1 = multi_condition._field_evidence_before_release(
        field_conv_vs_unconv, qual_conv, acc_conv,
        collect_water_subcooling_margin=False,
    )
    assert 'water_subcooling_margin' not in ev_d1
    ev_p4d = multi_condition._field_evidence_before_release(
        field_conv_vs_unconv, qual_conv, acc_conv,
        collect_water_subcooling_margin=True,
    )
    assert ev_p4d['water_subcooling_margin']['B']['status'] == 'available'
    assert abs(ev_p4d['water_subcooling_margin']['B']['margin_min_lo_K'] - (373.1243 - 340.0)) <= 0.02

    # Confirm evaluate_compact_condition_batch defaults collect_water_subcooling_margin to False (D1 unchanged).
    sig = inspect.signature(multi_condition.evaluate_compact_condition_batch)
    assert sig.parameters['collect_water_subcooling_margin'].default is False
    assert sig.parameters['collect_water_subcooling_margin'].kind is inspect.Parameter.KEYWORD_ONLY
