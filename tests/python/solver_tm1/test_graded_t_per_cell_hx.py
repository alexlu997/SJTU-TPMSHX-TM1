"""PR G0 regression and unit tests for opt-in per-cell Rule C scaling and graded-t provenance."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pytest

from tm1.cpp_interface import _native_df, extensions
from tm1.cpp_interface.solver_library import saved_volume
from tm1.data_types.compute_config import (
    ComputeConfig, ExtrapPolicy, FeatureFlags, FluidConfig,
    GeometryConfig, PartialBCConfig, SolverConfig, ZoneInputConfig,
)
from tm1.data_types.persistence_validation import (
    forchheimer_scale_digest,
    validate_forchheimer_scale_field,
)
from tm1.data_types.portable_data import mutable_data
from tm1.file_io.case_io import load_case, save_case
from tm1.file_io.result_io import load_result, save_result
from tm1.postprocess.api import evaluate
from tm1.postprocess.claims import claim_fields
from tm1.postprocess.research_admission import evaluate_research_acceptance
from tm1.postprocess.verification_policy import detect_transfer_and_extrapolation_flags
from tm1.preprocess.api import (
    prepare_case,
    prepare_fixed_mass_flow_case,
    prepare_inlet_mass_capacities,
)
from tm1.run_control.module_ports import RunControl
from tm1.solvers import full_3d
from tm1.solvers.api import run_case


def _continuous_spec(l_mm: float, t_ctrl: list[float], *,
                     nx: int = 3, ny: int = 1, nz: int | None = None,
                     order: int = 2, t_bounds: list[float] | None = None) -> dict:
    count = nx * ny * (1 if nz is None else nz)
    assert len(t_ctrl) == count
    spec: dict = {
        'n_ctrl_x': nx,
        'n_ctrl_y': ny,
        'spline_order': order,
        'symmetric_y': False,
        'L_bounds': [l_mm, l_mm],
        't_bounds': list(t_bounds or [0.3, 0.6]),
        'x_decision': [l_mm] * count + list(t_ctrl),
    }
    if nz is not None:
        spec['n_ctrl_z'] = nz
    return spec


def _shanghai_like_cfg(*, l_mm: float = 7.0, t_ctrl: list[float] | None = None,
                       nx: int = 12, ny: int = 8, nz: int = 4,
                       per_cell: bool = True, graded_t_study: bool = True,
                       df_mode: str = 'experimental',
                       u_a: float = 8.0, u_b: float = 0.20,
                       mass_flow_a: float | None = None, mass_flow_b: float | None = None,
                       domain: tuple[float, float, float] = (0.182, 0.042, 0.042),
                       bc_a: PartialBCConfig | None = None,
                       bc_b: PartialBCConfig | None = None,
                       fixed_port_x_cells: tuple[int, ...] | None = None,
                       t_wall_ref: float | None = None,
                       allow_extrap: bool = True,
                       ctrl_nx: int = 3, ctrl_ny: int = 1, ctrl_nz: int | None = None,
                       order: int = 2) -> ComputeConfig:
    if t_ctrl is None:
        t_ctrl = [0.6] * (ctrl_nx * ctrl_ny * (1 if ctrl_nz is None else ctrl_nz))
    t_ref = float(np.mean(t_ctrl)) if t_wall_ref is None else float(t_wall_ref)
    if bc_a is None:
        bc_a = PartialBCConfig(dir=0, in_ctr=0.5 * domain[1], in_w=domain[1],
                               out_ctr=0.5 * domain[1], out_w=domain[1])
    if bc_b is None:
        bc_b = PartialBCConfig(dir=3, in_ctr=0.154 if domain[0] == 0.182 else 0.70 * domain[0],
                               in_w=0.042 if domain[0] == 0.182 else 0.22 * domain[0],
                               out_ctr=0.028 if domain[0] == 0.182 else 0.20 * domain[0],
                               out_w=0.042 if domain[0] == 0.182 else 0.22 * domain[0])
    return ComputeConfig(
        fluid_A=FluidConfig(type='air', u_mps=u_a, T_in_K=420.0, P_in_Pa=150000.0,
                            mass_flow_kg_s=mass_flow_a),
        fluid_B=FluidConfig(type='water', u_mps=u_b, T_in_K=300.0, P_in_Pa=120000.0,
                            mass_flow_kg_s=mass_flow_b),
        geometry=GeometryConfig(tpms='Gyroid', L_cell_mm=l_mm, t_wall_mm=t_ref,
                                k_s_W_mK=16.0, L_dom_m=domain[0], H_dom_m=domain[1], Lz_m=domain[2]),
        solver=SolverConfig(Nx=nx, Ny=ny, Nz=nz),
        bc_A=bc_a,
        bc_B=bc_b,
        zones=ZoneInputConfig(
            enabled=True,
            axis='continuous',
            config=_continuous_spec(l_mm, t_ctrl, nx=ctrl_nx, ny=ctrl_ny, nz=ctrl_nz, order=order),
        ),
        extrap=ExtrapPolicy(allow=allow_extrap),
        flags=FeatureFlags(
            fixed_port_x_cells=fixed_port_x_cells,
            per_cell_hx_transfer=per_cell,
            graded_t_study=graded_t_study,
        ),
        df_mode=df_mode,
    )


def _uniform_cfg(*, l_mm: float = 7.0, t_mm: float = 0.6,
                 nx: int = 12, ny: int = 8, nz: int = 4,
                 u_a: float = 8.0, u_b: float = 0.20,
                 domain: tuple[float, float, float] = (0.182, 0.042, 0.042),
                 bc_a: PartialBCConfig | None = None,
                 bc_b: PartialBCConfig | None = None,
                 fixed_port_x_cells: tuple[int, ...] | None = None,
                 allow_extrap: bool = True) -> ComputeConfig:
    if bc_a is None:
        bc_a = PartialBCConfig(dir=0, in_ctr=0.5 * domain[1], in_w=domain[1],
                               out_ctr=0.5 * domain[1], out_w=domain[1])
    if bc_b is None:
        bc_b = PartialBCConfig(dir=3, in_ctr=0.154 if domain[0] == 0.182 else 0.70 * domain[0],
                               in_w=0.042 if domain[0] == 0.182 else 0.22 * domain[0],
                               out_ctr=0.028 if domain[0] == 0.182 else 0.20 * domain[0],
                               out_w=0.042 if domain[0] == 0.182 else 0.22 * domain[0])
    return ComputeConfig(
        fluid_A=FluidConfig(type='air', u_mps=u_a, T_in_K=420.0, P_in_Pa=150000.0),
        fluid_B=FluidConfig(type='water', u_mps=u_b, T_in_K=300.0, P_in_Pa=120000.0),
        geometry=GeometryConfig(tpms='Gyroid', L_cell_mm=l_mm, t_wall_mm=t_mm,
                                k_s_W_mK=16.0, L_dom_m=domain[0], H_dom_m=domain[1], Lz_m=domain[2]),
        solver=SolverConfig(Nx=nx, Ny=ny, Nz=nz),
        bc_A=bc_a,
        bc_B=bc_b,
        extrap=ExtrapPolicy(allow=allow_extrap),
        flags=FeatureFlags(fixed_port_x_cells=fixed_port_x_cells),
        df_mode='experimental',
    )


def _tamper_case(case, *, parameters_patch=None, design_patch=None, drop_design=()):
    params = mutable_data(case.parameters)
    design = dict(case.design_fields)
    if parameters_patch:
        parameters_patch(params)
    if design_patch:
        design_patch(design)
    for key in drop_design:
        design.pop(key, None)
    return replace(case, parameters=params, design_fields=design)


# ── 1. Config serialization, guardrails W1/W2, and D1 isolation ──────


def test_config_serialization_omits_false_flags_and_roundtrips():
    base = ComputeConfig()
    raw = base.to_dict()
    assert 'per_cell_hx_transfer' not in raw['flags']
    assert 'graded_t_study' not in raw['flags']
    assert json.dumps(raw, sort_keys=True) == json.dumps(ComputeConfig.from_dict(raw).to_dict(), sort_keys=True)

    enabled = _shanghai_like_cfg(l_mm=7.5, t_ctrl=[0.35, 0.45, 0.55])
    enabled_dict = enabled.to_dict()
    assert enabled_dict['flags']['per_cell_hx_transfer'] is True
    assert enabled_dict['flags']['graded_t_study'] is True
    assert ComputeConfig.from_dict(enabled_dict) == enabled


def test_config_guardrails_w1_w2_and_invalid_combinations():
    # W1: per_cell_hx_transfer=True without graded_t_study=True must raise.
    with pytest.raises(ValueError, match='graded_t_study=True'):
        _shanghai_like_cfg(per_cell=True, graded_t_study=False).validate()

    # W2: unresolved mass-flow speed deferral must stay intact under per_cell_hx_transfer=True.
    deferred = _shanghai_like_cfg(
        l_mm=8.0, t_ctrl=[0.35, 0.45, 0.55],
        domain=(1.0, 0.25, 0.25), u_a=0.0, u_b=0.0,
        mass_flow_a=0.12, mass_flow_b=0.45,
    )
    deferred.validate()

    # W2: resolved speed outside Gyroid air application window must fail.
    with pytest.raises(ValueError, match='experimental calibration unavailable for active side A'):
        _shanghai_like_cfg(l_mm=8.0, t_ctrl=[0.35, 0.45, 0.55], u_a=100.0).validate()

    # Reject 2D, non-continuous, cfd_smooth, Diamond, wrong fluids, non-zero delta, non-uniform L.
    with pytest.raises(ValueError, match='3D'):
        _shanghai_like_cfg(nz=1).validate()
    with pytest.raises(ValueError, match='continuous'):
        replace(_shanghai_like_cfg(), zones=ZoneInputConfig()).validate()
    with pytest.raises(ValueError, match='experimental'):
        _shanghai_like_cfg(df_mode='cfd_smooth').validate()
    with pytest.raises(ValueError, match='Gyroid'):
        cfg = _shanghai_like_cfg()
        replace(cfg, geometry=replace(cfg.geometry, tpms='Diamond')).validate()
    with pytest.raises(ValueError, match='air \\(A\\) and water \\(B\\)'):
        cfg = _shanghai_like_cfg()
        replace(cfg, fluid_B=replace(cfg.fluid_B, type='air')).validate()
    with pytest.raises(ValueError, match='delta_levelset=0'):
        cfg = _shanghai_like_cfg()
        replace(cfg, geometry=replace(cfg.geometry, delta_levelset=0.1)).validate()
    with pytest.raises(ValueError, match='uniform L'):
        cfg = _shanghai_like_cfg(l_mm=7.0, t_ctrl=[0.4, 0.5, 0.6])
        spec = deepcopy(cfg.zones.config)
        spec['L_bounds'] = [6.0, 8.0]
        spec['x_decision'][:3] = [6.5, 7.0, 7.5]
        replace(cfg, zones=ZoneInputConfig(enabled=True, axis='continuous', config=spec)).validate()


def test_d1_isolation_3d_and_rejection(tmp_path):
    from tm1.applications.optimization.multi_condition_optimizer import run_multi_condition_optimization

    cfg_blocked = _shanghai_like_cfg(l_mm=7.0, t_ctrl=[0.4, 0.5, 0.6], df_mode='experimental')
    with pytest.raises(ValueError, match='per_cell_hx_transfer or graded_t_study'):
        run_multi_condition_optimization(
            [('c1', cfg_blocked, 0.01, 0.05)],
            output_dir=tmp_path / 'd1_reject',
            n_init=2, n_iter=0,
        )

    # Dedicated 3D D1 continuous cfd_smooth case must keep PR G0 flags/fields absent.
    d1_cfg = ComputeConfig(
        fluid_A=FluidConfig(type='air', u_mps=8.0, T_in_K=420.0, P_in_Pa=150000.0),
        fluid_B=FluidConfig(type='water', u_mps=0.20, T_in_K=300.0, P_in_Pa=120000.0),
        geometry=GeometryConfig(tpms='Gyroid', L_cell_mm=7.0, t_wall_mm=0.5,
                                k_s_W_mK=16.0, L_dom_m=0.10, H_dom_m=0.042, Lz_m=0.030),
        solver=SolverConfig(Nx=8, Ny=6, Nz=3),
        bc_A=PartialBCConfig(dir=0, in_ctr=0.021, in_w=0.042, out_ctr=0.021, out_w=0.042),
        bc_B=PartialBCConfig(dir=3, in_ctr=0.075, in_w=0.030, out_ctr=0.025, out_w=0.030),
        zones=ZoneInputConfig(
            enabled=True, axis='continuous',
            config={
                'n_ctrl_x': 2, 'n_ctrl_y': 2, 'n_ctrl_z': 2,
                'spline_order': 1, 'symmetric_y': False,
                'L_bounds': [5.0, 8.0], 't_bounds': [0.3, 0.6],
                'x_decision': [6.0, 7.0, 6.5, 7.5, 6.0, 7.0, 6.5, 7.5,
                               0.35, 0.45, 0.40, 0.55, 0.35, 0.45, 0.40, 0.55],
            },
        ),
        extrap=ExtrapPolicy(allow=True),
        df_mode='cfd_smooth',
    )
    case = prepare_case(d1_cfg, case_id='d1-3d-control')
    assert 'per_cell_hx_transfer' not in case.parameters
    assert 'graded_t_study' not in case.parameters
    assert 'forchheimer_scale_A' not in case.design_fields
    result = run_case(case)
    qual = evaluate(result).qualification
    assert 'graded_t_uncalibrated_closures' not in (qual['design'].get('transfer_flags') or ())


# ── 2. Native DF helpers: gyroid_air_hx_sf & compressible_slice_step ──


def test_gyroid_air_hx_sf_matches_scalar_selection_and_rejects_out_of_bounds():
    lengths = np.array([[4.0, 6.0, 6.8], [7.0, 7.5, 8.0]])
    walls = np.array([[0.30, 0.40, 0.55], [0.60, 0.40, 0.30]])
    batch = _native_df.gyroid_air_hx_sf(lengths, walls)
    assert batch.shape == lengths.shape
    for idx in np.ndindex(lengths.shape):
        sel = _native_df.selection('Gyroid', 'air', float(lengths[idx]), float(walls[idx]), 8.0, hx_design=True)
        assert batch[idx] == pytest.approx(sel.scale_F, rel=1e-15, abs=0.0)
    assert float(_native_df.gyroid_air_hx_sf(7.0, 0.6)) == pytest.approx(2.8475190, rel=1e-6)

    with pytest.raises(ValueError, match='outside the fixed sCO2 CFD grid'):
        _native_df.gyroid_air_hx_sf(np.array([3.5]), np.array([0.4]))
    with pytest.raises(ValueError, match='outside the fixed sCO2 CFD grid'):
        _native_df.gyroid_air_hx_sf(np.array([7.0]), np.array([0.7]))


def test_compressible_slice_step_parity_and_choking():
    k_val, cf_val = _native_df.fixed('Gyroid', 7.0, 0.45)
    flux, temp, p_in, mu, length = 12.0, 420.0, 150000.0, 2.3e-5, 0.182
    dp_ref, p2_ref, choke_ref = _native_df.pressure(
        'Gyroid', 7.0, 0.45, flux, temp, p_in, mu, length, compressible=True, strict=True,
    )
    dp_one, p2_one, choke_one = _native_df.compressible_slice_step(
        1.0 / float(k_val), float(cf_val), flux, temp, p_in, mu, length, strict=True,
    )
    assert choke_one == choke_ref is False
    assert p2_one == pytest.approx(p2_ref, rel=1e-14)
    assert dp_one == pytest.approx(dp_ref, rel=1e-14)

    # Multi-slice series chaining must telescope to identical outlet pressure.
    p_cur = p_in
    for _ in range(10):
        step_dp, _, choked = _native_df.compressible_slice_step(
            1.0 / float(k_val), float(cf_val), flux, temp, p_cur, mu, length / 10.0, strict=True,
        )
        assert not choked
        p_cur -= step_dp
    assert (p_in - p_cur) == pytest.approx(dp_ref, rel=1e-13)

    # Choking case returns NaN under strict=True and p_in under strict=False.
    dp_choke_s, p2_choke, choked_s = _native_df.compressible_slice_step(
        1.0 / float(k_val), float(cf_val) * 5.0, 200.0, temp, 110000.0, mu, 2.0, strict=True,
    )
    assert choked_s and p2_choke <= 0.0 and np.isnan(dp_choke_s)
    dp_choke_ns, _, choked_ns = _native_df.compressible_slice_step(
        1.0 / float(k_val), float(cf_val) * 5.0, 200.0, temp, 110000.0, mu, 2.0, strict=False,
    )
    assert choked_ns and dp_choke_ns == 110000.0


# ── 3. Uniform-field parity & non-constant graded-t behavior ─────────


@pytest.mark.parametrize('l_mm,t_mm,domain', [
    (7.0, 0.60, (0.182, 0.042, 0.042)),
    (6.8, 0.55, (0.182, 0.042, 0.042)),
    (8.0, 0.40, (1.000, 0.250, 0.250)),
    (6.0, 0.30, (0.182, 0.042, 0.042)),
    (8.0, 0.50, (0.182, 0.042, 0.042)),
])
def test_uniform_field_parity_against_uniform_experimental(l_mm, t_mm, domain):
    cfg_u = _uniform_cfg(l_mm=l_mm, t_mm=t_mm, nx=12, ny=8, nz=4, domain=domain)
    cfg_f = _shanghai_like_cfg(l_mm=l_mm, t_ctrl=[t_mm, t_mm, t_mm], nx=12, ny=8, nz=4, domain=domain)

    case_u = prepare_case(cfg_u, case_id='parity-u')
    case_f = prepare_case(cfg_f, case_id='parity-f')

    assert 'forchheimer_scale_A' in case_f.design_fields
    expected_sf = float(_native_df.gyroid_air_hx_sf(l_mm, t_mm))
    np.testing.assert_allclose(case_f.design_fields['forchheimer_scale_A'], expected_sf, rtol=1e-15, atol=0.0)
    assert 'scale_F' not in case_f.parameters['df_application']['A']
    assert case_f.parameters['df_application']['A']['scale_F_mode'] == 'field'
    assert case_f.parameters['df_application']['B']['scale_F'] == pytest.approx(4.19891343, rel=1e-8)

    for key in ('eps_arr', 'K_m2', 'cF_per_m', 'K_ss'):
        np.testing.assert_allclose(case_f.design_fields[key], case_u.design_fields[key], rtol=1e-14, atol=0.0)
    for key in ('A_0', 'D_h'):
        np.testing.assert_allclose(
            case_f.parameters['thermal_geometry']['fields'][key],
            case_u.parameters['thermal_geometry']['uniform'][key],
            rtol=1e-14, atol=0.0,
        )

    res_u = run_case(case_u)
    res_f = run_case(case_f)

    for metric in ('Q', 'dP_A', 'dP_B', 'T_out_A', 'T_out_B'):
        vu = float(res_u.metadata['reporting_reference'][metric])
        vf = float(res_f.metadata['reporting_reference'][metric])
        assert vf == pytest.approx(vu, rel=1e-12, abs=1e-12), f'{metric}: {vf} vs {vu}'

    cd_u = res_u.metadata['diagnostics']['convergence_detail']
    cd_f = res_f.metadata['diagnostics']['convergence_detail']
    assert cd_f['outer_iters'] == cd_u['outer_iters']
    assert cd_f['simple_A']['iterations'] == cd_u['simple_A']['iterations']
    assert cd_f['simple_B']['iterations'] == cd_u['simple_B']['iterations']

    eff_a = res_f.metadata['effective_settings']['flow']['sides']['A']
    eff_b = res_f.metadata['effective_settings']['flow']['sides']['B']
    assert 'scale_F' not in eff_a
    assert eff_a['scale_F_mode'] == 'field'
    assert eff_a['scale_F_min'] == pytest.approx(expected_sf, rel=1e-14)
    assert eff_a['scale_F_max'] == pytest.approx(expected_sf, rel=1e-14)
    assert eff_b['scale_F'] == pytest.approx(4.19891343, rel=1e-8)


def test_non_constant_graded_t_scale_field_and_reference_invariance():
    # Fixed-port 5-segment grid on F-2 envelope with non-constant T1X t(x).
    bc_a = PartialBCConfig(dir=0, in_ctr=0.125, in_w=0.25, out_ctr=0.125, out_w=0.25)
    bc_b = PartialBCConfig(dir=3, in_ctr=0.6575, in_w=0.223, out_ctr=0.2025, out_w=0.223)
    cfg_1 = _shanghai_like_cfg(
        l_mm=8.0, t_ctrl=[0.30, 0.45, 0.60],
        nx=14, ny=10, nz=9, domain=(1.0, 0.25, 0.25),
        bc_a=bc_a, bc_b=bc_b, fixed_port_x_cells=(2, 3, 4, 3, 2),
        t_wall_ref=0.45,
    )
    cfg_2 = _shanghai_like_cfg(
        l_mm=8.0, t_ctrl=[0.30, 0.45, 0.60],
        nx=14, ny=10, nz=9, domain=(1.0, 0.25, 0.25),
        bc_a=bc_a, bc_b=bc_b, fixed_port_x_cells=(2, 3, 4, 3, 2),
        t_wall_ref=0.35,  # Different scalar reference must not alter per-cell sF or solve.
    )

    case_1 = prepare_case(cfg_1, case_id='graded-1')
    case_2 = prepare_case(cfg_2, case_id='graded-2')

    sf = case_1.design_fields['forchheimer_scale_A']
    expected_sf = _native_df.gyroid_air_hx_sf(
        case_1.design_fields['L_field_m'] * 1e3,
        case_1.design_fields['t_field_m'] * 1e3,
    )
    np.testing.assert_allclose(sf, expected_sf, rtol=1e-13, atol=0.0)
    assert float(sf.max() - sf.min()) > 0.05
    np.testing.assert_array_equal(sf, case_2.design_fields['forchheimer_scale_A'])

    # Shared cF_per_m must match unscaled fixed_df_batch; water side must have spatial applied_cF.
    _, cf0_ref = _native_df.fixed('Gyroid', case_1.design_fields['L_field_m'] * 1e3,
                                  case_1.design_fields['t_field_m'] * 1e3)
    np.testing.assert_allclose(case_1.design_fields['cF_per_m'], cf0_ref, rtol=1e-14)
    app_a = case_1.parameters['df_application']['A']
    app_b = case_1.parameters['df_application']['B']
    assert app_a['applied_cF']['min'] == pytest.approx(float(np.min(cf0_ref * sf)), rel=1e-13)
    assert app_a['applied_cF']['max'] == pytest.approx(float(np.max(cf0_ref * sf)), rel=1e-13)
    assert app_b['applied_cF']['min'] == pytest.approx(float(np.min(cf0_ref * app_b['scale_F'])), rel=1e-13)
    assert app_b['applied_cF']['max'] == pytest.approx(float(np.max(cf0_ref * app_b['scale_F'])), rel=1e-13)

    res_1 = run_case(case_1)
    res_2 = run_case(case_2)
    for metric in ('Q', 'dP_A', 'dP_B', 'T_out_A', 'T_out_B'):
        assert res_1.metadata['reporting_reference'][metric] == pytest.approx(
            res_2.metadata['reporting_reference'][metric], rel=1e-14,
        )


# ── 4. Axis permutation/reversal, persistence/reload, negative & resume ──


def test_to_solver_permutation_and_reversal_with_asymmetric_scale_field():
    # Compare +x with [0.30, 0.45, 0.60] against -x with mirrored [0.60, 0.45, 0.30].
    domain = (0.182, 0.042, 0.042)
    bc_b_fwd = PartialBCConfig(dir=3, in_ctr=0.140, in_w=0.040, out_ctr=0.042, out_w=0.040)
    bc_b_rev = PartialBCConfig(dir=3, in_ctr=0.042, in_w=0.040, out_ctr=0.140, out_w=0.040)
    cfg_pos = _shanghai_like_cfg(
        l_mm=8.0, t_ctrl=[0.30, 0.45, 0.60], nx=12, ny=8, nz=4, domain=domain,
        bc_a=PartialBCConfig(dir=0, in_ctr=0.021, in_w=0.042, out_ctr=0.021, out_w=0.042),
        bc_b=bc_b_fwd,
    )
    cfg_neg = _shanghai_like_cfg(
        l_mm=8.0, t_ctrl=[0.60, 0.45, 0.30], nx=12, ny=8, nz=4, domain=domain,
        bc_a=PartialBCConfig(dir=1, in_ctr=0.021, in_w=0.042, out_ctr=0.021, out_w=0.042),
        bc_b=bc_b_rev,
    )
    case_pos = prepare_case(cfg_pos, case_id='mirror-pos')
    case_neg = prepare_case(cfg_neg, case_id='mirror-neg')
    res_pos = run_case(case_pos)
    res_neg = run_case(case_neg)
    assert res_neg.metadata['reporting_reference']['dP_A'] == pytest.approx(
        res_pos.metadata['reporting_reference']['dP_A'], rel=1e-4,
    )
    assert res_neg.metadata['reporting_reference']['Q'] == pytest.approx(
        res_pos.metadata['reporting_reference']['Q'], rel=1e-4,
    )

    # Also test axis-permuted air flow along -y (dir=3) with B along +x (dir=0).
    cfg_perm = _shanghai_like_cfg(
        l_mm=8.0, t_ctrl=[0.30, 0.45, 0.60], nx=8, ny=10, nz=4, domain=(0.060, 0.120, 0.042),
        bc_a=PartialBCConfig(dir=3, in_ctr=0.030, in_w=0.060, out_ctr=0.030, out_w=0.060),
        bc_b=PartialBCConfig(dir=0, in_ctr=0.060, in_w=0.120, out_ctr=0.060, out_w=0.120),
        ctrl_nx=1, ctrl_ny=3, order=2,
    )
    case_perm = prepare_case(cfg_perm, case_id='perm-y')
    cf0_before = case_perm.design_fields['cF_per_m'].copy()
    res_perm = run_case(case_perm)
    assert res_perm.run_status['converged'] is True
    np.testing.assert_array_equal(case_perm.design_fields['cF_per_m'], cf0_before)


def test_persistence_bidirectional_reload_and_negative_tampering(tmp_path):
    cfg = _shanghai_like_cfg(l_mm=8.0, t_ctrl=[0.30, 0.45, 0.60], nx=10, ny=6, nz=3)
    case = prepare_case(cfg, case_id='persist-g0')

    # Save & reload HDF5 with omitted scale_F on side A must roundtrip and solve identically.
    path = tmp_path / 'graded.h5'
    save_case(case, path)
    reloaded = load_case(path)
    np.testing.assert_array_equal(reloaded.design_fields['forchheimer_scale_A'],
                                  case.design_fields['forchheimer_scale_A'])
    assert 'scale_F' not in reloaded.parameters['df_application']['A']

    # Also allow explicit None for scale_F when scale_F_mode == 'field' (saved_volume.py:299).
    with_none = _tamper_case(reloaded, parameters_patch=lambda p: p['df_application']['A'].__setitem__('scale_F', None))
    validate_forchheimer_scale_field(with_none, (10, 6, 3))
    packed = saved_volume.pack_input(with_none, (10, 6, 3), 8.0, full_3d.Sco2NuConfig(**with_none.parameters['sco2_nu']))
    assert packed['sides'][0]['scales'][1] == 1.0
    assert packed['sides'][0]['forchheimer_scale_field'] is not None
    assert packed['sides'][1]['forchheimer_scale_field'] is None

    # Negative tests: every tampering case must raise ValueError.
    tamper_cases = [
        ('missing field', _tamper_case(case, drop_design=('forchheimer_scale_A',))),
        ('missing mode', _tamper_case(case, parameters_patch=lambda p: p['df_application']['A'].pop('scale_F_mode'))),
        ('unknown mode', _tamper_case(case, parameters_patch=lambda p: p['df_application']['A'].__setitem__('scale_F_mode', 'bogus'))),
        ('side B field key', _tamper_case(case, design_patch=lambda d: d.__setitem__('forchheimer_scale_B', d['forchheimer_scale_A'].copy()))),
        ('side B field mode', _tamper_case(case, parameters_patch=lambda p: p['df_application']['B'].__setitem__('scale_F_mode', 'field'))),
        ('scalar sentinel 1.0', _tamper_case(case, parameters_patch=lambda p: p['df_application']['A'].__setitem__('scale_F', 1.0))),
        ('scalar sentinel 2.0', _tamper_case(case, parameters_patch=lambda p: p['df_application']['A'].__setitem__('scale_F', 2.0))),
        ('scalar None on B', _tamper_case(case, parameters_patch=lambda p: p['df_application']['B'].__setitem__('scale_F', None))),
        ('missing graded_t_study', _tamper_case(case, parameters_patch=lambda p: p.pop('graded_t_study'))),
        ('shifted field digest', _tamper_case(case, design_patch=lambda d: d.__setitem__('forchheimer_scale_A', d['forchheimer_scale_A'] * 1.01))),
    ]
    for label, bad in tamper_cases:
        with pytest.raises(ValueError):
            validate_forchheimer_scale_field(bad, (10, 6, 3))
        with pytest.raises(ValueError):
            save_case(bad, tmp_path / f'bad_{label.replace(" ", "_")}.h5')

    # Extra field on a legacy uniform case must also fail.
    uniform_case = prepare_case(_uniform_cfg(l_mm=7.0, t_mm=0.6, nx=10, ny=6, nz=3), case_id='u-extra')
    bad_extra = _tamper_case(uniform_case, design_patch=lambda d: d.__setitem__('forchheimer_scale_A', np.ones((10, 6, 3))))
    with pytest.raises(ValueError):
        validate_forchheimer_scale_field(bad_extra, (10, 6, 3))

    # Direct native Run3D must reject non-unit scalar forchheimer_scale != 1.0 alongside a non-empty field.
    solver_mod = extensions.load('solver').module
    nu = full_3d.Sco2NuConfig(**case.parameters['sco2_nu'])
    data = saved_volume.saved_case(case, (10, 6, 3), 8.0, 0.45, nu)
    bad_sides = list(data['sides'])
    bad_side_a = dict(bad_sides[0])
    bad_side_a['scales'] = (bad_side_a['scales'][0], 1.5, bad_side_a['scales'][2])
    bad_sides[0] = bad_side_a
    data['sides'] = tuple(bad_sides)
    with pytest.raises(solver_mod.VolumeError, match='forchheimer_scale == 1.0'):
        solver_mod.Run3D(data, {}, 'neg-non-unit', None, 1, lambda: False, lambda _p: None, lambda _d, _t: None, None)


def test_checkpoint_resume_and_run_state_identity():
    solver_path = str(extensions.load('solver').path)
    control = RunControl(cpu_threads=1, native_library=solver_path)

    # 1. Legacy empty-field snapshot must omit input.a.forchheimer_scale_field.
    u_case = prepare_case(_uniform_cfg(l_mm=7.0, t_mm=0.6, nx=10, ny=6, nz=3), case_id='ckpt-legacy')
    u_snaps: list[dict] = []
    full_3d.run_case(
        u_case, control,
        checkpoint=lambda snap: u_snaps.append(snap),
        checkpoint_due=lambda: len(u_snaps) == 0,
    )
    assert u_snaps and 'input.a.forchheimer_scale_field' not in u_snaps[0]

    # 2. Field-mode snapshot must record input.a.forchheimer_scale_field, resume cleanly, and reject shifted field.
    g_case = prepare_case(_shanghai_like_cfg(l_mm=8.0, t_ctrl=[0.30, 0.45, 0.60], nx=10, ny=6, nz=3), case_id='ckpt-graded')
    ref_res = full_3d.run_case(g_case, control)
    g_snaps: list[dict] = []
    full_3d.run_case(
        g_case, control,
        checkpoint=lambda snap: g_snaps.append(snap),
        checkpoint_due=lambda: len(g_snaps) == 0,
    )
    assert g_snaps and 'input.a.forchheimer_scale_field' in g_snaps[0]
    resumed_res = full_3d.run_case(g_case, control, resume_state=g_snaps[0])
    assert resumed_res.metadata['reporting_reference']['dP_A'] == pytest.approx(
        ref_res.metadata['reporting_reference']['dP_A'], rel=1e-13,
    )

    # Shifted field must be rejected by native state identity check.
    shifted_arr = g_case.design_fields['forchheimer_scale_A'] * 1.02
    shifted_sha = forchheimer_scale_digest(shifted_arr)
    shifted_case = _tamper_case(
        g_case,
        design_patch=lambda d: d.__setitem__('forchheimer_scale_A', shifted_arr),
        parameters_patch=lambda p: p['df_application']['A'].update(
            scale_F_min=float(np.min(shifted_arr)),
            scale_F_max=float(np.max(shifted_arr)),
            scale_F_sha256=shifted_sha,
        ),
    )
    with pytest.raises(ValueError, match='forchheimer_scale_field'):
        full_3d.run_case(shifted_case, control, resume_state=g_snaps[0])


# ── 5. Unified velocity + mass-flow preflight ────────────────────────


def test_unified_preflight_velocity_massflow_reverse_port_and_nonmonotonic_dh():
    # Reverse partial opening on side B (dir=3 -> entry face is y = H_dom_m, j = Ny - 1).
    # Grade t along y: thin t=0.30 at j=0 (outlet), thick t=0.60 at j=Ny-1 (inlet).
    cfg_v = _shanghai_like_cfg(
        l_mm=8.0, t_ctrl=[0.30, 0.45, 0.60],
        nx=10, ny=8, nz=3, ctrl_nx=1, ctrl_ny=3, order=2,
        u_a=8.0, u_b=0.20, allow_extrap=False,
    )
    case_v = prepare_case(cfg_v, case_id='preflight-vel')

    # Compute exact mass flows matching those inlet speeds and prepare via mass-flow path.
    caps = prepare_inlet_mass_capacities(cfg_v)
    mdot_a = caps['A'] * cfg_v.fluid_A.u_mps
    mdot_b = caps['B'] * cfg_v.fluid_B.u_mps
    case_m = prepare_fixed_mass_flow_case(
        cfg_v, mass_flow_A_kg_s=mdot_a, mass_flow_B_kg_s=mdot_b, case_id='preflight-mass',
    )
    assert case_m.parameters['u_A'] == pytest.approx(case_v.parameters['u_A'], rel=1e-13)
    assert case_m.parameters['u_B'] == pytest.approx(case_v.parameters['u_B'], rel=1e-13)
    np.testing.assert_allclose(case_m.design_fields['forchheimer_scale_A'],
                               case_v.design_fields['forchheimer_scale_A'], rtol=1e-14)

    # Non-monotonic D_h counterexample at L=8 mm: t=0.3022362 -> 0.3022382 mm raises D_h.
    cfg_nm = _shanghai_like_cfg(
        l_mm=8.0, t_ctrl=[0.3022362, 0.3022372, 0.3022382],
        nx=8, ny=8, nz=3, ctrl_nx=1, ctrl_ny=3, order=1,
        u_a=8.0, u_b=0.20, allow_extrap=True,
    )
    case_nm = prepare_case(cfg_nm, case_id='preflight-nonmono')
    dh = case_nm.parameters['thermal_geometry']['fields']['D_h']
    # Side A enters at i=0; verify actual inlet cells include the non-monotonic jump.
    assert float(dh[0, -1, 0]) > float(dh[0, 0, 0])
    # Verify preflight fails cleanly when inlet speed pushes open-inlet Re above upper Nu bound (allow=False).
    cfg_high_re = _shanghai_like_cfg(
        l_mm=8.0, t_ctrl=[0.30, 0.45, 0.60],
        nx=8, ny=8, nz=3, ctrl_nx=1, ctrl_ny=3, order=2,
        u_a=24.0, u_b=0.20, allow_extrap=False,
    )
    cfg_high_re = replace(cfg_high_re, fluid_A=replace(cfg_high_re.fluid_A, T_in_K=300.0, P_in_Pa=450000.0))
    with pytest.raises(ValueError, match='outside .* Nu window'):
        prepare_case(cfg_high_re, case_id='preflight-high-re')


# ── 6. End-to-end G-3 admission, eligibility, and reload re-audit ────


@pytest.mark.parametrize('with_other_transfers', [False, True])
def test_end_to_end_g3_admission_eligibility_and_reload(with_other_transfers, tmp_path):
    if with_other_transfers:
        # F-2 envelope + non-7/0.6 graded t -> has size, port, geometry, AND graded_t flags.
        cfg = _shanghai_like_cfg(
            l_mm=8.0, t_ctrl=[0.35, 0.45, 0.55],
            nx=10, ny=6, nz=3, domain=(1.0, 0.25, 0.25),
        )
    else:
        # Shanghai domain + 7/0.6 constant t -> NO size/port/geometry flags, ONLY graded_t_uncalibrated_closures.
        cfg = _shanghai_like_cfg(
            l_mm=7.0, t_ctrl=[0.60, 0.60, 0.60],
            nx=10, ny=6, nz=3, domain=(0.182, 0.042, 0.042),
        )

    case = prepare_case(cfg, case_id=f'g3-{with_other_transfers}')
    result = run_case(case)

    def _audit(field_result):
        qual = evaluate(field_result).qualification
        app_ev = field_result.metadata.get('applicability_evidence')
        assert qual['design']['eligible'] is False
        assert qual['optimization']['passed'] is False
        assert 'graded_t_uncalibrated_closures' in (qual['design'].get('transfer_flags') or ())

        # Without allow_calibration_transfer, must be rejected.
        acc_strict = evaluate_research_acceptance(field_result, qual, allow_calibration_transfer=False)
        claims_strict = claim_fields(
            'bo_condition', qual, applicability_evidence=app_ev, study_acceptance=acc_strict,
        )
        pol_strict = detect_transfer_and_extrapolation_flags(
            field_result.metadata, qual, claims_strict, acc_strict,
        )
        assert pol_strict['formal_eligible'] is False
        assert pol_strict['exploration_eligible'] is False

        # With allow_calibration_transfer (+ low-Re corner limit if needed), exploration_eligible=True, formal=False.
        acc = evaluate_research_acceptance(
            field_result, qual,
            corner_limit=1.0,
            allow_df_speed_admission=True,
            allow_calibration_transfer=True,
            include_low_re_margin=True,
        )
        claims = claim_fields(
            'bo_condition', qual, applicability_evidence=app_ev, study_acceptance=acc,
        )
        pol = detect_transfer_and_extrapolation_flags(
            field_result.metadata, qual, claims, acc,
            max_low_re_heat_share_cap=1.0,
            allow_low_re_within_margin=True,
        )
        assert pol['formal_eligible'] is False
        assert pol['exploration_eligible'] is True
        assert 'graded_t_uncalibrated_closures' in pol['exceptions_used']
        if with_other_transfers:
            assert 'graded_t_per_cell_rule_c' in pol['exceptions_used']
        assert 'scale_F' not in pol['drag_sources']['A']
        assert pol['drag_sources']['A']['scale_F_mode'] == 'field'
        return pol

    pol_mem = _audit(result)
    res_path = tmp_path / 'g3_result.h5'
    save_result(result, res_path)
    pol_reloaded = _audit(load_result(res_path))
    assert pol_reloaded['exceptions_used'] == pol_mem['exceptions_used']
    assert pol_reloaded['formal_eligible'] is False
    assert pol_reloaded['exploration_eligible'] is True


def test_legacy_continuous_frozen_transfer_remains_rejected():
    # Legacy continuous 7/0.6 trend without per_cell_hx_transfer must stay rejected.
    cfg_legacy = _shanghai_like_cfg(
        l_mm=7.0, t_ctrl=[0.55, 0.60, 0.60],
        nx=10, ny=6, nz=3, domain=(0.182, 0.042, 0.042),
        per_cell=False, graded_t_study=False, t_wall_ref=0.60,
    )
    case = prepare_case(cfg_legacy, case_id='legacy-cont-reject')
    result = run_case(case)
    qual = evaluate(result).qualification
    app_ev = result.metadata.get('applicability_evidence')
    acc = evaluate_research_acceptance(
        result, qual,
        corner_limit=1.0,
        allow_df_speed_admission=True,
        allow_calibration_transfer=True,
        include_low_re_margin=True,
    )
    claims = claim_fields('bo_condition', qual, applicability_evidence=app_ev, study_acceptance=acc)
    pol = detect_transfer_and_extrapolation_flags(
        result.metadata, qual, claims, acc,
        max_low_re_heat_share_cap=1.0,
        allow_low_re_within_margin=True,
    )
    assert pol['formal_eligible'] is False
    assert pol['exploration_eligible'] is False

