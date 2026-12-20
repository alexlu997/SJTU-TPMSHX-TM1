"""PR G0 regression and unit tests for opt-in per-cell Rule C scaling and graded-t provenance."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pytest

from tm1.cpp_interface import _native_df, _native_preparation_3d, extensions, native_preparation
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
from tm1.file_io import hdf5_data
from tm1.file_io.case_io import load_case, save_case
from tm1.file_io.result_io import (
    load_result,
    load_result_field,
    load_result_header,
    save_result,
)
from tm1.model_configs.model_parameters import load_preparation_df_parameters
from tm1.physical_models import fluid_props
from tm1.physical_models.fluid_props import WaterStateError
from tm1.postprocess.api import evaluate
from tm1.postprocess.claims import claim_fields
from tm1.postprocess.research_admission import evaluate_research_acceptance
from tm1.postprocess.verification_policy import detect_transfer_and_extrapolation_flags
from tm1.preprocess.api import (
    prepare_case,
    prepare_fixed_mass_flow_case,
    prepare_inlet_mass_capacities,
)
from tm1.preprocess.preparation import PreparationObservers
from tm1.run_control.module_ports import RunControl
from tm1.solvers import full_3d
from tm1.solvers.api import run_case

_WATER_GYROID_SF = float(load_preparation_df_parameters()['hx']['sf']['water']['Gyroid'])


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
                       u_a: float = 10.0, u_b: float = 0.20,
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
                 u_a: float = 10.0, u_b: float = 0.20,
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


def _tamper_result(result, *, metadata_patch):
    meta = mutable_data(result.metadata)
    metadata_patch(meta)
    return replace(result, metadata=meta)


def _audit_policy(field_result, *, allow_transfer: bool = True):
    qual = evaluate(field_result).qualification
    app_ev = field_result.metadata.get('applicability_evidence')
    acc = evaluate_research_acceptance(
        field_result, qual,
        corner_limit=1.0,
        allow_df_speed_admission=True,
        allow_calibration_transfer=allow_transfer,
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
    return qual, acc, pol


# ── 1. Config serialization, guardrails W1/W2/M3, and D1 isolation ───


def test_config_serialization_omits_false_flags_and_roundtrips():
    base = ComputeConfig()
    raw = base.to_dict()
    # Independent frozen baseline check (not self-roundtrip only).
    assert raw['flags'] == {
        'port_wall_refine': False,
        'variable_rho_cp': True,
        'temp_unit': 'K',
    }
    assert json.dumps(raw['flags'], separators=(',', ':')) == (
        '{"port_wall_refine":false,"variable_rho_cp":true,"temp_unit":"K"}'
    )
    assert 'per_cell_hx_transfer' not in raw['flags']
    assert 'graded_t_study' not in raw['flags']
    assert ComputeConfig.from_dict(raw) == base

    enabled = _shanghai_like_cfg(l_mm=7.5, t_ctrl=[0.35, 0.45, 0.55])
    enabled_dict = enabled.to_dict()
    assert enabled_dict['flags']['per_cell_hx_transfer'] is True
    assert enabled_dict['flags']['graded_t_study'] is True
    assert ComputeConfig.from_dict(enabled_dict) == enabled


def test_config_guardrails_w1_w2_m3_and_invalid_combinations():
    # W1: per_cell_hx_transfer=True without graded_t_study=True must raise.
    with pytest.raises(ValueError, match='graded_t_study=True'):
        _shanghai_like_cfg(per_cell=True, graded_t_study=False).validate()

    # Layer A: graded_t_study=True without per_cell_hx_transfer is valid under cfd_smooth.
    _shanghai_like_cfg(per_cell=False, graded_t_study=True, df_mode='cfd_smooth').validate()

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

    # M3: scalar geometry.t_wall_mm must equal mean(t_ctrl) within 1e-12 mm.
    with pytest.raises(ValueError, match='mean\\(t_ctrl\\)'):
        _shanghai_like_cfg(l_mm=8.0, t_ctrl=[0.30, 0.45, 0.60], t_wall_ref=0.35).validate()

    # M3: Python uniform-L check must use the single-resource 1e-12 mm tolerance (reject 5e-10 mm).
    with pytest.raises(ValueError, match='uniform L'):
        cfg_tol = _shanghai_like_cfg(l_mm=8.0, t_ctrl=[0.4, 0.5, 0.6])
        replace(cfg_tol, geometry=replace(cfg_tol.geometry, L_cell_mm=8.0 - 5e-10)).validate()

    # Reject 2D, non-continuous, cfd_smooth+per_cell, Diamond, wrong fluids, non-zero delta, non-uniform L.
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
    from tm1.physical_models.continuous_field import decision_bounds, decision_dim

    # Single-flag rejections (graded_t_study alone, per_cell alone, and both).
    for per_cell, graded in ((True, True), (False, True), (True, False)):
        cfg_blocked = _shanghai_like_cfg(
            l_mm=7.0, t_ctrl=[0.4, 0.5, 0.6],
            df_mode='experimental' if per_cell else 'cfd_smooth',
            per_cell=per_cell, graded_t_study=graded,
        )
        with pytest.raises(ValueError, match='per_cell_hx_transfer or graded_t_study'):
            run_multi_condition_optimization(
                [('c1', cfg_blocked, 0.01, 0.05)],
                output_dir=tmp_path / f'd1_reject_{per_cell}_{graded}',
                n_init=2, n_iter=0,
            )

    # field_spec must reject PR G0 flag keys.
    base_d1 = _uniform_cfg(l_mm=7.0, t_mm=0.5, nx=8, ny=6, nz=3, domain=(0.10, 0.042, 0.030))
    base_d1 = replace(base_d1, df_mode='cfd_smooth')
    for bad_key in ('per_cell_hx_transfer', 'graded_t_study'):
        with pytest.raises((TypeError, ValueError)):
            run_multi_condition_optimization(
                [('c1', base_d1, 0.01, 0.05)],
                output_dir=tmp_path / f'd1_spec_{bad_key}',
                field_spec={bad_key: True},
                n_init=2, n_iter=0,
            )

    # Real D1 continuous config construction keeps PR G0 flags False/omitted on 3D cfd_smooth.
    spec_d1 = {'n_ctrl_x': 2, 'n_ctrl_y': 2, 'n_ctrl_z': 2, 'spline_order': 1, 'symmetric_y': False,
               'L_bounds': [5.0, 8.0], 't_bounds': [0.3, 0.6]}
    assert decision_dim(2, 2, False, n_ctrl_z=2) == 16
    lo, hi = decision_bounds(2, 2, False, spec_d1['L_bounds'], spec_d1['t_bounds'], n_ctrl_z=2)
    assert len(lo) == len(hi) == 16
    x_dec = [6.0, 7.0, 6.5, 7.5, 6.0, 7.0, 6.5, 7.5,
             0.35, 0.45, 0.40, 0.55, 0.35, 0.45, 0.40, 0.55]
    d1_cfg = replace(base_d1, zones=ZoneInputConfig(enabled=True, axis='continuous', config={**spec_d1, 'x_decision': x_dec}))
    d1_cfg.validate_static_inputs()
    assert d1_cfg.flags.per_cell_hx_transfer is False
    assert d1_cfg.flags.graded_t_study is False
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
        sel = _native_df.selection('Gyroid', 'air', float(lengths[idx]), float(walls[idx]), 10.0, hx_design=True)
        assert batch[idx] == pytest.approx(sel.scale_F, rel=1e-15, abs=0.0)
    assert float(_native_df.gyroid_air_hx_sf(7.0, 0.6)) == pytest.approx(2.849716742132993, rel=1e-6)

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


@pytest.mark.parametrize('l_mm,t_mm,domain,bc_b', [
    (7.0, 0.60, (0.182, 0.042, 0.042), None),
    (6.8, 0.55, (0.182, 0.042, 0.042), PartialBCConfig(dir=3, in_ctr=0.154, in_w=0.038, out_ctr=0.030, out_w=0.038)),
    (7.2, 0.30, (0.182, 0.042, 0.042), PartialBCConfig(dir=3, in_ctr=0.1545, in_w=0.041, out_ctr=0.0305, out_w=0.041)),
    (8.0, 0.40, (1.000, 0.250, 0.250), PartialBCConfig(dir=3, in_ctr=0.6575, in_w=0.223, out_ctr=0.2025, out_w=0.223)),
    (6.0, 0.30, (0.182, 0.042, 0.042), None),
    (8.0, 0.50, (0.182, 0.042, 0.042), None),
])
def test_uniform_field_parity_against_uniform_experimental(l_mm, t_mm, domain, bc_b):
    cfg_u = _uniform_cfg(l_mm=l_mm, t_mm=t_mm, nx=12, ny=8, nz=4, domain=domain, bc_b=bc_b)
    cfg_f = _shanghai_like_cfg(l_mm=l_mm, t_ctrl=[t_mm, t_mm, t_mm], nx=12, ny=8, nz=4, domain=domain, bc_b=bc_b)

    case_u = prepare_case(cfg_u, case_id='parity-u')
    case_f = prepare_case(cfg_f, case_id='parity-f')

    assert 'forchheimer_scale_A' in case_f.design_fields
    expected_sf = float(_native_df.gyroid_air_hx_sf(l_mm, t_mm))
    np.testing.assert_allclose(case_f.design_fields['forchheimer_scale_A'], expected_sf, rtol=1e-15, atol=0.0)
    assert 'scale_F' not in case_f.parameters['df_application']['A']
    assert case_f.parameters['df_application']['A']['scale_F_mode'] == 'field'
    assert case_f.parameters['df_application']['B']['scale_F'] == pytest.approx(_WATER_GYROID_SF, rel=1e-12)

    for key in ('eps_arr', 'K_m2', 'cF_per_m', 'K_ss'):
        np.testing.assert_allclose(case_f.design_fields[key], case_u.design_fields[key], rtol=1e-14, atol=0.0)
    for key in ('A_0', 'D_h'):
        field_vals = np.asarray(case_f.parameters['thermal_geometry']['fields'][key], dtype=np.float64)
        uniform_val = float(case_u.parameters['thermal_geometry']['uniform'][key])
        np.testing.assert_allclose(field_vals, uniform_val, rtol=1e-14, atol=0.0)
        if key == 'A_0' and (l_mm, t_mm) == (7.2, 0.30):
            assert float(np.max(np.abs(field_vals - uniform_val))) == 0.0

    res_u = run_case(case_u)
    res_f = run_case(case_f)
    assert res_u.run_status['converged'] is True
    assert res_f.run_status['converged'] is True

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
    assert eff_b['scale_F'] == pytest.approx(_WATER_GYROID_SF, rel=1e-12)


def test_non_constant_graded_t_scale_field_and_reference_invariance(tmp_path):
    # Fixed-port 5-segment grid on F-2 envelope with non-constant T1X t(x).
    bc_a = PartialBCConfig(dir=0, in_ctr=0.125, in_w=0.25, out_ctr=0.125, out_w=0.25)
    bc_b = PartialBCConfig(dir=3, in_ctr=0.6575, in_w=0.223, out_ctr=0.2025, out_w=0.223)
    cfg_1 = _shanghai_like_cfg(
        l_mm=8.0, t_ctrl=[0.30, 0.45, 0.60],
        nx=14, ny=10, nz=9, domain=(1.0, 0.25, 0.25),
        bc_a=bc_a, bc_b=bc_b, fixed_port_x_cells=(2, 3, 4, 3, 2),
        t_wall_ref=0.45,
    )
    case_1 = prepare_case(cfg_1, case_id='graded-1')

    # M3: study reference [8.0, 0.45] is distinct from HX calibration reference {L: 7.0, t: 0.6} and survives reload.
    assert list(case_1.parameters['study_reference_geometry_mm']) == pytest.approx([8.0, 0.45], abs=1e-12)
    hx_ref = case_1.parameters['df_application']['A']['reference_geometry_mm']
    assert [hx_ref['L'], hx_ref['t']] == pytest.approx([7.0, 0.6], abs=1e-12)
    assert case_1.parameters['t_wall_m'] == pytest.approx(0.45e-3, abs=1e-15)
    case_path = tmp_path / 'study_ref.h5'
    save_case(case_1, case_path)
    reloaded = load_case(case_path)
    assert list(reloaded.parameters['study_reference_geometry_mm']) == pytest.approx([8.0, 0.45], abs=1e-12)

    sf = case_1.design_fields['forchheimer_scale_A']
    expected_sf = _native_df.gyroid_air_hx_sf(
        case_1.design_fields['L_field_m'] * 1e3,
        case_1.design_fields['t_field_m'] * 1e3,
    )
    np.testing.assert_allclose(sf, expected_sf, rtol=1e-13, atol=0.0)
    assert float(sf.max() - sf.min()) > 0.05

    # Shared cF_per_m matches unscaled fixed_df_batch; water side has spatial applied_cF.
    _, cf0_ref = _native_df.fixed('Gyroid', case_1.design_fields['L_field_m'] * 1e3,
                                  case_1.design_fields['t_field_m'] * 1e3)
    np.testing.assert_allclose(case_1.design_fields['cF_per_m'], cf0_ref, rtol=1e-14)
    app_a = case_1.parameters['df_application']['A']
    app_b = case_1.parameters['df_application']['B']
    assert app_a['applied_cF']['min'] == pytest.approx(float(np.min(cf0_ref * sf)), rel=1e-13)
    assert app_a['applied_cF']['max'] == pytest.approx(float(np.max(cf0_ref * sf)), rel=1e-13)
    assert app_b['applied_cF']['min'] == pytest.approx(float(np.min(cf0_ref * app_b['scale_F'])), rel=1e-13)
    assert app_b['applied_cF']['max'] == pytest.approx(float(np.max(cf0_ref * app_b['scale_F'])), rel=1e-13)

    # R2-N2: low-level native preparation check perturbing scalar wall_thickness_mm directly.
    cfg_perturbed = replace(cfg_1, geometry=replace(cfg_1.geometry, t_wall_mm=0.35))
    outputs = []
    for cfg in (cfg_1, cfg_perturbed):
        source, _ = _native_preparation_3d.pack_input(cfg, None, lambda fl: fl.u_mps, 2_000_000)
        recorded_ranges: list[tuple] = []

        class _RangeProbe(PreparationObservers):
            def observe_range(self, key, record, cached, scalar):
                recorded_ranges.append((key, record.minimum, record.maximum))
                super().observe_range(key, record, cached, scalar)

        _, detached = native_preparation.run_volume_preparation(
            'prepare_flow_case', source, chi=None, allow=True,
            validate=lambda _stage, _side: None, policy=_RangeProbe(None), water_error=WaterStateError,
            per_cell_hx_transfer=True,
        )
        outputs.append((detached, recorded_ranges))
    (det_1, rng_1), (det_2, rng_2) = outputs
    np.testing.assert_array_equal(det_1.sides[0].forchheimer_scale_field,
                                  det_2.sides[0].forchheimer_scale_field)
    np.testing.assert_array_equal(det_1.total_porosity, det_2.total_porosity)
    np.testing.assert_array_equal(det_1.thermal_fields.hydraulic_diameter_m,
                                  det_2.thermal_fields.hydraulic_diameter_m)
    assert rng_1 == rng_2 and rng_1


# ── 4. Axis permutation/reversal, persistence/reload, M1/M2/H2 & resume ──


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
    assert res_neg.run_status['converged'] is True and res_pos.run_status['converged'] is True
    assert res_neg.metadata['reporting_reference']['dP_A'] == pytest.approx(
        res_pos.metadata['reporting_reference']['dP_A'], rel=1e-4,
    )
    assert res_neg.metadata['reporting_reference']['Q'] == pytest.approx(
        res_pos.metadata['reporting_reference']['Q'], rel=1e-4,
    )

    # M5 item 4: verify cell-by-cell marker positions after reversal (dir=1) and axis permutation (dir=3).
    solver_mod = extensions.load('solver').module
    for label, cfg_marker in (
        ('rev-x', _shanghai_like_cfg(
            l_mm=8.0, t_ctrl=[0.30, 0.45, 0.60], nx=6, ny=5, nz=3, domain=domain,
            bc_a=PartialBCConfig(dir=1, in_ctr=0.021, in_w=0.042, out_ctr=0.021, out_w=0.042),
            bc_b=PartialBCConfig(dir=2, in_ctr=0.091, in_w=0.182, out_ctr=0.091, out_w=0.182),
        )),
        ('perm-neg-y', _shanghai_like_cfg(
            l_mm=8.0, t_ctrl=[0.30, 0.45, 0.60], nx=6, ny=5, nz=3, domain=(0.060, 0.120, 0.042),
            bc_a=PartialBCConfig(dir=3, in_ctr=0.030, in_w=0.060, out_ctr=0.030, out_w=0.060),
            bc_b=PartialBCConfig(dir=0, in_ctr=0.060, in_w=0.120, out_ctr=0.060, out_w=0.120),
            ctrl_nx=1, ctrl_ny=3, order=2,
        )),
    ):
        case_m = prepare_case(cfg_marker, case_id=f'marker-{label}')
        shape = case_m.design_fields['cF_per_m'].shape
        marker = 1.5 + np.arange(int(np.prod(shape)), dtype=np.float64).reshape(shape) * 1e-3
        marked_case = _tamper_case(
            case_m,
            design_patch=lambda d, m=marker: d.__setitem__('forchheimer_scale_A', m),
            parameters_patch=lambda p, m=marker: p['df_application']['A'].update(
                scale_F_min=float(np.min(m)),
                scale_F_max=float(np.max(m)),
                scale_F_sha256=forchheimer_scale_digest(m),
            ),
        )
        nu = full_3d.Sco2NuConfig(**marked_case.parameters['sco2_nu'])
        data = saved_volume.saved_case(marked_case, shape, 8.0, 0.45, nu)
        run = solver_mod.Run3D(data, {}, f'marker-{label}', None, 1, lambda: False, lambda _p: None, lambda _d, _t: None, None)
        run.drive(lambda: True)
        snap = run.snapshot()
        axis_a = marked_case.parameters['prepared']['axes']['A']
        solver_axes = (axis_a['cross1_real_axis'], axis_a['stream_real_axis'], axis_a['cross2_real_axis'])
        eff_real = marked_case.design_fields['cF_per_m'] * marker
        expected = np.transpose(eff_real, solver_axes)
        if axis_a['is_reverse']:
            expected = expected[:, ::-1, :]
        np.testing.assert_allclose(
            np.asarray(snap['state.result.flow.0.forchheimer'], dtype=np.float64),
            expected.ravel(order='C'),
            rtol=1e-14, atol=0.0,
        )


def test_persistence_h2_m1_m2_and_negative_tampering(tmp_path):
    cfg = _shanghai_like_cfg(l_mm=8.0, t_ctrl=[0.30, 0.45, 0.60], nx=8, ny=6, nz=3)
    case = prepare_case(cfg, case_id='persist-g0')
    shape = (8, 6, 3)

    # Save & reload HDF5 with omitted scale_F on side A must roundtrip cleanly.
    path = tmp_path / 'graded.h5'
    save_case(case, path)
    reloaded = load_case(path)
    np.testing.assert_array_equal(reloaded.design_fields['forchheimer_scale_A'],
                                  case.design_fields['forchheimer_scale_A'])
    assert 'scale_F' not in reloaded.parameters['df_application']['A']

    # Explicit None for scale_F on side A must survive save -> load -> solve.
    with_none = _tamper_case(reloaded, parameters_patch=lambda p: p['df_application']['A'].__setitem__('scale_F', None))
    none_path = tmp_path / 'graded_none_a.h5'
    save_case(with_none, none_path)
    reloaded_none = load_case(none_path)
    res_none = run_case(reloaded_none)
    assert res_none.run_status['converged'] is True

    # Extremum-preserving permutation keeps scale_F_min/max identical so only SHA-256 catches it.
    arr_orig = case.design_fields['forchheimer_scale_A']
    arr_perm = arr_orig[::-1, :, :].copy()
    assert not np.array_equal(arr_perm, arr_orig)
    assert float(np.min(arr_perm)) == float(np.min(arr_orig))
    assert float(np.max(arr_perm)) == float(np.max(arr_orig))

    # R2-M4: valid control written via hdf5_data.write_record(..., 'CaseData') must reload cleanly.
    valid_raw_path = tmp_path / 'raw_valid_control.h5'
    hdf5_data.write_record(valid_raw_path, case, 'CaseData')
    reloaded_ctrl = load_case(valid_raw_path)
    np.testing.assert_array_equal(reloaded_ctrl.design_fields['forchheimer_scale_A'], arr_orig)

    # Negative tampering cases (H2, M3, R2-M3, R2-M4) with explicit expected error patterns.
    def _mutate_nonuniform_l(p):
        p['continuous_field']['L_bounds'] = [6.0, 8.0]
        p['continuous_field']['x_decision'][0] = 6.0

    tamper_cases = [
        ('missing_field', r'forchheimer_scale_A', _tamper_case(case, drop_design=('forchheimer_scale_A',))),
        ('missing_mode', r'scale_F_mode', _tamper_case(case, parameters_patch=lambda p: p['df_application']['A'].pop('scale_F_mode'))),
        ('unknown_mode', r'unknown scale_F_mode', _tamper_case(case, parameters_patch=lambda p: p['df_application']['A'].__setitem__('scale_F_mode', 'bogus'))),
        ('side_b_field_key', r'unsupported per-cell Forchheimer scale keys', _tamper_case(case, design_patch=lambda d: d.__setitem__('forchheimer_scale_B', d['forchheimer_scale_A'].copy()))),
        ('side_b_field_mode', r'supported only on side A', _tamper_case(case, parameters_patch=lambda p: p['df_application']['B'].__setitem__('scale_F_mode', 'field'))),
        ('scalar_sentinel_1', r'forbids scalar scale_F', _tamper_case(case, parameters_patch=lambda p: p['df_application']['A'].__setitem__('scale_F', 1.0))),
        ('scalar_sentinel_2', r'forbids scalar scale_F', _tamper_case(case, parameters_patch=lambda p: p['df_application']['A'].__setitem__('scale_F', 2.0))),
        ('missing_graded_flag', r'graded_t_study=True', _tamper_case(case, parameters_patch=lambda p: p.pop('graded_t_study'))),
        ('extremum_preserving_perm', r'scale_F_sha256 disagrees', _tamper_case(case, design_patch=lambda d: d.__setitem__('forchheimer_scale_A', arr_perm))),
        ('h2_missing_b_row', r'df_application\.B', _tamper_case(case, parameters_patch=lambda p: p['df_application'].pop('B'))),
        ('h2_missing_b_scale_f', r'df_application\.B\.scale_F', _tamper_case(case, parameters_patch=lambda p: p['df_application']['B'].pop('scale_F'))),
        ('h2_none_b_scale_f', r'requires numeric scale_F', _tamper_case(case, parameters_patch=lambda p: p['df_application']['B'].__setitem__('scale_F', None))),
        ('h2_wrong_b_scale_f', r'df_application\.B\.scale_F', _tamper_case(case, parameters_patch=lambda p: p['df_application']['B'].__setitem__('scale_F', 2.0))),
        ('h2_bad_b_applied_cf', r'applied_cF\.max disagrees', _tamper_case(case, parameters_patch=lambda p: p['df_application']['B']['applied_cF'].__setitem__('max', 1.0))),
        ('m3_wrong_t_wall_m', r'mean\(t_ctrl\)', _tamper_case(case, parameters_patch=lambda p: p.__setitem__('t_wall_m', 0.35e-3))),
        ('r2_m3_nonuniform_l', r'uniform L controls', _tamper_case(case, parameters_patch=_mutate_nonuniform_l)),
    ]
    for label, pattern, bad in tamper_cases:
        with pytest.raises(ValueError, match=pattern):
            validate_forchheimer_scale_field(bad, shape)
        with pytest.raises(ValueError, match=pattern):
            save_case(bad, tmp_path / f'bad_save_{label}.h5')
        # Bypass save_case with real 'CaseData' record kind so load_case executes business validation.
        raw_path = tmp_path / f'raw_bad_{label}.h5'
        hdf5_data.write_record(raw_path, bad, 'CaseData')
        with pytest.raises(ValueError, match=pattern):
            load_case(raw_path)
        with pytest.raises(ValueError, match=pattern):
            run_case(bad)

    # Extra field on a legacy uniform case must also fail.
    uniform_case = prepare_case(_uniform_cfg(l_mm=7.0, t_mm=0.6, nx=8, ny=6, nz=3), case_id='u-extra')
    bad_extra = _tamper_case(uniform_case, design_patch=lambda d: d.__setitem__('forchheimer_scale_A', np.ones(shape)))
    with pytest.raises(ValueError, match='graded_t_study=True'):
        validate_forchheimer_scale_field(bad_extra, shape)

    # M1 + R2-M2: finish_saved_case must reject tampered packed data['sides'] and data['solve_b']=False.
    nu = full_3d.Sco2NuConfig(**case.parameters['sco2_nu'])
    base_packed = saved_volume.pack_input(case, shape, 8.0, nu)
    for patch_fn in (
        lambda s: s[0].__setitem__('forchheimer_scale_field', None),
        lambda s: s[0].__setitem__('forchheimer_scale_field', arr_perm),
        lambda s: s[1].__setitem__('forchheimer_scale_field', arr_orig.copy()),
        lambda s: s[0].__setitem__('scales', (s[0]['scales'][0], 1.5, s[0]['scales'][2])),
        lambda s: s[1].__setitem__('scales', (s[1]['scales'][0], 1.0, s[1]['scales'][2])),
    ):
        tampered_data = dict(base_packed)
        tampered_sides = [dict(base_packed['sides'][0]), dict(base_packed['sides'][1])]
        patch_fn(tampered_sides)
        tampered_data['sides'] = tuple(tampered_sides)
        with pytest.raises(ValueError):
            saved_volume.finish_saved_case(case, tampered_data, 8.0, 0.45, nu)

    # R2-M2: disabling solve_b after pack_input must be rejected by finish_saved_case.
    tampered_solve_b = dict(base_packed, solve_b=False)
    with pytest.raises(ValueError, match='solve_b'):
        saved_volume.finish_saved_case(case, tampered_solve_b, 8.0, 0.45, nu)

    # M2: mutating a writable input copy after Run3D construction must not corrupt report or solve.
    solver_mod = extensions.load('solver').module
    data_m2 = saved_volume.saved_case(case, shape, 8.0, 0.45, nu)
    writable = np.array(data_m2['sides'][0]['forchheimer_scale_field'], dtype=np.float64, copy=True)
    orig_min, orig_max = float(np.min(writable)), float(np.max(writable))
    sides_m2 = (dict(data_m2['sides'][0], forchheimer_scale_field=writable), data_m2['sides'][1])
    data_m2 = dict(data_m2, sides=sides_m2)
    run_m2 = solver_mod.Run3D(data_m2, {}, 'm2-owned', None, 1, lambda: False, lambda _p: None, lambda _d, _t: None, None)
    writable.fill(9.0)
    del writable, sides_m2, data_m2
    run_m2.drive(lambda: True)
    snap_m2 = run_m2.snapshot()
    run_m2.drive(None)
    capture_m2 = run_m2.take_result()
    report_m2 = json.loads(capture_m2['report'])
    eff_a_m2 = report_m2['effective_settings']['flow']['sides']['A']
    assert eff_a_m2['scale_F_mode'] == 'field'
    assert 'scale_F' not in eff_a_m2
    assert eff_a_m2['scale_F_min'] == pytest.approx(orig_min, rel=1e-14)
    assert eff_a_m2['scale_F_max'] == pytest.approx(orig_max, rel=1e-14)
    snap_sf = np.asarray(snap_m2['input.a.forchheimer_scale_field'], dtype=np.float64)
    assert float(np.min(snap_sf)) == pytest.approx(orig_min, rel=1e-14)
    assert float(np.max(snap_sf)) == pytest.approx(orig_max, rel=1e-14)

    # Native Run3D boundary rejections: non-unit scalar, wrong length, NaN, Inf, zero, negative, active/inactive side B field.
    base_data = saved_volume.saved_case(case, shape, 8.0, 0.45, nu)
    n_cells = int(np.prod(shape))
    native_bad_specs = [
        (r'forchheimer_scale == 1\.0', lambda d, s: s[0].__setitem__('scales', (s[0]['scales'][0], 1.5, s[0]['scales'][2]))),
        (r'full 3D array extent mismatch', lambda d, s: s[0].__setitem__('forchheimer_scale_field', np.ones(n_cells - 1, dtype=np.float64))),
        (r'invalid full 3D field coefficient', lambda d, s: s[0].__setitem__('forchheimer_scale_field', np.full(shape, np.nan, dtype=np.float64))),
        (r'invalid full 3D field coefficient', lambda d, s: s[0].__setitem__('forchheimer_scale_field', np.full(shape, np.inf, dtype=np.float64))),
        (r'invalid full 3D field coefficient', lambda d, s: s[0].__setitem__('forchheimer_scale_field', np.zeros(shape, dtype=np.float64))),
        (r'invalid full 3D field coefficient', lambda d, s: s[0].__setitem__('forchheimer_scale_field', np.full(shape, -1.0, dtype=np.float64))),
        (r'forchheimer_scale == 1\.0', lambda d, s: s[1].__setitem__('forchheimer_scale_field', np.ones(shape, dtype=np.float64))),
        # R2-L1: isolate inactive-B rejection with neutral scalar 1.0 and explicit solve_b=False.
        (r'inactive full 3D side B cannot set forchheimer_scale_field', lambda d, s: (
            d.__setitem__('solve_b', False),
            s[1].__setitem__('scales', (s[1]['scales'][0], 1.0, s[1]['scales'][2])),
            s[1].__setitem__('forchheimer_scale_field', np.ones(shape, dtype=np.float64)),
        )),
    ]
    for pattern, patch_fn in native_bad_specs:
        bad_data = dict(base_data)
        bad_sides = [dict(base_data['sides'][0]), dict(base_data['sides'][1])]
        patch_fn(bad_data, bad_sides)
        bad_data['sides'] = tuple(bad_sides)
        with pytest.raises((solver_mod.VolumeError, ValueError), match=pattern):
            solver_mod.Run3D(bad_data, {}, 'neg-native', None, 1, lambda: False, lambda _p: None, lambda _d, _t: None, None)


def test_checkpoint_resume_and_run_state_identity():
    solver_path = str(extensions.load('solver').path)
    control = RunControl(cpu_threads=1, native_library=solver_path)

    # 1. Legacy empty-field snapshot omits input.a.forchheimer_scale_field and matches independent run bytes.
    u_case = prepare_case(_uniform_cfg(l_mm=7.0, t_mm=0.6, nx=8, ny=6, nz=3), case_id='ckpt-legacy')
    u_snaps_1: list[dict] = []
    u_snaps_2: list[dict] = []
    for bucket in (u_snaps_1, u_snaps_2):
        full_3d.run_case(
            u_case, control,
            checkpoint=lambda snap, b=bucket: b.append(snap),
            checkpoint_due=lambda b=bucket: len(b) == 0,
        )
    assert u_snaps_1 and 'input.a.forchheimer_scale_field' not in u_snaps_1[0]
    u_input_keys = sorted(k for k in u_snaps_1[0] if k.startswith('input.'))
    assert u_input_keys == sorted(k for k in u_snaps_2[0] if k.startswith('input.'))
    for key in u_input_keys:
        assert np.array_equal(u_snaps_1[0][key], u_snaps_2[0][key])

    # 2. Field-mode snapshot records input.a.forchheimer_scale_field, resumes cleanly, and rejects cross-mode resume.
    g_case = prepare_case(_shanghai_like_cfg(l_mm=7.0, t_ctrl=[0.6, 0.6, 0.6], nx=8, ny=6, nz=3), case_id='ckpt-graded')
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

    # Same-build bidirectional cross-resume (field -> empty and empty -> field) must fail.
    with pytest.raises(ValueError):
        full_3d.run_case(u_case, control, resume_state=g_snaps[0])
    with pytest.raises(ValueError):
        full_3d.run_case(g_case, control, resume_state=u_snaps_1[0])

    # Shifted field must be rejected by native state identity check.
    shifted_arr = g_case.design_fields['forchheimer_scale_A'] * 1.02
    shifted_case = _tamper_case(
        g_case,
        design_patch=lambda d: d.__setitem__('forchheimer_scale_A', shifted_arr),
        parameters_patch=lambda p: p['df_application']['A'].update(
            scale_F_min=float(np.min(shifted_arr)),
            scale_F_max=float(np.max(shifted_arr)),
            scale_F_sha256=forchheimer_scale_digest(shifted_arr),
        ),
    )
    with pytest.raises(ValueError, match='forchheimer_scale_field'):
        full_3d.run_case(shifted_case, control, resume_state=g_snaps[0])


# ── 5. Unified velocity + mass-flow preflight ────────────────────────


def test_unified_preflight_velocity_massflow_reverse_port_and_nonmonotonic_dh():
    # 2D bilinear t(x,y) with reverse partial opening on side B (dir=3 -> entry face j=Ny-1).
    # Choose distinct t along both x and y so closed-port cells and opposite face (j=0) differ from open entry face.
    cfg_v = _shanghai_like_cfg(
        l_mm=8.0, t_ctrl=[0.30, 0.55, 0.40, 0.60],
        nx=8, ny=6, nz=3, ctrl_nx=2, ctrl_ny=2, order=1,
        u_a=10.0, u_b=0.20, allow_extrap=False,
        bc_b=PartialBCConfig(dir=3, in_ctr=0.145, in_w=0.060, out_ctr=0.037, out_w=0.060),
    )
    case_v = prepare_case(cfg_v, case_id='preflight-vel')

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

    # Independently verify recorded inlet Re min/max over positive-opening cells on true entry faces (A: i=0, B: j=Ny-1).
    dh = case_v.parameters['thermal_geometry']['fields']['D_h']
    air_m = fluid_props.get('air')
    water_m = fluid_props.get('water')
    rho_a = float(air_m.rho(cfg_v.fluid_A.T_in_K, cfg_v.fluid_A.P_in_Pa))
    mu_a = float(air_m.mu(cfg_v.fluid_A.T_in_K, cfg_v.fluid_A.P_in_Pa))
    rho_b = float(water_m.rho(cfg_v.fluid_B.T_in_K, cfg_v.fluid_B.P_in_Pa))
    mu_b = float(water_m.mu(cfg_v.fluid_B.T_in_K, cfg_v.fluid_B.P_in_Pa))
    open_a = np.asarray(case_v.parameters['prepared']['openings']['A']['inlet']) > 0
    open_b = np.asarray(case_v.parameters['prepared']['openings']['B']['inlet']) > 0
    re_a_cells = rho_a * float(case_v.parameters['u_A']) * dh[0, :, :][open_a] / mu_a
    re_b_cells = rho_b * float(case_v.parameters['u_B']) * dh[:, -1, :][open_b] / mu_b
    re_b_opposite = rho_b * float(case_v.parameters['u_B']) * dh[:, 0, :][open_b] / mu_b
    assert float(np.max(re_b_cells)) < float(np.min(re_b_opposite))

    for case_checked in (case_v, case_m):
        re_rows = {
            row['side']: row
            for row in case_checked.metadata['applicability_inputs']
            if row.get('stage') == 'inlet-preflight'
            and row.get('layout') == 'inlet-open-cells'
            and row.get('quantity') == 'Re'
        }
        assert re_rows['A']['minimum'][0] == pytest.approx(float(np.min(re_a_cells)), rel=1e-12)
        assert re_rows['A']['maximum'][0] == pytest.approx(float(np.max(re_a_cells)), rel=1e-12)
        assert re_rows['B']['minimum'][0] == pytest.approx(float(np.min(re_b_cells)), rel=1e-12)
        assert re_rows['B']['maximum'][0] == pytest.approx(float(np.max(re_b_cells)), rel=1e-12)

    # Fully blocked opening must fail on both velocity and mass-flow paths.
    cfg_blocked = _shanghai_like_cfg(
        l_mm=8.0, t_ctrl=[0.30, 0.45, 0.60], nx=8, ny=6, nz=3,
        bc_b=PartialBCConfig(dir=3, in_ctr=0.145, in_w=1e-21, out_ctr=0.037, out_w=0.042),
    )
    with pytest.raises(ValueError):
        prepare_case(cfg_blocked, case_id='preflight-blocked-v')
    with pytest.raises(ValueError):
        prepare_inlet_mass_capacities(cfg_blocked)

    # Non-monotonic D_h counterexample at L=8 mm: t=0.3022362 -> 0.3022382 mm raises D_h.
    cfg_nm = _shanghai_like_cfg(
        l_mm=8.0, t_ctrl=[0.3022362, 0.3022372, 0.3022382],
        nx=8, ny=8, nz=3, ctrl_nx=1, ctrl_ny=3, order=1,
        u_a=10.0, u_b=0.20, allow_extrap=True,
    )
    case_nm = prepare_case(cfg_nm, case_id='preflight-nonmono')
    dh_nm = case_nm.parameters['thermal_geometry']['fields']['D_h']
    assert float(dh_nm[0, -1, 0]) > float(dh_nm[0, 0, 0])

    # High-Re inlet must still fail under allow_extrap=False.
    cfg_high_re = _shanghai_like_cfg(
        l_mm=8.0, t_ctrl=[0.30, 0.45, 0.60],
        nx=8, ny=8, nz=3, ctrl_nx=1, ctrl_ny=3, order=2,
        u_a=24.0, u_b=0.20, allow_extrap=False,
    )
    cfg_high_re = replace(cfg_high_re, fluid_A=replace(cfg_high_re.fluid_A, T_in_K=300.0, P_in_Pa=450000.0))
    with pytest.raises(ValueError, match='outside .* Nu window'):
        prepare_case(cfg_high_re, case_id='preflight-high-re')


# ── 6. End-to-end G-3 admission, H1 tampering, Layer A smooth & legacy ──


@pytest.mark.parametrize('with_other_transfers', [False, True])
def test_end_to_end_g3_admission_eligibility_and_reload(with_other_transfers, tmp_path):
    if with_other_transfers:
        cfg = _shanghai_like_cfg(
            l_mm=8.0, t_ctrl=[0.35, 0.45, 0.55],
            nx=10, ny=6, nz=3, domain=(1.0, 0.25, 0.25), u_a=10.0, u_b=0.20,
        )
    else:
        # Clean single-flag 7/0.6 Shanghai control: u_a=10.0 inside Gyroid air calibration window [8.01, 22.45].
        cfg = _shanghai_like_cfg(
            l_mm=7.0, t_ctrl=[0.60, 0.60, 0.60],
            nx=8, ny=6, nz=3, domain=(0.182, 0.042, 0.042), u_a=10.0, u_b=0.20,
            bc_b=PartialBCConfig(dir=3, in_ctr=0.091, in_w=0.182, out_ctr=0.091, out_w=0.182),
        )

    case = prepare_case(cfg, case_id=f'g3-{with_other_transfers}')
    result = run_case(case)
    assert result.run_status['converged'] is True

    def _audit(field_result):
        qual_strict, _, pol_strict = _audit_policy(field_result, allow_transfer=False)
        assert qual_strict['design']['eligible'] is False
        assert qual_strict['optimization']['passed'] is False
        assert pol_strict['formal_eligible'] is False
        assert pol_strict['exploration_eligible'] is False

        qual, _, pol = _audit_policy(field_result, allow_transfer=True)
        assert pol['formal_eligible'] is False
        assert pol['exploration_eligible'] is True
        assert 'graded_t_uncalibrated_closures' in pol['exceptions_used']
        if with_other_transfers:
            assert 'graded_t_per_cell_rule_c' in pol['exceptions_used']
        else:
            # Clean single-flag control must have zero other transfer or speed extrapolation flags.
            assert list(qual['design'].get('transfer_flags') or ()) == ['graded_t_uncalibrated_closures']
            assert not (qual['design'].get('speed_extrapolation_flags') or ())
            assert pol['transfer_flags'] == ['graded_t_uncalibrated_closures']
            assert pol['extrapolation_flags'] == []
        assert 'scale_F' not in pol['drag_sources']['A']
        assert pol['drag_sources']['A']['scale_F_mode'] == 'field'
        return pol

    pol_mem = _audit(result)
    res_path = tmp_path / 'g3_result.h5'
    save_result(result, res_path)
    # Selective readers using ArrayDescriptor must also validate cleanly on valid results.
    header = load_result_header(res_path)
    assert 'L_field_m' in header.available_design_fields
    assert 'forchheimer_scale_A' in header.metadata['design_fields']
    ta_field = load_result_field(res_path, 'Ta')
    assert ta_field.values.shape == (10 if with_other_transfers else 8, 6, 3)

    pol_reloaded = _audit(load_result(res_path))
    assert pol_reloaded['exceptions_used'] == pol_mem['exceptions_used']
    assert pol_reloaded['formal_eligible'] is False
    assert pol_reloaded['exploration_eligible'] is True


def test_h1_result_provenance_tampering_and_layer_a_smooth(tmp_path):
    # Layer A (R2-N1): cfd_smooth graded_t_study=True without per_cell_hx_transfer stays exploration-only.
    cfg_smooth = _shanghai_like_cfg(
        l_mm=7.0, t_ctrl=[0.40, 0.50, 0.60],
        nx=8, ny=6, nz=3, domain=(0.182, 0.042, 0.042),
        per_cell=False, graded_t_study=True, df_mode='cfd_smooth', u_a=10.0, u_b=0.20,
    )
    case_smooth = prepare_case(cfg_smooth, case_id='layer-a-smooth')
    res_smooth = run_case(case_smooth)
    smooth_path = tmp_path / 'layer_a_smooth.h5'
    save_result(res_smooth, smooth_path)
    res_smooth_loaded = load_result(smooth_path)
    qual_s, _, pol_s = _audit_policy(res_smooth_loaded, allow_transfer=True)
    assert qual_s['design']['eligible'] is False
    assert pol_s['formal_eligible'] is False
    assert pol_s['exploration_eligible'] is True
    assert pol_s['transfer_flags'] == ['graded_t_uncalibrated_closures']
    _, _, pol_s_strict = _audit_policy(res_smooth_loaded, allow_transfer=False)
    assert pol_s_strict['formal_eligible'] is False and pol_s_strict['exploration_eligible'] is False

    # R2-H1: Layer A study_reference_geometry_mm with dropped or False graded_t_study must fail everywhere.
    for s_label, s_patch in (
        ('smooth_pop_flag', lambda p: p.pop('graded_t_study')),
        ('smooth_false_flag', lambda p: p.__setitem__('graded_t_study', False)),
    ):
        bad_smooth_case = _tamper_case(case_smooth, parameters_patch=s_patch)
        with pytest.raises(ValueError, match='graded_t_study=True'):
            validate_forchheimer_scale_field(bad_smooth_case, (8, 6, 3))
        with pytest.raises(ValueError, match='graded_t_study=True'):
            save_case(bad_smooth_case, tmp_path / f'{s_label}_case.h5')
        raw_sc = tmp_path / f'raw_{s_label}_case.h5'
        hdf5_data.write_record(raw_sc, bad_smooth_case, 'CaseData')
        with pytest.raises(ValueError, match='graded_t_study=True'):
            load_case(raw_sc)

        bad_smooth_res = _tamper_result(res_smooth, metadata_patch=lambda m, fn=s_patch: fn(m['parameters']))
        with pytest.raises(ValueError, match='graded_t_study=True'):
            save_result(bad_smooth_res, tmp_path / f'{s_label}_res.h5')
        raw_sr = tmp_path / f'raw_{s_label}_res.h5'
        hdf5_data.write_record(raw_sr, bad_smooth_res, 'FieldResult')
        with pytest.raises(ValueError, match='graded_t_study=True'):
            load_result(raw_sr)
        with pytest.raises(ValueError, match='graded_t_study=True'):
            load_result_header(raw_sr)
        with pytest.raises(ValueError, match='graded_t_study=True'):
            load_result_field(raw_sr, 'Ta')
        qual_sb, _, pol_sb = _audit_policy(bad_smooth_res, allow_transfer=True)
        assert qual_sb['design']['eligible'] is False, s_label
        assert qual_sb['optimization']['passed'] is False, s_label
        assert pol_sb['formal_eligible'] is False, s_label
        assert pol_sb['exploration_eligible'] is False, s_label

    # Layer B (H1 + R2-M1 + R2-M3): clean 7/0.6 Rule C result with no other transfer flags.
    cfg_clean = _shanghai_like_cfg(
        l_mm=7.0, t_ctrl=[0.60, 0.60, 0.60],
        nx=8, ny=6, nz=3, domain=(0.182, 0.042, 0.042), u_a=10.0, u_b=0.20,
        bc_b=PartialBCConfig(dir=3, in_ctr=0.091, in_w=0.182, out_ctr=0.091, out_w=0.182),
    )
    ref = run_case(prepare_case(cfg_clean, case_id='h1-clean'))

    def _res_nonuniform_l(m):
        m['parameters']['continuous_field']['L_bounds'] = [6.0, 7.0]
        m['parameters']['continuous_field']['x_decision'][0] = 6.0

    h1_tampers = [
        ('drop_graded_t_study', lambda m: m['parameters'].pop('graded_t_study')),
        ('drop_scale_field_a', lambda m: m['design_fields'].pop('forchheimer_scale_A')),
        ('bad_campaign_a', lambda m: m['parameters']['df_application']['A'].__setitem__('campaign', 'invalid')),
        ('drop_b_scale_f', lambda m: m['parameters']['df_application']['B'].pop('scale_F')),
        ('wrong_eff_min', lambda m: m['effective_settings']['flow']['sides']['A'].__setitem__('scale_F_min', 9.0)),
        # R2-M1 duplicate df_metadata & effective_settings conflicts:
        ('df_meta_a_scalar', lambda m: m['df_metadata']['A'].__setitem__('scale_F', 1.0)),
        ('df_meta_b_scalar_1', lambda m: m['df_metadata']['B'].__setitem__('scale_F', 1.0)),
        ('df_meta_a_mode_scalar', lambda m: m['df_metadata']['A'].__setitem__('scale_F_mode', 'scalar')),
        ('df_meta_a_min_9', lambda m: m['df_metadata']['A'].__setitem__('scale_F_min', 9.0)),
        ('df_meta_a_zero_sha', lambda m: m['df_metadata']['A'].__setitem__('scale_F_sha256', '0' * 64)),
        ('eff_a_unsolved', lambda m: m['effective_settings']['flow']['sides']['A'].__setitem__('solved', False)),
        ('eff_b_bogus_mode', lambda m: m['effective_settings']['flow']['sides']['B'].__setitem__('scale_F_mode', 'bogus')),
        # R3-M1 duplicate water applied_cF summary conflict:
        ('r3_m1_df_meta_b_applied_cf', lambda m: m['df_metadata']['B']['applied_cF'].__setitem__('max', 1.0)),
        # R2-M3 non-uniform L on persisted result:
        ('r2_m3_res_nonuniform_l', _res_nonuniform_l),
    ]
    _, _, pol_ref = _audit_policy(ref, allow_transfer=True)
    assert pol_ref['drag_sources']['B'].get('source_conflict') is None
    for label, patch_fn in h1_tampers:
        bad_res = _tamper_result(ref, metadata_patch=patch_fn)
        with pytest.raises(ValueError):
            save_result(bad_res, tmp_path / f'bad_res_{label}.h5')
        raw_res_path = tmp_path / f'raw_bad_res_{label}.h5'
        hdf5_data.write_record(raw_res_path, bad_res, 'FieldResult')
        with pytest.raises(ValueError):
            load_result(raw_res_path)
        with pytest.raises(ValueError):
            load_result_header(raw_res_path)
        with pytest.raises(ValueError):
            load_result_field(raw_res_path, 'Ta')
        # In-memory re-audit must also block BOTH formal and exploration eligibility.
        qual_b, _, pol_b = _audit_policy(bad_res, allow_transfer=True)
        assert qual_b['design']['eligible'] is False, label
        assert qual_b['optimization']['passed'] is False, label
        assert pol_b['formal_eligible'] is False, label
        assert pol_b['exploration_eligible'] is False, label
        if label == 'r3_m1_df_meta_b_applied_cf':
            assert pol_b['drag_sources']['B'].get('source_conflict') is True


def test_legacy_continuous_frozen_transfer_remains_rejected():
    # Legacy continuous 7/0.6 trend without per_cell_hx_transfer must stay rejected.
    cfg_legacy = _shanghai_like_cfg(
        l_mm=7.0, t_ctrl=[0.55, 0.60, 0.60],
        nx=10, ny=6, nz=3, domain=(0.182, 0.042, 0.042),
        per_cell=False, graded_t_study=False, t_wall_ref=0.60, u_a=10.0,
    )
    case = prepare_case(cfg_legacy, case_id='legacy-cont-reject')
    result = run_case(case)
    _, _, pol = _audit_policy(result, allow_transfer=True)
    assert pol['formal_eligible'] is False
    assert pol['exploration_eligible'] is False


def test_seed_drag_constant_field_parity_and_d1_isolation():
    # Verify gated seed_drag keeps exact scalar seeds for constant per-cell fields,
    # uses spatial average for graded fields, and preserves naive average for legacy spatial runs.
    solver_path = str(extensions.load('solver').path)
    control = RunControl(cpu_threads=1, native_library=solver_path)

    def _first_snap(case):
        snaps: list[dict] = []
        full_3d.run_case(
            case, control,
            checkpoint=lambda snap: snaps.append(snap),
            checkpoint_due=lambda: len(snaps) == 0,
        )
        assert snaps
        return snaps[0]

    def _naive_average(arr: np.ndarray) -> float:
        total = 0.0
        for val in np.asarray(arr, dtype=np.float64).ravel():
            total += float(val)
        return total / int(arr.size)

    # 1 & 2: uniform scalar vs constant per-cell field must produce bit-identical drag_k / drag_cf.
    u_case = prepare_case(_uniform_cfg(l_mm=6.8, t_mm=0.55, nx=13, ny=7, nz=7), case_id='seed-uniform')
    c_case = prepare_case(
        _shanghai_like_cfg(l_mm=6.8, t_ctrl=[0.55, 0.55, 0.55], nx=13, ny=7, nz=7, t_wall_ref=0.55),
        case_id='seed-const-percell',
    )
    u_snap = _first_snap(u_case)
    c_snap = _first_snap(c_case)
    assert np.array_equal(c_snap['state.drag_k'], u_snap['state.drag_k'])
    assert np.array_equal(c_snap['state.drag_cf'], u_snap['state.drag_cf'])

    # 3: non-constant graded-t field must use the spatial average rather than cell [0].
    g_case = prepare_case(
        _shanghai_like_cfg(l_mm=8.0, t_ctrl=[0.30, 0.45, 0.60], nx=10, ny=6, nz=3, t_wall_ref=0.45),
        case_id='seed-graded-percell',
    )
    g_snap = _first_snap(g_case)
    g_k = np.asarray(g_case.design_fields['K_m2'], dtype=np.float64)
    g_cf_a = (
        np.asarray(g_case.design_fields['cF_per_m'], dtype=np.float64)
        * np.asarray(g_case.design_fields['forchheimer_scale_A'], dtype=np.float64)
    )
    assert float(g_snap['state.drag_k'][0]) == pytest.approx(float(np.mean(g_k)), rel=1e-13)
    assert abs(float(g_snap['state.drag_k'][0]) - float(g_k.ravel()[0])) > 1e-12 * float(np.mean(g_k))
    assert float(g_snap['state.drag_cf'][0]) == pytest.approx(float(np.mean(g_cf_a)), rel=1e-13)
    assert abs(float(g_snap['state.drag_cf'][0]) - float(g_cf_a.ravel()[0])) > 1e-6 * float(np.mean(g_cf_a))

    # 4: legacy empty-field spatial path (D1 isolation) keeps naive spatial average.
    leg_cfg = replace(
        _shanghai_like_cfg(
            l_mm=6.8, t_ctrl=[0.55, 0.55, 0.55], nx=13, ny=7, nz=7,
            per_cell=False, graded_t_study=False, t_wall_ref=0.55,
        ),
        df_mode='cfd_smooth',
    )
    leg_case = prepare_case(leg_cfg, case_id='seed-legacy-spatial')
    leg_snap = _first_snap(leg_case)
    leg_k = np.asarray(leg_case.design_fields['K_m2'], dtype=np.float64)
    leg_cf = np.asarray(leg_case.design_fields['cF_per_m'], dtype=np.float64)
    assert float(leg_snap['state.drag_k'][0]) == _naive_average(leg_k)
    assert float(leg_snap['state.drag_cf'][0]) == _naive_average(leg_cf)
    assert float(leg_snap['state.drag_k'][0]) != float(leg_k.ravel()[0]) or float(leg_snap['state.drag_cf'][0]) != float(leg_cf.ravel()[0])
