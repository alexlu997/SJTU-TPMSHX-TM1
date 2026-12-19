"""PR L0 regression and unit tests for opt-in graded-L and coupled (L, t) per-cell Rule C."""
from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pytest

from tm1.cpp_interface import _native_df, _native_preparation_3d, native_preparation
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
    load_result_design_field,
    load_result_field,
    load_result_header,
    save_result,
)
from tm1.model_configs.model_parameters import load_preparation_df_parameters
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
from tm1.solvers import full_3d
from tm1.solvers.api import run_case

_WATER_GYROID_SF = float(load_preparation_df_parameters()['hx']['sf']['water']['Gyroid'])


def _continuous_spec(
    l_ctrl: list[float],
    t_ctrl: list[float],
    *,
    nx: int = 3,
    ny: int = 1,
    nz: int | None = None,
    order: int = 2,
    symmetric_y: bool = False,
    l_bounds: list[float] | None = None,
    t_bounds: list[float] | None = None,
) -> dict:
    half_y = (ny + 1) // 2 if symmetric_y else ny
    count = nx * half_y * (1 if nz is None else nz)
    assert len(l_ctrl) == count and len(t_ctrl) == count
    spec: dict = {
        'n_ctrl_x': nx,
        'n_ctrl_y': ny,
        'spline_order': order,
        'symmetric_y': symmetric_y,
        'L_bounds': list(l_bounds if l_bounds is not None else [min(l_ctrl), max(l_ctrl)]),
        't_bounds': list(t_bounds if t_bounds is not None else [min(t_ctrl), max(t_ctrl)]),
        'x_decision': list(l_ctrl) + list(t_ctrl),
    }
    if nz is not None:
        spec['n_ctrl_z'] = nz
    return spec


def _graded_l_cfg(
    *,
    l_ctrl: list[float] | None = None,
    t_mm: float = 0.45,
    t_ctrl: list[float] | None = None,
    nx: int = 12,
    ny: int = 8,
    nz: int = 4,
    per_cell: bool = True,
    graded_l_study: bool = True,
    graded_t_study: bool = False,
    graded_lt_sensitivity_study: bool = False,
    df_mode: str = 'experimental',
    u_a: float = 10.0,
    u_b: float = 0.20,
    mass_flow_a: float | None = None,
    mass_flow_b: float | None = None,
    domain: tuple[float, float, float] = (0.182, 0.042, 0.042),
    bc_a: PartialBCConfig | None = None,
    bc_b: PartialBCConfig | None = None,
    fixed_port_x_cells: tuple[int, ...] | None = None,
    l_cell_ref: float | None = None,
    t_wall_ref: float | None = None,
    l_bounds: list[float] | None = None,
    t_bounds: list[float] | None = None,
    allow_extrap: bool = True,
    ctrl_nx: int = 3,
    ctrl_ny: int = 1,
    ctrl_nz: int | None = None,
    order: int = 2,
    symmetric_y: bool = False,
) -> ComputeConfig:
    half_y = (ctrl_ny + 1) // 2 if symmetric_y else ctrl_ny
    count = ctrl_nx * half_y * (1 if ctrl_nz is None else ctrl_nz)
    if l_ctrl is None:
        l_ctrl = [6.0, 7.0, 8.0] if count == 3 else [7.0] * count
    if t_ctrl is None:
        t_ctrl = [t_mm] * count
    l_ref = float(np.mean(l_ctrl)) if l_cell_ref is None else float(l_cell_ref)
    t_ref = float(np.mean(t_ctrl)) if t_wall_ref is None else float(t_wall_ref)
    if bc_a is None:
        bc_a = PartialBCConfig(
            dir=0, in_ctr=0.5 * domain[1], in_w=domain[1],
            out_ctr=0.5 * domain[1], out_w=domain[1],
        )
    if bc_b is None:
        bc_b = PartialBCConfig(
            dir=3,
            in_ctr=0.154 if domain[0] == 0.182 else 0.70 * domain[0],
            in_w=0.042 if domain[0] == 0.182 else 0.22 * domain[0],
            out_ctr=0.028 if domain[0] == 0.182 else 0.20 * domain[0],
            out_w=0.042 if domain[0] == 0.182 else 0.22 * domain[0],
        )
    return ComputeConfig(
        fluid_A=FluidConfig(
            type='air', u_mps=u_a, T_in_K=420.0, P_in_Pa=150000.0,
            mass_flow_kg_s=mass_flow_a,
        ),
        fluid_B=FluidConfig(
            type='water', u_mps=u_b, T_in_K=300.0, P_in_Pa=120000.0,
            mass_flow_kg_s=mass_flow_b,
        ),
        geometry=GeometryConfig(
            tpms='Gyroid', L_cell_mm=l_ref, t_wall_mm=t_ref,
            k_s_W_mK=16.0, L_dom_m=domain[0], H_dom_m=domain[1], Lz_m=domain[2],
        ),
        solver=SolverConfig(Nx=nx, Ny=ny, Nz=nz),
        bc_A=bc_a,
        bc_B=bc_b,
        zones=ZoneInputConfig(
            enabled=True,
            axis='continuous',
            config=_continuous_spec(
                l_ctrl, t_ctrl,
                nx=ctrl_nx, ny=ctrl_ny, nz=ctrl_nz, order=order,
                symmetric_y=symmetric_y,
                l_bounds=l_bounds if l_bounds is not None else [min(min(l_ctrl), 6.0), max(max(l_ctrl), 8.0)] if any(v != l_ctrl[0] for v in l_ctrl) else [l_ctrl[0], l_ctrl[0]],
                t_bounds=t_bounds if t_bounds is not None else [min(t_ctrl), max(t_ctrl)],
            ),
        ),
        extrap=ExtrapPolicy(allow=allow_extrap),
        flags=FeatureFlags(
            fixed_port_x_cells=fixed_port_x_cells,
            per_cell_hx_transfer=per_cell,
            graded_t_study=graded_t_study,
            graded_l_study=graded_l_study,
            graded_lt_sensitivity_study=graded_lt_sensitivity_study,
        ),
        df_mode=df_mode,
    )


def _uniform_cfg(
    *,
    l_mm: float = 7.0,
    t_mm: float = 0.6,
    nx: int = 12,
    ny: int = 8,
    nz: int = 4,
    u_a: float = 10.0,
    u_b: float = 0.20,
    domain: tuple[float, float, float] = (0.182, 0.042, 0.042),
    bc_a: PartialBCConfig | None = None,
    bc_b: PartialBCConfig | None = None,
    allow_extrap: bool = True,
) -> ComputeConfig:
    if bc_a is None:
        bc_a = PartialBCConfig(
            dir=0, in_ctr=0.5 * domain[1], in_w=domain[1],
            out_ctr=0.5 * domain[1], out_w=domain[1],
        )
    if bc_b is None:
        bc_b = PartialBCConfig(
            dir=3,
            in_ctr=0.154 if domain[0] == 0.182 else 0.70 * domain[0],
            in_w=0.042 if domain[0] == 0.182 else 0.22 * domain[0],
            out_ctr=0.028 if domain[0] == 0.182 else 0.20 * domain[0],
            out_w=0.042 if domain[0] == 0.182 else 0.22 * domain[0],
        )
    return ComputeConfig(
        fluid_A=FluidConfig(type='air', u_mps=u_a, T_in_K=420.0, P_in_Pa=150000.0),
        fluid_B=FluidConfig(type='water', u_mps=u_b, T_in_K=300.0, P_in_Pa=120000.0),
        geometry=GeometryConfig(
            tpms='Gyroid', L_cell_mm=l_mm, t_wall_mm=t_mm,
            k_s_W_mK=16.0, L_dom_m=domain[0], H_dom_m=domain[1], Lz_m=domain[2],
        ),
        solver=SolverConfig(Nx=nx, Ny=ny, Nz=nz),
        bc_A=bc_a,
        bc_B=bc_b,
        extrap=ExtrapPolicy(allow=allow_extrap),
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


# ── 1. Config serialization, truth table, tolerance & D1 isolation ───


def test_graded_l_config_serialization_omits_false_flags_and_roundtrips():
    base = ComputeConfig()
    raw = base.to_dict()
    assert json.dumps(raw['flags'], separators=(',', ':')) == (
        '{"port_wall_refine":false,"variable_rho_cp":true,"temp_unit":"K"}'
    )
    assert 'graded_l_study' not in raw['flags']
    assert 'graded_lt_sensitivity_study' not in raw['flags']
    assert ComputeConfig.from_dict(raw) == base

    cfg_l = _graded_l_cfg(l_ctrl=[6.0, 7.0, 8.0], t_mm=0.35)
    d_l = cfg_l.to_dict()
    assert d_l['flags']['per_cell_hx_transfer'] is True
    assert d_l['flags']['graded_l_study'] is True
    assert 'graded_t_study' not in d_l['flags']
    assert 'graded_lt_sensitivity_study' not in d_l['flags']
    assert ComputeConfig.from_dict(d_l) == cfg_l

    cfg_lt = _graded_l_cfg(
        l_ctrl=[6.0, 7.0, 8.0], t_ctrl=[0.35, 0.45, 0.55],
        graded_l_study=False, graded_lt_sensitivity_study=True,
    )
    d_lt = cfg_lt.to_dict()
    assert d_lt['flags']['per_cell_hx_transfer'] is True
    assert d_lt['flags']['graded_lt_sensitivity_study'] is True
    assert 'graded_l_study' not in d_lt['flags']
    assert ComputeConfig.from_dict(d_lt) == cfg_lt


def test_graded_l_truth_table_tolerances_symmetric_y_and_d1_rejection(tmp_path):
    from tm1.applications.optimization.multi_condition_optimizer import run_multi_condition_optimization

    # Mutual exclusion across study flags.
    with pytest.raises(ValueError, match='mutually exclusive'):
        _graded_l_cfg(l_ctrl=[7.0, 7.0, 7.0], t_mm=0.45, graded_t_study=True, graded_l_study=True).validate()
    with pytest.raises(ValueError, match='mutually exclusive'):
        _graded_l_cfg(
            l_ctrl=[6.0, 7.0, 8.0], t_mm=0.45,
            graded_l_study=True, graded_lt_sensitivity_study=True,
        ).validate()

    # Experimental graded_l_study requires per_cell_hx_transfer=True; cfd_smooth Layer A allows False.
    with pytest.raises(ValueError, match='per_cell_hx_transfer=True'):
        _graded_l_cfg(per_cell=False, df_mode='experimental').validate()
    _graded_l_cfg(per_cell=False, df_mode='cfd_smooth').validate()

    # Coupled sensitivity always requires per_cell_hx_transfer=True.
    with pytest.raises(ValueError, match='per_cell_hx_transfer=True'):
        _graded_l_cfg(
            l_ctrl=[6.0, 7.0, 8.0], t_ctrl=[0.35, 0.45, 0.55],
            per_cell=False, graded_l_study=False, graded_lt_sensitivity_study=True,
            df_mode='cfd_smooth',
        ).validate()

    # 1e-12 mm tolerance inside/outside for uniform t lock and L_cell_mm == mean(L_ctrl).
    _graded_l_cfg(l_ctrl=[6.0, 7.0, 8.0], t_mm=0.45, t_wall_ref=0.45 + 5e-13).validate()
    with pytest.raises(ValueError, match='uniform t'):
        _graded_l_cfg(l_ctrl=[6.0, 7.0, 8.0], t_mm=0.45, t_wall_ref=0.45 + 5e-10).validate()
    _graded_l_cfg(l_ctrl=[6.0, 7.0, 8.0], t_mm=0.45, l_cell_ref=7.0 + 5e-13).validate()
    with pytest.raises(ValueError, match='mean\\(L_ctrl\\)'):
        _graded_l_cfg(l_ctrl=[6.0, 7.0, 8.0], t_mm=0.45, l_cell_ref=7.0 + 5e-10).validate()

    # Symmetric-y uses stored independent half controls for mean(L_ctrl).
    _graded_l_cfg(
        l_ctrl=[6.0, 7.0], t_mm=0.45, ctrl_nx=1, ctrl_ny=3, symmetric_y=True, l_cell_ref=6.5,
    ).validate()
    with pytest.raises(ValueError, match='mean\\(L_ctrl\\)'):
        _graded_l_cfg(
            l_ctrl=[6.0, 7.0], t_mm=0.45, ctrl_nx=1, ctrl_ny=3, symmetric_y=True, l_cell_ref=6.333333333333,
        ).validate()

    # Reject 2D, non-continuous, delta != 0, Diamond, wrong fluids, non-uniform t under graded_l.
    with pytest.raises(ValueError, match='3D'):
        _graded_l_cfg(nz=1).validate()
    with pytest.raises(ValueError, match='continuous'):
        replace(_graded_l_cfg(), zones=ZoneInputConfig()).validate()
    with pytest.raises(ValueError, match='delta_levelset=0'):
        cfg = _graded_l_cfg()
        replace(cfg, geometry=replace(cfg.geometry, delta_levelset=0.1)).validate()
    with pytest.raises(ValueError, match='Gyroid'):
        cfg = _graded_l_cfg()
        replace(cfg, geometry=replace(cfg.geometry, tpms='Diamond')).validate()
    with pytest.raises(ValueError, match='air \\(A\\) and water \\(B\\)'):
        cfg = _graded_l_cfg()
        replace(cfg, fluid_B=replace(cfg.fluid_B, type='air')).validate()
    with pytest.raises(ValueError, match='uniform t'):
        _graded_l_cfg(l_ctrl=[6.0, 7.0, 8.0], t_ctrl=[0.35, 0.45, 0.55]).validate()

    # D1 multi_condition_optimizer rejects graded_l_study and graded_lt_sensitivity_study.
    for cfg_bad, tag in (
        (_graded_l_cfg(per_cell=True, graded_l_study=True), 'gl_pc'),
        (_graded_l_cfg(per_cell=False, graded_l_study=True, df_mode='cfd_smooth'), 'gl_smooth'),
        (
            _graded_l_cfg(
                l_ctrl=[6.0, 7.0, 8.0], t_ctrl=[0.35, 0.45, 0.55],
                per_cell=True, graded_l_study=False, graded_lt_sensitivity_study=True,
            ),
            'glt_pc',
        ),
    ):
        with pytest.raises(ValueError, match='graded_l_study'):
            run_multi_condition_optimization(
                [('c1', cfg_bad, 0.01, 0.05)],
                output_dir=tmp_path / f'd1_reject_{tag}',
                n_init=2, n_iter=0,
            )


# ── 2. Uniform-field parity (<= 1e-12 & equal iterations) ────────────


@pytest.mark.parametrize('l_mm,t_mm,domain', [
    (6.0, 0.30, (0.182, 0.042, 0.042)),
    (6.0, 0.55, (0.182, 0.042, 0.042)),
    (6.0, 0.60, (0.182, 0.042, 0.042)),
    (7.0, 0.30, (0.182, 0.042, 0.042)),
    (7.0, 0.55, (0.182, 0.042, 0.042)),
    (7.0, 0.60, (0.182, 0.042, 0.042)),
    (8.0, 0.30, (0.182, 0.042, 0.042)),
    (8.0, 0.55, (0.182, 0.042, 0.042)),
    (8.0, 0.60, (0.182, 0.042, 0.042)),
    (8.0, 0.35, (1.000, 0.250, 0.250)),
])
def test_graded_l_uniform_field_parity_and_equal_iterations(l_mm, t_mm, domain):
    cfg_u = _uniform_cfg(l_mm=l_mm, t_mm=t_mm, nx=10, ny=6, nz=3, domain=domain)
    cfg_l = _graded_l_cfg(l_ctrl=[l_mm, l_mm, l_mm], t_mm=t_mm, nx=10, ny=6, nz=3, domain=domain)

    case_u = prepare_case(cfg_u, case_id='gl-parity-u')
    case_l = prepare_case(cfg_l, case_id='gl-parity-l')

    expected_sf = float(_native_df.gyroid_air_hx_sf(l_mm, t_mm))
    np.testing.assert_allclose(case_l.design_fields['forchheimer_scale_A'], expected_sf, rtol=1e-15, atol=0.0)
    app_a = case_l.parameters['df_application']['A']
    if l_mm == 7.0 and t_mm == 0.60:
        assert not app_a.get('geometry_extrapolation', False)
        assert 'geometry_application' not in app_a
    else:
        assert app_a.get('geometry_extrapolation') is True
        assert app_a.get('geometry_application') == 'graded-l-per-cell-rule-c'

    res_u = run_case(case_u)
    res_l = run_case(case_l)
    assert res_u.run_status['converged'] is True and res_l.run_status['converged'] is True

    for metric in ('Q', 'dP_A', 'dP_B', 'T_out_A', 'T_out_B'):
        vu = float(res_u.metadata['reporting_reference'][metric])
        vl = float(res_l.metadata['reporting_reference'][metric])
        assert vl == pytest.approx(vu, rel=1e-12, abs=1e-12), f'{metric}: {vl} vs {vu}'

    cd_u = res_u.metadata['diagnostics']['convergence_detail']
    cd_l = res_l.metadata['diagnostics']['convergence_detail']
    assert cd_l['outer_iters'] == cd_u['outer_iters']
    assert cd_l['simple_A']['iterations'] == cd_u['simple_A']['iterations']
    assert cd_l['simple_B']['iterations'] == cd_u['simple_B']['iterations']


# ── 3. Decoupled (7.0, 0.6), port/size transfer, XYZ, native calls ───


def test_decoupled_7_06_port_size_transfer_xyz_massflow_and_preflight():
    # 1. Exact (7.0, 0.6) Shanghai full-port control: zero geometry_extrapolation, no geometry_application,
    #    single study transfer flag graded_l_uncalibrated_closures -> formal_eligible=False.
    cfg_clean = _graded_l_cfg(
        l_ctrl=[7.0, 7.0, 7.0], t_mm=0.60, nx=8, ny=6, nz=3,
        domain=(0.182, 0.042, 0.042),
        bc_b=PartialBCConfig(dir=3, in_ctr=0.091, in_w=0.182, out_ctr=0.091, out_w=0.182),
    )
    res_clean = run_case(prepare_case(cfg_clean, case_id='gl-clean-76'))
    qual_s, _, pol_s = _audit_policy(res_clean, allow_transfer=False)
    assert qual_s['design']['eligible'] is False and qual_s['optimization']['passed'] is False
    assert pol_s['formal_eligible'] is False and pol_s['exploration_eligible'] is False
    qual_c, _, pol_c = _audit_policy(res_clean, allow_transfer=True)
    assert pol_c['formal_eligible'] is False and pol_c['exploration_eligible'] is True
    assert list(qual_c['design'].get('transfer_flags') or ()) == ['graded_l_uncalibrated_closures']
    assert pol_c['transfer_flags'] == ['graded_l_uncalibrated_closures']
    assert 'geometry_application' not in res_clean.metadata['parameters']['df_application']['A']

    # 2. Port/size-only transfer at exact (7.0, 0.6): size_transfer + port_transfer set, geometry_application absent.
    cfg_ps = _graded_l_cfg(
        l_ctrl=[7.0, 7.0, 7.0], t_mm=0.60, nx=8, ny=6, nz=3,
        domain=(0.30, 0.06, 0.06),
        bc_a=PartialBCConfig(dir=0, in_ctr=0.03, in_w=0.04, out_ctr=0.03, out_w=0.04),
        bc_b=PartialBCConfig(dir=3, in_ctr=0.22, in_w=0.06, out_ctr=0.08, out_w=0.06),
    )
    case_ps = prepare_case(cfg_ps, case_id='gl-port-size-76')
    for side in ('A', 'B'):
        app_ps = case_ps.parameters['df_application'][side]
        assert app_ps.get('size_transfer') is True and app_ps.get('port_transfer') is True
        assert not app_ps.get('geometry_extrapolation', False)
        assert 'geometry_application' not in app_ps

    # 3. Non-uniform mean-7 L (6, 7, 8) at t=0.60 MUST set geometry_extrapolation & graded-l-per-cell-rule-c.
    cfg_mean7 = _graded_l_cfg(l_ctrl=[6.0, 7.0, 8.0], t_mm=0.60, nx=10, ny=6, nz=3)
    case_mean7 = prepare_case(cfg_mean7, case_id='gl-mean7')
    app_m7 = case_mean7.parameters['df_application']['A']
    assert app_m7.get('geometry_extrapolation') is True
    assert app_m7.get('geometry_application') == 'graded-l-per-cell-rule-c'
    assert list(case_mean7.parameters['study_reference_geometry_mm']) == pytest.approx([7.0, 0.60], abs=1e-12)
    expected_sf_m7 = _native_df.gyroid_air_hx_sf(
        case_mean7.design_fields['L_field_m'] * 1e3,
        case_mean7.design_fields['t_field_m'] * 1e3,
    )
    np.testing.assert_allclose(case_mean7.design_fields['forchheimer_scale_A'], expected_sf_m7, rtol=1e-14)
    assert float(expected_sf_m7.max() - expected_sf_m7.min()) > 1.0

    # 4. Non-uniform 3D XYZ (n_ctrl_z=2) + fixed mass flow preparation parity.
    cfg_xyz = _graded_l_cfg(
        l_ctrl=[6.0, 6.5, 7.0, 7.5, 6.5, 7.0, 7.5, 8.0], t_mm=0.40,
        nx=8, ny=6, nz=4, ctrl_nx=2, ctrl_ny=2, ctrl_nz=2, order=1,
    )
    case_v = prepare_case(cfg_xyz, case_id='gl-xyz-v')
    caps = prepare_inlet_mass_capacities(cfg_xyz)
    case_m = prepare_fixed_mass_flow_case(
        cfg_xyz,
        mass_flow_A_kg_s=caps['A'] * cfg_xyz.fluid_A.u_mps,
        mass_flow_B_kg_s=caps['B'] * cfg_xyz.fluid_B.u_mps,
        case_id='gl-xyz-m',
    )
    assert case_m.parameters['u_A'] == pytest.approx(case_v.parameters['u_A'], rel=1e-13)
    assert case_m.parameters['u_B'] == pytest.approx(case_v.parameters['u_B'], rel=1e-13)
    np.testing.assert_allclose(case_m.design_fields['forchheimer_scale_A'], case_v.design_fields['forchheimer_scale_A'], rtol=1e-14)

    # 5. Preflight warning formats L=[min, max]mm when L varies (high-Re inlet).
    cfg_warn = replace(
        cfg_mean7,
        fluid_A=replace(cfg_mean7.fluid_A, u_mps=22.0, T_in_K=300.0, P_in_Pa=450000.0),
        extrap=ExtrapPolicy(allow=False),
    )
    with pytest.raises(ValueError, match=r'L=\[.*\]mm'):
        prepare_case(cfg_warn, case_id='gl-warn-range')


def test_direct_native_tuple_packing_and_illegal_option_rejections():
    cfg = _graded_l_cfg(l_ctrl=[6.0, 7.0, 8.0], t_mm=0.45, nx=6, ny=4, nz=3)
    source, _ = _native_preparation_3d.pack_input(cfg, None, lambda fl: fl.u_mps, 2_000_000)
    policy = PreparationObservers(None)

    # Direct valid 5-tuple graded-L call succeeds.
    _, det = native_preparation.run_volume_preparation(
        'prepare_flow_case', source, chi=None, allow=True,
        validate=lambda _s, _side: None, policy=policy, water_error=WaterStateError,
        per_cell_hx_transfer=True, allow_nonuniform_cell_length=True,
    )
    assert det.sides[0].drag[2].geometry_application == 'graded-l-per-cell-rule-c'

    # Direct illegal option combinations rejected across ALL 3D actions including no-target resolve_inlet_flow.
    for bad_kwargs, pattern in (
        (dict(per_cell_hx_transfer=False, allow_nonuniform_cell_length=True, allow_coupled_lt_sensitivity=False),
         r'require per_cell_hx_transfer=true'),
        (dict(per_cell_hx_transfer=False, allow_nonuniform_cell_length=False, allow_coupled_lt_sensitivity=True),
         r'require per_cell_hx_transfer=true'),
        (dict(per_cell_hx_transfer=False, allow_nonuniform_cell_length=True, allow_coupled_lt_sensitivity=True),
         r'require per_cell_hx_transfer=true'),
        (dict(per_cell_hx_transfer=True, allow_nonuniform_cell_length=False, allow_coupled_lt_sensitivity=True),
         r'allow_coupled_lt_sensitivity requires allow_nonuniform_cell_length=true'),
    ):
        for action in ('prepare_inlet_mass_capacities', 'resolve_inlet_flow', 'prepare_flow_case'):
            with pytest.raises(ValueError, match=pattern):
                native_preparation.run_volume_preparation(
                    action, source, chi=None, allow=True,
                    validate=lambda _s, _side: None, policy=policy, water_error=WaterStateError,
                    **bad_kwargs,
                )

    # Low-level nanobind tuple arity & strict-bool validation at every bool index (1, 3, 4, 5).
    from tm1.cpp_interface import extensions, preparation_host as host
    mod = extensions.load('preparation').module
    callbacks = host._callback_tuple(lambda _s, _side: None)
    for bad_opts in (
        (),
        (0, True),
        (0, True, 0.0, True, True, True, False),
        (0, 1, 0.0),
        (0, None, 0.0),
        (0, True, 0.0, 1),
        (0, True, 0.0, None),
        (0, True, 0.0, True, 1),
        (0, True, 0.0, True, None),
        (0, True, 0.0, True, True, 1),
        (0, True, 0.0, True, True, None),
    ):
        with pytest.raises((TypeError, ValueError)):
            mod.prepare_3d_continuous_case(source.base, source.explicit_targets, source.controls, bad_opts, callbacks)


# ── 4. Coupled (L, t) sensitivity & Layer A scalar-sF sensitivity ────


def test_coupled_lt_sensitivity_and_degenerate_label_priority(tmp_path):
    # Non-uniform coupled (L, t) sensitivity.
    cfg_lt = _graded_l_cfg(
        l_ctrl=[6.0, 7.0, 8.0], t_ctrl=[0.35, 0.45, 0.55],
        nx=8, ny=6, nz=3, graded_l_study=False, graded_lt_sensitivity_study=True,
    )
    case_lt = prepare_case(cfg_lt, case_id='glt-coupled')
    assert case_lt.parameters['df_application']['A']['geometry_application'] == 'graded-lt-sensitivity'
    res_lt = run_case(case_lt)
    assert res_lt.run_status['converged'] is True
    qual_lt, _, pol_lt = _audit_policy(res_lt, allow_transfer=True)
    assert qual_lt['design']['eligible'] is False and qual_lt['optimization']['passed'] is False
    assert pol_lt['formal_eligible'] is False and pol_lt['exploration_eligible'] is True
    assert 'graded_l_uncalibrated_closures' in pol_lt['exceptions_used']
    assert 'graded_lt_sensitivity_mode' in pol_lt['exceptions_used']
    assert 'graded_lt_sensitivity' in pol_lt['exceptions_used']

    p_lt = tmp_path / 'glt_res.h5'
    save_result(res_lt, p_lt)
    assert load_result_header(p_lt).metadata['parameters']['graded_lt_sensitivity_study'] is True
    reloaded_lt = load_result(p_lt)
    _, _, pol_lt_r = _audit_policy(reloaded_lt, allow_transfer=True)
    assert pol_lt_r['formal_eligible'] is False and pol_lt_r['exploration_eligible'] is True

    # Degenerate coupled case (uniform L=7.0, t=0.55) still emits graded-lt-sensitivity.
    cfg_degen = _graded_l_cfg(
        l_ctrl=[7.0, 7.0, 7.0], t_ctrl=[0.55, 0.55, 0.55],
        nx=8, ny=6, nz=3, graded_l_study=False, graded_lt_sensitivity_study=True,
    )
    case_degen = prepare_case(cfg_degen, case_id='glt-degen')
    assert case_degen.parameters['df_application']['A']['geometry_application'] == 'graded-lt-sensitivity'

    # Exact (7.0, 0.6) under coupled mode omits geometry_application and still emits study flags.
    cfg_76 = _graded_l_cfg(
        l_ctrl=[7.0, 7.0, 7.0], t_ctrl=[0.60, 0.60, 0.60],
        nx=8, ny=6, nz=3, graded_l_study=False, graded_lt_sensitivity_study=True,
        bc_b=PartialBCConfig(dir=3, in_ctr=0.091, in_w=0.182, out_ctr=0.091, out_w=0.182),
    )
    res_76 = run_case(prepare_case(cfg_76, case_id='glt-76'))
    assert 'geometry_application' not in res_76.metadata['parameters']['df_application']['A']
    _, _, pol_76 = _audit_policy(res_76, allow_transfer=True)
    assert pol_76['formal_eligible'] is False and pol_76['exploration_eligible'] is True
    assert set(pol_76['transfer_flags']) == {'graded_l_uncalibrated_closures', 'graded_lt_sensitivity_mode'}


def test_layer_a_scalar_sf_sensitivity_dual_side_scales_and_reload(tmp_path):
    # H2: nonlinear L_ctrl=[6.0, 6.2, 8.0] on non-uniform fixed-port grid distinguishes L_vol_mean from mean(L_ctrl).
    cfg_smooth = _graded_l_cfg(
        l_ctrl=[6.0, 6.2, 8.0], t_mm=0.35, nx=12, ny=10, nz=9,
        fixed_port_x_cells=(2, 3, 2, 3, 2),
        bc_b=PartialBCConfig(dir=3, in_ctr=0.140, in_w=0.040, out_ctr=0.042, out_w=0.040),
        per_cell=False, graded_l_study=True, df_mode='cfd_smooth',
    )
    base_case = prepare_case(cfg_smooth, case_id='gl-scalar-sf-sens')
    shape = (12, 10, 9)
    assert 'forchheimer_scale_A' not in base_case.design_fields
    assert base_case.parameters['graded_l_study'] is True

    # Clean Layer A cfd_smooth graded_l_study is exploration-only (formal_eligible=False).
    res_base = run_case(base_case)
    assert res_base.run_status['converged'] is True
    base_path = tmp_path / 'layer_a_base.h5'
    save_result(res_base, base_path)
    qual_base, _, pol_base = _audit_policy(load_result(base_path), allow_transfer=True)
    assert qual_base['design']['eligible'] is False
    assert pol_base['formal_eligible'] is False and pol_base['exploration_eligible'] is True
    assert pol_base['transfer_flags'] == ['graded_l_uncalibrated_closures']
    _, _, pol_base_strict = _audit_policy(load_result(base_path), allow_transfer=False)
    assert pol_base_strict['formal_eligible'] is False and pol_base_strict['exploration_eligible'] is False

    # Volume-weighted mean L and explicit dual-side scalar scale_F (air Rule C at L_vol_mean + water 4.19891343).
    dx, dy, dz = base_case.grid['dx'], base_case.grid['dy'], base_case.grid['dz']
    vol = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
    l_vol_mean = float(np.sum(base_case.design_fields['L_field_m'] * 1e3 * vol) / np.sum(vol))
    t_vol_mean = float(np.sum(base_case.design_fields['t_field_m'] * 1e3 * vol) / np.sum(vol))
    l_ctrl_mean = float(np.mean([6.0, 6.2, 8.0]))
    assert abs(l_vol_mean - l_ctrl_mean) > 0.05
    air_sf_vol = float(_native_df.gyroid_air_hx_sf(l_vol_mean, t_vol_mean))
    air_sf_ctrl = float(_native_df.gyroid_air_hx_sf(l_ctrl_mean, t_vol_mean))
    assert not np.isclose(air_sf_vol, air_sf_ctrl, rtol=1e-3)

    def _sens_case(a_sf: float, b_sf: float, *, a_sk: float = 1.0, b_sk: float = 1.0):
        return _tamper_case(
            base_case,
            parameters_patch=lambda p: p.__setitem__('df_application', {
                'A': {
                    'scale_K': a_sk,
                    'scale_F': a_sf,
                    'scale_F_mode': 'scalar',
                    'sensitivity_variant': 'scalar_sf_const_air',
                },
                'B': {
                    'scale_K': b_sk,
                    'scale_F': b_sf,
                    'scale_F_mode': 'scalar',
                },
            }),
        )

    sens_case = _sens_case(air_sf_vol, _WATER_GYROID_SF)
    sens_case_path = tmp_path / 'sens_case.h5'
    save_case(sens_case, sens_case_path)
    sens_reloaded = load_case(sens_case_path)
    nu = full_3d.Sco2NuConfig(**sens_reloaded.parameters['sco2_nu'])
    packed = saved_volume.saved_case(sens_reloaded, shape, l_ctrl_mean, 0.35, nu)
    assert packed['sides'][0]['scales'] == pytest.approx((1.0, air_sf_vol, 0.0), rel=1e-14)
    assert packed['sides'][1]['scales'] == pytest.approx((1.0, _WATER_GYROID_SF, 0.0), rel=1e-14)

    res_sens = run_case(sens_reloaded)
    assert res_sens.run_status['converged'] is True
    eff_sides = res_sens.metadata['effective_settings']['flow']['sides']
    assert eff_sides['A']['scale_F'] == pytest.approx(air_sf_vol, rel=1e-13)
    assert eff_sides['B']['scale_F'] == pytest.approx(_WATER_GYROID_SF, rel=1e-13)
    assert res_sens.metadata['df_metadata']['A']['scale_F'] == pytest.approx(air_sf_vol, rel=1e-13)
    assert res_sens.metadata['df_metadata']['B']['scale_F'] == pytest.approx(_WATER_GYROID_SF, rel=1e-13)
    assert res_sens.metadata['diagnostics']['df_metadata']['A']['scale_F'] == pytest.approx(air_sf_vol, rel=1e-13)
    assert res_sens.metadata['diagnostics']['df_metadata']['B']['scale_F'] == pytest.approx(_WATER_GYROID_SF, rel=1e-13)

    out_path = tmp_path / 'layer_a_scalar_sf.h5'
    save_result(res_sens, out_path)
    assert load_result_header(out_path).metadata['effective_settings']['study_execution']['sensitivity_variant'] == 'scalar_sf_const_air'
    reloaded = load_result(out_path)
    qual, _, pol = _audit_policy(reloaded, allow_transfer=True)
    assert qual['design']['eligible'] is False
    assert pol['formal_eligible'] is False and pol['exploration_eligible'] is True
    assert pol['transfer_flags'] == ['graded_l_uncalibrated_closures']
    assert 'source_conflict' not in pol['drag_sources']['A']
    assert 'source_conflict' not in pol['drag_sources']['B']

    # H2 negative checks: tampered (1.0, 1.0), control-mean instead of volume-mean, and non-unit scale_K must fail.
    for tag, bad_c in (
        ('ones', _sens_case(1.0, 1.0)),
        ('ctrl_mean', _sens_case(air_sf_ctrl, _WATER_GYROID_SF)),
        ('bad_sk_a', _sens_case(air_sf_vol, _WATER_GYROID_SF, a_sk=2.0)),
        ('bad_sk_b', _sens_case(air_sf_vol, _WATER_GYROID_SF, b_sk=2.0)),
    ):
        with pytest.raises(ValueError):
            validate_forchheimer_scale_field(bad_c, shape)
        with pytest.raises(ValueError):
            save_case(bad_c, tmp_path / f'bad_sens_{tag}.h5')
        raw_p = tmp_path / f'raw_sens_{tag}.h5'
        hdf5_data.write_record(raw_p, bad_c, 'CaseData')
        with pytest.raises(ValueError):
            load_case(raw_p)
        with pytest.raises(ValueError):
            run_case(bad_c)


# ── 5. Save, full/header reload, admission & two-side tampering ──────


def test_graded_l_reload_header_validation_and_tampering(tmp_path):
    cfg = _graded_l_cfg(l_ctrl=[6.0, 7.0, 8.0], t_mm=0.45, nx=8, ny=6, nz=3)
    case = prepare_case(cfg, case_id='gl-reload')
    shape = (8, 6, 3)

    case_path = tmp_path / 'gl_case.h5'
    save_case(case, case_path)
    reloaded_case = load_case(case_path)
    np.testing.assert_array_equal(
        reloaded_case.design_fields['forchheimer_scale_A'],
        case.design_fields['forchheimer_scale_A'],
    )

    res = run_case(reloaded_case)
    assert res.run_status['converged'] is True
    res_path = tmp_path / 'gl_res.h5'
    save_result(res, res_path)
    hdr = load_result_header(res_path)
    assert 'L_field_m' in hdr.available_design_fields
    assert load_result_field(res_path, 'Ta').values.shape == shape
    assert load_result_design_field(res_path, 'L_field_m').values.shape == shape

    reloaded_res = load_result(res_path)
    _, _, pol = _audit_policy(reloaded_res, allow_transfer=True)
    assert pol['formal_eligible'] is False and pol['exploration_eligible'] is True
    assert 'graded_l_uncalibrated_closures' in pol['exceptions_used']
    assert 'graded_l_per_cell_rule_c' in pol['exceptions_used']

    # Case-level tampering: element-wise Rule C parity (even with recomputed SHA-256!), non-uniform t, forged label.
    bad_sf = case.design_fields['forchheimer_scale_A'] * 1.05
    case_bad_sf = _tamper_case(
        case,
        design_patch=lambda d: d.__setitem__('forchheimer_scale_A', bad_sf),
        parameters_patch=lambda p: p['df_application']['A'].update(
            scale_F_min=float(np.min(bad_sf)),
            scale_F_max=float(np.max(bad_sf)),
            scale_F_sha256=forchheimer_scale_digest(bad_sf),
        ),
    )
    with pytest.raises(ValueError, match='gyroid_air_hx_sf'):
        validate_forchheimer_scale_field(case_bad_sf, shape)
    raw_bad_sf = tmp_path / 'raw_bad_sf_case.h5'
    hdf5_data.write_record(raw_bad_sf, case_bad_sf, 'CaseData')
    with pytest.raises(ValueError, match='gyroid_air_hx_sf'):
        load_case(raw_bad_sf)

    # Tampered t_field_m (non-uniform sampled wall thickness) must fail Layer A uniform-t lock.
    bad_t_arr = case.design_fields['t_field_m'].copy()
    bad_t_arr[0, 0, 0] += 1e-5
    case_bad_t = _tamper_case(case, design_patch=lambda d: d.__setitem__('t_field_m', bad_t_arr))
    with pytest.raises(ValueError, match='uniform sampled t_field_m'):
        validate_forchheimer_scale_field(case_bad_t, shape)

    # Result-level tampering across both sides, header/full reload, and in-memory audit.
    def _res_bad_sf(m):
        arr = m['design_fields']['forchheimer_scale_A'] * 1.05
        m['design_fields']['forchheimer_scale_A'] = arr
        sha = forchheimer_scale_digest(arr)
        for blk in (m['parameters']['df_application']['A'], m['df_metadata']['A']):
            blk['scale_F_min'] = float(np.min(arr))
            blk['scale_F_max'] = float(np.max(arr))
            blk['scale_F_sha256'] = sha
        m['effective_settings']['flow']['sides']['A']['scale_F_min'] = float(np.min(arr))
        m['effective_settings']['flow']['sides']['A']['scale_F_max'] = float(np.max(arr))

    res_tampers = [
        ('wrong_geom_app', True, lambda m: m['parameters']['df_application']['A'].__setitem__('geometry_application', 'graded-t-per-cell-rule-c')),
        ('drop_graded_l_flag', True, lambda m: m['parameters'].pop('graded_l_study')),
        ('water_b_wrong_sf', True, lambda m: m['parameters']['df_application']['B'].__setitem__('scale_F', 2.0)),
        ('water_b_wrong_geom_app', True, lambda m: m['parameters']['df_application']['B'].__setitem__('geometry_application', 'graded-l-per-cell-rule-c')),
        ('elementwise_sf_parity', False, _res_bad_sf),
    ]
    for label, fails_header, patch_fn in res_tampers:
        bad_res = _tamper_result(res, metadata_patch=patch_fn)
        with pytest.raises(ValueError):
            save_result(bad_res, tmp_path / f'bad_res_{label}.h5')
        raw_p = tmp_path / f'raw_res_{label}.h5'
        hdf5_data.write_record(raw_p, bad_res, 'FieldResult')
        with pytest.raises(ValueError):
            load_result(raw_p)
        if fails_header:
            with pytest.raises(ValueError):
                load_result_header(raw_p)
        qual_b, _, pol_b = _audit_policy(bad_res, allow_transfer=True)
        assert qual_b['design']['eligible'] is False, label
        assert pol_b['formal_eligible'] is False, label
        assert pol_b['exploration_eligible'] is False, label
        assert 'graded_l_provenance_invalid' in pol_b['transfer_flags'], label

    # Forged geometry_application on exact (7.0, 0.6) result must be rejected on BOTH header & full reload.
    cfg_76 = _graded_l_cfg(
        l_ctrl=[7.0, 7.0, 7.0], t_mm=0.60, nx=8, ny=6, nz=3,
        bc_b=PartialBCConfig(dir=3, in_ctr=0.091, in_w=0.182, out_ctr=0.091, out_w=0.182),
    )
    res_76 = run_case(prepare_case(cfg_76, case_id='gl-76-forge'))
    forged_76 = _tamper_result(
        res_76,
        metadata_patch=lambda m: m['parameters']['df_application']['A'].__setitem__(
            'geometry_application', 'graded-l-per-cell-rule-c',
        ),
    )
    with pytest.raises(ValueError, match='geometry_application must be absent'):
        save_result(forged_76, tmp_path / 'forged_76.h5')
    raw_f76 = tmp_path / 'raw_forged_76.h5'
    hdf5_data.write_record(raw_f76, forged_76, 'FieldResult')
    with pytest.raises(ValueError, match='geometry_application must be absent'):
        load_result_header(raw_f76)
    with pytest.raises(ValueError, match='geometry_application must be absent'):
        load_result(raw_f76)


# ── 6. Explicit Astra r1 regression tests (H1, H3, M1-M5, L1) ───────


def test_astra_r1_h1_identity_stripping_relabeling_and_nonstudy_omission(tmp_path):
    # Non-study uniform result must omit effective_settings.study_execution (byte-identical default/D1).
    res_uniform = run_case(prepare_case(_uniform_cfg(l_mm=7.0, t_mm=0.60, nx=8, ny=6, nz=3), case_id='h1-u'))
    assert 'study_execution' not in res_uniform.metadata['effective_settings']

    # Layer A stripping (graded_l_study + study_reference_geometry_mm) must fail on CaseData and FieldResult.
    case_a = prepare_case(
        _graded_l_cfg(per_cell=False, df_mode='cfd_smooth', t_mm=0.35, nx=8, ny=6, nz=3),
        case_id='h1-layer-a',
    )
    res_a = run_case(case_a)
    assert res_a.metadata['effective_settings']['study_execution']['study_mode'] == 'graded_l'

    def _strip(p):
        p.pop('graded_l_study')
        p.pop('study_reference_geometry_mm')

    bad_case_a = _tamper_case(case_a, parameters_patch=_strip)
    assert bad_case_a.config_snapshot['flags']['graded_l_study'] is True
    raw_ca = tmp_path / 'h1_strip_case.h5'
    hdf5_data.write_record(raw_ca, bad_case_a, 'CaseData')
    with pytest.raises(ValueError):
        load_case(raw_ca)
    with pytest.raises(ValueError):
        run_case(bad_case_a)

    for tag, patch_fn in (
        ('strip_params', lambda m: _strip(m['parameters'])),
        ('strip_eff_study', lambda m: m['effective_settings'].pop('study_execution')),
        ('relabel_eff_study', lambda m: m['effective_settings']['study_execution'].__setitem__('study_mode', 'graded_t')),
    ):
        bad_res = _tamper_result(res_a, metadata_patch=patch_fn)
        raw_r = tmp_path / f'h1_{tag}_res.h5'
        hdf5_data.write_record(raw_r, bad_res, 'FieldResult')
        with pytest.raises(ValueError):
            load_result(raw_r)
        with pytest.raises(ValueError):
            load_result_header(raw_r)
        with pytest.raises(ValueError):
            load_result_field(raw_r, 'Ta')
        _, _, pol = _audit_policy(bad_res, allow_transfer=True)
        assert pol['formal_eligible'] is False and pol['exploration_eligible'] is False, tag

    # Exact (7.0, 0.6) relabeling graded_l -> graded_t or graded_lt -> graded_t must fail CaseData & FieldResult.
    for src_flag, kwargs in (
        ('graded_l_study', dict(graded_l_study=True, graded_lt_sensitivity_study=False)),
        ('graded_lt_sensitivity_study', dict(graded_l_study=False, graded_lt_sensitivity_study=True)),
    ):
        case_76 = prepare_case(
            _graded_l_cfg(l_ctrl=[7.0, 7.0, 7.0], t_ctrl=[0.6, 0.6, 0.6], nx=8, ny=6, nz=3, **kwargs),
            case_id=f'h1-relabel-{src_flag}',
        )
        sf_mod = case_76.design_fields['forchheimer_scale_A'].copy()
        sf_mod.flat[0] *= 1.01

        def _relabel(p, key=src_flag, arr=sf_mod):
            p.pop(key)
            p['graded_t_study'] = True
            p['df_application']['A'].update(
                scale_F_min=float(arr.min()),
                scale_F_max=float(arr.max()),
                scale_F_sha256=forchheimer_scale_digest(arr),
            )

        bad_relabel = _tamper_case(
            case_76,
            parameters_patch=_relabel,
            design_patch=lambda d, arr=sf_mod: d.__setitem__('forchheimer_scale_A', arr),
        )
        raw_rl = tmp_path / f'h1_relabel_{src_flag}.h5'
        hdf5_data.write_record(raw_rl, bad_relabel, 'CaseData')
        with pytest.raises(ValueError, match='config_snapshot'):
            load_case(raw_rl)
        with pytest.raises(ValueError, match='config_snapshot'):
            run_case(bad_relabel)

        res_76 = run_case(case_76)
        bad_res_rl = _tamper_result(
            res_76,
            metadata_patch=lambda m, key=src_flag: (m['parameters'].pop(key), m['parameters'].__setitem__('graded_t_study', True)),
        )
        raw_rrl = tmp_path / f'h1_relabel_res_{src_flag}.h5'
        hdf5_data.write_record(raw_rrl, bad_res_rl, 'FieldResult')
        with pytest.raises(ValueError, match='study_execution'):
            load_result_header(raw_rrl)
        with pytest.raises(ValueError, match='study_execution'):
            load_result(raw_rrl)


def test_astra_r1_h3_scale_k_and_applied_k_enforcement(tmp_path):
    case_b = prepare_case(_graded_l_cfg(nx=8, ny=6, nz=3), case_id='h3-base')
    res_b = run_case(case_b)
    shape = (8, 6, 3)

    # CaseData and pre-solve must reject scale_K != 1.0 (numeric or bool) on both sides A and B.
    for side in ('A', 'B'):
        for bad_sk in (2.0, True):
            bad_c = _tamper_case(case_b, parameters_patch=lambda p, s=side, v=bad_sk: p['df_application'][s].__setitem__('scale_K', v))
            raw_c = tmp_path / f'h3_case_{side}_{bad_sk}.h5'
            hdf5_data.write_record(raw_c, bad_c, 'CaseData')
            with pytest.raises(ValueError, match='scale_K'):
                load_case(raw_c)
            with pytest.raises(ValueError, match='scale_K'):
                run_case(bad_c)

    # saved_volume._verify_packed_sides rejects tampered packed scale_K != 1.0 even after pack_input.
    nu = full_3d.Sco2NuConfig(**case_b.parameters['sco2_nu'])
    packed = saved_volume.pack_input(case_b, shape, 7.0, nu)
    for idx in (0, 1):
        tampered_sides = [dict(packed['sides'][0]), dict(packed['sides'][1])]
        tampered_sides[idx]['scales'] = (2.0, tampered_sides[idx]['scales'][1], tampered_sides[idx]['scales'][2])
        with pytest.raises(ValueError, match='scale_K=1.0'):
            saved_volume.finish_saved_case(case_b, dict(packed, sides=tuple(tampered_sides)), 7.0, 0.45, nu)

    # Result-level tampering across df_application, df_metadata, diagnostics.df_metadata, effective_settings, applied_K.
    for tag, patch_fn in (
        ('app_a_sk', lambda m: m['parameters']['df_application']['A'].__setitem__('scale_K', 2.0)),
        ('meta_b_sk', lambda m: m['df_metadata']['B'].__setitem__('scale_K', 2.0)),
        ('diag_a_sk', lambda m: m['diagnostics']['df_metadata']['A'].__setitem__('scale_K', 2.0)),
        ('eff_b_sk', lambda m: m['effective_settings']['flow']['sides']['B'].__setitem__('scale_K', 2.0)),
        ('applied_k_mismatch', lambda m: m['parameters']['df_application']['A']['applied_K'].__setitem__('max', 999.0)),
    ):
        bad_r = _tamper_result(res_b, metadata_patch=patch_fn)
        raw_r = tmp_path / f'h3_res_{tag}.h5'
        hdf5_data.write_record(raw_r, bad_r, 'FieldResult')
        with pytest.raises(ValueError):
            load_result(raw_r)
        with pytest.raises(ValueError):
            load_result_header(raw_r)
        _, _, pol = _audit_policy(bad_r, allow_transfer=True)
        assert pol['formal_eligible'] is False and pol['exploration_eligible'] is False, tag


def test_astra_r1_m1_m2_m3_m4_m5_counterexamples(tmp_path):
    # M1: Layer A graded_l_study rejects Diamond and air/air at config.validate(), persistence, and admission.
    cfg_a = _graded_l_cfg(per_cell=False, df_mode='cfd_smooth', t_mm=0.35, nx=8, ny=6, nz=3)
    with pytest.raises(ValueError, match='Gyroid with air \\(A\\) and water \\(B\\)'):
        replace(cfg_a, geometry=replace(cfg_a.geometry, tpms='Diamond')).validate()
    with pytest.raises(ValueError, match='Gyroid with air \\(A\\) and water \\(B\\)'):
        replace(cfg_a, fluid_B=replace(cfg_a.fluid_B, type='air')).validate()

    case_a = prepare_case(cfg_a, case_id='m-layer-a')
    res_a = run_case(case_a)
    bad_df_mode = _tamper_result(res_a, metadata_patch=lambda m: m['parameters'].__setitem__('df_mode', 'other'))
    raw_m1 = tmp_path / 'm1_df_mode.h5'
    hdf5_data.write_record(raw_m1, bad_df_mode, 'FieldResult')
    with pytest.raises(ValueError, match='df_mode'):
        load_result(raw_m1)
    _, _, pol_m1 = _audit_policy(bad_df_mode, allow_transfer=True)
    assert pol_m1['formal_eligible'] is False and pol_m1['exploration_eligible'] is False

    case_b = prepare_case(_graded_l_cfg(nx=8, ny=6, nz=3), case_id='m-layer-b')
    res_b = run_case(case_b)

    # M2: out-of-bounds controls with valid mean, narrowed bounds, missing study_reference_geometry_mm.
    def _oob_l(p):
        p['continuous_field']['x_decision'][:3] = [-1.0, 7.0, 15.0]

    bad_m2_case = _tamper_case(case_b, parameters_patch=_oob_l)
    raw_m2c = tmp_path / 'm2_case_oob.h5'
    hdf5_data.write_record(raw_m2c, bad_m2_case, 'CaseData')
    with pytest.raises(ValueError, match='L_bounds'):
        load_case(raw_m2c)

    for tag, patch_fn in (
        ('oob_l', _oob_l),
        ('missing_ref', lambda p: p.pop('study_reference_geometry_mm')),
        ('narrow_bounds', lambda p: p['continuous_field'].__setitem__('L_bounds', [7.0, 7.0])),
        ('missing_bounds', lambda p: p['continuous_field'].pop('L_bounds')),
    ):
        bad_r = _tamper_result(res_b, metadata_patch=lambda m, fn=patch_fn: fn(m['parameters']))
        raw_r = tmp_path / f'm2_{tag}.h5'
        hdf5_data.write_record(raw_r, bad_r, 'FieldResult')
        with pytest.raises(ValueError):
            load_result_header(raw_r)
        with pytest.raises(ValueError):
            load_result(raw_r)

    # M3: missing t_field_m or L_field_m rejected on BOTH Layer A and Layer B across header, partial, and full loads.
    for key in ('L_field_m', 't_field_m'):
        bad_ca = _tamper_case(case_a, drop_design=(key,))
        raw_ca = tmp_path / f'm3_case_a_{key}.h5'
        hdf5_data.write_record(raw_ca, bad_ca, 'CaseData')
        with pytest.raises(ValueError, match=key):
            load_case(raw_ca)
        for layer_tag, res_cur in (('a', res_a), ('b', res_b)):
            bad_r = _tamper_result(res_cur, metadata_patch=lambda m, k=key: m['design_fields'].pop(k))
            raw_r = tmp_path / f'm3_res_{layer_tag}_{key}.h5'
            hdf5_data.write_record(raw_r, bad_r, 'FieldResult')
            with pytest.raises(ValueError, match=key):
                load_result_header(raw_r, include_model_parameters=False)
            with pytest.raises(ValueError, match=key):
                load_result_field(raw_r, 'Ta')
            other_key = 't_field_m' if key == 'L_field_m' else 'L_field_m'
            with pytest.raises(ValueError, match=key):
                load_result_design_field(raw_r, other_key)
            with pytest.raises(ValueError, match=key):
                load_result(raw_r)

    # M4: non-bool geometry_extrapolation=1, cross-copy/side omission on header+partial loads, bad reference_geometry_mm.
    def _nonbool(m):
        a = m['parameters']['df_application']['A']
        a.pop('geometry_application')
        a['geometry_extrapolation'] = 1

    def _omit_pair(m):
        a = m['parameters']['df_application']['A']
        a.pop('geometry_application')
        a.pop('geometry_extrapolation')

    def _bad_hx_ref(m):
        m['parameters']['df_application']['A']['reference_geometry_mm'] = {'L': 4.0, 't': 0.3}

    for tag, patch_fn in (('nonbool', _nonbool), ('omit_pair', _omit_pair), ('bad_hx_ref', _bad_hx_ref)):
        bad_r = _tamper_result(res_b, metadata_patch=patch_fn)
        raw_r = tmp_path / f'm4_{tag}.h5'
        hdf5_data.write_record(raw_r, bad_r, 'FieldResult')
        with pytest.raises(ValueError):
            load_result_header(raw_r)
        with pytest.raises(ValueError):
            load_result_design_field(raw_r, 'L_field_m')
        with pytest.raises(ValueError):
            load_result(raw_r)
        _, _, pol = _audit_policy(bad_r, allow_transfer=True)
        assert pol['formal_eligible'] is False and pol['exploration_eligible'] is False, tag

    # M5 (and PR G0 r4 L1): scalar/None applied_cF and diagnostics.df_metadata contradiction rejected everywhere.
    def _scalar_b(m):
        m['parameters']['df_application']['B']['applied_cF'] = 1.0

    for tag, patch_fn in (
        ('scalar_b', _scalar_b),
        ('scalar_b_drop_meta', lambda m: (_scalar_b(m), m['df_metadata']['B'].pop('applied_cF'))),
        ('none_b', lambda m: m['parameters']['df_application']['B'].__setitem__('applied_cF', None)),
        ('diag_b_sf1', lambda m: m['diagnostics']['df_metadata']['B'].__setitem__('scale_F', 1.0)),
    ):
        bad_r = _tamper_result(res_b, metadata_patch=patch_fn)
        raw_r = tmp_path / f'm5_{tag}.h5'
        hdf5_data.write_record(raw_r, bad_r, 'FieldResult')
        with pytest.raises(ValueError):
            load_result_header(raw_r)
        with pytest.raises(ValueError):
            load_result_field(raw_r, 'Ta')
        with pytest.raises(ValueError):
            load_result(raw_r)
        _, _, pol = _audit_policy(bad_r, allow_transfer=True)
        assert pol['formal_eligible'] is False and pol['exploration_eligible'] is False, tag


def test_astra_r1_l1_compensated_mean_and_raw_mm_tolerance():
    # Exact 3 Astra r1 L1 counterexamples must pass both validate() and prepare_case().
    cfg_large = _graded_l_cfg(
        nx=8, ny=6, nz=3, ctrl_nx=21, ctrl_ny=21, ctrl_nz=21, order=1,
        l_ctrl=[6.9] * 9261, l_cell_ref=6.9, t_mm=0.45,
    )
    cfg_l_rt = _graded_l_cfg(
        nx=8, ny=6, nz=3,
        l_ctrl=[4.130415207603802] * 3, l_cell_ref=4.130415207604801, t_mm=0.45,
    )
    cfg_t_rt = _graded_l_cfg(
        nx=8, ny=6, nz=3,
        l_ctrl=[6.0, 7.0, 8.0], t_mm=0.3049349349349349, t_wall_ref=0.3049349349359349,
    )
    for idx, cur in enumerate((cfg_large, cfg_l_rt, cfg_t_rt)):
        cur.validate()
        case = prepare_case(cur, case_id=f'l1-{idx}')
        assert 'forchheimer_scale_A' in case.design_fields


def test_astra_r2_h1_h2_m1_m2_counterexamples(tmp_path):
    """Reproduce every Astra r2 counterexample across all 7 reload paths, case I/O, pre-solve, and admission."""
    from tm1.data_types.persistence_validation import audit_study_rule_c

    def _assert_result_rejected_all_7(bad_res, tag: str, *, full_only: bool = False) -> None:
        with pytest.raises(ValueError):
            save_result(bad_res, tmp_path / f'r2_save_{tag}.h5')
        raw_path = tmp_path / f'r2_raw_{tag}.h5'
        hdf5_data.write_record(raw_path, bad_res, 'FieldResult')
        with pytest.raises(ValueError):
            load_result(raw_path)
        if not full_only:
            with pytest.raises(ValueError):
                load_result_header(raw_path, include_model_parameters=True)
            with pytest.raises(ValueError):
                load_result_header(raw_path, include_model_parameters=False)
            with pytest.raises(ValueError):
                load_result_field(raw_path, 'Ta')
            with pytest.raises(ValueError):
                load_result_design_field(raw_path, 'L_field_m')
            with pytest.raises(ValueError):
                load_result_design_field(raw_path, 't_field_m')
        _, _, _, issues = audit_study_rule_c(bad_res.metadata, bad_res.grid)
        assert issues, tag
        qual, _, pol = _audit_policy(bad_res, allow_transfer=True)
        assert qual['design']['eligible'] is False, tag
        assert qual['optimization']['passed'] is False, tag
        assert pol['formal_eligible'] is False, tag
        assert pol['exploration_eligible'] is False, tag

    case_a = prepare_case(_graded_l_cfg(nx=8, ny=6, nz=3, per_cell=False, df_mode='cfd_smooth', t_mm=0.35), case_id='r2-A')
    case_b = prepare_case(_graded_l_cfg(nx=8, ny=6, nz=3), case_id='r2-B')
    res_a = run_case(case_a)
    res_b = run_case(case_b)

    # Non-uniform grid Layer A explicit scalar_sf_const_air fixture.
    cfg_vol = _graded_l_cfg(
        l_ctrl=[6.0, 6.2, 8.0], t_mm=0.35, nx=12, ny=10, nz=9,
        per_cell=False, df_mode='cfd_smooth',
        fixed_port_x_cells=(2, 3, 2, 3, 2),
        bc_b=PartialBCConfig(dir=3, in_ctr=0.140, in_w=0.040, out_ctr=0.042, out_w=0.040),
    )
    case_c = prepare_case(cfg_vol, case_id='r2-vol')
    dx, dy, dz = (case_c.grid['d' + ax] for ax in 'xyz')
    vol = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
    l_vol = float(np.average(case_c.design_fields['L_field_m'] * 1e3, weights=vol))
    sf_vol = float(_native_df.gyroid_air_hx_sf(l_vol, 0.35))
    case_s = _tamper_case(
        case_c,
        parameters_patch=lambda p: p.__setitem__(
            'df_application',
            {
                'A': {'scale_K': 1.0, 'scale_F': sf_vol, 'scale_F_mode': 'scalar', 'sensitivity_variant': 'scalar_sf_const_air'},
                'B': {'scale_K': 1.0, 'scale_F': _WATER_GYROID_SF, 'scale_F_mode': 'scalar'},
            },
        ),
    )
    res_s = run_case(case_s)
    _, _, pol_s = _audit_policy(res_s, allow_transfer=True)
    assert pol_s['formal_eligible'] is False and pol_s['exploration_eligible'] is True

    # --- R2-H1: null/corrupt study_execution, missing/non-mapping effective_settings, corrupt config_snapshot.flags ---
    def _strip_l(p):
        p.pop('graded_l_study')
        p.pop('study_reference_geometry_mm')

    def _null_identity(m):
        _strip_l(m['parameters'])
        m['effective_settings']['study_execution'] = None

    for tag, patch_fn in (
        ('h1_null_identity', _null_identity),
        ('h1_pop_eff', lambda m: m.pop('effective_settings')),
        ('h1_eff_zero', lambda m: m.__setitem__('effective_settings', 0)),
        ('h1_strip_and_eff_zero', lambda m: (_strip_l(m['parameters']), m.__setitem__('effective_settings', 0))),
    ):
        _assert_result_rejected_all_7(_tamper_result(res_a, metadata_patch=patch_fn), tag)

    snap_null = mutable_data(case_a.config_snapshot)
    snap_null['flags'] = None
    bad_case_snap = replace(_tamper_case(case_a, parameters_patch=_strip_l), config_snapshot=snap_null)
    with pytest.raises(ValueError, match='config_snapshot.flags'):
        save_case(bad_case_snap, tmp_path / 'r2_h1_snap_null.h5')
    raw_snap = tmp_path / 'r2_h1_snap_null_raw.h5'
    hdf5_data.write_record(raw_snap, bad_case_snap, 'CaseData')
    with pytest.raises(ValueError, match='config_snapshot.flags'):
        load_case(raw_snap)
    with pytest.raises(ValueError, match='config_snapshot.flags'):
        run_case(bad_case_snap)

    # --- R2-H2: 2*K_m2, K_m2[::-1], orphan applied_K, cross-copy K mismatch, and pre-solve packed K tampering ---
    for tag, d_patch in (
        ('h2_k_double', lambda d: d.__setitem__('K_m2', 2.0 * d['K_m2'])),
        ('h2_k_flipped', lambda d: d.__setitem__('K_m2', np.ascontiguousarray(d['K_m2'][::-1]))),
    ):
        bad_c = _tamper_case(case_b, design_patch=d_patch)
        with pytest.raises(ValueError, match='K_m2'):
            save_case(bad_c, tmp_path / f'r2_{tag}_case.h5')
        raw_c = tmp_path / f'r2_{tag}_raw_case.h5'
        hdf5_data.write_record(raw_c, bad_c, 'CaseData')
        with pytest.raises(ValueError, match='K_m2'):
            load_case(raw_c)
        with pytest.raises(ValueError, match='K_m2'):
            run_case(bad_c)
        # Also reject tampered K_m2 on full FieldResult load & audit (header/partial loads do not load K_m2 payload).
        bad_r = _tamper_result(res_b, metadata_patch=lambda m, fn=d_patch: fn(m['design_fields']))
        _assert_result_rejected_all_7(bad_r, f'{tag}_res', full_only=True)

    # Packed permeability tampered after pack_input must be caught by saved_volume.finish_saved_case.
    from tm1.data_types.compute_config import Sco2NuConfig
    nu_b = Sco2NuConfig(**case_b.parameters['sco2_nu'])
    shape_b = tuple(len(case_b.grid['d' + ax]) for ax in 'xyz')
    packed_b = saved_volume.pack_input(case_b, shape_b, 7.0, nu_b)
    packed_b['fields']['permeability'] = np.ascontiguousarray(packed_b['fields']['permeability'][::-1])
    with pytest.raises(ValueError, match='packed permeability'):
        saved_volume.finish_saved_case(case_b, packed_b, 7.0, 0.35, nu_b)

    def _orphan_k(m):
        row = m['parameters']['df_application']['B']
        row.pop('base_K')
        row['applied_K']['max'] = 999.0

    def _cross_copy_k_mismatch(m):
        for k_name in ('base_K', 'applied_K'):
            m['df_metadata']['A'][k_name] = {
                'min': 2.0 * m['df_metadata']['A'][k_name]['min'],
                'max': 2.0 * m['df_metadata']['A'][k_name]['max'],
            }

    for tag, patch_fn in (
        ('h2_orphan_k', _orphan_k),
        ('h2_cross_copy_k', _cross_copy_k_mismatch),
    ):
        _assert_result_rejected_all_7(_tamper_result(res_b, metadata_patch=patch_fn), tag)

    # --- R2-M1: 3 mutually exclusive study sub-modes ---
    # (1) Plain Layer A smooth rejects effective_settings.flow.sides.B.scale_F = 2.0.
    _assert_result_rejected_all_7(
        _tamper_result(res_a, metadata_patch=lambda m: m['effective_settings']['flow']['sides']['B'].__setitem__('scale_F', 2.0)),
        'm1_plain_eff_b_sf2',
    )

    # (2) Layer B forbids sensitivity_variant on case, solve, result, and study_execution.
    bad_b_var_case = _tamper_case(
        case_b,
        parameters_patch=lambda p: p['df_application']['A'].__setitem__('sensitivity_variant', 'scalar_sf_const_air'),
    )
    with pytest.raises(ValueError, match='sensitivity_variant'):
        save_case(bad_b_var_case, tmp_path / 'r2_m1_b_var_case.h5')
    raw_bv = tmp_path / 'r2_m1_b_var_raw.h5'
    hdf5_data.write_record(raw_bv, bad_b_var_case, 'CaseData')
    with pytest.raises(ValueError, match='sensitivity_variant'):
        load_case(raw_bv)
    with pytest.raises(ValueError, match='sensitivity_variant'):
        run_case(bad_b_var_case)
    _assert_result_rejected_all_7(
        _tamper_result(res_b, metadata_patch=lambda m: m['effective_settings']['study_execution'].__setitem__('sensitivity_variant', 'scalar_sf_const_air')),
        'm1_layer_b_eff_study_var',
    )

    # (3) Stripping sensitivity_variant and setting scale_F=2 on all copies + eff rejected across all 7 paths (and on CaseData).
    def _hide_scalar_variant(m):
        copies = (m['parameters']['df_application'], m['df_metadata'], m['diagnostics']['df_metadata'])
        for root in copies:
            root['A'].pop('sensitivity_variant')
        m['effective_settings']['study_execution'].pop('sensitivity_variant')
        for root in (*copies, m['effective_settings']['flow']['sides']):
            for side in 'AB':
                row = root[side]
                row['scale_F'] = 2.0
                if 'applied_cF' in row:
                    row['applied_cF'] = {k: 2.0 * v for k, v in row['base_cF'].items()}

    _assert_result_rejected_all_7(_tamper_result(res_s, metadata_patch=_hide_scalar_variant), 'm1_hide_variant_2_2')
    bad_s_strip_case = _tamper_case(case_s, parameters_patch=lambda p: p['df_application']['A'].pop('sensitivity_variant'))
    with pytest.raises(ValueError, match='scale_F'):
        save_case(bad_s_strip_case, tmp_path / 'r2_m1_strip_case.h5')

    # --- R2-M2: missing or non-mapping parent rows & solved status across both layers ---
    for tag, patch_fn in (
        ('m2_b_pop_eff_b', lambda m: m['effective_settings']['flow']['sides'].pop('B')),
        ('m2_b_df_meta_b_42', lambda m: m['df_metadata'].__setitem__('B', 42)),
        ('m2_b_diag_meta_b_42', lambda m: m['diagnostics']['df_metadata'].__setitem__('B', 42)),
    ):
        _assert_result_rejected_all_7(_tamper_result(res_b, metadata_patch=patch_fn), tag)

    for tag, patch_fn in (
        ('m2_s_eff_b_unsolved', lambda m: m['effective_settings']['flow']['sides']['B'].__setitem__('solved', False)),
        ('m2_s_pop_eff_b', lambda m: m['effective_settings']['flow']['sides'].pop('B')),
        ('m2_s_df_meta_b_42', lambda m: m['df_metadata'].__setitem__('B', 42)),
        ('m2_s_diag_meta_b_42', lambda m: m['diagnostics']['df_metadata'].__setitem__('B', 42)),
    ):
        _assert_result_rejected_all_7(_tamper_result(res_s, metadata_patch=patch_fn), tag)


def test_astra_r3_h1_m1_m2_l1_counterexamples(tmp_path):
    """Reproduce every Astra r3 counterexample (R3-H1, R3-M1, R3-M2, R3-L1) plus genuine single-side control."""
    from tm1.data_types.persistence_validation import audit_study_rule_c

    def _assert_rejected_all_7(bad_res, tag: str, *, full_only: bool = False) -> None:
        with pytest.raises(ValueError):
            save_result(bad_res, tmp_path / f'r3_save_{tag}.h5')
        raw_path = tmp_path / f'r3_raw_{tag}.h5'
        hdf5_data.write_record(raw_path, bad_res, 'FieldResult')
        with pytest.raises(ValueError):
            load_result(raw_path)
        if not full_only:
            with pytest.raises(ValueError):
                load_result_header(raw_path, include_model_parameters=True)
            with pytest.raises(ValueError):
                load_result_header(raw_path, include_model_parameters=False)
            with pytest.raises(ValueError):
                load_result_field(raw_path, 'Ta')
            with pytest.raises(ValueError):
                load_result_design_field(raw_path, 'L_field_m')
            with pytest.raises(ValueError):
                load_result_design_field(raw_path, 't_field_m')
        _, _, _, issues = audit_study_rule_c(bad_res.metadata, bad_res.grid)
        assert issues, tag
        qual, _, pol = _audit_policy(bad_res, allow_transfer=True)
        assert qual['design']['eligible'] is False, tag
        assert qual['optimization']['passed'] is False, tag
        assert pol['formal_eligible'] is False, tag
        assert pol['exploration_eligible'] is False, tag

    case_l = prepare_case(_graded_l_cfg(nx=8, ny=6, nz=3, per_cell=False, df_mode='cfd_smooth', t_mm=0.35), case_id='r3-L')
    res_l = run_case(case_l)
    case_g = prepare_case(
        _graded_l_cfg(
            nx=8, ny=6, nz=3, per_cell=False, df_mode='cfd_smooth',
            graded_l_study=False, graded_t_study=True,
            l_ctrl=[7.0, 7.0, 7.0], t_ctrl=[0.35, 0.45, 0.55],
        ),
        case_id='r3-G',
    )
    res_g = run_case(case_g)

    # Non-uniform grid Layer A explicit scalar_sf_const_air fixture.
    cfg_vol = _graded_l_cfg(
        l_ctrl=[6.0, 6.2, 8.0], t_mm=0.35, nx=12, ny=10, nz=9,
        per_cell=False, df_mode='cfd_smooth',
        fixed_port_x_cells=(2, 3, 2, 3, 2),
        bc_b=PartialBCConfig(dir=3, in_ctr=0.140, in_w=0.040, out_ctr=0.042, out_w=0.040),
    )
    case_vol = prepare_case(cfg_vol, case_id='r3-vol')
    dx, dy, dz = (case_vol.grid['d' + ax] for ax in 'xyz')
    vol = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
    l_vol = float(np.average(case_vol.design_fields['L_field_m'] * 1e3, weights=vol))
    sf_vol = float(_native_df.gyroid_air_hx_sf(l_vol, 0.35))
    case_s = _tamper_case(
        case_vol,
        parameters_patch=lambda p: p.__setitem__(
            'df_application',
            {
                'A': {'scale_K': 1.0, 'scale_F': sf_vol, 'scale_F_mode': 'scalar', 'sensitivity_variant': 'scalar_sf_const_air'},
                'B': {'scale_K': 1.0, 'scale_F': _WATER_GYROID_SF, 'scale_F_mode': 'scalar'},
            },
        ),
    )
    res_s = run_case(case_s)

    # --- R3-H1: explicit effective_settings=None (and df_metadata=None / diagnostics.df_metadata=None) on stripped result ---
    def _strip_l(p):
        p.pop('graded_l_study')
        p.pop('study_reference_geometry_mm')

    for tag, bad_val in (
        ('h1_eff_none', None),
        ('h1_eff_false', False),
        ('h1_eff_list', []),
        ('h1_eff_str', 'bad'),
    ):
        _assert_rejected_all_7(
            _tamper_result(res_l, metadata_patch=lambda m, v=bad_val: (_strip_l(m['parameters']), m.__setitem__('effective_settings', v))),
            tag,
        )
    _assert_rejected_all_7(
        _tamper_result(res_l, metadata_patch=lambda m: (_strip_l(m['parameters']), m.__setitem__('df_metadata', None))),
        'h1_df_meta_none',
    )
    _assert_rejected_all_7(
        _tamper_result(res_l, metadata_patch=lambda m: (_strip_l(m['parameters']), m['diagnostics'].__setitem__('df_metadata', None))),
        'h1_diag_df_meta_none',
    )

    # --- R3-M1: popped or unknown tpms_type + K_m2[::-1] on graded_t smooth Layer A ---
    def _pop_topo_flip_k(m):
        m['parameters'].pop('tpms_type')
        m['design_fields']['K_m2'] = np.ascontiguousarray(m['design_fields']['K_m2'][::-1])

    def _unknown_topo_flip_k(m):
        m['parameters']['tpms_type'] = 'undeclared'
        m['design_fields']['K_m2'] = np.ascontiguousarray(m['design_fields']['K_m2'][::-1])

    for tag, patch_fn in (('m1_pop_topo_k_flip', _pop_topo_flip_k), ('m1_unknown_topo_k_flip', _unknown_topo_flip_k)):
        _assert_rejected_all_7(_tamper_result(res_g, metadata_patch=patch_fn), tag)

    bad_case_topo = _tamper_case(
        case_g,
        parameters_patch=lambda p: p.pop('tpms_type'),
        design_patch=lambda d: d.__setitem__('K_m2', np.ascontiguousarray(d['K_m2'][::-1])),
    )
    with pytest.raises(ValueError, match='tpms_type'):
        save_case(bad_case_topo, tmp_path / 'r3_m1_case_topo.h5')
    raw_topo_c = tmp_path / 'r3_m1_case_topo_raw.h5'
    hdf5_data.write_record(raw_topo_c, bad_case_topo, 'CaseData')
    with pytest.raises(ValueError, match='tpms_type'):
        load_case(raw_topo_c)

    # --- R3-M2: doubled B base_cF/applied_cF on both plain smooth and non-uniform scalar_sf_const_air ---
    def _double_b_cf(m):
        for src in (m['df_metadata'], m['diagnostics']['df_metadata']):
            for key in ('base_cF', 'applied_cF'):
                src['B'][key] = {k: 2.0 * v for k, v in src['B'][key].items()}

    def _double_both_sides_cf(m):
        for src in (m['df_metadata'], m['diagnostics']['df_metadata']):
            for side in ('A', 'B'):
                for key in ('base_cF', 'applied_cF'):
                    src[side][key] = {k: 2.0 * v for k, v in src[side][key].items()}

    _assert_rejected_all_7(_tamper_result(res_l, metadata_patch=_double_b_cf), 'm2_plain_double_b_cf')
    _assert_rejected_all_7(_tamper_result(res_s, metadata_patch=_double_b_cf), 'm2_scalar_double_b_cf')
    _assert_rejected_all_7(_tamper_result(res_l, metadata_patch=_double_both_sides_cf), 'm2_plain_double_ab_cf', full_only=True)
    _assert_rejected_all_7(_tamper_result(res_s, metadata_patch=_double_both_sides_cf), 'm2_scalar_double_ab_cf', full_only=True)

    # --- R3-L1: nulled fluid_B_cfg + B summaries while B solved evidence remains ---
    def _missing_b_with_solved(m):
        m['parameters']['fluid_B_cfg'] = None
        m['df_metadata']['B'] = None
        m['diagnostics']['df_metadata']['B'] = None

    def _missing_b_eff_unsolved_but_exec_solved(m):
        _missing_b_with_solved(m)
        m['effective_settings']['flow']['sides']['B']['solved'] = False

    _assert_rejected_all_7(_tamper_result(res_l, metadata_patch=_missing_b_with_solved), 'l1_missing_b_eff_solved')
    _assert_rejected_all_7(_tamper_result(res_l, metadata_patch=_missing_b_eff_unsolved_but_exec_solved), 'l1_missing_b_exec_solved')

    # Positive control for R3-L1: genuine single-side Layer A result reloads cleanly on all 7 paths and stays (False, False).
    single_case = _tamper_case(case_l, parameters_patch=lambda p: p.__setitem__('fluid_B_cfg', None))
    single_res = run_case(single_case)
    assert single_res.metadata['input_resolution']['active_sides'] == ('A',)
    assert single_res.metadata['effective_settings']['flow']['sides']['B']['solved'] is False
    single_path = tmp_path / 'r3_l1_genuine_single.h5'
    save_result(single_res, single_path)
    loaded_single = load_result(single_path)
    load_result_header(single_path, include_model_parameters=True)
    load_result_header(single_path, include_model_parameters=False)
    load_result_field(single_path, 'Ta')
    load_result_design_field(single_path, 'L_field_m')
    load_result_design_field(single_path, 't_field_m')
    assert audit_study_rule_c(loaded_single.metadata, loaded_single.grid)[-1] == []
    _, _, pol_single = _audit_policy(loaded_single, allow_transfer=True)
    assert pol_single['formal_eligible'] is False and pol_single['exploration_eligible'] is False
