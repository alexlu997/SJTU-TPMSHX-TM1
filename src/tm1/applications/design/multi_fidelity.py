"""Multi-fidelity 3D fast-design service with custom partial-port support.

Combines three fidelity levels on the shared ComputeConfig / ComputeResult contract:
  L0: Fast 1D/analytic screening (run_design) for initial (Lx, s, height) candidates.
  L1: Fast 3D coarse-grid evaluation (evaluate_3d_condition) under the exact custom
      port_template with damped port-aware re-sizing of (Lx, s) to satisfy Q/dT and dP.
  L2: Optional fine-grid 3D verification (verify_candidates_3d).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import math
from pathlib import Path
from time import perf_counter
from typing import Any

from tm1.physical_models.tpms_calc import geometry as tpms_geometry
from tm1.postprocess.research_admission import DEFAULT_MAX_LOW_RE_HEAT_SHARE
from tm1.postprocess.verification_policy import (
    FINE_DP_METRIC_TOL,
    FINE_METRIC_TOL,
    summarize_stage_conditions,
)
from tm1.run_control.module_ports import RunControl

from .cases import DesignCase, validate_design_cases
from .report import cid
from .sizing import Design, K_STEEL, RHO_S
from .verify_3d import (
    DEFAULT_TOP_K,
    _build_port_bcs,
    _design_lengths,
    _ports_for_grid,
    _validate_df_mode_and_ports,
    _validate_grid_tuple,
    _validate_positive_int,
    _validate_unique_case_ids,
    evaluate_3d_condition,
    normalize_port_template,
    select_verification_grids,
    verify_candidates_3d,
)
from .workflow import DEFAULT_ARRANGEMENT, DEFAULT_PROP_MODEL, run_design

MULTI_FIDELITY_FORMAT = 'quick_design_multi_fidelity_3d_v1'
DEFAULT_COARSE_SCREEN_GRID = (16, 16, 16)


def _scaled_design(design: Design, *, Lx: float, s: float, height: float, k_s: float, rho_s: float) -> Design:
    geom = tpms_geometry(design.topo, design.l, design.t, k_s)
    eps_solid = 1.0 - float(geom['epsilon'])
    vol = float(Lx) * float(s) * float(height)
    wt = vol * eps_solid * float(rho_s)
    out = replace(design, Lx=float(Lx), s=float(s), height=float(height), V=vol, weight=wt)
    if hasattr(design, 'drag_basis'):
        out.drag_basis = design.drag_basis
    return out


def _suggest_resized_dims(
    design: Design,
    cases: Sequence[DesignCase],
    conditions: Sequence[Mapping[str, Any]],
    *,
    fixed_height: float | None,
    max_span_m: float | None,
    max_length_m: float | None,
) -> tuple[float, float, float, str] | None:
    """Compute a bounded damped (Lx, s, height) update from coarse-3D constraint ratios."""
    lx, s, h = _design_lengths(design)
    max_dp_ratio = 0.0
    max_th_ratio = 0.0
    any_failed_solve = False

    for case, row in zip(cases, conditions):
        if row.get('status') != 'completed':
            any_failed_solve = True
            continue
        metrics = row.get('metrics') or {}
        for m_key, lim in (('dP_hot_frac', case.dPlim_h), ('dP_cold_frac', case.dPlim_c)):
            val = metrics.get(m_key)
            if isinstance(val, (int, float)) and math.isfinite(val) and lim > 0.0:
                max_dp_ratio = max(max_dp_ratio, float(val) / float(lim))
        if case.dT is not None:
            t_out = metrics.get('T_out_hot_K')
            if isinstance(t_out, (int, float)) and math.isfinite(t_out):
                actual_dt = max(float(case.T_in_h) - float(t_out), 1e-6)
                max_th_ratio = max(max_th_ratio, float(case.dT) / actual_dt)
        elif case.Q is not None:
            q_hot = metrics.get('Q_hot_W')
            if isinstance(q_hot, (int, float)) and math.isfinite(q_hot) and q_hot > 0.0:
                max_th_ratio = max(max_th_ratio, float(case.Q) / float(q_hot))

    if any_failed_solve and max_dp_ratio == 0.0 and max_th_ratio == 0.0:
        return None
    if max_dp_ratio <= 1.0 and max_th_ratio <= 1.0:
        return None

    new_lx, new_s, new_h = lx, s, h
    reasons: list[str] = []

    if max_dp_ratio > 1.0:
        # Pressure drop scales roughly with 1 / A_cross^2; damp with exponent 0.35..0.5.
        scale_s = min(max(math.pow(max_dp_ratio, 0.40) * 1.03, 1.04), 1.35)
        new_s = s * scale_s
        if max_span_m is not None:
            new_s = min(new_s, float(max_span_m))
        if fixed_height is None:
            new_h = new_s
        reasons.append(f'dP_ratio={max_dp_ratio:.3f}->s*{new_s / s:.3f}')

    if max_th_ratio > 1.0:
        scale_lx = min(max(math.pow(max_th_ratio, 0.75) * 1.03, 1.04), 1.45)
        new_lx = lx * scale_lx
        if max_length_m is not None:
            new_lx = min(new_lx, float(max_length_m))
        reasons.append(f'thermal_ratio={max_th_ratio:.3f}->Lx*{new_lx / lx:.3f}')

    if abs(new_lx - lx) <= 1e-9 and abs(new_s - s) <= 1e-9 and abs(new_h - h) <= 1e-9:
        return None
    return new_lx, new_s, new_h, '; '.join(reasons)


def resize_candidate_coarse_3d(
    design: Design,
    cases: Sequence[DesignCase],
    *,
    port_template: str | Mapping[str, Any] = 'full_open',
    coarse_grid: tuple[int, int, int] | None = DEFAULT_COARSE_SCREEN_GRID,
    port_wall_refine: bool | str = False,
    resize_iterations: int = 2,
    fixed_height: float | None = None,
    max_span_m: float | None = None,
    max_length_m: float | None = None,
    k_s: float = K_STEEL,
    rho_s: float = RHO_S,
    df_mode: str = 'cfd_smooth',
    allow_low_re_corners: bool = False,
    max_low_re_heat_share: float = DEFAULT_MAX_LOW_RE_HEAT_SHARE,
    allow_df_speed_admission: bool = False,
    allow_calibration_transfer: bool | None = None,
    control: RunControl | None = None,
) -> dict[str, Any]:
    """Evaluate one candidate on a coarse 3D grid with custom ports and optionally re-size (Lx, s)."""
    control = RunControl() if control is None else control
    template = normalize_port_template(port_template)
    _validate_df_mode_and_ports(df_mode, template, cases)
    n_iter = _validate_positive_int(resize_iterations + 1, 'resize_iterations + 1', minimum=1) - 1
    checked_grid = _validate_grid_tuple(coarse_grid, 'coarse_grid')

    current = design
    trace: list[dict[str, Any]] = []
    last_conditions: list[dict[str, Any]] = []
    last_summary: dict[str, Any] = {}
    last_grid_plan: dict[str, Any] = {}

    for step in range(n_iter + 1):
        control.check_cancelled()
        lengths = _design_lengths(current)
        ports = _ports_for_grid(*_build_port_bcs(current.arrangement, *lengths, template))
        d_h = float(tpms_geometry(current.topo, current.l, current.t, k_s)['D_h'])
        grid_plan = select_verification_grids(
            *lengths,
            d_h,
            ports,
            port_template_kind=template['kind'],
            port_wall_refine=port_wall_refine,
            coarse_grid=checked_grid,
            require_fine=False,
        )
        grid = grid_plan['coarse_grid']
        use_pwr = bool(grid_plan['port_wall_refine'])
        conditions = [
            evaluate_3d_condition(
                current,
                case,
                grid=grid,
                port_template=template,
                port_wall_refine=use_pwr,
                k_s=k_s,
                df_mode=df_mode,
                allow_low_re_corners=allow_low_re_corners,
                max_low_re_heat_share=max_low_re_heat_share,
                allow_df_speed_admission=allow_df_speed_admission,
                allow_calibration_transfer=allow_calibration_transfer,
                control=control,
            )
            for case in cases
        ]
        summary = summarize_stage_conditions(conditions)
        all_constraints_ok = all(
            r.get('status') == 'completed' and bool((r.get('constraints') or {}).get('passed'))
            for r in conditions
        )
        trace.append({
            'step': step,
            'Lx_m': float(lengths[0]),
            's_m': float(lengths[1]),
            'height_m': float(lengths[2]),
            'V_m3': float(current.V),
            'weight_kg': float(current.weight),
            'grid': list(grid),
            'all_constraints_passed': all_constraints_ok,
            'worst_margin_norm': summary.get('worst_margin_norm'),
            'adjustment': None,
        })
        last_conditions, last_summary, last_grid_plan = conditions, summary, grid_plan
        if all_constraints_ok or step >= n_iter:
            break
        proposal = _suggest_resized_dims(
            current,
            cases,
            conditions,
            fixed_height=fixed_height,
            max_span_m=max_span_m,
            max_length_m=max_length_m,
        )
        if proposal is None:
            break
        new_lx, new_s, new_h, reason = proposal
        trace[-1]['adjustment'] = reason
        current = _scaled_design(current, Lx=new_lx, s=new_s, height=new_h, k_s=k_s, rho_s=rho_s)

    return {
        'config_id': cid(current),
        'initial_config_id': cid(design),
        'design': current,
        'resized': len(trace) > 1,
        'resize_steps': len(trace) - 1,
        'grid_plan': {**last_grid_plan, 'coarse_grid': list(last_grid_plan['coarse_grid']), 'fine_grid': None},
        'coarse_conditions': last_conditions,
        'coarse_summary': last_summary,
        'trace': trace,
    }


def multi_fidelity_design(
    cases: Sequence[DesignCase],
    *,
    port_template: str | Mapping[str, Any] = 'full_open',
    mode: str = 'auto',
    arrangement: str = DEFAULT_ARRANGEMENT,
    cell: tuple[str, float, float] | None = None,
    nodes: dict[str, Any] | None = None,
    top_k: int = DEFAULT_TOP_K,
    coarse_grid: tuple[int, int, int] | None = DEFAULT_COARSE_SCREEN_GRID,
    fine_grid: tuple[int, int, int] | None = None,
    port_wall_refine: bool | str = False,
    resize_iterations: int = 2,
    fine_check: bool = True,
    max_fine_checks: int | None = None,
    fine_metric_tol: float = FINE_METRIC_TOL,
    fine_dp_metric_tol: float = FINE_DP_METRIC_TOL,
    rho_s: float = RHO_S,
    k_s: float = K_STEEL,
    prop_model: str = DEFAULT_PROP_MODEL,
    height: float | None = None,
    max_span_m: float | None = None,
    max_length_m: float | None = None,
    df_mode: str = 'cfd_smooth',
    allow_low_re_corners: bool = False,
    max_low_re_heat_share: float = DEFAULT_MAX_LOW_RE_HEAT_SHARE,
    allow_df_speed_admission: bool = False,
    allow_calibration_transfer: bool | None = None,
    n_jobs: int | None = 1,
    control: RunControl | None = None,
    artifact_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run L0 (1D analytic) -> L1 (3D coarse custom-port re-sizing) -> L2 (3D fine verify)."""
    t_start = perf_counter()
    control = RunControl() if control is None else control
    validate_design_cases(cases)
    _validate_unique_case_ids(cases)
    template = normalize_port_template(port_template)
    _validate_df_mode_and_ports(df_mode, template, cases)
    k_top = _validate_positive_int(top_k, 'top_k')

    # L0: Fast 1D analytic screening for initial candidate pool.
    t_l0 = perf_counter()
    l0_designs, _ = run_design(
        cases,
        mode=mode,
        arrangement=arrangement,
        cell=cell,
        nodes=nodes,
        rho_s=rho_s,
        k_s=k_s,
        prop_model=prop_model,
        height=height,
        max_span_m=max_span_m,
        max_length_m=max_length_m,
        df_mode=df_mode,
        n_jobs=n_jobs,
        control=control,
    )
    l0_elapsed = perf_counter() - t_l0
    feasible_l0 = sorted((d for d in l0_designs if d.feasible), key=lambda d: (d.V, d.weight, cid(d)))[:k_top]

    # L1: Fast 3D coarse-grid evaluation & port-aware re-sizing.
    t_l1 = perf_counter()
    l1_candidates: list[dict[str, Any]] = []
    resized_designs: list[Design] = []
    for design in feasible_l0:
        entry = resize_candidate_coarse_3d(
            design,
            cases,
            port_template=template,
            coarse_grid=coarse_grid,
            port_wall_refine=port_wall_refine,
            resize_iterations=resize_iterations,
            fixed_height=height,
            max_span_m=max_span_m,
            max_length_m=max_length_m,
            k_s=k_s,
            rho_s=rho_s,
            df_mode=df_mode,
            allow_low_re_corners=allow_low_re_corners,
            max_low_re_heat_share=max_low_re_heat_share,
            allow_df_speed_admission=allow_df_speed_admission,
            allow_calibration_transfer=allow_calibration_transfer,
            control=control,
        )
        resized_designs.append(entry['design'])
        l1_candidates.append({k: v for k, v in entry.items() if k != 'design'})
    l1_elapsed = perf_counter() - t_l1

    # L2: Optional fine-grid 3D verification on the re-sized custom-port candidates.
    verification_3d: dict[str, Any] | None = None
    l2_elapsed = 0.0
    if fine_check and resized_designs:
        t_l2 = perf_counter()
        verification_3d = verify_candidates_3d(
            resized_designs,
            cases,
            top_k=len(resized_designs),
            port_template=template,
            port_wall_refine=port_wall_refine,
            coarse_grid=coarse_grid,
            fine_grid=fine_grid,
            fine_check=True,
            max_fine_checks=max_fine_checks,
            fine_metric_tol=fine_metric_tol,
            fine_dp_metric_tol=fine_dp_metric_tol,
            k_s=k_s,
            rho_s=rho_s,
            df_mode=df_mode,
            allow_low_re_corners=allow_low_re_corners,
            max_low_re_heat_share=max_low_re_heat_share,
            allow_df_speed_admission=allow_df_speed_admission,
            allow_calibration_transfer=allow_calibration_transfer,
            control=control,
            artifact_dir=artifact_dir,
        )
        l2_elapsed = perf_counter() - t_l2

    return {
        'format': MULTI_FIDELITY_FORMAT,
        'port_template': template,
        'arrangement': arrangement,
        'df_mode': df_mode,
        'l0_total_candidates': len(l0_designs),
        'l0_feasible_shortlist': len(feasible_l0),
        'l1_candidates': l1_candidates,
        'verification_3d': verification_3d,
        'timings_s': {
            'l0_analytic_s': l0_elapsed,
            'l1_coarse_3d_s': l1_elapsed,
            'l2_fine_verify_s': l2_elapsed,
            'total_s': perf_counter() - t_start,
        },
    }
