from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
import math
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from tm1.data_types.compute_config import (
    ComputeConfig, ExtrapPolicy, FeatureFlags, FluidConfig, GeometryConfig, PartialBCConfig, SolverConfig,
)
from tm1.physical_models.grid import SHANGHAI_GRID_3D, build_port_wall_grid, port_wall_min_counts, suggest_grid_3d
from tm1.physical_models.tpms_calc import geometry as tpms_geometry
from tm1.postprocess.api import evaluate
from tm1.postprocess.claims import EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED, claim_fields
from tm1.postprocess.research_admission import DEFAULT_MAX_LOW_RE_HEAT_SHARE, evaluate_research_acceptance
from tm1.postprocess.verification_policy import (
    FINE_DP_METRIC_TOL as FINE_DP_METRIC_TOL, FINE_METRIC_TOL as FINE_METRIC_TOL,
    FIVE_METRICS as FIVE_METRICS, MAX_APPROVED_LOW_RE_HEAT_SHARE as MAX_APPROVED_LOW_RE_HEAT_SHARE,
    PER_SIDE_ACCURACY_STATEMENT as PER_SIDE_ACCURACY_STATEMENT,
    check_fine_grid_flips as _check_fine_grid_flips, collect_per_side_drag_sources as _collect_per_side_drag_sources,
    compare_coarse_fine_metrics as compare_coarse_fine_metrics,
    condition_eligibility_tier as _condition_eligibility_tier,  # noqa: F401
    detect_transfer_and_extrapolation_flags as detect_transfer_and_extrapolation_flags,
    drag_source_entry as _drag_source_entry, format_side_source_key as _format_side_source_key,  # noqa: F401
    known_side_source_key as _known_side_source_key,  # noqa: F401
    summarize_stage_conditions as summarize_stage_conditions,
    validate_fine_dp_metric_tol as _validate_fine_dp_metric_tol, validate_fine_metric_tol as _validate_fine_metric_tol,
    validate_low_re_corner_policy as _validate_low_re_corner_policy, validate_strict_refinement as _validate_strict_refinement,
)
from tm1.preprocess.api import prepare_fixed_mass_flow_case
from tm1.run_control.cancellation import CancelledError
from tm1.run_control.diagnostics import ChokedFlowError, WaterStateError
from tm1.run_control.module_ports import RunControl
from tm1.solvers.api import run_case

from .cases import DesignCase, validate_design_cases
from .report import cid
from .sizing import Design, K_STEEL, RHO_S

VERIFICATION_FORMAT, DEFAULT_TOP_K = 'quick_design_verify_3d_v1', 3
METER_SCALE_COARSE_GRID, METER_SCALE_FINE_GRID = (32, 16, 16), (64, 32, 32)
SHANGHAI_COARSE_GRID, SHANGHAI_FINE_GRID = SHANGHAI_GRID_3D, (156, 26, 18)
COARSE_FULL_OPEN_BUDGET, FINE_FULL_OPEN_BUDGET = 8192, 65536
COARSE_PARTIAL_BUDGET, FINE_PARTIAL_BUDGET = 12880, 73008
PORT_WALL_REFINE_MIN_FIRST_CELL_RATIO, PORT_WALL_REFINE_MAX_STRETCH_RATIO = 5e-4, 500.0
_SHANGHAI_PORT_RATIOS = {'in_ctr_frac': 154.0 / 182.0, 'in_w_frac': 42.0 / 182.0,
                         'out_ctr_frac': 28.0 / 182.0, 'out_w_frac': 42.0 / 182.0}
RECOMMENDATION_LABELS_ZH = {
    'formal': '正式推荐',
    'exploration': '探索推荐（含研究例外，未通过严格设计资格）',
    'pending_fine_check': '待核（未做细网终验）',
    'not_final_checked': '未终验（候选在细网翻转或未完成细网终验）',
    'none': '尚无通过终验候选',
}
_RAW_METRIC_PAIRS = (
    ('Q_hot_W', 'Q', 1.0), ('Q_cold_uptake_W', 'Q_B', -1.0), ('dP_hot_Pa', 'dP_A', 1.0), ('dP_cold_Pa', 'dP_B', 1.0),
    ('T_out_hot_K', 'T_out_A', 1.0), ('T_out_cold_K', 'T_out_B', 1.0),
    ('mass_flow_A_kg_s', 'mass_flow_A', 1.0), ('mass_flow_B_kg_s', 'mass_flow_B', 1.0),
)

def _json_safe_float(value: float | None) -> float | str | None:
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return 'NaN' if math.isnan(value) else 'Infinity' if value > 0 else '-Infinity'
    return float(value)

def _validate_positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}, got {value!r}')
    return value

def _validate_unique_case_ids(cases: Sequence[DesignCase]) -> None:
    seen: set[int] = set()
    duplicates = [item.case for item in cases if item.case in seen or seen.add(item.case)]
    if duplicates:
        raise ValueError(f'duplicate condition IDs are not supported in 3D verification: {list(dict.fromkeys(duplicates))}')

def _validate_df_mode_and_ports(df_mode: str, template: Mapping[str, Any], cases: Sequence[DesignCase] | None = None) -> None:
    if df_mode not in ('cfd_smooth', 'experimental'):
        raise ValueError(f'unsupported df_mode: {df_mode!r}')
    kind = template.get('kind')
    if kind not in ('full_open', 'shanghai_staggered', 'partial_template'):
        raise ValueError(f'unsupported port_template kind: {kind!r}')
    if df_mode == 'experimental' and kind == 'partial_template':
        if cases is None:
            raise ValueError('custom partial_template ports in experimental mode require operating cases '
                             'to verify per-side air/water authorization')
        has_a, has_b = bool(template.get('side_A')), bool(template.get('side_B'))
        for item in cases:
            for active, side, fluid in ((has_a, 'A', item.hot_fluid), (has_b, 'B', item.cold_fluid)):
                if active and fluid not in ('air', 'water'):
                    raise ValueError(f'condition {item.case}: custom partial_template port on side {side} in '
                                     f'experimental mode is supported only for air and water, got {fluid!r}')

def _validate_grid_tuple(grid: Sequence[int] | None, name: str) -> tuple[int, int, int] | None:
    if grid is None:
        return None
    if isinstance(grid, (str, bytes)) or not isinstance(grid, Sequence) or len(grid) != 3:
        raise ValueError(f'{name} must be a 3-tuple of integers (Nx, Ny, Nz)')
    c0, c1, c2 = (_validate_positive_int(int(v) if type(v) is int else v, f'{name}[{i}]', minimum=2)
                  for i, v in enumerate(grid))
    return c0, c1, c2

def _validate_unit_fraction(value: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    val = float(value)
    if val < 0.0 or (not allow_zero and val <= 0.0) or val > 1.0:
        raise ValueError(f'{name} must be in {"[0, 1]" if allow_zero else "(0, 1]"}, got {val}')
    return val

def _resolve_admission_flags(df_mode: str, allow_low_re_corners: bool, max_low_re_heat_share: float,
                             allow_df_speed_admission: bool, allow_calibration_transfer: bool | None) -> bool:
    _validate_low_re_corner_policy(allow_low_re_corners, max_low_re_heat_share)
    if type(allow_df_speed_admission) is not bool:
        raise ValueError('allow_df_speed_admission must be a boolean')
    if allow_calibration_transfer is None:
        return df_mode == 'experimental'
    if type(allow_calibration_transfer) is not bool:
        raise ValueError('allow_calibration_transfer must be a boolean or None')
    return allow_calibration_transfer

def _design_lengths(design: Design) -> tuple[float, float, float]:
    return float(design.Lx), float(design.s), float(design.height if getattr(design, 'height', 0.0) > 0.0 else design.s)

def normalize_port_template(port_template: str | Mapping[str, Any] = 'full_open') -> dict[str, Any]:
    if isinstance(port_template, str):
        kind = port_template.strip().lower()
        if kind not in ('full_open', 'shanghai_staggered'):
            raise ValueError(f'unsupported port_template: {port_template!r}')
        return {'kind': kind}
    if not isinstance(port_template, Mapping):
        raise ValueError('port_template must be a template name or mapping')
    kind = str(port_template.get('kind', 'partial_template')).strip().lower()
    if kind in ('full_open', 'shanghai_staggered'):
        if extra := set(port_template) - {'kind'}:
            raise ValueError(f'{kind} port_template does not accept extra keys: {sorted(extra)}')
        return {'kind': kind}
    if kind != 'partial_template':
        raise ValueError(f'unsupported port_template kind: {kind!r}')
    normalized: dict[str, Any] = {'kind': 'partial_template'}
    for side in ('side_A', 'side_B'):
        if (raw := port_template.get(side)) is None:
            continue
        if not isinstance(raw, Mapping):
            raise ValueError(f'port_template.{side} must be a mapping')
        spec: dict[str, Any] = {}
        if 'dir' in raw and raw['dir'] is not None:
            if type(raw['dir']) is not int or not 0 <= raw['dir'] <= 5:
                raise ValueError(f'port_template.{side}.dir must be an integer in 0..5')
            spec['dir'] = raw['dir']
        for end in ('in', 'out'):
            for mid, label in (('', 'window'), ('_z', 'z-window')):
                ck, wk = f'{end}{mid}_ctr_frac', f'{end}{mid}_w_frac'
                if (ck in raw) != (wk in raw):
                    raise ValueError(f'port_template.{side} must provide {ck} and {wk} together')
                if ck in raw:
                    ctr = _validate_unit_fraction(raw[ck], f'port_template.{side}.{ck}', allow_zero=True)
                    width = _validate_unit_fraction(raw[wk], f'port_template.{side}.{wk}')
                    if ctr - 0.5 * width < -1e-12 or ctr + 0.5 * width > 1.0 + 1e-12:
                        detail = f' [{ctr - 0.5 * width}, {ctr + 0.5 * width}]' if not mid else ''
                        raise ValueError(f'port_template.{side} {end} {label}{detail} exceeds [0, 1]')
                    spec[ck], spec[wk] = ctr, width
        normalized[side] = spec
    return normalized

def _cross_spans(direction: int, L_dom: float, H_dom: float, Lz: float) -> tuple[float, float]:
    axis = direction // 2
    return (H_dom, Lz) if axis == 0 else (L_dom, Lz) if axis == 1 else (L_dom, H_dom)

def _build_port_bcs(arrangement: str, L_dom: float, H_dom: float, Lz: float,
                    template: Mapping[str, Any]) -> tuple[PartialBCConfig, PartialBCConfig]:
    kind = template['kind']
    if arrangement not in ('cross', 'counter'):
        raise ValueError(f'unsupported arrangement for 3D mapping: {arrangement!r}')
    if kind == 'shanghai_staggered' and arrangement != 'cross':
        raise ValueError('shanghai_staggered port template requires cross arrangement')

    def _make_bc(direction: int, spec: Mapping[str, Any] = ()) -> PartialBCConfig:
        s = spec or {}
        c1, c2 = _cross_spans(direction, L_dom, H_dom, Lz)
        return PartialBCConfig(
            dir=direction, in_ctr=s.get('in_ctr_frac', 0.5) * c1, in_w=s.get('in_w_frac', 1.0) * c1,
            out_ctr=s.get('out_ctr_frac', 0.5) * c1, out_w=s.get('out_w_frac', 1.0) * c1,
            in_z_ctr=s.get('in_z_ctr_frac', 0.5) * c2, in_z_w=s.get('in_z_w_frac', 1.0) * c2,
            out_z_ctr=s.get('out_z_ctr_frac', 0.5) * c2, out_z_w=s.get('out_z_w_frac', 1.0) * c2)

    bc_a = _make_bc(0)
    bc_b = _make_bc(3 if arrangement == 'cross' else 1, _SHANGHAI_PORT_RATIOS if kind == 'shanghai_staggered' else {})
    if kind == 'partial_template':
        side_bcs = [_make_bc(spec.get('dir', default_bc.dir), spec) if (spec := template.get(side_key)) else default_bc
                    for side_key, default_bc in (('side_A', bc_a), ('side_B', bc_b))]
        return side_bcs[0], side_bcs[1]
    return bc_a, bc_b

def _ports_for_grid(bc_a: PartialBCConfig, bc_b: PartialBCConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    def _one(bc: PartialBCConfig) -> dict[str, Any]:
        return {'dir': bc.dir, 'in_ctr': bc.in_ctr, 'in_w': bc.in_w, 'out_ctr': bc.out_ctr, 'out_w': bc.out_w,
                **{k: v for k in ('in_z_ctr', 'in_z_w', 'out_z_ctr', 'out_z_w') if (v := getattr(bc, k)) is not None}}
    return _one(bc_a), _one(bc_b)

def inspect_port_wall_refine(lengths: tuple[float, float, float], counts: tuple[int, int, int],
                             ports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    min_counts = port_wall_min_counts(lengths, ports)
    probe_counts = tuple(max(c, m) for c, m in zip(counts, min_counts))
    widths = build_port_wall_grid(lengths, probe_counts, ports)
    axes: dict[str, dict[str, float]] = {}
    warnings_list: list[str] = []
    for axis, length, arr in zip('xyz', lengths, widths):
        min_cell, max_cell = float(arr.min()), float(arr.max())
        first_ratio, stretch = min_cell / length, max_cell / min_cell
        axes[axis] = {'length_m': float(length), 'min_cell_m': min_cell, 'max_cell_m': max_cell,
                      'first_cell_ratio': first_ratio, 'stretch_ratio': stretch}
        if first_ratio < PORT_WALL_REFINE_MIN_FIRST_CELL_RATIO or stretch > PORT_WALL_REFINE_MAX_STRETCH_RATIO:
            warnings_list.append(f'{axis}-axis port_wall_refine has first_cell/L={first_ratio:.3e} '
                                 f'(stretch {stretch:.1f}x) from fixed 3D wall layer width')
    return {'probe_counts': list(probe_counts), 'min_required_counts': list(min_counts),
            'axes': axes, 'stretch_warning': bool(warnings_list), 'warnings': warnings_list}

def _refine_grid_counts(coarse: tuple[int, int, int], lengths: tuple[float, float, float], D_h: float,
                        ports: Sequence[Mapping[str, Any]], *, port_wall_refine: bool, fine_budget: int) -> tuple[int, int, int]:
    min_fine = tuple(c + 1 for c in coarse)
    if port_wall_refine:
        min_fine = tuple(max(f, m) for f, m in zip(min_fine, port_wall_min_counts(lengths, ports)))
    if fine_budget < (min_cells := int(math.prod(min_fine))):
        raise ValueError(f'fine_max_cells={fine_budget} is too small to strictly refine coarse grid {coarse} '
                         f'in every direction (minimum required: {min_cells} cells for {min_fine})')
    suggested = suggest_grid_3d(*lengths, D_h, max_cells=fine_budget, port_wall_refine=port_wall_refine, ports=ports)
    if 2 * math.prod(coarse) <= math.prod(suggested) <= fine_budget and all(f > c for f, c in zip(suggested, coarse)):
        return suggested
    scale = min((fine_budget / max(math.prod(coarse), 1)) ** (1.0 / 3.0), 2.0)
    fine = [max(mf, int(round(c * scale))) for c, mf in zip(coarse, min_fine)]
    while math.prod(fine) > fine_budget:
        if not (reducible := [i for i in range(3) if fine[i] > min_fine[i]]):
            break
        fine[max(reducible, key=lambda i: fine[i] - min_fine[i])] -= 1
    result = (fine[0], fine[1], fine[2])
    if math.prod(result) > fine_budget:
        raise ValueError(f'fine_max_cells={fine_budget} cannot fit a strictly refined grid for {coarse} '
                         f'(smallest valid fine grid: {result} with {math.prod(result)} cells)')
    _validate_strict_refinement(coarse, result)
    return result

def _check_explicit_grid(grid: tuple[int, int, int], name: str, max_cells: int | None,
                         use_pwr: bool = False, lengths: tuple[float, float, float] | None = None,
                         ports: Sequence[Mapping[str, Any]] = ()) -> None:
    if max_cells is not None and math.prod(grid) > max_cells:
        raise ValueError(f'{name} {grid} ({math.prod(grid)} cells) exceeds {name.replace("_grid", "_max_cells")}={max_cells}')
    if use_pwr and lengths is not None:
        mins = port_wall_min_counts(lengths, ports)
        if any(c < m for c, m in zip(grid, mins)):
            raise ValueError(f'{name} {grid} is below port_wall_refine minimum counts {mins}')

def select_verification_grids(
    L_dom: float, H_dom: float, Lz: float, D_h: float, ports: Sequence[Mapping[str, Any]], *,
    port_template_kind: str = 'full_open', port_wall_refine: bool | str = 'auto',
    coarse_grid: Sequence[int] | None = None, fine_grid: Sequence[int] | None = None,
    coarse_max_cells: int | None = None, fine_max_cells: int | None = None, require_fine: bool = True,
) -> dict[str, Any]:
    if port_wall_refine not in ('auto', True, False):
        raise ValueError("port_wall_refine must be 'auto', True, or False")
    lengths = (float(L_dom), float(H_dom), float(Lz))
    explicit_coarse, explicit_fine = _validate_grid_tuple(coarse_grid, 'coarse_grid'), _validate_grid_tuple(fine_grid, 'fine_grid')
    for val, name in ((coarse_max_cells, 'coarse_max_cells'), (fine_max_cells, 'fine_max_cells')):
        if val is not None:
            _validate_positive_int(val, name, minimum=24)

    is_shanghai = port_template_kind == 'shanghai_staggered' and max(lengths) <= 0.45 + 1e-9
    is_meter_open = (port_template_kind == 'full_open' and math.isclose(L_dom, 1.0, rel_tol=1e-6)
                     and math.isclose(H_dom, 0.5, rel_tol=1e-6) and math.isclose(Lz, 0.5, rel_tol=1e-6))

    pwr_check: dict[str, Any] | None = None
    if port_wall_refine == 'auto':
        if port_template_kind == 'full_open':
            use_pwr = False
        else:
            try:
                pwr_check = inspect_port_wall_refine(lengths, SHANGHAI_COARSE_GRID if is_shanghai else (56, 14, 10), ports)
                use_pwr = not pwr_check['stretch_warning']
            except ValueError as exc:
                pwr_check, use_pwr = {'stretch_warning': True, 'warnings': [str(exc)]}, False
    else:
        use_pwr = bool(port_wall_refine)

    if explicit_coarse is not None:
        _check_explicit_grid(explicit_coarse, 'coarse_grid', coarse_max_cells, use_pwr, lengths, ports)
        coarse, tier = explicit_coarse, 'explicit'
    elif is_shanghai and use_pwr and coarse_max_cells is None:
        coarse, tier = SHANGHAI_COARSE_GRID, 'shanghai_staggered_verified'
    elif is_meter_open and not use_pwr and coarse_max_cells is None:
        coarse, tier = METER_SCALE_COARSE_GRID, 'meter_full_open_verified'
    else:
        budget = (COARSE_FULL_OPEN_BUDGET if port_template_kind == 'full_open' else COARSE_PARTIAL_BUDGET) if coarse_max_cells is None else coarse_max_cells
        if use_pwr and budget < int(math.prod(mins := port_wall_min_counts(lengths, ports))):
            raise ValueError(f'coarse_max_cells={budget} is below the port_wall_refine minimum grid ({int(math.prod(mins))} cells for {mins})')
        coarse = suggest_grid_3d(*lengths, D_h, max_cells=budget, port_wall_refine=use_pwr, ports=ports)
        if math.prod(coarse) > budget:
            raise ValueError(f'coarse_max_cells={budget} is below the minimum valid 3D grid ({math.prod(coarse)} cells for {coarse})')
        tier = 'suggested_full_open' if port_template_kind == 'full_open' else 'suggested_partial'

    fine: tuple[int, int, int] | None = None
    if require_fine:
        if explicit_fine is not None:
            fine = explicit_fine
            _validate_strict_refinement(coarse, fine)
            _check_explicit_grid(fine, 'fine_grid', fine_max_cells, use_pwr, lengths, ports)
        elif is_shanghai and use_pwr and coarse == SHANGHAI_COARSE_GRID and fine_max_cells is None:
            fine = SHANGHAI_FINE_GRID
        elif is_meter_open and not use_pwr and coarse == METER_SCALE_COARSE_GRID and fine_max_cells is None:
            fine = METER_SCALE_FINE_GRID
        else:
            fine_budget = (FINE_FULL_OPEN_BUDGET if port_template_kind == 'full_open' else FINE_PARTIAL_BUDGET) if fine_max_cells is None else fine_max_cells
            fine = _refine_grid_counts(coarse, lengths, D_h, ports, port_wall_refine=use_pwr, fine_budget=fine_budget)
        _validate_strict_refinement(coarse, fine)

    if use_pwr:
        pwr_check = inspect_port_wall_refine(lengths, coarse, ports)
    return {'tier': tier, 'coarse_grid': coarse, 'fine_grid': fine, 'coarse_cells': int(math.prod(coarse)),
            'fine_cells': int(math.prod(fine)) if fine is not None else None,
            'port_wall_refine': use_pwr, 'port_wall_refine_check': pwr_check}

def select_top_k_candidates(designs: Sequence[Design], top_k: int = DEFAULT_TOP_K) -> list[Design]:
    k = _validate_positive_int(top_k, 'top_k', minimum=1)
    feasible = [item for item in designs if getattr(item, 'feasible', False)]
    feasible.sort(key=lambda d: (d.V, d.weight, cid(d), d.topo, d.l, d.t, d.arrangement, d.s, d.Lx, getattr(d, 'height', 0.0)))
    return feasible[:k]

def build_3d_config(
    design: Design, case: DesignCase, *, grid: tuple[int, int, int],
    port_template: str | Mapping[str, Any] = 'full_open', port_wall_refine: bool = False,
    k_s: float = K_STEEL, df_mode: str = 'cfd_smooth',
) -> ComputeConfig:
    template = normalize_port_template(port_template)
    _validate_df_mode_and_ports(df_mode, template, [case])
    if not (math.isfinite(case.T_in_h) and math.isfinite(case.T_in_c) and case.T_in_h > case.T_in_c):
        raise ValueError(f'condition {case.case}: hot inlet temperature ({case.T_in_h} K) must exceed cold inlet temperature ({case.T_in_c} K)')
    if not (math.isfinite(case.mdot_h) and case.mdot_h > 0 and math.isfinite(case.mdot_c) and case.mdot_c > 0):
        raise ValueError(f'condition {case.case}: prescribed mass flows must be finite and positive')
    L_dom, H_dom, Lz = _design_lengths(design)
    bc_a, bc_b = _build_port_bcs(design.arrangement, L_dom, H_dom, Lz, template)
    nx, ny, nz = _validate_grid_tuple(grid, 'grid') or (32, 16, 16)
    return ComputeConfig(
        fluid_A=FluidConfig(type=case.hot_fluid, u_mps=1.0, T_in_K=float(case.T_in_h), P_in_Pa=float(case.P_in_h)),
        fluid_B=FluidConfig(type=case.cold_fluid, u_mps=1.0, T_in_K=float(case.T_in_c), P_in_Pa=float(case.P_in_c)),
        geometry=GeometryConfig(tpms=design.topo, L_cell_mm=float(design.l), t_wall_mm=float(design.t),
                                k_s_W_mK=float(k_s), L_dom_m=L_dom, H_dom_m=H_dom, Lz_m=Lz, delta_levelset=0.0),
        solver=SolverConfig(Nx=nx, Ny=ny, Nz=nz), bc_A=bc_a, bc_B=bc_b, extrap=ExtrapPolicy(allow=True),
        flags=FeatureFlags(port_wall_refine=bool(port_wall_refine), variable_rho_cp=True), envelope_mode='raise', df_mode=df_mode)

def _extract_optional_metric(metrics: Mapping[str, Any], name: str) -> tuple[float | None, str | None]:
    if (item := metrics.get(name)) is None:
        return None, 'missing'
    if item.status != 'available' or item.value is None or not math.isfinite(item.value):
        return None, f'{item.status}: {item.reason}'
    return float(item.value), None

def _evaluate_constraints(case: DesignCase, extracted: Mapping[str, float | None], converged: bool,
                          missing_metrics: Mapping[str, str] | None = None) -> dict[str, Any]:
    violations: list[str] = [] if converged else ['not_converged']
    margins: list[float] = []
    thermal_info: dict[str, Any] | None = None
    if case.dT is not None:
        if (t_out_hot := extracted.get('T_out_hot_K')) is not None:
            t_target = float(case.T_in_h - case.dT)
            margin_K, ok = t_target - t_out_hot, t_out_hot <= t_target
            margin_norm = margin_K / max(abs(case.dT), 1e-12)
            if not ok:
                violations.append(f'T_out_hot={t_out_hot:.3f}K > target={t_target:.3f}K')
            margins.append(margin_norm)
            thermal_info = {'kind': 'outlet_temperature', 'target_K': t_target, 'actual_K': t_out_hot,
                            'margin_K': margin_K, 'margin_norm': margin_norm, 'passed': ok}
    else:
        assert case.Q is not None
        if (q_hot := extracted.get('Q_hot_W')) is not None:
            q_target = float(case.Q)
            margin_W, ok = q_hot - q_target, q_hot >= q_target
            margin_norm = margin_W / max(abs(q_target), 1e-12)
            if not ok:
                violations.append(f'Q_hot={q_hot:.2f}W < target={q_target:.2f}W')
            margins.append(margin_norm)
            thermal_info = {'kind': 'duty', 'target_W': q_target, 'actual_hot_W': q_hot,
                            'actual_cold_uptake_W': extracted.get('Q_cold_uptake_W'),
                            'margin_W': margin_W, 'margin_norm': margin_norm, 'passed': ok}
    dp_info: dict[str, dict[str, Any] | None] = {'dP_hot': None, 'dP_cold': None}
    for out_key, metric_key, limit in (('dP_hot', 'dP_hot_frac', case.dPlim_h), ('dP_cold', 'dP_cold_frac', case.dPlim_c)):
        if (val := extracted.get(metric_key)) is not None:
            margin, ok = (limit - val) / max(limit, 1e-12), val <= limit
            if not ok:
                violations.append(f'{metric_key}={val:.5f} > limit={limit:.5f}')
            margins.append(margin)
            dp_info[out_key] = {'limit_frac': float(limit), 'actual_frac': val, 'margin_norm': margin, 'passed': ok}
    if missing_metrics:
        violations.extend(f'missing_metric:{k} ({v})' for k, v in missing_metrics.items())
    passed = False if missing_metrics else bool(
        converged and thermal_info and thermal_info['passed']
        and dp_info['dP_hot'] and dp_info['dP_hot']['passed']
        and dp_info['dP_cold'] and dp_info['dP_cold']['passed'])
    return {'passed': passed, 'converged': bool(converged), 'thermal': thermal_info, 'dP_hot': dp_info['dP_hot'],
            'dP_cold': dp_info['dP_cold'], 'worst_margin_norm': float(min(margins)) if margins else None, 'violations': violations}

def _failure_kind_for(stage: str, error: Exception) -> str:
    if isinstance(error, ChokedFlowError):
        return 'choked_flow'
    return 'water_state' if isinstance(error, WaterStateError) else ('preparation' if stage == 'prepare' else 'other')

def _qual_summary(qualification: Mapping[str, Any]) -> dict[str, Any]:
    d, o = qualification['design'], qualification['optimization']
    return {'design_status': d['status'], 'design_eligible': d['eligible'], 'design_reasons': list(d['reasons']),
            'optimization_status': o['status'], 'optimization_passed': o['passed'],
            'optimization_reasons': list(o['reasons']), 'optimization_deferred': list(o.get('deferred', ()))}

def _fallback_drag_sources(field_result: Any, prepared: Any, eligibility: Mapping[str, Any] | None, df_mode: str) -> dict[str, Any]:
    if sources := dict((eligibility or {}).get('drag_sources') or {}):
        return sources
    meta = (getattr(field_result, 'metadata', None) or {}) if field_result is not None else {}
    dm = meta['df_metadata'] if isinstance(meta.get('df_metadata'), Mapping) else {}
    da = (meta.get('parameters') or {}).get('df_application')
    if not isinstance(da, Mapping):
        da = (getattr(prepared, 'parameters', None) or {}).get('df_application') if prepared is not None else {}
    da = da if isinstance(da, Mapping) else {}
    return {side: entry for side in ('A', 'B') if (entry := _drag_source_entry(side, da.get(side), dm.get(side), dm.get('mode') or df_mode))}

def _condition_record(
    case: DesignCase, config: ComputeConfig, grid: tuple[int, int, int], port_wall_refine: bool, df_mode: str, *,
    status: str, stage: str, failure_kind: str | None, reason: str, case_id: str, result_id: str | None,
    prepared: Any, timings: dict[str, float], metrics: dict[str, Any] | None, missing_metrics: dict[str, str],
    constraints: dict[str, Any], eligibility: dict[str, Any], claims: Mapping[str, Any] | None,
    qualification: Mapping[str, Any] | None = None, artifacts: dict[str, str] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        'case': case.case, 'hot_fluid': case.hot_fluid, 'cold_fluid': case.cold_fluid, 'status': status,
        'stage': stage, 'failure_kind': failure_kind, 'reason': reason, 'case_id': case_id, 'result_id': result_id,
        'grid': {'Nx': grid[0], 'Ny': grid[1], 'Nz': grid[2], 'port_wall_refine': bool(port_wall_refine)},
        'df_mode': df_mode, 'ports': {'A': asdict(config.bc_A), 'B': asdict(config.bc_B)},
        'timings_s': timings, 'metrics': metrics, 'missing_metrics': missing_metrics, 'constraints': constraints,
        'eligibility': eligibility, 'claims': claims,
        'experimental_validation': claims['experimental_validation'] if claims is not None else EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED,
    }
    if prepared is not None:
        row['resolved_inlet_u_mps'] = {'A': float(prepared.parameters['u_A']), 'B': float(prepared.parameters['u_B'])}
        row['prescribed_mass_flow_kg_s'] = {'A': float(case.mdot_h), 'B': float(case.mdot_c)}
    if qualification is not None:
        row['qualification'] = _qual_summary(qualification)
    if artifacts is not None:
        row['artifacts'] = artifacts
    return row

def evaluate_3d_condition(
    design: Design, case: DesignCase, *, grid: tuple[int, int, int],
    port_template: str | Mapping[str, Any] = 'full_open', port_wall_refine: bool = False,
    k_s: float = K_STEEL, df_mode: str = 'cfd_smooth', allow_low_re_corners: bool = False,
    max_low_re_heat_share: float = DEFAULT_MAX_LOW_RE_HEAT_SHARE, allow_df_speed_admission: bool = False,
    allow_calibration_transfer: bool | None = None, control: RunControl | None = None,
    artifact_dir: str | Path | None = None,
) -> dict[str, Any]:
    control = RunControl() if control is None else control
    control.check_cancelled()
    allow_calibration_transfer = _resolve_admission_flags(
        df_mode, allow_low_re_corners, max_low_re_heat_share, allow_df_speed_admission, allow_calibration_transfer)
    config = build_3d_config(design, case, grid=grid, port_template=port_template,
                             port_wall_refine=port_wall_refine, k_s=k_s, df_mode=df_mode)
    case_id, stage, t_start = str(uuid4()), 'prepare', perf_counter()
    prepared = field_result = t_prepare = t_solve = t_post = partial_metrics = qualification = claims = eligibility = None
    missing_metrics: dict[str, str] = {}

    try:
        t0 = perf_counter()
        prepared = prepare_fixed_mass_flow_case(config, mass_flow_A_kg_s=float(case.mdot_h),
                                                mass_flow_B_kg_s=float(case.mdot_c), case_id=case_id)
        t_prepare = perf_counter() - t0; control.check_cancelled()

        stage, t1 = 'solve', perf_counter()
        field_result = run_case(prepared, control=control)
        t_solve = perf_counter() - t1; control.check_cancelled()

        stage, t2 = 'postprocess', perf_counter()
        performance = evaluate(field_result)
        qualification = performance.qualification
        acceptance = evaluate_research_acceptance(
            field_result, qualification, allow_nu_re_extrapolation=False,
            corner_limit=max_low_re_heat_share if allow_low_re_corners else None,
            allow_df_speed_admission=allow_df_speed_admission, allow_calibration_transfer=allow_calibration_transfer)
        claims = claim_fields('bo_condition', qualification,
                              applicability_evidence=field_result.metadata.get('applicability_evidence'),
                              study_acceptance=acceptance)
        eligibility = detect_transfer_and_extrapolation_flags(field_result.metadata, qualification, claims, acceptance)

        extracted: dict[str, float | None] = {}
        for out_key, metric_name, sign in _RAW_METRIC_PAIRS:
            val, err = _extract_optional_metric(performance.metrics, metric_name)
            if err is not None:
                extracted[out_key], missing_metrics[metric_name] = None, err
            else:
                assert val is not None
                extracted[out_key] = sign * val
        extracted['dP_hot_frac'] = extracted['dP_hot_Pa'] / float(case.P_in_h) if extracted['dP_hot_Pa'] is not None else None
        extracted['dP_cold_frac'] = extracted['dP_cold_Pa'] / float(case.P_in_c) if extracted['dP_cold_Pa'] is not None else None
        extracted['energy_imbalance_rel'] = _extract_optional_metric(performance.metrics, 'energy_imbalance_rel')[0]
        partial_metrics = {k: _json_safe_float(v) for k, v in extracted.items()}

        t_post = perf_counter() - t2
        timings = {'prepare_s': t_prepare, 'solve_s': t_solve, 'postprocess_s': t_post, 'input_ready_s': perf_counter() - t_start}
        converged = field_result.run_status.get('execution') == 'completed' and field_result.run_status.get('converged') is True
        constraints = _evaluate_constraints(case, extracted, converged, missing_metrics or None)

        if missing_metrics:
            fail_eligibility = {
                **eligibility, 'formal_eligible': False, 'exploration_eligible': False,
                'unapproved_rejects': list(dict.fromkeys([*eligibility['unapproved_rejects'], *(f'missing_metric:{k}' for k in missing_metrics)]))}
            return _condition_record(
                case, config, grid, port_wall_refine, df_mode, status='failed', stage='postprocess',
                failure_kind='missing_metrics', reason=f"3D metrics unavailable: {'; '.join(f'{k} ({v})' for k, v in missing_metrics.items())}",
                case_id=prepared.case_id, result_id=field_result.result_id, prepared=prepared, timings=timings,
                metrics=partial_metrics, missing_metrics=missing_metrics, constraints=constraints,
                eligibility=fail_eligibility, claims=claims, qualification=qualification)
    except (CancelledError, OSError):
        raise
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        fail_timings = {'input_ready_s': perf_counter() - t_start,
                        **{k: v for k, v in (('prepare_s', t_prepare), ('solve_s', t_solve), ('postprocess_s', t_post)) if v is not None}}
        fail_eligibility = {
            'design_eligible': False, 'strict_optimization_passed': False, 'research_admitted': False,
            'formal_eligible': False, 'exploration_eligible': False, 'exceptions_used': [], 'transfer_flags': [],
            'transfer_sources': [], 'extrapolation_flags': [], 'unapproved_rejects': [f'{stage}_failed'],
            'low_re_heat_share': {'A': None, 'B': None},
            'drag_sources': _fallback_drag_sources(field_result, prepared, eligibility, df_mode)}
        return _condition_record(
            case, config, grid, port_wall_refine, df_mode, status='failed', stage=stage,
            failure_kind=_failure_kind_for(stage, exc), reason=f'{type(exc).__name__}: {exc}',
            case_id=prepared.case_id if prepared is not None else case_id,
            result_id=field_result.result_id if field_result is not None else None, prepared=prepared,
            timings=fail_timings, metrics=partial_metrics, missing_metrics=missing_metrics,
            constraints={'passed': False, 'converged': False, 'worst_margin_norm': None, 'violations': [f'{stage}_failed: {exc}']},
            eligibility=fail_eligibility, claims=claims)

    saved_files: dict[str, str] = {}
    if artifact_dir is not None:
        from tm1.file_io.case_io import save_case
        from tm1.file_io.metrics_io import save_metrics
        from tm1.file_io.result_io import save_result
        out_dir = Path(artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_case(prepared, out_dir / 'case.yaml'); save_result(field_result, out_dir / 'results.h5'); save_metrics(performance, out_dir / 'metrics.json')
        saved_files = {'case': str(out_dir / 'case.yaml'), 'result': str(out_dir / 'results.h5'), 'metrics': str(out_dir / 'metrics.json')}

    return _condition_record(
        case, config, grid, port_wall_refine, df_mode, status='completed', stage='completed', failure_kind=None,
        reason='', case_id=prepared.case_id, result_id=field_result.result_id, prepared=prepared, timings=timings,
        metrics=partial_metrics, missing_metrics={}, constraints=constraints, eligibility=eligibility,
        claims=claims, qualification=qualification, artifacts=saved_files)

def _candidate_rank_key(entry: Mapping[str, Any]) -> tuple[Any, ...]:
    coarse = entry['coarse_summary']
    tier = 0 if coarse['formal_eligible'] else 1 if coarse['exploration_eligible'] else 2
    margin = coarse['worst_margin_norm']
    return (tier, entry['V_m3'], entry['weight_kg'], entry['config_id'], -(margin if margin is not None else -1e9))

def _approx_summary_for(design: Design) -> dict[str, Any]:
    L_dom, H_dom, Lz = _design_lengths(design)
    return {
        'config_id': cid(design), 'topology': design.topo, 'L_cell_mm': float(design.l), 't_wall_mm': float(design.t),
        'arrangement': design.arrangement, 's_m': H_dom, 'height_m': Lz, 'Lx_m': L_dom, 'V_m3': float(design.V),
        'weight_kg': float(design.weight), 'dP_hot_max_frac': _json_safe_float(design.dP_hot_max),
        'dP_cold_max_frac': _json_safe_float(design.dP_cold_max), 'T_out_hot_max_K': _json_safe_float(design.T_out_hot_max),
        'percase': [
            {'case': pc['case'], 'Q_W': _json_safe_float(pc['Q_W']), 'Q_cold_W': _json_safe_float(pc.get('Q_cold_W')),
             'dP_hot_Pa': _json_safe_float(pc['dP_hot_pa']), 'dP_hot_frac': _json_safe_float(pc['dP_hot_frac']),
             'dP_cold_Pa': _json_safe_float(pc['dP_cold_pa']), 'dP_cold_frac': _json_safe_float(pc['dP_cold_frac']),
             'T_out_hot_K': _json_safe_float(pc['T_air_out']), 'T_out_cold_K': _json_safe_float(pc['T_cold_out'])}
            for pc in getattr(design, 'percase', ())],
    }

def verify_candidates_3d(
    designs: Sequence[Design], cases: Sequence[DesignCase], *, top_k: int = DEFAULT_TOP_K,
    df_mode: str = 'cfd_smooth', port_template: str | Mapping[str, Any] = 'full_open',
    port_wall_refine: bool | str = 'auto', coarse_grid: Sequence[int] | None = None,
    fine_grid: Sequence[int] | None = None, coarse_max_cells: int | None = None,
    fine_max_cells: int | None = None, fine_check: bool = True, max_fine_checks: int | None = None,
    fine_metric_tol: float = FINE_METRIC_TOL, fine_dp_metric_tol: float = FINE_DP_METRIC_TOL,
    k_s: float = K_STEEL, rho_s: float = RHO_S, allow_low_re_corners: bool = False,
    max_low_re_heat_share: float = DEFAULT_MAX_LOW_RE_HEAT_SHARE, allow_df_speed_admission: bool = False,
    allow_calibration_transfer: bool | None = None, control: RunControl | None = None,
    artifact_dir: str | Path | None = None,
) -> dict[str, Any]:
    t_total_start = perf_counter()
    validate_design_cases(cases); _validate_unique_case_ids(cases)
    template = normalize_port_template(port_template)
    _validate_df_mode_and_ports(df_mode, template, cases)
    if type(fine_check) is not bool:
        raise ValueError('fine_check must be a boolean')
    if max_fine_checks is not None:
        _validate_positive_int(max_fine_checks, 'max_fine_checks', minimum=1)
    tol, dp_tol = _validate_fine_metric_tol(fine_metric_tol), _validate_fine_dp_metric_tol(fine_dp_metric_tol)
    allow_calibration_transfer = _resolve_admission_flags(
        df_mode, allow_low_re_corners, max_low_re_heat_share, allow_df_speed_admission, allow_calibration_transfer)
    explicit_coarse = _validate_grid_tuple(coarse_grid, 'coarse_grid')
    if coarse_max_cells is not None:
        _validate_positive_int(coarse_max_cells, 'coarse_max_cells', minimum=24)
    if explicit_coarse is not None:
        _check_explicit_grid(explicit_coarse, 'coarse_grid', coarse_max_cells)
    if fine_check:
        explicit_fine = _validate_grid_tuple(fine_grid, 'fine_grid')
        if fine_max_cells is not None:
            _validate_positive_int(fine_max_cells, 'fine_max_cells', minimum=24)
        if explicit_fine is not None:
            _check_explicit_grid(explicit_fine, 'fine_grid', fine_max_cells)
        if explicit_coarse is not None and explicit_fine is not None:
            _validate_strict_refinement(explicit_coarse, explicit_fine)
    control = RunControl() if control is None else control
    control.check_cancelled()

    shortlist_input = select_top_k_candidates(designs, top_k=top_k)
    policy = {
        'top_k': top_k, 'df_mode': df_mode, 'port_template': template, 'port_wall_refine': port_wall_refine,
        'fine_check': fine_check, 'fine_metric_tol': tol, 'fine_dp_metric_tol': dp_tol,
        'allow_low_re_corners': allow_low_re_corners, 'max_low_re_heat_share': float(max_low_re_heat_share),
        'allow_df_speed_admission': allow_df_speed_admission, 'allow_calibration_transfer': allow_calibration_transfer,
        'rho_s_kg_m3': float(rho_s), 'k_s_W_mK': float(k_s),
    }

    def _build_report(status, *, study_drag_sources, drag_basis_consistent, track, final_checked, rec_entry, rec_summary, candidates):
        return {
            'format': VERIFICATION_FORMAT, 'status': status, 'policy': policy,
            'study_drag_sources': study_drag_sources, 'drag_basis_consistent': drag_basis_consistent,
            'recommendation_track': track, 'recommendation_label_zh': RECOMMENDATION_LABELS_ZH[track],
            'final_checked': final_checked, 'recommended_config_id': rec_entry['config_id'] if rec_entry else None,
            'recommended': rec_summary, 'candidates': candidates, 'accuracy_statement': PER_SIDE_ACCURACY_STATEMENT,
            'physical_validation': EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED, 'elapsed_s': perf_counter() - t_total_start,
        }

    if not shortlist_input:
        return _build_report('no_feasible_candidates', study_drag_sources=[], drag_basis_consistent=True,
                             track='none', final_checked=True, rec_entry=None, rec_summary=None, candidates=[])

    def _run_stage(design: Design, grid: tuple[int, int, int], use_pwr: bool, stage_dir: Path | None) -> list[dict[str, Any]]:
        return [evaluate_3d_condition(
            design, case, grid=grid, port_template=template, port_wall_refine=use_pwr, k_s=k_s, df_mode=df_mode,
            allow_low_re_corners=allow_low_re_corners, max_low_re_heat_share=max_low_re_heat_share,
            allow_df_speed_admission=allow_df_speed_admission, allow_calibration_transfer=allow_calibration_transfer,
            control=control, artifact_dir=(stage_dir / f'case_{case.case}' if stage_dir is not None else None)) for case in cases]

    entries: list[dict[str, Any]] = []
    meta_by_id: dict[int, dict[str, Any]] = {}
    for index, design in enumerate(shortlist_input):
        control.check_cancelled()
        lengths = _design_lengths(design)
        ports = _ports_for_grid(*_build_port_bcs(design.arrangement, *lengths, template))
        D_h = float(tpms_geometry(design.topo, design.l, design.t, k_s)['D_h'])
        grid_plan = select_verification_grids(
            *lengths, D_h, ports, port_template_kind=template['kind'], port_wall_refine=port_wall_refine,
            coarse_grid=coarse_grid, coarse_max_cells=coarse_max_cells, require_fine=False)
        c_dir = Path(artifact_dir) / f'cand_{index:02d}_{cid(design)}' / 'coarse' if artifact_dir is not None else None
        coarse_conditions = _run_stage(design, grid_plan['coarse_grid'], grid_plan['port_wall_refine'], c_dir)
        entry = {
            'screening_rank': index + 1, 'config_id': cid(design), 'topology': design.topo,
            'L_cell_mm': float(design.l), 't_wall_mm': float(design.t), 'arrangement': design.arrangement,
            's_m': lengths[1], 'height_m': lengths[2], 'Lx_m': lengths[0], 'V_m3': float(design.V),
            'weight_kg': float(design.weight), 'approx': _approx_summary_for(design),
            'grid_plan': {**grid_plan, 'coarse_grid': list(grid_plan['coarse_grid']), 'fine_grid': None},
            'coarse_conditions': coarse_conditions, 'coarse_summary': summarize_stage_conditions(coarse_conditions),
            'fine_check_status': 'not_run', 'fine_flip_reasons': [], 'fine_conditions': [],
            'fine_summary': None, 'fine_vs_coarse': None, 'track': 'none',
        }
        entries.append(entry)
        meta_by_id[id(entry)] = {'design': design, 'coarse_grid': grid_plan['coarse_grid'],
                                 'use_pwr': grid_plan['port_wall_refine'], 'lengths': lengths, 'D_h': D_h, 'ports': ports}

    _, study_drag_sources, drag_basis_consistent, study_drag_sigs = _collect_per_side_drag_sources(
        [row for entry in entries for row in entry['coarse_conditions']])
    if not drag_basis_consistent:
        mismatch_note = 'mixed_drag_source_in_study:' + ' | '.join(study_drag_sigs)
        for entry in entries:
            cs = entry['coarse_summary']
            cs['formal_eligible'] = cs['exploration_eligible'] = False
            cs['unapproved_rejects'] = list(dict.fromkeys([*cs['unapproved_rejects'], mismatch_note]))

    entries.sort(key=_candidate_rank_key)
    for rank, entry in enumerate(entries, start=1):
        entry['rank_3d'] = rank

    shortlisted = [e for e in entries if e['coarse_summary']['formal_eligible'] or e['coarse_summary']['exploration_eligible']]
    recommendation_track, recommended_entry, final_checked = 'none', None, True

    if not fine_check:
        final_checked = False
        if shortlisted:
            recommendation_track = 'pending_fine_check'
            for entry in shortlisted:
                entry['track'], entry['fine_check_status'] = 'pending_fine_check', 'skipped'
    elif shortlisted:
        best_exploration, checks_done, unchecked_remaining, unchecked_formal = None, 0, False, False
        for idx, entry in enumerate(shortlisted):
            if max_fine_checks is not None and checks_done >= max_fine_checks:
                unchecked_remaining, unchecked_formal = True, unchecked_formal or entry['coarse_summary']['formal_eligible']
                entry['fine_check_status'] = 'not_checked_budget'
                continue
            control.check_cancelled()
            meta = meta_by_id[id(entry)]
            try:
                fine_plan = select_verification_grids(
                    *meta['lengths'], meta['D_h'], meta['ports'], port_template_kind=template['kind'],
                    port_wall_refine=meta['use_pwr'], coarse_grid=meta['coarse_grid'], fine_grid=fine_grid,
                    coarse_max_cells=coarse_max_cells, fine_max_cells=fine_max_cells, require_fine=True)
            except ValueError as exc:
                unchecked_remaining, unchecked_formal = True, unchecked_formal or entry['coarse_summary']['formal_eligible']
                entry['fine_check_status'], entry['fine_flip_reasons'], entry['track'] = (
                    'fine_grid_unavailable', [f'fine_grid_unavailable: {exc}'], 'none')
                continue
            entry['grid_plan']['fine_grid'], entry['grid_plan']['fine_cells'] = list(fine_plan['fine_grid']), fine_plan['fine_cells']
            checks_done += 1
            f_dir = Path(artifact_dir) / f'rank_{entry["rank_3d"]:02d}_{entry["config_id"]}' / 'fine' if artifact_dir is not None else None
            fine_conditions = _run_stage(meta['design'], fine_plan['fine_grid'], meta['use_pwr'], f_dir)
            fine_summary = summarize_stage_conditions(fine_conditions)
            comparison = compare_coarse_fine_metrics(entry['coarse_conditions'], fine_conditions, rel_tol=tol, dp_rel_tol=dp_tol)
            coarse_s = entry['coarse_summary']
            flip_reasons = _check_fine_grid_flips(
                entry['coarse_conditions'], fine_conditions, coarse_s, fine_summary, comparison,
                fine_metric_tol=tol, fine_dp_metric_tol=dp_tol)
            entry.update(fine_conditions=fine_conditions, fine_summary=fine_summary,
                         fine_vs_coarse=comparison, fine_flip_reasons=flip_reasons)
            if flip_reasons:
                entry['fine_check_status'], entry['track'] = 'flipped', 'none'
            elif coarse_s['formal_eligible'] and fine_summary['formal_eligible']:
                entry['fine_check_status'], entry['track'] = 'passed_formal', 'formal'
                recommended_entry, recommendation_track = entry, 'formal'; break
            elif coarse_s['exploration_eligible'] and fine_summary['exploration_eligible']:
                entry['fine_check_status'], entry['track'] = 'passed_exploration', 'exploration'
                best_exploration = best_exploration or entry
                if not any(item['coarse_summary']['formal_eligible'] for item in shortlisted[idx + 1:]):
                    break
            else:
                entry['fine_check_status'], entry['track'] = 'flipped', 'none'

        if recommended_entry is None:
            if unchecked_formal:
                recommendation_track, final_checked = 'not_final_checked', False
            elif best_exploration is not None:
                recommended_entry, recommendation_track = best_exploration, 'exploration'
            elif unchecked_remaining:
                recommendation_track, final_checked = 'not_final_checked', False

    recommended_summary = None
    if recommended_entry is not None:
        fs = recommended_entry['fine_summary']
        recommended_summary = {
            'config_id': recommended_entry['config_id'], 'rank_3d': recommended_entry['rank_3d'],
            'screening_rank': recommended_entry['screening_rank'], 'track': recommendation_track,
            'label_zh': RECOMMENDATION_LABELS_ZH[recommendation_track], 'V_m3': recommended_entry['V_m3'],
            'weight_kg': recommended_entry['weight_kg'], 'design_eligible': fs['design_eligible'],
            'exceptions_used': fs['exceptions_used'], 'low_re_heat_share_max': fs['low_re_heat_share_max'],
            'transfer_flags': fs['transfer_flags'], 'transfer_sources': fs['transfer_sources'],
            'extrapolation_flags': fs['extrapolation_flags'], 'drag_sources': fs['drag_sources'],
            'fine_max_rel_diff': recommended_entry['fine_vs_coarse']['max_rel_diff'],
            'physical_validation': EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED,
        }

    return _build_report('completed', study_drag_sources=study_drag_sources, drag_basis_consistent=drag_basis_consistent,
                         track=recommendation_track, final_checked=final_checked, rec_entry=recommended_entry,
                         rec_summary=recommended_summary, candidates=entries)

def measure_three_grid_levels(
    design: Design, case: DesignCase, grids: Sequence[tuple[int, int, int]], *,
    port_template: str | Mapping[str, Any] = 'full_open', port_wall_refine: bool = False,
    k_s: float = K_STEEL, df_mode: str = 'cfd_smooth', allow_low_re_corners: bool = False,
    max_low_re_heat_share: float = DEFAULT_MAX_LOW_RE_HEAT_SHARE, control: RunControl | None = None,
) -> dict[str, Any]:
    template = normalize_port_template(port_template)
    _validate_df_mode_and_ports(df_mode, template, [case])
    _validate_low_re_corner_policy(allow_low_re_corners, max_low_re_heat_share)
    if len(grids) < 3:
        raise ValueError('measure_three_grid_levels requires at least 3 distinct valid grid levels')
    ordered = sorted((vg for i, g in enumerate(grids) if (vg := _validate_grid_tuple(g, f'grids[{i}]')) is not None),
                     key=lambda g: (math.prod(g), g))
    if len(set(ordered)) < 3 or len({math.prod(g) for g in ordered}) < 3:
        raise ValueError('measure_three_grid_levels requires at least 3 distinct valid grids with distinct cell counts')
    finest_grid = ordered[-1]
    if not all(finest_grid[axis] >= grid[axis] for grid in ordered[:-1] for axis in range(3)):
        raise ValueError(f'finest reference grid {finest_grid} is not a refinement on every axis (Nx, Ny, Nz) of coarser grids {ordered[:-1]}')
    levels = [
        {'grid': list(grid), 'cells': int(math.prod(grid)),
         'result': evaluate_3d_condition(
             design, case, grid=grid, port_template=template, port_wall_refine=port_wall_refine, k_s=k_s,
             df_mode=df_mode, allow_low_re_corners=allow_low_re_corners,
             max_low_re_heat_share=max_low_re_heat_share, control=control)} for grid in ordered]
    finest = levels[-1]['result']
    for item in levels:
        item['vs_finest'] = compare_coarse_fine_metrics([item['result']], [finest])
    return {'config_id': cid(design), 'case': case.case, 'port_template': template,
            'port_wall_refine': bool(port_wall_refine), 'df_mode': df_mode, 'levels': levels}
