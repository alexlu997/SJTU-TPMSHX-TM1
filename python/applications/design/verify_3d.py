"""Verify top-K Quick Design candidates in 3D with coarse ranking and fine-grid checks."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
import math
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from tm1.data_types.compute_config import (
    ComputeConfig,
    ExtrapPolicy,
    FeatureFlags,
    FluidConfig,
    GeometryConfig,
    PartialBCConfig,
    SolverConfig,
)
from tm1.physical_models.grid import (
    SHANGHAI_GRID_3D,
    build_port_wall_grid,
    port_wall_min_counts,
    suggest_grid_3d,
)
from tm1.physical_models.tpms_calc import geometry as tpms_geometry
from tm1.postprocess.api import evaluate
from tm1.postprocess.claims import EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED, claim_fields
from tm1.postprocess.research_admission import (
    DEFAULT_MAX_LOW_RE_HEAT_SHARE,
    evaluate_research_acceptance,
    low_re_corner_settings,
)
from tm1.preprocess.api import prepare_fixed_mass_flow_case
from tm1.run_control.cancellation import CancelledError
from tm1.run_control.diagnostics import ChokedFlowError, WaterStateError
from tm1.run_control.module_ports import RunControl
from tm1.solvers.api import run_case

from .cases import DesignCase, validate_design_cases
from .report import cid
from .sizing import Design, K_STEEL, RHO_S

VERIFICATION_FORMAT = 'quick_design_verify_3d_v1'
DEFAULT_TOP_K = 3
FINE_METRIC_TOL = 0.01
MAX_APPROVED_LOW_RE_HEAT_SHARE = DEFAULT_MAX_LOW_RE_HEAT_SHARE
FIVE_METRICS = ('Q_hot_W', 'dP_hot_Pa', 'dP_cold_Pa', 'T_out_hot_K', 'T_out_cold_K')

METER_SCALE_COARSE_GRID = (32, 16, 16)
METER_SCALE_FINE_GRID = (64, 32, 32)
SHANGHAI_COARSE_GRID = SHANGHAI_GRID_3D
SHANGHAI_FINE_GRID = (156, 26, 18)

COARSE_FULL_OPEN_BUDGET = 8192
FINE_FULL_OPEN_BUDGET = 65536
COARSE_PARTIAL_BUDGET = 12880
FINE_PARTIAL_BUDGET = 73008

PORT_WALL_REFINE_MIN_FIRST_CELL_RATIO = 5e-4
PORT_WALL_REFINE_MAX_STRETCH_RATIO = 500.0

_SHANGHAI_PORT_RATIOS = {
    'in_ctr_frac': 154.0 / 182.0,
    'in_w_frac': 42.0 / 182.0,
    'out_ctr_frac': 28.0 / 182.0,
    'out_w_frac': 42.0 / 182.0,
}

PER_SIDE_ACCURACY_STATEMENT: dict[str, Any] = {
    'air_side': {
        'validation_scope': 'shanghai_straight_air_2026_04_01_16_cases',
        'dp_rmsre_pct': 5.29,
        'dp_within_10pct': '15/16',
        'q_rmsre_pct': 0.90,
        'note_en': (
            'Straight air (April 1, 16 cases): pressure-drop RMSRE 5.29% (15/16 within 10%), '
            'heat-duty RMSRE 0.90%. Applies to straight air on that rig only; never a two-side accuracy.'
        ),
        'note_zh': (
            '直通空气（4月1日16组）：压降 RMSRE 5.29%（15/16在±10%内），'
            '放热量 RMSRE 0.90%（仅针对该台架直通空气，绝不作为双侧精度）。'
        ),
    },
    'water_side': {
        'validation_scope': 'shanghai_straight_water_2026_04_07_and_unit_cell_cfd',
        'q_validation_status': EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED,
        'dp_high_flow_rmsre_pct': 0.99,
        'dp_high_flow_computable': '9/10',
        'dp_high_flow_within_10pct': '9/9',
        'dp_all_positive_rmsre_pct': 15.40,
        'dp_all_positive_cases': '14/16',
        'q_april1_all_rmsre_pct': 16.67,
        'q_april7_high_flow_rmsre_pct': 20.41,
        'nu_gyroid_vs_cfd_rmsre_pct': 10.62,
        'note_en': (
            'Water-side heat duty has no 10% physical validation yet because the present experiments '
            'have hot/cold imbalance (April 1 all 16 cases 16.67%, April 7 high-flow 20.41%; '
            'unit-cell Gyroid water Nu vs CFD 10.62%). Straight water high-flow pressure drop '
            '(April 7 G7-G16: 9/10 computable, 9/9 within 10%) RMSRE is 0.99% (positive 14/16 RMSRE 15.40%).'
        ),
        'note_zh': (
            '水侧换热量因现有实验冷热不闭合（4月1日全组16.67%、4月7日高流量段20.41%，'
            '单胞水 Nu Gyroid 对 CFD 10.62%）尚未建立10%实物验收；'
            '直通水高流量段（4月7日 G7–G16：10组中9组可算，9/9在±10%内）压降 RMSRE 0.99%（全段正压降14/16组15.40%）。'
        ),
    },
    'core_and_transfer_scope': {
        'physical_validation': EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED,
        'note_en': (
            'Predictions cover core static pressure drop only, without external pipe or manifold '
            'distribution losses. Meter-scale cores and unmeasured port layouts have no physical validation.'
        ),
        'note_zh': (
            '模型仅预测芯体静压降，不含外部管路与集流腔分配损失；'
            '非上海尺寸/米级芯体与未实测端口布置均无实物验证对照（physical_validation = not_established）。'
        ),
    },
}

RECOMMENDATION_LABELS_ZH = {
    'formal': '正式推荐',
    'exploration': '探索推荐（含研究例外，未通过严格设计资格）',
    'pending_fine_check': '待核（未做细网终验）',
    'not_final_checked': '未终验（候选在细网翻转或未完成细网终验）',
    'none': '尚无通过终验候选',
}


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


def _validate_low_re_corner_policy(allow_low_re_corners: bool, max_low_re_heat_share: float) -> None:
    """Enforce PR 2a approved low-Re corner threshold (hard 5% cap at recommendation boundary)."""
    low_re_corner_settings(allow_low_re_corners, max_low_re_heat_share)
    if float(max_low_re_heat_share) > MAX_APPROVED_LOW_RE_HEAT_SHARE:
        raise ValueError(
            f'max_low_re_heat_share={max_low_re_heat_share} exceeds the approved 5% '
            f'({MAX_APPROVED_LOW_RE_HEAT_SHARE}) PR 2a recommendation cap'
        )


def _validate_fine_metric_tol(fine_metric_tol: float) -> float:
    """Enforce the 1% final-check gate ceiling (callers may tighten, never loosen)."""
    if (isinstance(fine_metric_tol, bool)
            or not isinstance(fine_metric_tol, (int, float))
            or not math.isfinite(fine_metric_tol)
            or fine_metric_tol <= 0.0
            or float(fine_metric_tol) > FINE_METRIC_TOL):
        raise ValueError(
            f'fine_metric_tol must be in (0, {FINE_METRIC_TOL}]; '
            f'the 1% final-check gate can only be tightened, got {fine_metric_tol!r}'
        )
    return float(fine_metric_tol)


def _validate_unique_case_ids(cases: Sequence[DesignCase]) -> None:
    """Reject duplicate condition IDs so coarse/fine comparison, records, and exports stay unambiguous."""
    seen: set[int] = set()
    duplicates: list[int] = []
    for item in cases:
        if item.case in seen and item.case not in duplicates:
            duplicates.append(item.case)
        seen.add(item.case)
    if duplicates:
        raise ValueError(f'duplicate condition IDs are not supported in 3D verification: {duplicates}')


def _validate_strict_refinement(coarse: tuple[int, int, int], fine: tuple[int, int, int]) -> None:
    """Require strict refinement in every direction (Nx, Ny, Nz)."""
    if not all(f > c for f, c in zip(fine, coarse)):
        raise ValueError(
            f'fine_grid {fine} must strictly refine coarse_grid {coarse} in every direction (Nx, Ny, Nz)'
        )


def _validate_df_mode_and_ports(
    df_mode: str,
    template: Mapping[str, Any],
    cases: Sequence[DesignCase] | None = None,
) -> None:
    if df_mode not in ('cfd_smooth', 'experimental'):
        raise ValueError(f'unsupported df_mode: {df_mode!r}')
    kind = template.get('kind')
    if kind not in ('full_open', 'shanghai_staggered', 'partial_template'):
        raise ValueError(f'unsupported port_template kind: {kind!r}')
    if df_mode == 'experimental' and kind == 'partial_template':
        if cases is None:
            raise ValueError(
                'custom partial_template ports in experimental mode require operating cases '
                'to verify per-side air/water authorization'
            )
        has_side_a = bool(template.get('side_A'))
        has_side_b = bool(template.get('side_B'))
        for item in cases:
            if has_side_a and item.hot_fluid not in ('air', 'water'):
                raise ValueError(
                    f'condition {item.case}: custom partial_template port on side A in experimental mode '
                    f'is supported only for air and water, got {item.hot_fluid!r}'
                )
            if has_side_b and item.cold_fluid not in ('air', 'water'):
                raise ValueError(
                    f'condition {item.case}: custom partial_template port on side B in experimental mode '
                    f'is supported only for air and water, got {item.cold_fluid!r}'
                )


def _validate_grid_tuple(grid: Sequence[int] | None, name: str) -> tuple[int, int, int] | None:
    if grid is None:
        return None
    if isinstance(grid, (str, bytes)) or not isinstance(grid, Sequence) or len(grid) != 3:
        raise ValueError(f'{name} must be a 3-tuple of integers (Nx, Ny, Nz)')
    counts = tuple(_validate_positive_int(int(v) if type(v) is int else v, f'{name}[{i}]', minimum=2)
                   for i, v in enumerate(grid))
    return counts[0], counts[1], counts[2]


def _validate_unit_fraction(value: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    val = float(value)
    lo = 0.0 if allow_zero else 0.0
    if (val < lo) or (not allow_zero and val <= 0.0) or val > 1.0:
        raise ValueError(f'{name} must be in {"[0, 1]" if allow_zero else "(0, 1]"}, got {val}')
    return val


def normalize_port_template(port_template: str | Mapping[str, Any] = 'full_open') -> dict[str, Any]:
    """Validate and normalize a full-open, Shanghai-staggered, or fractional partial-port template."""
    if isinstance(port_template, str):
        kind = port_template.strip().lower()
        if kind not in ('full_open', 'shanghai_staggered'):
            raise ValueError(f'unsupported port_template: {port_template!r}')
        return {'kind': kind}
    if not isinstance(port_template, Mapping):
        raise ValueError('port_template must be a template name or mapping')
    kind = str(port_template.get('kind', 'partial_template')).strip().lower()
    if kind in ('full_open', 'shanghai_staggered'):
        extra = set(port_template) - {'kind'}
        if extra:
            raise ValueError(f'{kind} port_template does not accept extra keys: {sorted(extra)}')
        return {'kind': kind}
    if kind != 'partial_template':
        raise ValueError(f'unsupported port_template kind: {kind!r}')
    normalized: dict[str, Any] = {'kind': 'partial_template'}
    for side in ('side_A', 'side_B'):
        raw = port_template.get(side)
        if raw is None:
            continue
        if not isinstance(raw, Mapping):
            raise ValueError(f'port_template.{side} must be a mapping')
        spec: dict[str, Any] = {}
        if 'dir' in raw and raw['dir'] is not None:
            direction = raw['dir']
            if type(direction) is not int or not 0 <= direction <= 5:
                raise ValueError(f'port_template.{side}.dir must be an integer in 0..5')
            spec['dir'] = direction
        for end in ('in', 'out'):
            ctr_key, w_key = f'{end}_ctr_frac', f'{end}_w_frac'
            if (ctr_key in raw) != (w_key in raw):
                raise ValueError(f'port_template.{side} must provide {ctr_key} and {w_key} together')
            if ctr_key in raw:
                ctr = _validate_unit_fraction(raw[ctr_key], f'port_template.{side}.{ctr_key}', allow_zero=True)
                width = _validate_unit_fraction(raw[w_key], f'port_template.{side}.{w_key}')
                if ctr - 0.5 * width < -1e-12 or ctr + 0.5 * width > 1.0 + 1e-12:
                    raise ValueError(f'port_template.{side} {end} window [{ctr - 0.5 * width}, {ctr + 0.5 * width}] '
                                     'exceeds [0, 1]')
                spec[ctr_key] = ctr
                spec[w_key] = width
            z_ctr_key, z_w_key = f'{end}_z_ctr_frac', f'{end}_z_w_frac'
            if (z_ctr_key in raw) != (z_w_key in raw):
                raise ValueError(f'port_template.{side} must provide {z_ctr_key} and {z_w_key} together')
            if z_ctr_key in raw:
                z_ctr = _validate_unit_fraction(raw[z_ctr_key], f'port_template.{side}.{z_ctr_key}', allow_zero=True)
                z_w = _validate_unit_fraction(raw[z_w_key], f'port_template.{side}.{z_w_key}')
                if z_ctr - 0.5 * z_w < -1e-12 or z_ctr + 0.5 * z_w > 1.0 + 1e-12:
                    raise ValueError(f'port_template.{side} {end} z-window exceeds [0, 1]')
                spec[z_ctr_key] = z_ctr
                spec[z_w_key] = z_w
        normalized[side] = spec
    return normalized


def _cross_spans(direction: int, L_dom: float, H_dom: float, Lz: float) -> tuple[float, float]:
    """Return (cross1_length, cross2_length) for a 3D port direction."""
    axis = direction // 2
    if axis == 0:
        return H_dom, Lz
    if axis == 1:
        return L_dom, Lz
    return L_dom, H_dom


def _build_port_bcs(
    arrangement: str,
    L_dom: float,
    H_dom: float,
    Lz: float,
    template: Mapping[str, Any],
) -> tuple[PartialBCConfig, PartialBCConfig]:
    """Map an arrangement and normalized port template onto physical 3D PartialBCConfig objects."""
    kind = template['kind']
    if arrangement not in ('cross', 'counter'):
        raise ValueError(f'unsupported arrangement for 3D mapping: {arrangement!r}')
    if kind == 'shanghai_staggered' and arrangement != 'cross':
        raise ValueError('shanghai_staggered port template requires cross arrangement')

    def full_bc(direction: int) -> PartialBCConfig:
        c1, c2 = _cross_spans(direction, L_dom, H_dom, Lz)
        return PartialBCConfig(
            dir=direction,
            in_ctr=0.5 * c1, in_w=c1,
            out_ctr=0.5 * c1, out_w=c1,
            in_z_ctr=0.5 * c2, in_z_w=c2,
            out_z_ctr=0.5 * c2, out_z_w=c2,
        )

    bc_a = full_bc(0)
    bc_b = full_bc(3 if arrangement == 'cross' else 1)

    if kind == 'shanghai_staggered':
        r = _SHANGHAI_PORT_RATIOS
        bc_b = PartialBCConfig(
            dir=3,
            in_ctr=r['in_ctr_frac'] * L_dom, in_w=r['in_w_frac'] * L_dom,
            out_ctr=r['out_ctr_frac'] * L_dom, out_w=r['out_w_frac'] * L_dom,
            in_z_ctr=0.5 * Lz, in_z_w=Lz,
            out_z_ctr=0.5 * Lz, out_z_w=Lz,
        )
        return bc_a, bc_b

    if kind == 'partial_template':
        out = []
        for side_key, default_bc in (('side_A', bc_a), ('side_B', bc_b)):
            spec = template.get(side_key)
            if not spec:
                out.append(default_bc)
                continue
            direction = spec.get('dir', default_bc.dir)
            c1, c2 = _cross_spans(direction, L_dom, H_dom, Lz)
            out.append(PartialBCConfig(
                dir=direction,
                in_ctr=spec.get('in_ctr_frac', 0.5) * c1,
                in_w=spec.get('in_w_frac', 1.0) * c1,
                out_ctr=spec.get('out_ctr_frac', 0.5) * c1,
                out_w=spec.get('out_w_frac', 1.0) * c1,
                in_z_ctr=spec.get('in_z_ctr_frac', 0.5) * c2,
                in_z_w=spec.get('in_z_w_frac', 1.0) * c2,
                out_z_ctr=spec.get('out_z_ctr_frac', 0.5) * c2,
                out_z_w=spec.get('out_z_w_frac', 1.0) * c2,
            ))
        return out[0], out[1]
    return bc_a, bc_b


def _ports_for_grid(bc_a: PartialBCConfig, bc_b: PartialBCConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert PartialBCConfig objects into the dict shape consumed by grid helpers."""
    def _one(bc: PartialBCConfig) -> dict[str, Any]:
        row: dict[str, Any] = dict(
            dir=bc.dir, in_ctr=bc.in_ctr, in_w=bc.in_w, out_ctr=bc.out_ctr, out_w=bc.out_w,
        )
        for key in ('in_z_ctr', 'in_z_w', 'out_z_ctr', 'out_z_w'):
            val = getattr(bc, key)
            if val is not None:
                row[key] = val
        return row
    return _one(bc_a), _one(bc_b)


def inspect_port_wall_refine(
    lengths: tuple[float, float, float],
    counts: tuple[int, int, int],
    ports: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Check 3D port_wall_refine first-cell ratio and cell stretch ratio on each axis."""
    min_counts = port_wall_min_counts(lengths, ports)
    probe_counts = tuple(max(c, m) for c, m in zip(counts, min_counts))
    widths = build_port_wall_grid(lengths, probe_counts, ports)
    axes: dict[str, dict[str, float]] = {}
    warnings_list: list[str] = []
    for axis, length, arr in zip('xyz', lengths, widths):
        min_cell = float(arr.min())
        max_cell = float(arr.max())
        first_ratio = min_cell / length
        stretch = max_cell / min_cell
        axes[axis] = {
            'length_m': float(length),
            'min_cell_m': min_cell,
            'max_cell_m': max_cell,
            'first_cell_ratio': first_ratio,
            'stretch_ratio': stretch,
        }
        if first_ratio < PORT_WALL_REFINE_MIN_FIRST_CELL_RATIO or stretch > PORT_WALL_REFINE_MAX_STRETCH_RATIO:
            warnings_list.append(
                f'{axis}-axis port_wall_refine has first_cell/L={first_ratio:.3e} '
                f'(stretch {stretch:.1f}x) from fixed 3D wall layer width'
            )
    return {
        'probe_counts': list(probe_counts),
        'min_required_counts': list(min_counts),
        'axes': axes,
        'stretch_warning': bool(warnings_list),
        'warnings': warnings_list,
    }


def _refine_grid_counts(
    coarse: tuple[int, int, int],
    lengths: tuple[float, float, float],
    D_h: float,
    ports: Sequence[Mapping[str, Any]],
    *,
    port_wall_refine: bool,
    fine_budget: int,
) -> tuple[int, int, int]:
    """Select a fine grid strictly finer than coarse in every direction within the cell budget."""
    min_fine = tuple(c + 1 for c in coarse)
    if port_wall_refine:
        mins = port_wall_min_counts(lengths, ports)
        min_fine = tuple(max(f, m) for f, m in zip(min_fine, mins))
    min_fine_cells = int(math.prod(min_fine))
    if fine_budget < min_fine_cells:
        raise ValueError(
            f'fine_max_cells={fine_budget} is too small to strictly refine coarse grid {coarse} '
            f'in every direction (minimum required: {min_fine_cells} cells for {min_fine})'
        )
    suggested = suggest_grid_3d(
        *lengths, D_h, max_cells=fine_budget, port_wall_refine=port_wall_refine, ports=ports,
    )
    if (math.prod(suggested) <= fine_budget
            and math.prod(suggested) >= 2 * math.prod(coarse)
            and all(f > c for f, c in zip(suggested, coarse))):
        return suggested
    # Scale up proportionally while preserving strict refinement in every axis and fine_budget.
    scale = (fine_budget / max(math.prod(coarse), 1)) ** (1.0 / 3.0)
    scale = min(scale, 2.0)
    fine = tuple(max(mf, int(round(c * scale))) for c, mf in zip(coarse, min_fine))
    while math.prod(fine) > fine_budget:
        reducible = [i for i in range(3) if fine[i] > min_fine[i]]
        if not reducible:
            break
        axis = max(reducible, key=lambda i: fine[i] - min_fine[i])
        lst = list(fine)
        lst[axis] -= 1
        fine = (lst[0], lst[1], lst[2])
    if math.prod(fine) > fine_budget:
        raise ValueError(
            f'fine_max_cells={fine_budget} cannot fit a strictly refined grid for {coarse} '
            f'(smallest valid fine grid: {fine} with {math.prod(fine)} cells)'
        )
    _validate_strict_refinement(coarse, fine)
    return fine[0], fine[1], fine[2]


def select_verification_grids(
    L_dom: float,
    H_dom: float,
    Lz: float,
    D_h: float,
    ports: Sequence[Mapping[str, Any]],
    *,
    port_template_kind: str = 'full_open',
    port_wall_refine: bool | str = 'auto',
    coarse_grid: Sequence[int] | None = None,
    fine_grid: Sequence[int] | None = None,
    coarse_max_cells: int | None = None,
    fine_max_cells: int | None = None,
    require_fine: bool = True,
) -> dict[str, Any]:
    """Select coarse (and optionally fine) 3D verification grids and inspect port_wall_refine ratios."""
    if port_wall_refine not in ('auto', True, False):
        raise ValueError("port_wall_refine must be 'auto', True, or False")
    lengths = (float(L_dom), float(H_dom), float(Lz))
    explicit_coarse = _validate_grid_tuple(coarse_grid, 'coarse_grid')
    explicit_fine = _validate_grid_tuple(fine_grid, 'fine_grid')
    if coarse_max_cells is not None:
        _validate_positive_int(coarse_max_cells, 'coarse_max_cells', minimum=24)
    if fine_max_cells is not None:
        _validate_positive_int(fine_max_cells, 'fine_max_cells', minimum=24)

    is_shanghai_domain = (
        port_template_kind == 'shanghai_staggered'
        and max(lengths) <= 0.45 + 1e-9
    )
    is_meter_full_open = (
        port_template_kind == 'full_open'
        and math.isclose(L_dom, 1.0, rel_tol=1e-6)
        and math.isclose(H_dom, 0.5, rel_tol=1e-6)
        and math.isclose(Lz, 0.5, rel_tol=1e-6)
    )

    pwr_check: dict[str, Any] | None = None
    if port_wall_refine == 'auto':
        if port_template_kind == 'full_open':
            use_pwr = False
        else:
            probe_base = SHANGHAI_COARSE_GRID if is_shanghai_domain else (56, 14, 10)
            try:
                pwr_check = inspect_port_wall_refine(lengths, probe_base, ports)
                use_pwr = not pwr_check['stretch_warning']
            except ValueError as exc:
                pwr_check = {'stretch_warning': True, 'warnings': [str(exc)]}
                use_pwr = False
    else:
        use_pwr = bool(port_wall_refine)

    if explicit_coarse is not None:
        coarse = explicit_coarse
        if coarse_max_cells is not None and math.prod(coarse) > coarse_max_cells:
            raise ValueError(
                f'coarse_grid {coarse} ({math.prod(coarse)} cells) exceeds coarse_max_cells={coarse_max_cells}'
            )
        if use_pwr:
            mins = port_wall_min_counts(lengths, ports)
            if any(c < m for c, m in zip(coarse, mins)):
                raise ValueError(
                    f'coarse_grid {coarse} is below port_wall_refine minimum counts {mins}'
                )
        tier = 'explicit'
    elif is_shanghai_domain and use_pwr and coarse_max_cells is None:
        coarse = SHANGHAI_COARSE_GRID
        tier = 'shanghai_staggered_verified'
    elif is_meter_full_open and not use_pwr and coarse_max_cells is None:
        coarse = METER_SCALE_COARSE_GRID
        tier = 'meter_full_open_verified'
    else:
        default_budget = COARSE_FULL_OPEN_BUDGET if port_template_kind == 'full_open' else COARSE_PARTIAL_BUDGET
        budget = default_budget if coarse_max_cells is None else coarse_max_cells
        if use_pwr:
            mins = port_wall_min_counts(lengths, ports)
            min_cells = int(math.prod(mins))
            if budget < min_cells:
                raise ValueError(
                    f'coarse_max_cells={budget} is below the port_wall_refine minimum grid '
                    f'({min_cells} cells for {mins})'
                )
        coarse = suggest_grid_3d(
            *lengths, D_h, max_cells=budget, port_wall_refine=use_pwr, ports=ports,
        )
        if math.prod(coarse) > budget:
            raise ValueError(
                f'coarse_max_cells={budget} is below the minimum valid 3D grid '
                f'({math.prod(coarse)} cells for {coarse})'
            )
        tier = 'suggested_full_open' if port_template_kind == 'full_open' else 'suggested_partial'

    fine: tuple[int, int, int] | None = None
    if require_fine:
        if explicit_fine is not None:
            fine = explicit_fine
            _validate_strict_refinement(coarse, fine)
            if fine_max_cells is not None and math.prod(fine) > fine_max_cells:
                raise ValueError(
                    f'fine_grid {fine} ({math.prod(fine)} cells) exceeds fine_max_cells={fine_max_cells}'
                )
            if use_pwr:
                mins = port_wall_min_counts(lengths, ports)
                if any(f < m for f, m in zip(fine, mins)):
                    raise ValueError(
                        f'fine_grid {fine} is below port_wall_refine minimum counts {mins}'
                    )
        elif is_shanghai_domain and use_pwr and coarse == SHANGHAI_COARSE_GRID and fine_max_cells is None:
            fine = SHANGHAI_FINE_GRID
        elif is_meter_full_open and not use_pwr and coarse == METER_SCALE_COARSE_GRID and fine_max_cells is None:
            fine = METER_SCALE_FINE_GRID
        else:
            default_fine = FINE_FULL_OPEN_BUDGET if port_template_kind == 'full_open' else FINE_PARTIAL_BUDGET
            fine_budget = default_fine if fine_max_cells is None else fine_max_cells
            fine = _refine_grid_counts(
                coarse, lengths, D_h, ports, port_wall_refine=use_pwr, fine_budget=fine_budget,
            )
        _validate_strict_refinement(coarse, fine)

    if use_pwr:
        pwr_check = inspect_port_wall_refine(lengths, coarse, ports)

    return {
        'tier': tier,
        'coarse_grid': coarse,
        'fine_grid': fine,
        'coarse_cells': int(math.prod(coarse)),
        'fine_cells': int(math.prod(fine)) if fine is not None else None,
        'port_wall_refine': use_pwr,
        'port_wall_refine_check': pwr_check,
    }


def select_top_k_candidates(designs: Sequence[Design], top_k: int = DEFAULT_TOP_K) -> list[Design]:
    """Select up to top_k feasible Quick Design candidates deterministically by volume, weight, and name."""
    k = _validate_positive_int(top_k, 'top_k', minimum=1)
    feasible = [item for item in designs if getattr(item, 'feasible', False)]
    feasible.sort(key=lambda d: (
        d.V, d.weight, cid(d), d.topo, d.l, d.t, d.arrangement, d.s, d.Lx, getattr(d, 'height', 0.0),
    ))
    return feasible[:k]


def build_3d_config(
    design: Design,
    case: DesignCase,
    *,
    grid: tuple[int, int, int],
    port_template: str | Mapping[str, Any] = 'full_open',
    port_wall_refine: bool = False,
    k_s: float = K_STEEL,
    df_mode: str = 'cfd_smooth',
) -> ComputeConfig:
    """Build a 3D ComputeConfig for one (Design, DesignCase) pair with hot->A and cold->B."""
    template = normalize_port_template(port_template)
    _validate_df_mode_and_ports(df_mode, template, [case])
    if not (math.isfinite(case.T_in_h) and math.isfinite(case.T_in_c) and case.T_in_h > case.T_in_c):
        raise ValueError(
            f'condition {case.case}: hot inlet temperature ({case.T_in_h} K) must exceed '
            f'cold inlet temperature ({case.T_in_c} K)'
        )
    if not (math.isfinite(case.mdot_h) and case.mdot_h > 0 and math.isfinite(case.mdot_c) and case.mdot_c > 0):
        raise ValueError(f'condition {case.case}: prescribed mass flows must be finite and positive')

    L_dom = float(design.Lx)
    H_dom = float(design.s)
    Lz = float(design.height if getattr(design, 'height', 0.0) > 0.0 else design.s)
    bc_a, bc_b = _build_port_bcs(design.arrangement, L_dom, H_dom, Lz, template)
    nx, ny, nz = _validate_grid_tuple(grid, 'grid') or (32, 16, 16)

    return ComputeConfig(
        fluid_A=FluidConfig(type=case.hot_fluid, u_mps=1.0, T_in_K=float(case.T_in_h), P_in_Pa=float(case.P_in_h)),
        fluid_B=FluidConfig(type=case.cold_fluid, u_mps=1.0, T_in_K=float(case.T_in_c), P_in_Pa=float(case.P_in_c)),
        geometry=GeometryConfig(
            tpms=design.topo,
            L_cell_mm=float(design.l),
            t_wall_mm=float(design.t),
            k_s_W_mK=float(k_s),
            L_dom_m=L_dom,
            H_dom_m=H_dom,
            Lz_m=Lz,
            delta_levelset=0.0,
        ),
        solver=SolverConfig(Nx=nx, Ny=ny, Nz=nz),
        bc_A=bc_a,
        bc_B=bc_b,
        extrap=ExtrapPolicy(allow=True),
        flags=FeatureFlags(port_wall_refine=bool(port_wall_refine), variable_rho_cp=True),
        envelope_mode='raise',
        df_mode=df_mode,
    )


def _extract_optional_metric(metrics: Mapping[str, Any], name: str) -> tuple[float | None, str | None]:
    item = metrics.get(name)
    if item is None:
        return None, 'missing'
    if item.status != 'available' or item.value is None or not math.isfinite(item.value):
        return None, f'{item.status}: {item.reason}'
    return float(item.value), None


def _drag_source_entry(side: str, df_app_side: Any, df_meta_side: Any, df_mode: str | None) -> dict[str, Any]:
    """Merge base df_metadata with real per-side df_application, giving real corrections priority."""
    merged: dict[str, Any] = {}
    if df_mode:
        merged['mode'] = str(df_mode)
    # R2-02: Base df_metadata fills generic fields first; real per-side df_application (such as
    # plain co2 CO2-user-fixed factors) overrides generic smooth labels and 1.0/1.0 multipliers.
    for src in (df_meta_side, df_app_side):
        if not isinstance(src, Mapping):
            continue
        for key in ('mode', 'campaign', 'scope', 'application_scope', 'transfer_policy',
                    'geometry_application', 'scale_K', 'scale_F', 'extrapolated'):
            if key in src and src[key] is not None:
                merged[key] = src[key]
    return merged


def _known_side_source_key(entry: Any) -> tuple[str | None, str | None, str | None] | None:
    """Return canonical (mode, campaign, scope) key only when campaign or scope is known."""
    if not isinstance(entry, Mapping):
        return None
    if entry.get('campaign') is None and entry.get('scope') is None:
        return None
    return (
        str(entry['mode']) if entry.get('mode') is not None else None,
        str(entry['campaign']) if entry.get('campaign') is not None else None,
        str(entry['scope']) if entry.get('scope') is not None else None,
    )


def _format_side_source_key(side: str, key: tuple[str | None, str | None, str | None]) -> str:
    mode, campaign, scope = key
    return f'{side}={campaign or mode or "unknown"}/{scope or "unknown"}'


def _collect_per_side_drag_sources(
    conditions: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], bool, list[str]]:
    """Collect known per-side drag sources and verify single-basis consistency per side.

    Shared by candidate-stage and study-level checks (R3-02): a mismatch is reported
    only when the same side (A or B) has two known and different sources; an unknown
    side (for example after a solve failure) is never treated as a second source.
    """
    known_by_side: dict[str, dict[tuple[str | None, str | None, str | None], dict[str, Any]]] = {
        'A': {}, 'B': {},
    }
    fallback_by_side: dict[str, dict[str, Any]] = {}
    observed_pairs: list[tuple[tuple[tuple[str | None, str | None, str | None] | None, tuple[str | None, str | None, str | None] | None], dict[str, Any]]] = []
    seen_pairs: set[tuple[tuple[str | None, str | None, str | None] | None, tuple[str | None, str | None, str | None] | None]] = set()

    for row in conditions:
        ds = (row.get('eligibility') or {}).get('drag_sources') or {}
        if not isinstance(ds, Mapping):
            continue
        pair_keys: list[tuple[str | None, str | None, str | None] | None] = []
        for side in ('A', 'B'):
            entry = ds.get(side)
            if isinstance(entry, Mapping) and entry and side not in fallback_by_side:
                fallback_by_side[side] = dict(entry)
            key = _known_side_source_key(entry)
            pair_keys.append(key)
            if key is not None and key not in known_by_side[side]:
                known_by_side[side][key] = dict(entry)
        pair = (pair_keys[0], pair_keys[1])
        if (pair[0] is not None or pair[1] is not None) and pair not in seen_pairs:
            seen_pairs.add(pair)
            observed_pairs.append((pair, {'A': ds.get('A'), 'B': ds.get('B')}))

    consistent = len(known_by_side['A']) <= 1 and len(known_by_side['B']) <= 1
    merged_sources: dict[str, Any] = {}
    for side in ('A', 'B'):
        if known_by_side[side]:
            merged_sources[side] = next(iter(known_by_side[side].values()))
        elif side in fallback_by_side:
            merged_sources[side] = fallback_by_side[side]

    records: list[dict[str, Any]] = []
    signatures: list[str] = []
    if consistent:
        key_a = next(iter(known_by_side['A']), None)
        key_b = next(iter(known_by_side['B']), None)
        if key_a is not None or key_b is not None:
            sig_parts = []
            if key_a is not None:
                sig_parts.append(_format_side_source_key('A', key_a))
            if key_b is not None:
                sig_parts.append(_format_side_source_key('B', key_b))
            sig_str = ', '.join(sig_parts)
            signatures.append(sig_str)
            records.append({
                'signature': sig_str,
                'A': merged_sources.get('A'),
                'B': merged_sources.get('B'),
            })
    else:
        for (key_a, key_b), pair_ds in observed_pairs:
            sig_parts = []
            if key_a is not None:
                sig_parts.append(_format_side_source_key('A', key_a))
            if key_b is not None:
                sig_parts.append(_format_side_source_key('B', key_b))
            sig_str = ', '.join(sig_parts)
            signatures.append(sig_str)
            records.append({
                'signature': sig_str,
                'A': pair_ds.get('A'),
                'B': pair_ds.get('B'),
            })
    return merged_sources, records, consistent, signatures


def _evaluate_constraints(case: DesignCase, metrics_map: Mapping[str, float], converged: bool) -> dict[str, Any]:
    """Re-evaluate all original Quick Design constraints on 3D metrics."""
    violations: list[str] = []
    if not converged:
        violations.append('not_converged')

    q_hot = metrics_map['Q_hot_W']
    q_cold_uptake = metrics_map['Q_cold_uptake_W']
    t_out_hot = metrics_map['T_out_hot_K']
    dp_hot_frac = metrics_map['dP_hot_frac']
    dp_cold_frac = metrics_map['dP_cold_frac']

    if case.dT is not None:
        t_target = float(case.T_in_h - case.dT)
        thermal_margin_K = t_target - t_out_hot
        thermal_margin_norm = thermal_margin_K / max(abs(case.dT), 1e-12)
        thermal_passed = t_out_hot <= t_target
        if not thermal_passed:
            violations.append(f'T_out_hot={t_out_hot:.3f}K > target={t_target:.3f}K')
        thermal_info: dict[str, Any] = {
            'kind': 'outlet_temperature',
            'target_K': t_target,
            'actual_K': t_out_hot,
            'margin_K': thermal_margin_K,
            'margin_norm': thermal_margin_norm,
            'passed': thermal_passed,
        }
    else:
        assert case.Q is not None
        q_target = float(case.Q)
        thermal_margin_W = q_hot - q_target
        thermal_margin_norm = thermal_margin_W / max(abs(q_target), 1e-12)
        thermal_passed = q_hot >= q_target
        if not thermal_passed:
            violations.append(f'Q_hot={q_hot:.2f}W < target={q_target:.2f}W')
        thermal_info = {
            'kind': 'duty',
            'target_W': q_target,
            'actual_hot_W': q_hot,
            'actual_cold_uptake_W': q_cold_uptake,
            'margin_W': thermal_margin_W,
            'margin_norm': thermal_margin_norm,
            'passed': thermal_passed,
        }

    dp_hot_margin = (case.dPlim_h - dp_hot_frac) / max(case.dPlim_h, 1e-12)
    dp_hot_passed = dp_hot_frac <= case.dPlim_h
    if not dp_hot_passed:
        violations.append(f'dP_hot_frac={dp_hot_frac:.5f} > limit={case.dPlim_h:.5f}')

    dp_cold_margin = (case.dPlim_c - dp_cold_frac) / max(case.dPlim_c, 1e-12)
    dp_cold_passed = dp_cold_frac <= case.dPlim_c
    if not dp_cold_passed:
        violations.append(f'dP_cold_frac={dp_cold_frac:.5f} > limit={case.dPlim_c:.5f}')

    margins = [thermal_info['margin_norm'], dp_hot_margin, dp_cold_margin]
    return {
        'passed': bool(converged and thermal_passed and dp_hot_passed and dp_cold_passed),
        'converged': bool(converged),
        'thermal': thermal_info,
        'dP_hot': {
            'limit_frac': float(case.dPlim_h),
            'actual_frac': dp_hot_frac,
            'margin_norm': dp_hot_margin,
            'passed': dp_hot_passed,
        },
        'dP_cold': {
            'limit_frac': float(case.dPlim_c),
            'actual_frac': dp_cold_frac,
            'margin_norm': dp_cold_margin,
            'passed': dp_cold_passed,
        },
        'worst_margin_norm': float(min(margins)),
        'violations': violations,
    }


def _evaluate_partial_constraints(
    case: DesignCase,
    extracted: Mapping[str, float | None],
    converged: bool,
    missing_metrics: Mapping[str, str],
) -> dict[str, Any]:
    """Evaluate every original constraint whose inputs are available; row remains failed."""
    violations: list[str] = []
    margins: list[float] = []
    if not converged:
        violations.append('not_converged')

    thermal_info: dict[str, Any] | None = None
    if case.dT is not None:
        t_out_hot = extracted.get('T_out_hot_K')
        if t_out_hot is not None:
            t_target = float(case.T_in_h - case.dT)
            thermal_margin_K = t_target - t_out_hot
            thermal_margin_norm = thermal_margin_K / max(abs(case.dT), 1e-12)
            thermal_passed = t_out_hot <= t_target
            if not thermal_passed:
                violations.append(f'T_out_hot={t_out_hot:.3f}K > target={t_target:.3f}K')
            margins.append(thermal_margin_norm)
            thermal_info = {
                'kind': 'outlet_temperature',
                'target_K': t_target,
                'actual_K': t_out_hot,
                'margin_K': thermal_margin_K,
                'margin_norm': thermal_margin_norm,
                'passed': thermal_passed,
            }
    else:
        assert case.Q is not None
        q_hot = extracted.get('Q_hot_W')
        if q_hot is not None:
            q_target = float(case.Q)
            thermal_margin_W = q_hot - q_target
            thermal_margin_norm = thermal_margin_W / max(abs(q_target), 1e-12)
            thermal_passed = q_hot >= q_target
            if not thermal_passed:
                violations.append(f'Q_hot={q_hot:.2f}W < target={q_target:.2f}W')
            margins.append(thermal_margin_norm)
            thermal_info = {
                'kind': 'duty',
                'target_W': q_target,
                'actual_hot_W': q_hot,
                'actual_cold_uptake_W': extracted.get('Q_cold_uptake_W'),
                'margin_W': thermal_margin_W,
                'margin_norm': thermal_margin_norm,
                'passed': thermal_passed,
            }

    dp_hot_info: dict[str, Any] | None = None
    dp_hot_frac = extracted.get('dP_hot_frac')
    if dp_hot_frac is not None:
        dp_hot_margin = (case.dPlim_h - dp_hot_frac) / max(case.dPlim_h, 1e-12)
        dp_hot_passed = dp_hot_frac <= case.dPlim_h
        if not dp_hot_passed:
            violations.append(f'dP_hot_frac={dp_hot_frac:.5f} > limit={case.dPlim_h:.5f}')
        margins.append(dp_hot_margin)
        dp_hot_info = {
            'limit_frac': float(case.dPlim_h),
            'actual_frac': dp_hot_frac,
            'margin_norm': dp_hot_margin,
            'passed': dp_hot_passed,
        }

    dp_cold_info: dict[str, Any] | None = None
    dp_cold_frac = extracted.get('dP_cold_frac')
    if dp_cold_frac is not None:
        dp_cold_margin = (case.dPlim_c - dp_cold_frac) / max(case.dPlim_c, 1e-12)
        dp_cold_passed = dp_cold_frac <= case.dPlim_c
        if not dp_cold_passed:
            violations.append(f'dP_cold_frac={dp_cold_frac:.5f} > limit={case.dPlim_c:.5f}')
        margins.append(dp_cold_margin)
        dp_cold_info = {
            'limit_frac': float(case.dPlim_c),
            'actual_frac': dp_cold_frac,
            'margin_norm': dp_cold_margin,
            'passed': dp_cold_passed,
        }

    for metric_name, detail in missing_metrics.items():
        violations.append(f'missing_metric:{metric_name} ({detail})')

    return {
        'passed': False,
        'converged': bool(converged),
        'thermal': thermal_info,
        'dP_hot': dp_hot_info,
        'dP_cold': dp_cold_info,
        'worst_margin_norm': float(min(margins)) if margins else None,
        'violations': violations,
    }


_KNOWN_TRANSFER_FLAG_TEXTS = {
    'size transfer': 'size_transfer',
    'unknown port transfer': 'port_transfer',
    'geometry transfer of drag calibration (water, single geometry source)': 'geometry_extrapolation',
}


def detect_transfer_and_extrapolation_flags(
    field_metadata: Mapping[str, Any],
    qualification: Mapping[str, Any],
    claims: Mapping[str, Any],
    acceptance: Mapping[str, Any],
) -> dict[str, Any]:
    """Detect transfer, extrapolation, and research-exception flags with item-by-item matching."""
    transfer_flags: list[str] = []
    transfer_sources: list[dict[str, Any]] = []
    extrapolation_flags: list[str] = []
    df_extrapolation_flags: list[str] = []
    exceptions_used: list[str] = []

    params = field_metadata.get('parameters') or {}
    df_app = params.get('df_application') if isinstance(params, Mapping) else {}
    flow_inputs = params.get('flow_inputs') if isinstance(params, Mapping) else {}
    df_meta = field_metadata.get('df_metadata') if isinstance(field_metadata, Mapping) else {}
    if not isinstance(df_app, Mapping):
        df_app = {}
    if not isinstance(flow_inputs, Mapping):
        flow_inputs = {}
    if not isinstance(df_meta, Mapping):
        df_meta = {}
    meta_mode = df_meta.get('mode') or (params.get('df_mode') if isinstance(params, Mapping) else None)

    drag_sources: dict[str, Any] = {}
    for side in ('A', 'B'):
        merged_side = _drag_source_entry(side, df_app.get(side), df_meta.get(side), meta_mode)
        if merged_side:
            drag_sources[side] = merged_side
        fi_side = flow_inputs.get(side)
        fi_meta = fi_side.get('metadata') if isinstance(fi_side, Mapping) else None
        for src in (df_app.get(side), df_meta.get(side), fi_meta):
            if not isinstance(src, Mapping):
                continue
            policy = src.get('transfer_policy')
            if policy:
                flag = f'{side}:transfer_policy={policy}'
                if flag not in transfer_flags:
                    transfer_flags.append(flag)
                    transfer_sources.append({
                        'side': side,
                        'transfer_policy': policy,
                        'campaign': src.get('campaign'),
                        'scope': src.get('scope'),
                    })
            for flag_key in ('size_transfer', 'port_transfer', 'geometry_extrapolation'):
                if src.get(flag_key):
                    flag = f'{side}:{flag_key}'
                    if flag not in transfer_flags:
                        transfer_flags.append(flag)
                        transfer_sources.append({
                            'side': side,
                            'flag': flag_key,
                            'campaign': src.get('campaign'),
                            'scope': src.get('scope'),
                        })
            raw_flags = src.get('transfer_flags')
            flag_items = (
                list(raw_flags) if isinstance(raw_flags, (list, tuple))
                else [raw_flags] if isinstance(raw_flags, str)
                else []
            )
            for item in flag_items:
                label = str(item).strip()
                if not label:
                    continue
                mapped = _KNOWN_TRANSFER_FLAG_TEXTS.get(label)
                flag = f'{side}:{mapped}' if mapped is not None else f'{side}:transfer_flag={label}'
                if flag not in transfer_flags:
                    transfer_flags.append(flag)
                    transfer_sources.append({
                        'side': side,
                        'flag': mapped or label,
                        'campaign': src.get('campaign'),
                        'scope': src.get('scope'),
                    })
            if src.get('extrapolated') is True:
                flag = f'{side}:df_velocity_extrapolated'
                if flag not in df_extrapolation_flags:
                    df_extrapolation_flags.append(flag)
                    extrapolation_flags.append(flag)

    if df_meta.get('transfer_policy'):
        policy = df_meta['transfer_policy']
        flag = f'df_metadata:transfer_policy={policy}'
        if flag not in transfer_flags:
            transfer_flags.append(flag)
    raw_top_flags = df_meta.get('transfer_flags')
    top_items = (
        list(raw_top_flags) if isinstance(raw_top_flags, (list, tuple))
        else [raw_top_flags] if isinstance(raw_top_flags, str)
        else []
    )
    for item in top_items:
        label = str(item).strip()
        if label:
            flag = f'df_metadata:transfer_flag={label}'
            if flag not in transfer_flags:
                transfer_flags.append(flag)

    for section in ('design', 'optimization'):
        sec_map = qualification.get(section)
        if not isinstance(sec_map, Mapping):
            continue
        for raw_flag in sec_map.get('transfer_flags') or ():
            flag = str(raw_flag)
            if flag not in transfer_flags:
                transfer_flags.append(flag)
        for raw_flag in sec_map.get('speed_extrapolation_flags') or ():
            flag = str(raw_flag)
            if flag not in df_extrapolation_flags:
                df_extrapolation_flags.append(flag)
            if flag not in extrapolation_flags:
                extrapolation_flags.append(flag)

    extrapolated_range_rows: list[Mapping[str, Any]] = []
    for row in claims.get('ranges', ()):
        if not isinstance(row, Mapping):
            continue
        status = row.get('status')
        if row.get('extrapolated') is True or (status is not None and status != 'within_original'):
            extrapolated_range_rows.append(row)
            src_str = '/'.join(str(part) for part in (row.get('source') or ()))
            extrapolation_flags.append(f"{row.get('group')}:{row.get('side')}:{src_str}:{status}")

    corner = acceptance.get('low_re_corners')
    low_re_heat_share: dict[str, float | None] = {'A': None, 'B': None}
    corner_approved = False
    matched_corner_keys: set[tuple[str, str, tuple[str, ...], str]] = set()
    cap_violations: list[str] = []

    if isinstance(corner, Mapping):
        sides = corner.get('sides') or {}
        for side in ('A', 'B'):
            if isinstance(sides, Mapping) and side in sides and isinstance(sides[side], Mapping) and 'heat_share' in sides[side]:
                val = float(sides[side]['heat_share'])
                low_re_heat_share[side] = val
                if not math.isfinite(val) or val > MAX_APPROVED_LOW_RE_HEAT_SHARE:
                    cap_violations.append(
                        f'{side}:low_re_heat_share_exceeds_5pct_cap({val:.5f}>{MAX_APPROVED_LOW_RE_HEAT_SHARE:.2f})'
                    )
        raw_limit = corner.get('max_heat_share')
        limit_ok = (
            not isinstance(raw_limit, bool)
            and isinstance(raw_limit, (int, float))
            and math.isfinite(raw_limit)
            and 0.0 <= float(raw_limit) <= MAX_APPROVED_LOW_RE_HEAT_SHARE
        )
        if not limit_ok:
            cap_violations.append(f'low_re_corner_limit_exceeds_5pct_cap({raw_limit!r})')
        outside_checks = corner.get('outside_checks') or ()
        if (corner.get('passed') is True
                and limit_ok
                and not cap_violations
                and all(low_re_heat_share[s] is not None for s in ('A', 'B'))
                and bool(outside_checks)):
            all_low_re_checks = True
            for chk in outside_checks:
                if not isinstance(chk, Mapping):
                    all_low_re_checks = False
                    break
                src = tuple(str(p) for p in (chk.get('source') or ()))
                if not (chk.get('group') == 'final'
                        and chk.get('status') == 'outside_limit'
                        and chk.get('quantity') == 'Re'
                        and len(src) == 3
                        and src[0] in ('nu', 'nu_raw')
                        and chk.get('side') in ('A', 'B')):
                    all_low_re_checks = False
                    break
                matched_corner_keys.add((str(chk['group']), str(chk['side']), src, str(chk['status'])))
            corner_approved = all_low_re_checks and bool(matched_corner_keys)

    design_qual = qualification.get('design') or {}
    opt_qual = qualification.get('optimization') or {}
    model_scope_qual = qualification.get('model_scope') or {}

    design_eligible = design_qual.get('eligible') is True
    design_status = design_qual.get('status')
    design_reasons = [str(r) for r in (design_qual.get('reasons') or ())]
    design_reqs = design_qual.get('requirements') if isinstance(design_qual.get('requirements'), Mapping) else {}
    strict_opt_passed = opt_qual.get('passed') is True
    opt_status = opt_qual.get('status')
    opt_reasons = [str(r) for r in (opt_qual.get('reasons') or ())]
    opt_deferred = [str(r) for r in (opt_qual.get('deferred') or ())]
    model_scope_ok = (not model_scope_qual) or (model_scope_qual.get('passed') is True)
    research_admitted = acceptance.get('passed') is True

    formal_eligible = (
        design_eligible
        and (design_status is None or design_status == 'eligible')
        and all(v is True for v in design_reqs.values())
        and strict_opt_passed
        and not opt_deferred
        and model_scope_ok
        and not transfer_flags
        and not extrapolation_flags
        and claims.get('extrapolated') is not True
    )

    # Approved exceptions (PR 3 + PR 2a + PR 1):
    # - 2a-A: low_re_corners <= 5%
    # - 1a: size_transfer, port_transfer (air/water HX-effective)
    # - 1b (water only): water geometry_extrapolation (water-geometry-transfer)
    # - 1c-A: df_speed_admission inside application_u_mps
    transfer_adm = acceptance.get('calibration_transfer')
    approved_transfer_flags: set[str] = set()
    transfer_exceptions: list[str] = []
    if isinstance(transfer_adm, Mapping) and transfer_adm.get('passed') is True:
        for item in transfer_adm.get('admitted_flags') or ():
            approved_transfer_flags.add(str(item))
        for item in transfer_adm.get('exceptions') or ():
            text = str(item)
            if text in ('size_transfer', 'unknown_port_transfer', 'water_geometry_transfer'):
                transfer_exceptions.append(text)

    speed_adm = acceptance.get('df_speed_admission')
    approved_speed_flags: set[str] = set()
    matched_speed_keys: set[tuple[str, str, tuple[str, ...], str]] = set()
    speed_approved = False
    if isinstance(speed_adm, Mapping) and speed_adm.get('passed') is True:
        for item in speed_adm.get('admitted_flags') or ():
            approved_speed_flags.add(str(item))
        for chk in speed_adm.get('admitted_checks') or ():
            if not isinstance(chk, Mapping):
                continue
            src = tuple(str(p) for p in (chk.get('source') or ()))
            if (chk.get('group') == 'inlet'
                    and chk.get('quantity') == 'inlet u'
                    and len(src) == 3
                    and src[0] == 'df-experimental'
                    and chk.get('side') in ('A', 'B')):
                matched_speed_keys.add((str(chk['group']), str(chk['side']), src, str(chk['status'])))
        # Also match within_margin df-experimental inlet rows when the side's df_velocity_extrapolated flag was admitted.
        for side_key, side_info in (speed_adm.get('sides') or {}).items():
            if not isinstance(side_info, Mapping):
                continue
            fluid = side_info.get('fluid')
            topo = side_info.get('topology')
            status = side_info.get('status')
            if side_key in ('A', 'B') and fluid and topo and status in ('outside_limit', 'within_margin'):
                matched_speed_keys.add(('inlet', str(side_key), ('df-experimental', str(fluid), str(topo)), str(status)))
        speed_approved = bool(approved_speed_flags or matched_speed_keys)

    # Every non-formal reject, deferred item, transfer flag, and extrapolation flag
    # must match an enabled and passed user-approved exception (1a, water 1b, 1c-A, 2a-A).
    unapproved_rejects: list[str] = []
    matched_by_low_re = False
    matched_by_speed = False
    matched_by_transfer = False
    all_transfer_flags_approved = (
        bool(transfer_flags)
        and all(flag in approved_transfer_flags for flag in transfer_flags)
    )
    all_df_extrap_flags_approved = (
        bool(df_extrapolation_flags)
        and all(flag in approved_speed_flags for flag in df_extrapolation_flags)
    )

    if not formal_eligible:
        unapproved_rejects.extend(cap_violations)
        for item in opt_deferred:
            unapproved_rejects.append(f'deferred_qualification:{item}')
        if not model_scope_ok:
            unapproved_rejects.append('model_scope_not_passed')

        if not design_eligible or (design_status is not None and design_status != 'eligible') or any(v is not True for v in design_reqs.values()):
            non_true_gates = [str(gate) for gate, val in design_reqs.items() if val is not True]
            combined_design_items = list(dict.fromkeys([*design_reasons, *non_true_gates]))
            if not combined_design_items:
                unapproved_rejects.append(f'unverified_design_qualification:{design_status or "unknown"}')
            else:
                for reason in combined_design_items:
                    if reason == 'applicability' and (corner_approved or speed_approved):
                        if corner_approved:
                            matched_by_low_re = True
                        if speed_approved:
                            matched_by_speed = True
                    elif reason == 'calibration_transfer' and all_transfer_flags_approved:
                        matched_by_transfer = True
                    elif reason == 'speed_extrapolation' and all_df_extrap_flags_approved:
                        matched_by_speed = True
                    else:
                        unapproved_rejects.append(f'design_reject:{reason}')

        if not strict_opt_passed:
            if not opt_reasons:
                unapproved_rejects.append(f'optimization_not_passed:{opt_status or "unknown"}')
            else:
                for reason in opt_reasons:
                    if reason == 'applicability' and (corner_approved or speed_approved):
                        if corner_approved:
                            matched_by_low_re = True
                        if speed_approved:
                            matched_by_speed = True
                    elif reason == 'calibration_transfer' and all_transfer_flags_approved:
                        matched_by_transfer = True
                    elif reason == 'speed_extrapolation' and all_df_extrap_flags_approved:
                        matched_by_speed = True
                    else:
                        unapproved_rejects.append(f'optimization_reject:{reason}')

        if not research_admitted:
            if isinstance(corner, Mapping) and corner.get('reasons'):
                unapproved_rejects.extend(str(r) for r in corner['reasons'])
            elif isinstance(speed_adm, Mapping) and speed_adm.get('reasons'):
                unapproved_rejects.extend(str(r) for r in speed_adm['reasons'])
            elif isinstance(transfer_adm, Mapping) and transfer_adm.get('reasons'):
                unapproved_rejects.extend(str(r) for r in transfer_adm['reasons'])
            elif opt_reasons:
                unapproved_rejects.extend(str(r) for r in opt_reasons)
            else:
                unapproved_rejects.append('research_admission_rejected')

        for flag in transfer_flags:
            if flag in approved_transfer_flags:
                matched_by_transfer = True
            else:
                unapproved_rejects.append(f'unapproved_transfer:{flag}')

        for flag in df_extrapolation_flags:
            if flag in approved_speed_flags:
                matched_by_speed = True
            else:
                unapproved_rejects.append(f'unapproved_extrapolation:{flag}')

        for row in extrapolated_range_rows:
            src = tuple(str(p) for p in (row.get('source') or ()))
            key = (str(row.get('group')), str(row.get('side')), src, str(row.get('status')))
            if corner_approved and key in matched_corner_keys:
                matched_by_low_re = True
            elif speed_approved and key in matched_speed_keys:
                matched_by_speed = True
            else:
                unapproved_rejects.append(
                    f"unapproved_extrapolation:{key[0]}:{key[1]}:{'/'.join(src)}:{key[3]}"
                )

        if claims.get('extrapolated') is True and not extrapolated_range_rows:
            unapproved_rejects.append('unapproved_extrapolation:unspecified')

        if matched_by_low_re and corner_approved:
            exceptions_used.append('low_re_corners')
        if matched_by_speed and speed_approved:
            exceptions_used.append('df_speed_admission')
        if matched_by_transfer and transfer_exceptions:
            exceptions_used.extend(transfer_exceptions)

        if acceptance.get('nu_re_extrapolated') is True and not matched_by_low_re:
            unapproved_rejects.append('unapproved_nu_re_extrapolation')

    exploration_eligible = (
        not formal_eligible
        and research_admitted
        and bool(exceptions_used)
        and not unapproved_rejects
    )

    return {
        'design_eligible': design_eligible,
        'strict_optimization_passed': strict_opt_passed,
        'research_admitted': research_admitted,
        'formal_eligible': formal_eligible,
        'exploration_eligible': exploration_eligible,
        'exceptions_used': list(dict.fromkeys(exceptions_used)),
        'transfer_flags': list(dict.fromkeys(transfer_flags)),
        'transfer_sources': transfer_sources,
        'extrapolation_flags': list(dict.fromkeys(extrapolation_flags)),
        'unapproved_rejects': list(dict.fromkeys(unapproved_rejects)),
        'low_re_heat_share': low_re_heat_share,
        'drag_sources': drag_sources,
    }


def _failure_kind_for(stage: str, error: Exception) -> str:
    if isinstance(error, ChokedFlowError):
        return 'choked_flow'
    if isinstance(error, WaterStateError):
        return 'water_state'
    if stage == 'prepare':
        return 'preparation'
    return 'other'


def evaluate_3d_condition(
    design: Design,
    case: DesignCase,
    *,
    grid: tuple[int, int, int],
    port_template: str | Mapping[str, Any] = 'full_open',
    port_wall_refine: bool = False,
    k_s: float = K_STEEL,
    df_mode: str = 'cfd_smooth',
    allow_low_re_corners: bool = False,
    max_low_re_heat_share: float = DEFAULT_MAX_LOW_RE_HEAT_SHARE,
    allow_df_speed_admission: bool = False,
    allow_calibration_transfer: bool | None = None,
    control: RunControl | None = None,
    artifact_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Prepare, solve, and evaluate one 3D condition while conserving prescribed mass flows."""
    control = RunControl() if control is None else control
    control.check_cancelled()
    _validate_low_re_corner_policy(allow_low_re_corners, max_low_re_heat_share)
    if type(allow_df_speed_admission) is not bool:
        raise ValueError('allow_df_speed_admission must be a boolean')
    if allow_calibration_transfer is None:
        allow_calibration_transfer = (df_mode == 'experimental')
    elif type(allow_calibration_transfer) is not bool:
        raise ValueError('allow_calibration_transfer must be a boolean or None')

    config = build_3d_config(
        design, case, grid=grid, port_template=port_template,
        port_wall_refine=port_wall_refine, k_s=k_s, df_mode=df_mode,
    )
    case_id = str(uuid4())
    stage = 'prepare'
    t_input_ready_start = perf_counter()
    prepared = None
    field_result = None
    t_prepare: float | None = None
    t_solve: float | None = None
    t_post: float | None = None
    partial_metrics: dict[str, Any] | None = None
    missing_metrics: dict[str, str] = {}
    qualification: Mapping[str, Any] | None = None
    claims: Mapping[str, Any] | None = None
    eligibility: dict[str, Any] | None = None

    try:
        t0 = perf_counter()
        prepared = prepare_fixed_mass_flow_case(
            config, mass_flow_A_kg_s=float(case.mdot_h), mass_flow_B_kg_s=float(case.mdot_c),
            case_id=case_id,
        )
        t_prepare = perf_counter() - t0
        control.check_cancelled()

        stage = 'solve'
        t1 = perf_counter()
        field_result = run_case(prepared, control=control)
        t_solve = perf_counter() - t1
        control.check_cancelled()

        stage = 'postprocess'
        t2 = perf_counter()
        performance = evaluate(field_result)
        qualification = performance.qualification
        corner_limit = max_low_re_heat_share if allow_low_re_corners else None
        acceptance = evaluate_research_acceptance(
            field_result, qualification, allow_nu_re_extrapolation=False, corner_limit=corner_limit,
            allow_df_speed_admission=allow_df_speed_admission,
            allow_calibration_transfer=allow_calibration_transfer,
        )
        claims = claim_fields(
            'bo_condition', qualification,
            applicability_evidence=field_result.metadata.get('applicability_evidence'),
            study_acceptance=acceptance,
        )
        eligibility = detect_transfer_and_extrapolation_flags(
            field_result.metadata, qualification, claims, acceptance,
        )

        raw_pairs = {
            'Q_hot_W': ('Q', 1.0),
            'Q_cold_uptake_W': ('Q_B', -1.0),
            'dP_hot_Pa': ('dP_A', 1.0),
            'dP_cold_Pa': ('dP_B', 1.0),
            'T_out_hot_K': ('T_out_A', 1.0),
            'T_out_cold_K': ('T_out_B', 1.0),
            'mass_flow_A_kg_s': ('mass_flow_A', 1.0),
            'mass_flow_B_kg_s': ('mass_flow_B', 1.0),
        }
        extracted: dict[str, float | None] = {}
        for out_key, (metric_name, sign) in raw_pairs.items():
            val, err = _extract_optional_metric(performance.metrics, metric_name)
            if err is not None:
                extracted[out_key] = None
                missing_metrics[metric_name] = err
            else:
                assert val is not None
                extracted[out_key] = sign * val
        extracted['dP_hot_frac'] = (
            extracted['dP_hot_Pa'] / float(case.P_in_h) if extracted['dP_hot_Pa'] is not None else None
        )
        extracted['dP_cold_frac'] = (
            extracted['dP_cold_Pa'] / float(case.P_in_c) if extracted['dP_cold_Pa'] is not None else None
        )
        energy_val, _ = _extract_optional_metric(performance.metrics, 'energy_imbalance_rel')
        extracted['energy_imbalance_rel'] = energy_val
        partial_metrics = {key: _json_safe_float(val) for key, val in extracted.items()}

        t_post = perf_counter() - t2
        t_input_ready = perf_counter() - t_input_ready_start

        if missing_metrics:
            miss_desc = '; '.join(f'{k} ({v})' for k, v in missing_metrics.items())
            converged_partial = (
                field_result.run_status.get('execution') == 'completed'
                and field_result.run_status.get('converged') is True
            )
            partial_constraints = _evaluate_partial_constraints(
                case, extracted, converged_partial, missing_metrics,
            )
            fail_eligibility = {
                **eligibility,
                'formal_eligible': False,
                'exploration_eligible': False,
                'unapproved_rejects': list(dict.fromkeys([
                    *eligibility['unapproved_rejects'],
                    *(f'missing_metric:{k}' for k in missing_metrics),
                ])),
            }
            return {
                'case': case.case,
                'hot_fluid': case.hot_fluid,
                'cold_fluid': case.cold_fluid,
                'status': 'failed',
                'stage': 'postprocess',
                'failure_kind': 'missing_metrics',
                'reason': f'3D metrics unavailable: {miss_desc}',
                'case_id': prepared.case_id,
                'result_id': field_result.result_id,
                'grid': {'Nx': grid[0], 'Ny': grid[1], 'Nz': grid[2], 'port_wall_refine': bool(port_wall_refine)},
                'df_mode': df_mode,
                'ports': {'A': asdict(config.bc_A), 'B': asdict(config.bc_B)},
                'resolved_inlet_u_mps': {
                    'A': float(prepared.parameters['u_A']),
                    'B': float(prepared.parameters['u_B']),
                },
                'prescribed_mass_flow_kg_s': {'A': float(case.mdot_h), 'B': float(case.mdot_c)},
                'timings_s': {
                    'prepare_s': t_prepare,
                    'solve_s': t_solve,
                    'postprocess_s': t_post,
                    'input_ready_s': t_input_ready,
                },
                'metrics': partial_metrics,
                'missing_metrics': missing_metrics,
                'constraints': partial_constraints,
                'qualification': {
                    'design_status': qualification['design']['status'],
                    'design_eligible': qualification['design']['eligible'],
                    'design_reasons': list(qualification['design']['reasons']),
                    'optimization_status': qualification['optimization']['status'],
                    'optimization_passed': qualification['optimization']['passed'],
                    'optimization_reasons': list(qualification['optimization']['reasons']),
                    'optimization_deferred': list(qualification['optimization'].get('deferred', ())),
                },
                'eligibility': fail_eligibility,
                'claims': claims,
                'experimental_validation': claims['experimental_validation'],
            }

        metrics_map: dict[str, float] = {
            k: float(v) for k, v in extracted.items()
            if k != 'energy_imbalance_rel' and v is not None
        }
        converged = (
            field_result.run_status.get('execution') == 'completed'
            and field_result.run_status.get('converged') is True
        )
        constraints = _evaluate_constraints(case, metrics_map, converged)
    except (CancelledError, OSError):
        raise
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        timings: dict[str, float] = {'input_ready_s': perf_counter() - t_input_ready_start}
        if t_prepare is not None:
            timings['prepare_s'] = t_prepare
        if t_solve is not None:
            timings['solve_s'] = t_solve
        if t_post is not None:
            timings['postprocess_s'] = t_post
        fail_drag_sources = dict((eligibility or {}).get('drag_sources') or {})
        if not fail_drag_sources:
            dm: Mapping[str, Any] = {}
            da: Mapping[str, Any] = {}
            if field_result is not None:
                meta = getattr(field_result, 'metadata', None) or {}
                p_meta = meta.get('parameters') or {}
                if isinstance(meta.get('df_metadata'), Mapping):
                    dm = meta['df_metadata']
                if isinstance(p_meta.get('df_application'), Mapping):
                    da = p_meta['df_application']
            if not da and prepared is not None:
                prep_params = getattr(prepared, 'parameters', None) or {}
                if isinstance(prep_params.get('df_application'), Mapping):
                    da = prep_params['df_application']
            for side in ('A', 'B'):
                entry = _drag_source_entry(side, da.get(side), dm.get(side), dm.get('mode') or df_mode)
                if entry:
                    fail_drag_sources[side] = entry
        fail_row: dict[str, Any] = {
            'case': case.case,
            'hot_fluid': case.hot_fluid,
            'cold_fluid': case.cold_fluid,
            'status': 'failed',
            'stage': stage,
            'failure_kind': _failure_kind_for(stage, exc),
            'reason': f'{type(exc).__name__}: {exc}',
            'case_id': prepared.case_id if prepared is not None else case_id,
            'result_id': field_result.result_id if field_result is not None else None,
            'grid': {'Nx': grid[0], 'Ny': grid[1], 'Nz': grid[2], 'port_wall_refine': bool(port_wall_refine)},
            'df_mode': df_mode,
            'ports': {'A': asdict(config.bc_A), 'B': asdict(config.bc_B)},
            'timings_s': timings,
            'metrics': partial_metrics,
            'missing_metrics': missing_metrics,
            'constraints': {'passed': False, 'converged': False, 'worst_margin_norm': None,
                            'violations': [f'{stage}_failed: {exc}']},
            'eligibility': {
                'design_eligible': False, 'strict_optimization_passed': False,
                'research_admitted': False, 'formal_eligible': False, 'exploration_eligible': False,
                'exceptions_used': [], 'transfer_flags': [], 'transfer_sources': [],
                'extrapolation_flags': [], 'unapproved_rejects': [f'{stage}_failed'],
                'low_re_heat_share': {'A': None, 'B': None}, 'drag_sources': fail_drag_sources,
            },
            'claims': claims,
            'experimental_validation': (
                claims['experimental_validation'] if claims is not None else EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED
            ),
        }
        if prepared is not None:
            fail_row['resolved_inlet_u_mps'] = {
                'A': float(prepared.parameters['u_A']),
                'B': float(prepared.parameters['u_B']),
            }
            fail_row['prescribed_mass_flow_kg_s'] = {'A': float(case.mdot_h), 'B': float(case.mdot_c)}
        return fail_row

    saved_files: dict[str, str] = {}
    if artifact_dir is not None:
        from tm1.file_io.case_io import save_case
        from tm1.file_io.metrics_io import save_metrics
        from tm1.file_io.result_io import save_result

        out_dir = Path(artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_case(prepared, out_dir / 'case.yaml')
        save_result(field_result, out_dir / 'results.h5')
        save_metrics(performance, out_dir / 'metrics.json')
        saved_files = {
            'case': str(out_dir / 'case.yaml'),
            'result': str(out_dir / 'results.h5'),
            'metrics': str(out_dir / 'metrics.json'),
        }

    return {
        'case': case.case,
        'hot_fluid': case.hot_fluid,
        'cold_fluid': case.cold_fluid,
        'status': 'completed',
        'stage': 'completed',
        'failure_kind': None,
        'reason': '',
        'case_id': prepared.case_id,
        'result_id': field_result.result_id,
        'grid': {'Nx': grid[0], 'Ny': grid[1], 'Nz': grid[2], 'port_wall_refine': bool(port_wall_refine)},
        'df_mode': df_mode,
        'ports': {'A': asdict(config.bc_A), 'B': asdict(config.bc_B)},
        'resolved_inlet_u_mps': {
            'A': float(prepared.parameters['u_A']),
            'B': float(prepared.parameters['u_B']),
        },
        'prescribed_mass_flow_kg_s': {'A': float(case.mdot_h), 'B': float(case.mdot_c)},
        'timings_s': {
            'prepare_s': t_prepare,
            'solve_s': t_solve,
            'postprocess_s': t_post,
            'input_ready_s': t_input_ready,
        },
        'metrics': partial_metrics,
        'missing_metrics': {},
        'constraints': constraints,
        'qualification': {
            'design_status': qualification['design']['status'],
            'design_eligible': qualification['design']['eligible'],
            'design_reasons': list(qualification['design']['reasons']),
            'optimization_status': qualification['optimization']['status'],
            'optimization_passed': qualification['optimization']['passed'],
            'optimization_reasons': list(qualification['optimization']['reasons']),
            'optimization_deferred': list(qualification['optimization'].get('deferred', ())),
        },
        'eligibility': eligibility,
        'claims': claims,
        'experimental_validation': claims['experimental_validation'],
        'artifacts': saved_files,
    }


def compare_coarse_fine_metrics(
    coarse_conditions: Sequence[Mapping[str, Any]],
    fine_conditions: Sequence[Mapping[str, Any]],
    *,
    rel_tol: float = FINE_METRIC_TOL,
) -> dict[str, Any]:
    """Compare Q, both dP, and both T_out between coarse and fine grids across all conditions."""
    tol = _validate_fine_metric_tol(rel_tol)
    coarse_ids = [row['case'] for row in coarse_conditions]
    fine_ids = [row['case'] for row in fine_conditions]
    if len(set(coarse_ids)) != len(coarse_ids) or len(set(fine_ids)) != len(fine_ids):
        raise ValueError('duplicate condition IDs are not supported in coarse-to-fine comparison')
    by_case_fine = {row['case']: row for row in fine_conditions}
    per_case: list[dict[str, Any]] = []
    max_rel_diff = 0.0
    limiting_metric = ''
    limiting_case: int | None = None
    all_comparable = True

    for coarse in coarse_conditions:
        case_id = coarse['case']
        fine = by_case_fine.get(case_id)
        if (coarse.get('status') != 'completed' or fine is None or fine.get('status') != 'completed'
                or not coarse.get('metrics') or not fine.get('metrics')
                or any(coarse['metrics'].get(m) is None or fine['metrics'].get(m) is None for m in FIVE_METRICS)):
            all_comparable = False
            per_case.append({'case': case_id, 'comparable': False, 'within_tolerance': False, 'rel_diffs': {}})
            continue
        diffs: dict[str, float] = {}
        case_max = 0.0
        for name in FIVE_METRICS:
            c_val = float(coarse['metrics'][name])
            f_val = float(fine['metrics'][name])
            denom = max(abs(f_val), 1e-30)
            rel = abs(c_val - f_val) / denom
            diffs[name] = rel
            if rel > case_max:
                case_max = rel
            if rel >= max_rel_diff:
                max_rel_diff = rel
                limiting_metric = name
                limiting_case = case_id
        per_case.append({
            'case': case_id,
            'comparable': True,
            'within_tolerance': case_max <= tol,
            'max_rel_diff': case_max,
            'rel_diffs': diffs,
        })

    within_tol = all_comparable and bool(per_case) and all(row['within_tolerance'] for row in per_case)
    return {
        'tolerance_rel': tol,
        'comparable': all_comparable and bool(per_case),
        'within_tolerance': within_tol,
        'max_rel_diff': max_rel_diff if all_comparable and per_case else None,
        'limiting_metric': limiting_metric,
        'limiting_case': limiting_case,
        'per_case': per_case,
    }


def summarize_stage_conditions(conditions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate constraints, eligibility, drag sources, exceptions, and timings across one stage."""
    if not conditions:
        return {
            'all_completed': False,
            'constraints_passed': False,
            'worst_margin_norm': None,
            'design_eligible': False,
            'formal_eligible': False,
            'exploration_eligible': False,
            'research_admitted': False,
            'exceptions_used': [],
            'transfer_flags': [],
            'transfer_sources': [],
            'extrapolation_flags': [],
            'unapproved_rejects': ['no_conditions'],
            'low_re_heat_share_max': {'A': None, 'B': None},
            'drag_sources': {},
            'drag_source_signatures': [],
            'total_input_ready_s': 0.0,
        }
    all_completed = all(row.get('status') == 'completed' for row in conditions)
    constraints_passed = all_completed and all(row['constraints']['passed'] for row in conditions)
    margins = [
        row['constraints']['worst_margin_norm']
        for row in conditions
        if row['constraints'].get('worst_margin_norm') is not None
    ]
    design_eligible = all_completed and all(row['eligibility']['design_eligible'] for row in conditions)
    research_admitted = all_completed and all(row['eligibility']['research_admitted'] for row in conditions)
    exceptions = list(dict.fromkeys(
        item for row in conditions for item in row['eligibility'].get('exceptions_used', ())
    ))
    transfer_flags = list(dict.fromkeys(
        item for row in conditions for item in row['eligibility'].get('transfer_flags', ())
    ))
    transfer_sources = [
        item for row in conditions for item in row['eligibility'].get('transfer_sources', ())
    ]
    extrapolation_flags = list(dict.fromkeys(
        item for row in conditions for item in row['eligibility'].get('extrapolation_flags', ())
    ))
    unapproved_rejects = list(dict.fromkeys(
        item for row in conditions for item in row['eligibility'].get('unapproved_rejects', ())
    ))
    low_re_max: dict[str, float | None] = {}
    for side in ('A', 'B'):
        vals = [
            row['eligibility']['low_re_heat_share'][side]
            for row in conditions
            if row['eligibility']['low_re_heat_share'].get(side) is not None
        ]
        low_re_max[side] = max(vals) if vals else None

    # R3-02: Shared per-side comparison; mismatch only when the same side has two known distinct sources.
    drag_sources_first, _records, candidate_drag_consistent, drag_signatures = _collect_per_side_drag_sources(
        conditions,
    )
    if not candidate_drag_consistent:
        unapproved_rejects.append(
            'mixed_drag_source_within_candidate:' + ' | '.join(drag_signatures)
        )

    formal_eligible = (
        constraints_passed
        and design_eligible
        and all(row['eligibility']['formal_eligible'] for row in conditions)
        and not exceptions
        and not transfer_flags
        and not extrapolation_flags
        and not unapproved_rejects
    )
    exploration_eligible = (
        constraints_passed
        and not formal_eligible
        and research_admitted
        and all(
            row['eligibility']['formal_eligible'] or row['eligibility']['exploration_eligible']
            for row in conditions
        )
        and bool(exceptions)
        and not unapproved_rejects
    )
    total_input_ready_s = sum(
        float((row.get('timings_s') or {}).get('input_ready_s', 0.0)) for row in conditions
    )
    return {
        'all_completed': all_completed,
        'constraints_passed': constraints_passed,
        'worst_margin_norm': float(min(margins)) if margins else None,
        'design_eligible': design_eligible,
        'formal_eligible': formal_eligible,
        'exploration_eligible': exploration_eligible,
        'research_admitted': research_admitted,
        'exceptions_used': exceptions,
        'transfer_flags': transfer_flags,
        'transfer_sources': transfer_sources,
        'extrapolation_flags': extrapolation_flags,
        'unapproved_rejects': list(dict.fromkeys(unapproved_rejects)),
        'low_re_heat_share_max': low_re_max,
        'drag_sources': drag_sources_first,
        'drag_source_signatures': drag_signatures,
        'total_input_ready_s': total_input_ready_s,
    }


def _candidate_rank_key(entry: Mapping[str, Any]) -> tuple[Any, ...]:
    coarse = entry['coarse_summary']
    tier = 0 if coarse['formal_eligible'] else 1 if coarse['exploration_eligible'] else 2
    margin_key = -(coarse['worst_margin_norm'] if coarse['worst_margin_norm'] is not None else -1e9)
    return (
        tier,
        entry['V_m3'],
        entry['weight_kg'],
        entry['config_id'],
        margin_key,
    )


def _approx_summary_for(design: Design) -> dict[str, Any]:
    return {
        'config_id': cid(design),
        'topology': design.topo,
        'L_cell_mm': float(design.l),
        't_wall_mm': float(design.t),
        'arrangement': design.arrangement,
        's_m': float(design.s),
        'height_m': float(design.height if getattr(design, 'height', 0.0) > 0.0 else design.s),
        'Lx_m': float(design.Lx),
        'V_m3': float(design.V),
        'weight_kg': float(design.weight),
        'dP_hot_max_frac': _json_safe_float(design.dP_hot_max),
        'dP_cold_max_frac': _json_safe_float(design.dP_cold_max),
        'T_out_hot_max_K': _json_safe_float(design.T_out_hot_max),
        'percase': [
            {
                'case': pc['case'],
                'Q_W': _json_safe_float(pc['Q_W']),
                'Q_cold_W': _json_safe_float(pc.get('Q_cold_W')),
                'dP_hot_Pa': _json_safe_float(pc['dP_hot_pa']),
                'dP_hot_frac': _json_safe_float(pc['dP_hot_frac']),
                'dP_cold_Pa': _json_safe_float(pc['dP_cold_pa']),
                'dP_cold_frac': _json_safe_float(pc['dP_cold_frac']),
                'T_out_hot_K': _json_safe_float(pc['T_air_out']),
                'T_out_cold_K': _json_safe_float(pc['T_cold_out']),
            }
            for pc in getattr(design, 'percase', ())
        ],
    }


def _condition_eligibility_tier(cond: Mapping[str, Any]) -> str:
    el = cond.get('eligibility') or {}
    if el.get('formal_eligible'):
        return 'formal'
    if el.get('exploration_eligible'):
        return 'exploration'
    return 'rejected'


def _check_fine_grid_flips(
    coarse_conditions: Sequence[Mapping[str, Any]],
    fine_conditions: Sequence[Mapping[str, Any]],
    coarse_summary: Mapping[str, Any],
    fine_summary: Mapping[str, Any],
    comparison: Mapping[str, Any],
    *,
    fine_metric_tol: float,
) -> list[str]:
    """Detect per-condition and stage-level constraint, eligibility, drag-source, or grid-diff flips."""
    flip_reasons: list[str] = []
    if not fine_summary['constraints_passed']:
        flip_reasons.append('constraint_flip_on_fine_grid')

    fine_by_case = {row['case']: row for row in fine_conditions}
    for c_row in coarse_conditions:
        case_id = c_row['case']
        f_row = fine_by_case.get(case_id)
        if f_row is None or f_row.get('status') != 'completed':
            flip_reasons.append(f'fine_condition_failed(case={case_id})')
            continue
        if bool(c_row['constraints']['passed']) != bool(f_row['constraints']['passed']):
            flip_reasons.append(f'condition_constraint_flip_on_fine_grid(case={case_id})')
        c_tier = _condition_eligibility_tier(c_row)
        f_tier = _condition_eligibility_tier(f_row)
        if c_tier != f_tier:
            flip_reasons.append(f'eligibility_flip_on_fine_grid(case={case_id}:{c_tier}->{f_tier})')
        if bool(c_row['eligibility']['design_eligible']) != bool(f_row['eligibility']['design_eligible']):
            flip_reasons.append(f'design_eligibility_flip_on_fine_grid(case={case_id})')
        c_ds = c_row['eligibility'].get('drag_sources') or {}
        f_ds = f_row['eligibility'].get('drag_sources') or {}
        for side in ('A', 'B'):
            c_key = _known_side_source_key(c_ds.get(side))
            f_key = _known_side_source_key(f_ds.get(side))
            if c_key is not None and f_key is not None and c_key != f_key:
                flip_reasons.append(
                    f'drag_source_flip_on_fine_grid(case={case_id}:'
                    f'{_format_side_source_key(side, c_key)}->{_format_side_source_key(side, f_key)})'
                )

    if coarse_summary['formal_eligible'] and not fine_summary['formal_eligible']:
        flip_reasons.append('formal_eligibility_flip_on_fine_grid')
    if coarse_summary['exploration_eligible'] and not fine_summary['exploration_eligible']:
        flip_reasons.append('exploration_eligibility_flip_on_fine_grid')
    if not (fine_summary['formal_eligible'] or fine_summary['exploration_eligible']):
        flip_reasons.append('eligibility_rejected_on_fine_grid')
    if not comparison['within_tolerance']:
        flip_reasons.append(
            f"fine_grid_diff_exceeds_{fine_metric_tol * 100:.2g}pct"
            f"({comparison['limiting_metric']}={comparison['max_rel_diff']})"
        )
    return list(dict.fromkeys(flip_reasons))


def verify_candidates_3d(
    designs: Sequence[Design],
    cases: Sequence[DesignCase],
    *,
    top_k: int = DEFAULT_TOP_K,
    df_mode: str = 'cfd_smooth',
    port_template: str | Mapping[str, Any] = 'full_open',
    port_wall_refine: bool | str = 'auto',
    coarse_grid: Sequence[int] | None = None,
    fine_grid: Sequence[int] | None = None,
    coarse_max_cells: int | None = None,
    fine_max_cells: int | None = None,
    fine_check: bool = True,
    max_fine_checks: int | None = None,
    fine_metric_tol: float = FINE_METRIC_TOL,
    k_s: float = K_STEEL,
    rho_s: float = RHO_S,
    allow_low_re_corners: bool = False,
    max_low_re_heat_share: float = DEFAULT_MAX_LOW_RE_HEAT_SHARE,
    allow_df_speed_admission: bool = False,
    allow_calibration_transfer: bool | None = None,
    control: RunControl | None = None,
    artifact_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run coarse 3D verification on top-K candidates, rerank, and fine-grid check the shortlist."""
    t_total_start = perf_counter()
    validate_design_cases(cases)
    _validate_unique_case_ids(cases)
    template = normalize_port_template(port_template)
    _validate_df_mode_and_ports(df_mode, template, cases)
    if type(fine_check) is not bool:
        raise ValueError('fine_check must be a boolean')
    if max_fine_checks is not None:
        _validate_positive_int(max_fine_checks, 'max_fine_checks', minimum=1)
    tol = _validate_fine_metric_tol(fine_metric_tol)
    _validate_low_re_corner_policy(allow_low_re_corners, max_low_re_heat_share)
    if type(allow_df_speed_admission) is not bool:
        raise ValueError('allow_df_speed_admission must be a boolean')
    if allow_calibration_transfer is None:
        allow_calibration_transfer = (df_mode == 'experimental')
    elif type(allow_calibration_transfer) is not bool:
        raise ValueError('allow_calibration_transfer must be a boolean or None')
    explicit_coarse = _validate_grid_tuple(coarse_grid, 'coarse_grid')
    if coarse_max_cells is not None:
        _validate_positive_int(coarse_max_cells, 'coarse_max_cells', minimum=24)
    if explicit_coarse is not None and coarse_max_cells is not None and math.prod(explicit_coarse) > coarse_max_cells:
        raise ValueError(
            f'coarse_grid {explicit_coarse} ({math.prod(explicit_coarse)} cells) exceeds '
            f'coarse_max_cells={coarse_max_cells}'
        )
    # R3-01: When fine_check is enabled, validate fine-grid parameter types, lower limits,
    # and global contradictions before running any coarse solves.
    if fine_check:
        explicit_fine = _validate_grid_tuple(fine_grid, 'fine_grid')
        if fine_max_cells is not None:
            _validate_positive_int(fine_max_cells, 'fine_max_cells', minimum=24)
        if explicit_fine is not None and fine_max_cells is not None and math.prod(explicit_fine) > fine_max_cells:
            raise ValueError(
                f'fine_grid {explicit_fine} ({math.prod(explicit_fine)} cells) exceeds '
                f'fine_max_cells={fine_max_cells}'
            )
        if explicit_coarse is not None and explicit_fine is not None:
            _validate_strict_refinement(explicit_coarse, explicit_fine)
    control = RunControl() if control is None else control
    control.check_cancelled()

    shortlist_input = select_top_k_candidates(designs, top_k=top_k)
    policy = {
        'top_k': top_k,
        'df_mode': df_mode,
        'port_template': template,
        'port_wall_refine': port_wall_refine,
        'fine_check': fine_check,
        'fine_metric_tol': tol,
        'allow_low_re_corners': allow_low_re_corners,
        'max_low_re_heat_share': float(max_low_re_heat_share),
        'allow_df_speed_admission': allow_df_speed_admission,
        'allow_calibration_transfer': allow_calibration_transfer,
        'rho_s_kg_m3': float(rho_s),
        'k_s_W_mK': float(k_s),
    }

    if not shortlist_input:
        return {
            'format': VERIFICATION_FORMAT,
            'status': 'no_feasible_candidates',
            'policy': policy,
            'study_drag_sources': [],
            'drag_basis_consistent': True,
            'recommendation_track': 'none',
            'recommendation_label_zh': RECOMMENDATION_LABELS_ZH['none'],
            'final_checked': True,
            'recommended_config_id': None,
            'recommended': None,
            'candidates': [],
            'accuracy_statement': PER_SIDE_ACCURACY_STATEMENT,
            'physical_validation': EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED,
            'elapsed_s': perf_counter() - t_total_start,
        }

    entries: list[dict[str, Any]] = []
    for index, design in enumerate(shortlist_input):
        control.check_cancelled()
        L_dom = float(design.Lx)
        H_dom = float(design.s)
        Lz = float(design.height if getattr(design, 'height', 0.0) > 0.0 else design.s)
        bc_a, bc_b = _build_port_bcs(design.arrangement, L_dom, H_dom, Lz, template)
        ports = _ports_for_grid(bc_a, bc_b)
        D_h = float(tpms_geometry(design.topo, design.l, design.t, k_s)['D_h'])
        # R2-03: Select only the coarse grid before coarse evaluation and ranking;
        # fine-grid selection and fine_max_cells apply only to shortlisted candidates when fine_check=True.
        grid_plan = select_verification_grids(
            L_dom, H_dom, Lz, D_h, ports,
            port_template_kind=template['kind'],
            port_wall_refine=port_wall_refine,
            coarse_grid=coarse_grid,
            fine_grid=None,
            coarse_max_cells=coarse_max_cells,
            fine_max_cells=None,
            require_fine=False,
        )

        coarse_conditions: list[dict[str, Any]] = []
        for case in cases:
            case_dir = (
                Path(artifact_dir) / f'cand_{index:02d}_{cid(design)}' / 'coarse' / f'case_{case.case}'
                if artifact_dir is not None else None
            )
            coarse_conditions.append(evaluate_3d_condition(
                design, case,
                grid=grid_plan['coarse_grid'],
                port_template=template,
                port_wall_refine=grid_plan['port_wall_refine'],
                k_s=k_s,
                df_mode=df_mode,
                allow_low_re_corners=allow_low_re_corners,
                max_low_re_heat_share=max_low_re_heat_share,
                allow_df_speed_admission=allow_df_speed_admission,
                allow_calibration_transfer=allow_calibration_transfer,
                control=control,
                artifact_dir=case_dir,
            ))

        coarse_summary = summarize_stage_conditions(coarse_conditions)
        entries.append({
            'screening_rank': index + 1,
            'config_id': cid(design),
            'topology': design.topo,
            'L_cell_mm': float(design.l),
            't_wall_mm': float(design.t),
            'arrangement': design.arrangement,
            's_m': H_dom,
            'height_m': Lz,
            'Lx_m': L_dom,
            'V_m3': float(design.V),
            'weight_kg': float(design.weight),
            'approx': _approx_summary_for(design),
            'grid_plan': {
                **grid_plan,
                'coarse_grid': list(grid_plan['coarse_grid']),
                'fine_grid': None,
            },
            'coarse_conditions': coarse_conditions,
            'coarse_summary': coarse_summary,
            'fine_check_status': 'not_run',
            'fine_flip_reasons': [],
            'fine_conditions': [],
            'fine_summary': None,
            'fine_vs_coarse': None,
            'track': 'none',
            '_design': design,
            '_coarse_grid': grid_plan['coarse_grid'],
            '_fine_grid': None,
            '_use_pwr': grid_plan['port_wall_refine'],
            '_lengths': (L_dom, H_dom, Lz),
            '_D_h': D_h,
            '_ports': ports,
        })

    # R1-05, R2-01, R3-02: Shared per-side drag-source check across ALL condition rows.
    all_coarse_rows = [row for entry in entries for row in entry['coarse_conditions']]
    _study_merged, study_drag_sources, drag_basis_consistent, study_drag_signatures = (
        _collect_per_side_drag_sources(all_coarse_rows)
    )
    if not drag_basis_consistent:
        mismatch_note = 'mixed_drag_source_in_study:' + ' | '.join(study_drag_signatures)
        for entry in entries:
            cs = entry['coarse_summary']
            cs['formal_eligible'] = False
            cs['exploration_eligible'] = False
            cs['unapproved_rejects'] = list(dict.fromkeys([*cs['unapproved_rejects'], mismatch_note]))

    # Re-rank candidates by 3D coarse results: formal-eligible -> exploration-eligible -> rejected, then min-V.
    entries.sort(key=_candidate_rank_key)
    for rank, entry in enumerate(entries, start=1):
        entry['rank_3d'] = rank

    shortlisted = [
        e for e in entries
        if e['coarse_summary']['formal_eligible'] or e['coarse_summary']['exploration_eligible']
    ]

    recommendation_track = 'none'
    recommended_entry: dict[str, Any] | None = None
    final_checked = True

    if not fine_check:
        final_checked = False
        if shortlisted:
            recommendation_track = 'pending_fine_check'
            for entry in shortlisted:
                entry['track'] = 'pending_fine_check'
                entry['fine_check_status'] = 'skipped'
    elif shortlisted:
        best_exploration: dict[str, Any] | None = None
        checks_done = 0
        unchecked_remaining = False
        unchecked_formal_remaining = False
        has_unchecked_formal = lambda idx: any(
            item['coarse_summary']['formal_eligible'] for item in shortlisted[idx + 1:]
        )

        for idx, entry in enumerate(shortlisted):
            if max_fine_checks is not None and checks_done >= max_fine_checks:
                unchecked_remaining = True
                if entry['coarse_summary']['formal_eligible']:
                    unchecked_formal_remaining = True
                entry['fine_check_status'] = 'not_checked_budget'
                continue
            control.check_cancelled()
            # R2-03 & R3-01: Resolve fine grid per shortlisted candidate; a globally valid
            # fine_grid or fine_max_cells that is incompatible with this candidate keeps its
            # coarse results and exact reason, then continues with remaining candidates.
            try:
                fine_plan = select_verification_grids(
                    *entry['_lengths'], entry['_D_h'], entry['_ports'],
                    port_template_kind=template['kind'],
                    port_wall_refine=entry['_use_pwr'],
                    coarse_grid=entry['_coarse_grid'],
                    fine_grid=fine_grid,
                    coarse_max_cells=coarse_max_cells,
                    fine_max_cells=fine_max_cells,
                    require_fine=True,
                )
            except ValueError as exc:
                unchecked_remaining = True
                if entry['coarse_summary']['formal_eligible']:
                    unchecked_formal_remaining = True
                entry['fine_check_status'] = 'fine_grid_unavailable'
                entry['fine_flip_reasons'] = [f'fine_grid_unavailable: {exc}']
                entry['track'] = 'none'
                continue
            entry['_fine_grid'] = fine_plan['fine_grid']
            entry['grid_plan']['fine_grid'] = list(fine_plan['fine_grid'])
            entry['grid_plan']['fine_cells'] = fine_plan['fine_cells']

            checks_done += 1
            design = entry['_design']
            fine_conditions: list[dict[str, Any]] = []
            for case in cases:
                case_dir = (
                    Path(artifact_dir) / f'rank_{entry["rank_3d"]:02d}_{entry["config_id"]}' / 'fine' / f'case_{case.case}'
                    if artifact_dir is not None else None
                )
                fine_conditions.append(evaluate_3d_condition(
                    design, case,
                    grid=entry['_fine_grid'],
                    port_template=template,
                    port_wall_refine=entry['_use_pwr'],
                    k_s=k_s,
                    df_mode=df_mode,
                    allow_low_re_corners=allow_low_re_corners,
                    max_low_re_heat_share=max_low_re_heat_share,
                    allow_df_speed_admission=allow_df_speed_admission,
                    allow_calibration_transfer=allow_calibration_transfer,
                    control=control,
                    artifact_dir=case_dir,
                ))

            fine_summary = summarize_stage_conditions(fine_conditions)
            comparison = compare_coarse_fine_metrics(
                entry['coarse_conditions'], fine_conditions, rel_tol=tol,
            )
            entry['fine_conditions'] = fine_conditions
            entry['fine_summary'] = fine_summary
            entry['fine_vs_coarse'] = comparison

            coarse_s = entry['coarse_summary']
            flip_reasons = _check_fine_grid_flips(
                entry['coarse_conditions'], fine_conditions, coarse_s, fine_summary, comparison,
                fine_metric_tol=tol,
            )
            entry['fine_flip_reasons'] = flip_reasons

            # R1-03: Any constraint, eligibility (either direction), drag-source, or grid-diff flip
            # removes the candidate from final recommendation; check the next shortlisted candidate.
            if flip_reasons:
                entry['fine_check_status'] = 'flipped'
                entry['track'] = 'none'
                continue

            if coarse_s['formal_eligible'] and fine_summary['formal_eligible']:
                entry['fine_check_status'] = 'passed_formal'
                entry['track'] = 'formal'
                recommended_entry = entry
                recommendation_track = 'formal'
                break

            if coarse_s['exploration_eligible'] and fine_summary['exploration_eligible']:
                entry['fine_check_status'] = 'passed_exploration'
                entry['track'] = 'exploration'
                if best_exploration is None:
                    best_exploration = entry
                if not has_unchecked_formal(idx):
                    break
            else:
                entry['fine_check_status'] = 'flipped'
                entry['track'] = 'none'

        if recommended_entry is None:
            if unchecked_formal_remaining:
                recommendation_track = 'not_final_checked'
                final_checked = False
            elif best_exploration is not None:
                recommended_entry = best_exploration
                recommendation_track = 'exploration'
            elif unchecked_remaining:
                recommendation_track = 'not_final_checked'
                final_checked = False
            else:
                recommendation_track = 'none'

    for entry in entries:
        entry.pop('_design', None)
        entry.pop('_coarse_grid', None)
        entry.pop('_fine_grid', None)
        entry.pop('_use_pwr', None)
        entry.pop('_lengths', None)
        entry.pop('_D_h', None)
        entry.pop('_ports', None)

    recommended_summary = None
    if recommended_entry is not None:
        fs = recommended_entry['fine_summary']
        recommended_summary = {
            'config_id': recommended_entry['config_id'],
            'rank_3d': recommended_entry['rank_3d'],
            'screening_rank': recommended_entry['screening_rank'],
            'track': recommendation_track,
            'label_zh': RECOMMENDATION_LABELS_ZH[recommendation_track],
            'V_m3': recommended_entry['V_m3'],
            'weight_kg': recommended_entry['weight_kg'],
            'design_eligible': fs['design_eligible'],
            'exceptions_used': fs['exceptions_used'],
            'low_re_heat_share_max': fs['low_re_heat_share_max'],
            'transfer_flags': fs['transfer_flags'],
            'transfer_sources': fs['transfer_sources'],
            'extrapolation_flags': fs['extrapolation_flags'],
            'drag_sources': fs['drag_sources'],
            'fine_max_rel_diff': recommended_entry['fine_vs_coarse']['max_rel_diff'],
            'physical_validation': EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED,
        }

    return {
        'format': VERIFICATION_FORMAT,
        'status': 'completed',
        'policy': policy,
        'study_drag_sources': study_drag_sources,
        'drag_basis_consistent': drag_basis_consistent,
        'recommendation_track': recommendation_track,
        'recommendation_label_zh': RECOMMENDATION_LABELS_ZH[recommendation_track],
        'final_checked': final_checked,
        'recommended_config_id': recommended_entry['config_id'] if recommended_entry else None,
        'recommended': recommended_summary,
        'candidates': entries,
        'accuracy_statement': PER_SIDE_ACCURACY_STATEMENT,
        'physical_validation': EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED,
        'elapsed_s': perf_counter() - t_total_start,
    }


def measure_three_grid_levels(
    design: Design,
    case: DesignCase,
    grids: Sequence[tuple[int, int, int]],
    *,
    port_template: str | Mapping[str, Any] = 'full_open',
    port_wall_refine: bool = False,
    k_s: float = K_STEEL,
    df_mode: str = 'cfd_smooth',
    allow_low_re_corners: bool = False,
    max_low_re_heat_share: float = DEFAULT_MAX_LOW_RE_HEAT_SHARE,
    control: RunControl | None = None,
) -> dict[str, Any]:
    """Measure at least three distinct valid grid levels and compare each to the finest level."""
    template = normalize_port_template(port_template)
    _validate_df_mode_and_ports(df_mode, template, [case])
    _validate_low_re_corner_policy(allow_low_re_corners, max_low_re_heat_share)
    if len(grids) < 3:
        raise ValueError('measure_three_grid_levels requires at least 3 distinct valid grid levels')
    validated = [_validate_grid_tuple(g, f'grids[{i}]') for i, g in enumerate(grids)]
    ordered = sorted(
        (g for g in validated if g is not None),
        key=lambda g: (math.prod(g), g),
    )
    if len(set(ordered)) < 3 or len({math.prod(g) for g in ordered}) < 3:
        raise ValueError(
            'measure_three_grid_levels requires at least 3 distinct valid grids with distinct cell counts'
        )
    finest_grid = ordered[-1]
    if not all(finest_grid[axis] >= grid[axis] for grid in ordered[:-1] for axis in range(3)):
        raise ValueError(
            f'finest reference grid {finest_grid} is not a refinement on every axis (Nx, Ny, Nz) '
            f'of coarser grids {ordered[:-1]}'
        )
    levels = []
    for grid in ordered:
        result = evaluate_3d_condition(
            design, case, grid=grid, port_template=template,
            port_wall_refine=port_wall_refine, k_s=k_s, df_mode=df_mode,
            allow_low_re_corners=allow_low_re_corners,
            max_low_re_heat_share=max_low_re_heat_share,
            control=control,
        )
        levels.append({'grid': list(grid), 'cells': int(math.prod(grid)), 'result': result})
    finest = levels[-1]['result']
    for item in levels:
        item['vs_finest'] = compare_coarse_fine_metrics([item['result']], [finest])
    return {
        'config_id': cid(design),
        'case': case.case,
        'port_template': template,
        'port_wall_refine': bool(port_wall_refine),
        'df_mode': df_mode,
        'levels': levels,
    }
