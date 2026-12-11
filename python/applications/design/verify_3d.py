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
            '(April 7 G7-G16, 9/9 within 10%) RMSRE is 0.99% (positive 14/16 RMSRE 15.40%).'
        ),
        'note_zh': (
            '水侧换热量因现有实验冷热不闭合（4月1日全组16.67%、4月7日高流量段20.41%，'
            '单胞水 Nu Gyroid 对 CFD 10.62%）尚未建立10%实物验收；'
            '直通水高流量段（4月7日 G7–G16，9/9在±10%内）压降 RMSRE 0.99%（全段正压降14/16组15.40%）。'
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
    """Select a fine grid strictly finer than coarse within the cell budget."""
    suggested = suggest_grid_3d(
        *lengths, D_h, max_cells=fine_budget, port_wall_refine=port_wall_refine, ports=ports,
    )
    if math.prod(suggested) >= 2 * math.prod(coarse) and all(f >= c for f, c in zip(suggested, coarse)):
        return suggested
    # On compact domains suggest_grid_3d can saturate at L/D_h; scale up proportionally.
    target_cells = max(fine_budget, 2 * math.prod(coarse))
    scale = (target_cells / max(math.prod(coarse), 1)) ** (1.0 / 3.0)
    scale = min(scale, 2.0)
    fine = tuple(max(c + 2, int(round(c * scale))) for c in coarse)
    if port_wall_refine:
        mins = port_wall_min_counts(lengths, ports)
        fine = tuple(max(f, m) for f, m in zip(fine, mins))
    while math.prod(fine) > fine_budget and any(f > c + 1 for f, c in zip(fine, coarse)):
        axis = max(range(3), key=lambda i: fine[i] - coarse[i])
        lst = list(fine)
        lst[axis] -= 1
        fine = (lst[0], lst[1], lst[2])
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
) -> dict[str, Any]:
    """Select coarse and fine 3D verification grids and inspect port_wall_refine ratios."""
    if port_wall_refine not in ('auto', True, False):
        raise ValueError("port_wall_refine must be 'auto', True, or False")
    lengths = (float(L_dom), float(H_dom), float(Lz))
    explicit_coarse = _validate_grid_tuple(coarse_grid, 'coarse_grid')
    explicit_fine = _validate_grid_tuple(fine_grid, 'fine_grid')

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
        tier = 'explicit'
    elif is_shanghai_domain and use_pwr and coarse_max_cells is None:
        coarse = SHANGHAI_COARSE_GRID
        tier = 'shanghai_staggered_verified'
    elif is_meter_full_open and not use_pwr and coarse_max_cells is None:
        coarse = METER_SCALE_COARSE_GRID
        tier = 'meter_full_open_verified'
    else:
        default_budget = COARSE_FULL_OPEN_BUDGET if port_template_kind == 'full_open' else COARSE_PARTIAL_BUDGET
        budget = default_budget if coarse_max_cells is None else _validate_positive_int(
            coarse_max_cells, 'coarse_max_cells', minimum=24)
        min_cells = math.prod(port_wall_min_counts(lengths, ports)) if use_pwr else 14 * 8 * 3
        coarse = suggest_grid_3d(
            *lengths, D_h, max_cells=max(budget, min_cells), port_wall_refine=use_pwr, ports=ports,
        )
        tier = 'suggested_full_open' if port_template_kind == 'full_open' else 'suggested_partial'

    if explicit_fine is not None:
        fine = explicit_fine
    elif tier == 'shanghai_staggered_verified' and fine_max_cells is None:
        fine = SHANGHAI_FINE_GRID
    elif tier == 'meter_full_open_verified' and fine_max_cells is None:
        fine = METER_SCALE_FINE_GRID
    else:
        default_fine = FINE_FULL_OPEN_BUDGET if port_template_kind == 'full_open' else FINE_PARTIAL_BUDGET
        fine_budget = default_fine if fine_max_cells is None else _validate_positive_int(
            fine_max_cells, 'fine_max_cells', minimum=max(24, math.prod(coarse)))
        fine = _refine_grid_counts(
            coarse, lengths, D_h, ports, port_wall_refine=use_pwr, fine_budget=fine_budget,
        )

    if use_pwr:
        pwr_check = inspect_port_wall_refine(lengths, coarse, ports)

    return {
        'tier': tier,
        'coarse_grid': coarse,
        'fine_grid': fine,
        'coarse_cells': int(math.prod(coarse)),
        'fine_cells': int(math.prod(fine)),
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
    if df_mode not in ('cfd_smooth', 'experimental'):
        raise ValueError(f'unsupported df_mode: {df_mode!r}')
    if not (math.isfinite(case.T_in_h) and math.isfinite(case.T_in_c) and case.T_in_h > case.T_in_c):
        raise ValueError(
            f'condition {case.case}: hot inlet temperature ({case.T_in_h} K) must exceed '
            f'cold inlet temperature ({case.T_in_c} K)'
        )
    if not (math.isfinite(case.mdot_h) and case.mdot_h > 0 and math.isfinite(case.mdot_c) and case.mdot_c > 0):
        raise ValueError(f'condition {case.case}: prescribed mass flows must be finite and positive')

    template = normalize_port_template(port_template)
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


def _extract_metric(metrics: Mapping[str, Any], name: str) -> float:
    item = metrics.get(name)
    if item is None or item.status != 'available' or item.value is None or not math.isfinite(item.value):
        reason = 'missing' if item is None else f'{item.status}: {item.reason}'
        raise ValueError(f'3D metric {name} unavailable ({reason})')
    return float(item.value)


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


def detect_transfer_and_extrapolation_flags(
    field_metadata: Mapping[str, Any],
    qualification: Mapping[str, Any],
    claims: Mapping[str, Any],
    acceptance: Mapping[str, Any],
) -> dict[str, Any]:
    """Detect transfer, extrapolation, and research-exception flags from recorded 3D evidence."""
    transfer_flags: list[str] = []
    transfer_sources: list[dict[str, Any]] = []
    extrapolation_flags: list[str] = []
    exceptions_used: list[str] = []

    params = field_metadata.get('parameters') or {}
    df_app = params.get('df_application') or {}
    df_meta = field_metadata.get('df_metadata') or {}
    drag_sources: dict[str, Any] = {}
    if isinstance(df_app, Mapping):
        for side, entry in df_app.items():
            if not isinstance(entry, Mapping):
                continue
            drag_sources[side] = {
                key: entry[key]
                for key in ('campaign', 'scope', 'application_scope', 'transfer_policy',
                            'geometry_application', 'scale_K', 'scale_F', 'extrapolated')
                if key in entry
            }
            policy = entry.get('transfer_policy')
            if policy:
                transfer_flags.append(f'{side}:transfer_policy={policy}')
                transfer_sources.append({
                    'side': side,
                    'transfer_policy': policy,
                    'campaign': entry.get('campaign'),
                    'scope': entry.get('scope'),
                })
            for flag_key in ('size_transfer', 'port_transfer', 'geometry_extrapolation'):
                if entry.get(flag_key):
                    transfer_flags.append(f'{side}:{flag_key}')
                    transfer_sources.append({
                        'side': side,
                        'flag': flag_key,
                        'campaign': entry.get('campaign'),
                        'scope': entry.get('scope'),
                    })
            if entry.get('extrapolated') is True:
                extrapolation_flags.append(f'{side}:df_velocity_extrapolated')

    if isinstance(df_meta, Mapping) and df_meta.get('transfer_policy'):
        policy = df_meta['transfer_policy']
        flag = f'df_metadata:transfer_policy={policy}'
        if flag not in transfer_flags:
            transfer_flags.append(flag)

    if claims.get('extrapolated') is True:
        for row in claims.get('ranges', ()):
            if row.get('extrapolated'):
                extrapolation_flags.append(
                    f"{row['group']}:{row['side']}:{'/'.join(row['source'])}:{row['status']}"
                )

    corner = acceptance.get('low_re_corners')
    low_re_heat_share: dict[str, float | None] = {'A': None, 'B': None}
    if isinstance(corner, Mapping):
        sides = corner.get('sides') or {}
        for side in ('A', 'B'):
            if side in sides and 'heat_share' in sides[side]:
                low_re_heat_share[side] = float(sides[side]['heat_share'])
        if corner.get('passed') is True and acceptance.get('strict_passed') is False:
            exceptions_used.append('low_re_corners')

    if acceptance.get('nu_re_extrapolated') is True and not exceptions_used:
        exceptions_used.append('nu_re_extrapolation')

    design_eligible = qualification.get('design', {}).get('eligible') is True
    strict_opt_passed = qualification.get('optimization', {}).get('passed') is True
    research_admitted = acceptance.get('passed') is True

    # Under Decision 3=B, only user-approved exceptions (in PR 2a: 2a-A low_re_corners <= limit)
    # may admit a result to the exploration track. Unapproved transfer flags or unapproved
    # qualification rejections remain unapproved.
    unapproved_rejects: list[str] = []
    if not research_admitted:
        opt_reasons = list(qualification.get('optimization', {}).get('reasons', ()))
        if isinstance(corner, Mapping) and corner.get('reasons'):
            unapproved_rejects.extend(str(r) for r in corner['reasons'])
        elif opt_reasons:
            unapproved_rejects.extend(str(r) for r in opt_reasons)
        else:
            unapproved_rejects.append('research_admission_rejected')
    if transfer_flags:
        unapproved_rejects.extend(f'unapproved_transfer:{f}' for f in transfer_flags)

    formal_eligible = (
        design_eligible
        and strict_opt_passed
        and not transfer_flags
        and not extrapolation_flags
        and not exceptions_used
    )
    exploration_eligible = (
        not formal_eligible
        and research_admitted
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
    control: RunControl | None = None,
    artifact_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Prepare, solve, and evaluate one 3D condition while conserving prescribed mass flows."""
    control = RunControl() if control is None else control
    control.check_cancelled()
    low_re_corner_settings(allow_low_re_corners, max_low_re_heat_share)

    config = build_3d_config(
        design, case, grid=grid, port_template=port_template,
        port_wall_refine=port_wall_refine, k_s=k_s, df_mode=df_mode,
    )
    case_id = str(uuid4())
    stage = 'prepare'
    t_input_ready_start = perf_counter()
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
        )
        claims = claim_fields(
            'bo_condition', qualification,
            applicability_evidence=field_result.metadata.get('applicability_evidence'),
            study_acceptance=acceptance,
        )
        metrics_map = {
            'Q_hot_W': _extract_metric(performance.metrics, 'Q'),
            'Q_cold_uptake_W': -_extract_metric(performance.metrics, 'Q_B'),
            'dP_hot_Pa': _extract_metric(performance.metrics, 'dP_A'),
            'dP_cold_Pa': _extract_metric(performance.metrics, 'dP_B'),
            'T_out_hot_K': _extract_metric(performance.metrics, 'T_out_A'),
            'T_out_cold_K': _extract_metric(performance.metrics, 'T_out_B'),
            'mass_flow_A_kg_s': _extract_metric(performance.metrics, 'mass_flow_A'),
            'mass_flow_B_kg_s': _extract_metric(performance.metrics, 'mass_flow_B'),
        }
        metrics_map['dP_hot_frac'] = metrics_map['dP_hot_Pa'] / float(case.P_in_h)
        metrics_map['dP_cold_frac'] = metrics_map['dP_cold_Pa'] / float(case.P_in_c)
        energy_metric = performance.metrics.get('energy_imbalance_rel')
        energy_imbalance_rel = (
            float(energy_metric.value)
            if energy_metric is not None and energy_metric.status == 'available'
            and energy_metric.value is not None and math.isfinite(energy_metric.value)
            else None
        )
        converged = (
            field_result.run_status.get('execution') == 'completed'
            and field_result.run_status.get('converged') is True
        )
        constraints = _evaluate_constraints(case, metrics_map, converged)
        eligibility = detect_transfer_and_extrapolation_flags(
            field_result.metadata, qualification, claims, acceptance,
        )
        t_post = perf_counter() - t2
        t_input_ready = perf_counter() - t_input_ready_start
    except (CancelledError, OSError):
        raise
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        return {
            'case': case.case,
            'hot_fluid': case.hot_fluid,
            'cold_fluid': case.cold_fluid,
            'status': 'failed',
            'stage': stage,
            'failure_kind': _failure_kind_for(stage, exc),
            'reason': f'{type(exc).__name__}: {exc}',
            'case_id': case_id,
            'result_id': None,
            'grid': {'Nx': grid[0], 'Ny': grid[1], 'Nz': grid[2], 'port_wall_refine': bool(port_wall_refine)},
            'df_mode': df_mode,
            'ports': {'A': asdict(config.bc_A), 'B': asdict(config.bc_B)},
            'timings_s': {'input_ready_s': perf_counter() - t_input_ready_start},
            'metrics': None,
            'constraints': {'passed': False, 'converged': False, 'worst_margin_norm': None,
                            'violations': [f'{stage}_failed: {exc}']},
            'eligibility': {
                'design_eligible': False, 'strict_optimization_passed': False,
                'research_admitted': False, 'formal_eligible': False, 'exploration_eligible': False,
                'exceptions_used': [], 'transfer_flags': [], 'transfer_sources': [],
                'extrapolation_flags': [], 'unapproved_rejects': [f'{stage}_failed'],
                'low_re_heat_share': {'A': None, 'B': None}, 'drag_sources': {},
            },
            'claims': None,
            'experimental_validation': EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED,
        }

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
        'metrics': {
            **{key: _json_safe_float(val) for key, val in metrics_map.items()},
            'energy_imbalance_rel': _json_safe_float(energy_imbalance_rel),
        },
        'constraints': constraints,
        'qualification': {
            'design_status': qualification['design']['status'],
            'design_eligible': qualification['design']['eligible'],
            'design_reasons': list(qualification['design']['reasons']),
            'optimization_status': qualification['optimization']['status'],
            'optimization_passed': qualification['optimization']['passed'],
            'optimization_reasons': list(qualification['optimization']['reasons']),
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
                or not coarse.get('metrics') or not fine.get('metrics')):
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
            'within_tolerance': case_max <= rel_tol,
            'max_rel_diff': case_max,
            'rel_diffs': diffs,
        })

    within_tol = all_comparable and bool(per_case) and all(row['within_tolerance'] for row in per_case)
    return {
        'tolerance_rel': rel_tol,
        'comparable': all_comparable and bool(per_case),
        'within_tolerance': within_tol,
        'max_rel_diff': max_rel_diff if all_comparable and per_case else None,
        'limiting_metric': limiting_metric,
        'limiting_case': limiting_case,
        'per_case': per_case,
    }


def summarize_stage_conditions(conditions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate constraints, eligibility, exceptions, and timings across all conditions of one stage."""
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

    formal_eligible = (
        constraints_passed
        and design_eligible
        and all(row['eligibility']['formal_eligible'] for row in conditions)
        and not exceptions
        and not transfer_flags
        and not extrapolation_flags
    )
    exploration_eligible = (
        constraints_passed
        and not formal_eligible
        and research_admitted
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
        'unapproved_rejects': unapproved_rejects,
        'low_re_heat_share_max': low_re_max,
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
    control: RunControl | None = None,
    artifact_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run coarse 3D verification on top-K candidates, rerank, and fine-grid check the shortlist."""
    t_total_start = perf_counter()
    validate_design_cases(cases)
    if df_mode not in ('cfd_smooth', 'experimental'):
        raise ValueError(f'unsupported df_mode: {df_mode!r}')
    if type(fine_check) is not bool:
        raise ValueError('fine_check must be a boolean')
    if max_fine_checks is not None:
        _validate_positive_int(max_fine_checks, 'max_fine_checks', minimum=1)
    if isinstance(fine_metric_tol, bool) or not isinstance(fine_metric_tol, (int, float)) or fine_metric_tol <= 0:
        raise ValueError('fine_metric_tol must be finite and positive')
    low_re_corner_settings(allow_low_re_corners, max_low_re_heat_share)
    template = normalize_port_template(port_template)
    control = RunControl() if control is None else control
    control.check_cancelled()

    shortlist_input = select_top_k_candidates(designs, top_k=top_k)
    policy = {
        'top_k': top_k,
        'df_mode': df_mode,
        'port_template': template,
        'port_wall_refine': port_wall_refine,
        'fine_check': fine_check,
        'fine_metric_tol': float(fine_metric_tol),
        'allow_low_re_corners': allow_low_re_corners,
        'max_low_re_heat_share': float(max_low_re_heat_share),
        'rho_s_kg_m3': float(rho_s),
        'k_s_W_mK': float(k_s),
    }

    if not shortlist_input:
        return {
            'format': VERIFICATION_FORMAT,
            'status': 'no_feasible_candidates',
            'policy': policy,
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
        grid_plan = select_verification_grids(
            L_dom, H_dom, Lz, D_h, ports,
            port_template_kind=template['kind'],
            port_wall_refine=port_wall_refine,
            coarse_grid=coarse_grid,
            fine_grid=fine_grid,
            coarse_max_cells=coarse_max_cells,
            fine_max_cells=fine_max_cells,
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
                'fine_grid': list(grid_plan['fine_grid']),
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
            '_fine_grid': grid_plan['fine_grid'],
            '_use_pwr': grid_plan['port_wall_refine'],
        })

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
        has_unchecked_formal = lambda idx: any(
            item['coarse_summary']['formal_eligible'] for item in shortlisted[idx + 1:]
        )

        for idx, entry in enumerate(shortlisted):
            if max_fine_checks is not None and checks_done >= max_fine_checks:
                unchecked_remaining = True
                entry['fine_check_status'] = 'not_checked_budget'
                continue
            control.check_cancelled()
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
                    control=control,
                    artifact_dir=case_dir,
                ))

            fine_summary = summarize_stage_conditions(fine_conditions)
            comparison = compare_coarse_fine_metrics(
                entry['coarse_conditions'], fine_conditions, rel_tol=fine_metric_tol,
            )
            entry['fine_conditions'] = fine_conditions
            entry['fine_summary'] = fine_summary
            entry['fine_vs_coarse'] = comparison

            coarse_s = entry['coarse_summary']
            flip_reasons: list[str] = []
            if not fine_summary['constraints_passed']:
                flip_reasons.append('constraint_flip_on_fine_grid')
            if coarse_s['formal_eligible'] and not fine_summary['formal_eligible']:
                flip_reasons.append('formal_eligibility_flip_on_fine_grid')
            if not (fine_summary['formal_eligible'] or fine_summary['exploration_eligible']):
                flip_reasons.append('eligibility_rejected_on_fine_grid')
            if not comparison['within_tolerance']:
                flip_reasons.append(
                    f"fine_grid_diff_exceeds_{fine_metric_tol * 100:.2g}pct"
                    f"({comparison['limiting_metric']}={comparison['max_rel_diff']})"
                )
            entry['fine_flip_reasons'] = flip_reasons

            if (fine_summary['formal_eligible']
                    and comparison['within_tolerance']
                    and not flip_reasons):
                entry['fine_check_status'] = 'passed_formal'
                entry['track'] = 'formal'
                recommended_entry = entry
                recommendation_track = 'formal'
                break

            # A candidate can pass fine check as exploration only if it had no constraint flip,
            # no grid sensitivity exceedance, and passed fine-grid research admission with only
            # user-approved exceptions (no formal->exploration silent downgrade without recording flip).
            if (fine_summary['exploration_eligible']
                    and comparison['within_tolerance']
                    and fine_summary['constraints_passed']
                    and not coarse_s['formal_eligible']):
                entry['fine_check_status'] = 'passed_exploration'
                entry['track'] = 'exploration'
                if best_exploration is None:
                    best_exploration = entry
                if not has_unchecked_formal(idx):
                    break
            elif (fine_summary['exploration_eligible']
                  and comparison['within_tolerance']
                  and fine_summary['constraints_passed']
                  and coarse_s['formal_eligible']):
                # Formal candidate downgraded to exploration on fine grid: record the formal flip,
                # keep as exploration fallback only if no formal candidate passes.
                entry['fine_check_status'] = 'flipped_formal_to_exploration'
                entry['track'] = 'exploration'
                if best_exploration is None:
                    best_exploration = entry
            else:
                entry['fine_check_status'] = 'flipped'
                entry['track'] = 'none'

        if recommended_entry is None:
            if best_exploration is not None:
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
            'fine_max_rel_diff': recommended_entry['fine_vs_coarse']['max_rel_diff'],
            'physical_validation': EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED,
        }

    return {
        'format': VERIFICATION_FORMAT,
        'status': 'completed',
        'policy': policy,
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
    """Measure at least three grid levels for a port layout and compare each to the finest level."""
    if len(grids) < 3:
        raise ValueError('measure_three_grid_levels requires at least 3 grid levels')
    validated = [_validate_grid_tuple(g, f'grids[{i}]') for i, g in enumerate(grids)]
    ordered = sorted(
        (g for g in validated if g is not None),
        key=lambda g: (math.prod(g), g),
    )
    levels = []
    for grid in ordered:
        result = evaluate_3d_condition(
            design, case, grid=grid, port_template=port_template,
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
        'port_template': normalize_port_template(port_template),
        'port_wall_refine': bool(port_wall_refine),
        'df_mode': df_mode,
        'levels': levels,
    }
