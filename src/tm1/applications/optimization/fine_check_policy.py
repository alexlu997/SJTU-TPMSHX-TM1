from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
import math
from pathlib import Path
from typing import Any

import numpy as np

from tm1.data_types.compute_config import ComputeConfig, validate_fixed_port_grid
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.data_types.portable_data import mutable_data
from tm1.file_io.case_io import _read_case_manifest, load_case
from tm1.postprocess.research_admission import DEFAULT_MAX_LOW_RE_HEAT_SHARE
from tm1.postprocess.verification_policy import (
    FINE_DP_METRIC_TOL,
    FINE_METRIC_TOL,
    detect_transfer_and_extrapolation_flags,
    validate_fine_dp_metric_tol,
    validate_fine_metric_tol,
    validate_parametric_research_policy,
    validate_strict_refinement,
)

from .multi_condition import ConditionInput, saved_condition_config
from .parametric_rounding import (
    ROUNDING_RULES_SPEC,
    _round_paired_ports_edges_mm as _round_paired_ports_edges_mm,
    _round_single_port_edges_mm as _round_single_port_edges_mm,
    round_parametric_geometry_details,
)
from .parametric_space import (
    DEFAULT_MIN_CELLS_PER_AXIS,
    DEFAULT_MIN_PORT_WIDTH_M,
    ParametricSpace,
    normalize_parametric_port_template,
)
from .pareto_metrics import DEFAULT_K_FINE

PARAMETRIC_OPTIMIZATION_FORMAT = 'optimization_parametric_v1'

DEFAULT_FAILURE_EXCLUSION_RADIUS = 0.02
DEFAULT_CONSECUTIVE_FAILURE_STOP = 5
DEFAULT_POOL_GLOBAL = 2048
DEFAULT_POOL_LOCAL = 512
DEFAULT_POOL_MAX_GLOBAL = 16384
FINE_CHECK_FORMAT = 'parametric_fine_check_v1'
DEFERRAL_FORMAT = 'parametric_fine_check_deferral_v1'
FINE_CHECK_WATER_SUBCOOLING_TIER_K = 15.0
FINE_CHECK_WATER_PROP_BIAS_FLOOR_K = 6.0
DEFAULT_MAX_EXTRA_AFTER_FLIPS = 2
MAX_K_FINE = 3
MAX_EXTRA_AFTER_FLIPS = 2
MAX_AUTO_FINE_CHECKS = MAX_K_FINE + MAX_EXTRA_AFTER_FLIPS
DEFAULT_FINE_MAX_CELLS = 72000

_NON_FATAL_PHYSICAL_STAGES = frozenset({
    'prepare',
    'solve',
    'validate_result',
    'postprocess',
    'qualification',
    'comparison',
})
_NORMAL_PHYSICAL_BATCH_FAILURE_REASON = 'One or more conditions failed; no aggregate objectives'
_NON_FATAL_PHYSICAL_EXCEPTION_NAMES = frozenset({
    'ValueError',
    'ArithmeticError',
    'FloatingPointError',
    'OverflowError',
    'ZeroDivisionError',
    'RuntimeError',
    '_Unconverged',
    'ChokedFlowError',
    'WaterStateError',
    'QuickDesignWaterFieldError',
    'QuickDesignDragVelocityError',
    'InvalidGeometryError',
    'StateError',
})

def _reason_exception_is_fatal(reason: Any) -> bool:
    if not isinstance(reason, str) or ':' not in reason:
        return True
    exc_name = reason.split(':', 1)[0].strip()
    if not exc_name or not exc_name.isidentifier():
        return True
    return exc_name not in _NON_FATAL_PHYSICAL_EXCEPTION_NAMES

def _is_fatal_batch_condition_row(cond_row: Mapping[str, Any]) -> bool:
    if cond_row.get('status') != 'failed':
        return False
    if cond_row.get('stage') not in _NON_FATAL_PHYSICAL_STAGES:
        return True
    return _reason_exception_is_fatal(cond_row.get('reason'))

def _batch_has_fatal_failure(batch: Mapping[str, Any]) -> bool:
    if any(
        isinstance(row, Mapping) and _is_fatal_batch_condition_row(row)
        for row in batch.get('conditions', ())
    ):
        return True
    if batch.get('status') == 'failed':
        if batch.get('baseline_files') is None and batch.get('reason') != _NORMAL_PHYSICAL_BATCH_FAILURE_REASON:
            return True
    return False

def _outside_saved_search(search_directory: Path, output_dir: str | Path, message: str) -> Path:
    destination = Path(output_dir).resolve()
    if any(parent.exists() and parent.samefile(search_directory)
           for parent in (destination, *destination.parents)):
        raise ValueError(message)
    return destination

def _saved_conditions(frozen: Mapping[str, Any]) -> list[ConditionInput]:
    return [
        (
            row['condition_id'],
            saved_condition_config(row),
            float(row['mass_flow_A_kg_s']),
            float(row['mass_flow_B_kg_s']),
        )
        for row in frozen['conditions']
    ]

def _extract_space_kwargs(frozen: Mapping[str, Any]) -> dict[str, Any]:
    sp = frozen['parametric_space']
    return {
        'variables': tuple(sp['variables']),
        'bounds': tuple((float(pair[0]), float(pair[1])) for pair in sp['bounds']),
        'port_template': deepcopy(sp['port_template']),
        'arrangement': str(sp['arrangement']),
        'min_cells_per_axis': int(sp.get('min_cells_per_axis', DEFAULT_MIN_CELLS_PER_AXIS)),
        'min_port_width_m': float(sp.get('min_port_width_m', DEFAULT_MIN_PORT_WIDTH_M)),
    }

def _validate_saved_parametric_policy(data: Mapping[str, Any], label: str) -> None:
    if data.get('format') != PARAMETRIC_OPTIMIZATION_FORMAT:
        raise ValueError(f'{label}: expected format {PARAMETRIC_OPTIMIZATION_FORMAT!r}')
    if data.get('allow_nu_re_extrapolation', False) is not False:
        raise ValueError(f'{label}: allow_nu_re_extrapolation is forbidden on the parametric path')
    if 'failure_exclusion_radius' in data:
        rad = data.get('failure_exclusion_radius')
        if isinstance(rad, bool) or not isinstance(rad, (int, float)) or float(rad) != DEFAULT_FAILURE_EXCLUSION_RADIUS:
            raise ValueError(
                f'{label}: failure_exclusion_radius is locked at {DEFAULT_FAILURE_EXCLUSION_RADIUS}, got {rad!r}'
            )
    if 'max_consecutive_failures' in data:
        k_stop = data.get('max_consecutive_failures')
        if type(k_stop) is not int or k_stop != DEFAULT_CONSECUTIVE_FAILURE_STOP:
            raise ValueError(
                f'{label}: max_consecutive_failures is locked at {DEFAULT_CONSECUTIVE_FAILURE_STOP}, got {k_stop!r}'
            )
    space_doc = data.get('parametric_space')
    if not isinstance(space_doc, Mapping):
        raise ValueError(f'{label}: missing parametric_space')
    if space_doc.get('allow_nu_re_extrapolation', False) is not False:
        raise ValueError(f'{label}: parametric_space.allow_nu_re_extrapolation is forbidden')
    req_doc = data.get('parametric_requirements')
    if not isinstance(req_doc, Mapping):
        raise ValueError(f'{label}: missing parametric_requirements')
    if 'allow_nu_re_extrapolation' in req_doc:
        raise ValueError(f'{label}: parametric_requirements must not include allow_nu_re_extrapolation')
    required_policy_keys = (
        'allow_low_re_corners',
        'max_low_re_heat_share',
        'allow_df_speed_admission',
        'allow_calibration_transfer',
    )
    for key in required_policy_keys:
        if key not in data:
            raise ValueError(f'{label}: missing top-level policy key {key!r}')
        if key not in space_doc:
            raise ValueError(f'{label}: missing parametric_space policy key {key!r}')
    top_policy = validate_parametric_research_policy(
        data['allow_low_re_corners'],
        data['max_low_re_heat_share'],
        allow_nu_re_extrapolation=data.get('allow_nu_re_extrapolation', False),
        allow_df_speed_admission=data['allow_df_speed_admission'],
        allow_calibration_transfer=data['allow_calibration_transfer'],
    )
    space_policy = validate_parametric_research_policy(
        space_doc['allow_low_re_corners'],
        space_doc['max_low_re_heat_share'],
        allow_nu_re_extrapolation=space_doc.get('allow_nu_re_extrapolation', False),
        allow_df_speed_admission=space_doc['allow_df_speed_admission'],
        allow_calibration_transfer=space_doc['allow_calibration_transfer'],
    )
    if top_policy != space_policy:
        raise ValueError(f'{label}: top-level research policy conflicts with parametric_space policy')

POINT_VERIFICATION_STATUSES = (
    'pending_fine_check',
    'passed_formal',
    'passed_exploration',
    'flipped',
    'fine_failed_physical',
    'fine_missing_or_corrupt',
)
_CHECKED_POINT_STATUSES = frozenset({
    'passed_formal',
    'passed_exploration',
    'flipped',
    'fine_failed_physical',
})
_ELIMINATED_POINT_STATUSES = frozenset({
    'flipped',
    'fine_failed_physical',
})
VERIFICATION_COVERAGES = ('none', 'partial', 'complete')
RECOMMENDATION_TRACKS = (
    'formal',
    'exploration',
    'not_final_checked',
    'pending_fine_check',
    'none',
)
RECOMMENDATION_LABELS_ZH = {
    'formal': '正式推荐',
    'exploration': '探索推荐（含已批准研究例外）',
    'not_final_checked': '未完成细网终验',
    'pending_fine_check': '待细网终验',
    'none': '无推荐',
}
VERIFIED_PARETO_SCOPE = 'checked_subset_only'

_ALLOWED_FINE_CHECK_CONFIG_KEYS = frozenset({
    'enabled',
    'k_fine',
    'max_extra_after_flips',
    'max_fine_checks',
    'fine_grid',
    'fine_fixed_port_x_cells',
    'fine_metric_tol',
    'fine_dp_metric_tol',
})

_VERIFIED_FIXED_PORT_FINE_GRIDS: dict[
    tuple[tuple[int, int, int], tuple[int, ...]],
    tuple[tuple[int, int, int], tuple[int, ...]],
] = {
    ((52, 24, 9), (2, 12, 24, 12, 2)): ((104, 32, 18), (4, 24, 48, 24, 4)),
    ((48, 22, 10), (2, 11, 22, 11, 2)): ((96, 40, 18), (4, 22, 44, 22, 4)),
}

class FineCheckEvidenceError(ValueError):

    status = 'fine_missing_or_corrupt'

class StaleRecommendationError(RuntimeError):
    pass

class FineCheckBudgetConflictError(ValueError):
    pass

def default_fine_check_config(*, enabled: bool = True) -> dict[str, Any]:
    if type(enabled) is not bool:
        raise ValueError('enabled must be a boolean')
    return {
        'enabled': enabled,
        'k_fine': DEFAULT_K_FINE,
        'max_extra_after_flips': DEFAULT_MAX_EXTRA_AFTER_FLIPS,
        'max_fine_checks': DEFAULT_K_FINE + DEFAULT_MAX_EXTRA_AFTER_FLIPS,
        'fine_grid': None,
        'fine_fixed_port_x_cells': None,
        'fine_metric_tol': FINE_METRIC_TOL,
        'fine_dp_metric_tol': FINE_DP_METRIC_TOL,
    }

def _validate_int_tuple(raw: Any, length: int, name: str, *, minimum: int) -> tuple[int, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) != length:
        raise ValueError(f'{name} must be a sequence of {length} integers >= {minimum}')
    vals: list[int] = []
    for item in raw:
        reject_boolean(item)
        if type(item) is not int or item < minimum:
            raise ValueError(f'{name} must contain integers >= {minimum}, got {raw!r}')
        vals.append(item)
    return tuple(vals)

def normalize_fine_check_config(raw: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError('fine_check must be a mapping or None')
    extra = set(raw) - _ALLOWED_FINE_CHECK_CONFIG_KEYS
    if extra:
        raise ValueError(f'unsupported fine_check keys: {sorted(extra)}')
    enabled = raw.get('enabled', True)
    if type(enabled) is not bool:
        raise ValueError('fine_check.enabled must be a boolean')
    k_fine = raw.get('k_fine', DEFAULT_K_FINE)
    reject_boolean(k_fine)
    if type(k_fine) is not int or not 1 <= k_fine <= MAX_K_FINE:
        raise ValueError(
            f'fine_check.k_fine must be an integer in [1, {MAX_K_FINE}], got {k_fine!r}'
        )
    max_extra = raw.get('max_extra_after_flips', DEFAULT_MAX_EXTRA_AFTER_FLIPS)
    reject_boolean(max_extra)
    if type(max_extra) is not int or not 0 <= max_extra <= MAX_EXTRA_AFTER_FLIPS:
        raise ValueError(
            f'fine_check.max_extra_after_flips must be an integer in [0, {MAX_EXTRA_AFTER_FLIPS}], '
            f'got {max_extra!r}'
        )
    max_checks = k_fine + max_extra
    if max_checks > MAX_AUTO_FINE_CHECKS:
        raise ValueError(
            f'fine_check automatic budget {max_checks} exceeds limit {MAX_AUTO_FINE_CHECKS}'
        )
    if 'max_fine_checks' in raw:
        raw_max = raw['max_fine_checks']
        reject_boolean(raw_max)
        if type(raw_max) is not int or raw_max != max_checks:
            raise ValueError(
                f'fine_check.max_fine_checks ({raw_max!r}) must equal k_fine + max_extra_after_flips ({max_checks})'
            )
    tol = validate_fine_metric_tol(raw.get('fine_metric_tol', FINE_METRIC_TOL))
    dp_tol = validate_fine_dp_metric_tol(raw.get('fine_dp_metric_tol', FINE_DP_METRIC_TOL))
    fine_grid = _validate_int_tuple(raw.get('fine_grid'), 3, 'fine_grid', minimum=3)
    fine_fixed = _validate_int_tuple(
        raw.get('fine_fixed_port_x_cells'), 5, 'fine_fixed_port_x_cells', minimum=2,
    )
    if fine_fixed is not None and fine_grid is None:
        raise ValueError('fine_fixed_port_x_cells requires an explicit fine_grid')
    if fine_fixed is not None and fine_grid is not None:
        validate_fixed_port_grid(fine_fixed, nx=fine_grid[0], is_3d=True, port_wall_refine=False)
    return {
        'enabled': enabled,
        'k_fine': k_fine,
        'max_extra_after_flips': max_extra,
        'max_fine_checks': max_checks,
        'fine_grid': list(fine_grid) if fine_grid is not None else None,
        'fine_fixed_port_x_cells': list(fine_fixed) if fine_fixed is not None else None,
        'fine_metric_tol': tol,
        'fine_dp_metric_tol': dp_tol,
    }

def _scale_fixed_port_segments(coarse_segs: tuple[int, ...], fine_nx: int) -> tuple[int, ...]:
    coarse_nx = sum(coarse_segs)
    if fine_nx <= coarse_nx:
        raise ValueError(f'fine Nx ({fine_nx}) must exceed coarse Nx ({coarse_nx})')
    if fine_nx % coarse_nx == 0:
        factor = fine_nx // coarse_nx
        scaled = tuple(s * factor for s in coarse_segs)
        validate_fixed_port_grid(scaled, nx=fine_nx, is_3d=True, port_wall_refine=False)
        return scaled
    ratio = fine_nx / coarse_nx
    raw = [s * ratio for s in coarse_segs]
    floors = [max(2, s, int(math.floor(v))) for s, v in zip(coarse_segs, raw)]
    diff = fine_nx - sum(floors)
    if diff < 0:
        raise ValueError(
            f'cannot scale coarse fixed_port_x_cells {coarse_segs} monotonically to fine Nx={fine_nx}'
        )
    if diff > 0:
        order = sorted(range(5), key=lambda i: (-(raw[i] - floors[i]), i))
        for k in range(diff):
            floors[order[k % 5]] += 1
    scaled = tuple(floors)
    validate_fixed_port_grid(scaled, nx=fine_nx, is_3d=True, port_wall_refine=False)
    return scaled

def resolve_parametric_fine_grid(
    space: ParametricSpace,
    *,
    fine_grid: Sequence[int] | None = None,
    fine_fixed_port_x_cells: Sequence[int] | None = None,
) -> tuple[tuple[int, int, int], tuple[int, ...] | None]:
    c_grid = space.coarse_grid
    c_fixed = space.base_config.flags.fixed_port_x_cells
    explicit_grid = _validate_int_tuple(fine_grid, 3, 'fine_grid', minimum=3)
    explicit_fixed = _validate_int_tuple(
        fine_fixed_port_x_cells, 5, 'fine_fixed_port_x_cells', minimum=2,
    )
    if c_fixed is None and explicit_fixed is not None:
        raise ValueError('fine_fixed_port_x_cells is valid only when the coarse study uses fixed_port_x_cells')
    if explicit_fixed is not None and explicit_grid is None:
        raise ValueError('fine_fixed_port_x_cells requires an explicit fine_grid')

    if explicit_grid is not None:
        f_grid = (explicit_grid[0], explicit_grid[1], explicit_grid[2])
        validate_strict_refinement(c_grid, f_grid)
        if c_fixed is not None:
            if explicit_fixed is not None:
                validate_fixed_port_grid(explicit_fixed, nx=f_grid[0], is_3d=True, port_wall_refine=False)
                if any(f_seg < c_seg for f_seg, c_seg in zip(explicit_fixed, c_fixed)):
                    raise ValueError(
                        f'fine_fixed_port_x_cells {explicit_fixed} must not coarsen any segment of {c_fixed}'
                    )
                return f_grid, explicit_fixed
            return f_grid, _scale_fixed_port_segments(c_fixed, f_grid[0])
        return f_grid, None

    if c_fixed is not None:
        verified = _VERIFIED_FIXED_PORT_FINE_GRIDS.get((c_grid, c_fixed))
        if verified is not None:
            validate_strict_refinement(c_grid, verified[0])
            validate_fixed_port_grid(verified[1], nx=verified[0][0], is_3d=True, port_wall_refine=False)
            return verified
        f_fixed = tuple(2 * s for s in c_fixed)
        f_nx = sum(f_fixed)
        if math.prod(c_grid) * 8 <= DEFAULT_FINE_MAX_CELLS:
            f_grid = (f_nx, 2 * c_grid[1], 2 * c_grid[2])
        else:
            rem = max(1.0, DEFAULT_FINE_MAX_CELLS / max(f_nx, 1))
            yz_scale = min(2.0, math.sqrt(rem / max(c_grid[1] * c_grid[2], 1)))
            f_grid = (
                f_nx,
                max(c_grid[1] + 1, int(round(c_grid[1] * yz_scale))),
                max(c_grid[2] + 1, int(round(c_grid[2] * yz_scale))),
            )
        validate_strict_refinement(c_grid, f_grid)
        validate_fixed_port_grid(f_fixed, nx=f_grid[0], is_3d=True, port_wall_refine=False)
        return f_grid, f_fixed

    if math.prod(c_grid) * 8 <= DEFAULT_FINE_MAX_CELLS:
        f_grid = (2 * c_grid[0], 2 * c_grid[1], 2 * c_grid[2])
    else:
        scale = min(2.0, (DEFAULT_FINE_MAX_CELLS / max(math.prod(c_grid), 1)) ** (1.0 / 3.0))
        f_grid = (
            max(c_grid[0] + 1, int(round(c_grid[0] * scale))),
            max(c_grid[1] + 1, int(round(c_grid[1] * scale))),
            max(c_grid[2] + 1, int(round(c_grid[2] * scale))),
        )
    validate_strict_refinement(c_grid, f_grid)
    return f_grid, None

def build_fine_condition_configs(
    space: ParametricSpace,
    x_decision: Sequence[float] | np.ndarray,
    fine_grid: tuple[int, int, int],
    fine_fixed_port_x_cells: tuple[int, ...] | None,
) -> list[ConditionInput]:
    validate_strict_refinement(space.coarse_grid, fine_grid)
    if fine_fixed_port_x_cells is not None:
        validate_fixed_port_grid(
            fine_fixed_port_x_cells, nx=fine_grid[0], is_3d=True, port_wall_refine=False,
        )
    coarse_inputs = space.build_condition_configs(x_decision)
    fine_inputs: list[ConditionInput] = []
    for cid, cfg, mdot_a, mdot_b in coarse_inputs:
        solver = replace(cfg.solver, Nx=fine_grid[0], Ny=fine_grid[1], Nz=fine_grid[2])
        flags = (
            replace(cfg.flags, fixed_port_x_cells=fine_fixed_port_x_cells)
            if fine_fixed_port_x_cells is not None
            else cfg.flags
        )
        fine_inputs.append((cid, replace(cfg, solver=solver, flags=flags), mdot_a, mdot_b))
    return fine_inputs


def _space_with_rounded_ports(
    space: ParametricSpace,
    rounding: Mapping[str, Any] | None,
) -> ParametricSpace:
    if not isinstance(rounding, Mapping):
        return space
    tpl = rounding.get('rounded_port_template')
    if not isinstance(tpl, Mapping):
        return space
    normalized = normalize_parametric_port_template(tpl)
    if normalized == space.port_template:
        return space
    return replace(space, port_template=normalized)

def round_parametric_design(
    space: ParametricSpace,
    x_decision: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    geom = round_parametric_geometry_details(space, x_decision)
    if not geom['ok']:
        return {
            'applied': True,
            'same_as_raw': False,
            'rules': deepcopy(ROUNDING_RULES_SPEC),
            'raw_x_decision': geom['raw_x_decision'],
            'rounded_x_decision': None,
            'raw_params': geom['raw_params'],
            'rounded_params': None,
            'raw_port_template': geom['raw_port_template'],
            'rounded_port_template': None,
            'raw_port_lengths_mm': geom['raw_port_lengths_mm'],
            'rounded_port_lengths_mm': None,
            'bound_clamped_variables': geom['bound_clamped_variables'],
            'analytic_feasible': False,
            'analytic_reasons': list(geom['reasons']),
        }

    raw_x = geom['raw_x_decision']
    raw_params = geom['raw_params']
    raw_tpl = geom['raw_port_template']
    rounded_x = geom['rounded_x_decision']
    assert rounded_x is not None
    try:
        normalized_tpl = normalize_parametric_port_template(geom['rounded_port_template'])
    except ValueError as exc:
        return {
            'applied': True,
            'same_as_raw': False,
            'rules': deepcopy(ROUNDING_RULES_SPEC),
            'raw_x_decision': raw_x,
            'rounded_x_decision': rounded_x,
            'raw_params': raw_params,
            'rounded_params': None,
            'raw_port_template': raw_tpl,
            'rounded_port_template': None,
            'raw_port_lengths_mm': geom['raw_port_lengths_mm'],
            'rounded_port_lengths_mm': geom['rounded_port_lengths_mm'],
            'bound_clamped_variables': geom['bound_clamped_variables'],
            'analytic_feasible': False,
            'analytic_reasons': [f'rounding_port_template_invalid:{exc}'],
        }

    rounded_space = (
        space if normalized_tpl == space.port_template else replace(space, port_template=normalized_tpl)
    )
    rounded_params = rounded_space.decode_decision(rounded_x)
    raw_bcs = space._build_bcs_for_params(raw_params)
    rounded_bcs = rounded_space._build_bcs_for_params(rounded_params)
    same_as_raw = all(a == b for a, b in zip(raw_x, rounded_x)) and (raw_bcs == rounded_bcs)
    analytic = rounded_space._check_raw_analytic_feasibility(rounded_x)
    return {
        'applied': True,
        'same_as_raw': same_as_raw,
        'rules': deepcopy(ROUNDING_RULES_SPEC),
        'raw_x_decision': raw_x,
        'rounded_x_decision': rounded_x,
        'raw_params': raw_params,
        'rounded_params': rounded_params,
        'raw_port_template': raw_tpl,
        'rounded_port_template': deepcopy(normalized_tpl),
        'raw_port_lengths_mm': geom['raw_port_lengths_mm'],
        'rounded_port_lengths_mm': geom['rounded_port_lengths_mm'],
        'bound_clamped_variables': geom['bound_clamped_variables'],
        'analytic_feasible': bool(analytic['feasible']),
        'analytic_reasons': list(analytic['reasons']),
    }

def _recompute_condition_eligibility(
    cond_row: Mapping[str, Any],
    label: str,
    *,
    policy: Mapping[str, Any],
    cfg_snap: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    elig = cond_row.get('eligibility')
    if isinstance(elig, Mapping):
        return mutable_data(elig)
    qual = cond_row.get('qualification')
    acc = cond_row.get('acceptance')
    claims = cond_row.get('claims')
    if isinstance(qual, Mapping) and isinstance(acc, Mapping) and isinstance(claims, Mapping):
        meta = cond_row.get('field_metadata') if isinstance(cond_row.get('field_metadata'), Mapping) else {}
        return detect_transfer_and_extrapolation_flags(
            meta, qual, claims, acc,
            max_low_re_heat_share_cap=float(policy.get('max_low_re_heat_share', DEFAULT_MAX_LOW_RE_HEAT_SHARE)),
            allow_low_re_within_margin=bool(policy.get('allow_low_re_corners', False)),
        )
    if cond_row.get('status') == 'failed':
        return {
            'design_eligible': False, 'strict_optimization_passed': False, 'research_admitted': False,
            'formal_eligible': False, 'exploration_eligible': False, 'exceptions_used': [],
            'transfer_flags': [], 'transfer_sources': [], 'extrapolation_flags': [],
            'unapproved_rejects': [str(cond_row.get('reason') or 'condition_failed')],
            'low_re_heat_share': {'A': None, 'B': None},
            'drag_sources': cond_row.get('drag_sources') or {},
        }
    raise FineCheckEvidenceError(f'{label}: missing condition eligibility evidence')


def verify_saved_condition_case(
    case_path: Path,
    expected_cfg: ComputeConfig,
    flow_a: float,
    flow_b: float,
    expected_case_id: str | None,
    *,
    label: str,
) -> tuple[Any, dict[str, Any]]:
    try:
        manifest = _read_case_manifest(case_path)
        payload = case_path.parent / manifest['hdf5']
        if not payload.is_file():
            raise FileNotFoundError(manifest['hdf5'])
        case = load_case(case_path)
    except Exception as exc:
        raise FineCheckEvidenceError(f'{label}: invalid saved case {case_path.name}: {exc}') from exc
    if expected_case_id and case.case_id != expected_case_id:
        raise FineCheckEvidenceError(f'{label}: saved case_id disagrees with batch.json')
    if case.grid.get('dimension') != 3:
        raise FineCheckEvidenceError(f'{label}: saved case dimension must be 3')
    resolved = mutable_data(case.config_snapshot)
    if not isinstance(resolved, dict) or not isinstance(resolved.get('flags'), dict):
        raise FineCheckEvidenceError(f'{label}: saved case config_snapshot is missing flags')
    resolved['flags'].pop('wall_refine_3d', None)
    ComputeConfig.from_dict(resolved, prepared_grid=True).validate()
    return case, resolved


