from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from time import monotonic, perf_counter, sleep
from typing import Any
from uuid import uuid4

import numpy as np

from tm1.data_types.compute_config import ComputeConfig, validate_fixed_port_grid
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.data_types.portable_data import mutable_data
from tm1.file_io.case_io import _read_case_manifest, load_case
from tm1.file_io.file_snapshot import copy_saved_file
from tm1.file_io.metrics_io import load_metrics
from tm1.file_io.output_lock import LockBusy, hold_lock
from tm1.file_io.text_file import write_text
from tm1.model_configs.model_parameters import load_model_parameters
from tm1.postprocess.research_admission import DEFAULT_MAX_LOW_RE_HEAT_SHARE
from tm1.postprocess.verification_policy import (
    BO_FINE_METRIC_NATIVE_SPECS,
    FINE_DP_METRIC_TOL,
    FINE_METRIC_TOL,
    PER_SIDE_ACCURACY_STATEMENT,
    bo_expected_metric_specs,
    check_fine_grid_flips,
    compare_coarse_fine_metrics,
    detect_transfer_and_extrapolation_flags,
    summarize_stage_conditions,
    validate_fine_dp_metric_tol,
    validate_fine_metric_tol,
    validate_parametric_research_policy,
    validate_strict_refinement,
)
from tm1.run_control.module_ports import RunControl
from tm1.run_control.paused_run import PausedRun

from .multi_condition import (
    ConditionInput,
    condition_worker_count,
    evaluate_compact_condition_batch,
    saved_condition_config,
    validate_condition_water_subcooling_margin,
    validate_water_margin_side_entry,
)
from .parametric_objectives import (
    evaluate_parametric_observation,
    validate_parametric_requirements,
)
from .parametric_rounding import (
    ROUNDING_RULES_SPEC,
    _round_paired_ports_edges_mm as _round_paired_ports_edges_mm,
    _round_single_port_edges_mm as _round_single_port_edges_mm,
    round_parametric_geometry_details,
)
from .parametric_space import (
    DEFAULT_MIN_CELLS_PER_AXIS,
    DEFAULT_MIN_PORT_WIDTH_M,
    LAYER1_PRESCREEN_VERSION,
    ParametricSpace,
    build_parametric_space,
    check_study_drag_basis_consistency,
    normalize_parametric_port_template,
    resolve_preparation_extrap_allow,
)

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
DEFAULT_K_FINE = 3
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

def _pareto_mask_max(values: np.ndarray) -> np.ndarray:
    n = values.shape[0]
    mask = np.all(np.isfinite(values), axis=1)
    for i in range(n):
        if not mask[i]:
            continue
        for j in range(n):
            if i == j or not mask[j]:
                continue
            if np.all(values[j] >= values[i]) and np.any(values[j] > values[i]):
                mask[i] = False
                break
    return mask

def _objective_matrix(rows: Sequence[Mapping[str, Any]], objective_mode: str, *, use_fine: bool) -> np.ndarray:
    n_obj = 2 if objective_mode == 'pareto_q_dp' else 1
    if not rows:
        return np.empty((0, n_obj), dtype=np.float64)
    vals: list[list[float]] = []
    for row in rows:
        obj = row['fine_objectives'] if use_fine else row['objectives']
        if not isinstance(obj, Mapping):
            vals.append([math.nan] * n_obj)
        elif objective_mode == 'pareto_q_dp':
            vals.append([float(obj['U']), -float(obj['R'])])
        elif objective_mode == 'min_mass':
            vals.append([-float(obj['core_mass_kg'])])
        elif objective_mode == 'min_volume':
            vals.append([-float(obj['envelope_volume_m3'])])
        else:
            raise ValueError(f'unsupported objective_mode: {objective_mode!r}')
    return np.asarray(vals, dtype=np.float64)

def _tie_key(row: Mapping[str, Any]) -> tuple[float, float, int]:
    obj = row['objectives']
    return (float(obj['core_mass_kg']), float(obj['envelope_volume_m3']), int(row['index']))

def select_representative_points(
    history: Sequence[Mapping[str, Any]],
    active_indices: Sequence[int],
    *,
    objective_mode: str,
    k_target: int = DEFAULT_K_FINE,
) -> list[int]:
    if k_target < 1 or not active_indices:
        return []
    by_idx = {int(row['index']): row for row in history if isinstance(row, Mapping) and 'index' in row}
    pool = [by_idx[int(i)] for i in sorted(set(int(x) for x in active_indices)) if int(i) in by_idx]
    if not pool:
        return []

    if objective_mode in ('min_mass', 'min_volume'):
        primary = 'core_mass_kg' if objective_mode == 'min_mass' else 'envelope_volume_m3'
        secondary = 'envelope_volume_m3' if objective_mode == 'min_mass' else 'core_mass_kg'
        ordered = sorted(
            pool,
            key=lambda r: (
                float(r['objectives'][primary]),
                float(r['objectives'][secondary]),
                float(r['objectives']['R']),
                -float(r['objectives']['U']),
                int(r['index']),
            ),
        )
        best_val = float(ordered[0]['objectives'][primary])
        ties = [int(r['index']) for r in ordered if float(r['objectives'][primary]) == best_val]
        return ties[:k_target]

    if objective_mode != 'pareto_q_dp':
        raise ValueError(f'unsupported objective_mode: {objective_mode!r}')

    y_mat = _objective_matrix(pool, objective_mode, use_fine=False)
    front_mask = _pareto_mask_max(y_mat)
    front_rows = [row for row, keep in zip(pool, front_mask) if keep]
    if not front_rows:
        return []

    dedup_by_ur: dict[tuple[float, float], Mapping[str, Any]] = {}
    for row in front_rows:
        key = (float(row['objectives']['U']), float(row['objectives']['R']))
        prev = dedup_by_ur.get(key)
        if prev is None or _tie_key(row) < _tie_key(prev):
            dedup_by_ur[key] = row
    dedup = sorted(
        dedup_by_ur.values(),
        key=lambda r: (float(r['objectives']['R']), -float(r['objectives']['U']), *_tie_key(r)),
    )
    if len(dedup) <= k_target:
        return [int(r['index']) for r in dedup]

    selected: list[Mapping[str, Any]] = []
    remaining = list(dedup)

    lowest_r = min(
        remaining,
        key=lambda r: (float(r['objectives']['R']), -float(r['objectives']['U']), *_tie_key(r)),
    )
    selected.append(lowest_r)
    remaining.remove(lowest_r)
    if len(selected) >= k_target or not remaining:
        return [int(r['index']) for r in selected]

    highest_u = min(
        remaining,
        key=lambda r: (-float(r['objectives']['U']), float(r['objectives']['R']), *_tie_key(r)),
    )
    selected.append(highest_u)
    remaining.remove(highest_u)
    if len(selected) >= k_target or not remaining:
        return [int(r['index']) for r in selected]

    u_vals = [float(r['objectives']['U']) for r in dedup]
    r_vals = [float(r['objectives']['R']) for r in dedup]
    u_min, u_max = min(u_vals), max(u_vals)
    r_min, r_max = min(r_vals), max(r_vals)
    u_span = u_max - u_min
    r_span = r_max - r_min

    def norm_coords(row: Mapping[str, Any]) -> tuple[float, float]:
        du = 0.0 if u_span <= 0.0 else (u_max - float(row['objectives']['U'])) / u_span
        dr = 0.0 if r_span <= 0.0 else (float(row['objectives']['R']) - r_min) / r_span
        return du, dr

    def ideal_dist(row: Mapping[str, Any]) -> float:
        du, dr = norm_coords(row)
        a, b = (du, dr) if du <= dr else (dr, du)
        return math.hypot(a, b)

    knee = min(
        remaining,
        key=lambda r: (ideal_dist(r), *_tie_key(r)),
    )
    selected.append(knee)
    remaining.remove(knee)

    while len(selected) < k_target and remaining:
        sel_coords = [norm_coords(s) for s in selected]

        def spread_key(row: Mapping[str, Any]) -> tuple[float, float, float, float, int]:
            cu, cr = norm_coords(row)
            min_d = min(math.hypot(cu - su, cr - sr) for su, sr in sel_coords)
            return (-min_d, ideal_dist(row), *_tie_key(row))

        nxt = min(remaining, key=spread_key)
        selected.append(nxt)
        remaining.remove(nxt)

    return [int(r['index']) for r in selected]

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


def _compute_condition_margin(check: Mapping[str, Any]) -> float:
    return -float(check['max_residual'])


def _condition_failed_only_qualification(cond_row: Mapping[str, Any]) -> bool:
    if cond_row.get('status') != 'failed':
        return False
    if cond_row.get('stage') == 'qualification':
        return True
    fk = str(cond_row.get('failure_kind', ''))
    return fk in ('applicability', 'low_re_corner', 'qualification')


def _extract_metrics_quick(batch_dir: Path, cond_row: Mapping[str, Any]) -> tuple[dict[str, float], dict[str, list[str]], dict[str, Any]]:
    perf: dict[str, Any] = {}
    metrics_rel = cond_row.get('metrics_file')
    if isinstance(metrics_rel, str) and metrics_rel:
        mpath = batch_dir / metrics_rel
        if mpath.is_file():
            perf = mutable_data(load_metrics(mpath).metrics)
    if not perf and isinstance(cond_row.get('performance'), Mapping):
        perf = mutable_data(cond_row['performance'])
    expected_specs = bo_expected_metric_specs()
    metrics_map: dict[str, float] = {}
    specs_map: dict[str, list[str]] = {}
    for key, (native_key, _unit) in BO_FINE_METRIC_NATIVE_SPECS.items():
        val = perf.get(native_key)
        if isinstance(val, Mapping):
            val = val.get('value')
        if val is not None and not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val)):
            metrics_map[key] = float(val)
            specs_map[key] = list(expected_specs[key])
    return metrics_map, specs_map, perf


def _load_batch_evidence(
    batch_dir: Path,
    requirements: Mapping[str, Any],
    expected_cids: Sequence[str],
    expected_policy: Mapping[str, Any],
    *,
    label: str,
    expected_grid: tuple[int, int, int] | None = None,
    expected_fixed_port_x_cells: tuple[int, ...] | None = None,
    expected_inputs: Sequence[ConditionInput] | None = None,
    require_completed_batch: bool = False,
    water_margin_mode: str = 'optional',
) -> dict[str, Any]:
    batch_json = batch_dir / 'batch.json'
    if not batch_json.is_file():
        raise FineCheckEvidenceError(f'{label}: missing {batch_json.name}')
    batch_doc = json.loads(batch_json.read_text(encoding='utf-8'))
    raw_conds = batch_doc.get('conditions')
    if not isinstance(raw_conds, list):
        raise FineCheckEvidenceError(f'{label}: batch.json missing conditions list')
    by_cid = {str(r['condition_id']): r for r in raw_conds if isinstance(r, Mapping) and 'condition_id' in r}
    inputs_by_cid: dict[str, Mapping[str, Any]] = {}
    bi_path = batch_dir / 'batch-input.json'
    if bi_path.is_file():
        bi_doc = json.loads(bi_path.read_text(encoding='utf-8'))
        for row in bi_doc.get('conditions') or ():
            if isinstance(row, Mapping) and 'condition_id' in row:
                inputs_by_cid[str(row['condition_id'])] = row

    policy_rows: list[dict[str, Any]] = []
    diagnostic_metric_rows: list[dict[str, Any]] = []
    summaries_for_obj: dict[str, dict[str, Any]] = {}
    physical_failures: list[dict[str, Any]] = []
    qualification_flips: list[dict[str, Any]] = []

    for cid in expected_cids:
        if cid not in by_cid:
            raise FineCheckEvidenceError(f'{label}: missing condition {cid!r} in batch.json')
        c_row = by_cid[cid]
        c_label = f'{label} condition {cid!r}'
        in_row = inputs_by_cid.get(cid) or {}
        cfg_snap = in_row.get('config') if isinstance(in_row.get('config'), Mapping) else {}
        g = cfg_snap.get('grid') if isinstance(cfg_snap.get('grid'), Mapping) else {}
        if all(type(g.get(k)) is int for k in ('Nx', 'Ny', 'Nz')):
            grid_dict = {'Nx': int(g['Nx']), 'Ny': int(g['Ny']), 'Nz': int(g['Nz'])}
        elif expected_grid is not None:
            grid_dict = {'Nx': int(expected_grid[0]), 'Ny': int(expected_grid[1]), 'Nz': int(expected_grid[2])}
        else:
            grid_dict = {}
        elig = _recompute_condition_eligibility(c_row, c_label, policy=expected_policy, cfg_snap=cfg_snap)
        status = str(c_row.get('status', ''))
        if status == 'completed':
            metrics_map, specs_map, perf = _extract_metrics_quick(batch_dir, c_row)
            summaries_for_obj[cid] = {
                'performance': perf, 'config_snapshot': cfg_snap,
                'acceptance': c_row.get('acceptance'), 'eligibility': elig,
            }
            prow = {
                'condition_id': cid, 'status': 'completed', 'grid': grid_dict,
                'metrics': metrics_map, 'metric_specs': specs_map, 'constraints': None,
                'eligibility': elig, 'drag_sources': elig.get('drag_sources') or c_row.get('drag_sources') or {},
            }
            policy_rows.append(prow)
            diagnostic_metric_rows.append(prow)
        elif status == 'failed':
            fail_row: dict[str, Any] = {
                'condition_id': cid, 'status': 'failed', 'grid': grid_dict,
                'metrics': {}, 'metric_specs': {},
                'constraints': {'passed': False, 'worst_margin_norm': None},
                'eligibility': elig, 'drag_sources': elig.get('drag_sources') or c_row.get('drag_sources') or {},
            }
            if _condition_failed_only_qualification(c_row):
                qualification_flips.append({
                    'condition_id': cid, 'failure_kind': str(c_row.get('failure_kind', 'applicability')),
                    'reason': c_row.get('reason'), 'low_re_heat_share': elig.get('low_re_heat_share'),
                })
                d_metrics, d_specs, _ = _extract_metrics_quick(batch_dir, c_row)
                diagnostic_metric_rows.append({**fail_row, 'status': 'completed', 'metrics': d_metrics, 'metric_specs': d_specs} if d_metrics else fail_row)
            else:
                physical_failures.append({
                    'condition_id': cid, 'stage': c_row.get('stage'),
                    'failure_kind': str(c_row.get('failure_kind', 'other')), 'reason': c_row.get('reason'),
                })
                diagnostic_metric_rows.append(fail_row)
            policy_rows.append(fail_row)
        else:
            raise FineCheckEvidenceError(f'{c_label}: non-terminal condition status {status!r}')

    objectives: dict[str, Any] | None = None
    constraint_checks: dict[str, Any] | None = None
    if len(summaries_for_obj) == len(expected_cids):
        objectives, constraint_checks = evaluate_parametric_observation(summaries_for_obj, requirements)
        analytic_ok = all(float(v) <= 0.0 for v in (objectives.get('analytic_residuals') or {}).values())
        for p_row in policy_rows:
            chk = constraint_checks[p_row['condition_id']]
            margin = _compute_condition_margin(chk)
            passed = bool(chk['feasible']) and analytic_ok
            if not analytic_ok and margin >= 0.0:
                margin = -float(max(objectives.get('analytic_residuals', {}).values()))
            p_row['constraints'] = {'passed': passed, 'worst_margin_norm': margin, 'max_residual': float(chk['max_residual'])}

    stage_summary = summarize_stage_conditions(policy_rows)
    try:
        water_margins_by_cid = _extract_water_margins_from_batch_doc(
            batch_doc, expected_cids,
            require_present=(water_margin_mode == 'require'),
            forbid_present=(water_margin_mode == 'forbid'),
        )
    except ValueError as exc:
        raise FineCheckEvidenceError(f'{label}: {exc}') from exc
    return {
        'batch_doc': batch_doc, 'policy_rows': policy_rows, 'diagnostic_metric_rows': diagnostic_metric_rows,
        'stage_summary': stage_summary, 'objectives': objectives, 'constraint_checks': constraint_checks,
        'physical_failures': physical_failures, 'qualification_flips': qualification_flips,
        'water_subcooling_margin': water_margins_by_cid,
    }

def _study_water_pairs(space: ParametricSpace) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for cid, cfg, _, _ in space.conditions:
        if cfg.fluid_A.type == 'water':
            pairs.append((str(cid), 'A'))
        if cfg.fluid_B.type == 'water':
            pairs.append((str(cid), 'B'))
    return pairs

def _validate_water_margin_side_entry(entry: Any, label: str) -> None:
    validate_water_margin_side_entry(entry, label)

def _extract_water_margins_from_batch_doc(
    batch_doc: Mapping[str, Any],
    expected_cids: Sequence[str],
    *,
    stage: str | None = None,
    require_present: bool = False,
    forbid_present: bool = False,
) -> dict[str, dict[str, dict[str, Any] | None]]:
    if require_present and forbid_present:
        raise ValueError('cannot both require and forbid water_subcooling_margin')
    cond_list = batch_doc.get('conditions')
    if (require_present or forbid_present) and not isinstance(cond_list, list):
        raise ValueError('batch.json is missing conditions list for water_subcooling_margin')
    if forbid_present:
        for c_row in cond_list:
            if isinstance(c_row, Mapping):
                validate_condition_water_subcooling_margin(
                    c_row, f'batch.json condition {c_row.get("condition_id")!r}', forbid_present=True,
                )
        return {str(cid): {'A': None, 'B': None} for cid in expected_cids}
    by_cid = {
        str(c['condition_id']): c
        for c in (cond_list or ())
        if isinstance(c, Mapping) and 'condition_id' in c
    }
    out: dict[str, dict[str, dict[str, Any] | None]] = {}
    for cid in expected_cids:
        cid_s = str(cid)
        c_row = by_cid.get(cid_s)
        if require_present and c_row is None:
            raise ValueError(f'batch.json is missing condition {cid_s!r} for water_subcooling_margin')
        side_map: dict[str, dict[str, Any] | None] = {'A': None, 'B': None}
        if c_row is not None:
            raw_wm = validate_condition_water_subcooling_margin(
                c_row, f'batch.json[{cid_s}]', require_present=require_present,
            )
            if raw_wm is not None:
                for side in ('A', 'B'):
                    entry = raw_wm[side]
                    if isinstance(entry, Mapping):
                        copied = deepcopy(dict(entry))
                        if stage is not None:
                            copied['stage'] = stage
                        side_map[side] = copied
        out[cid_s] = side_map
    return out

def _annotate_water_margin_stage(
    margins: Mapping[str, Any] | None,
    stage: str,
) -> dict[str, dict[str, dict[str, Any] | None]] | None:
    if not isinstance(margins, Mapping):
        return None
    out: dict[str, dict[str, dict[str, Any] | None]] = {}
    for cid, side_map in margins.items():
        if not isinstance(side_map, Mapping):
            continue
        out[str(cid)] = {}
        for side in ('A', 'B'):
            entry = side_map.get(side)
            if isinstance(entry, Mapping):
                copied = deepcopy(dict(entry))
                copied['stage'] = stage
                out[str(cid)][side] = copied
            else:
                out[str(cid)][side] = None
    return out

def _water_stage_values(
    margins: Mapping[str, Any] | None,
    water_pairs: Sequence[tuple[str, str]],
    field: str,
) -> list[float] | None:
    if not water_pairs or not isinstance(margins, Mapping):
        return None
    vals: list[float] = []
    for cid, side in water_pairs:
        side_map = margins.get(cid)
        entry = side_map.get(side) if isinstance(side_map, Mapping) else None
        if not isinstance(entry, Mapping) or entry.get('status') != 'available':
            return None
        val = entry.get(field)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            return None
        vals.append(float(val))
    return vals or None

def _water_prop_upper_K() -> float:
    return float(load_model_parameters()['water']['temperature_range_K'][1])

def _effective_water_tier_thresholds(
    fine_checks: Mapping[str, Any],
    water_pairs: Sequence[tuple[str, str]],
    *,
    source_indices: Sequence[int] | None = None,
) -> tuple[float, float, list[int]]:
    b_subcool, b_prop = float(FINE_CHECK_WATER_SUBCOOLING_TIER_K), float(FINE_CHECK_WATER_PROP_BIAS_FLOOR_K)
    if not water_pairs:
        return b_subcool, b_prop, []
    idx_iter = list(source_indices) if source_indices is not None else sorted(
        int(k) for k in fine_checks if isinstance(k, str) and k.isdigit()
    )
    used_sources: list[int] = []
    for idx in idx_iter:
        entry = fine_checks.get(str(idx), fine_checks.get(idx))
        wm = entry.get('water_subcooling_margin') if isinstance(entry, Mapping) else None
        rc_wm = wm.get('rounded_coarse') if isinstance(wm, Mapping) else None
        fn_wm = wm.get('fine') if isinstance(wm, Mapping) else None
        if not isinstance(rc_wm, Mapping) or not isinstance(fn_wm, Mapping):
            if source_indices is not None:
                raise FineCheckEvidenceError(f'water bias source fine_checks[{idx}] lacks paired coarse/fine water evidence')
            continue
        found_pair = False
        for cid, side in water_pairs:
            rc_e = rc_wm[cid].get(side) if isinstance(rc_wm.get(cid), Mapping) else None
            fn_e = fn_wm[cid].get(side) if isinstance(fn_wm.get(cid), Mapping) else None
            if (not isinstance(rc_e, Mapping) or rc_e.get('status') != 'available'
                    or not isinstance(fn_e, Mapping) or fn_e.get('status') != 'available'):
                continue
            vals = (rc_e.get('margin_min_lo_K'), fn_e.get('margin_min_lo_K'), rc_e.get('tmax_K'), fn_e.get('tmax_K'))
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in vals):
                continue
            found_pair = True
            b_subcool = max(b_subcool, max(0.0, float(vals[0]) - float(vals[1])))
            b_prop = max(b_prop, max(0.0, float(vals[3]) - float(vals[2])))
        if found_pair:
            used_sources.append(int(idx))
        elif source_indices is not None:
            raise FineCheckEvidenceError(f'water bias source fine_checks[{idx}] lacks available paired water margins')
    return b_subcool, b_prop, sorted(set(used_sources))

def _water_tier_metrics(
    margins: Mapping[str, Any] | None,
    water_pairs: Sequence[tuple[str, str]],
    *,
    b_subcool_K: float,
    b_prop_K: float,
    prop_upper_K: float,
    enforce_prop_ceiling: bool,
) -> tuple[bool, float | None, float | None, float | None]:
    m_vals = _water_stage_values(margins, water_pairs, 'margin_min_lo_K')
    t_vals = _water_stage_values(margins, water_pairs, 'tmax_K')
    m_min = min(m_vals) if m_vals is not None else None
    t_max = max(t_vals) if t_vals is not None else None
    if m_min is None or (enforce_prop_ceiling and t_max is None):
        return False, None, m_min, t_max
    subcool_hr = m_min - b_subcool_K
    if enforce_prop_ceiling:
        assert t_max is not None
        prop_hr = (prop_upper_K - t_max) - b_prop_K
        return (subcool_hr >= 0.0 and prop_hr >= 0.0), min(subcool_hr, prop_hr), m_min, t_max
    return (subcool_hr >= 0.0), subcool_hr, m_min, t_max

def _build_water_subcooling_record(
    raw_coarse_ev: Mapping[str, Any],
    rounded_coarse_ev: Mapping[str, Any] | None,
    fine_ev: Mapping[str, Any] | None,
) -> dict[str, Any]:
    return {
        'raw_coarse': _annotate_water_margin_stage(raw_coarse_ev.get('water_subcooling_margin'), 'raw_coarse'),
        'rounded_coarse': (
            _annotate_water_margin_stage(rounded_coarse_ev.get('water_subcooling_margin'), 'rounded_coarse')
            if rounded_coarse_ev is not None
            else None
        ),
        'fine': (
            _annotate_water_margin_stage(fine_ev.get('water_subcooling_margin'), 'fine')
            if fine_ev is not None
            else None
        ),
    }

def _validate_layer1_prescreen_policy(raw: Any, label: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(f'{label}: layer1_prescreen_policy must be a mapping')
    expected_keys = {
        'version',
        'screen_rounded',
        'screen_air_1d_df',
        'air_1d_df_scope',
        'screen_inlet_re',
        'effective_preparation_extrap_allow',
    }
    if set(raw.keys()) != expected_keys:
        raise ValueError(
            f'{label}: layer1_prescreen_policy keys {sorted(raw.keys())} differ from {sorted(expected_keys)}'
        )
    if raw.get('version') != LAYER1_PRESCREEN_VERSION:
        raise ValueError(f'{label}: unsupported layer1_prescreen_policy.version {raw.get("version")!r}')
    if raw.get('screen_rounded') is not True:
        raise ValueError(f'{label}: layer1_prescreen_policy.screen_rounded is locked to True')
    if raw.get('screen_air_1d_df') is not True:
        raise ValueError(f'{label}: layer1_prescreen_policy.screen_air_1d_df is locked to True')
    if raw.get('air_1d_df_scope') != 'all_air_sides':
        raise ValueError(f'{label}: layer1_prescreen_policy.air_1d_df_scope is locked to "all_air_sides"')
    if raw.get('screen_inlet_re') is not True:
        raise ValueError(f'{label}: layer1_prescreen_policy.screen_inlet_re is locked to True')
    eff_extrap = raw.get('effective_preparation_extrap_allow')
    if type(eff_extrap) is not bool:
        raise ValueError(f'{label}: layer1_prescreen_policy.effective_preparation_extrap_allow must be a boolean')
    return dict(raw)

def _check_runtime_preparation_extrap_policy(
    frozen: Mapping[str, Any],
    conditions: Sequence[ConditionInput],
    label: str = 'optimization-input.json',
) -> None:
    l1_pol = _validate_layer1_prescreen_policy(frozen.get('layer1_prescreen_policy'), label)
    frozen_allow = bool(l1_pol['effective_preparation_extrap_allow'])
    actual_allow = any(resolve_preparation_extrap_allow(cfg) for _, cfg, _, _ in conditions)
    if actual_allow is not frozen_allow:
        raise ValueError(
            f'{label}: effective_preparation_extrap_allow drifted '
            f'(frozen={frozen_allow}, current={actual_allow}); '
            f'align TPMSHX_ALLOW_EXTRAP with the saved study'
        )

def _reconstruct_space_and_policy(
    frozen: Mapping[str, Any],
    *,
    allow_pre_4d_archive: bool = False,
    check_runtime_extrap_drift: bool = False,
) -> tuple[ParametricSpace, dict[str, Any], dict[str, Any], list[str]]:
    _validate_saved_parametric_policy(frozen, 'optimization-input.json')
    conds = _saved_conditions(frozen)
    expected_cids = [row['condition_id'] for row in frozen['conditions']]
    requirements = validate_parametric_requirements(frozen['parametric_requirements'], expected_cids)
    space_kwargs = _extract_space_kwargs(frozen)
    if 'layer1_prescreen_policy' in frozen:
        l1_pol = _validate_layer1_prescreen_policy(frozen['layer1_prescreen_policy'], 'optimization-input.json')
        if check_runtime_extrap_drift:
            _check_runtime_preparation_extrap_policy(frozen, conds, 'optimization-input.json')
        space_l1_kwargs: dict[str, Any] = {
            'screen_rounded': True,
            'screen_air_1d_df': True,
            'screen_inlet_re': True,
            'preparation_extrap_allow': bool(l1_pol['effective_preparation_extrap_allow']),
        }
    elif allow_pre_4d_archive:
        space_l1_kwargs = {
            'screen_rounded': False,
            'screen_air_1d_df': False,
            'screen_inlet_re': False,
        }
    else:
        raise FineCheckEvidenceError(
            'optimization-input.json is missing required layer1_prescreen_policy '
            '(pre-4d archives require explicit read-only allow_pre_4d_archive=True)'
        )
    space = build_parametric_space(
        conds,
        objective_mode=requirements['objective_mode'],
        allow_df_speed_admission=frozen['allow_df_speed_admission'],
        allow_low_re_corners=frozen['allow_low_re_corners'],
        max_low_re_heat_share=frozen['max_low_re_heat_share'],
        allow_calibration_transfer=frozen['allow_calibration_transfer'],
        allow_nu_re_extrapolation=frozen['allow_nu_re_extrapolation'],
        solid_density_kg_m3=requirements['solid_density_kg_m3'],
        material_label=requirements['material_label'],
        M_max_kg=requirements.get('M_max_kg'),
        V_max_m3=requirements.get('V_max_m3'),
        **space_kwargs,
        **space_l1_kwargs,
    )
    policy = validate_parametric_research_policy(
        space.allow_low_re_corners,
        space.max_low_re_heat_share,
        allow_nu_re_extrapolation=False,
        allow_df_speed_admission=space.allow_df_speed_admission,
        allow_calibration_transfer=space.allow_calibration_transfer,
    )
    return space, requirements, policy, expected_cids

def _summary_tier(summary: Mapping[str, Any]) -> str:
    if bool(summary.get('formal_eligible')):
        return 'formal'
    if bool(summary.get('exploration_eligible')):
        return 'exploration'
    return 'rejected'

def _extract_low_re_by_condition(policy_rows: Sequence[Mapping[str, Any]] | None) -> dict[str, dict[str, float | None]]:
    if not policy_rows:
        return {}
    out: dict[str, dict[str, float | None]] = {}
    for row in policy_rows:
        cid = str(row['condition_id'])
        elig = row.get('eligibility') if isinstance(row.get('eligibility'), Mapping) else {}
        shares = elig.get('low_re_heat_share') if isinstance(elig.get('low_re_heat_share'), Mapping) else {}
        out[cid] = {
            'A': float(shares['A']) if shares.get('A') is not None else None,
            'B': float(shares['B']) if shares.get('B') is not None else None,
        }
    return out

def _build_low_re_record(
    raw_coarse_ev: Mapping[str, Any],
    rounded_coarse_ev: Mapping[str, Any] | None,
    fine_ev: Mapping[str, Any] | None,
) -> dict[str, Any]:
    empty_max: dict[str, float | None] = {'A': None, 'B': None}
    return {
        'raw_coarse_max': deepcopy(raw_coarse_ev['stage_summary']['low_re_heat_share_max']),
        'coarse_max': (
            deepcopy(rounded_coarse_ev['stage_summary']['low_re_heat_share_max'])
            if rounded_coarse_ev is not None
            else deepcopy(empty_max)
        ),
        'fine_max': (
            deepcopy(fine_ev['stage_summary']['low_re_heat_share_max'])
            if fine_ev is not None
            else deepcopy(empty_max)
        ),
        'raw_coarse_by_condition': _extract_low_re_by_condition(raw_coarse_ev['policy_rows']),
        'coarse_by_condition': (
            _extract_low_re_by_condition(rounded_coarse_ev['policy_rows'])
            if rounded_coarse_ev is not None
            else {}
        ),
        'fine_by_condition': (
            _extract_low_re_by_condition(fine_ev['policy_rows'])
            if fine_ev is not None
            else {}
        ),
    }

def _compute_objective_deltas(
    raw_obj: Mapping[str, Any] | None,
    target_obj: Mapping[str, Any] | None,
) -> tuple[float | None, float | None]:
    if not isinstance(raw_obj, Mapping) or not isinstance(target_obj, Mapping):
        return None, None
    raw_u, raw_r = raw_obj.get('U'), raw_obj.get('R')
    tgt_u, tgt_r = target_obj.get('U'), target_obj.get('R')
    if (
        isinstance(raw_u, bool) or isinstance(raw_r, bool)
        or isinstance(tgt_u, bool) or isinstance(tgt_r, bool)
        or not isinstance(raw_u, (int, float)) or not isinstance(raw_r, (int, float))
        or not isinstance(tgt_u, (int, float)) or not isinstance(tgt_r, (int, float))
    ):
        return None, None
    du = float(tgt_u) - float(raw_u)
    dr = float(tgt_r) - float(raw_r)
    if not (math.isfinite(du) and math.isfinite(dr)):
        return None, None
    return du, dr

def _rounding_coarse_flip_reasons(
    raw_coarse_ev: Mapping[str, Any],
    rounded_coarse_ev: Mapping[str, Any],
) -> list[str]:
    reasons: list[str] = []
    raw_summary = raw_coarse_ev['stage_summary']
    rc_summary = rounded_coarse_ev['stage_summary']
    if not rc_summary['constraints_passed']:
        reasons.append('rounding_constraint_flip_on_coarse_grid')
    raw_tier = _summary_tier(raw_summary)
    rc_tier = _summary_tier(rc_summary)
    if rc_tier != raw_tier:
        reasons.append(f'rounding_eligibility_flip_on_coarse_grid({raw_tier}->{rc_tier})')
    if not (rc_summary['formal_eligible'] or rc_summary['exploration_eligible']):
        reasons.append('rounding_ineligible_on_coarse_grid')
    basis = check_study_drag_basis_consistency(
        [*raw_coarse_ev['policy_rows'], *rounded_coarse_ev['policy_rows']],
    )
    if not basis['consistent']:
        reasons.append('rounding_drag_basis_mismatch:' + ' | '.join(basis['signatures']))
    return list(dict.fromkeys(reasons))

def _evaluate_fine_vs_coarse(
    coarse_ev: Mapping[str, Any],
    fine_ev: Mapping[str, Any],
    *,
    fine_metric_tol: float,
    fine_dp_metric_tol: float = FINE_DP_METRIC_TOL,
) -> dict[str, Any]:
    tol = validate_fine_metric_tol(fine_metric_tol)
    dp_tol = validate_fine_dp_metric_tol(fine_dp_metric_tol)
    coarse_rows = coarse_ev['policy_rows']
    fine_rows = fine_ev['policy_rows']
    coarse_summary = coarse_ev['stage_summary']
    fine_summary = fine_ev['stage_summary']

    comparison = compare_coarse_fine_metrics(
        coarse_rows, fine_rows, rel_tol=tol, dp_rel_tol=dp_tol, mode='bo', id_key='condition_id',
    )
    flip_reasons = check_fine_grid_flips(
        coarse_rows, fine_rows, coarse_summary, fine_summary, comparison,
        fine_metric_tol=tol, fine_dp_metric_tol=dp_tol, mode='bo', id_key='condition_id',
    )

    basis = check_study_drag_basis_consistency([*coarse_rows, *fine_rows])
    if not basis['consistent']:
        flip_reasons.append('drag_basis_mismatch_coarse_vs_fine:' + ' | '.join(basis['signatures']))
    flip_reasons = list(dict.fromkeys(flip_reasons))

    diagnostic_comparison = None
    if fine_ev['qualification_flips'] and not fine_ev['physical_failures']:
        diagnostic_comparison = compare_coarse_fine_metrics(
            coarse_rows,
            fine_ev['diagnostic_metric_rows'],
            rel_tol=tol,
            dp_rel_tol=dp_tol,
            mode='bo',
            id_key='condition_id',
        )

    if fine_ev['physical_failures']:
        status = 'fine_failed_physical'
        failure_kind = str(fine_ev['physical_failures'][0].get('failure_kind', 'other'))
    elif flip_reasons:
        status = 'flipped'
        failure_kind = (
            str(fine_ev['qualification_flips'][0].get('failure_kind', 'applicability'))
            if fine_ev['qualification_flips']
            else None
        )
    elif coarse_summary['formal_eligible'] and fine_summary['formal_eligible']:
        status = 'passed_formal'
        failure_kind = None
    elif coarse_summary['exploration_eligible'] and fine_summary['exploration_eligible']:
        status = 'passed_exploration'
        failure_kind = None
    else:
        status = 'flipped'
        flip_reasons.append('ineligible_after_fine_check')
        failure_kind = None

    return {
        'point_verification_status': status,
        'failure_kind': failure_kind,
        'comparison': comparison,
        'diagnostic_comparison': diagnostic_comparison,
        'flip_reasons': flip_reasons,
        'coarse_summary': coarse_summary,
        'fine_summary': fine_summary,
        'fine_objectives': fine_ev['objectives'],
        'fine_constraint_checks': fine_ev['constraint_checks'],
        'physical_failures': fine_ev['physical_failures'],
        'qualification_flips': fine_ev['qualification_flips'],
    }

def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())

def _study_coarse_fingerprint(input_path: Path, record: Mapping[str, Any]) -> str:
    coarse_rows = []
    for row in record.get('history') or ():
        if not isinstance(row, Mapping):
            continue
        coarse_rows.append({
            'index': row.get('index'),
            'x_decision': row.get('x_decision'),
            'params': row.get('params'),
            'directory': row.get('directory'),
            'status': row.get('status'),
            'objectives': row.get('objectives'),
            'feasible': row.get('feasible'),
            'coarse_formal_eligible': row.get('coarse_formal_eligible'),
            'coarse_exploration_eligible': row.get('coarse_exploration_eligible'),
            'condition_eligibility': row.get('condition_eligibility'),
            'drag_sources': row.get('drag_sources'),
            'water_subcooling_margin': row.get('water_subcooling_margin'),
        })
    payload = json.dumps(
        {
            'input_sha256': _sha256_file(input_path),
            'history': coarse_rows,
        },
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=False,
        allow_nan=False,
    ).encode('utf-8')
    return _sha256_bytes(payload)

def compute_parametric_recommendations(
    record: Mapping[str, Any],
    *,
    fine_check_enabled: bool | None = None,
) -> dict[str, Any]:
    history = record.get('history') or ()
    objective_mode = str(record.get('objective_mode', 'pareto_q_dp'))
    fine_checks_raw = record.get('fine_checks')
    fine_checks: Mapping[str, Mapping[str, Any]] = fine_checks_raw if isinstance(fine_checks_raw, Mapping) else {}

    fc_cfg = record.get('fine_check_config')
    if fine_check_enabled is None:
        if isinstance(fc_cfg, Mapping) and 'enabled' in fc_cfg:
            fine_check_enabled = bool(fc_cfg['enabled'])
        else:
            fine_check_enabled = True

    completed_rows: list[Mapping[str, Any]] = [
        row for row in history if isinstance(row, Mapping) and row.get('status') == 'completed'
    ]

    formal_pool: list[Mapping[str, Any]] = []
    expl_pool: list[Mapping[str, Any]] = []
    feasible_rows: list[Mapping[str, Any]] = []

    for row in completed_rows:
        if not bool(row.get('feasible')):
            continue
        feasible_rows.append(row)
        is_formal = bool(row.get('coarse_formal_eligible'))
        is_expl = bool(row.get('coarse_exploration_eligible')) and not is_formal
        if is_formal:
            formal_pool.append(row)
        elif is_expl:
            expl_pool.append(row)

    def _coarse_front(rows: Sequence[Mapping[str, Any]]) -> list[int]:
        if not rows:
            return []
        y = _objective_matrix(rows, objective_mode, use_fine=False)
        mask = _pareto_mask_max(y)
        return sorted(int(r['index']) for r, keep in zip(rows, mask) if keep)

    coarse_pareto_indices = _coarse_front(feasible_rows)
    formal_coarse_pareto_indices = _coarse_front(formal_pool)
    exploration_coarse_pareto_indices = _coarse_front(expl_pool)

    point_status: dict[int, str] = {}
    counts_by_status = {st: 0 for st in POINT_VERIFICATION_STATUSES}
    any_checked = False
    for row in completed_rows:
        idx = int(row['index'])
        fc = fine_checks.get(str(idx))
        if isinstance(fc, Mapping):
            st = str(fc.get('point_verification_status', ''))
            if st not in POINT_VERIFICATION_STATUSES:
                raise FineCheckEvidenceError(f'design {idx}: invalid point_verification_status {st!r}')
            if st == 'fine_missing_or_corrupt':
                raise FineCheckEvidenceError(f'design {idx}: fine evidence is missing or corrupt')
            point_status[idx] = st
            if st in _CHECKED_POINT_STATUSES:
                any_checked = True
        else:
            st = str(row.get('point_verification_status') or 'pending_fine_check')
            if st == 'fine_missing_or_corrupt':
                raise FineCheckEvidenceError(f'design {idx}: fine evidence is missing or corrupt')
            if st in _CHECKED_POINT_STATUSES:
                raise FineCheckEvidenceError(
                    f'design {idx}: claims checked status {st!r} without a fine_checks evidence record'
                )
            point_status[idx] = 'pending_fine_check'
        counts_by_status[point_status[idx]] += 1

    f_passed_rows: list[dict[str, Any]] = []
    f_pending_indices: list[int] = []
    e_passed_rows: list[dict[str, Any]] = []
    e_pending_indices: list[int] = []

    for row in formal_pool:
        idx = int(row['index'])
        st = point_status[idx]
        if st == 'passed_formal':
            fc = fine_checks[str(idx)]
            fs = fc.get('fine_summary') or {}
            if (
                not bool(fs.get('formal_eligible'))
                or bool(fc.get('flip_reasons'))
                or bool(fs.get('transfer_flags'))
                or bool(fs.get('extrapolation_flags'))
                or bool(fs.get('exceptions_used'))
                or bool(fs.get('unapproved_rejects'))
                or not isinstance(fc.get('fine_objectives'), Mapping)
            ):
                raise FineCheckEvidenceError(
                    f'design {idx}: passed_formal contradicts fine_summary or flip_reasons'
                )
            f_passed_rows.append({'index': idx, 'fine_objectives': fc['fine_objectives']})
        elif st == 'pending_fine_check':
            f_pending_indices.append(idx)
        elif st == 'passed_exploration':
            raise FineCheckEvidenceError(
                f'design {idx}: coarse formal candidate cannot pass as exploration without flipping'
            )

    for row in expl_pool:
        idx = int(row['index'])
        st = point_status[idx]
        if st == 'passed_exploration':
            fc = fine_checks[str(idx)]
            fs = fc.get('fine_summary') or {}
            if (
                not bool(fs.get('exploration_eligible'))
                or bool(fs.get('formal_eligible'))
                or bool(fc.get('flip_reasons'))
                or bool(fs.get('unapproved_rejects'))
                or not bool(fs.get('exceptions_used'))
                or not isinstance(fc.get('fine_objectives'), Mapping)
            ):
                raise FineCheckEvidenceError(
                    f'design {idx}: passed_exploration contradicts fine_summary or flip_reasons'
                )
            e_passed_rows.append({'index': idx, 'fine_objectives': fc['fine_objectives']})
        elif st == 'pending_fine_check':
            e_pending_indices.append(idx)
        elif st == 'passed_formal':
            raise FineCheckEvidenceError(
                f'design {idx}: coarse exploration candidate cannot be promoted to passed_formal'
            )

    def _fine_front(passed_rows: Sequence[Mapping[str, Any]]) -> list[int]:
        if not passed_rows:
            return []
        y = _objective_matrix(passed_rows, objective_mode, use_fine=True)
        mask = _pareto_mask_max(y)
        return sorted(int(r['index']) for r, keep in zip(passed_rows, mask) if keep)

    formal_verified_pareto_indices = _fine_front(f_passed_rows)
    exploration_verified_pareto_indices = _fine_front(e_passed_rows)

    formal_is_priority = bool(f_passed_rows or f_pending_indices)
    priority_has_pending = bool(f_pending_indices) if formal_is_priority else bool(e_pending_indices)

    if not any_checked:
        verification_coverage = 'none'
    elif priority_has_pending:
        verification_coverage = 'partial'
    else:
        verification_coverage = 'complete'

    if f_passed_rows:
        recommendation_track = 'formal'
        verified_pareto_indices = list(formal_verified_pareto_indices)
        recommended_indices = list(formal_verified_pareto_indices)
    elif f_pending_indices:
        recommendation_track = 'pending_fine_check' if (not fine_check_enabled and not any_checked) else 'not_final_checked'
        verified_pareto_indices = []
        recommended_indices = []
    elif e_passed_rows:
        recommendation_track = 'exploration'
        verified_pareto_indices = list(exploration_verified_pareto_indices)
        recommended_indices = list(exploration_verified_pareto_indices)
    elif e_pending_indices:
        recommendation_track = 'pending_fine_check' if (not fine_check_enabled and not any_checked) else 'not_final_checked'
        verified_pareto_indices = []
        recommended_indices = []
    else:
        recommendation_track = 'none'
        verified_pareto_indices = []
        recommended_indices = []

    auto_checked = sorted(
        int(k) for k, v in fine_checks.items()
        if isinstance(v, Mapping) and v.get('trigger') == 'automatic'
    )
    deferrals_raw = record.get('auto_fine_check_deferrals')
    deferrals_map: Mapping[str, Any] = deferrals_raw if isinstance(deferrals_raw, Mapping) else {}
    auto_deferred = sorted(int(k) for k in deferrals_map.keys() if isinstance(k, str) and k.isdigit())
    on_demand_checked = sorted(
        int(k) for k, v in fine_checks.items()
        if isinstance(v, Mapping) and v.get('trigger') == 'on_demand'
    )
    existing_summary = record.get('fine_check_summary') if isinstance(record.get('fine_check_summary'), Mapping) else {}
    fine_check_summary = {
        'enabled': bool(fine_check_enabled),
        'auto_checks_attempted': len(auto_checked) + len(auto_deferred),
        'auto_fine_checks_attempted': len(auto_checked),
        'auto_deferrals_count': len(auto_deferred),
        'auto_deferred_indices': auto_deferred,
        'auto_budget_target': int(fc_cfg['k_fine']) if isinstance(fc_cfg, Mapping) and 'k_fine' in fc_cfg else DEFAULT_K_FINE,
        'auto_budget_max': (
            int(fc_cfg['max_fine_checks'])
            if isinstance(fc_cfg, Mapping) and 'max_fine_checks' in fc_cfg
            else DEFAULT_K_FINE + DEFAULT_MAX_EXTRA_AFTER_FLIPS
        ),
        'on_demand_checks_attempted': len(on_demand_checked),
        'total_checked': len(fine_checks),
        'counts_by_status': counts_by_status,
        'auto_checked_indices': auto_checked,
        'on_demand_checked_indices': on_demand_checked,
        'time_to_first_verified_s': existing_summary.get('time_to_first_verified_s'),
        'auto_fine_check_elapsed_s': existing_summary.get('auto_fine_check_elapsed_s'),
    }

    return {
        'verification_coverage': verification_coverage,
        'recommendation_track': recommendation_track,
        'recommendation_label_zh': RECOMMENDATION_LABELS_ZH[recommendation_track],
        'coarse_pareto_indices': coarse_pareto_indices,
        'formal_coarse_pareto_indices': formal_coarse_pareto_indices,
        'exploration_coarse_pareto_indices': exploration_coarse_pareto_indices,
        'verified_pareto_indices': verified_pareto_indices,
        'formal_verified_pareto_indices': formal_verified_pareto_indices,
        'exploration_verified_pareto_indices': exploration_verified_pareto_indices,
        'recommended_indices': recommended_indices,
        'verified_pareto_scope': VERIFIED_PARETO_SCOPE,
        'fine_check_summary': fine_check_summary,
        'point_statuses': point_status,
    }

def expected_study_recommendation_summary(
    record: Mapping[str, Any],
    *,
    fine_check_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    fc_cfg = fine_check_config if fine_check_config is not None else record.get('fine_check_config')
    enabled = (
        bool(fc_cfg['enabled'])
        if isinstance(fc_cfg, Mapping) and 'enabled' in fc_cfg
        else True
    )
    summary = compute_parametric_recommendations(record, fine_check_enabled=enabled)
    if isinstance(fc_cfg, Mapping):
        if 'k_fine' in fc_cfg:
            summary['fine_check_summary']['auto_budget_target'] = int(fc_cfg['k_fine'])
        if 'max_fine_checks' in fc_cfg:
            summary['fine_check_summary']['auto_budget_max'] = int(fc_cfg['max_fine_checks'])
    has_fine_checks = bool(record.get('fine_checks'))
    status = record.get('status')
    is_fatal_diag = status == 'failed' and record.get('stop_reason') == 'fatal_error'
    if is_fatal_diag or (not has_fine_checks and (status != 'completed' or fc_cfg is None)):
        summary['verification_coverage'] = 'none'
        summary['recommendation_track'] = 'not_final_checked'
        summary['recommendation_label_zh'] = RECOMMENDATION_LABELS_ZH['not_final_checked']
        summary['verified_pareto_indices'] = []
        summary['formal_verified_pareto_indices'] = []
        summary['exploration_verified_pareto_indices'] = []
        summary['recommended_indices'] = []
    return summary

def _auto_budget_state(
    record: Mapping[str, Any],
    cfg: Mapping[str, Any] | None,
) -> tuple[int, int, int, int]:
    fine_checks = record.get('fine_checks')
    fc_map: Mapping[str, Any] = fine_checks if isinstance(fine_checks, Mapping) else {}
    deferrals = record.get('auto_fine_check_deferrals')
    def_map: Mapping[str, Any] = deferrals if isinstance(deferrals, Mapping) else {}
    auto_attempted = len(def_map)
    auto_flips = 0
    for entry in fc_map.values():
        if not isinstance(entry, Mapping) or entry.get('trigger') != 'automatic':
            continue
        auto_attempted += 1
        if entry.get('point_verification_status') in _ELIMINATED_POINT_STATUSES:
            auto_flips += 1
    if isinstance(cfg, Mapping):
        k_fine = min(int(cfg.get('k_fine', DEFAULT_K_FINE)), MAX_K_FINE)
        max_extra = min(int(cfg.get('max_extra_after_flips', DEFAULT_MAX_EXTRA_AFTER_FLIPS)), MAX_EXTRA_AFTER_FLIPS)
        max_checks = min(int(cfg.get('max_fine_checks', k_fine + max_extra)), k_fine + max_extra, MAX_AUTO_FINE_CHECKS)
    else:
        k_fine = DEFAULT_K_FINE
        max_extra = DEFAULT_MAX_EXTRA_AFTER_FLIPS
        max_checks = MAX_AUTO_FINE_CHECKS
    allowed_total = min(k_fine + min(auto_flips, max_extra), max_checks)
    return auto_attempted, auto_flips, allowed_total, max_checks

def apply_parametric_recommendations(
    record: dict[str, Any],
    *,
    fine_check_enabled: bool | None = None,
    fine_check_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if fine_check_enabled is not None and fine_check_config is None:
        base_cfg = record.get('fine_check_config')
        if isinstance(base_cfg, Mapping):
            eff_cfg: Mapping[str, Any] | None = {**base_cfg, 'enabled': bool(fine_check_enabled)}
        else:
            eff_cfg = {'enabled': bool(fine_check_enabled)}
    else:
        eff_cfg = fine_check_config
    summary = expected_study_recommendation_summary(record, fine_check_config=eff_cfg)
    point_statuses = summary.pop('point_statuses')
    for row in record.get('history') or ():
        if isinstance(row, dict) and row.get('status') == 'completed':
            idx = int(row['index'])
            row['point_verification_status'] = point_statuses[idx]
            fc = (record.get('fine_checks') or {}).get(str(idx))
            if isinstance(fc, Mapping):
                row['fine_check_directory'] = fc.get('directory')
                row['fine_objectives'] = deepcopy(fc.get('fine_objectives'))
                rounding = fc.get('rounding')
                if isinstance(rounding, Mapping):
                    row['rounded_x_decision'] = deepcopy(rounding.get('rounded_x_decision'))
                    row['rounded_params'] = deepcopy(rounding.get('rounded_params'))
                    row['rounded_coarse_objectives'] = deepcopy(rounding.get('rounded_coarse_objectives'))
                    delta_u = (
                        rounding['delta_U_fine']
                        if rounding.get('delta_U_fine') is not None
                        else rounding.get('delta_U_coarse')
                    )
                    delta_r = (
                        rounding['delta_R_fine']
                        if rounding.get('delta_R_fine') is not None
                        else rounding.get('delta_R_coarse')
                    )
                    row['rounding_delta_U'] = delta_u
                    row['rounding_delta_R'] = delta_r
                low_re = fc.get('low_re_heat_share')
                if isinstance(low_re, Mapping) and isinstance(low_re.get('fine_max'), Mapping):
                    row['fine_low_re_heat_share_max'] = deepcopy(low_re['fine_max'])
                elif isinstance(fc.get('fine_summary'), Mapping) and isinstance(
                    fc['fine_summary'].get('low_re_heat_share_max'), Mapping
                ):
                    row['fine_low_re_heat_share_max'] = deepcopy(fc['fine_summary']['low_re_heat_share_max'])
    record['pareto_indices'] = list(summary['coarse_pareto_indices'])
    record.update(summary)
    return summary

def _consecutive_failure_streak(
    history: Sequence[Mapping[str, Any]],
    max_consecutive_failures: int = DEFAULT_CONSECUTIVE_FAILURE_STOP,
) -> tuple[int, int | None]:
    streak, first_stop = 0, None
    for idx, row in enumerate(history):
        if isinstance(row, Mapping) and row.get('status') == 'failed':
            streak += 1
            if streak >= max_consecutive_failures and first_stop is None:
                first_stop = idx
        else:
            streak = 0
    return streak, first_stop


def _bo_has_two_distinct_usable_initial_designs(
    history: Sequence[Mapping[str, Any]], n_init: int, space_dim: int,
) -> bool:
    rows = [r for r in history[:n_init] if isinstance(r, Mapping) and r.get('status') == 'completed' and 'x_decision' in r]
    if len(rows) < 2:
        return False
    x_init = np.asarray([r['x_decision'] for r in rows], dtype=np.float64).reshape(-1, space_dim)
    return int(np.unique(x_init, axis=0).shape[0]) >= 2


def _enforce_water_prop_ceiling(frozen: Mapping[str, Any] | None, space: ParametricSpace) -> bool:
    if isinstance(frozen, Mapping):
        l1 = frozen.get('layer1_prescreen_policy')
        if isinstance(l1, Mapping) and isinstance(l1.get('effective_preparation_extrap_allow'), bool):
            return not l1['effective_preparation_extrap_allow']
    return not resolve_preparation_extrap_allow(space.base_config)


def validate_exhaustion_preconditions(
    record: Mapping[str, Any], *, method: str, n_init: int, n_iter: int,
    n_proposals: int, n_decisions: int, max_consecutive_failures: int, space_dim: int,
) -> list[str]:
    history = record.get('history')
    if not isinstance(history, list):
        return ['candidate_pool_exhausted study history must be a list']
    errors: list[str] = []
    if len(history) != n_decisions or n_proposals >= n_iter or len(history) < n_init:
        errors.append('candidate_pool_exhausted study history/proposals disagree with exhaustion bounds')
    _, first_stop = _consecutive_failure_streak(history, max_consecutive_failures)
    if first_stop is not None:
        errors.append(f'candidate_pool_exhausted archive reached K_fail_stop earlier at design {first_stop}')
    if method != 'sobol' and len(history) >= n_init and not _bo_has_two_distinct_usable_initial_designs(history, n_init, space_dim):
        errors.append('candidate_pool_exhausted BO study requires at least two distinct usable initial designs')
    return errors


def validate_analytic_prescreen_record(record: Mapping[str, Any], **_kwargs) -> list[str]:
    ps = record.get('analytic_prescreen')
    if ps is not None and not isinstance(ps, Mapping):
        return ['analytic_prescreen must be a mapping when present']
    return []


def audit_fine_check_evidence(
    study_dir: str | Path,
    record: Mapping[str, Any],
    *,
    frozen: Mapping[str, Any] | None = None,
    strict: bool = False,
    allow_incomplete_study: bool = False,
) -> dict[str, Any]:
    root = Path(study_dir).resolve()
    errors: list[str] = []
    if not isinstance(record, Mapping) or record.get('format') != PARAMETRIC_OPTIMIZATION_FORMAT:
        errors.append(f'expected {PARAMETRIC_OPTIMIZATION_FORMAT} study record')
    if frozen is None:
        fpath = root / 'optimization-input.json'
        if fpath.is_file():
            try:
                frozen = json.loads(fpath.read_text(encoding='utf-8'))
            except Exception as exc:
                errors.append(f'invalid optimization-input.json: {exc}')
    history = record.get('history') if isinstance(record.get('history'), list) else []
    audited_fine_checks: dict[int, dict[str, Any]] = {}
    raw_fcs = record.get('fine_checks') if isinstance(record.get('fine_checks'), Mapping) else {}
    for k, v in raw_fcs.items():
        try:
            idx = int(k)
        except (TypeError, ValueError):
            errors.append(f'invalid fine_checks key: {k!r}')
            continue
        if isinstance(v, Mapping):
            fc_doc = dict(v)
            rec_rel = fc_doc.get('record_file')
            if isinstance(rec_rel, str) and (root / rec_rel).is_file():
                try:
                    fc_doc = json.loads((root / rec_rel).read_text(encoding='utf-8'))
                except Exception as exc:
                    errors.append(f'design {idx}: invalid fine_check.json: {exc}')
            audited_fine_checks[idx] = fc_doc

    audited_deferrals: dict[int, dict[str, Any]] = {}
    raw_defs = record.get('auto_fine_check_deferrals') if isinstance(record.get('auto_fine_check_deferrals'), Mapping) else {}
    for k, v in raw_defs.items():
        try:
            idx = int(k)
        except (TypeError, ValueError):
            continue
        if isinstance(v, Mapping):
            audited_deferrals[idx] = dict(v)

    coarse_ev_by_idx: dict[int, dict[str, Any]] = {}
    if not errors and isinstance(frozen, Mapping) and 'parametric_space' in frozen:
        try:
            space, reqs, policy, expected_cids = _reconstruct_space_and_policy(frozen)
            for row in history:
                if not isinstance(row, Mapping) or row.get('status') != 'completed':
                    continue
                idx = row.get('index')
                rel_dir = row.get('directory')
                if type(idx) is int and isinstance(rel_dir, str) and (root / rel_dir / 'batch.json').is_file():
                    coarse_ev_by_idx[idx] = _load_batch_evidence(
                        root / rel_dir, reqs, expected_cids, policy,
                        label=f'coarse design {idx}', expected_grid=space.coarse_grid,
                        water_margin_mode='optional',
                    )
        except Exception as exc:
            errors.append(str(exc))

    rec_summary: dict[str, Any] | None = None
    if not errors:
        try:
            fc_cfg = record.get('fine_check_config')
            if fc_cfg is None and isinstance(frozen, Mapping) and frozen.get('fine_check') is not None:
                fc_cfg = normalize_fine_check_config(frozen['fine_check'])
            audited_record = {
                **dict(record),
                'fine_checks': {str(k): v for k, v in audited_fine_checks.items()},
                'auto_fine_check_deferrals': {str(k): v for k, v in audited_deferrals.items()},
                'fine_check_config': fc_cfg,
            }
            rec_summary = expected_study_recommendation_summary(audited_record, fine_check_config=fc_cfg)
        except Exception as exc:
            errors.append(str(exc))

    if errors and strict:
        raise FineCheckEvidenceError('; '.join(errors))
    water_margins = {
        idx: _annotate_water_margin_stage(ev['water_subcooling_margin'], 'raw_coarse')
        for idx, ev in coarse_ev_by_idx.items()
    }
    return {
        'valid': not errors,
        'errors': errors,
        'checked_indices': sorted(audited_fine_checks),
        'audited_fine_checks': audited_fine_checks,
        'audited_deferrals': audited_deferrals,
        'audited_coarse_evidence': coarse_ev_by_idx,
        'audited_coarse_water_margins': water_margins,
        'recommendation_summary': rec_summary,
    }

@contextmanager
def _acquire_study_lock(study_dir: Path, *, timeout_s: float = 15.0):
    lock_path = study_dir / '.tm1-study.lock'
    deadline = monotonic() + timeout_s
    while True:
        try:
            with hold_lock(lock_path):
                yield
                return
        except LockBusy:
            if monotonic() >= deadline:
                raise
            sleep(0.05)

def _snapshot_study_readonly_to_staging(source_dir: Path, destination_dir: Path) -> tuple[Path, Path]:
    src = source_dir.resolve(strict=True)
    dst = _outside_saved_search(src, destination_dir, 'the fine-check output directory must be outside the source study')
    if dst.exists():
        raise FileExistsError(f'The fine-check output directory exists: {dst}')
    src_in = src / 'optimization-input.json'
    src_rep = src / 'optimization.json'
    if not src_in.is_file() or not src_rep.is_file():
        raise FineCheckEvidenceError('study_dir must contain optimization-input.json and optimization.json')

    dst.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = dst.parent / f'.staging_{dst.name}_{uuid4().hex[:12]}'
    in_before = src_in.read_bytes()
    rep_before = src_rep.read_bytes()
    try:
        shutil.copytree(
            src,
            stage_dir,
            copy_function=copy_saved_file,
            ignore=lambda directory, names: {'.tm1-study.lock'} if Path(directory) == src else set(),
        )
        in_after = src_in.read_bytes()
        rep_after = src_rep.read_bytes()
        if (
            in_before != in_after
            or rep_before != rep_after
            or (stage_dir / 'optimization-input.json').read_bytes() != in_before
            or (stage_dir / 'optimization.json').read_bytes() != rep_before
        ):
            raise FineCheckEvidenceError('source study changed during read-only snapshot copy')
        return stage_dir, dst
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

def _publish_staged_study_dir(stage_dir: Path, target_dir: Path, control: RunControl) -> None:
    control.check_cancelled()
    lock_file = stage_dir / '.tm1-study.lock'
    if lock_file.exists():
        try:
            lock_file.unlink()
        except OSError:
            pass
    if target_dir.exists():
        raise FileExistsError(f'The fine-check output directory exists: {target_dir}')
    os.replace(stage_dir, target_dir)

def _check_pause(pause_check, study_dir: Path) -> None:
    if pause_check is not None and pause_check():
        raise PausedRun(study_dir / 'optimization.json')

def _run_single_point_solve(
    *, study_dir: Path, design_index: int, row: Mapping[str, Any], space: ParametricSpace,
    requirements: Mapping[str, Any], policy: Mapping[str, Any], expected_cids: Sequence[str],
    fine_grid: tuple[int, int, int], fine_fixed_port_x_cells: tuple[int, ...] | None,
    fine_metric_tol: float, fine_dp_metric_tol: float = FINE_DP_METRIC_TOL, trigger: str,
    control: RunControl, workers: int | None, on_update=None, pause_check=None,
    allow_water_subcooling_deferral: bool = False, water_pairs: Sequence[tuple[str, str]] = (),
    water_tier_subcool_K: float = FINE_CHECK_WATER_SUBCOOLING_TIER_K,
    water_tier_prop_bias_K: float = FINE_CHECK_WATER_PROP_BIAS_FLOOR_K,
    water_bias_source_indices: Sequence[int] = (), enforce_water_prop_ceiling: bool | None = None,
) -> tuple[Path, dict[str, Any], str, bool]:
    control.check_cancelled()
    _check_pause(pause_check, study_dir)
    raw_coarse_inputs = space.build_condition_configs(row['x_decision'])
    raw_coarse_ev = _load_batch_evidence(
        study_dir / row['directory'], requirements, expected_cids, policy,
        label=f'coarse design {design_index}', expected_grid=space.coarse_grid,
        expected_fixed_port_x_cells=space.base_config.flags.fixed_port_x_cells,
        expected_inputs=raw_coarse_inputs, water_margin_mode='require',
    )
    rounding = round_parametric_design(space, row['x_decision'])
    fine_root = study_dir / 'fine_checks'
    fine_root.mkdir(parents=True, exist_ok=True)
    run_tag = uuid4().hex[:12]
    staging_dir = fine_root / f'.staging_design_{design_index:04d}_{run_tag}'
    rc_staging_dir = fine_root / f'.staging_coarse_{design_index:04d}_{run_tag}'
    final_rel_dir = f'fine_checks/design_{design_index:04d}_{run_tag}'
    started = perf_counter()
    coarse_fixed = list(space.base_config.flags.fixed_port_x_cells) if space.base_config.flags.fixed_port_x_cells is not None else None
    fine_fixed = list(fine_fixed_port_x_cells) if fine_fixed_port_x_cells is not None else None

    def _write_staged(record: dict[str, Any], filename: str, is_def: bool):
        rpath = staging_dir / filename
        write_text(rpath, json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
        return staging_dir, record, _sha256_file(rpath), is_def

    def _make_fc(*, rc_ev, fine_ev, rc_dir, status, fail_kind, flips, comparison=None, diag_cmp=None,
                 fine_obj=None, fine_chk=None, phys_fail=(), qual_flips=(), du_c=None, dr_c=None, du_f=None, dr_f=None):
        return {
            'format': FINE_CHECK_FORMAT, 'design_index': design_index, 'trigger': trigger,
            'directory': final_rel_dir, 'record_file': f'{final_rel_dir}/fine_check.json',
            'coarse_grid': list(space.coarse_grid), 'fine_grid': list(fine_grid),
            'coarse_fixed_port_x_cells': coarse_fixed, 'fine_fixed_port_x_cells': fine_fixed,
            'fine_metric_tol': float(fine_metric_tol), 'fine_dp_metric_tol': float(fine_dp_metric_tol),
            'policy': deepcopy(policy),
            'rounding': {
                **rounding, 'coarse_rounded_directory': rc_dir,
                'raw_coarse_objectives': deepcopy(raw_coarse_ev['objectives']),
                'rounded_coarse_objectives': deepcopy(rc_ev['objectives']) if rc_ev else None,
                'fine_objectives': deepcopy(fine_obj),
                'delta_U_coarse': du_c, 'delta_R_coarse': dr_c, 'delta_U_fine': du_f, 'delta_R_fine': dr_f,
            },
            'low_re_heat_share': _build_low_re_record(raw_coarse_ev, rc_ev, fine_ev),
            'water_subcooling_margin': _build_water_subcooling_record(raw_coarse_ev, rc_ev, fine_ev),
            'point_verification_status': status, 'failure_kind': fail_kind, 'flip_reasons': list(flips),
            'comparison': comparison, 'diagnostic_comparison': diag_cmp,
            'raw_coarse_summary': raw_coarse_ev['stage_summary'],
            'coarse_summary': rc_ev['stage_summary'] if rc_ev else None,
            'fine_summary': fine_ev['stage_summary'] if fine_ev else None,
            'fine_objectives': fine_obj, 'fine_constraint_checks': fine_chk,
            'physical_failures': list(phys_fail), 'qualification_flips': list(qual_flips),
            'per_side_accuracy_statement': deepcopy(PER_SIDE_ACCURACY_STATEMENT),
            'elapsed_s': float(perf_counter() - started),
        }

    def _run_batch(inputs, out_dir, mid_ckpt):
        extra = {'pause_check': pause_check} if pause_check is not None else {}
        evaluate_compact_condition_batch(
            inputs, output_dir=out_dir, baseline=None, control=control, workers=worker_count,
            resume_saved=False, allow_nu_re_extrapolation=False,
            allow_low_re_corners=policy['allow_low_re_corners'],
            max_low_re_heat_share=policy['max_low_re_heat_share'],
            allow_df_speed_admission=policy['allow_df_speed_admission'],
            allow_calibration_transfer=policy['allow_calibration_transfer'],
            mid_solve_checkpoint=mid_ckpt, low_re_eligibility_cap=policy['max_low_re_heat_share'],
            include_low_re_margin=policy['allow_low_re_corners'],
            collect_water_subcooling_margin=True, on_update=on_update, **extra,
        )

    try:
        control.check_cancelled()
        _check_pause(pause_check, study_dir)
        if not rounding['analytic_feasible']:
            staging_dir.mkdir(parents=True, exist_ok=False)
            rec = _make_fc(rc_ev=None, fine_ev=None, rc_dir=None, status='flipped', fail_kind='rounding_analytic',
                           flips=[f'rounding_analytic_reject:{r}' for r in rounding['analytic_reasons']])
            return _write_staged(rec, 'fine_check.json', False)

        rounded_x = rounding['rounded_x_decision']
        assert rounded_x is not None
        rounded_space = _space_with_rounded_ports(space, rounding)
        worker_count = condition_worker_count(workers, len(expected_cids), control)
        if rounding['same_as_raw']:
            rounded_coarse_ev, rc_rel_dir = raw_coarse_ev, str(row['directory'])
        else:
            rc_inputs = rounded_space.build_condition_configs(rounded_x)
            _run_batch(rc_inputs, rc_staging_dir, False)
            control.check_cancelled()
            _check_pause(pause_check, study_dir)
            rounded_coarse_ev = _load_batch_evidence(
                rc_staging_dir, requirements, expected_cids, policy,
                label=f'rounded coarse design {design_index}', expected_grid=space.coarse_grid,
                expected_fixed_port_x_cells=space.base_config.flags.fixed_port_x_cells,
                expected_inputs=rc_inputs, require_completed_batch=True, water_margin_mode='require',
            )
            rc_rel_dir = f'{final_rel_dir}/coarse_rounded'

        du_c, dr_c = _compute_objective_deltas(raw_coarse_ev['objectives'], rounded_coarse_ev['objectives'])
        rc_flips = [] if rounded_coarse_ev['physical_failures'] else _rounding_coarse_flip_reasons(raw_coarse_ev, rounded_coarse_ev)
        if rounded_coarse_ev['physical_failures'] or rc_flips:
            staging_dir.mkdir(parents=True, exist_ok=False)
            if not rounding['same_as_raw']:
                os.replace(rc_staging_dir, staging_dir / 'coarse_rounded')
            if rounded_coarse_ev['physical_failures']:
                st, fk, fl = 'fine_failed_physical', str(rounded_coarse_ev['physical_failures'][0].get('failure_kind', 'other')), []
            else:
                st = 'flipped'
                fk = str(rounded_coarse_ev['qualification_flips'][0].get('failure_kind', 'applicability')) if rounded_coarse_ev['qualification_flips'] else None
                fl = rc_flips
            rec = _make_fc(rc_ev=rounded_coarse_ev, fine_ev=None, rc_dir=rc_rel_dir, status=st, fail_kind=fk, flips=fl,
                           phys_fail=rounded_coarse_ev['physical_failures'], qual_flips=rounded_coarse_ev['qualification_flips'],
                           du_c=du_c, dr_c=dr_c)
            return _write_staged(rec, 'fine_check.json', False)

        if allow_water_subcooling_deferral and water_pairs:
            enforce_prop = not resolve_preparation_extrap_allow(space.base_config) if enforce_water_prop_ceiling is None else bool(enforce_water_prop_ceiling)
            prop_upper_K = _water_prop_upper_K()
            t_kw = dict(b_subcool_K=float(water_tier_subcool_K), b_prop_K=float(water_tier_prop_bias_K),
                        prop_upper_K=prop_upper_K, enforce_prop_ceiling=enforce_prop)
            raw_t1, _, raw_mm, raw_tm = _water_tier_metrics(raw_coarse_ev.get('water_subcooling_margin'), water_pairs, **t_kw)
            rc_t1, _, rc_mm, rc_tm = _water_tier_metrics(rounded_coarse_ev.get('water_subcooling_margin'), water_pairs, **t_kw)
            if raw_t1 and not rc_t1:
                def_dir = f'fine_checks/deferral_design_{design_index:04d}_{run_tag}'
                staging_dir.mkdir(parents=True, exist_ok=False)
                if not rounding['same_as_raw']:
                    os.replace(rc_staging_dir, staging_dir / 'coarse_rounded')
                def_rec: dict[str, Any] = {
                    'format': DEFERRAL_FORMAT, 'design_index': design_index, 'trigger': 'automatic',
                    'directory': def_dir, 'record_file': f'{def_dir}/deferral.json',
                    'reason': 'rounded_coarse_water_subcooling_below_tier',
                    'tier_threshold_K': float(water_tier_subcool_K),
                    'water_prop_upper_K': float(prop_upper_K) if enforce_prop else None,
                    'water_tmax_bias_K': float(water_tier_prop_bias_K) if enforce_prop else None,
                    'bias_source_indices': sorted(int(v) for v in water_bias_source_indices),
                    'raw_coarse_min_margin_lo_K': float(raw_mm) if raw_mm is not None else None,
                    'rounded_coarse_min_margin_lo_K': float(rc_mm) if rc_mm is not None else None,
                    'raw_coarse_max_tmax_K': float(raw_tm) if raw_tm is not None else None,
                    'rounded_coarse_max_tmax_K': float(rc_tm) if rc_tm is not None else None,
                    'coarse_grid': list(space.coarse_grid), 'coarse_fixed_port_x_cells': coarse_fixed,
                    'policy': deepcopy(policy),
                    'rounding': {
                        **rounding,
                        'coarse_rounded_directory': str(row['directory']) if rounding['same_as_raw'] else f'{def_dir}/coarse_rounded',
                        'raw_coarse_objectives': deepcopy(raw_coarse_ev['objectives']),
                        'rounded_coarse_objectives': deepcopy(rounded_coarse_ev['objectives']),
                        'fine_objectives': None, 'delta_U_coarse': du_c, 'delta_R_coarse': dr_c,
                        'delta_U_fine': None, 'delta_R_fine': None,
                    },
                    'water_subcooling_margin': _build_water_subcooling_record(raw_coarse_ev, rounded_coarse_ev, None),
                    'raw_coarse_summary': raw_coarse_ev['stage_summary'],
                    'coarse_summary': rounded_coarse_ev['stage_summary'],
                    'elapsed_s': float(perf_counter() - started),
                }
                return _write_staged(def_rec, 'deferral.json', True)

        fine_inputs = build_fine_condition_configs(rounded_space, rounded_x, fine_grid, fine_fixed_port_x_cells)
        control.check_cancelled()
        _check_pause(pause_check, study_dir)
        _run_batch(fine_inputs, staging_dir, True)
        control.check_cancelled()
        _check_pause(pause_check, study_dir)
        if not rounding['same_as_raw']:
            os.replace(rc_staging_dir, staging_dir / 'coarse_rounded')
        fine_ev = _load_batch_evidence(
            staging_dir, requirements, expected_cids, policy,
            label=f'fine design {design_index}', expected_grid=fine_grid,
            expected_fixed_port_x_cells=fine_fixed_port_x_cells, expected_inputs=fine_inputs,
            require_completed_batch=True, water_margin_mode='require',
        )
        verdict = _evaluate_fine_vs_coarse(rounded_coarse_ev, fine_ev, fine_metric_tol=fine_metric_tol, fine_dp_metric_tol=fine_dp_metric_tol)
        du_f, dr_f = _compute_objective_deltas(raw_coarse_ev['objectives'], verdict['fine_objectives'])
        rec = _make_fc(
            rc_ev=rounded_coarse_ev, fine_ev=fine_ev, rc_dir=rc_rel_dir,
            status=verdict['point_verification_status'], fail_kind=verdict['failure_kind'], flips=verdict['flip_reasons'],
            comparison=verdict['comparison'], diag_cmp=verdict['diagnostic_comparison'],
            fine_obj=verdict['fine_objectives'], fine_chk=verdict['fine_constraint_checks'],
            phys_fail=verdict['physical_failures'], qual_flips=verdict['qualification_flips'],
            du_c=du_c, dr_c=dr_c, du_f=du_f, dr_f=dr_f,
        )
        return _write_staged(rec, 'fine_check.json', False)
    except PausedRun as exc:
        shutil.rmtree(rc_staging_dir, ignore_errors=True)
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise PausedRun(study_dir / 'optimization.json') from exc
    except BaseException:
        shutil.rmtree(rc_staging_dir, ignore_errors=True)
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def _check_study_tolerance_consistency(record: Mapping[str, Any], frozen: Mapping[str, Any], *, req_tol: float, req_dp_tol: float) -> None:
    raw_stored = record.get('fine_check_config') or frozen.get('fine_check')
    stored = normalize_fine_check_config(raw_stored) if raw_stored is not None else None
    if stored is not None and (float(stored['fine_metric_tol']) != req_tol or float(stored['fine_dp_metric_tol']) != req_dp_tol):
        raise FineCheckBudgetConflictError('requested fine-check tolerances differ from study stored tolerances')
    for key, entry in (record.get('fine_checks') or {}).items():
        if isinstance(entry, Mapping) and (entry.get('fine_metric_tol') != req_tol or entry.get('fine_dp_metric_tol') != req_dp_tol):
            raise FineCheckBudgetConflictError(f'design {key}: committed fine-check tolerances differ from requested')


def _commit_staged_entry(
    study_dir: Path, design_index: int, staging_dir: Path, record_doc: dict[str, Any], record_sha: str,
    *, is_deferral: bool, base_fingerprint: str, expected_revision: int | None = None,
    control: RunControl = RunControl(), pause_check=None, budget_cfg: Mapping[str, Any] | None = None,
    time_to_first_verified_s: float | None = None, auto_fine_check_elapsed_s: float | None = None,
) -> dict[str, Any]:
    input_path, report_path = study_dir / 'optimization-input.json', study_dir / 'optimization.json'
    final_dir = study_dir / Path(str(record_doc['directory']))
    filename = 'deferral.json' if is_deferral else 'fine_check.json'
    try:
        with _acquire_study_lock(study_dir):
            control.check_cancelled()
            _check_pause(pause_check, study_dir)
            if not input_path.is_file() or not report_path.is_file():
                raise FineCheckEvidenceError('study files disappeared before commit')
            frozen = json.loads(input_path.read_text(encoding='utf-8'))
            latest = json.loads(report_path.read_text(encoding='utf-8'))
            if latest.get('status') != 'completed':
                raise ValueError(f'fine checks require a completed study, got status={latest.get("status")!r}')
            if _study_coarse_fingerprint(input_path, latest) != base_fingerprint:
                raise FineCheckEvidenceError('concurrent tamper detected before commit')
            audit_fine_check_evidence(study_dir, latest, frozen=frozen, strict=True)
            cur_rev = int(latest.get('recommendation_revision', 0))
            if expected_revision is not None and cur_rev != expected_revision:
                raise StaleRecommendationError(f'expected revision {expected_revision}, got {cur_rev}')
            checks = latest.setdefault('fine_checks', {})
            defs = latest.setdefault('auto_fine_check_deferrals', {})
            if str(design_index) in checks or (is_deferral and str(design_index) in defs):
                raise StaleRecommendationError(f'design {design_index} already committed at revision {cur_rev}')
            if not is_deferral:
                _check_study_tolerance_consistency(latest, frozen, req_tol=float(record_doc['fine_metric_tol']), req_dp_tol=float(record_doc['fine_dp_metric_tol']))
            if is_deferral or record_doc.get('trigger') == 'automatic':
                eff_cfg = latest.get('fine_check_config') or budget_cfg
                auto_att, _, allowed, _ = _auto_budget_state(latest, normalize_fine_check_config(eff_cfg) if eff_cfg is not None else None)
                need = auto_att + 1 if is_deferral else auto_att
                if need >= allowed or need >= MAX_AUTO_FINE_CHECKS:
                    raise StaleRecommendationError(f'automatic fine-check budget exhausted ({auto_att}/{allowed})')
            sbytes = (staging_dir / filename).read_bytes()
            if _sha256_bytes(sbytes) != record_sha:
                raise FineCheckEvidenceError(f'design {design_index}: staged {filename} SHA mismatch')
            staged_doc = json.loads(sbytes.decode('utf-8'))
            new_rev = cur_rev + 1
            entry = {**staged_doc, 'design_index': design_index, 'record_sha256': record_sha, 'published_revision': new_rev}
            entry.pop('format', None)
            entry.pop('policy', None)
            entry.pop('per_side_accuracy_statement', None)
            (defs if is_deferral else checks)[str(design_index)] = entry
            latest['recommendation_revision'] = new_rev
            fc_sum = latest.setdefault('fine_check_summary', {})
            if time_to_first_verified_s is not None and fc_sum.get('time_to_first_verified_s') is None:
                fc_sum['time_to_first_verified_s'] = float(time_to_first_verified_s)
            if auto_fine_check_elapsed_s is not None:
                fc_sum['auto_fine_check_elapsed_s'] = float(auto_fine_check_elapsed_s)
            apply_parametric_recommendations(latest)
            payload = json.dumps(latest, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
            os.replace(staging_dir, final_dir)
            try:
                write_text(report_path, payload)
            except BaseException:
                shutil.rmtree(final_dir, ignore_errors=True)
                raise
            return latest
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def _select_next_auto_candidate(
    rec: Mapping[str, Any], space: ParametricSpace, *, k_fine: int, objective_mode: str,
    verified_water_margins: Mapping[int, Mapping[str, Any] | None] | None = None,
    enforce_water_prop_ceiling: bool | None = None,
) -> tuple[int | None, bool]:
    history = rec.get('history') or ()
    fine_checks = rec.get('fine_checks') or {}
    deferred_set = {int(k) for k in (rec.get('auto_fine_check_deferrals') or {}) if isinstance(k, str) and k.isdigit()}
    water_pairs = _study_water_pairs(space)
    enforce_prop = not resolve_preparation_extrap_allow(space.base_config) if enforce_water_prop_ceiling is None else bool(enforce_water_prop_ceiling)
    prop_upper_K = _water_prop_upper_K() if water_pairs else 0.0
    b_subcool_K, b_prop_K, _ = _effective_water_tier_thresholds(fine_checks, water_pairs)
    by_idx = {int(r['index']): r for r in history if isinstance(r, Mapping) and 'index' in r}

    f_active, f_passed, f_pending, e_active, e_passed = [], set(), 0, [], set()
    for row in history:
        if not isinstance(row, Mapping) or row.get('status') != 'completed' or not bool(row.get('feasible')):
            continue
        idx = int(row['index'])
        st = str((fine_checks.get(str(idx)) or {}).get('point_verification_status', 'pending_fine_check'))
        if row.get('coarse_formal_eligible'):
            if st == 'passed_formal':
                f_passed.add(idx); f_active.append(idx)
            elif st == 'pending_fine_check':
                f_pending += 1; f_active.append(idx)
        elif row.get('coarse_exploration_eligible'):
            if st == 'passed_exploration':
                e_passed.add(idx); e_active.append(idx)
            elif st == 'pending_fine_check':
                e_active.append(idx)

    def _pick(pool: list[int], passed: set[int]) -> tuple[int | None, bool]:
        if len(passed) >= k_fine:
            return None, False
        if not water_pairs:
            for idx in select_representative_points(history, pool, objective_mode=objective_mode, k_target=k_fine):
                if str(idx) not in fine_checks:
                    return idx, False
            return None, False
        rows = [by_idx[i] for i in sorted(set(pool)) if i in by_idx]
        if not rows:
            return None, False
        front = [int(r['index']) for r, keep in zip(rows, _pareto_mask_max(_objective_matrix(rows, objective_mode, use_fine=False))) if keep]
        t1_pass, t1_unk, t2_pass, t2_unk, headrooms = set(), [], set(), [], {}
        for idx in front:
            wm = verified_water_margins[idx] if verified_water_margins and idx in verified_water_margins else by_idx[idx].get('water_subcooling_margin')
            is_t1, hr, _, _ = _water_tier_metrics(wm, water_pairs, b_subcool_K=b_subcool_K, b_prop_K=b_prop_K, prop_upper_K=prop_upper_K, enforce_prop_ceiling=enforce_prop)
            headrooms[idx] = hr
            if idx in passed:
                (t1_pass if is_t1 else t2_pass).add(idx)
            elif str(idx) not in fine_checks and idx not in deferred_set:
                (t1_unk if is_t1 else t2_unk).append(idx)
        if t1_unk:
            for idx in select_representative_points(history, sorted(t1_pass | set(t1_unk)), objective_mode=objective_mode, k_target=k_fine):
                if str(idx) not in fine_checks and idx not in deferred_set:
                    rem = [i for i in t1_unk if i != idx]
                    has_other = bool(rem) and any(str(i) not in fine_checks and i not in deferred_set and i != idx for i in select_representative_points(history, sorted(t1_pass | set(rem)), objective_mode=objective_mode, k_target=k_fine))
                    return idx, has_other
            return None, False
        if t1_pass or not t2_unk:
            return None, False
        groups: dict[tuple[int, float], list[int]] = {}
        for idx in sorted(t2_pass | set(t2_unk)):
            hr = headrooms[idx]
            groups.setdefault((0, -float(hr)) if hr is not None else (1, 0.0), []).append(idx)
        higher = 0
        for gkey in sorted(groups):
            gm = groups[gkey]
            if not [i for i in gm if i not in t2_pass]:
                higher += len(gm)
                continue
            if k_fine - higher <= 0:
                return None, False
            for idx in select_representative_points(history, gm, objective_mode=objective_mode, k_target=k_fine - higher):
                if str(idx) not in fine_checks and idx not in deferred_set:
                    return idx, False
            higher += sum(1 for i in gm if i in t2_pass)
        return None, False

    if f_active:
        cand, other = _pick(f_active, f_passed)
        if cand is not None or f_passed or f_pending > 0:
            return cand, other
    return _pick(e_active, e_passed) if e_active else (None, False)


def verify_parametric_design(
    study_dir: str | Path, design_index: int, *, output_dir: str | Path | None = None,
    fine_grid: Sequence[int] | None = None, fine_fixed_port_x_cells: Sequence[int] | None = None,
    fine_metric_tol: float = FINE_METRIC_TOL, fine_dp_metric_tol: float = FINE_DP_METRIC_TOL,
    expected_revision: int | None = None, control: RunControl = RunControl(), workers: int | None = None, on_update=None,
) -> dict[str, Any]:
    reject_boolean(design_index)
    if type(design_index) is not int or design_index < 0:
        raise ValueError(f'design_index must be an integer >= 0, got {design_index!r}')
    if expected_revision is not None:
        reject_boolean(expected_revision)
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError(f'expected_revision must be an integer >= 0, got {expected_revision!r}')
    tol, dp_tol = validate_fine_metric_tol(fine_metric_tol), validate_fine_dp_metric_tol(fine_dp_metric_tol)
    control.check_cancelled()
    source_dir = Path(study_dir).resolve(strict=True)
    stage_dir, target_dir = _snapshot_study_readonly_to_staging(source_dir, Path(output_dir)) if output_dir is not None else (None, None)
    work_dir = stage_dir if stage_dir is not None else source_dir
    try:
        with _acquire_study_lock(work_dir):
            input_path, report_path = work_dir / 'optimization-input.json', work_dir / 'optimization.json'
            if not input_path.is_file() or not report_path.is_file():
                raise FineCheckEvidenceError('study_dir must contain optimization-input.json and optimization.json')
            frozen = json.loads(input_path.read_text(encoding='utf-8'))
            record = json.loads(report_path.read_text(encoding='utf-8'))
            if record.get('status') != 'completed':
                raise ValueError(f'fine checks require a completed study, got status={record.get("status")!r}')
            space, requirements, policy, expected_cids = _reconstruct_space_and_policy(frozen, check_runtime_extrap_drift=True)
            audit_fine_check_evidence(work_dir, record, frozen=frozen, strict=True)
            resolved_grid, resolved_fixed = resolve_parametric_fine_grid(space, fine_grid=fine_grid, fine_fixed_port_x_cells=fine_fixed_port_x_cells)
            history = record.get('history') or []
            if design_index >= len(history) or history[design_index].get('status') != 'completed':
                raise ValueError(f'design_index {design_index} is not a completed parametric design')
            cur_rev = int(record.get('recommendation_revision', 0))
            if expected_revision is not None and cur_rev != expected_revision:
                raise StaleRecommendationError(f'expected revision {expected_revision}, got {cur_rev}')
            if str(design_index) in (record.get('fine_checks') or {}):
                raise StaleRecommendationError(f'design {design_index} already has a committed fine check')
            _check_study_tolerance_consistency(record, frozen, req_tol=tol, req_dp_tol=dp_tol)
            base_fp = _study_coarse_fingerprint(input_path, record)
            row = deepcopy(history[design_index])

        staging_dir, fc_record, record_sha, _ = _run_single_point_solve(
            study_dir=work_dir, design_index=design_index, row=row, space=space, requirements=requirements,
            policy=policy, expected_cids=expected_cids, fine_grid=resolved_grid, fine_fixed_port_x_cells=resolved_fixed,
            fine_metric_tol=tol, fine_dp_metric_tol=dp_tol, trigger='on_demand', control=control, workers=workers, on_update=on_update,
        )
        result = _commit_staged_entry(
            work_dir, design_index, staging_dir, fc_record, record_sha, is_deferral=False,
            base_fingerprint=base_fp, expected_revision=expected_revision, control=control,
        )
        if stage_dir is not None and target_dir is not None:
            _publish_staged_study_dir(stage_dir, target_dir, control)
        return result
    except BaseException:
        if stage_dir is not None:
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def run_automatic_fine_checks(
    study_dir: str | Path, *, output_dir: str | Path | None = None, fine_check: Mapping[str, Any] | None = None,
    expected_revision: int | None = None, control: RunControl = RunControl(), workers: int | None = None,
    on_update=None, pause_check=None, _progress: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = normalize_fine_check_config(fine_check) if fine_check is not None else default_fine_check_config(enabled=True)
    assert cfg is not None
    if expected_revision is not None:
        reject_boolean(expected_revision)
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError(f'expected_revision must be an integer >= 0, got {expected_revision!r}')
    control.check_cancelled()
    source_dir = Path(study_dir).resolve(strict=True)
    _check_pause(pause_check, source_dir)
    stage_dir, publish_target = _snapshot_study_readonly_to_staging(source_dir, Path(output_dir)) if output_dir is not None else (None, None)
    work_dir = stage_dir if stage_dir is not None else source_dir
    try:
        with _acquire_study_lock(work_dir):
            control.check_cancelled()
            _check_pause(pause_check, work_dir)
            input_path, report_path = work_dir / 'optimization-input.json', work_dir / 'optimization.json'
            if not input_path.is_file() or not report_path.is_file():
                raise FineCheckEvidenceError('study_dir must contain optimization-input.json and optimization.json')
            frozen = json.loads(input_path.read_text(encoding='utf-8'))
            latest = json.loads(report_path.read_text(encoding='utf-8'))
            if latest.get('status') != 'completed':
                raise ValueError(f'fine checks require a completed study, got status={latest.get("status")!r}')
            space, requirements, policy, expected_cids = _reconstruct_space_and_policy(frozen, check_runtime_extrap_drift=True)
            verified_wm = audit_fine_check_evidence(work_dir, latest, frozen=frozen, strict=True)['audited_coarse_water_margins']
            resolved_grid, resolved_fixed = resolve_parametric_fine_grid(space, fine_grid=cfg['fine_grid'], fine_fixed_port_x_cells=cfg['fine_fixed_port_x_cells'])
            cur_rev = int(latest.get('recommendation_revision', 0))
            if expected_revision is not None and cur_rev != expected_revision:
                raise StaleRecommendationError(f'expected revision {expected_revision}, got {cur_rev}')
            _check_study_tolerance_consistency(latest, frozen, req_tol=float(cfg['fine_metric_tol']), req_dp_tol=float(cfg['fine_dp_metric_tol']))
            auto_att, _, allowed, max_chk = _auto_budget_state(latest, cfg)
            if auto_att > allowed or auto_att > max_chk:
                raise FineCheckBudgetConflictError(f'automatic fine_check budget smaller than already recorded ({auto_att})')
            base_fp = _study_coarse_fingerprint(input_path, latest)
            latest['fine_check_config'] = deepcopy(cfg)
            latest.setdefault('fine_checks', {})
            latest.setdefault('auto_fine_check_deferrals', {})
            latest.setdefault('recommendation_revision', cur_rev)
            apply_parametric_recommendations(latest, fine_check_config=cfg)
            write_text(report_path, json.dumps(latest, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
            if _progress is not None:
                _progress.update(revision=cur_rev, fine_check_config=deepcopy(cfg))

        if not cfg['enabled']:
            if stage_dir is not None and publish_target is not None:
                _publish_staged_study_dir(stage_dir, publish_target, control)
            return latest

        k_fine, tol, dp_tol = int(cfg['k_fine']), float(cfg['fine_metric_tol']), float(cfg['fine_dp_metric_tol'])
        obj_mode = str(latest.get('objective_mode', 'pareto_q_dp'))
        water_pairs = _study_water_pairs(space)
        enforce_prop = _enforce_water_prop_ceiling(frozen, space)
        auto_started, first_verified_s = perf_counter(), None

        while True:
            control.check_cancelled()
            _check_pause(pause_check, work_dir)
            auto_att, _, allowed, _ = _auto_budget_state(latest, cfg)
            if auto_att >= allowed or auto_att >= MAX_AUTO_FINE_CHECKS:
                break
            b_sub, b_prop, bias_src = _effective_water_tier_thresholds(latest.get('fine_checks') or {}, water_pairs)
            next_idx, has_other = _select_next_auto_candidate(
                latest, space, k_fine=k_fine, objective_mode=obj_mode,
                verified_water_margins=verified_wm, enforce_water_prop_ceiling=enforce_prop,
            )
            if next_idx is None:
                break
            allow_defer = bool(water_pairs and has_other and auto_att + 1 < allowed and auto_att + 1 < MAX_AUTO_FINE_CHECKS)
            staging_dir, staged_rec, record_sha, is_def = _run_single_point_solve(
                study_dir=work_dir, design_index=next_idx, row=deepcopy(latest['history'][next_idx]),
                space=space, requirements=requirements, policy=policy, expected_cids=expected_cids,
                fine_grid=resolved_grid, fine_fixed_port_x_cells=resolved_fixed,
                fine_metric_tol=tol, fine_dp_metric_tol=dp_tol, trigger='automatic', control=control,
                workers=workers, on_update=on_update, pause_check=pause_check,
                allow_water_subcooling_deferral=allow_defer, water_pairs=water_pairs,
                water_tier_subcool_K=b_sub, water_tier_prop_bias_K=b_prop,
                water_bias_source_indices=bias_src, enforce_water_prop_ceiling=enforce_prop,
            )
            elapsed_now = perf_counter() - auto_started
            if not is_def and first_verified_s is None and staged_rec['point_verification_status'] in ('passed_formal', 'passed_exploration'):
                first_verified_s = elapsed_now
            latest = _commit_staged_entry(
                work_dir, next_idx, staging_dir, staged_rec, record_sha, is_deferral=is_def,
                base_fingerprint=base_fp, expected_revision=int(latest.get('recommendation_revision', 0)),
                control=control, pause_check=pause_check, budget_cfg=cfg,
                time_to_first_verified_s=None if is_def else first_verified_s,
                auto_fine_check_elapsed_s=elapsed_now,
            )
            if _progress is not None:
                _progress.update(revision=int(latest.get('recommendation_revision', 0)), fine_check_config=deepcopy(latest.get('fine_check_config')))

        with _acquire_study_lock(work_dir):
            control.check_cancelled()
            _check_pause(pause_check, work_dir)
            latest = json.loads((work_dir / 'optimization.json').read_text(encoding='utf-8'))
            if _study_coarse_fingerprint(work_dir / 'optimization-input.json', latest) != base_fp:
                raise FineCheckEvidenceError('concurrent tamper detected before finalizing automatic fine checks')
            fc_sum = latest.get('fine_check_summary')
            if isinstance(fc_sum, dict):
                fc_sum['auto_fine_check_elapsed_s'] = float(perf_counter() - auto_started)
                if first_verified_s is not None and fc_sum.get('time_to_first_verified_s') is None:
                    fc_sum['time_to_first_verified_s'] = float(first_verified_s)
            write_text(work_dir / 'optimization.json', json.dumps(latest, ensure_ascii=False, allow_nan=False, indent=2) + '\n')

        if stage_dir is not None and publish_target is not None:
            _publish_staged_study_dir(stage_dir, publish_target, control)
        return latest
    except BaseException:
        if stage_dir is not None and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise
