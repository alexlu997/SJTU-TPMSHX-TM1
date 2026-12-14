"""Fine-grid verification, formal-first recommendation, and atomic publication for parametric_v1."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal, ROUND_HALF_UP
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

from tm1.data_types.compute_config import validate_fixed_port_grid
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.file_io.file_snapshot import copy_saved_file
from tm1.file_io.metrics_io import load_metrics
from tm1.file_io.output_lock import LockBusy, hold_lock
from tm1.file_io.text_file import write_text
from tm1.postprocess.research_admission import DEFAULT_MAX_LOW_RE_HEAT_SHARE
from tm1.postprocess.verification_policy import (
    BO_FINE_METRIC_NATIVE_SPECS,
    BO_FINE_METRICS,
    FINE_METRIC_TOL,
    PER_SIDE_ACCURACY_STATEMENT,
    check_fine_grid_flips,
    compare_coarse_fine_metrics,
    detect_transfer_and_extrapolation_flags,
    summarize_stage_conditions,
    validate_fine_metric_tol,
    validate_parametric_research_policy,
    validate_strict_refinement,
)
from tm1.run_control.module_ports import RunControl

from .multi_condition import (
    ConditionInput,
    condition_worker_count,
    evaluate_compact_condition_batch,
    saved_condition_config,
)
from .parametric_objectives import (
    evaluate_parametric_observation,
    validate_parametric_requirements,
)
from .parametric_space import (
    DEFAULT_MIN_CELLS_PER_AXIS,
    DEFAULT_MIN_PORT_WIDTH_M,
    ParametricSpace,
    build_parametric_space,
    check_study_drag_basis_consistency,
)

PARAMETRIC_OPTIMIZATION_FORMAT = 'optimization_parametric_v1'
DEFAULT_FAILURE_EXCLUSION_RADIUS = 0.02
DEFAULT_CONSECUTIVE_FAILURE_STOP = 5
FINE_CHECK_FORMAT = 'parametric_fine_check_v1'
DEFAULT_K_FINE = 3
DEFAULT_MAX_EXTRA_AFTER_FLIPS = 2
DEFAULT_FINE_MAX_CELLS = 72000

ROUND_L_CELL_MM_STEP = Decimal('0.1')
ROUND_T_WALL_MM_STEP = Decimal('0.05')
ROUND_PORT_LENGTH_MM_STEP = Decimal('1')
ROUNDING_RULES_SPEC: dict[str, Any] = {
    'L_cell_mm_step': 0.1,
    't_wall_mm_step': 0.05,
    'port_length_mm_step': 1.0,
    'tie_mode': 'round_half_up',
    'bound_rule': 'clamp_inward_to_nearest_in_box_step',
}
_PORT_ROUNDED_VARS = frozenset({'w_frac', 'in_ctr_frac', 'out_ctr_frac'})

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
    """Return True unless a recorded condition reason names a known non-fatal physical exception."""
    if not isinstance(reason, str) or ':' not in reason:
        return True
    exc_name = reason.split(':', 1)[0].strip()
    if not exc_name or not exc_name.isidentifier():
        return True
    return exc_name not in _NON_FATAL_PHYSICAL_EXCEPTION_NAMES


def _is_fatal_batch_condition_row(cond_row: Mapping[str, Any]) -> bool:
    """Return True if a failed condition row represents a fatal I/O, pool, stage, or unknown error."""
    if cond_row.get('status') != 'failed':
        return False
    if cond_row.get('stage') not in _NON_FATAL_PHYSICAL_STAGES:
        return True
    return _reason_exception_is_fatal(cond_row.get('reason'))


def _batch_has_fatal_failure(batch: Mapping[str, Any]) -> bool:
    """Return True if any failed condition or top-level batch exit indicates a fatal non-physical error."""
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
    """Reject any JSON or resume tampering with parametric low-Re, high-Re, or locked failure-policy switches."""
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
})

# Verified PR 527 fixed-port D+YZ coarse-to-fine grid pairings.
_VERIFIED_FIXED_PORT_FINE_GRIDS: dict[
    tuple[tuple[int, int, int], tuple[int, ...]],
    tuple[tuple[int, int, int], tuple[int, ...]],
] = {
    ((52, 24, 9), (2, 12, 24, 12, 2)): ((104, 32, 18), (4, 24, 48, 24, 4)),
    ((48, 22, 10), (2, 11, 22, 11, 2)): ((96, 40, 18), (4, 22, 44, 22, 4)),
}


class FineCheckEvidenceError(ValueError):
    """Raised when fine-grid evidence is missing, corrupt, or tampered."""

    status = 'fine_missing_or_corrupt'


class StaleRecommendationError(RuntimeError):
    """Raised when a late fine-check result cannot overwrite a newer recommendation."""


def default_fine_check_config(*, enabled: bool = True) -> dict[str, Any]:
    """Return the S2-2 option A default fine-check configuration."""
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
    """Validate and normalize a parametric fine-check configuration mapping."""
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
    if type(k_fine) is not int or k_fine < 1:
        raise ValueError(f'fine_check.k_fine must be an integer >= 1, got {k_fine!r}')
    max_extra = raw.get('max_extra_after_flips', DEFAULT_MAX_EXTRA_AFTER_FLIPS)
    reject_boolean(max_extra)
    if type(max_extra) is not int or max_extra < 0:
        raise ValueError(
            f'fine_check.max_extra_after_flips must be an integer >= 0, got {max_extra!r}'
        )
    max_checks = k_fine + max_extra
    if 'max_fine_checks' in raw:
        raw_max = raw['max_fine_checks']
        reject_boolean(raw_max)
        if type(raw_max) is not int or raw_max != max_checks:
            raise ValueError(
                f'fine_check.max_fine_checks ({raw_max!r}) must equal k_fine + max_extra_after_flips ({max_checks})'
            )
    tol = validate_fine_metric_tol(raw.get('fine_metric_tol', FINE_METRIC_TOL))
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
    }


def _scale_fixed_port_segments(coarse_segs: tuple[int, ...], fine_nx: int) -> tuple[int, ...]:
    """Scale five fixed-port x segments strictly to sum to fine_nx."""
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
    """Resolve a strictly refined 3D fine grid that preserves the coarse grid family."""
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
    """Build strictly refined 3D condition configs for one parametric design."""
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
    """Return boolean mask of non-dominated rows under maximization semantics."""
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
    """Select up to k_target deterministic representative points from active_indices.

    Follows Plan section 3.1:
    - Under pareto_q_dp: compute the coarse non-dominated front on active_indices,
      deduplicate identical (U, R) pairs with tie-break (core_mass_kg, envelope_volume_m3, index),
      then select lowest R, highest U, and normalized nearest ideal compromise (handling zero
      spans cleanly).
    - Under min_mass / min_volume: rank active_indices by the primary objective with deterministic
      tie-breaking and select the top non-dominated candidates (up to k_target).
    """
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

    # Deduplicate identical (U, R) tuples with deterministic (m, V, index) tie-breaking.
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

    # 1. Lowest pressure drop ratio R.
    lowest_r = min(
        remaining,
        key=lambda r: (float(r['objectives']['R']), -float(r['objectives']['U']), *_tie_key(r)),
    )
    selected.append(lowest_r)
    remaining.remove(lowest_r)
    if len(selected) >= k_target or not remaining:
        return [int(r['index']) for r in selected]

    # 2. Highest heat objective U.
    highest_u = min(
        remaining,
        key=lambda r: (-float(r['objectives']['U']), float(r['objectives']['R']), *_tie_key(r)),
    )
    selected.append(highest_u)
    remaining.remove(highest_u)
    if len(selected) >= k_target or not remaining:
        return [int(r['index']) for r in selected]

    # 3. Normalized nearest ideal compromise point (handling zero spans cleanly).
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
        return math.hypot(du, dr)

    knee = min(
        remaining,
        key=lambda r: (ideal_dist(r), float(r['objectives']['R']), -float(r['objectives']['U']), *_tie_key(r)),
    )
    selected.append(knee)
    remaining.remove(knee)

    # For k_target > 3, greedily maximize minimum normalized distance to selected representatives.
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


def _port_cross_span_m(direction: int, L_dom_m: float, H_dom_m: float, Lz_m: float) -> float:
    """Return the primary transverse span [m] of a port face, matching parametric_space."""
    axis = int(direction) // 2
    if axis == 0:
        return float(H_dom_m)
    return float(L_dom_m)


def _round_decimal_in_bounds(
    raw_val: float,
    lo: float,
    hi: float,
    step: Decimal,
) -> tuple[float | None, bool, bool]:
    """Round raw_val to an integer multiple of step, clamping inward to [lo, hi]."""
    def _val(k: int) -> float:
        return float(Decimal(k) * step)

    step_f = float(step)
    k_min = math.ceil((lo - 1e-12) / step_f)
    while _val(k_min) < lo:
        k_min += 1
    while _val(k_min - 1) >= lo:
        k_min -= 1

    k_max = math.floor((hi + 1e-12) / step_f)
    while _val(k_max) > hi:
        k_max -= 1
    while _val(k_max + 1) <= hi:
        k_max += 1

    if k_min > k_max:
        return None, False, False

    k_near = int((Decimal(str(float(raw_val))) / step).quantize(Decimal('1'), rounding=ROUND_HALF_UP))
    k_use = min(max(k_near, k_min), k_max)
    return _val(k_use), (k_use != k_near), True


def _round_port_fraction_in_bounds(
    raw_frac: float,
    lo: float,
    hi: float,
    c1_m: float,
    *,
    min_mm: int,
) -> tuple[float | None, float, int | None, bool, bool]:
    """Round a port fraction to 1 mm physical length, clamping inward to [lo, hi]."""
    def _frac(mm: int) -> float:
        return (float(mm) * 1e-3) / c1_m

    raw_mm = float(raw_frac) * c1_m * 1000.0
    mm_min = max(min_mm, math.ceil(lo * c1_m * 1000.0 - 1e-9))
    while _frac(mm_min) < lo:
        mm_min += 1
    while mm_min > min_mm and _frac(mm_min - 1) >= lo:
        mm_min -= 1

    mm_max = math.floor(hi * c1_m * 1000.0 + 1e-9)
    while mm_max >= min_mm and _frac(mm_max) > hi:
        mm_max -= 1
    while _frac(mm_max + 1) <= hi:
        mm_max += 1

    if mm_min > mm_max:
        return None, raw_mm, None, False, False

    mm_near = int(Decimal(str(raw_mm)).quantize(Decimal('1'), rounding=ROUND_HALF_UP))
    mm_use = min(max(mm_near, mm_min), mm_max)
    return _frac(mm_use), raw_mm, mm_use, (mm_use != mm_near), True


def round_parametric_design(
    space: ParametricSpace,
    x_decision: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Round one continuous BO design to manufacturable steps inside the study box.

    Active variables are rounded as follows:
    - ``L_cell_mm``: 0.1 mm step (ROUND_HALF_UP), clamped inward to box bounds.
    - ``t_wall_mm``: 0.05 mm step (ROUND_HALF_UP), clamped inward to box bounds.
    - ``w_frac``, ``in_ctr_frac``, ``out_ctr_frac``: 1 mm of physical transverse length
      (ROUND_HALF_UP), converted back to fraction and clamped inward to box bounds.
    - ``L_dom_m``, ``H_dom_m``, ``Lz_m``: kept exact.

    When rounding crosses a study-box bound, the nearest manufacturable step inside
    ``[lo, hi]`` is chosen. If no manufacturable step lies in ``[lo, hi]`` or if the
    rounded point fails ``space.check_analytic_feasibility``, ``analytic_feasible`` is
    False and ``analytic_reasons`` lists the rejection causes.
    """
    raw_params = space.decode_decision(x_decision)
    raw_x = [float(v) for v in np.asarray(x_decision, dtype=np.float64).tolist()]

    has_port_vars = any(v in _PORT_ROUNDED_VARS for v in space.variables)
    c1_m: float | None = None
    if has_port_vars:
        bc_b = space.build_condition_configs(raw_x)[0][1].bc_B
        c1_m = _port_cross_span_m(
            bc_b.dir,
            raw_params['L_dom_m'],
            raw_params['H_dom_m'],
            raw_params['Lz_m'],
        )

    rounded_x: list[float] = []
    bound_clamped: list[str] = []
    bound_errors: list[str] = []
    raw_port_lengths_mm: dict[str, float] = {}
    rounded_port_lengths_mm: dict[str, float] = {}
    if c1_m is not None:
        raw_port_lengths_mm['c1_m'] = float(c1_m)
        rounded_port_lengths_mm['c1_m'] = float(c1_m)

    port_mm_key = {
        'w_frac': 'w_mm',
        'in_ctr_frac': 'in_ctr_mm',
        'out_ctr_frac': 'out_ctr_mm',
    }

    for name, (lo, hi), raw_val in zip(space.variables, space.bounds, raw_x):
        if name == 'L_cell_mm':
            val_r, clamped, ok = _round_decimal_in_bounds(raw_val, lo, hi, ROUND_L_CELL_MM_STEP)
            if not ok or val_r is None:
                bound_errors.append(f'rounding_no_grid_point_in_bounds:{name}[{lo:g},{hi:g}]')
            else:
                rounded_x.append(val_r)
                if clamped:
                    bound_clamped.append(name)
        elif name == 't_wall_mm':
            val_r, clamped, ok = _round_decimal_in_bounds(raw_val, lo, hi, ROUND_T_WALL_MM_STEP)
            if not ok or val_r is None:
                bound_errors.append(f'rounding_no_grid_point_in_bounds:{name}[{lo:g},{hi:g}]')
            else:
                rounded_x.append(val_r)
                if clamped:
                    bound_clamped.append(name)
        elif name in _PORT_ROUNDED_VARS:
            assert c1_m is not None
            min_mm = 1 if name == 'w_frac' else 0
            frac_r, raw_mm, use_mm, clamped, ok = _round_port_fraction_in_bounds(
                raw_val, lo, hi, c1_m, min_mm=min_mm,
            )
            mm_key = port_mm_key[name]
            raw_port_lengths_mm[mm_key] = float(raw_mm)
            if not ok or frac_r is None or use_mm is None:
                bound_errors.append(f'rounding_no_grid_point_in_bounds:{name}[{lo:g},{hi:g}]')
            else:
                rounded_x.append(frac_r)
                rounded_port_lengths_mm[mm_key] = float(use_mm)
                if clamped:
                    bound_clamped.append(name)
        else:
            rounded_x.append(float(raw_val))

    if bound_errors:
        return {
            'applied': True,
            'same_as_raw': False,
            'rules': deepcopy(ROUNDING_RULES_SPEC),
            'raw_x_decision': raw_x,
            'rounded_x_decision': None,
            'raw_params': raw_params,
            'rounded_params': None,
            'raw_port_lengths_mm': raw_port_lengths_mm or None,
            'rounded_port_lengths_mm': None,
            'bound_clamped_variables': bound_clamped,
            'analytic_feasible': False,
            'analytic_reasons': bound_errors,
        }

    rounded_params = space.decode_decision(rounded_x)
    same_as_raw = all(a == b for a, b in zip(raw_x, rounded_x))
    analytic = space.check_analytic_feasibility(rounded_x)
    return {
        'applied': True,
        'same_as_raw': same_as_raw,
        'rules': deepcopy(ROUNDING_RULES_SPEC),
        'raw_x_decision': raw_x,
        'rounded_x_decision': rounded_x,
        'raw_params': raw_params,
        'rounded_params': rounded_params,
        'raw_port_lengths_mm': raw_port_lengths_mm or None,
        'rounded_port_lengths_mm': rounded_port_lengths_mm or None,
        'bound_clamped_variables': bound_clamped,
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
    """Recompute condition eligibility from raw postprocess evidence under the study policy."""
    low_re_cap = float(policy['max_low_re_heat_share'])
    allow_low_re_margin = bool(policy['allow_low_re_corners'])
    saved_elig = cond_row.get('eligibility')
    qualification = cond_row.get('qualification')
    claims = cond_row.get('claims')
    acceptance = cond_row.get('acceptance')
    if isinstance(qualification, Mapping) and isinstance(claims, Mapping) and isinstance(acceptance, Mapping):
        params_meta: dict[str, Any] = {
            'df_application': cond_row.get('df_application') or {},
            'df_mode': cond_row.get('df_mode'),
        }
        if isinstance(cfg_snap, Mapping):
            geom_snap = cfg_snap.get('geometry')
            if isinstance(geom_snap, Mapping) and geom_snap.get('tpms') is not None:
                params_meta['tpms_type'] = geom_snap.get('tpms')
            for side in ('A', 'B'):
                fl_snap = cfg_snap.get('fluid_' + side)
                if isinstance(fl_snap, Mapping) and fl_snap.get('type') is not None:
                    params_meta['fluid_type_' + side] = fl_snap.get('type')
        field_meta = {
            'parameters': params_meta,
            'df_metadata': cond_row.get('df_metadata') or {},
        }
        recomputed = detect_transfer_and_extrapolation_flags(
            field_meta,
            qualification,
            claims,
            acceptance,
            max_low_re_heat_share_cap=low_re_cap,
            allow_low_re_within_margin=allow_low_re_margin,
        )
        if isinstance(saved_elig, Mapping):
            for key in (
                'design_eligible',
                'strict_optimization_passed',
                'research_admitted',
                'formal_eligible',
                'exploration_eligible',
                'exceptions_used',
                'transfer_flags',
                'extrapolation_flags',
                'unapproved_rejects',
                'low_re_heat_share',
            ):
                if key in saved_elig and saved_elig[key] != recomputed[key]:
                    raise FineCheckEvidenceError(
                        f'{label}: cached eligibility.{key} disagrees with raw qualification/claims/acceptance'
                    )
        return recomputed
    if isinstance(saved_elig, Mapping):
        # Fallback for synthetic unit fixtures that supply eligibility directly without full HDF5 claims.
        recomputed = deepcopy(dict(saved_elig))
        if isinstance(acceptance, Mapping):
            corner = acceptance.get('low_re_corners')
            if isinstance(corner, Mapping):
                raw_lim = corner.get('max_heat_share')
                if (isinstance(raw_lim, bool)
                        or not isinstance(raw_lim, (int, float))
                        or not math.isfinite(raw_lim)
                        or float(raw_lim) < 0.0
                        or float(raw_lim) > low_re_cap):
                    raise FineCheckEvidenceError(
                        f'{label}: low_re_corners max_heat_share {raw_lim!r} exceeds study cap {low_re_cap:g}'
                    )
                sides = corner.get('sides') or {}
                for side in ('A', 'B'):
                    if isinstance(sides, Mapping) and isinstance(sides.get(side), Mapping) and 'heat_share' in sides[side]:
                        val = float(sides[side]['heat_share'])
                        if not math.isfinite(val) or val < 0.0 or val > low_re_cap or (
                            corner.get('passed') is True and val > float(raw_lim)
                        ):
                            if recomputed.get('formal_eligible') or recomputed.get('exploration_eligible'):
                                raise FineCheckEvidenceError(
                                    f'{label}: side {side} low-Re heat share {val:.5f} exceeds study cap {low_re_cap:g}'
                                )
        if recomputed.get('formal_eligible') and (
            recomputed.get('transfer_flags')
            or recomputed.get('extrapolation_flags')
            or recomputed.get('exceptions_used')
            or recomputed.get('unapproved_rejects')
            or not recomputed.get('design_eligible', False)
        ):
            raise FineCheckEvidenceError(f'{label}: formal_eligible contradicts transfer/extrapolation/reject flags')
        if recomputed.get('exploration_eligible') and (
            recomputed.get('formal_eligible')
            or recomputed.get('unapproved_rejects')
            or not recomputed.get('research_admitted', False)
            or not recomputed.get('exceptions_used')
        ):
            raise FineCheckEvidenceError(f'{label}: exploration_eligible contradicts admission/reject flags')
        return recomputed
    raise FineCheckEvidenceError(f'{label}: missing condition eligibility evidence')


def _read_condition_grid_from_batch(
    batch_dir: Path,
    cond_row: Mapping[str, Any],
    batch_inputs_by_cid: Mapping[str, Mapping[str, Any]],
    label: str,
) -> tuple[dict[str, int], tuple[int, ...] | None, dict[str, Any]]:
    """Read and cross-check condition grid counts and config snapshot from saved case/input files."""
    import yaml

    cid = str(cond_row['condition_id'])
    if cid not in batch_inputs_by_cid:
        raise FineCheckEvidenceError(f'{label}: missing condition {cid!r} in batch-input.json')
    saved_in_cfg = saved_condition_config(batch_inputs_by_cid[cid], prepared_grid=True).to_dict()
    solver_in = saved_in_cfg['solver']
    grid_in = {'Nx': int(solver_in['Nx']), 'Ny': int(solver_in['Ny']), 'Nz': int(solver_in['Nz'])}
    fixed_in_raw = saved_in_cfg['flags'].get('fixed_port_x_cells')
    fixed_in = tuple(int(v) for v in fixed_in_raw) if fixed_in_raw is not None else None

    case_file = cond_row.get('case_file')
    if isinstance(case_file, str) and case_file:
        rel = Path(case_file)
        if rel.is_absolute() or '..' in rel.parts:
            raise FineCheckEvidenceError(f'{label}: unsafe case_file path {case_file!r}')
        cf_path = batch_dir / rel
        if cf_path.is_file():
            try:
                case_doc = yaml.safe_load(cf_path.read_text(encoding='utf-8'))
            except Exception as exc:
                raise FineCheckEvidenceError(f'{label}: corrupt case.yaml: {exc}') from exc
            if not isinstance(case_doc, Mapping):
                raise FineCheckEvidenceError(f'{label}: case.yaml must be a mapping')
            if cond_row.get('case_id') and case_doc.get('case_id') != cond_row.get('case_id'):
                raise FineCheckEvidenceError(f'{label}: case.yaml case_id disagrees with batch.json')
            grid_yaml = case_doc.get('grid')
            if isinstance(grid_yaml, Mapping):
                for axis in ('Nx', 'Ny', 'Nz'):
                    if axis in grid_yaml and int(grid_yaml[axis]) != grid_in[axis]:
                        raise FineCheckEvidenceError(
                            f'{label}: case.yaml grid.{axis} disagrees with batch-input.json'
                        )
    return grid_in, fixed_in, saved_in_cfg


def _extract_metrics_and_specs(
    batch_dir: Path,
    cond_row: Mapping[str, Any],
    label: str,
) -> tuple[dict[str, float], dict[str, tuple[str, str]], Any]:
    """Load saved PerformanceResult and extract the six BO fine-check metrics and metric specs."""
    metrics_rel = cond_row.get('metrics_file')
    if not isinstance(metrics_rel, str) or not metrics_rel:
        raise FineCheckEvidenceError(f'{label}: missing metrics_file path')
    rel = Path(metrics_rel)
    if rel.is_absolute() or '..' in rel.parts:
        raise FineCheckEvidenceError(f'{label}: unsafe metrics_file path {metrics_rel!r}')
    metrics_path = batch_dir / rel
    if not metrics_path.is_file():
        raise FineCheckEvidenceError(f'{label}: missing metrics file {metrics_rel}')
    try:
        perf = load_metrics(metrics_path)
    except Exception as exc:
        raise FineCheckEvidenceError(f'{label}: corrupt metrics file {metrics_rel}: {exc}') from exc
    qual = cond_row.get('qualification')
    if isinstance(qual, Mapping):
        src_res = qual.get('source_result_id')
        if src_res and perf.source_result_id and str(src_res) != str(perf.source_result_id):
            raise FineCheckEvidenceError(
                f'{label}: metrics source_result_id disagrees with batch.json qualification'
            )

    metrics_map: dict[str, float] = {}
    specs_map: dict[str, tuple[str, str]] = {}
    for bo_key in BO_FINE_METRICS:
        native_name, _expected_unit = BO_FINE_METRIC_NATIVE_SPECS[bo_key]
        rec = perf.metrics.get(native_name)
        if rec is None or rec.status != 'available' or rec.value is None or not math.isfinite(rec.value):
            raise FineCheckEvidenceError(f'{label}: unavailable or nonfinite native metric {native_name}')
        val = -float(rec.value) if bo_key == 'Q_cold_uptake_W' else float(rec.value)
        metrics_map[bo_key] = val
        specs_map[bo_key] = (str(rec.spec.unit), str(rec.spec.definition_version))
    return metrics_map, specs_map, perf


def _compute_condition_margin(cond_check: Mapping[str, Any]) -> float:
    """Return signed feasibility margin (>= 0 feasible, < 0 infeasible) matching verification_policy."""
    max_res = float(cond_check['max_residual'])
    margin = (-max_res) + 0.0
    if not bool(cond_check['positive_cold_heat']):
        margin = min(margin, -1.0)
    return float(margin)


def _condition_failed_only_qualification(cond_row: Mapping[str, Any]) -> bool:
    """Return True if a failed condition solved physically cleanly and failed only qualification admission."""
    if cond_row.get('status') != 'failed':
        return False
    kind = str(cond_row.get('failure_kind', 'other'))
    if kind in ('choked_flow', 'water_state', 'not_converged', 'preparation'):
        return False
    if cond_row.get('stage') != 'qualification':
        return False
    qual = cond_row.get('qualification')
    if not isinstance(qual, Mapping):
        return False
    conv = qual.get('convergence')
    phys = qual.get('physical')
    if not (isinstance(conv, Mapping) and conv.get('passed') is True):
        return False
    if not (isinstance(phys, Mapping) and phys.get('passed') is True):
        return False
    return kind == 'applicability'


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
    summaries_override: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Load, verify, and summarize one coarse or fine condition batch for BO comparison."""
    batch_path = batch_dir / 'batch.json'
    input_path = batch_dir / 'batch-input.json'
    if not batch_path.is_file():
        raise FineCheckEvidenceError(f'{label}: missing batch.json')
    if not input_path.is_file():
        raise FineCheckEvidenceError(f'{label}: missing batch-input.json')
    try:
        batch_doc = json.loads(batch_path.read_text(encoding='utf-8'))
        batch_inputs = json.loads(input_path.read_text(encoding='utf-8'))
    except Exception as exc:
        raise FineCheckEvidenceError(f'{label}: corrupt JSON in batch files: {exc}') from exc
    if not isinstance(batch_doc, dict) or not isinstance(batch_inputs, list):
        raise FineCheckEvidenceError(f'{label}: invalid batch.json or batch-input.json structure')
    if batch_doc.get('format') != 'condition_batch_v1' or batch_doc.get('backend') != 'cpp':
        raise FineCheckEvidenceError(f'{label}: unsupported batch format or backend')

    # Enforce saved parametric research policy (PR 4b3 cap in [0, 1], no high-Re extrapolation).
    if batch_doc.get('allow_nu_re_extrapolation', False) is not False:
        raise FineCheckEvidenceError(f'{label}: allow_nu_re_extrapolation is forbidden')
    for bool_key in ('allow_low_re_corners', 'allow_df_speed_admission', 'allow_calibration_transfer'):
        raw_bool = batch_doc.get(bool_key, False)
        if type(raw_bool) is not bool:
            raise FineCheckEvidenceError(f'{label}: batch.json {bool_key} must be a boolean, got {raw_bool!r}')
    if 'max_low_re_heat_share' in batch_doc:
        if 'allow_low_re_corners' not in batch_doc:
            raise FineCheckEvidenceError(f'{label}: batch.json missing allow_low_re_corners')
        raw_share = batch_doc['max_low_re_heat_share']
        if isinstance(raw_share, bool) or not isinstance(raw_share, (int, float)) or not math.isfinite(raw_share):
            raise FineCheckEvidenceError(
                f'{label}: batch.json max_low_re_heat_share must be a finite number, got {raw_share!r}'
            )
        batch_share = float(raw_share)
    else:
        # research_admission.low_re_corner_settings omits both keys only for (False, 0.05).
        if (
            'allow_low_re_corners' in batch_doc
            or bool(expected_policy['allow_low_re_corners']) is not False
            or float(expected_policy['max_low_re_heat_share']) != DEFAULT_MAX_LOW_RE_HEAT_SHARE
        ):
            raise FineCheckEvidenceError(f'{label}: batch.json missing max_low_re_heat_share')
        batch_share = DEFAULT_MAX_LOW_RE_HEAT_SHARE
    batch_policy = validate_parametric_research_policy(
        batch_doc.get('allow_low_re_corners', False),
        batch_share,
        allow_nu_re_extrapolation=batch_doc.get('allow_nu_re_extrapolation', False),
        allow_df_speed_admission=batch_doc.get('allow_df_speed_admission', False),
        allow_calibration_transfer=batch_doc.get('allow_calibration_transfer', False),
    )
    for pkey in (
        'allow_low_re_corners',
        'max_low_re_heat_share',
        'allow_df_speed_admission',
        'allow_calibration_transfer',
        'allow_nu_re_extrapolation',
    ):
        if batch_policy[pkey] != expected_policy[pkey]:
            raise FineCheckEvidenceError(f'{label}: batch policy {pkey} differs from frozen study policy')

    if _batch_has_fatal_failure(batch_doc):
        raise FineCheckEvidenceError(f'{label}: batch recorded a fatal non-physical error')

    cond_rows = batch_doc.get('conditions')
    if not isinstance(cond_rows, list):
        raise FineCheckEvidenceError(f'{label}: missing conditions list')
    batch_cids = [c.get('condition_id') for c in cond_rows if isinstance(c, Mapping)]
    if batch_cids != list(expected_cids):
        raise FineCheckEvidenceError(f'{label}: condition IDs {batch_cids!r} differ from {list(expected_cids)!r}')

    inputs_by_cid = {
        str(item['condition_id']): item for item in batch_inputs if isinstance(item, Mapping) and 'condition_id' in item
    }
    if set(inputs_by_cid) != set(expected_cids):
        raise FineCheckEvidenceError(f'{label}: batch-input.json condition IDs differ from study')
    if expected_inputs is not None:
        if len(expected_inputs) != len(expected_cids):
            raise FineCheckEvidenceError(f'{label}: expected condition input count mismatch')
        for cid, exp_cfg, exp_a, exp_b in expected_inputs:
            saved_in = inputs_by_cid.get(cid)
            if saved_in is None:
                raise FineCheckEvidenceError(f'{label}: missing condition {cid!r} in batch-input.json')
            req_d = exp_cfg.to_dict()
            arch_d = saved_condition_config(saved_in, prepared_grid=True).to_dict()
            for cfg_d in (req_d, arch_d):
                for side in 'AB':
                    cfg_d['fluid_' + side].update(u_mps=None, mass_flow_kg_s=None)
            if (
                req_d != arch_d
                or float(exp_a) != float(saved_in['mass_flow_A_kg_s'])
                or float(exp_b) != float(saved_in['mass_flow_B_kg_s'])
            ):
                raise FineCheckEvidenceError(
                    f'{label}[{cid}]: batch-input.json differs from expected design or grid inputs'
                )

    summaries_for_obj: dict[str, dict[str, Any]] = {}
    policy_rows: list[dict[str, Any]] = []
    diagnostic_metric_rows: list[dict[str, Any]] = []
    physical_failures: list[dict[str, Any]] = []
    qualification_flips: list[dict[str, Any]] = []

    for c_row in cond_rows:
        cid = str(c_row['condition_id'])
        c_label = f'{label}[{cid}]'
        grid_dict, fixed_cells, cfg_snap = _read_condition_grid_from_batch(
            batch_dir, c_row, inputs_by_cid, c_label,
        )
        if expected_grid is not None:
            actual_grid = (grid_dict['Nx'], grid_dict['Ny'], grid_dict['Nz'])
            if actual_grid != expected_grid:
                raise FineCheckEvidenceError(
                    f'{c_label}: saved grid {actual_grid} differs from expected {expected_grid}'
                )
        if expected_fixed_port_x_cells is not None and fixed_cells != expected_fixed_port_x_cells:
            raise FineCheckEvidenceError(
                f'{c_label}: saved fixed_port_x_cells {fixed_cells} differs from expected {expected_fixed_port_x_cells}'
            )

        status = str(c_row.get('status', ''))
        elig = _recompute_condition_eligibility(c_row, c_label, policy=expected_policy, cfg_snap=cfg_snap)
        if status == 'completed':
            if summaries_override is not None and cid in summaries_override:
                perf = summaries_override[cid]['performance']
                metrics_map: dict[str, float] = {}
                specs_map: dict[str, tuple[str, str]] = {}
                for bo_key in BO_FINE_METRICS:
                    native_name, _ = BO_FINE_METRIC_NATIVE_SPECS[bo_key]
                    rec = perf.metrics.get(native_name)
                    if rec is None or rec.status != 'available' or rec.value is None or not math.isfinite(rec.value):
                        raise FineCheckEvidenceError(f'{c_label}: unavailable metric {native_name}')
                    metrics_map[bo_key] = -float(rec.value) if bo_key == 'Q_cold_uptake_W' else float(rec.value)
                    specs_map[bo_key] = (str(rec.spec.unit), str(rec.spec.definition_version))
                snap = summaries_override[cid].get('config_snapshot', cfg_snap)
            else:
                metrics_map, specs_map, perf = _extract_metrics_and_specs(batch_dir, c_row, c_label)
                snap = cfg_snap
            summaries_for_obj[cid] = {
                'performance': perf,
                'config_snapshot': snap,
                'acceptance': c_row.get('acceptance'),
                'eligibility': elig,
            }
            policy_rows.append({
                'condition_id': cid,
                'status': 'completed',
                'grid': grid_dict,
                'metrics': metrics_map,
                'metric_specs': specs_map,
                'constraints': None,
                'eligibility': elig,
                'drag_sources': elig.get('drag_sources') or c_row.get('drag_sources') or {},
            })
            diagnostic_metric_rows.append(policy_rows[-1])
        elif status == 'failed':
            if _condition_failed_only_qualification(c_row):
                qualification_flips.append({
                    'condition_id': cid,
                    'failure_kind': str(c_row.get('failure_kind', 'applicability')),
                    'reason': c_row.get('reason'),
                    'low_re_heat_share': elig.get('low_re_heat_share'),
                })
                diag_row: dict[str, Any] = {
                    'condition_id': cid,
                    'status': 'failed',
                    'grid': grid_dict,
                    'metrics': {},
                    'metric_specs': {},
                    'constraints': {'passed': False, 'worst_margin_norm': None},
                    'eligibility': elig,
                    'drag_sources': elig.get('drag_sources') or c_row.get('drag_sources') or {},
                }
                # Load diagnostic metrics when the converged solver saved metrics.json.
                try:
                    d_metrics, d_specs, _ = _extract_metrics_and_specs(batch_dir, c_row, c_label)
                    diagnostic_metric_rows.append({
                        **diag_row,
                        'status': 'completed',
                        'metrics': d_metrics,
                        'metric_specs': d_specs,
                    })
                except FineCheckEvidenceError:
                    diagnostic_metric_rows.append(diag_row)
                policy_rows.append(diag_row)
            else:
                physical_failures.append({
                    'condition_id': cid,
                    'stage': c_row.get('stage'),
                    'failure_kind': str(c_row.get('failure_kind', 'other')),
                    'reason': c_row.get('reason'),
                })
                fail_row = {
                    'condition_id': cid,
                    'status': 'failed',
                    'grid': grid_dict,
                    'metrics': {},
                    'metric_specs': {},
                    'constraints': {'passed': False, 'worst_margin_norm': None},
                    'eligibility': elig,
                    'drag_sources': elig.get('drag_sources') or c_row.get('drag_sources') or {},
                }
                policy_rows.append(fail_row)
                diagnostic_metric_rows.append(fail_row)
        else:
            raise FineCheckEvidenceError(f'{c_label}: non-terminal condition status {status!r}')

    objectives: dict[str, Any] | None = None
    constraint_checks: dict[str, Any] | None = None
    if len(summaries_for_obj) == len(expected_cids):
        objectives, constraint_checks = evaluate_parametric_observation(summaries_for_obj, requirements)
        analytic_ok = all(
            float(v) <= 0.0 for v in (objectives.get('analytic_residuals') or {}).values()
        )
        for p_row in policy_rows:
            cid = p_row['condition_id']
            chk = constraint_checks[cid]
            margin = _compute_condition_margin(chk)
            passed = bool(chk['feasible']) and analytic_ok
            if not analytic_ok and margin >= 0.0:
                margin = -float(max(objectives.get('analytic_residuals', {}).values()))
            p_row['constraints'] = {
                'passed': passed,
                'worst_margin_norm': margin,
                'max_residual': float(chk['max_residual']),
            }

    stage_summary = summarize_stage_conditions(policy_rows)
    return {
        'batch_doc': batch_doc,
        'policy_rows': policy_rows,
        'diagnostic_metric_rows': diagnostic_metric_rows,
        'stage_summary': stage_summary,
        'objectives': objectives,
        'constraint_checks': constraint_checks,
        'physical_failures': physical_failures,
        'qualification_flips': qualification_flips,
    }


def _reconstruct_space_and_policy(
    frozen: Mapping[str, Any],
) -> tuple[ParametricSpace, dict[str, Any], dict[str, Any], list[str]]:
    _validate_saved_parametric_policy(frozen, 'optimization-input.json')
    conds = _saved_conditions(frozen)
    expected_cids = [row['condition_id'] for row in frozen['conditions']]
    requirements = validate_parametric_requirements(frozen['parametric_requirements'], expected_cids)
    space_kwargs = _extract_space_kwargs(frozen)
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
    """Return 'formal', 'exploration', or 'rejected' for one stage summary."""
    if bool(summary.get('formal_eligible')):
        return 'formal'
    if bool(summary.get('exploration_eligible')):
        return 'exploration'
    return 'rejected'


def _extract_low_re_by_condition(policy_rows: Sequence[Mapping[str, Any]] | None) -> dict[str, dict[str, float | None]]:
    """Extract per-condition per-side low-Re heat shares from verified batch rows."""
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
    """Build complete per-side low-Re heat-share evidence for raw coarse, rounded coarse, and fine."""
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
    """Return (delta_U, delta_R) = target - raw when both objective mappings are available."""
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
    """Detect constraint, eligibility-tier, or drag-basis flips caused by manufacturable rounding on coarse grid."""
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
) -> dict[str, Any]:
    """Compare verified coarse and fine evidence under BO mode and classify the single-point status."""
    tol = validate_fine_metric_tol(fine_metric_tol)
    coarse_rows = coarse_ev['policy_rows']
    fine_rows = fine_ev['policy_rows']
    coarse_summary = coarse_ev['stage_summary']
    fine_summary = fine_ev['stage_summary']

    comparison = compare_coarse_fine_metrics(
        coarse_rows, fine_rows, rel_tol=tol, mode='bo', id_key='condition_id',
    )
    flip_reasons = check_fine_grid_flips(
        coarse_rows, fine_rows, coarse_summary, fine_summary, comparison,
        fine_metric_tol=tol, mode='bo', id_key='condition_id',
    )

    # Verify study-wide per-side drag basis consistency across coarse and fine rows.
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
    """Compute a tamper-detection digest over immutable inputs and coarse history."""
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
    """Compute formal-first recommendations, three-state coverage, and all four index sets.

    Never mixes formal (F) and exploration (E) pools in dominance or recommendation selection.
    Implements Plan section 3.1 (Astra B1 + M1) exactly.
    """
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

    # Build coarse pools F and E strictly separately.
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

    # Coarse fronts.
    def _coarse_front(rows: Sequence[Mapping[str, Any]]) -> list[int]:
        if not rows:
            return []
        y = _objective_matrix(rows, objective_mode, use_fine=False)
        mask = _pareto_mask_max(y)
        return sorted(int(r['index']) for r, keep in zip(rows, mask) if keep)

    coarse_pareto_indices = _coarse_front(feasible_rows)
    formal_coarse_pareto_indices = _coarse_front(formal_pool)
    exploration_coarse_pareto_indices = _coarse_front(expl_pool)

    # Determine authoritative per-point verification status from fine_checks (cross-checked with history).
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

    # Partition F and E by verified status, enforcing strict B2/C1 safety invariants.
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

    # Active priority pool: F whenever F has any passed or pending point; else E.
    formal_is_priority = bool(f_passed_rows or f_pending_indices)
    priority_has_pending = bool(f_pending_indices) if formal_is_priority else bool(e_pending_indices)

    # Three strictly mutually exclusive coverage states (Plan Rev 2.1 M1).
    if not any_checked:
        verification_coverage = 'none'
    elif priority_has_pending:
        verification_coverage = 'partial'
    else:
        verification_coverage = 'complete'

    # Formal-first recommendation track and verified/recommended index sets (Plan section 3.1).
    if f_passed_rows:
        recommendation_track = 'formal'
        verified_pareto_indices = list(formal_verified_pareto_indices)
        recommended_indices = list(formal_verified_pareto_indices)
    elif f_pending_indices:
        # Formal candidates still pending: strictly forbid issuing exploration recommendation.
        recommendation_track = 'pending_fine_check' if (not fine_check_enabled and not any_checked) else 'not_final_checked'
        verified_pareto_indices = []
        recommended_indices = []
    elif e_passed_rows:
        # F is empty or completely checked with 0 passing; E has >= 1 verified passing design.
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
    on_demand_checked = sorted(
        int(k) for k, v in fine_checks.items()
        if isinstance(v, Mapping) and v.get('trigger') == 'on_demand'
    )
    existing_summary = record.get('fine_check_summary') if isinstance(record.get('fine_check_summary'), Mapping) else {}
    fine_check_summary = {
        'enabled': bool(fine_check_enabled),
        'auto_checks_attempted': len(auto_checked),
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


def apply_parametric_recommendations(
    record: dict[str, Any],
    *,
    fine_check_enabled: bool | None = None,
) -> dict[str, Any]:
    """Update record in place with recomputed coverage, track, four index sets, and row statuses."""
    summary = compute_parametric_recommendations(record, fine_check_enabled=fine_check_enabled)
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


def audit_fine_check_evidence(
    study_dir: str | Path,
    record: Mapping[str, Any],
    *,
    frozen: Mapping[str, Any] | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Verify every committed fine-check record on disk against coarse evidence and policy.

    Raises FineCheckEvidenceError when strict=True and any evidence is missing, corrupt, or tampered.
    """
    root = Path(study_dir).resolve()
    fine_checks = record.get('fine_checks')
    if not fine_checks:
        return {'valid': True, 'errors': [], 'checked_indices': []}
    if not isinstance(fine_checks, Mapping):
        msg = 'fine_checks must be a mapping'
        if strict:
            raise FineCheckEvidenceError(msg)
        return {'valid': False, 'errors': [msg], 'checked_indices': []}

    if frozen is None:
        input_path = root / 'optimization-input.json'
        if not input_path.is_file():
            msg = 'missing optimization-input.json for fine-check evidence audit'
            if strict:
                raise FineCheckEvidenceError(msg)
            return {'valid': False, 'errors': [msg], 'checked_indices': []}
        try:
            frozen = json.loads(input_path.read_text(encoding='utf-8'))
        except Exception as exc:
            msg = f'corrupt optimization-input.json: {exc}'
            if strict:
                raise FineCheckEvidenceError(msg) from exc
            return {'valid': False, 'errors': [msg], 'checked_indices': []}

    space, requirements, policy, expected_cids = _reconstruct_space_and_policy(frozen)
    history = record.get('history') or ()
    by_idx = {int(r['index']): r for r in history if isinstance(r, Mapping) and 'index' in r}
    errors: list[str] = []
    checked: list[int] = []

    for key, entry in fine_checks.items():
        try:
            idx = int(key)
        except (TypeError, ValueError):
            errors.append(f'invalid fine_checks key: {key!r}')
            continue
        checked.append(idx)
        if not isinstance(entry, Mapping) or entry.get('design_index') != idx:
            errors.append(f'design {idx}: invalid fine_checks entry structure')
            continue
        row = by_idx.get(idx)
        if row is None or row.get('status') != 'completed':
            errors.append(f'design {idx}: fine check references missing or non-completed coarse design')
            continue
        rel_dir = entry.get('directory')
        if not isinstance(rel_dir, str) or not rel_dir:
            errors.append(f'design {idx}: missing fine_checks directory path')
            continue
        dir_rel = Path(rel_dir)
        if dir_rel.is_absolute() or '..' in dir_rel.parts:
            errors.append(f'design {idx}: unsafe fine_checks directory {rel_dir!r}')
            continue
        fine_dir = root / dir_rel
        record_file = fine_dir / 'fine_check.json'
        if not fine_dir.is_dir() or not record_file.is_file():
            errors.append(f'design {idx}: missing fine-grid evidence file {rel_dir}/fine_check.json')
            continue
        try:
            raw_bytes = record_file.read_bytes()
            saved_sha = entry.get('record_sha256')
            if saved_sha is not None and _sha256_bytes(raw_bytes) != saved_sha:
                raise FineCheckEvidenceError(
                    f'design {idx}: fine_check.json SHA-256 mismatch (concurrent tamper or corruption)'
                )
            fc_doc = json.loads(raw_bytes.decode('utf-8'))
            if not isinstance(fc_doc, dict) or fc_doc.get('format') != FINE_CHECK_FORMAT:
                raise FineCheckEvidenceError(f'design {idx}: unsupported fine_check.json format')
            if fc_doc.get('design_index') != idx:
                raise FineCheckEvidenceError(f'design {idx}: fine_check.json design_index mismatch')

            # Re-verify strict refinement and policy from saved coarse and fine batches.
            fine_grid = _validate_int_tuple(fc_doc.get('fine_grid'), 3, 'fine_grid', minimum=3)
            if fine_grid is None:
                raise FineCheckEvidenceError(f'design {idx}: missing fine_grid')
            validate_strict_refinement(space.coarse_grid, fine_grid)
            fine_fixed = _validate_int_tuple(
                fc_doc.get('fine_fixed_port_x_cells'), 5, 'fine_fixed_port_x_cells', minimum=2,
            )
            if space.base_config.flags.fixed_port_x_cells is not None:
                if fine_fixed is None:
                    raise FineCheckEvidenceError(f'design {idx}: missing fine_fixed_port_x_cells')
                validate_fixed_port_grid(fine_fixed, nx=fine_grid[0], is_3d=True, port_wall_refine=False)
            elif fine_fixed is not None:
                raise FineCheckEvidenceError(f'design {idx}: unexpected fine_fixed_port_x_cells')

            tol = validate_fine_metric_tol(fc_doc.get('fine_metric_tol', FINE_METRIC_TOL))
            saved_rounding = fc_doc.get('rounding')
            if not isinstance(saved_rounding, Mapping):
                raise FineCheckEvidenceError(f'design {idx}: fine_check.json missing rounding record')
            expected_rounding = round_parametric_design(space, row['x_decision'])
            for rkey in (
                'applied',
                'same_as_raw',
                'raw_x_decision',
                'rounded_x_decision',
                'bound_clamped_variables',
                'analytic_feasible',
                'analytic_reasons',
            ):
                if saved_rounding.get(rkey) != expected_rounding[rkey]:
                    raise FineCheckEvidenceError(
                        f'design {idx}: fine_check.json rounding.{rkey} disagrees with deterministic rounding'
                    )

            coarse_dir = root / row['directory']
            raw_coarse_inputs = space.build_condition_configs(row['x_decision'])
            raw_coarse_ev = _load_batch_evidence(
                coarse_dir, requirements, expected_cids, policy,
                label=f'coarse design {idx}',
                expected_grid=space.coarse_grid,
                expected_fixed_port_x_cells=space.base_config.flags.fixed_port_x_cells,
                expected_inputs=raw_coarse_inputs,
            )

            if not expected_rounding['analytic_feasible']:
                expected_status = 'flipped'
                expected_flips = [f'rounding_analytic_reject:{r}' for r in expected_rounding['analytic_reasons']]
                expected_low_re = _build_low_re_record(raw_coarse_ev, None, None)
                expected_du_c, expected_dr_c = None, None
                expected_du_f, expected_dr_f = None, None
            else:
                rounded_x = expected_rounding['rounded_x_decision']
                assert rounded_x is not None
                rc_rel = saved_rounding.get('coarse_rounded_directory')
                if expected_rounding['same_as_raw']:
                    if rc_rel != row['directory']:
                        raise FineCheckEvidenceError(
                            f'design {idx}: same_as_raw rounding must reference coarse directory {row["directory"]!r}'
                        )
                    rounded_coarse_ev = raw_coarse_ev
                else:
                    expected_rc_rel = f'{rel_dir}/coarse_rounded'
                    if rc_rel != expected_rc_rel:
                        raise FineCheckEvidenceError(
                            f'design {idx}: unexpected coarse_rounded_directory {rc_rel!r}'
                        )
                    rc_dir = root / Path(rc_rel)
                    rounded_coarse_inputs = space.build_condition_configs(rounded_x)
                    rounded_coarse_ev = _load_batch_evidence(
                        rc_dir, requirements, expected_cids, policy,
                        label=f'rounded coarse design {idx}',
                        expected_grid=space.coarse_grid,
                        expected_fixed_port_x_cells=space.base_config.flags.fixed_port_x_cells,
                        expected_inputs=rounded_coarse_inputs,
                    )
                expected_du_c, expected_dr_c = _compute_objective_deltas(
                    raw_coarse_ev['objectives'], rounded_coarse_ev['objectives'],
                )

                if rounded_coarse_ev['physical_failures']:
                    expected_status = 'fine_failed_physical'
                    expected_flips = []
                    expected_low_re = _build_low_re_record(raw_coarse_ev, rounded_coarse_ev, None)
                    expected_du_f, expected_dr_f = None, None
                else:
                    rc_flips = _rounding_coarse_flip_reasons(raw_coarse_ev, rounded_coarse_ev)
                    if rc_flips:
                        expected_status = 'flipped'
                        expected_flips = rc_flips
                        expected_low_re = _build_low_re_record(raw_coarse_ev, rounded_coarse_ev, None)
                        expected_du_f, expected_dr_f = None, None
                    else:
                        fine_expected_inputs = build_fine_condition_configs(
                            space, rounded_x, fine_grid, fine_fixed,
                        )
                        fine_ev = _load_batch_evidence(
                            fine_dir, requirements, expected_cids, policy,
                            label=f'fine design {idx}',
                            expected_grid=fine_grid,
                            expected_fixed_port_x_cells=fine_fixed,
                            expected_inputs=fine_expected_inputs,
                        )
                        recomputed = _evaluate_fine_vs_coarse(
                            rounded_coarse_ev, fine_ev, fine_metric_tol=tol,
                        )
                        expected_status = recomputed['point_verification_status']
                        expected_flips = recomputed['flip_reasons']
                        expected_low_re = _build_low_re_record(raw_coarse_ev, rounded_coarse_ev, fine_ev)
                        expected_du_f, expected_dr_f = _compute_objective_deltas(
                            raw_coarse_ev['objectives'], fine_ev['objectives'],
                        )

            if expected_status != entry.get('point_verification_status'):
                raise FineCheckEvidenceError(
                    f'design {idx}: saved point_verification_status {entry.get("point_verification_status")!r} '
                    f'disagrees with recomputed {expected_status!r}'
                )
            if expected_status != fc_doc.get('point_verification_status'):
                raise FineCheckEvidenceError(
                    f'design {idx}: fine_check.json status disagrees with recomputed batch evidence'
                )
            if expected_flips != fc_doc.get('flip_reasons'):
                raise FineCheckEvidenceError(
                    f'design {idx}: fine_check.json flip_reasons disagree with recomputed batch evidence'
                )
            if fc_doc.get('low_re_heat_share') != expected_low_re:
                raise FineCheckEvidenceError(
                    f'design {idx}: fine_check.json low_re_heat_share disagrees with recomputed batch evidence'
                )
            for dkey, dval in (
                ('delta_U_coarse', expected_du_c),
                ('delta_R_coarse', expected_dr_c),
                ('delta_U_fine', expected_du_f),
                ('delta_R_fine', expected_dr_f),
            ):
                saved_d = saved_rounding.get(dkey)
                if dval is None:
                    if saved_d is not None:
                        raise FineCheckEvidenceError(f'design {idx}: unexpected rounding.{dkey}')
                elif saved_d is None or not math.isclose(float(saved_d), dval, rel_tol=1e-12, abs_tol=1e-15):
                    raise FineCheckEvidenceError(
                        f'design {idx}: fine_check.json rounding.{dkey} disagrees with recomputed objectives'
                    )
        except Exception as exc:
            errors.append(str(exc))

    if errors and strict:
        raise FineCheckEvidenceError('; '.join(errors))
    return {'valid': not errors, 'errors': errors, 'checked_indices': sorted(checked)}


@contextmanager
def _acquire_study_lock(study_dir: Path, *, timeout_s: float = 15.0):
    """Acquire an exclusive lock on study_dir/.tm1-study.lock with bounded retry."""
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


def _copy_study_readonly_to_new_dir(source_dir: Path, destination_dir: Path) -> None:
    """Copy a saved parametric study read-only into a brand new directory (hard-linking .h5 snapshots)."""
    src = source_dir.resolve(strict=True)
    dst = _outside_saved_search(src, destination_dir, 'the fine-check output directory must be outside the source study')
    if dst.exists():
        raise FileExistsError(f'The fine-check output directory exists: {dst}')
    shutil.copytree(
        src,
        dst,
        copy_function=copy_saved_file,
        ignore=lambda directory, names: {'.tm1-study.lock'} if Path(directory) == src else set(),
    )


def _run_single_point_solve(
    *,
    study_dir: Path,
    design_index: int,
    row: Mapping[str, Any],
    space: ParametricSpace,
    requirements: Mapping[str, Any],
    policy: Mapping[str, Any],
    expected_cids: Sequence[str],
    fine_grid: tuple[int, int, int],
    fine_fixed_port_x_cells: tuple[int, ...] | None,
    fine_metric_tol: float,
    trigger: str,
    control: RunControl,
    workers: int | None,
    on_update=None,
) -> tuple[Path, dict[str, Any], str]:
    """Run one single-point fine check with manufacturable rounding in an isolated staging directory."""
    control.check_cancelled()
    coarse_dir = study_dir / row['directory']
    raw_coarse_inputs = space.build_condition_configs(row['x_decision'])
    raw_coarse_ev = _load_batch_evidence(
        coarse_dir, requirements, expected_cids, policy,
        label=f'coarse design {design_index}',
        expected_grid=space.coarse_grid,
        expected_fixed_port_x_cells=space.base_config.flags.fixed_port_x_cells,
        expected_inputs=raw_coarse_inputs,
    )

    rounding = round_parametric_design(space, row['x_decision'])
    fine_root = study_dir / 'fine_checks'
    fine_root.mkdir(parents=True, exist_ok=True)
    run_tag = uuid4().hex[:12]
    staging_dir = fine_root / f'.staging_design_{design_index:04d}_{run_tag}'
    rc_staging_dir = fine_root / f'.staging_coarse_{design_index:04d}_{run_tag}'
    final_rel_dir = f'fine_checks/design_{design_index:04d}'
    started = perf_counter()

    try:
        control.check_cancelled()

        if not rounding['analytic_feasible']:
            staging_dir.mkdir(parents=True, exist_ok=False)
            elapsed_s = perf_counter() - started
            flip_reasons = [f'rounding_analytic_reject:{r}' for r in rounding['analytic_reasons']]
            rounding_record = {
                **rounding,
                'coarse_rounded_directory': None,
                'raw_coarse_objectives': deepcopy(raw_coarse_ev['objectives']),
                'rounded_coarse_objectives': None,
                'fine_objectives': None,
                'delta_U_coarse': None,
                'delta_R_coarse': None,
                'delta_U_fine': None,
                'delta_R_fine': None,
            }
            fc_record: dict[str, Any] = {
                'format': FINE_CHECK_FORMAT,
                'design_index': design_index,
                'trigger': trigger,
                'directory': final_rel_dir,
                'record_file': f'{final_rel_dir}/fine_check.json',
                'coarse_grid': list(space.coarse_grid),
                'fine_grid': list(fine_grid),
                'coarse_fixed_port_x_cells': (
                    list(space.base_config.flags.fixed_port_x_cells)
                    if space.base_config.flags.fixed_port_x_cells is not None
                    else None
                ),
                'fine_fixed_port_x_cells': (
                    list(fine_fixed_port_x_cells) if fine_fixed_port_x_cells is not None else None
                ),
                'fine_metric_tol': float(fine_metric_tol),
                'policy': deepcopy(policy),
                'rounding': rounding_record,
                'low_re_heat_share': _build_low_re_record(raw_coarse_ev, None, None),
                'point_verification_status': 'flipped',
                'failure_kind': 'rounding_analytic',
                'flip_reasons': flip_reasons,
                'comparison': None,
                'diagnostic_comparison': None,
                'raw_coarse_summary': raw_coarse_ev['stage_summary'],
                'coarse_summary': None,
                'fine_summary': None,
                'fine_objectives': None,
                'fine_constraint_checks': None,
                'physical_failures': [],
                'qualification_flips': [],
                'per_side_accuracy_statement': deepcopy(PER_SIDE_ACCURACY_STATEMENT),
                'elapsed_s': float(elapsed_s),
            }
            payload_text = json.dumps(fc_record, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
            record_path = staging_dir / 'fine_check.json'
            write_text(record_path, payload_text)
            record_sha = _sha256_file(record_path)
            return staging_dir, fc_record, record_sha

        rounded_x = rounding['rounded_x_decision']
        assert rounded_x is not None
        worker_count = condition_worker_count(workers, len(expected_cids), control)

        if rounding['same_as_raw']:
            rounded_coarse_ev = raw_coarse_ev
            coarse_rounded_rel_dir = str(row['directory'])
        else:
            rounded_coarse_inputs = space.build_condition_configs(rounded_x)
            rc_batch_result = evaluate_compact_condition_batch(
                rounded_coarse_inputs,
                output_dir=rc_staging_dir,
                baseline=None,
                control=control,
                workers=worker_count,
                resume_saved=False,
                allow_nu_re_extrapolation=False,
                allow_low_re_corners=policy['allow_low_re_corners'],
                max_low_re_heat_share=policy['max_low_re_heat_share'],
                allow_df_speed_admission=policy['allow_df_speed_admission'],
                allow_calibration_transfer=policy['allow_calibration_transfer'],
                mid_solve_checkpoint=False,
                low_re_eligibility_cap=policy['max_low_re_heat_share'],
                include_low_re_margin=policy['allow_low_re_corners'],
                on_update=on_update,
            )
            control.check_cancelled()
            rc_summaries_override = (
                rc_batch_result.get('summaries') if rc_batch_result.get('status') == 'completed' else None
            )
            rounded_coarse_ev = _load_batch_evidence(
                rc_staging_dir, requirements, expected_cids, policy,
                label=f'rounded coarse design {design_index}',
                expected_grid=space.coarse_grid,
                expected_fixed_port_x_cells=space.base_config.flags.fixed_port_x_cells,
                expected_inputs=rounded_coarse_inputs,
                summaries_override=rc_summaries_override,
            )
            coarse_rounded_rel_dir = f'{final_rel_dir}/coarse_rounded'

        delta_u_c, delta_r_c = _compute_objective_deltas(
            raw_coarse_ev['objectives'], rounded_coarse_ev['objectives'],
        )
        rc_flips = (
            []
            if rounded_coarse_ev['physical_failures']
            else _rounding_coarse_flip_reasons(raw_coarse_ev, rounded_coarse_ev)
        )

        if rounded_coarse_ev['physical_failures'] or rc_flips:
            staging_dir.mkdir(parents=True, exist_ok=False)
            if not rounding['same_as_raw']:
                os.replace(rc_staging_dir, staging_dir / 'coarse_rounded')
            elapsed_s = perf_counter() - started
            if rounded_coarse_ev['physical_failures']:
                pt_status = 'fine_failed_physical'
                fail_kind: str | None = str(rounded_coarse_ev['physical_failures'][0].get('failure_kind', 'other'))
                flips: list[str] = []
            else:
                pt_status = 'flipped'
                fail_kind = (
                    str(rounded_coarse_ev['qualification_flips'][0].get('failure_kind', 'applicability'))
                    if rounded_coarse_ev['qualification_flips']
                    else None
                )
                flips = rc_flips
            rounding_record = {
                **rounding,
                'coarse_rounded_directory': coarse_rounded_rel_dir,
                'raw_coarse_objectives': deepcopy(raw_coarse_ev['objectives']),
                'rounded_coarse_objectives': deepcopy(rounded_coarse_ev['objectives']),
                'fine_objectives': None,
                'delta_U_coarse': delta_u_c,
                'delta_R_coarse': delta_r_c,
                'delta_U_fine': None,
                'delta_R_fine': None,
            }
            fc_record = {
                'format': FINE_CHECK_FORMAT,
                'design_index': design_index,
                'trigger': trigger,
                'directory': final_rel_dir,
                'record_file': f'{final_rel_dir}/fine_check.json',
                'coarse_grid': list(space.coarse_grid),
                'fine_grid': list(fine_grid),
                'coarse_fixed_port_x_cells': (
                    list(space.base_config.flags.fixed_port_x_cells)
                    if space.base_config.flags.fixed_port_x_cells is not None
                    else None
                ),
                'fine_fixed_port_x_cells': (
                    list(fine_fixed_port_x_cells) if fine_fixed_port_x_cells is not None else None
                ),
                'fine_metric_tol': float(fine_metric_tol),
                'policy': deepcopy(policy),
                'rounding': rounding_record,
                'low_re_heat_share': _build_low_re_record(raw_coarse_ev, rounded_coarse_ev, None),
                'point_verification_status': pt_status,
                'failure_kind': fail_kind,
                'flip_reasons': flips,
                'comparison': None,
                'diagnostic_comparison': None,
                'raw_coarse_summary': raw_coarse_ev['stage_summary'],
                'coarse_summary': rounded_coarse_ev['stage_summary'],
                'fine_summary': None,
                'fine_objectives': None,
                'fine_constraint_checks': None,
                'physical_failures': rounded_coarse_ev['physical_failures'],
                'qualification_flips': rounded_coarse_ev['qualification_flips'],
                'per_side_accuracy_statement': deepcopy(PER_SIDE_ACCURACY_STATEMENT),
                'elapsed_s': float(elapsed_s),
            }
            payload_text = json.dumps(fc_record, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
            record_path = staging_dir / 'fine_check.json'
            write_text(record_path, payload_text)
            record_sha = _sha256_file(record_path)
            return staging_dir, fc_record, record_sha

        fine_inputs = build_fine_condition_configs(space, rounded_x, fine_grid, fine_fixed_port_x_cells)
        control.check_cancelled()
        batch_result = evaluate_compact_condition_batch(
            fine_inputs,
            output_dir=staging_dir,
            baseline=None,
            control=control,
            workers=worker_count,
            resume_saved=False,
            allow_nu_re_extrapolation=False,
            allow_low_re_corners=policy['allow_low_re_corners'],
            max_low_re_heat_share=policy['max_low_re_heat_share'],
            allow_df_speed_admission=policy['allow_df_speed_admission'],
            allow_calibration_transfer=policy['allow_calibration_transfer'],
            mid_solve_checkpoint=True,
            low_re_eligibility_cap=policy['max_low_re_heat_share'],
            include_low_re_margin=policy['allow_low_re_corners'],
            on_update=on_update,
        )
        control.check_cancelled()
        if not rounding['same_as_raw']:
            os.replace(rc_staging_dir, staging_dir / 'coarse_rounded')
        elapsed_s = perf_counter() - started

        summaries_override = batch_result.get('summaries') if batch_result.get('status') == 'completed' else None
        fine_ev = _load_batch_evidence(
            staging_dir, requirements, expected_cids, policy,
            label=f'fine design {design_index}',
            expected_grid=fine_grid,
            expected_fixed_port_x_cells=fine_fixed_port_x_cells,
            expected_inputs=fine_inputs,
            summaries_override=summaries_override,
        )
        verdict = _evaluate_fine_vs_coarse(rounded_coarse_ev, fine_ev, fine_metric_tol=fine_metric_tol)
        delta_u_f, delta_r_f = _compute_objective_deltas(
            raw_coarse_ev['objectives'], verdict['fine_objectives'],
        )
        rounding_record = {
            **rounding,
            'coarse_rounded_directory': coarse_rounded_rel_dir,
            'raw_coarse_objectives': deepcopy(raw_coarse_ev['objectives']),
            'rounded_coarse_objectives': deepcopy(rounded_coarse_ev['objectives']),
            'fine_objectives': deepcopy(verdict['fine_objectives']),
            'delta_U_coarse': delta_u_c,
            'delta_R_coarse': delta_r_c,
            'delta_U_fine': delta_u_f,
            'delta_R_fine': delta_r_f,
        }

        fc_record = {
            'format': FINE_CHECK_FORMAT,
            'design_index': design_index,
            'trigger': trigger,
            'directory': final_rel_dir,
            'record_file': f'{final_rel_dir}/fine_check.json',
            'coarse_grid': list(space.coarse_grid),
            'fine_grid': list(fine_grid),
            'coarse_fixed_port_x_cells': (
                list(space.base_config.flags.fixed_port_x_cells)
                if space.base_config.flags.fixed_port_x_cells is not None
                else None
            ),
            'fine_fixed_port_x_cells': (
                list(fine_fixed_port_x_cells) if fine_fixed_port_x_cells is not None else None
            ),
            'fine_metric_tol': float(fine_metric_tol),
            'policy': deepcopy(policy),
            'rounding': rounding_record,
            'low_re_heat_share': _build_low_re_record(raw_coarse_ev, rounded_coarse_ev, fine_ev),
            'point_verification_status': verdict['point_verification_status'],
            'failure_kind': verdict['failure_kind'],
            'flip_reasons': verdict['flip_reasons'],
            'comparison': verdict['comparison'],
            'diagnostic_comparison': verdict['diagnostic_comparison'],
            'raw_coarse_summary': raw_coarse_ev['stage_summary'],
            'coarse_summary': verdict['coarse_summary'],
            'fine_summary': verdict['fine_summary'],
            'fine_objectives': verdict['fine_objectives'],
            'fine_constraint_checks': verdict['fine_constraint_checks'],
            'physical_failures': verdict['physical_failures'],
            'qualification_flips': verdict['qualification_flips'],
            'per_side_accuracy_statement': deepcopy(PER_SIDE_ACCURACY_STATEMENT),
            'elapsed_s': float(elapsed_s),
        }
        payload_text = json.dumps(fc_record, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
        record_path = staging_dir / 'fine_check.json'
        write_text(record_path, payload_text)
        record_sha = _sha256_file(record_path)
        return staging_dir, fc_record, record_sha
    except BaseException:
        shutil.rmtree(rc_staging_dir, ignore_errors=True)
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def _commit_staged_fine_check(
    study_dir: Path,
    design_index: int,
    staging_dir: Path,
    fc_record: dict[str, Any],
    record_sha: str,
    *,
    base_fingerprint: str,
    expected_revision: int | None = None,
    time_to_first_verified_s: float | None = None,
    auto_fine_check_elapsed_s: float | None = None,
) -> dict[str, Any]:
    """Commit one staged fine-check result under exclusive lock with tamper and stale-result guards."""
    input_path = study_dir / 'optimization-input.json'
    report_path = study_dir / 'optimization.json'
    final_dir = study_dir / 'fine_checks' / f'design_{design_index:04d}'

    try:
        with _acquire_study_lock(study_dir):
            if not input_path.is_file() or not report_path.is_file():
                raise FineCheckEvidenceError('study files disappeared before fine-check commit')
            try:
                latest_record = json.loads(report_path.read_text(encoding='utf-8'))
            except Exception as exc:
                raise FineCheckEvidenceError(f'corrupt optimization.json during fine-check commit: {exc}') from exc
            if not isinstance(latest_record, dict):
                raise FineCheckEvidenceError('optimization.json must be a JSON object')

            # Reject any concurrent tamper of frozen inputs or coarse history.
            current_fp = _study_coarse_fingerprint(input_path, latest_record)
            if current_fp != base_fingerprint:
                raise FineCheckEvidenceError(
                    'concurrent tamper detected in optimization-input.json or coarse history before fine-check commit'
                )

            # Audit all existing committed fine checks before publishing.
            audit_fine_check_evidence(study_dir, latest_record, strict=True)

            current_rev = int(latest_record.get('recommendation_revision', 0))
            if expected_revision is not None and current_rev != expected_revision:
                raise StaleRecommendationError(
                    f'late fine-check result for design {design_index} expected revision {expected_revision}, '
                    f'but study is already at newer revision {current_rev}'
                )
            existing_checks = latest_record.get('fine_checks')
            if not isinstance(existing_checks, dict):
                existing_checks = {}
                latest_record['fine_checks'] = existing_checks
            if str(design_index) in existing_checks or final_dir.exists():
                raise StaleRecommendationError(
                    f'design {design_index} already has a committed fine check at revision {current_rev}'
                )

            # Atomically move staged directory into place before replacing optimization.json.
            os.replace(staging_dir, final_dir)
            new_rev = current_rev + 1

            summary_entry = {
                'design_index': design_index,
                'trigger': fc_record['trigger'],
                'directory': fc_record['directory'],
                'record_file': fc_record['record_file'],
                'record_sha256': record_sha,
                'coarse_grid': fc_record['coarse_grid'],
                'fine_grid': fc_record['fine_grid'],
                'fine_fixed_port_x_cells': fc_record['fine_fixed_port_x_cells'],
                'fine_metric_tol': fc_record['fine_metric_tol'],
                'rounding': fc_record['rounding'],
                'low_re_heat_share': fc_record['low_re_heat_share'],
                'point_verification_status': fc_record['point_verification_status'],
                'failure_kind': fc_record['failure_kind'],
                'flip_reasons': fc_record['flip_reasons'],
                'comparison': fc_record['comparison'],
                'diagnostic_comparison': fc_record['diagnostic_comparison'],
                'raw_coarse_summary': fc_record['raw_coarse_summary'],
                'coarse_summary': fc_record['coarse_summary'],
                'fine_summary': fc_record['fine_summary'],
                'fine_objectives': fc_record['fine_objectives'],
                'fine_constraint_checks': fc_record['fine_constraint_checks'],
                'elapsed_s': fc_record['elapsed_s'],
                'published_revision': new_rev,
            }
            existing_checks[str(design_index)] = summary_entry
            latest_record['recommendation_revision'] = new_rev

            fc_summary = latest_record.get('fine_check_summary')
            if not isinstance(fc_summary, dict):
                fc_summary = {}
                latest_record['fine_check_summary'] = fc_summary
            if time_to_first_verified_s is not None and fc_summary.get('time_to_first_verified_s') is None:
                fc_summary['time_to_first_verified_s'] = float(time_to_first_verified_s)
            if auto_fine_check_elapsed_s is not None:
                fc_summary['auto_fine_check_elapsed_s'] = float(auto_fine_check_elapsed_s)

            apply_parametric_recommendations(latest_record)
            write_text(
                report_path,
                json.dumps(latest_record, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
            )
            return latest_record
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def verify_parametric_design(
    study_dir: str | Path,
    design_index: int,
    *,
    output_dir: str | Path | None = None,
    fine_grid: Sequence[int] | None = None,
    fine_fixed_port_x_cells: Sequence[int] | None = None,
    fine_metric_tol: float = FINE_METRIC_TOL,
    expected_revision: int | None = None,
    control: RunControl = RunControl(),
    workers: int | None = None,
    on_update=None,
) -> dict[str, Any]:
    """Run an on-demand single-point fine-grid check and publish atomically.

    If ``output_dir`` is given, opens ``study_dir`` strictly read-only and publishes a new
    self-contained study directory at ``output_dir``. Otherwise updates ``study_dir`` in place
    under an exclusive lock with concurrent-tamper and late-result revision protection.
    """
    reject_boolean(design_index)
    if type(design_index) is not int or design_index < 0:
        raise ValueError(f'design_index must be an integer >= 0, got {design_index!r}')
    if expected_revision is not None:
        reject_boolean(expected_revision)
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError(f'expected_revision must be an integer >= 0, got {expected_revision!r}')
    tol = validate_fine_metric_tol(fine_metric_tol)
    control.check_cancelled()

    source_dir = Path(study_dir).resolve(strict=True)
    if output_dir is not None:
        # Validate source strictly read-only before creating output_dir.
        input_path = source_dir / 'optimization-input.json'
        report_path = source_dir / 'optimization.json'
        if not input_path.is_file() or not report_path.is_file():
            raise FineCheckEvidenceError('study_dir must contain optimization-input.json and optimization.json')
        frozen = json.loads(input_path.read_text(encoding='utf-8'))
        record = json.loads(report_path.read_text(encoding='utf-8'))
        space, requirements, policy, expected_cids = _reconstruct_space_and_policy(frozen)
        audit_fine_check_evidence(source_dir, record, frozen=frozen, strict=True)
        resolved_grid, resolved_fixed = resolve_parametric_fine_grid(
            space, fine_grid=fine_grid, fine_fixed_port_x_cells=fine_fixed_port_x_cells,
        )
        history = record.get('history') or []
        if design_index >= len(history) or history[design_index].get('status') != 'completed':
            raise ValueError(f'design_index {design_index} is not a completed parametric design')
        if expected_revision is not None and int(record.get('recommendation_revision', 0)) != expected_revision:
            raise StaleRecommendationError(
                f'expected revision {expected_revision}, but study is at revision '
                f'{int(record.get("recommendation_revision", 0))}'
            )
        if str(design_index) in (record.get('fine_checks') or {}):
            raise StaleRecommendationError(f'design {design_index} already has a committed fine check')

        target_dir = Path(output_dir).resolve()
        _copy_study_readonly_to_new_dir(source_dir, target_dir)
        base_fp = _study_coarse_fingerprint(target_dir / 'optimization-input.json', record)
        row = history[design_index]
        staging_dir, fc_record, record_sha = _run_single_point_solve(
            study_dir=target_dir,
            design_index=design_index,
            row=row,
            space=space,
            requirements=requirements,
            policy=policy,
            expected_cids=expected_cids,
            fine_grid=resolved_grid,
            fine_fixed_port_x_cells=resolved_fixed,
            fine_metric_tol=tol,
            trigger='on_demand',
            control=control,
            workers=workers,
            on_update=on_update,
        )
        return _commit_staged_fine_check(
            target_dir,
            design_index,
            staging_dir,
            fc_record,
            record_sha,
            base_fingerprint=base_fp,
            expected_revision=expected_revision,
        )

    # In-place update: read snapshot under brief lock, solve in isolated staging dir, commit under lock.
    with _acquire_study_lock(source_dir):
        input_path = source_dir / 'optimization-input.json'
        report_path = source_dir / 'optimization.json'
        if not input_path.is_file() or not report_path.is_file():
            raise FineCheckEvidenceError('study_dir must contain optimization-input.json and optimization.json')
        frozen = json.loads(input_path.read_text(encoding='utf-8'))
        record = json.loads(report_path.read_text(encoding='utf-8'))
        space, requirements, policy, expected_cids = _reconstruct_space_and_policy(frozen)
        audit_fine_check_evidence(source_dir, record, frozen=frozen, strict=True)
        resolved_grid, resolved_fixed = resolve_parametric_fine_grid(
            space, fine_grid=fine_grid, fine_fixed_port_x_cells=fine_fixed_port_x_cells,
        )
        history = record.get('history') or []
        if design_index >= len(history) or history[design_index].get('status') != 'completed':
            raise ValueError(f'design_index {design_index} is not a completed parametric design')
        current_rev = int(record.get('recommendation_revision', 0))
        if expected_revision is not None and current_rev != expected_revision:
            raise StaleRecommendationError(
                f'expected revision {expected_revision}, but study is already at revision {current_rev}'
            )
        if str(design_index) in (record.get('fine_checks') or {}):
            raise StaleRecommendationError(
                f'design {design_index} already has a committed fine check at revision {current_rev}'
            )
        base_fp = _study_coarse_fingerprint(input_path, record)
        row = deepcopy(history[design_index])

    staging_dir, fc_record, record_sha = _run_single_point_solve(
        study_dir=source_dir,
        design_index=design_index,
        row=row,
        space=space,
        requirements=requirements,
        policy=policy,
        expected_cids=expected_cids,
        fine_grid=resolved_grid,
        fine_fixed_port_x_cells=resolved_fixed,
        fine_metric_tol=tol,
        trigger='on_demand',
        control=control,
        workers=workers,
        on_update=on_update,
    )
    return _commit_staged_fine_check(
        source_dir,
        design_index,
        staging_dir,
        fc_record,
        record_sha,
        base_fingerprint=base_fp,
        expected_revision=expected_revision,
    )


def run_automatic_fine_checks(
    study_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    fine_check: Mapping[str, Any] | None = None,
    control: RunControl = RunControl(),
    workers: int | None = None,
    on_update=None,
) -> dict[str, Any]:
    """Run formal-first automatic fine checks (up to k_fine + max_extra_after_flips) on a completed study.

    If ``output_dir`` is given, opens ``study_dir`` strictly read-only and publishes to ``output_dir``.
    """
    cfg = normalize_fine_check_config(fine_check) if fine_check is not None else default_fine_check_config(enabled=True)
    assert cfg is not None
    control.check_cancelled()

    source_dir = Path(study_dir).resolve(strict=True)
    input_path = source_dir / 'optimization-input.json'
    report_path = source_dir / 'optimization.json'
    if not input_path.is_file() or not report_path.is_file():
        raise FineCheckEvidenceError('study_dir must contain optimization-input.json and optimization.json')
    frozen = json.loads(input_path.read_text(encoding='utf-8'))
    record = json.loads(report_path.read_text(encoding='utf-8'))
    space, requirements, policy, expected_cids = _reconstruct_space_and_policy(frozen)
    audit_fine_check_evidence(source_dir, record, frozen=frozen, strict=True)
    resolved_grid, resolved_fixed = resolve_parametric_fine_grid(
        space,
        fine_grid=cfg['fine_grid'],
        fine_fixed_port_x_cells=cfg['fine_fixed_port_x_cells'],
    )

    if output_dir is not None:
        target_dir = Path(output_dir).resolve()
        _copy_study_readonly_to_new_dir(source_dir, target_dir)
    else:
        target_dir = source_dir

    # Persist normalized fine_check_config atomically before checking points.
    with _acquire_study_lock(target_dir):
        latest = json.loads((target_dir / 'optimization.json').read_text(encoding='utf-8'))
        latest['fine_check_config'] = deepcopy(cfg)
        latest.setdefault('fine_checks', {})
        latest.setdefault('recommendation_revision', 0)
        apply_parametric_recommendations(latest, fine_check_enabled=cfg['enabled'])
        write_text(
            target_dir / 'optimization.json',
            json.dumps(latest, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
        )
        base_fp = _study_coarse_fingerprint(target_dir / 'optimization-input.json', latest)

    if not cfg['enabled']:
        return latest

    k_fine = int(cfg['k_fine'])
    max_checks = int(cfg['max_fine_checks'])
    tol = float(cfg['fine_metric_tol'])
    objective_mode = str(latest.get('objective_mode', 'pareto_q_dp'))
    auto_started = perf_counter()
    first_verified_s: float | None = None
    checks_done = 0

    def _next_auto_candidate(rec: Mapping[str, Any]) -> int | None:
        history = rec.get('history') or ()
        fine_checks = rec.get('fine_checks') or {}
        f_active: list[int] = []
        f_passed = 0
        f_pending = 0
        e_active: list[int] = []
        e_passed = 0
        for row in history:
            if not isinstance(row, Mapping) or row.get('status') != 'completed' or not bool(row.get('feasible')):
                continue
            idx = int(row['index'])
            st = str((fine_checks.get(str(idx)) or {}).get('point_verification_status', 'pending_fine_check'))
            is_formal = bool(row.get('coarse_formal_eligible'))
            is_expl = bool(row.get('coarse_exploration_eligible')) and not is_formal
            if is_formal:
                if st == 'passed_formal':
                    f_passed += 1
                    f_active.append(idx)
                elif st == 'pending_fine_check':
                    f_pending += 1
                    f_active.append(idx)
            elif is_expl:
                if st == 'passed_exploration':
                    e_passed += 1
                    e_active.append(idx)
                elif st == 'pending_fine_check':
                    e_active.append(idx)

        # Formal pool first: allocate automatic budget to P(F) until k_fine passed or no unchecked rep remains.
        if f_active:
            if f_passed >= k_fine:
                return None
            reps = select_representative_points(history, f_active, objective_mode=objective_mode, k_target=k_fine)
            for idx in reps:
                if str(idx) not in fine_checks:
                    return idx
            # Formal front already has all representative points checked (passed), or no unchecked reps remain.
            if f_passed > 0 or f_pending > 0:
                return None

        # Only when F has no pending points and 0 passed may automatic budget go to P(E).
        if f_passed == 0 and f_pending == 0 and e_active:
            if e_passed >= k_fine:
                return None
            reps = select_representative_points(history, e_active, objective_mode=objective_mode, k_target=k_fine)
            for idx in reps:
                if str(idx) not in fine_checks:
                    return idx
        return None

    while checks_done < max_checks:
        control.check_cancelled()
        next_idx = _next_auto_candidate(latest)
        if next_idx is None:
            break
        row = deepcopy(latest['history'][next_idx])
        staging_dir, fc_record, record_sha = _run_single_point_solve(
            study_dir=target_dir,
            design_index=next_idx,
            row=row,
            space=space,
            requirements=requirements,
            policy=policy,
            expected_cids=expected_cids,
            fine_grid=resolved_grid,
            fine_fixed_port_x_cells=resolved_fixed,
            fine_metric_tol=tol,
            trigger='automatic',
            control=control,
            workers=workers,
            on_update=on_update,
        )
        checks_done += 1
        elapsed_now = perf_counter() - auto_started
        if first_verified_s is None and fc_record['point_verification_status'] in ('passed_formal', 'passed_exploration'):
            first_verified_s = elapsed_now
        latest = _commit_staged_fine_check(
            target_dir,
            next_idx,
            staging_dir,
            fc_record,
            record_sha,
            base_fingerprint=base_fp,
            expected_revision=int(latest.get('recommendation_revision', 0)),
            time_to_first_verified_s=first_verified_s,
            auto_fine_check_elapsed_s=elapsed_now,
        )

    # Record final automatic elapsed time even if zero checks ran or all flipped.
    with _acquire_study_lock(target_dir):
        latest = json.loads((target_dir / 'optimization.json').read_text(encoding='utf-8'))
        fc_sum = latest.get('fine_check_summary')
        if isinstance(fc_sum, dict):
            fc_sum['auto_fine_check_elapsed_s'] = float(perf_counter() - auto_started)
            if first_verified_s is not None and fc_sum.get('time_to_first_verified_s') is None:
                fc_sum['time_to_first_verified_s'] = float(first_verified_s)
        write_text(
            target_dir / 'optimization.json',
            json.dumps(latest, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
        )
    return latest
