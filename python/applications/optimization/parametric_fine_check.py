"""Fine-grid verification, formal-first recommendation, and atomic publication for parametric_v1."""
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
from tm1.file_io.case_io import _read_case_manifest, load_case, load_case_header
from tm1.file_io.file_snapshot import copy_saved_file
from tm1.file_io.metrics_io import load_metrics
from tm1.file_io.output_lock import LockBusy, hold_lock
from tm1.file_io.result_io import load_result, load_result_header
from tm1.file_io.text_file import write_text
from tm1.model_configs.model_parameters import load_model_parameters
from tm1.physical_models.range_policy import parameter_bounds
from tm1.postprocess.claims import DESIGN_GATES, claim_fields
from tm1.postprocess.research_admission import DEFAULT_MAX_LOW_RE_HEAT_SHARE
from tm1.postprocess.verification_policy import (
    BO_FINE_METRIC_NATIVE_SPECS,
    BO_FINE_METRICS,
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
from tm1.preprocess.inlet_flow import total_inlet_mass_capacity
from tm1.run_control.module_ports import RunControl
from tm1.run_control.paused_run import PausedRun

from .multi_condition import (
    ConditionInput,
    condition_worker_count,
    evaluate_compact_condition_batch,
    extract_water_subcooling_margins,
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
    PRESCREEN_REJECTION_STAGES,
    ParametricSpace,
    _inlet_re_bounds_by_fluid,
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
# The water property range ends at 363.15 K in model_parameters_v1.json.
# That limit lies about 9.0 K below T_sat (~372.15 K) at the F-2 local pressure (~97.8 kPa, not 1 atm).
# Setting a 6.0 K floor (357.15 K) matches the 15.0 K subcooling tier there until a fine check measures the actual shift.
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
    'fine_dp_metric_tol',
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


class FineCheckBudgetConflictError(ValueError):
    """Raised when a requested automatic fine-check budget shrinks below already recorded checks."""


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
        a, b = (du, dr) if du <= dr else (dr, du)
        return math.hypot(a, b)

    knee = min(
        remaining,
        key=lambda r: (ideal_dist(r), *_tie_key(r)),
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


def _space_with_rounded_ports(
    space: ParametricSpace,
    rounding: Mapping[str, Any] | None,
) -> ParametricSpace:
    """Return a ParametricSpace whose port_template matches the rounded design geometry."""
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
    """Round one continuous BO design to manufacturable steps inside the study box.

    Delegates pure geometry rounding to ``parametric_rounding.round_parametric_geometry_details``
    and evaluates raw analytic feasibility on the rounded design via
    ``rounded_space._check_raw_analytic_feasibility(rounded_x)``.
    """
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
    """Recompute condition eligibility strictly from raw postprocess evidence under the study policy.

    Completed rows and qualification-only failures require complete qualification, claims, and
    acceptance mappings. Pre-qualification physical failures without complete postprocess evidence
    are classified as strictly rejected without trusting any cached eligibility flags.
    """
    low_re_cap = float(policy['max_low_re_heat_share'])
    allow_low_re_margin = bool(policy['allow_low_re_corners'])
    status = str(cond_row.get('status', ''))
    saved_elig = cond_row.get('eligibility')
    qualification = cond_row.get('qualification')
    claims = cond_row.get('claims')
    acceptance = cond_row.get('acceptance')

    has_full_evidence = (
        isinstance(qualification, Mapping)
        and isinstance(claims, Mapping)
        and isinstance(acceptance, Mapping)
    )

    if status == 'completed':
        if not has_full_evidence:
            raise FineCheckEvidenceError(
                f'{label}: completed condition is missing raw qualification, claims, or acceptance evidence'
            )
        for req_sec in ('execution', 'convergence', 'physical', 'metrics', 'model_scope'):
            sec_val = qualification.get(req_sec)
            if not isinstance(sec_val, Mapping) or sec_val.get('passed') is not True:
                raise FineCheckEvidenceError(
                    f'{label}: completed condition did not pass {req_sec} qualification'
                )
        if acceptance.get('passed') is not True:
            raise FineCheckEvidenceError(f'{label}: completed condition did not pass research acceptance')
    elif status == 'failed' and _condition_failed_only_qualification(cond_row):
        if not has_full_evidence:
            raise FineCheckEvidenceError(
                f'{label}: qualification-failed condition is missing raw qualification, claims, or acceptance evidence'
            )

    if has_full_evidence:
        # Reuse the reopen claim_fields checks so missing or invalid qualification/acceptance fields
        # are rejected before publish, audit, or export rather than failing only at read_record.
        try:
            claim_fields('bo_condition', qualification, study_acceptance=acceptance)
        except (TypeError, ValueError) as exc:
            raise FineCheckEvidenceError(f'{label}: invalid qualification or acceptance record: {exc}') from exc

        if qualification.get('definition') != 'result_qualification_v1':
            raise FineCheckEvidenceError(
                f'{label}: qualification must declare definition="result_qualification_v1"'
            )
        for q_sec in ('execution', 'convergence', 'physical', 'applicability', 'metrics', 'model_scope', 'design', 'optimization'):
            if not isinstance(qualification.get(q_sec), Mapping):
                raise FineCheckEvidenceError(f'{label}: qualification is missing mapping section {q_sec!r}')
        for q_sec in ('execution', 'convergence', 'physical', 'applicability', 'metrics', 'model_scope', 'optimization'):
            if type(qualification[q_sec].get('passed')) is not bool:
                raise FineCheckEvidenceError(f'{label}: qualification.{q_sec}.passed must be a boolean')
        design_q = qualification['design']
        if type(design_q.get('eligible')) is not bool:
            raise FineCheckEvidenceError(f'{label}: qualification.design.eligible must be a boolean')
        if (design_q['eligible'] is True) != (design_q.get('status') == 'eligible'):
            raise FineCheckEvidenceError(
                f'{label}: qualification.design.status ({design_q.get("status")!r}) contradicts eligible={design_q["eligible"]!r}'
            )
        opt_q = qualification['optimization']
        if (opt_q['passed'] is True) != (opt_q.get('status') == 'passed'):
            raise FineCheckEvidenceError(
                f'{label}: qualification.optimization.status ({opt_q.get("status")!r}) contradicts passed={opt_q["passed"]!r}'
            )
        design_reqs = design_q.get('requirements')
        if not isinstance(design_reqs, Mapping):
            raise FineCheckEvidenceError(f'{label}: qualification.design.requirements must be a mapping')
        for gate in DESIGN_GATES:
            if gate not in design_reqs or type(design_reqs[gate]) is not bool:
                raise FineCheckEvidenceError(
                    f'{label}: qualification.design.requirements.{gate} must be a boolean'
                )
        for q_sec in ('execution', 'convergence', 'physical', 'applicability', 'metrics', 'model_scope'):
            if design_reqs[q_sec] is not qualification[q_sec]['passed']:
                raise FineCheckEvidenceError(
                    f'{label}: qualification.design.requirements.{q_sec} contradicts qualification.{q_sec}.passed'
                )
        full_solve_q = qualification.get('full_solve')
        if full_solve_q is not None:
            if not isinstance(full_solve_q, Mapping) or type(full_solve_q.get('passed')) is not bool:
                raise FineCheckEvidenceError(f'{label}: qualification.full_solve.passed must be a boolean')
            if design_reqs['full_solve'] is not full_solve_q['passed']:
                raise FineCheckEvidenceError(
                    f'{label}: qualification.design.requirements.full_solve contradicts qualification.full_solve.passed'
                )
        if status == 'completed' and design_reqs['full_solve'] is not True:
            raise FineCheckEvidenceError(f'{label}: completed condition did not pass full_solve qualification')
        if design_q['eligible'] is True:
            for q_sec in ('execution', 'convergence', 'physical', 'applicability', 'metrics', 'model_scope', 'optimization'):
                if qualification[q_sec]['passed'] is not True:
                    raise FineCheckEvidenceError(
                        f'{label}: qualification.design.eligible=True contradicts qualification.{q_sec}.passed=False'
                    )
            if design_reqs['full_solve'] is not True:
                raise FineCheckEvidenceError(
                    f'{label}: qualification.design.eligible=True contradicts full_solve=False'
                )
        if qualification['optimization']['passed'] is True:
            for q_sec in ('execution', 'convergence', 'physical', 'applicability', 'metrics', 'model_scope'):
                if qualification[q_sec]['passed'] is not True:
                    raise FineCheckEvidenceError(
                        f'{label}: qualification.optimization.passed=True contradicts qualification.{q_sec}.passed=False'
                    )
            if design_reqs['full_solve'] is not True:
                raise FineCheckEvidenceError(
                    f'{label}: qualification.optimization.passed=True contradicts full_solve=False'
                )

        if not isinstance(claims.get('ranges'), (list, tuple)) or type(claims.get('extrapolated')) is not bool:
            raise FineCheckEvidenceError(
                f'{label}: claims must provide ranges (list) and extrapolated (bool)'
            )
        for acc_bool in ('passed', 'strict_passed', 'nu_re_extrapolated'):
            if type(acceptance.get(acc_bool)) is not bool:
                raise FineCheckEvidenceError(f'{label}: acceptance.{acc_bool} must be a boolean')
        if not isinstance(acceptance.get('extrapolation_checks'), (list, tuple)):
            raise FineCheckEvidenceError(f'{label}: acceptance.extrapolation_checks must be a list')
        if acceptance.get('strict_passed') is True:
            if (
                qualification['applicability']['passed'] is not True
                or qualification['optimization']['passed'] is not True
            ):
                raise FineCheckEvidenceError(
                    f'{label}: acceptance.strict_passed=True contradicts applicability or optimization qualification'
                )

        # Validate per-range claims consistency against original Nu Re windows and allowed bounds.
        # Normal rejected outside_limit rows legitimately record extrapolated=False when no study exception applies.
        re_bounds_by_fluid = _inlet_re_bounds_by_fluid()

        def _nu_re_orig_bounds(source_val: Any) -> tuple[float, float] | None:
            if (
                isinstance(source_val, (list, tuple))
                and len(source_val) == 3
                and str(source_val[0]) in ('nu', 'nu_raw')
                and str(source_val[1]) in re_bounds_by_fluid
            ):
                return re_bounds_by_fluid[str(source_val[1])]
            return None

        def _nu_check_key(entry: Mapping[str, Any]) -> tuple[str, str, tuple[str, ...], str, str | None] | None:
            src_val = entry.get('source')
            if not isinstance(src_val, (list, tuple)) or not src_val or not all(isinstance(p, str) for p in src_val):
                return None
            grp_val = entry.get('group')
            side_val = entry.get('side')
            qty_val = entry.get('quantity')
            unit_val = entry.get('unit')
            if type(grp_val) is not str or type(side_val) is not str or type(qty_val) is not str:
                return None
            if unit_val is not None and type(unit_val) is not str:
                return None
            return (grp_val, side_val, tuple(src_val), qty_val, unit_val)

        has_nu_high_re_claim = False
        nu_ranges_by_side: dict[str, list[Mapping[str, Any]]] = {'A': [], 'B': []}
        nu_claims_by_key: dict[tuple[str, str, tuple[str, ...], str, str | None], list[Mapping[str, Any]]] = {}
        for rng in claims['ranges']:
            if not isinstance(rng, Mapping):
                raise FineCheckEvidenceError(f'{label}: claims.ranges entries must be mappings')
            omax = rng.get('observed_max')
            amax = rng.get('allowed_max')
            omin = rng.get('observed_min')
            amin = rng.get('allowed_min')
            src = rng.get('source')
            is_nu_re = (
                rng.get('quantity') == 'Re'
                and isinstance(src, (list, tuple))
                and bool(src)
                and str(src[0]).startswith('nu')
            )
            if is_nu_re:
                rng_key = _nu_check_key(rng)
                if rng_key is None:
                    raise FineCheckEvidenceError(f'{label}: claims.ranges Nu Re entry has invalid check identity')
                nu_claims_by_key.setdefault(rng_key, []).append(rng)
                if rng_key[1] in nu_ranges_by_side:
                    nu_ranges_by_side[rng_key[1]].append(rng)
            for bound_name, bval in (('observed_min', omin), ('observed_max', omax), ('allowed_min', amin), ('allowed_max', amax)):
                if bval is not None:
                    if isinstance(bval, bool) or not isinstance(bval, (int, float)) or not math.isfinite(float(bval)):
                        raise FineCheckEvidenceError(f'{label}: invalid {bound_name}={bval!r} in claims.ranges')
            if omin is not None and omax is not None and float(omin) > float(omax):
                raise FineCheckEvidenceError(f'{label}: claims.ranges observed_min ({omin}) > observed_max ({omax})')
            if amin is not None and amax is not None and float(amin) > float(amax):
                raise FineCheckEvidenceError(f'{label}: claims.ranges allowed_min ({amin}) > allowed_max ({amax})')
            if is_nu_re:
                orig_b = _nu_re_orig_bounds(src)
                if orig_b is not None:
                    orig_lo, orig_hi = orig_b
                    exp_alo, exp_ahi = parameter_bounds((orig_lo, orig_hi))
                    if amin is not None and not math.isclose(float(amin), exp_alo, rel_tol=1e-12, abs_tol=1e-12):
                        raise FineCheckEvidenceError(
                            f'{label}: claims.ranges Nu Re allowed_min ({amin}) disagrees with parameter bounds ({exp_alo})'
                        )
                    if amax is not None and not math.isclose(float(amax), exp_ahi, rel_tol=1e-12, abs_tol=1e-12):
                        raise FineCheckEvidenceError(
                            f'{label}: claims.ranges Nu Re allowed_max ({amax}) disagrees with parameter bounds ({exp_ahi})'
                        )
                    if omax is not None and float(omax) > orig_hi:
                        has_nu_high_re_claim = True
                        if rng.get('status') == 'within_original':
                            raise FineCheckEvidenceError(
                                f'{label}: claims.ranges Nu Re observed_max ({omax}) exceeds original upper bound ({orig_hi}) '
                                f'with status="within_original"'
                            )
                    if omin is not None and float(omin) < orig_lo and rng.get('status') == 'within_original':
                        raise FineCheckEvidenceError(
                            f'{label}: claims.ranges Nu Re observed_min ({omin}) is below original lower bound ({orig_lo}) '
                            f'with status="within_original"'
                        )
            # Match producer hard-bound and 1-ULP margin band semantics in python/physical_models/range_policy.py:29-37,
            # native/postprocess/result_checks.cpp:54-60, and native/solver/stage_records.hpp:105.
            is_hard_bounds = isinstance(src, (list, tuple)) and bool(src) and str(src[0]) == 'geometry'
            if is_hard_bounds and rng.get('status') == 'within_margin':
                raise FineCheckEvidenceError(
                    f'{label}: hard geometry range cannot declare status="within_margin"'
                )
            use_margin_nextafter = (not is_hard_bounds) and (rng.get('status') == 'within_margin')
            eff_amax = (
                math.nextafter(float(amax), math.inf)
                if (amax is not None and use_margin_nextafter)
                else (float(amax) if amax is not None else None)
            )
            eff_amin = (
                math.nextafter(float(amin), -math.inf)
                if (amin is not None and use_margin_nextafter)
                else (float(amin) if amin is not None else None)
            )
            if omax is not None and eff_amax is not None and float(omax) > eff_amax:
                if rng.get('status') != 'outside_limit':
                    raise FineCheckEvidenceError(
                        f'{label}: claims.ranges observed_max ({omax}) exceeds allowed_max ({amax}) with non-outside status {rng.get("status")!r}'
                    )
                if is_nu_re:
                    has_nu_high_re_claim = True
            if omin is not None and eff_amin is not None and float(omin) < eff_amin and rng.get('status') != 'outside_limit':
                raise FineCheckEvidenceError(
                    f'{label}: claims.ranges observed_min ({omin}) is below allowed_min ({amin}) with non-outside status {rng.get("status")!r}'
                )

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
        # Reject any conflict between raw acceptance/claims/qualification/policy and recomputed eligibility.
        low_re_acc = acceptance.get('low_re_corners')
        has_positive_low_re = False
        lr_shares = recomputed.get('low_re_heat_share')
        if isinstance(lr_shares, Mapping):
            for side in ('A', 'B'):
                sv = lr_shares.get(side)
                if sv is not None:
                    if isinstance(sv, bool) or not isinstance(sv, (int, float)) or not math.isfinite(sv) or float(sv) < 0.0:
                        raise FineCheckEvidenceError(f'{label}: invalid low_re_heat_share[{side!r}]={sv!r}')
                    if float(sv) > 0.0:
                        has_positive_low_re = True
        low_re_admitted = isinstance(low_re_acc, Mapping) and low_re_acc.get('passed') is True

        def _verify_admitted_nu_low_re_check(
            chk: Any,
            src_label: str,
            lr_sides_map: Mapping[str, Any] | None,
        ) -> None:
            if not isinstance(chk, Mapping):
                raise FineCheckEvidenceError(f'{label}: {src_label} entry must be a mapping')
            chk_key = _nu_check_key(chk)
            if chk_key is None:
                raise FineCheckEvidenceError(f'{label}: {src_label} entry has invalid check identity')
            grp, oc_side, oc_src, qty, _unit = chk_key
            if grp != 'final' or qty != 'Re' or oc_side not in ('A', 'B') or len(oc_src) != 3 or oc_src[0] not in ('nu', 'nu_raw'):
                raise FineCheckEvidenceError(
                    f'{label}: {src_label} entry {chk_key!r} is not a final Nu Re check'
                )
            bnds = chk.get('bounds')
            if (
                not isinstance(bnds, (list, tuple))
                or len(bnds) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in bnds)
            ):
                raise FineCheckEvidenceError(f'{label}: {src_label} {chk_key!r} has invalid original bounds {bnds!r}')
            b_lo, b_hi = float(bnds[0]), float(bnds[1])
            if not (0.0 < b_lo <= b_hi):
                raise FineCheckEvidenceError(f'{label}: {src_label} {chk_key!r} has non-positive or inverted bounds {bnds!r}')
            orig_b = _nu_re_orig_bounds(oc_src)
            if orig_b is not None:
                if not (
                    math.isclose(b_lo, orig_b[0], rel_tol=1e-12, abs_tol=1e-12)
                    and math.isclose(b_hi, orig_b[1], rel_tol=1e-12, abs_tol=1e-12)
                ):
                    raise FineCheckEvidenceError(
                        f'{label}: {src_label} {chk_key!r} bounds ({b_lo}, {b_hi}) disagree with authoritative Nu window {orig_b}'
                    )
            ab = chk.get('allowed_bounds')
            if ab is not None:
                if (
                    not isinstance(ab, (list, tuple))
                    or len(ab) != 2
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in ab)
                ):
                    raise FineCheckEvidenceError(f'{label}: {src_label} {chk_key!r} has invalid allowed_bounds {ab!r}')
                exp_ab = parameter_bounds((b_lo, b_hi))
                if not (
                    math.isclose(float(ab[0]), exp_ab[0], rel_tol=1e-12, abs_tol=1e-12)
                    and math.isclose(float(ab[1]), exp_ab[1], rel_tol=1e-12, abs_tol=1e-12)
                ):
                    raise FineCheckEvidenceError(
                        f'{label}: {src_label} {chk_key!r} allowed_bounds {ab!r} disagree with parameter bounds {exp_ab}'
                    )
            cmin = chk.get('minimum')
            cmax = chk.get('maximum')
            if (
                not isinstance(cmin, (list, tuple)) or not cmin
                or isinstance(cmin[0], bool) or not isinstance(cmin[0], (int, float)) or not math.isfinite(float(cmin[0]))
                or not isinstance(cmax, (list, tuple)) or not cmax
                or isinstance(cmax[0], bool) or not isinstance(cmax[0], (int, float)) or not math.isfinite(float(cmax[0]))
            ):
                raise FineCheckEvidenceError(f'{label}: {src_label} {chk_key!r} has invalid minimum/maximum')
            oc_min, oc_max = float(cmin[0]), float(cmax[0])
            if oc_min > oc_max:
                raise FineCheckEvidenceError(f'{label}: {src_label} {chk_key!r} minimum ({oc_min}) > maximum ({oc_max})')
            # Only low-end Re exceedance is allowed under low_re_corners; high-Re inside or outside margin is forbidden.
            if not (0.0 <= oc_min < b_lo and oc_max <= b_hi):
                raise FineCheckEvidenceError(
                    f'{label}: {src_label} {chk_key!r} observed Re [{oc_min}, {oc_max}] is not pure low-Re '
                    f'against original window [{b_lo}, {b_hi}]'
                )
            matched_ranges = nu_claims_by_key.get(chk_key)
            if not matched_ranges:
                raise FineCheckEvidenceError(
                    f'{label}: {src_label} {chk_key!r} has no matching claims.ranges entry (group/side/source/quantity/unit)'
                )
            for rng in matched_ranges:
                if rng.get('status') != chk.get('status'):
                    raise FineCheckEvidenceError(
                        f'{label}: {src_label} {chk_key!r} status ({chk.get("status")!r}) disagrees with claims.ranges ({rng.get("status")!r})'
                    )
                r_min = rng.get('observed_min')
                r_max = rng.get('observed_max')
                if (
                    r_min is None or r_max is None
                    or not math.isclose(float(r_min), oc_min, rel_tol=1e-12, abs_tol=1e-12)
                    or not math.isclose(float(r_max), oc_max, rel_tol=1e-12, abs_tol=1e-12)
                ):
                    raise FineCheckEvidenceError(
                        f'{label}: {src_label} {chk_key!r} extrema [{oc_min}, {oc_max}] disagree with '
                        f'claims.ranges [{r_min}, {r_max}]'
                    )
                if ab is not None:
                    r_alo = rng.get('allowed_min')
                    r_ahi = rng.get('allowed_max')
                    if (
                        r_alo is None or r_ahi is None
                        or not math.isclose(float(r_alo), float(ab[0]), rel_tol=1e-12, abs_tol=1e-12)
                        or not math.isclose(float(r_ahi), float(ab[1]), rel_tol=1e-12, abs_tol=1e-12)
                    ):
                        raise FineCheckEvidenceError(
                            f'{label}: {src_label} {chk_key!r} allowed_bounds disagree with claims.ranges'
                        )
            sinfo = lr_sides_map.get(oc_side) if isinstance(lr_sides_map, Mapping) else None
            if isinstance(sinfo, Mapping):
                if sinfo.get('re_lower') is not None:
                    rl = sinfo['re_lower']
                    if isinstance(rl, bool) or not isinstance(rl, (int, float)) or not math.isclose(float(rl), b_lo, rel_tol=1e-12, abs_tol=1e-12):
                        raise FineCheckEvidenceError(
                            f'{label}: acceptance.low_re_corners.sides[{oc_side!r}].re_lower ({rl!r}) disagrees with original bound ({b_lo})'
                        )
                if sinfo.get('re_min') is not None and oc_src[0] == 'nu_raw':
                    rmin_s = sinfo['re_min']
                    if isinstance(rmin_s, bool) or not isinstance(rmin_s, (int, float)) or not math.isclose(float(rmin_s), oc_min, rel_tol=1e-9, abs_tol=1e-9):
                        raise FineCheckEvidenceError(
                            f'{label}: acceptance.low_re_corners.sides[{oc_side!r}].re_min ({rmin_s!r}) disagrees with {src_label} minimum ({oc_min})'
                        )
                if sinfo.get('re_max') is not None and (oc_src[0] == 'nu_raw' or float(sinfo['re_max']) >= 1.0):
                    if not math.isclose(float(sinfo['re_max']), oc_max, rel_tol=1e-9, abs_tol=1e-9):
                        raise FineCheckEvidenceError(
                            f'{label}: acceptance.low_re_corners.sides[{oc_side!r}].re_max ({sinfo["re_max"]}) '
                            f'disagrees with {src_label} maximum ({oc_max})'
                        )
                    if float(sinfo['re_max']) > b_hi:
                        raise FineCheckEvidenceError(
                            f'{label}: acceptance.low_re_corners.sides[{oc_side!r}].re_max ({sinfo["re_max"]}) '
                            f'exceeds original upper Re limit ({b_hi})'
                        )

            return chk_key, oc_min, oc_max, (b_lo, b_hi), ab

        df_acc = acceptance.get('df_speed_admission')
        df_speed_admitted = isinstance(df_acc, Mapping) and df_acc.get('passed') is True
        if df_speed_admitted and not bool(policy['allow_df_speed_admission']):
            raise FineCheckEvidenceError(
                f'{label}: acceptance.df_speed_admission admitted while study policy allow_df_speed_admission=False'
            )

        def _check_extrema_pair(entry: Mapping[str, Any], field_name: str, src_label: str) -> float:
            raw = entry.get(field_name)
            if (
                not isinstance(raw, (list, tuple))
                or not raw
                or isinstance(raw[0], bool)
                or not isinstance(raw[0], (int, float))
                or not math.isfinite(float(raw[0]))
            ):
                raise FineCheckEvidenceError(f'{label}: {src_label} has invalid {field_name}={raw!r}')
            return float(raw[0])

        df_admitted_by_key: dict[tuple[str, str, tuple[str, ...], str, str | None], Mapping[str, Any]] = {}
        if df_speed_admitted:
            for sc in df_acc.get('admitted_checks') or ():
                if not isinstance(sc, Mapping):
                    raise FineCheckEvidenceError(f'{label}: acceptance.df_speed_admission.admitted_checks entries must be mappings')
                sc_key = _nu_check_key(sc)
                if (
                    sc_key is None
                    or sc_key[0] != 'inlet'
                    or sc_key[1] not in ('A', 'B')
                    or len(sc_key[2]) != 3
                    or sc_key[2][0] != 'df-experimental'
                    or sc_key[3] != 'inlet u'
                ):
                    raise FineCheckEvidenceError(
                        f'{label}: acceptance.df_speed_admission.admitted_checks has invalid entry {sc_key!r}'
                    )
                if sc_key in df_admitted_by_key:
                    raise FineCheckEvidenceError(
                        f'{label}: duplicate df_speed_admission.admitted_checks key {sc_key!r}'
                    )
                df_admitted_by_key[sc_key] = sc

        oc_by_key: dict[
            tuple[str, str, tuple[str, ...], str, str | None],
            tuple[Mapping[str, Any], float, float, tuple[float, float], Any],
        ] = {}
        admitted_low_re_sides: set[str] = set()
        if isinstance(low_re_acc, Mapping):
            lr_sides = low_re_acc.get('sides')
            if low_re_admitted and not bool(policy['allow_low_re_corners']):
                raise FineCheckEvidenceError(
                    f'{label}: acceptance.low_re_corners admitted while study policy allow_low_re_corners=False'
                )
            if isinstance(lr_sides, Mapping):
                for side in ('A', 'B'):
                    side_info = lr_sides.get(side)
                    if not isinstance(side_info, Mapping):
                        continue
                    if side_info.get('heat_share') is not None:
                        hs = side_info['heat_share']
                        if isinstance(hs, bool) or not isinstance(hs, (int, float)) or not math.isfinite(hs) or float(hs) < 0.0:
                            raise FineCheckEvidenceError(f'{label}: invalid acceptance.low_re_corners.sides[{side!r}].heat_share')
                        if float(hs) > 0.0:
                            has_positive_low_re = True
                    if side_info.get('re_max') is not None:
                        rmax = side_info['re_max']
                        if isinstance(rmax, bool) or not isinstance(rmax, (int, float)) or not math.isfinite(rmax):
                            raise FineCheckEvidenceError(f'{label}: invalid acceptance.low_re_corners.sides[{side!r}].re_max')
            if low_re_admitted:
                lr_outside = low_re_acc.get('outside_checks')
                if not isinstance(lr_outside, (list, tuple)) or not lr_outside:
                    raise FineCheckEvidenceError(
                        f'{label}: admitted acceptance.low_re_corners requires non-empty outside_checks'
                    )
                for oc in lr_outside:
                    oc_key, oc_min, oc_max, oc_bnds, oc_ab = _verify_admitted_nu_low_re_check(
                        oc, 'outside_checks', lr_sides,
                    )
                    if oc_key in oc_by_key:
                        raise FineCheckEvidenceError(
                            f'{label}: duplicate acceptance.low_re_corners.outside_checks key {oc_key!r}'
                        )
                    oc_by_key[oc_key] = (oc, oc_min, oc_max, oc_bnds, oc_ab)
                    admitted_low_re_sides.add(oc_key[1])
            if low_re_admitted and isinstance(lr_sides, Mapping):
                for side in ('A', 'B'):
                    side_info = lr_sides.get(side)
                    if not isinstance(side_info, Mapping) or side_info.get('re_max') is None:
                        continue
                    rmax = side_info['re_max']
                    # Bind original upper-bound enforcement to sides that actually hold an admitted low-Re check.
                    # An unadmitted opposite side may legally record within_margin high-Re (rejected by verification_policy).
                    if side in admitted_low_re_sides:
                        side_fluid = side_info.get('fluid') or params_meta.get('fluid_type_' + side)
                        if side_fluid in re_bounds_by_fluid and float(rmax) > re_bounds_by_fluid[str(side_fluid)][1]:
                            raise FineCheckEvidenceError(
                                f'{label}: acceptance.low_re_corners.sides[{side!r}].re_max ({rmax}) '
                                f'exceeds original upper Re limit ({re_bounds_by_fluid[str(side_fluid)][1]})'
                            )
                    for rng in nu_ranges_by_side[side]:
                        r_src = rng.get('source') or ()
                        if rng.get('group') == 'final' and r_src and (str(r_src[0]) == 'nu_raw' or float(rmax) >= 1.0):
                            r_omax = rng.get('observed_max')
                            if r_omax is not None and not math.isclose(float(rmax), float(r_omax), rel_tol=1e-9, abs_tol=1e-9):
                                raise FineCheckEvidenceError(
                                    f'{label}: acceptance.low_re_corners.sides[{side!r}].re_max ({rmax}) '
                                    f'disagrees with claims.ranges observed_max ({r_omax})'
                                )
                        amax = rng.get('allowed_max')
                        if side in admitted_low_re_sides and amax is not None and float(rmax) > float(amax):
                            raise FineCheckEvidenceError(
                                f'{label}: acceptance.low_re_corners.sides[{side!r}].re_max ({rmax}) exceeds Nu allowed_max ({amax})'
                            )

        # Bidirectional linkage between acceptance.extrapolation_checks and admitted exceptions (low_re_corners / df_speed).
        if acceptance.get('passed') is True and not bool(policy.get('allow_nu_re_extrapolation', False)):
            if low_re_admitted and acceptance.get('nu_re_extrapolated') is not True:
                raise FineCheckEvidenceError(
                    f'{label}: admitted acceptance.low_re_corners requires acceptance.nu_re_extrapolated=True'
                )
            ec_nu_by_key: dict[
                tuple[str, str, tuple[str, ...], str, str | None],
                tuple[Mapping[str, Any], float, float, tuple[float, float], Any],
            ] = {}
            ec_speed_keys: set[tuple[str, str, tuple[str, ...], str, str | None]] = set()
            lr_sides_for_ec = low_re_acc.get('sides') if isinstance(low_re_acc, Mapping) else None
            for ec in acceptance.get('extrapolation_checks') or ():
                if not isinstance(ec, Mapping):
                    raise FineCheckEvidenceError(f'{label}: acceptance.extrapolation_checks entries must be mappings')
                ec_key = _nu_check_key(ec)
                if ec_key is None:
                    raise FineCheckEvidenceError(f'{label}: acceptance.extrapolation_checks entry has invalid identity')
                if df_speed_admitted and ec_key in df_admitted_by_key:
                    sc = df_admitted_by_key[ec_key]
                    if ec.get('status') != sc.get('status'):
                        raise FineCheckEvidenceError(
                            f'{label}: acceptance.extrapolation_checks {ec_key!r} status disagrees with df_speed_admission'
                        )
                    ec_smin = _check_extrema_pair(ec, 'minimum', 'extrapolation_checks')
                    ec_smax = _check_extrema_pair(ec, 'maximum', 'extrapolation_checks')
                    sc_smin = _check_extrema_pair(sc, 'minimum', 'df_speed_admission.admitted_checks')
                    sc_smax = _check_extrema_pair(sc, 'maximum', 'df_speed_admission.admitted_checks')
                    if not (
                        math.isclose(ec_smin, sc_smin, rel_tol=1e-12, abs_tol=1e-12)
                        and math.isclose(ec_smax, sc_smax, rel_tol=1e-12, abs_tol=1e-12)
                    ):
                        raise FineCheckEvidenceError(
                            f'{label}: acceptance.extrapolation_checks {ec_key!r} extrema disagree with df_speed_admission'
                        )
                    ec_speed_keys.add(ec_key)
                elif low_re_admitted:
                    ver_key, ec_min, ec_max, ec_bnds, ec_ab = _verify_admitted_nu_low_re_check(
                        ec, 'extrapolation_checks', lr_sides_for_ec,
                    )
                    if ver_key in ec_nu_by_key:
                        raise FineCheckEvidenceError(
                            f'{label}: duplicate acceptance.extrapolation_checks key {ver_key!r}'
                        )
                    ec_nu_by_key[ver_key] = (ec, ec_min, ec_max, ec_bnds, ec_ab)
                else:
                    raise FineCheckEvidenceError(
                        f'{label}: unexpected acceptance.extrapolation_checks entry {ec_key!r} without matching admitted exception'
                    )
            if low_re_admitted:
                if set(ec_nu_by_key.keys()) != set(oc_by_key.keys()):
                    raise FineCheckEvidenceError(
                        f'{label}: acceptance.extrapolation_checks Nu Re keys {sorted(ec_nu_by_key.keys())!r} '
                        f'disagree with acceptance.low_re_corners.outside_checks {sorted(oc_by_key.keys())!r}'
                    )
                for chk_key, (oc, oc_min, oc_max, oc_bnds, oc_ab) in oc_by_key.items():
                    ec, ec_min, ec_max, ec_bnds, ec_ab = ec_nu_by_key[chk_key]
                    if ec.get('status') != oc.get('status'):
                        raise FineCheckEvidenceError(
                            f'{label}: acceptance.extrapolation_checks {chk_key!r} status disagrees with outside_checks'
                        )
                    if not (
                        math.isclose(ec_min, oc_min, rel_tol=1e-12, abs_tol=1e-12)
                        and math.isclose(ec_max, oc_max, rel_tol=1e-12, abs_tol=1e-12)
                        and math.isclose(ec_bnds[0], oc_bnds[0], rel_tol=1e-12, abs_tol=1e-12)
                        and math.isclose(ec_bnds[1], oc_bnds[1], rel_tol=1e-12, abs_tol=1e-12)
                    ):
                        raise FineCheckEvidenceError(
                            f'{label}: acceptance.extrapolation_checks {chk_key!r} bounds/extrema disagree with outside_checks'
                        )
                    if (ec_ab is None) != (oc_ab is None) or (
                        ec_ab is not None
                        and oc_ab is not None
                        and not (
                            math.isclose(float(ec_ab[0]), float(oc_ab[0]), rel_tol=1e-12, abs_tol=1e-12)
                            and math.isclose(float(ec_ab[1]), float(oc_ab[1]), rel_tol=1e-12, abs_tol=1e-12)
                        )
                    ):
                        raise FineCheckEvidenceError(
                            f'{label}: acceptance.extrapolation_checks {chk_key!r} allowed_bounds disagree with outside_checks'
                        )
            if df_speed_admitted and df_admitted_by_key and ec_speed_keys != set(df_admitted_by_key.keys()):
                raise FineCheckEvidenceError(
                    f'{label}: acceptance.extrapolation_checks df_speed keys {sorted(ec_speed_keys)!r} '
                    f'disagree with df_speed_admission.admitted_checks {sorted(df_admitted_by_key.keys())!r}'
                )

        # Policy vs admitted exceptions and forbidden Nu high-Re extrapolation.
        if has_nu_high_re_claim and (
            recomputed.get('formal_eligible')
            or (not bool(policy.get('allow_nu_re_extrapolation', False)) and recomputed.get('exploration_eligible'))
        ):
            raise FineCheckEvidenceError(
                f'{label}: high-Re Nu extrapolation contradicts formal/exploration eligibility under study policy'
            )
        if acceptance.get('nu_re_extrapolated') is True:
            if recomputed.get('formal_eligible'):
                raise FineCheckEvidenceError(
                    f'{label}: acceptance.nu_re_extrapolated=True contradicts formal_eligible'
                )
            if recomputed.get('exploration_eligible') and not (low_re_admitted and bool(policy['allow_low_re_corners'])):
                raise FineCheckEvidenceError(
                    f'{label}: acceptance.nu_re_extrapolated=True cannot be exploration_eligible without admitted low_re_corners'
                )
        if isinstance(low_re_acc, Mapping) and low_re_acc.get('passed') is True and not bool(policy['allow_low_re_corners']):
            raise FineCheckEvidenceError(
                f'{label}: acceptance.low_re_corners admitted while study policy allow_low_re_corners=False'
            )
        ct_acc = acceptance.get('calibration_transfer')
        if isinstance(ct_acc, Mapping) and ct_acc.get('passed') is True and not bool(policy['allow_calibration_transfer']):
            raise FineCheckEvidenceError(
                f'{label}: acceptance.calibration_transfer admitted while study policy allow_calibration_transfer=False'
            )
        df_acc = acceptance.get('df_speed_admission')
        if isinstance(df_acc, Mapping) and df_acc.get('passed') is True and not bool(policy['allow_df_speed_admission']):
            raise FineCheckEvidenceError(
                f'{label}: acceptance.df_speed_admission admitted while study policy allow_df_speed_admission=False'
            )
        if recomputed.get('transfer_flags') and not bool(policy['allow_calibration_transfer']) and (
            recomputed.get('formal_eligible') or recomputed.get('exploration_eligible')
        ):
            raise FineCheckEvidenceError(
                f'{label}: transfer flags {recomputed["transfer_flags"]!r} cannot be eligible when allow_calibration_transfer=False'
            )

        if recomputed.get('formal_eligible'):
            if has_positive_low_re:
                raise FineCheckEvidenceError(
                    f'{label}: positive low-Re heat share cannot be formal_eligible'
                )
            if isinstance(low_re_acc, Mapping) and (
                low_re_acc.get('passed') is True or bool(low_re_acc.get('outside_checks'))
            ):
                raise FineCheckEvidenceError(
                    f'{label}: acceptance.low_re_corners contradicts formal_eligible'
                )
            if acceptance.get('strict_passed') is False:
                raise FineCheckEvidenceError(
                    f'{label}: acceptance.strict_passed=False contradicts formal_eligible'
                )
            if claims.get('extrapolated') is True:
                raise FineCheckEvidenceError(
                    f'{label}: claims.extrapolated=True contradicts formal_eligible'
                )
            for exc_key in ('calibration_transfer', 'df_speed_admission'):
                exc_block = acceptance.get(exc_key)
                if isinstance(exc_block, Mapping) and exc_block.get('passed') is True:
                    raise FineCheckEvidenceError(
                        f'{label}: acceptance.{exc_key} contradicts formal_eligible'
                    )
        if status == 'failed' and (recomputed.get('formal_eligible') or recomputed.get('exploration_eligible')):
            raise FineCheckEvidenceError(
                f'{label}: failed condition contradicts eligible qualification/acceptance evidence'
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

    if status == 'failed':
        # Reuse the reopen claim_fields check on failed rows too; genuine physical failures with
        # qualification=None and acceptance=None pass without demanding postprocess evidence.
        if qualification is not None and (not isinstance(qualification, Mapping) or not qualification):
            raise FineCheckEvidenceError(f'{label}: failed condition qualification must be None or a non-empty mapping')
        if acceptance is not None and (not isinstance(acceptance, Mapping) or not acceptance):
            raise FineCheckEvidenceError(f'{label}: failed condition acceptance must be None or a non-empty mapping')
        if claims is not None and not isinstance(claims, Mapping):
            raise FineCheckEvidenceError(f'{label}: failed condition claims must be None or a mapping')
        try:
            claim_fields('bo_condition', qualification, study_acceptance=acceptance)
        except (TypeError, ValueError) as exc:
            raise FineCheckEvidenceError(f'{label}: invalid qualification or acceptance record: {exc}') from exc
        if isinstance(saved_elig, Mapping) and any(
            bool(saved_elig.get(flag))
            for flag in ('formal_eligible', 'exploration_eligible', 'design_eligible', 'research_admitted')
        ):
            raise FineCheckEvidenceError(
                f'{label}: failed condition without raw qualification evidence cannot claim eligibility'
            )
        drag_sources = (
            deepcopy(dict(cond_row['drag_sources']))
            if isinstance(cond_row.get('drag_sources'), Mapping)
            else {}
        )
        return {
            'design_eligible': False,
            'strict_optimization_passed': False,
            'research_admitted': False,
            'formal_eligible': False,
            'exploration_eligible': False,
            'exceptions_used': [],
            'transfer_flags': [],
            'extrapolation_flags': [],
            'unapproved_rejects': [f'physical_failure:{cond_row.get("failure_kind", "other")}'],
            'low_re_heat_share': {'A': None, 'B': None},
            'drag_sources': drag_sources,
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
    """Load and verify a saved CaseData against expected config, boundaries, and both side mass flows.

    Mirrors the saved-condition check in multi_condition._check_saved_condition (lines 747-767)
    for publish, reopen, export, and load_design: exact config/boundary comparison and
    rtol=1e-12, atol=0 physical mass-flow recomputation from prepared inlet capacity.
    """
    try:
        manifest = _read_case_manifest(case_path)
    except Exception as exc:
        raise FineCheckEvidenceError(f'{label}: invalid case.yaml manifest: {exc}') from exc
    if expected_case_id and manifest['case_id'] != expected_case_id:
        raise FineCheckEvidenceError(f'{label}: case.yaml case_id disagrees with batch.json')
    payload = case_path.parent / manifest['hdf5']
    if not payload.is_file():
        raise FineCheckEvidenceError(f'{label}: missing case HDF5 payload: {manifest["hdf5"]}')
    try:
        header = load_case_header(case_path, payload)
        case = load_case(case_path)
    except Exception as exc:
        raise FineCheckEvidenceError(f'{label}: corrupt saved case {case_path.name}: {exc}') from exc
    if header.dimension != 3 or case.grid.get('dimension') != 3:
        raise FineCheckEvidenceError(f'{label}: saved case dimension must be 3, got {header.dimension!r}')
    if expected_case_id and (header.case_id != expected_case_id or case.case_id != expected_case_id):
        raise FineCheckEvidenceError(f'{label}: saved case_id disagrees with batch.json')

    resolved = mutable_data(case.config_snapshot)
    if not isinstance(resolved, dict) or not isinstance(resolved.get('flags'), dict):
        raise FineCheckEvidenceError(f'{label}: saved case config_snapshot is missing flags')
    retired = resolved['flags'].pop('wall_refine_3d', False)
    expected_dict = expected_cfg.to_dict()
    expected_retired = expected_dict['flags'].get('wall_refine_3d', False)
    if type(retired) is not bool or retired is not expected_retired:
        raise FineCheckEvidenceError(f'{label}: saved case grid setting differs from expected input')
    try:
        loaded_cfg = ComputeConfig.from_dict(resolved, prepared_grid=True).validate()
    except Exception as exc:
        raise FineCheckEvidenceError(f'{label}: saved case config_snapshot is invalid: {exc}') from exc

    requested = deepcopy(expected_dict)
    for side, target in (('A', float(flow_a)), ('B', float(flow_b))):
        fluid = 'fluid_' + side
        if not isinstance(resolved.get(fluid), dict):
            raise FineCheckEvidenceError(f'{label}: saved case missing {fluid}')
        u_snap = resolved[fluid].get('u_mps')
        if isinstance(u_snap, bool) or not isinstance(u_snap, (int, float)) or not math.isfinite(u_snap):
            raise FineCheckEvidenceError(f'{label}: saved case {fluid}.u_mps is invalid')
        requested[fluid]['u_mps'] = u_snap
        requested[fluid]['mass_flow_kg_s'] = None
        if f'u_{side}' not in case.parameters or 'prepared' not in case.parameters:
            raise FineCheckEvidenceError(
                f'{label}: saved case is missing prepared inlet flow parameters for side {side}'
            )
        u_param = float(case.parameters[f'u_{side}'])
        if not math.isclose(u_param, float(u_snap), rel_tol=1e-12, abs_tol=0.0):
            raise FineCheckEvidenceError(
                f'{label}: saved case parameters.u_{side} ({u_param}) disagrees with config_snapshot ({u_snap})'
            )
        cap = total_inlet_mass_capacity(case.design_fields, case.parameters, case.grid, side)
        actual = u_param * cap
        if not np.isclose(actual, target, rtol=1e-12, atol=0.0):
            raise FineCheckEvidenceError(
                f'{label}: saved case mass flow {side} ({actual}) disagrees with target ({target}, rtol=1e-12, atol=0)'
            )
        if not np.isclose(getattr(loaded_cfg, fluid).u_mps * cap, target, rtol=1e-12, atol=0.0):
            raise FineCheckEvidenceError(
                f'{label}: saved case config_snapshot velocity does not preserve side {side} mass flow'
            )
    if requested != resolved:
        raise FineCheckEvidenceError(
            f'{label}: saved case configuration or boundaries disagree with expected design and grid'
        )
    return case, resolved


def _read_condition_grid_from_batch(
    batch_dir: Path,
    cond_row: Mapping[str, Any],
    batch_inputs_by_cid: Mapping[str, Mapping[str, Any]],
    label: str,
    *,
    expected_cond_input: ConditionInput | None = None,
) -> tuple[dict[str, int], tuple[int, ...] | None, dict[str, Any], Any]:
    """Read and cross-check real saved CaseData (config, grid, boundaries, mass flows) and input files."""
    cid = str(cond_row['condition_id'])
    if cid not in batch_inputs_by_cid:
        raise FineCheckEvidenceError(f'{label}: missing condition {cid!r} in batch-input.json')
    saved_in_row = batch_inputs_by_cid[cid]
    if expected_cond_input is not None:
        _, exp_cfg, exp_a, exp_b = expected_cond_input
    else:
        exp_cfg = saved_condition_config(saved_in_row, prepared_grid=True)
        exp_a = float(saved_in_row['mass_flow_A_kg_s'])
        exp_b = float(saved_in_row['mass_flow_B_kg_s'])
    saved_in_cfg = exp_cfg.to_dict()
    solver_in = saved_in_cfg['solver']
    grid_in = {'Nx': int(solver_in['Nx']), 'Ny': int(solver_in['Ny']), 'Nz': int(solver_in['Nz'])}
    fixed_in_raw = saved_in_cfg['flags'].get('fixed_port_x_cells')
    fixed_in = tuple(int(v) for v in fixed_in_raw) if fixed_in_raw is not None else None

    is_completed = str(cond_row.get('status', '')) == 'completed'
    case_file = cond_row.get('case_file')
    if is_completed and (not isinstance(case_file, str) or not case_file):
        raise FineCheckEvidenceError(f'{label}: completed condition is missing case_file')
    if isinstance(case_file, str) and case_file:
        rel = Path(case_file)
        if rel.is_absolute() or '..' in rel.parts:
            raise FineCheckEvidenceError(f'{label}: unsafe case_file path {case_file!r}')
        cf_path = batch_dir / rel
        if is_completed and not cf_path.is_file():
            raise FineCheckEvidenceError(f'{label}: missing case_file on disk: {case_file}')
        if cf_path.is_file():
            case, resolved_cfg = verify_saved_condition_case(
                cf_path,
                exp_cfg,
                exp_a,
                exp_b,
                cond_row.get('case_id'),
                label=label,
            )
            for axis_key, cell_key in (('Nx', 'dx'), ('Ny', 'dy'), ('Nz', 'dz')):
                arr = case.grid.get(cell_key)
                if arr is None or len(arr) != grid_in[axis_key]:
                    raise FineCheckEvidenceError(
                        f'{label}: saved case grid.{cell_key} length disagrees with {axis_key}={grid_in[axis_key]}'
                    )
            return grid_in, fixed_in, resolved_cfg, case
    return grid_in, fixed_in, saved_in_cfg, None


def _extract_metrics_and_specs(
    batch_dir: Path,
    cond_row: Mapping[str, Any],
    label: str,
    *,
    require_conservation: bool = True,
    saved_case: Any = None,
    expected_grid_dict: Mapping[str, int] | None = None,
) -> tuple[dict[str, float], dict[str, tuple[str, str]], Any]:
    """Load saved PerformanceResult and verify result header, grid, identity, run status, metric specs, and conservation."""
    metrics_rel = cond_row.get('metrics_file')
    if not isinstance(metrics_rel, str) or not metrics_rel:
        raise FineCheckEvidenceError(f'{label}: missing metrics_file path')
    rel = Path(metrics_rel)
    if rel.is_absolute() or '..' in rel.parts:
        raise FineCheckEvidenceError(f'{label}: unsafe metrics_file path {metrics_rel!r}')
    metrics_path = batch_dir / rel
    if not metrics_path.is_file():
        raise FineCheckEvidenceError(f'{label}: missing metrics file {metrics_rel}')

    qual = cond_row.get('qualification')
    result_header = None
    result_rel = cond_row.get('result_file')
    if isinstance(result_rel, str) and result_rel:
        res_path = Path(result_rel)
        if res_path.is_absolute() or '..' in res_path.parts:
            raise FineCheckEvidenceError(f'{label}: unsafe result_file path {result_rel!r}')
        full_res_path = batch_dir / res_path
        if not full_res_path.is_file():
            raise FineCheckEvidenceError(f'{label}: missing result_file on disk: {result_rel}')
        try:
            result_header = load_result_header(full_res_path)
        except Exception as exc:
            raise FineCheckEvidenceError(f'{label}: corrupt result_file {result_rel}: {exc}') from exc
        rgrid = result_header.grid
        if rgrid.get('dimension') != 3 or tuple(rgrid.get('axis_order') or ()) != ('x', 'y', 'z'):
            raise FineCheckEvidenceError(
                f'{label}: result_file {result_rel} grid must be 3D (x,y,z), '
                f'got dim={rgrid.get("dimension")!r} axes={rgrid.get("axis_order")!r}'
            )
        if not isinstance(result_header.case_id, str) or not result_header.case_id:
            raise FineCheckEvidenceError(f'{label}: result_file {result_rel} is missing case_id')
        if not isinstance(result_header.result_id, str) or not result_header.result_id:
            raise FineCheckEvidenceError(f'{label}: result_file {result_rel} is missing result_id')
        if expected_grid_dict is not None:
            for axis_key, cell_key in (('Nx', 'dx'), ('Ny', 'dy'), ('Nz', 'dz')):
                arr = rgrid.get(cell_key)
                if arr is None or len(arr) != int(expected_grid_dict[axis_key]):
                    raise FineCheckEvidenceError(
                        f'{label}: result_file {result_rel} grid.{cell_key} length ({None if arr is None else len(arr)}) '
                        f'disagrees with expected {axis_key}={expected_grid_dict[axis_key]}'
                    )
        if saved_case is not None:
            if result_header.case_id != saved_case.case_id:
                raise FineCheckEvidenceError(
                    f'{label}: result_file case_id ({result_header.case_id!r}) disagrees with saved CaseData ({saved_case.case_id!r})'
                )
            for gkey in ('dx', 'dy', 'dz', 'x_edges', 'y_edges', 'z_edges'):
                r_arr = rgrid.get(gkey)
                c_arr = saved_case.grid.get(gkey)
                if r_arr is None or c_arr is None:
                    raise FineCheckEvidenceError(f'{label}: result_file {result_rel} or CaseData missing grid.{gkey}')
                r_np = np.asarray(r_arr, dtype=np.float64)
                c_np = np.asarray(c_arr, dtype=np.float64)
                if r_np.shape != c_np.shape or not np.array_equal(r_np, c_np):
                    raise FineCheckEvidenceError(
                        f'{label}: result_file {result_rel} grid.{gkey} disagrees with saved CaseData grid'
                    )
        if cond_row.get('case_id') and result_header.case_id != cond_row.get('case_id'):
            raise FineCheckEvidenceError(
                f'{label}: result_file case_id ({result_header.case_id!r}) disagrees with batch.json ({cond_row.get("case_id")!r})'
            )
        if cond_row.get('result_id') and str(result_header.result_id) != str(cond_row['result_id']):
            raise FineCheckEvidenceError(
                f'{label}: result_file result_id ({result_header.result_id!r}) disagrees with batch.json ({cond_row["result_id"]!r})'
            )
        rstatus = result_header.run_status
        if not isinstance(rstatus, Mapping):
            raise FineCheckEvidenceError(f'{label}: result_file {result_rel} run_status must be a mapping')
        r_exec = rstatus.get('execution')
        r_conv = rstatus.get('converged')
        if r_exec not in ('completed', 'rejected') or type(r_conv) is not bool:
            raise FineCheckEvidenceError(
                f'{label}: result_file {result_rel} has invalid run_status execution={r_exec!r} converged={r_conv!r}'
            )
        exec_ok = r_exec == 'completed'
        conv_ok = r_conv is True
        if str(cond_row.get('status', '')) == 'completed' and (not exec_ok or not conv_ok):
            raise FineCheckEvidenceError(
                f'{label}: result_file {result_rel} run_status (execution={r_exec!r}, converged={r_conv!r}) '
                f'contradicts completed condition status'
            )
        if isinstance(qual, Mapping):
            q_exec = qual.get('execution')
            if isinstance(q_exec, Mapping) and q_exec.get('passed') is not exec_ok:
                raise FineCheckEvidenceError(
                    f'{label}: result_file {result_rel} execution={r_exec!r} contradicts qualification.execution.passed={q_exec.get("passed")!r}'
                )
            q_conv = qual.get('convergence')
            if isinstance(q_conv, Mapping) and q_conv.get('passed') is not conv_ok:
                raise FineCheckEvidenceError(
                    f'{label}: result_file {result_rel} converged={r_conv!r} contradicts qualification.convergence.passed={q_conv.get("passed")!r}'
                )
    elif result_rel is not None and result_rel != '':
        raise FineCheckEvidenceError(f'{label}: invalid result_file value {result_rel!r}')

    try:
        perf = load_metrics(metrics_path)
    except Exception as exc:
        raise FineCheckEvidenceError(f'{label}: corrupt metrics file {metrics_rel}: {exc}') from exc

    if result_header is not None:
        if not perf.source_result_id or str(perf.source_result_id) != str(result_header.result_id):
            raise FineCheckEvidenceError(
                f'{label}: metrics source_result_id ({perf.source_result_id!r}) disagrees with result_file header ({result_header.result_id!r})'
            )

    if isinstance(qual, Mapping):
        src_res = qual.get('source_result_id')
        if src_res and (not perf.source_result_id or str(src_res) != str(perf.source_result_id)):
            raise FineCheckEvidenceError(
                f'{label}: metrics source_result_id disagrees with batch.json qualification'
            )
        if result_header is not None and (not src_res or str(src_res) != str(result_header.result_id)):
            raise FineCheckEvidenceError(
                f'{label}: qualification source_result_id ({src_res!r}) disagrees with result_file header ({result_header.result_id!r})'
            )
        if not isinstance(perf.qualification, Mapping):
            raise FineCheckEvidenceError(f'{label}: metrics.json is missing qualification mapping')
        if mutable_data(perf.qualification) != mutable_data(qual):
            raise FineCheckEvidenceError(f'{label}: metrics.json qualification disagrees with batch.json')
    if cond_row.get('result_id') and perf.source_result_id and str(cond_row['result_id']) != str(perf.source_result_id):
        raise FineCheckEvidenceError(f'{label}: metrics source_result_id disagrees with batch.json result_id')

    expected_bo_specs = bo_expected_metric_specs()
    metrics_map: dict[str, float] = {}
    specs_map: dict[str, tuple[str, str]] = {}
    for bo_key in BO_FINE_METRICS:
        native_name, expected_unit = BO_FINE_METRIC_NATIVE_SPECS[bo_key]
        rec = perf.metrics.get(native_name)
        if rec is None or rec.status != 'available' or rec.value is None or not math.isfinite(rec.value):
            raise FineCheckEvidenceError(f'{label}: unavailable or nonfinite native metric {native_name}')
        spec_pair = (str(rec.spec.unit), str(rec.spec.definition_version))
        exp_pair = expected_bo_specs[bo_key]
        if spec_pair[0] != expected_unit or spec_pair != exp_pair:
            raise FineCheckEvidenceError(
                f'{label}: native metric {native_name} spec {spec_pair!r} differs from expected {exp_pair!r}'
            )
        val = -float(rec.value) if bo_key == 'Q_cold_uptake_W' else float(rec.value)
        metrics_map[bo_key] = val
        specs_map[bo_key] = spec_pair

    if require_conservation:
        imb_rec = perf.metrics.get('energy_imbalance_rel')
        if (
            imb_rec is None
            or imb_rec.status != 'available'
            or imb_rec.value is None
            or not math.isfinite(imb_rec.value)
            or float(imb_rec.value) < 0.0
        ):
            raise FineCheckEvidenceError(f'{label}: unavailable or invalid energy_imbalance_rel metric')
        if str(imb_rec.spec.unit) != '1':
            raise FineCheckEvidenceError(
                f'{label}: energy_imbalance_rel unit {imb_rec.spec.unit!r} must be "1"'
            )
        qa_val = float(perf.metrics['Q_A'].value)
        qb_val = float(perf.metrics['Q_B'].value)
        expected_imb = abs(qa_val + qb_val) / max(abs(qa_val), abs(qb_val), 1e-30)
        imb_val = float(imb_rec.value)
        if not math.isclose(imb_val, expected_imb, rel_tol=1e-9, abs_tol=1e-12):
            raise FineCheckEvidenceError(
                f'{label}: energy_imbalance_rel ({imb_val:.6g}) disagrees with Q_A/Q_B duties ({expected_imb:.6g})'
            )
        if imb_val >= 0.01:
            raise FineCheckEvidenceError(
                f'{label}: energy_imbalance_rel ({imb_val:.6g}) exceeds 1% physical conservation gate'
            )
        q_rec = perf.metrics.get('Q')
        if q_rec is not None and q_rec.status == 'available' and q_rec.value is not None:
            if not math.isclose(float(q_rec.value), abs(qa_val), rel_tol=1e-9, abs_tol=1e-9):
                raise FineCheckEvidenceError(
                    f'{label}: Q ({q_rec.value}) disagrees with |Q_A| ({abs(qa_val)})'
                )
        if isinstance(qual, Mapping):
            phys_q = qual.get('physical')
            bal = phys_q.get('balance') if isinstance(phys_q, Mapping) else None
            energy = bal.get('energy') if isinstance(bal, Mapping) else None
            phases = energy.get('phases') if isinstance(energy, Mapping) else None
            if isinstance(phases, Mapping):
                pa = phases.get('A')
                pb = phases.get('B')
                if isinstance(pa, Mapping) and 'advective_out_sum' in pa and pa['advective_out_sum'] is not None:
                    qa_bal = -float(pa['advective_out_sum'])
                    if not math.isclose(qa_val, qa_bal, rel_tol=1e-9, abs_tol=1e-9):
                        raise FineCheckEvidenceError(
                            f'{label}: Q_A ({qa_val}) disagrees with physical balance energy ledger ({qa_bal})'
                        )
                if isinstance(pb, Mapping) and 'advective_out_sum' in pb and pb['advective_out_sum'] is not None:
                    qb_bal = -float(pb['advective_out_sum'])
                    if not math.isclose(qb_val, qb_bal, rel_tol=1e-9, abs_tol=1e-9):
                        raise FineCheckEvidenceError(
                            f'{label}: Q_B ({qb_val}) disagrees with physical balance energy ledger ({qb_bal})'
                        )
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
    require_completed_batch: bool = False,
    water_margin_mode: str = 'require',
) -> dict[str, Any]:
    """Load, verify, and summarize one coarse or fine condition batch for BO comparison."""
    if water_margin_mode not in ('require', 'forbid'):
        raise ValueError(f'unsupported water_margin_mode {water_margin_mode!r}')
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

    input_cids: list[str] = []
    inputs_by_cid: dict[str, Mapping[str, Any]] = {}
    for item in batch_inputs:
        if not isinstance(item, Mapping) or 'condition_id' not in item:
            raise FineCheckEvidenceError(f'{label}: batch-input.json contains invalid condition entry')
        cid_s = str(item['condition_id'])
        if cid_s in inputs_by_cid:
            raise FineCheckEvidenceError(f'{label}: batch-input.json contains duplicate condition {cid_s!r}')
        input_cids.append(cid_s)
        inputs_by_cid[cid_s] = item
    if input_cids != list(expected_cids):
        raise FineCheckEvidenceError(
            f'{label}: batch-input.json condition IDs {input_cids!r} differ from {list(expected_cids)!r}'
        )
    expected_by_cid: dict[str, ConditionInput] = {}
    if expected_inputs is not None:
        if len(expected_inputs) != len(expected_cids):
            raise FineCheckEvidenceError(f'{label}: expected condition input count mismatch')
        for item in expected_inputs:
            cid, exp_cfg, exp_a, exp_b = item
            expected_by_cid[str(cid)] = item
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
        saved_in_row = inputs_by_cid[cid]
        status = str(c_row.get('status', ''))
        for mf_key in ('mass_flow_A_kg_s', 'mass_flow_B_kg_s'):
            exp_mf = saved_in_row.get(mf_key)
            if isinstance(exp_mf, bool) or not isinstance(exp_mf, (int, float)) or not math.isfinite(exp_mf) or float(exp_mf) <= 0.0:
                raise FineCheckEvidenceError(f'{c_label}: invalid {mf_key} in batch-input.json')
            if mf_key not in c_row:
                if status == 'completed':
                    raise FineCheckEvidenceError(f'{c_label}: completed batch.json condition missing {mf_key}')
                continue
            row_mf = c_row[mf_key]
            if (
                isinstance(row_mf, bool)
                or not isinstance(row_mf, (int, float))
                or not math.isfinite(row_mf)
                or float(row_mf) != float(exp_mf)
            ):
                raise FineCheckEvidenceError(
                    f'{c_label}: batch.json {mf_key} ({row_mf!r}) disagrees with batch-input.json ({exp_mf!r})'
                )
        grid_dict, fixed_cells, cfg_snap, saved_case = _read_condition_grid_from_batch(
            batch_dir, c_row, inputs_by_cid, c_label,
            expected_cond_input=expected_by_cid.get(cid),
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
            metrics_map, specs_map, perf = _extract_metrics_and_specs(
                batch_dir,
                c_row,
                c_label,
                require_conservation=True,
                saved_case=saved_case,
                expected_grid_dict=grid_dict,
            )
            summaries_for_obj[cid] = {
                'performance': perf,
                'config_snapshot': cfg_snap,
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
                # Load and verify diagnostic metrics when the converged solver declares metrics_file;
                # never swallow corrupt or tampered metrics.json on qualification-failed rows.
                metrics_rel = c_row.get('metrics_file')
                if isinstance(metrics_rel, str) and metrics_rel:
                    d_metrics, d_specs, _ = _extract_metrics_and_specs(
                        batch_dir,
                        c_row,
                        c_label,
                        require_conservation=True,
                        saved_case=saved_case,
                        expected_grid_dict=grid_dict,
                    )
                    diagnostic_metric_rows.append({
                        **diag_row,
                        'status': 'completed',
                        'metrics': d_metrics,
                        'metric_specs': d_specs,
                    })
                elif metrics_rel is None or metrics_rel == '':
                    diagnostic_metric_rows.append(diag_row)
                else:
                    raise FineCheckEvidenceError(f'{c_label}: invalid metrics_file value {metrics_rel!r}')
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

    batch_status = batch_doc.get('status')
    if len(summaries_for_obj) == len(expected_cids):
        if require_completed_batch:
            if batch_status != 'completed':
                raise FineCheckEvidenceError(
                    f'{label}: fine/rounded batch must have status="completed", got {batch_status!r}'
                )
        elif batch_status not in ('completed', 'paused', 'cancelled'):
            raise FineCheckEvidenceError(
                f'{label}: all conditions completed but batch.json status is {batch_status!r}'
            )
    elif batch_status != 'failed':
        raise FineCheckEvidenceError(
            f'{label}: failed condition present but batch.json status is {batch_status!r}'
        )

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
    try:
        water_margins_by_cid = _extract_water_margins_from_batch_doc(
            batch_doc,
            expected_cids,
            require_present=(water_margin_mode == 'require'),
            forbid_present=(water_margin_mode == 'forbid'),
        )
    except ValueError as exc:
        raise FineCheckEvidenceError(f'{label}: {exc}') from exc
    return {
        'batch_doc': batch_doc,
        'policy_rows': policy_rows,
        'diagnostic_metric_rows': diagnostic_metric_rows,
        'stage_summary': stage_summary,
        'objectives': objectives,
        'constraint_checks': constraint_checks,
        'physical_failures': physical_failures,
        'qualification_flips': qualification_flips,
        'water_subcooling_margin': water_margins_by_cid,
    }


def _study_water_pairs(space: ParametricSpace) -> list[tuple[str, str]]:
    """Return ordered list of (condition_id, side) pairs using water."""
    pairs: list[tuple[str, str]] = []
    for cid, cfg, _, _ in space.conditions:
        if cfg.fluid_A.type == 'water':
            pairs.append((str(cid), 'A'))
        if cfg.fluid_B.type == 'water':
            pairs.append((str(cid), 'B'))
    return pairs


def _validate_water_margin_side_entry(entry: Any, label: str) -> None:
    """Validate one per-side water subcooling entry via the shared multi_condition helper."""
    validate_water_margin_side_entry(entry, label)


def _extract_water_margins_from_batch_doc(
    batch_doc: Mapping[str, Any],
    expected_cids: Sequence[str],
    *,
    stage: str | None = None,
    require_present: bool = False,
    forbid_present: bool = False,
) -> dict[str, dict[str, dict[str, Any] | None]]:
    """Extract and validate per-condition per-side water subcooling margin entries from a saved batch.json."""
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
    """Return finite float values for ``field`` across all water (condition, side) pairs, or None."""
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
    """Return the original upper water temperature bound (K) from model_parameters_v1.json."""
    return float(load_model_parameters()['water']['temperature_range_K'][1])


def _effective_water_tier_thresholds(
    fine_checks: Mapping[str, Any],
    water_pairs: Sequence[tuple[str, str]],
    *,
    source_indices: Sequence[int] | None = None,
) -> tuple[float, float, list[int]]:
    """Compute monotonic coarse-to-fine water tier thresholds from committed fine checks."""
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
    """Return (is_tier1, worst_predicted_headroom_K, min_subcool_K, max_tmax_K) for one stage."""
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
    """Build complete per-(condition, side, stage) water subcooling evidence."""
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
    """Validate frozen PR 4d layer1_prescreen_policy metadata."""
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
    """Reject runtime drift of effective preparation extrapolation policy against frozen input."""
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
    fine_dp_metric_tol: float = FINE_DP_METRIC_TOL,
) -> dict[str, Any]:
    """Compare verified coarse and fine evidence under BO mode and classify the single-point status."""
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
    """Return the canonical recommendation summary shared by publish, resume, audit, load, and export."""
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
    """Return (auto_attempted, auto_flips, allowed_total, max_checks) across the entire study.

    Each automatic deferral consumes one automatic attempt and adds zero flips and zero extra budget.
    """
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
    """Update record in place with recomputed coverage, track, four index sets, and row statuses."""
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


def _exact_values_equal(a: Any, b: Any) -> bool:
    """Compare nested JSON-like ranking values with strict types and exact float equality."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            return False
        return fa == fb
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_exact_values_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(_exact_values_equal(x, y) for x, y in zip(a, b))
    return a == b


def _values_close(a: Any, b: Any, *, rel_tol: float = 1e-12, abs_tol: float = 1e-15) -> bool:
    """Compare nested JSON-like values with exact structural checks and tight float tolerance."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            return False
        return math.isclose(fa, fb, rel_tol=rel_tol, abs_tol=abs_tol)
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_values_close(a[k], b[k], rel_tol=rel_tol, abs_tol=abs_tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(_values_close(x, y, rel_tol=rel_tol, abs_tol=abs_tol) for x, y in zip(a, b))
    return a == b


_FINE_CHECK_ENTRY_MIRROR_KEYS = (
    'design_index',
    'trigger',
    'directory',
    'record_file',
    'coarse_grid',
    'fine_grid',
    'fine_fixed_port_x_cells',
    'fine_metric_tol',
    'fine_dp_metric_tol',
    'rounding',
    'low_re_heat_share',
    'point_verification_status',
    'failure_kind',
    'flip_reasons',
    'comparison',
    'diagnostic_comparison',
    'raw_coarse_summary',
    'coarse_summary',
    'fine_summary',
    'fine_objectives',
    'fine_constraint_checks',
)

_DEFERRAL_ENTRY_MIRROR_KEYS = (
    'design_index',
    'trigger',
    'directory',
    'record_file',
    'reason',
    'tier_threshold_K',
    'water_prop_upper_K',
    'water_tmax_bias_K',
    'bias_source_indices',
    'raw_coarse_min_margin_lo_K',
    'rounded_coarse_min_margin_lo_K',
    'raw_coarse_max_tmax_K',
    'rounded_coarse_max_tmax_K',
    'coarse_grid',
    'rounding',
    'water_subcooling_margin',
    'raw_coarse_summary',
    'coarse_summary',
)


def _check_frozen_matches_record(frozen: Mapping[str, Any], record: Mapping[str, Any]) -> None:
    """Verify immutable study inputs in optimization-input.json match optimization.json."""
    _validate_saved_parametric_policy(record, 'optimization.json')
    for key in (
        'format',
        'method',
        'backend',
        'failure_model',
        'layer1_prescreen_policy',
        'seed',
        'dimension',
        'n_init',
        'n_iter',
        'q_batch',
        'objective_mode',
        'allow_low_re_corners',
        'max_low_re_heat_share',
        'allow_df_speed_admission',
        'allow_calibration_transfer',
        'allow_nu_re_extrapolation',
        'parametric_space',
        'parametric_requirements',
    ):
        if key in frozen and not _values_close(record.get(key), frozen[key]):
            raise FineCheckEvidenceError(f'optimization.json.{key} disagrees with frozen optimization-input.json')
    frz_req = frozen.get('parametric_requirements')
    if isinstance(frz_req, Mapping) and 'objective_mode' in frz_req:
        if record.get('objective_mode') != frz_req['objective_mode']:
            raise FineCheckEvidenceError(
                'optimization.json.objective_mode disagrees with frozen parametric_requirements.objective_mode'
            )
    if 'conditions' in frozen:
        rec_conds = deepcopy(record.get('conditions'))
        frz_conds = deepcopy(frozen['conditions'])
        if not isinstance(rec_conds, list) or len(rec_conds) != len(frz_conds):
            raise FineCheckEvidenceError('optimization.json.conditions disagrees with frozen optimization-input.json')
        for rows in (rec_conds, frz_conds):
            for c_row in rows:
                if isinstance(c_row, dict) and isinstance(c_row.get('config'), dict):
                    for side in 'AB':
                        fl = c_row['config'].get('fluid_' + side)
                        if isinstance(fl, dict):
                            fl.update(u_mps=None, mass_flow_kg_s=None)
        if not _values_close(rec_conds, frz_conds):
            raise FineCheckEvidenceError('optimization.json.conditions disagrees with frozen optimization-input.json')


def _summarize_drag_sources_from_policy_rows(policy_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-side drag sources across condition rows matching parametric_optimizer."""
    summary: dict[str, Any] = {}
    for side in ('A', 'B'):
        entries: list[dict[str, Any]] = []
        for row in policy_rows:
            elig = row.get('eligibility')
            ds = elig.get('drag_sources') if isinstance(elig, Mapping) else None
            if not isinstance(ds, Mapping):
                ds = row.get('drag_sources')
            if isinstance(ds, Mapping) and isinstance(ds.get(side), Mapping) and ds[side]:
                entries.append(dict(ds[side]))
        if not entries:
            continue
        merged = dict(entries[0])
        if len(entries) > 1:
            all_keys = set().union(*(e.keys() for e in entries))
            for k in list(all_keys):
                if any(k not in e or e[k] != merged.get(k) for e in entries[1:]):
                    merged.pop(k, None)
        summary[side] = merged
    return summary


def _consecutive_failure_streak(
    history: Sequence[Mapping[str, Any]],
    max_consecutive_failures: int = DEFAULT_CONSECUTIVE_FAILURE_STOP,
) -> tuple[int, int | None]:
    """Return trailing failure streak and first design index reaching max_consecutive_failures."""
    streak = 0
    first_k_stop_idx: int | None = None
    for idx, row in enumerate(history):
        if isinstance(row, Mapping) and row.get('status') == 'failed':
            streak += 1
            if streak >= max_consecutive_failures and first_k_stop_idx is None:
                first_k_stop_idx = idx
        else:
            streak = 0
    return streak, first_k_stop_idx


def _bo_has_two_distinct_usable_initial_designs(
    history: Sequence[Mapping[str, Any]],
    n_init: int,
    space_dim: int,
) -> bool:
    """Return True iff the initial prefix has at least two distinct completed designs."""
    initial_rows = [
        row for row in history[:n_init]
        if isinstance(row, Mapping) and row.get('status') == 'completed' and 'x_decision' in row
    ]
    if len(initial_rows) < 2:
        return False
    x_init = np.asarray([row['x_decision'] for row in initial_rows], dtype=np.float64).reshape(-1, space_dim)
    return int(np.unique(x_init, axis=0).shape[0]) >= 2


def validate_exhaustion_preconditions(
    record: Mapping[str, Any],
    *,
    method: str,
    n_init: int,
    n_iter: int,
    n_proposals: int,
    n_decisions: int,
    max_consecutive_failures: int,
    space_dim: int,
) -> list[str]:
    """Validate that a candidate_pool_exhausted study was eligible to enter that proposal."""
    errors: list[str] = []
    history = record.get('history')
    if not isinstance(history, list):
        return ['candidate_pool_exhausted study history must be a list']
    terminal_states = {'completed', 'failed'}
    expected_fail_iter = n_proposals + 1
    if any(not isinstance(r, Mapping) or r.get('status') not in terminal_states for r in history):
        errors.append('candidate_pool_exhausted study contains non-terminal history rows')
    if len(history) != n_decisions or n_proposals >= n_iter or len(history) < n_init:
        errors.append(
            f'candidate_pool_exhausted study history/proposals ({len(history)}/{n_proposals}) '
            f'disagree with legal exhaustion bounds'
        )
    if record.get('iteration') != expected_fail_iter:
        errors.append(
            f'candidate_pool_exhausted study iteration ({record.get("iteration")!r}) '
            f'must equal {expected_fail_iter}'
        )
    _, first_k_stop_idx = _consecutive_failure_streak(history, max_consecutive_failures)
    if first_k_stop_idx is not None:
        errors.append(
            f'candidate_pool_exhausted archive reached K_fail_stop earlier at design {first_k_stop_idx}'
        )
    if method != 'sobol' and len(history) >= n_init:
        if not _bo_has_two_distinct_usable_initial_designs(history, n_init, space_dim):
            errors.append(
                'candidate_pool_exhausted BO study requires at least two distinct usable initial designs'
            )
    return errors


def _validate_stage_rejection_counts(raw: Any, label: str) -> dict[str, int]:
    """Validate a 5-stage Layer 1 rejection_counts mapping of non-negative integers."""
    if not isinstance(raw, Mapping):
        raise ValueError(f'{label}: rejection_counts must be a mapping')
    expected_keys = set(PRESCREEN_REJECTION_STAGES)
    if set(raw.keys()) != expected_keys:
        raise ValueError(f'{label}: rejection_counts keys {sorted(raw.keys())} differ from {sorted(expected_keys)}')
    out: dict[str, int] = {}
    for stage in PRESCREEN_REJECTION_STAGES:
        val = raw[stage]
        if type(val) is not int or val < 0:
            raise ValueError(f'{label}: rejection_counts[{stage!r}] must be a non-negative integer, got {val!r}')
        out[stage] = val
    return out


def validate_analytic_prescreen_record(
    record: Mapping[str, Any],
    *,
    method: str,
    q_batch: int,
    n_proposals: int,
    stop_reason: Any,
    require_completed_counts: bool,
    allow_pre_4d_archive: bool,
    history: Sequence[Mapping[str, Any]] | None = None,
    n_init: int | None = None,
) -> list[str]:
    """Validate analytic_prescreen schema, stage counts, round sums, and exhaustion preconditions."""
    errors: list[str] = []
    ps = record.get('analytic_prescreen')
    is_exhausted = stop_reason == 'candidate_pool_exhausted'

    if allow_pre_4d_archive:
        if isinstance(ps, Mapping):
            init_p_pre = ps.get('initial')
            iters_p_pre = ps.get('iterations')
            has_new_ps = (
                'rejection_counts' in ps
                or (isinstance(init_p_pre, Mapping) and 'rejection_counts' in init_p_pre)
                or (
                    isinstance(iters_p_pre, list)
                    and any(
                        isinstance(it, Mapping)
                        and (
                            'rejection_counts' in it
                            or (
                                isinstance(it.get('rounds'), list)
                                and any(isinstance(rd, Mapping) and 'rejection_counts' in rd for rd in it['rounds'])
                            )
                        )
                        for it in iters_p_pre
                    )
                )
            )
            if has_new_ps:
                return ['pre-4d archive must not carry PR 4d analytic_prescreen.rejection_counts']
        if ps is None:
            if is_exhausted:
                return ['candidate_pool_exhausted requires analytic_prescreen evidence']
            return []

    if not isinstance(ps, Mapping):
        return ['optimization.json.analytic_prescreen must be a mapping']
    init_p = ps.get('initial')
    if not isinstance(init_p, Mapping):
        return ['analytic_prescreen.initial must be a mapping']
    for k in ('seed_tested', 'sobol_tested', 'sobol_excluded_analytic'):
        v = init_p.get(k)
        if type(v) is not int or v < 0:
            errors.append(f'analytic_prescreen.initial.{k} must be a non-negative integer, got {v!r}')
    if 'seed_excluded_analytic' in init_p or not allow_pre_4d_archive:
        sv = init_p.get('seed_excluded_analytic')
        if type(sv) is not int or sv < 0:
            errors.append(f'analytic_prescreen.initial.seed_excluded_analytic must be a non-negative integer, got {sv!r}')
        init_seed_excl = sv if type(sv) is int and sv >= 0 else 0
    else:
        init_seed_excl = 0
    if errors:
        return errors

    if init_seed_excl > init_p['seed_tested']:
        errors.append('analytic_prescreen.initial.seed_excluded_analytic exceeds seed_tested')
    if init_p['sobol_excluded_analytic'] > init_p['sobol_tested']:
        errors.append('analytic_prescreen.initial.sobol_excluded_analytic exceeds sobol_tested')
    init_tested = int(init_p['seed_tested']) + int(init_p['sobol_tested'])
    init_excl = int(init_seed_excl) + int(init_p['sobol_excluded_analytic'])
    if 'exclusion_ratio' in init_p:
        ier = init_p['exclusion_ratio']
        exp_ier = float(init_excl / init_tested) if init_tested > 0 else 0.0
        if (
            isinstance(ier, bool)
            or not isinstance(ier, (int, float))
            or not math.isfinite(float(ier))
            or not math.isclose(float(ier), exp_ier, rel_tol=0.0, abs_tol=1e-12)
        ):
            errors.append(f'analytic_prescreen.initial.exclusion_ratio ({ier!r}) disagrees with {exp_ier!r}')

    cum_rej: dict[str, int] | None = None
    if not allow_pre_4d_archive:
        try:
            init_rej = _validate_stage_rejection_counts(init_p.get('rejection_counts'), 'analytic_prescreen.initial')
        except ValueError as exc:
            errors.append(str(exc))
            init_rej = None
        if init_rej is not None:
            if sum(init_rej.values()) != init_excl:
                errors.append(
                    f'analytic_prescreen.initial rejection_counts sum ({sum(init_rej.values())}) '
                    f'disagrees with initial excluded_analytic ({init_excl})'
                )
            cum_rej = dict(init_rej)

    ps_iters = ps.get('iterations')
    if not isinstance(ps_iters, list):
        errors.append('analytic_prescreen.iterations must be a list')
        return errors

    expected_len = n_proposals + 1 if is_exhausted else n_proposals
    if require_completed_counts or is_exhausted:
        if len(ps_iters) != expected_len:
            errors.append(
                f'analytic_prescreen.iterations length {len(ps_iters)} differs from expected {expected_len}'
            )
            return errors
    elif len(ps_iters) < n_proposals or len(ps_iters) > n_proposals:
        errors.append(
            f'analytic_prescreen.iterations length {len(ps_iters)} differs from recorded proposals ({n_proposals})'
        )
        return errors

    is_bo = method != 'sobol'
    round_globals = (
        DEFAULT_POOL_GLOBAL,
        min(DEFAULT_POOL_GLOBAL * 4, DEFAULT_POOL_MAX_GLOBAL),
        DEFAULT_POOL_MAX_GLOBAL,
    )
    max_bo_rounds = len(round_globals)
    total_tested = init_tested
    total_excl = init_excl
    for i, it_p in enumerate(ps_iters):
        it_idx = i + 1
        it_label = f'analytic_prescreen.iterations[{i}]'
        if not isinstance(it_p, Mapping):
            errors.append(f'{it_label} must be a mapping')
            continue
        if type(it_p.get('iteration')) is not int or it_p['iteration'] != it_idx:
            errors.append(f'{it_label}.iteration ({it_p.get("iteration")!r}) must equal {it_idx}')
        bad_int = False
        for k in ('pool_total', 'pool_feasible', 'excluded_dedupe', 'excluded_failure_radius', 'excluded_analytic'):
            v = it_p.get(k)
            if type(v) is not int or v < 0:
                errors.append(f'{it_label}.{k} must be a non-negative integer, got {v!r}')
                bad_int = True
        if bad_int:
            continue
        pool_total = it_p['pool_total']
        pool_feasible = it_p['pool_feasible']
        excl_dedupe = it_p['excluded_dedupe']
        excl_fail_rad = it_p['excluded_failure_radius']
        excl_analytic = it_p['excluded_analytic']
        if excl_analytic > pool_total:
            errors.append(f'{it_label}.excluded_analytic ({excl_analytic}) exceeds pool_total ({pool_total})')
        if pool_feasible > pool_total:
            errors.append(f'{it_label}.pool_feasible ({pool_feasible}) exceeds pool_total ({pool_total})')

        it_rej: dict[str, int] | None = None
        if not allow_pre_4d_archive:
            try:
                it_rej = _validate_stage_rejection_counts(it_p.get('rejection_counts'), it_label)
            except ValueError as exc:
                errors.append(str(exc))
            if it_rej is not None:
                if sum(it_rej.values()) != excl_analytic:
                    errors.append(
                        f'{it_label}: rejection_counts sum ({sum(it_rej.values())}) '
                        f'disagrees with excluded_analytic ({excl_analytic})'
                    )
                if cum_rej is not None:
                    for stage in PRESCREEN_REJECTION_STAGES:
                        cum_rej[stage] += it_rej[stage]

        is_exhausted_entry = is_exhausted and (i == n_proposals)
        if is_bo:
            rounds_used = it_p.get('rounds_used')
            if type(rounds_used) is not int or rounds_used < 1 or rounds_used > max_bo_rounds:
                errors.append(
                    f'{it_label}.rounds_used must be an integer in 1..{max_bo_rounds}, got {rounds_used!r}'
                )
                continue
            if 'replaced_feasible' in it_p or not allow_pre_4d_archive:
                repl_val = it_p.get('replaced_feasible')
                if type(repl_val) is not int or repl_val < 0:
                    errors.append(f'{it_label}.replaced_feasible must be a non-negative integer, got {repl_val!r}')
                    continue
                replaced_feasible = repl_val
            else:
                replaced_feasible = 0
            if excl_dedupe + excl_fail_rad + excl_analytic + replaced_feasible + pool_feasible != pool_total:
                errors.append(
                    f'{it_label}: excluded_dedupe + excluded_failure_radius + excluded_analytic + replaced_feasible + pool_feasible '
                    f'disagrees with pool_total ({pool_total})'
                )

            expected_has_anchors: bool | None = None
            has_prefix_failures: bool | None = None
            if history is not None and n_init is not None:
                prefix_end = n_init + i * q_batch
                if len(history) >= prefix_end:
                    expected_has_anchors = any(
                        isinstance(r, Mapping) and r.get('status') == 'completed' and bool(r.get('feasible'))
                        for r in history[:prefix_end]
                    )
                    has_prefix_failures = any(
                        isinstance(r, Mapping) and r.get('status') == 'failed'
                        for r in history[:prefix_end]
                    )
            if has_prefix_failures is False and excl_fail_rad != 0:
                errors.append(
                    f'{it_label}.excluded_failure_radius ({excl_fail_rad}) must equal 0 when no prior failed designs exist'
                )
            if 'has_feasible_anchors' in it_p:
                raw_anc = it_p['has_feasible_anchors']
                if type(raw_anc) is not bool:
                    errors.append(f'{it_label}.has_feasible_anchors must be a boolean, got {raw_anc!r}')
                elif expected_has_anchors is not None and raw_anc is not expected_has_anchors:
                    errors.append(
                        f'{it_label}.has_feasible_anchors ({raw_anc!r}) disagrees with prefix history ({expected_has_anchors!r})'
                    )
                elif expected_has_anchors is None:
                    expected_has_anchors = raw_anc

            expected_round_gens: list[int] | None = None
            if expected_has_anchors is not None:
                expected_round_gens = [
                    g + (DEFAULT_POOL_LOCAL * (2 ** r_idx) if expected_has_anchors else 0)
                    for r_idx, g in enumerate(round_globals)
                ]

            has_rounds = 'rounds' in it_p
            if has_rounds or not allow_pre_4d_archive:
                rds = it_p.get('rounds')
                if not isinstance(rds, list) or len(rds) != rounds_used:
                    errors.append(f'{it_label}.rounds must be a list of length rounds_used ({rounds_used})')
                    continue
                rd_gen_sum = 0
                rd_dedupe_sum = 0
                rd_fail_sum = 0
                rd_excl_sum = 0
                rd_rej_sum = {stage: 0 for stage in PRESCREEN_REJECTION_STAGES}
                rd_bad = False
                for r_idx, rd in enumerate(rds, 1):
                    r_label = f'{it_label}.rounds[{r_idx - 1}]'
                    if not isinstance(rd, Mapping) or type(rd.get('round')) is not int or rd['round'] != r_idx:
                        errors.append(f'{r_label}.round must equal {r_idx}')
                        rd_bad = True
                        continue
                    for rk in ('generated', 'excluded_dedupe', 'excluded_failure_radius', 'excluded_analytic', 'surviving'):
                        rv = rd.get(rk)
                        if type(rv) is not int or rv < 0:
                            errors.append(f'{r_label}.{rk} must be a non-negative integer, got {rv!r}')
                            rd_bad = True
                    if rd_bad:
                        continue
                    if rd['excluded_dedupe'] + rd['excluded_failure_radius'] + rd['excluded_analytic'] + rd['surviving'] != rd['generated']:
                        errors.append(f'{r_label}: round breakdown disagrees with generated ({rd["generated"]})')
                    if has_prefix_failures is False and rd['excluded_failure_radius'] != 0:
                        errors.append(
                            f'{r_label}.excluded_failure_radius ({rd["excluded_failure_radius"]}) must equal 0 when no prior failed designs exist'
                        )
                    if r_idx < rounds_used and rd['surviving'] >= q_batch:
                        errors.append(f'{r_label}: non-final round surviving ({rd["surviving"]}) already met q_batch ({q_batch})')
                    if expected_round_gens is not None and rd['generated'] != expected_round_gens[r_idx - 1]:
                        errors.append(
                            f'{r_label}.generated ({rd["generated"]}) disagrees with expected pool schedule '
                            f'({expected_round_gens[r_idx - 1]})'
                        )
                    if not allow_pre_4d_archive:
                        try:
                            r_rej = _validate_stage_rejection_counts(rd.get('rejection_counts'), r_label)
                        except ValueError as exc:
                            errors.append(str(exc))
                            rd_bad = True
                            continue
                        if sum(r_rej.values()) != rd['excluded_analytic']:
                            errors.append(
                                f'{r_label}: rejection_counts sum ({sum(r_rej.values())}) '
                                f'disagrees with excluded_analytic ({rd["excluded_analytic"]})'
                            )
                        for stage in PRESCREEN_REJECTION_STAGES:
                            rd_rej_sum[stage] += r_rej[stage]
                    rd_gen_sum += rd['generated']
                    rd_dedupe_sum += rd['excluded_dedupe']
                    rd_fail_sum += rd['excluded_failure_radius']
                    rd_excl_sum += rd['excluded_analytic']
                if not rd_bad:
                    if rd_gen_sum != pool_total:
                        errors.append(f'{it_label}: sum(rounds.generated) ({rd_gen_sum}) disagrees with pool_total ({pool_total})')
                    if rd_dedupe_sum != excl_dedupe:
                        errors.append(f'{it_label}: sum(rounds.excluded_dedupe) ({rd_dedupe_sum}) disagrees with excluded_dedupe ({excl_dedupe})')
                    if rd_fail_sum != excl_fail_rad:
                        errors.append(f'{it_label}: sum(rounds.excluded_failure_radius) ({rd_fail_sum}) disagrees with excluded_failure_radius ({excl_fail_rad})')
                    if rd_excl_sum != excl_analytic:
                        errors.append(f'{it_label}: sum(rounds.excluded_analytic) ({rd_excl_sum}) disagrees with excluded_analytic ({excl_analytic})')
                    if rds[-1]['surviving'] != pool_feasible:
                        errors.append(
                            f'{it_label}: final round surviving ({rds[-1]["surviving"]}) disagrees with pool_feasible ({pool_feasible})'
                        )
                    exp_repl = sum(rd['surviving'] for rd in rds[:-1])
                    if replaced_feasible != exp_repl:
                        errors.append(f'{it_label}: replaced_feasible ({replaced_feasible}) disagrees with prior rounds surviving ({exp_repl})')
                    if not allow_pre_4d_archive and it_rej is not None and rd_rej_sum != it_rej:
                        errors.append(f'{it_label}: per-round rejection_counts sum disagrees with iteration rejection_counts')
            if is_exhausted_entry:
                if rounds_used != max_bo_rounds:
                    errors.append(
                        f'{it_label}: exhausted BO iteration requires full expansion rounds_used={max_bo_rounds}, got {rounds_used}'
                    )
                if expected_round_gens is not None:
                    exp_total = sum(expected_round_gens)
                    if pool_total != exp_total:
                        errors.append(
                            f'{it_label}: exhausted BO iteration requires full expanded pool_total={exp_total}, got {pool_total}'
                        )
                else:
                    allowed_totals = (
                        sum(round_globals),
                        sum(g + DEFAULT_POOL_LOCAL * (2 ** r_idx) for r_idx, g in enumerate(round_globals)),
                    )
                    if pool_total not in allowed_totals:
                        errors.append(
                            f'{it_label}: exhausted BO iteration pool_total ({pool_total}) is not a full expanded budget {allowed_totals}'
                        )
        else:
            if type(it_p.get('rounds_used')) is not int or it_p['rounds_used'] != 1:
                errors.append(f'{it_label}.rounds_used must equal 1 for sobol, got {it_p.get("rounds_used")!r}')
            if 'rounds' in it_p and it_p['rounds'] is not None:
                if not isinstance(it_p['rounds'], list) or len(it_p['rounds']) > 0:
                    errors.append(f'{it_label}.rounds must not contain entries for sobol, got {it_p["rounds"]!r}')
            if excl_fail_rad != 0:
                errors.append(f'{it_label}.excluded_failure_radius must equal 0 for sobol, got {excl_fail_rad!r}')
            if excl_dedupe + excl_analytic + pool_feasible != pool_total:
                errors.append(
                    f'{it_label}: sobol excluded_dedupe + excluded_analytic + pool_feasible disagrees with pool_total ({pool_total})'
                )
            if is_exhausted_entry:
                if pool_total != DEFAULT_POOL_MAX_GLOBAL:
                    errors.append(
                        f'{it_label}: exhausted sobol iteration requires full budget pool_total={DEFAULT_POOL_MAX_GLOBAL}, got {pool_total}'
                    )
            else:
                if pool_feasible != q_batch:
                    errors.append(
                        f'{it_label}: sobol pool_feasible ({pool_feasible}) must equal q_batch ({q_batch})'
                    )
                if pool_total < q_batch or pool_total > DEFAULT_POOL_MAX_GLOBAL:
                    errors.append(
                        f'{it_label}: sobol pool_total ({pool_total}) outside [{q_batch}, {DEFAULT_POOL_MAX_GLOBAL}]'
                    )

        if 'exclusion_ratio' in it_p:
            er = it_p['exclusion_ratio']
            exp_er = float(excl_analytic / pool_total) if pool_total > 0 else 0.0
            if (
                isinstance(er, bool)
                or not isinstance(er, (int, float))
                or not math.isfinite(float(er))
                or not math.isclose(float(er), exp_er, rel_tol=0.0, abs_tol=1e-12)
            ):
                errors.append(f'{it_label}.exclusion_ratio ({er!r}) disagrees with {exp_er!r}')
        if i < n_proposals:
            if pool_feasible < q_batch:
                errors.append(f'{it_label}.pool_feasible ({pool_feasible}) must be >= q_batch ({q_batch})')
        else:
            if pool_total <= 0 or not (0 <= pool_feasible < q_batch):
                errors.append(
                    f'{it_label}: exhausted iteration requires pool_total > 0 and 0 <= pool_feasible < q_batch ({q_batch})'
                )
        total_tested += pool_total
        total_excl += excl_analytic

    if 'total_tested' in ps or not allow_pre_4d_archive:
        st = ps.get('total_tested')
        if type(st) is not int or st != total_tested:
            errors.append(f'analytic_prescreen.total_tested ({st!r}) disagrees with sum ({total_tested})')
    if 'total_excluded_analytic' in ps or not allow_pre_4d_archive:
        se = ps.get('total_excluded_analytic')
        if type(se) is not int or se != total_excl:
            errors.append(f'analytic_prescreen.total_excluded_analytic ({se!r}) disagrees with sum ({total_excl})')
    if 'analytic_exclusion_ratio' in ps or not allow_pre_4d_archive:
        sr = ps.get('analytic_exclusion_ratio')
        exp_sr = float(total_excl / total_tested) if total_tested > 0 else 0.0
        if (
            isinstance(sr, bool)
            or not isinstance(sr, (int, float))
            or not math.isfinite(float(sr))
            or not math.isclose(float(sr), exp_sr, rel_tol=0.0, abs_tol=1e-12)
        ):
            errors.append(f'analytic_prescreen.analytic_exclusion_ratio ({sr!r}) disagrees with {exp_sr!r}')
    if not allow_pre_4d_archive:
        try:
            top_rej = _validate_stage_rejection_counts(ps.get('rejection_counts'), 'analytic_prescreen')
        except ValueError as exc:
            errors.append(str(exc))
            top_rej = None
        if top_rej is not None and cum_rej is not None and top_rej != cum_rej:
            errors.append(
                f'analytic_prescreen.rejection_counts ({top_rej}) disagrees with cumulative sum ({cum_rej})'
            )
    return errors


def _verify_proposal_sequence_and_counts(
    frozen: Mapping[str, Any],
    record: Mapping[str, Any],
    space: ParametricSpace,
    *,
    allow_incomplete_study: bool,
    allow_pre_4d_archive: bool = False,
) -> list[str]:
    """Bind history rows to initial_designs, proposals, directories, counts, and legal early stop."""
    errors: list[str] = []
    history = record.get('history')
    if not isinstance(history, list):
        return ['optimization.json history must be a list']

    n_init = frozen.get('n_init')
    n_iter = frozen.get('n_iter')
    q_batch = frozen.get('q_batch')
    if type(n_init) is not int or n_init < 1:
        return [f'frozen n_init must be an integer >= 1, got {n_init!r}']
    if type(n_iter) is not int or n_iter < 0:
        return [f'frozen n_iter must be an integer >= 0, got {n_iter!r}']
    if type(q_batch) is not int or q_batch < 1:
        return [f'frozen q_batch must be an integer >= 1, got {q_batch!r}']

    design_budget = n_init + n_iter * q_batch
    if 'design_budget' in record:
        saved_budget = record.get('design_budget')
        if type(saved_budget) is not int or saved_budget != design_budget:
            errors.append(
                f'optimization.json.design_budget ({saved_budget!r}) differs from n_init + n_iter*q_batch ({design_budget})'
            )

    init_raw = record.get('initial_designs')
    if not isinstance(init_raw, list) or len(init_raw) != n_init:
        errors.append(f'optimization.json.initial_designs must have length n_init={n_init}')
        return errors
    try:
        init_arr = np.asarray(init_raw, dtype=np.float64)
    except Exception as exc:
        errors.append(f'invalid initial_designs array: {exc}')
        return errors
    if (
        init_arr.shape != (n_init, space.dim)
        or not np.all(np.isfinite(init_arr))
        or np.any(init_arr < space.lower)
        or np.any(init_arr > space.upper)
    ):
        errors.append('optimization.json.initial_designs shape, finiteness, or bounds invalid')
        return errors
    if np.unique(init_arr, axis=0).shape[0] != n_init:
        errors.append('optimization.json.initial_designs contains duplicate points')

    proposals = record.get('proposals')
    if not isinstance(proposals, list) or len(proposals) > n_iter:
        errors.append(f'optimization.json.proposals must be a list of length <= n_iter={n_iter}')
        return errors

    is_fatal_diag = (
        allow_incomplete_study
        and record.get('status') == 'failed'
        and record.get('stop_reason') == 'fatal_error'
    )
    terminal_states = {'completed', 'failed'}
    decisions: list[tuple[int, list[float]]] = [(0, x) for x in init_arr.tolist()]
    if proposals and not is_fatal_diag:
        if len(history) < n_init or any(
            not isinstance(r, Mapping) or r.get('status') not in terminal_states
            for r in history[:n_init]
        ):
            errors.append('saved parametric proposal exists before initial designs finished')

    for iteration, proposal in enumerate(proposals, 1):
        if not isinstance(proposal, Mapping):
            errors.append(f'proposal {iteration} must be a mapping')
            return errors
        iter_start = n_init + (iteration - 1) * q_batch
        if iteration > 1 and not is_fatal_diag and (
            len(history) < iter_start
            or any(
                not isinstance(r, Mapping) or r.get('status') not in terminal_states
                for r in history[:iter_start]
            )
        ):
            errors.append(f'proposal {iteration} exists before prior iteration finished')
        try:
            values = np.asarray(proposal.get('x_decisions'), dtype=np.float64)
        except Exception as exc:
            errors.append(f'proposal {iteration} has invalid x_decisions: {exc}')
            return errors
        if (
            proposal.get('iteration') != iteration
            or values.shape != (q_batch, space.dim)
            or not np.all(np.isfinite(values))
            or np.any(values < space.lower)
            or np.any(values > space.upper)
        ):
            errors.append(f'proposal {iteration} identity, shape, or bounds invalid')
            return errors
        decisions.extend((iteration, x) for x in values.tolist())

    if len(history) > len(decisions) or len(history) > design_budget:
        errors.append(
            f'history length ({len(history)}) exceeds proposed sequence ({len(decisions)}) or budget ({design_budget})'
        )
        return errors

    seen_non_terminal = False
    for index, (row, (exp_iter, exp_x)) in enumerate(zip(history, decisions)):
        if not isinstance(row, Mapping):
            continue
        if row.get('index') != index:
            errors.append(f'history[{index}]: index {row.get("index")!r} must equal {index}')
        expected_dir = f'design_{index:04d}'
        if row.get('directory') != expected_dir:
            errors.append(f'history[{index}]: directory {row.get("directory")!r} must equal {expected_dir!r}')
        if row.get('iteration') != exp_iter:
            errors.append(f'history[{index}]: iteration {row.get("iteration")!r} differs from proposed {exp_iter}')
        if not _values_close(row.get('x_decision'), exp_x):
            errors.append(f'history[{index}]: x_decision differs from original proposal sequence')
        st = row.get('status')
        if not (is_fatal_diag and st == 'error'):
            if seen_non_terminal and st in terminal_states:
                errors.append(f'history[{index}]: terminal status {st!r} appears after an unfinished earlier row')
            if st not in terminal_states:
                seen_non_terminal = True

    n_usable = sum(1 for r in history if isinstance(r, Mapping) and r.get('status') == 'completed')
    n_failed = sum(1 for r in history if isinstance(r, Mapping) and r.get('status') == 'failed')
    n_evaluated = n_usable + n_failed
    n_feasible = sum(
        1 for r in history if isinstance(r, Mapping) and r.get('status') == 'completed' and bool(r.get('feasible'))
    )
    n_coarse_formal = sum(
        1 for r in history
        if isinstance(r, Mapping) and r.get('status') == 'completed' and bool(r.get('coarse_formal_eligible'))
    )
    n_coarse_expl = sum(
        1 for r in history
        if isinstance(r, Mapping) and r.get('status') == 'completed' and bool(r.get('coarse_exploration_eligible'))
    )
    for ckey, cval in (
        ('n_evaluated', n_evaluated),
        ('n_usable', n_usable),
        ('n_failed', n_failed),
        ('n_feasible', n_feasible),
        ('n_coarse_formal', n_coarse_formal),
        ('n_coarse_exploration', n_coarse_expl),
    ):
        if ckey in record:
            saved_c = record.get(ckey)
            if type(saved_c) is not int or saved_c != cval:
                errors.append(f'optimization.json.{ckey} ({saved_c!r}) disagrees with history ({cval})')

    stop_reason = record.get('stop_reason')
    ps_errors: list[str] = []
    ex_errors: list[str] = []
    if not is_fatal_diag:
        ps_errors = validate_analytic_prescreen_record(
            record,
            method=str(frozen.get('method', '')),
            q_batch=q_batch,
            n_proposals=len(proposals),
            stop_reason=stop_reason,
            require_completed_counts=(
                record.get('status') == 'completed'
                or stop_reason == 'candidate_pool_exhausted'
            ),
            allow_pre_4d_archive=allow_pre_4d_archive,
            history=history,
            n_init=n_init,
        )
        errors.extend(ps_errors)
        if stop_reason == 'candidate_pool_exhausted':
            ex_errors = validate_exhaustion_preconditions(
                record,
                method=str(frozen.get('method', '')),
                n_init=n_init,
                n_iter=n_iter,
                n_proposals=len(proposals),
                n_decisions=len(decisions),
                max_consecutive_failures=int(frozen.get('max_consecutive_failures', DEFAULT_CONSECUTIVE_FAILURE_STOP)),
                space_dim=space.dim,
            )
            errors.extend(ex_errors)

    if record.get('status') == 'completed' and not allow_incomplete_study:
        if any(not isinstance(r, Mapping) or r.get('status') not in terminal_states for r in history):
            errors.append('completed study contains non-terminal history rows')
        if n_usable < 1:
            errors.append('completed study must contain at least one completed design')
        if len(history) < design_budget:
            max_consec = int(frozen.get('max_consecutive_failures', DEFAULT_CONSECUTIVE_FAILURE_STOP))
            trailing_fail, _ = _consecutive_failure_streak(history, max_consec)
            legal_consec = stop_reason == 'consecutive_non_analytic_failures' and trailing_fail >= max_consec
            legal_exhausted = (
                stop_reason == 'candidate_pool_exhausted'
                and not ps_errors
                and not ex_errors
            )
            if not (legal_consec or legal_exhausted):
                errors.append(
                    f'completed study history length ({len(history)}) is below design_budget ({design_budget}) '
                    f'without a legal early stop (stop_reason={stop_reason!r})'
                )

    return errors


def _audit_single_fine_check_dir(
    *,
    root: Path,
    idx: int,
    row: Mapping[str, Any],
    fine_dir: Path,
    expected_rel_dir: str,
    fc_doc: Mapping[str, Any],
    space: ParametricSpace,
    requirements: Mapping[str, Any],
    policy: Mapping[str, Any],
    expected_cids: Sequence[str],
    raw_coarse_ev: Mapping[str, Any],
    allow_pre_4d_archive: bool = False,
) -> None:
    """Recompute and verify all fields of one fine_check.json against its on-disk coarse/fine batches."""
    if not isinstance(fc_doc, Mapping) or fc_doc.get('format') != FINE_CHECK_FORMAT:
        raise FineCheckEvidenceError(f'design {idx}: unsupported fine_check.json format')
    if fc_doc.get('design_index') != idx:
        raise FineCheckEvidenceError(f'design {idx}: fine_check.json design_index mismatch')
    if fc_doc.get('trigger') not in ('automatic', 'on_demand'):
        raise FineCheckEvidenceError(f'design {idx}: invalid trigger {fc_doc.get("trigger")!r}')
    if fc_doc.get('directory') != expected_rel_dir:
        raise FineCheckEvidenceError(
            f'design {idx}: fine_check.json directory {fc_doc.get("directory")!r} differs from {expected_rel_dir!r}'
        )
    if fc_doc.get('record_file') != f'{expected_rel_dir}/fine_check.json':
        raise FineCheckEvidenceError(f'design {idx}: fine_check.json record_file mismatch')
    if fc_doc.get('policy') != policy:
        raise FineCheckEvidenceError(f'design {idx}: fine_check.json policy disagrees with frozen study policy')

    coarse_grid = _validate_int_tuple(fc_doc.get('coarse_grid'), 3, 'coarse_grid', minimum=2)
    if coarse_grid != space.coarse_grid:
        raise FineCheckEvidenceError(f'design {idx}: fine_check.json coarse_grid disagrees with study')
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
    if allow_pre_4d_archive:
        if 'fine_dp_metric_tol' in fc_doc:
            raise FineCheckEvidenceError(
                f'design {idx}: pre-4d archive fine_check.json must not carry fine_dp_metric_tol'
            )
        dp_tol = tol
    else:
        if 'fine_dp_metric_tol' not in fc_doc:
            raise FineCheckEvidenceError(f'design {idx}: fine_check.json is missing required fine_dp_metric_tol')
        dp_tol = validate_fine_dp_metric_tol(fc_doc['fine_dp_metric_tol'])
    saved_rounding = fc_doc.get('rounding')
    if not isinstance(saved_rounding, Mapping):
        raise FineCheckEvidenceError(f'design {idx}: fine_check.json missing rounding record')
    expected_rounding = round_parametric_design(space, row['x_decision'])
    for rkey in (
        'applied',
        'same_as_raw',
        'raw_x_decision',
        'rounded_x_decision',
        'raw_params',
        'rounded_params',
        'raw_port_template',
        'rounded_port_template',
        'raw_port_lengths_mm',
        'rounded_port_lengths_mm',
        'bound_clamped_variables',
        'analytic_feasible',
        'analytic_reasons',
    ):
        if not _values_close(saved_rounding.get(rkey), expected_rounding[rkey]):
            raise FineCheckEvidenceError(
                f'design {idx}: fine_check.json rounding.{rkey} disagrees with deterministic rounding'
            )

    if not _exact_values_equal(saved_rounding.get('raw_coarse_objectives'), raw_coarse_ev['objectives']):
        raise FineCheckEvidenceError(f'design {idx}: rounding.raw_coarse_objectives disagrees with coarse batch')
    if not _values_close(fc_doc.get('raw_coarse_summary'), raw_coarse_ev['stage_summary']):
        raise FineCheckEvidenceError(f'design {idx}: raw_coarse_summary disagrees with coarse batch')

    expected_rc_obj: dict[str, Any] | None = None
    expected_fine_obj: dict[str, Any] | None = None
    expected_fine_cc: dict[str, Any] | None = None
    expected_rc_summary: dict[str, Any] | None = None
    expected_fine_summary: dict[str, Any] | None = None
    expected_comparison: dict[str, Any] | None = None
    expected_diag_comparison: dict[str, Any] | None = None
    expected_failure_kind: str | None = None

    expected_low_re: dict[str, Any]
    expected_water_margin: dict[str, Any]
    if not expected_rounding['analytic_feasible']:
        if saved_rounding.get('coarse_rounded_directory') is not None:
            raise FineCheckEvidenceError(f'design {idx}: analytic-rejected rounding must not set coarse_rounded_directory')
        expected_status = 'flipped'
        expected_failure_kind = 'rounding_analytic'
        expected_flips = [f'rounding_analytic_reject:{r}' for r in expected_rounding['analytic_reasons']]
        expected_low_re = _build_low_re_record(raw_coarse_ev, None, None)
        expected_water_margin = _build_water_subcooling_record(raw_coarse_ev, None, None)
        expected_du_c, expected_dr_c = None, None
        expected_du_f, expected_dr_f = None, None
    else:
        rounded_x = expected_rounding['rounded_x_decision']
        assert rounded_x is not None
        rounded_space = _space_with_rounded_ports(space, expected_rounding)
        rc_rel = saved_rounding.get('coarse_rounded_directory')
        if expected_rounding['same_as_raw']:
            if rc_rel != row['directory']:
                raise FineCheckEvidenceError(
                    f'design {idx}: same_as_raw rounding must reference coarse directory {row["directory"]!r}'
                )
            rounded_coarse_ev = raw_coarse_ev
        else:
            expected_rc_rel = f'{expected_rel_dir}/coarse_rounded'
            if rc_rel != expected_rc_rel:
                raise FineCheckEvidenceError(
                    f'design {idx}: unexpected coarse_rounded_directory {rc_rel!r}'
                )
            rc_dir = fine_dir / 'coarse_rounded'
            rounded_coarse_inputs = rounded_space.build_condition_configs(rounded_x)
            rounded_coarse_ev = _load_batch_evidence(
                rc_dir, requirements, expected_cids, policy,
                label=f'rounded coarse design {idx}',
                expected_grid=space.coarse_grid,
                expected_fixed_port_x_cells=space.base_config.flags.fixed_port_x_cells,
                expected_inputs=rounded_coarse_inputs,
                require_completed_batch=True,
                water_margin_mode=('forbid' if allow_pre_4d_archive else 'require'),
            )
        expected_rc_obj = rounded_coarse_ev['objectives']
        expected_rc_summary = rounded_coarse_ev['stage_summary']
        expected_du_c, expected_dr_c = _compute_objective_deltas(
            raw_coarse_ev['objectives'], rounded_coarse_ev['objectives'],
        )

        if rounded_coarse_ev['physical_failures']:
            expected_status = 'fine_failed_physical'
            expected_failure_kind = str(rounded_coarse_ev['physical_failures'][0].get('failure_kind', 'other'))
            expected_flips = []
            expected_low_re = _build_low_re_record(raw_coarse_ev, rounded_coarse_ev, None)
            expected_water_margin = _build_water_subcooling_record(raw_coarse_ev, rounded_coarse_ev, None)
            expected_du_f, expected_dr_f = None, None
        else:
            rc_flips = _rounding_coarse_flip_reasons(raw_coarse_ev, rounded_coarse_ev)
            if rc_flips:
                expected_status = 'flipped'
                expected_failure_kind = (
                    str(rounded_coarse_ev['qualification_flips'][0].get('failure_kind', 'applicability'))
                    if rounded_coarse_ev['qualification_flips']
                    else None
                )
                expected_flips = rc_flips
                expected_low_re = _build_low_re_record(raw_coarse_ev, rounded_coarse_ev, None)
                expected_water_margin = _build_water_subcooling_record(raw_coarse_ev, rounded_coarse_ev, None)
                expected_du_f, expected_dr_f = None, None
            else:
                fine_expected_inputs = build_fine_condition_configs(
                    rounded_space, rounded_x, fine_grid, fine_fixed,
                )
                fine_ev = _load_batch_evidence(
                    fine_dir, requirements, expected_cids, policy,
                    label=f'fine design {idx}',
                    expected_grid=fine_grid,
                    expected_fixed_port_x_cells=fine_fixed,
                    expected_inputs=fine_expected_inputs,
                    require_completed_batch=True,
                    water_margin_mode=('forbid' if allow_pre_4d_archive else 'require'),
                )
                recomputed = _evaluate_fine_vs_coarse(
                    rounded_coarse_ev, fine_ev, fine_metric_tol=tol, fine_dp_metric_tol=dp_tol,
                )
                expected_status = recomputed['point_verification_status']
                expected_failure_kind = recomputed['failure_kind']
                expected_flips = recomputed['flip_reasons']
                expected_fine_summary = recomputed['fine_summary']
                expected_fine_obj = recomputed['fine_objectives']
                expected_fine_cc = recomputed['fine_constraint_checks']
                expected_comparison = recomputed['comparison']
                expected_diag_comparison = recomputed['diagnostic_comparison']
                if allow_pre_4d_archive:
                    _pre4d_omit = ('dp_tolerance_rel', 'metric_tolerances_rel', 'limiting_rel_diff')
                    if isinstance(expected_comparison, Mapping):
                        expected_comparison = {k: v for k, v in expected_comparison.items() if k not in _pre4d_omit}
                    if isinstance(expected_diag_comparison, Mapping):
                        expected_diag_comparison = {
                            k: v for k, v in expected_diag_comparison.items() if k not in _pre4d_omit
                        }
                expected_low_re = _build_low_re_record(raw_coarse_ev, rounded_coarse_ev, fine_ev)
                expected_water_margin = _build_water_subcooling_record(raw_coarse_ev, rounded_coarse_ev, fine_ev)
                expected_du_f, expected_dr_f = _compute_objective_deltas(
                    raw_coarse_ev['objectives'], fine_ev['objectives'],
                )

    if allow_pre_4d_archive:
        if 'water_subcooling_margin' in fc_doc:
            raise FineCheckEvidenceError(
                f'design {idx}: pre-4d archive fine_check.json must not carry water_subcooling_margin'
            )
    else:
        if 'water_subcooling_margin' not in fc_doc:
            raise FineCheckEvidenceError(f'design {idx}: fine_check.json is missing water_subcooling_margin')
        if not _values_close(fc_doc.get('water_subcooling_margin'), expected_water_margin):
            raise FineCheckEvidenceError(
                f'design {idx}: fine_check.json.water_subcooling_margin disagrees with recomputed batch evidence'
            )

    for fname, exp_val in (
        ('point_verification_status', expected_status),
        ('failure_kind', expected_failure_kind),
        ('flip_reasons', expected_flips),
        ('low_re_heat_share', expected_low_re),
        ('coarse_summary', expected_rc_summary),
        ('fine_summary', expected_fine_summary),
        ('fine_constraint_checks', expected_fine_cc),
        ('comparison', expected_comparison),
        ('diagnostic_comparison', expected_diag_comparison),
    ):
        if not _values_close(fc_doc.get(fname), exp_val):
            raise FineCheckEvidenceError(
                f'design {idx}: fine_check.json.{fname} disagrees with recomputed batch evidence'
            )
    if not _exact_values_equal(fc_doc.get('fine_objectives'), expected_fine_obj):
        raise FineCheckEvidenceError(
            f'design {idx}: fine_check.json.fine_objectives disagrees with recomputed batch evidence'
        )

    if not _values_close(saved_rounding.get('rounded_coarse_objectives'), expected_rc_obj):
        raise FineCheckEvidenceError(
            f'design {idx}: fine_check.json rounding.rounded_coarse_objectives disagrees with recomputed batch'
        )
    if not _exact_values_equal(saved_rounding.get('fine_objectives'), expected_fine_obj):
        raise FineCheckEvidenceError(
            f'design {idx}: fine_check.json rounding.fine_objectives disagrees with recomputed batch'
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


def _enforce_water_prop_ceiling(frozen: Mapping[str, Any] | None, space: ParametricSpace) -> bool:
    """Return True when water property within_margin (>363.15 K) is rejected under strict extrap policy."""
    if isinstance(frozen, Mapping):
        l1 = frozen.get('layer1_prescreen_policy')
        if isinstance(l1, Mapping) and isinstance(l1.get('effective_preparation_extrap_allow'), bool):
            return not l1['effective_preparation_extrap_allow']
    return not resolve_preparation_extrap_allow(space.base_config)


def _audit_single_deferral_dir(
    *,
    root: Path,
    idx: int,
    row: Mapping[str, Any],
    def_dir: Path,
    expected_rel_dir: str,
    def_doc: Mapping[str, Any],
    space: ParametricSpace,
    requirements: Mapping[str, Any],
    policy: Mapping[str, Any],
    expected_cids: Sequence[str],
    raw_coarse_ev: Mapping[str, Any],
    fine_checks: Mapping[str, Any] | None = None,
    enforce_prop_ceiling: bool | None = None,
    deferral_revision: int | None = None,
) -> None:
    """Recompute and verify all fields of one deferral.json against its on-disk rounded-coarse batch."""
    if not isinstance(def_doc, Mapping) or def_doc.get('format') != DEFERRAL_FORMAT:
        raise FineCheckEvidenceError(f'design {idx}: unsupported deferral.json format')
    if def_doc.get('design_index') != idx:
        raise FineCheckEvidenceError(f'design {idx}: deferral.json design_index mismatch')
    if def_doc.get('trigger') != 'automatic':
        raise FineCheckEvidenceError(f'design {idx}: deferral trigger must be "automatic"')
    if def_doc.get('directory') != expected_rel_dir:
        raise FineCheckEvidenceError(
            f'design {idx}: deferral.json directory {def_doc.get("directory")!r} differs from {expected_rel_dir!r}'
        )
    if def_doc.get('record_file') != f'{expected_rel_dir}/deferral.json':
        raise FineCheckEvidenceError(f'design {idx}: deferral.json record_file mismatch')
    if def_doc.get('reason') != 'rounded_coarse_water_subcooling_below_tier':
        raise FineCheckEvidenceError(f'design {idx}: unsupported deferral reason {def_doc.get("reason")!r}')
    if def_doc.get('policy') != policy:
        raise FineCheckEvidenceError(f'design {idx}: deferral.json policy disagrees with frozen study policy')
    coarse_grid = _validate_int_tuple(def_doc.get('coarse_grid'), 3, 'coarse_grid', minimum=2)
    if coarse_grid != space.coarse_grid:
        raise FineCheckEvidenceError(f'design {idx}: deferral.json coarse_grid disagrees with study')

    water_pairs = _study_water_pairs(space)
    if not water_pairs:
        raise FineCheckEvidenceError(f'design {idx}: water deferral recorded on a study without water sides')

    enforce_prop = (not resolve_preparation_extrap_allow(space.base_config)
                    if enforce_prop_ceiling is None else bool(enforce_prop_ceiling))
    prop_upper_K = _water_prop_upper_K()
    raw_sources = def_doc.get('bias_source_indices')
    if (not isinstance(raw_sources, list) or raw_sources != sorted(set(raw_sources))
            or any(type(v) is not int or v < 0 or v == idx for v in raw_sources)):
        raise FineCheckEvidenceError(f'design {idx}: invalid deferral bias_source_indices {raw_sources!r}')
    fc_map = fine_checks if isinstance(fine_checks, Mapping) else {}
    if deferral_revision is not None:
        prior_checks = {
            k: v for k, v in fc_map.items()
            if isinstance(v, Mapping)
            and type(v.get('published_revision')) is int
            and v['published_revision'] < deferral_revision
        }
    else:
        prior_checks = fc_map
    exp_subcool, exp_prop, exp_sources = _effective_water_tier_thresholds(prior_checks, water_pairs)
    if raw_sources != exp_sources:
        raise FineCheckEvidenceError(
            f'design {idx}: deferral bias_source_indices {raw_sources!r} differs from recomputed {exp_sources!r}'
        )
    for field_name, exp_val in (
        ('tier_threshold_K', exp_subcool),
        ('water_prop_upper_K', prop_upper_K if enforce_prop else None),
        ('water_tmax_bias_K', exp_prop if enforce_prop else None),
    ):
        if not _exact_values_equal(def_doc.get(field_name), exp_val):
            raise FineCheckEvidenceError(f'design {idx}: deferral {field_name} mismatch')

    saved_rounding = def_doc.get('rounding')
    if not isinstance(saved_rounding, Mapping):
        raise FineCheckEvidenceError(f'design {idx}: deferral.json missing rounding record')
    expected_rounding = round_parametric_design(space, row['x_decision'])
    if not expected_rounding['analytic_feasible']:
        raise FineCheckEvidenceError(f'design {idx}: analytic-rejected rounding must not defer')
    for rkey in (
        'applied',
        'same_as_raw',
        'raw_x_decision',
        'rounded_x_decision',
        'raw_params',
        'rounded_params',
        'raw_port_template',
        'rounded_port_template',
        'raw_port_lengths_mm',
        'rounded_port_lengths_mm',
        'bound_clamped_variables',
        'analytic_feasible',
        'analytic_reasons',
    ):
        if not _values_close(saved_rounding.get(rkey), expected_rounding[rkey]):
            raise FineCheckEvidenceError(
                f'design {idx}: deferral.json rounding.{rkey} disagrees with deterministic rounding'
            )

    rounded_x = expected_rounding['rounded_x_decision']
    assert rounded_x is not None
    rounded_space = _space_with_rounded_ports(space, expected_rounding)
    rc_rel = saved_rounding.get('coarse_rounded_directory')
    if expected_rounding['same_as_raw']:
        if rc_rel != row['directory']:
            raise FineCheckEvidenceError(
                f'design {idx}: same_as_raw deferral must reference coarse directory {row["directory"]!r}'
            )
        rc_dir = root / row['directory']
        rounded_coarse_ev = raw_coarse_ev
    else:
        expected_rc_rel = f'{expected_rel_dir}/coarse_rounded'
        if rc_rel != expected_rc_rel:
            raise FineCheckEvidenceError(
                f'design {idx}: unexpected deferral coarse_rounded_directory {rc_rel!r}'
            )
        rc_dir = def_dir / 'coarse_rounded'
        rounded_coarse_inputs = rounded_space.build_condition_configs(rounded_x)
        rounded_coarse_ev = _load_batch_evidence(
            rc_dir, requirements, expected_cids, policy,
            label=f'deferred rounded coarse design {idx}',
            expected_grid=space.coarse_grid,
            expected_fixed_port_x_cells=space.base_config.flags.fixed_port_x_cells,
            expected_inputs=rounded_coarse_inputs,
            require_completed_batch=True,
            water_margin_mode='require',
        )

    if rounded_coarse_ev['physical_failures']:
        raise FineCheckEvidenceError(f'design {idx}: deferral must not hide rounded-coarse physical failure')
    if _rounding_coarse_flip_reasons(raw_coarse_ev, rounded_coarse_ev):
        raise FineCheckEvidenceError(f'design {idx}: deferral must not hide rounded-coarse flip')

    # Recompute water subcooling margins from saved results.h5 whenever present on disk.
    for c_row in (rounded_coarse_ev['batch_doc'].get('conditions') or ()):
        if not isinstance(c_row, Mapping):
            continue
        cid = str(c_row.get('condition_id', ''))
        res_rel = c_row.get('result_file')
        if isinstance(res_rel, str) and res_rel:
            res_path = (rc_dir / res_rel).resolve()
            try:
                res_path.relative_to(rc_dir.resolve())
            except ValueError as exc:
                raise FineCheckEvidenceError(
                    f'design {idx}[{cid}]: unsafe deferral result_file {res_rel!r}'
                ) from exc
            if res_path.is_file():
                try:
                    recomputed_wm = extract_water_subcooling_margins(load_result(res_path))
                except Exception as exc:
                    raise FineCheckEvidenceError(
                        f'design {idx}[{cid}]: failed to recompute deferral water margin from {res_rel}: {exc}'
                    ) from exc
                saved_wm = (rounded_coarse_ev.get('water_subcooling_margin') or {}).get(cid)
                if not _values_close(saved_wm, recomputed_wm):
                    raise FineCheckEvidenceError(
                        f'design {idx}[{cid}]: deferral batch.json water_subcooling_margin disagrees with {res_rel}'
                    )

    tier_kw = dict(b_subcool_K=exp_subcool, b_prop_K=exp_prop, prop_upper_K=prop_upper_K, enforce_prop_ceiling=enforce_prop)
    raw_is_t1, _, raw_min, raw_tmax = _water_tier_metrics(raw_coarse_ev.get('water_subcooling_margin'), water_pairs, **tier_kw)
    rc_is_t1, _, rc_min, rc_tmax = _water_tier_metrics(rounded_coarse_ev.get('water_subcooling_margin'), water_pairs, **tier_kw)
    if not raw_is_t1:
        raise FineCheckEvidenceError(f'design {idx}: deferral requires Tier-1 raw coarse water metrics (m={raw_min!r}, tmax={raw_tmax!r})')
    if rc_is_t1:
        raise FineCheckEvidenceError(f'design {idx}: deferral requires rounded coarse water metrics below Tier 1 (m={rc_min!r}, tmax={rc_tmax!r})')
    for field_name, exp_val in (
        ('raw_coarse_min_margin_lo_K', raw_min),
        ('rounded_coarse_min_margin_lo_K', rc_min),
        ('raw_coarse_max_tmax_K', raw_tmax),
        ('rounded_coarse_max_tmax_K', rc_tmax),
    ):
        if not _values_close(def_doc.get(field_name), exp_val):
            raise FineCheckEvidenceError(f'design {idx}: deferral {field_name} mismatch')

    expected_wm_rec = _build_water_subcooling_record(raw_coarse_ev, rounded_coarse_ev, None)
    if not _values_close(def_doc.get('water_subcooling_margin'), expected_wm_rec):
        raise FineCheckEvidenceError(f'design {idx}: deferral water_subcooling_margin disagrees with batch evidence')
    if not _values_close(def_doc.get('raw_coarse_summary'), raw_coarse_ev['stage_summary']):
        raise FineCheckEvidenceError(f'design {idx}: deferral raw_coarse_summary disagrees with coarse batch')
    if not _values_close(def_doc.get('coarse_summary'), rounded_coarse_ev['stage_summary']):
        raise FineCheckEvidenceError(f'design {idx}: deferral coarse_summary disagrees with rounded coarse batch')

    expected_du_c, expected_dr_c = _compute_objective_deltas(
        raw_coarse_ev['objectives'], rounded_coarse_ev['objectives'],
    )
    if not _values_close(saved_rounding.get('raw_coarse_objectives'), raw_coarse_ev['objectives']):
        raise FineCheckEvidenceError(f'design {idx}: deferral rounding.raw_coarse_objectives mismatch')
    if not _values_close(saved_rounding.get('rounded_coarse_objectives'), rounded_coarse_ev['objectives']):
        raise FineCheckEvidenceError(f'design {idx}: deferral rounding.rounded_coarse_objectives mismatch')
    if saved_rounding.get('fine_objectives') is not None:
        raise FineCheckEvidenceError(f'design {idx}: deferral must not carry fine_objectives')
    for dkey, dval in (('delta_U_coarse', expected_du_c), ('delta_R_coarse', expected_dr_c)):
        if not _values_close(saved_rounding.get(dkey), dval):
            raise FineCheckEvidenceError(f'design {idx}: deferral rounding.{dkey} mismatch')
    for dkey in ('delta_U_fine', 'delta_R_fine'):
        if saved_rounding.get(dkey) is not None:
            raise FineCheckEvidenceError(f'design {idx}: deferral must not carry rounding.{dkey}')


def _audit_failed_batch_conditions(
    batch_dir: Path,
    b_doc: Mapping[str, Any],
    *,
    expected_cids: Sequence[str],
    policy: Mapping[str, Any],
    cfg_snap_by_cid: Mapping[str, Mapping[str, Any]] | None = None,
    inputs_by_cid: Mapping[str, Mapping[str, Any]] | None = None,
    expected_inputs: Sequence[tuple[str, Any, float, float]] | None = None,
    expected_grid: tuple[int, int, int] | None = None,
    expected_fixed_port_x_cells: tuple[int, ...] | None = None,
    label: str,
    check_files: bool = True,
) -> None:
    """Audit terminal condition rows of a failed or incomplete batch for claim_fields and eligibility integrity."""
    cond_rows = b_doc.get('conditions')
    if not isinstance(cond_rows, list):
        raise FineCheckEvidenceError(f'{label}: batch.json missing conditions list')
    batch_cids = [c.get('condition_id') for c in cond_rows if isinstance(c, Mapping)]
    if batch_cids != list(expected_cids):
        raise FineCheckEvidenceError(
            f'{label}: batch.json condition IDs {batch_cids!r} differ from {list(expected_cids)!r}'
        )
    expected_by_cid = {cid: row for cid, *row in expected_inputs} if expected_inputs is not None else {}
    for c_row in cond_rows:
        if not isinstance(c_row, Mapping):
            raise FineCheckEvidenceError(f'{label}: batch.json condition row must be a mapping')
        cid = str(c_row['condition_id'])
        c_status = str(c_row.get('status', ''))
        c_label = f'{label}[{cid}]'
        if c_status not in ('completed', 'failed'):
            continue
        cfg_snap = cfg_snap_by_cid.get(cid) if cfg_snap_by_cid is not None else None
        grid_dict: dict[str, int] | None = None
        saved_case: Mapping[str, Any] | None = None
        if check_files and inputs_by_cid is not None and cid in inputs_by_cid and c_status == 'completed':
            exp_item = expected_by_cid.get(cid)
            exp_cond_in = (cid, *exp_item) if exp_item is not None else None
            grid_dict, fixed_cells, disk_cfg_snap, saved_case = _read_condition_grid_from_batch(
                batch_dir, c_row, inputs_by_cid, c_label,
                expected_cond_input=exp_cond_in,
            )
            cfg_snap = disk_cfg_snap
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
        _recompute_condition_eligibility(c_row, c_label, policy=policy, cfg_snap=cfg_snap)
        if check_files:
            if c_status == 'completed':
                _extract_metrics_and_specs(
                    batch_dir,
                    c_row,
                    c_label,
                    require_conservation=True,
                    saved_case=saved_case,
                    expected_grid_dict=grid_dict,
                )
            elif c_row.get('qualification') is not None:
                metrics_rel = c_row.get('metrics_file')
                if isinstance(metrics_rel, str) and metrics_rel:
                    m_rel_path = Path(metrics_rel)
                    if m_rel_path.is_absolute() or '..' in m_rel_path.parts:
                        raise FineCheckEvidenceError(f'{c_label}: unsafe metrics_file {metrics_rel!r}')
                    m_path = batch_dir / m_rel_path
                    if not m_path.is_file():
                        raise FineCheckEvidenceError(f'{c_label}: missing metrics_file {metrics_rel!r}')
                    perf = load_metrics(m_path)
                    src_res = c_row['qualification'].get('source_result_id')
                    if src_res and (not perf.source_result_id or str(src_res) != str(perf.source_result_id)):
                        raise FineCheckEvidenceError(
                            f'{c_label}: metrics source_result_id disagrees with batch.json qualification'
                        )
                    if not isinstance(perf.qualification, Mapping):
                        raise FineCheckEvidenceError(f'{c_label}: metrics.json is missing qualification mapping')
                    if mutable_data(perf.qualification) != mutable_data(c_row['qualification']):
                        raise FineCheckEvidenceError(
                            f'{c_label}: metrics.json qualification disagrees with batch.json'
                        )
                elif metrics_rel is not None and metrics_rel != '':
                    raise FineCheckEvidenceError(f'{c_label}: invalid metrics_file value {metrics_rel!r}')


def _verify_coarse_history_rows(
    root: Path,
    record: Mapping[str, Any],
    space: ParametricSpace,
    requirements: Mapping[str, Any],
    policy: Mapping[str, Any],
    expected_cids: Sequence[str],
    *,
    allow_incomplete_study: bool,
    allow_pre_4d_archive: bool = False,
) -> tuple[dict[int, dict[str, Any]], list[str]]:
    """Audit every coarse history row on disk so unchecked formal candidates cannot be hidden or tampered."""
    history = record.get('history')
    if not isinstance(history, list):
        return {}, ['optimization.json history must be a list']
    coarse_ev_by_idx: dict[int, dict[str, Any]] = {}
    errors: list[str] = []

    for pos, row in enumerate(history):
        if not isinstance(row, Mapping):
            errors.append(f'history[{pos}] must be a mapping')
            continue
        idx = row.get('index')
        if type(idx) is not int or idx != pos:
            errors.append(f'history[{pos}]: index {idx!r} must equal position {pos}')
            continue
        status = row.get('status')
        if status == 'completed':
            rel_dir = row.get('directory')
            if not isinstance(rel_dir, str) or not rel_dir:
                errors.append(f'coarse design {idx}: missing directory')
                continue
            rel_path = Path(rel_dir)
            if rel_path.is_absolute() or '..' in rel_path.parts:
                errors.append(f'coarse design {idx}: unsafe directory {rel_dir!r}')
                continue
            try:
                expected_params = space.decode_decision(row['x_decision'])
                if not _values_close(row.get('params'), expected_params):
                    raise FineCheckEvidenceError(f'coarse design {idx}: params disagree with x_decision')
                raw_inputs = space.build_condition_configs(row['x_decision'])
                ev = _load_batch_evidence(
                    root / rel_path, requirements, expected_cids, policy,
                    label=f'coarse design {idx}',
                    expected_grid=space.coarse_grid,
                    expected_fixed_port_x_cells=space.base_config.flags.fixed_port_x_cells,
                    expected_inputs=raw_inputs,
                    water_margin_mode=('forbid' if allow_pre_4d_archive else 'require'),
                )
                if not _exact_values_equal(row.get('objectives'), ev['objectives']):
                    raise FineCheckEvidenceError(
                        f'coarse design {idx}: history objectives disagree with on-disk coarse batch'
                    )
                summary = ev['stage_summary']
                if bool(row.get('feasible')) is not bool(summary['constraints_passed']) or type(row.get('feasible')) is not bool:
                    raise FineCheckEvidenceError(
                        f'coarse design {idx}: history feasible ({row.get("feasible")!r}) disagrees with coarse batch '
                        f'({summary["constraints_passed"]!r})'
                    )
                cond_eligs = [p['eligibility'] for p in ev['policy_rows']]
                exp_formal = bool(cond_eligs) and all(bool(el.get('formal_eligible')) for el in cond_eligs)
                exp_expl = (
                    bool(cond_eligs)
                    and not exp_formal
                    and all(bool(el.get('formal_eligible')) or bool(el.get('exploration_eligible')) for el in cond_eligs)
                )
                if bool(row.get('coarse_formal_eligible')) is not exp_formal or type(row.get('coarse_formal_eligible')) is not bool:
                    raise FineCheckEvidenceError(
                        f'coarse design {idx}: history coarse_formal_eligible disagrees with coarse batch'
                    )
                if bool(row.get('coarse_exploration_eligible')) is not exp_expl or type(row.get('coarse_exploration_eligible')) is not bool:
                    raise FineCheckEvidenceError(
                        f'coarse design {idx}: history coarse_exploration_eligible disagrees with coarse batch'
                    )
                if 'condition_eligibility' in row:
                    exp_cond_elig = {p['condition_id']: p['eligibility'] for p in ev['policy_rows']}
                    if not _values_close(row.get('condition_eligibility'), exp_cond_elig):
                        raise FineCheckEvidenceError(
                            f'coarse design {idx}: history condition_eligibility disagrees with coarse batch'
                        )
                if 'constraint_checks' not in row or not _exact_values_equal(row.get('constraint_checks'), ev['constraint_checks']):
                    raise FineCheckEvidenceError(
                        f'coarse design {idx}: history constraint_checks missing or disagrees with coarse batch'
                    )
                if 'drag_sources' in row and row.get('drag_sources') is not None:
                    exp_ds = _summarize_drag_sources_from_policy_rows(ev['policy_rows'])
                    if row.get('drag_sources') != exp_ds:
                        raise FineCheckEvidenceError(
                            f'coarse design {idx}: history drag_sources disagrees with coarse batch'
                        )
                if allow_pre_4d_archive:
                    if 'water_subcooling_margin' in row:
                        raise FineCheckEvidenceError(
                            f'coarse design {idx}: pre-4d archive must not carry water_subcooling_margin'
                        )
                else:
                    if 'water_subcooling_margin' not in row or not isinstance(row.get('water_subcooling_margin'), Mapping):
                        raise FineCheckEvidenceError(
                            f'coarse design {idx}: history is missing required water_subcooling_margin'
                        )
                    exp_wm = _annotate_water_margin_stage(ev['water_subcooling_margin'], 'raw_coarse')
                    if not _values_close(row.get('water_subcooling_margin'), exp_wm):
                        raise FineCheckEvidenceError(
                            f'coarse design {idx}: history water_subcooling_margin disagrees with coarse batch'
                        )
                coarse_ev_by_idx[idx] = ev
            except Exception as exc:
                errors.append(str(exc))
        elif status == 'failed':
            if row.get('objectives') is not None or row.get('model_y') is not None or bool(row.get('feasible')):
                errors.append(f'failed coarse design {idx}: must not carry usable objectives or feasibility')
                continue
            rel_dir = row.get('directory')
            if not isinstance(rel_dir, str) or not rel_dir:
                errors.append(f'failed coarse design {idx}: missing directory')
                continue
            rel_path = Path(rel_dir)
            if rel_path.is_absolute() or '..' in rel_path.parts:
                errors.append(f'failed coarse design {idx}: unsafe directory {rel_dir!r}')
                continue
            b_path = root / rel_path / 'batch.json'
            if not b_path.is_file():
                errors.append(f'failed coarse design {idx}: missing batch.json')
                continue
            try:
                expected_params = space.decode_decision(row['x_decision'])
                if not _values_close(row.get('params'), expected_params):
                    raise FineCheckEvidenceError(f'failed coarse design {idx}: params disagree with x_decision')
                b_doc = json.loads(b_path.read_text(encoding='utf-8'))
                if not isinstance(b_doc, Mapping) or b_doc.get('status') != 'failed':
                    raise FineCheckEvidenceError(f'failed coarse design {idx}: batch.json does not confirm failure')
                if _batch_has_fatal_failure(b_doc):
                    raise FineCheckEvidenceError(f'failed coarse design {idx}: batch.json recorded a fatal error')
                if not any(isinstance(c, Mapping) and c.get('status') == 'failed' for c in b_doc.get('conditions', ())):
                    raise FineCheckEvidenceError(f'failed coarse design {idx}: batch.json has no failed condition row')
                if any(
                    not isinstance(c, Mapping) or c.get('status') not in ('completed', 'failed')
                    for c in b_doc.get('conditions', ())
                ):
                    raise FineCheckEvidenceError(
                        f'failed coarse design {idx}: batch.json contains non-terminal condition rows'
                    )
                if allow_pre_4d_archive:
                    if 'water_subcooling_margin' in row:
                        raise FineCheckEvidenceError(
                            f'failed coarse design {idx}: pre-4d archive must not carry water_subcooling_margin'
                        )
                    try:
                        _extract_water_margins_from_batch_doc(
                            b_doc, expected_cids, stage='raw_coarse', forbid_present=True,
                        )
                    except ValueError as exc:
                        raise FineCheckEvidenceError(f'failed coarse design {idx}: {exc}') from exc
                else:
                    if 'water_subcooling_margin' not in row or not isinstance(row.get('water_subcooling_margin'), Mapping):
                        raise FineCheckEvidenceError(
                            f'failed coarse design {idx}: history is missing required water_subcooling_margin'
                        )
                    try:
                        exp_fail_wm = _extract_water_margins_from_batch_doc(
                            b_doc, expected_cids, stage='raw_coarse', require_present=True,
                        )
                    except ValueError as exc:
                        raise FineCheckEvidenceError(f'failed coarse design {idx}: {exc}') from exc
                    if not _values_close(row.get('water_subcooling_margin'), exp_fail_wm):
                        raise FineCheckEvidenceError(
                            f'failed coarse design {idx}: history water_subcooling_margin disagrees with coarse batch'
                        )
                bi_path = root / rel_path / 'batch-input.json'
                raw_inputs = space.build_condition_configs(row['x_decision'])
                cfg_snap_by_cid = {cid: exp_cfg.to_dict() for cid, exp_cfg, _, _ in raw_inputs}
                bi_by_cid: dict[str, Mapping[str, Any]] | None = None
                if bi_path.is_file():
                    bi_rows = json.loads(bi_path.read_text(encoding='utf-8'))
                    if not isinstance(bi_rows, list):
                        raise FineCheckEvidenceError(f'failed coarse design {idx}: invalid batch-input.json')
                    bi_by_cid = {
                        str(item['condition_id']): item
                        for item in bi_rows
                        if isinstance(item, Mapping) and 'condition_id' in item
                    }
                    for cid, exp_cfg, exp_a, exp_b in raw_inputs:
                        saved_in = bi_by_cid.get(cid)
                        if saved_in is None:
                            raise FineCheckEvidenceError(f'failed coarse design {idx}: missing {cid!r} in batch-input.json')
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
                                f'failed coarse design {idx}[{cid}]: batch-input.json differs from design decision'
                            )
                cond_rows_f = b_doc.get('conditions', ())
                batch_cids_f = [c.get('condition_id') for c in cond_rows_f if isinstance(c, Mapping)]
                if batch_cids_f != list(expected_cids):
                    raise FineCheckEvidenceError(
                        f'failed coarse design {idx}: batch.json condition IDs {batch_cids_f!r} differ from {list(expected_cids)!r}'
                    )
                _audit_failed_batch_conditions(
                    root / rel_path,
                    b_doc,
                    expected_cids=expected_cids,
                    policy=policy,
                    cfg_snap_by_cid=cfg_snap_by_cid,
                    inputs_by_cid=bi_by_cid,
                    expected_inputs=raw_inputs,
                    expected_grid=space.coarse_grid,
                    expected_fixed_port_x_cells=space.base_config.flags.fixed_port_x_cells,
                    label=f'failed coarse design {idx}',
                    check_files=True,
                )
                if 'condition_eligibility' in row and isinstance(row.get('condition_eligibility'), Mapping):
                    for c_row_f in cond_rows_f:
                        cid_f = str(c_row_f['condition_id'])
                        if row['condition_eligibility'].get(cid_f) != c_row_f.get('eligibility'):
                            raise FineCheckEvidenceError(
                                f'failed coarse design {idx}[{cid_f}]: history condition_eligibility disagrees with batch.json'
                            )
            except Exception as exc:
                errors.append(str(exc))
        elif status == 'error':
            if (
                allow_incomplete_study
                and record.get('status') == 'failed'
                and record.get('stop_reason') == 'fatal_error'
            ):
                if (
                    row.get('objectives') is not None
                    or row.get('model_y') is not None
                    or bool(row.get('feasible'))
                    or row.get('point_verification_status') is not None
                ):
                    errors.append(f'fatal error coarse design {idx}: must not carry usable objectives or fine status')
            else:
                errors.append(f'coarse design {idx}: fatal error row is only allowed in failed/fatal_error diagnostics')
        elif status in ('running', 'paused', 'cancelled', 'not_run'):
            if not allow_incomplete_study:
                errors.append(f'coarse design {idx}: non-terminal status {status!r} in completed study')
        else:
            errors.append(f'coarse design {idx}: unsupported status {status!r}')

    return coarse_ev_by_idx, errors


def audit_fine_check_evidence(
    study_dir: str | Path,
    record: Mapping[str, Any],
    *,
    frozen: Mapping[str, Any] | None = None,
    strict: bool = True,
    allow_incomplete_study: bool = False,
    allow_pre_4d_archive: bool = False,
) -> dict[str, Any]:
    """Verify frozen inputs, every coarse history row, every fine check, deferrals, and top-level summaries on disk.

    Never skips auditing when ``fine_checks`` is empty. Raises FineCheckEvidenceError when
    strict=True and any evidence is missing, corrupt, or tampered.
    """
    root = Path(study_dir).resolve()
    errors: list[str] = []
    checked: list[int] = []
    audited_fine_checks: dict[int, dict[str, Any]] = {}
    audited_deferrals: dict[int, dict[str, Any]] = {}

    if not isinstance(record, Mapping):
        msg = 'optimization.json record must be a mapping'
        if strict:
            raise FineCheckEvidenceError(msg)
        return {'valid': False, 'errors': [msg], 'checked_indices': [], 'audited_fine_checks': {}, 'audited_deferrals': {}}

    if not allow_incomplete_study and record.get('status') != 'completed':
        msg = f'fine-check audit requires a completed study, got status={record.get("status")!r}'
        if strict:
            raise FineCheckEvidenceError(msg)
        return {'valid': False, 'errors': [msg], 'checked_indices': [], 'audited_fine_checks': {}, 'audited_deferrals': {}}

    fine_checks_raw = record.get('fine_checks')
    if fine_checks_raw is None:
        fine_checks: Mapping[str, Any] = {}
    elif isinstance(fine_checks_raw, Mapping):
        fine_checks = fine_checks_raw
    else:
        msg = 'fine_checks must be a mapping'
        if strict:
            raise FineCheckEvidenceError(msg)
        return {'valid': False, 'errors': [msg], 'checked_indices': [], 'audited_fine_checks': {}, 'audited_deferrals': {}}

    deferrals_raw = record.get('auto_fine_check_deferrals')
    if allow_pre_4d_archive:
        if 'auto_fine_check_deferrals' in record:
            msg = 'pre-4d archive must not carry auto_fine_check_deferrals'
            if strict:
                raise FineCheckEvidenceError(msg)
            return {'valid': False, 'errors': [msg], 'checked_indices': [], 'audited_fine_checks': {}, 'audited_deferrals': {}}
        fcs_pre = record.get('fine_check_summary')
        if isinstance(fcs_pre, Mapping) and any(
            k in fcs_pre for k in ('auto_fine_checks_attempted', 'auto_deferrals_count', 'auto_deferred_indices')
        ):
            msg = 'pre-4d archive fine_check_summary must not carry PR 4d fields'
            if strict:
                raise FineCheckEvidenceError(msg)
            return {'valid': False, 'errors': [msg], 'checked_indices': [], 'audited_fine_checks': {}, 'audited_deferrals': {}}
        deferrals: Mapping[str, Any] = {}
    elif 'auto_fine_check_deferrals' not in record:
        msg = 'optimization.json is missing required auto_fine_check_deferrals mapping'
        if strict:
            raise FineCheckEvidenceError(msg)
        return {'valid': False, 'errors': [msg], 'checked_indices': [], 'audited_fine_checks': {}, 'audited_deferrals': {}}
    elif isinstance(deferrals_raw, Mapping):
        deferrals = deferrals_raw
    else:
        msg = 'auto_fine_check_deferrals must be a mapping'
        if strict:
            raise FineCheckEvidenceError(msg)
        return {'valid': False, 'errors': [msg], 'checked_indices': [], 'audited_fine_checks': {}, 'audited_deferrals': {}}

    if frozen is None:
        input_path = root / 'optimization-input.json'
        if not input_path.is_file():
            msg = 'missing optimization-input.json for fine-check evidence audit'
            if strict:
                raise FineCheckEvidenceError(msg)
            return {'valid': False, 'errors': [msg], 'checked_indices': [], 'audited_fine_checks': {}, 'audited_deferrals': {}}
        try:
            frozen = json.loads(input_path.read_text(encoding='utf-8'))
        except Exception as exc:
            msg = f'corrupt optimization-input.json: {exc}'
            if strict:
                raise FineCheckEvidenceError(msg) from exc
            return {'valid': False, 'errors': [msg], 'checked_indices': [], 'audited_fine_checks': {}, 'audited_deferrals': {}}

    try:
        space, requirements, policy, expected_cids = _reconstruct_space_and_policy(
            frozen, allow_pre_4d_archive=allow_pre_4d_archive,
        )
        _check_frozen_matches_record(frozen, record)
    except Exception as exc:
        if strict:
            raise FineCheckEvidenceError(str(exc)) from exc
        return {
            'valid': False,
            'errors': [str(exc)],
            'checked_indices': [],
            'audited_fine_checks': {},
            'audited_deferrals': {},
            'audited_coarse_evidence': {},
        }

    errors.extend(
        _verify_proposal_sequence_and_counts(
            frozen,
            record,
            space,
            allow_incomplete_study=allow_incomplete_study,
            allow_pre_4d_archive=allow_pre_4d_archive,
        )
    )

    coarse_ev_by_idx, coarse_errors = _verify_coarse_history_rows(
        root, record, space, requirements, policy, expected_cids,
        allow_incomplete_study=allow_incomplete_study,
        allow_pre_4d_archive=allow_pre_4d_archive,
    )
    errors.extend(coarse_errors)

    history = record.get('history') or ()
    by_idx = {int(r['index']): r for r in history if isinstance(r, Mapping) and type(r.get('index')) is int}

    for key, entry in fine_checks.items():
        if not isinstance(key, str) or not key.isdigit():
            errors.append(f'invalid fine_checks key: {key!r}')
            continue
        idx = int(key)
        checked.append(idx)
        if not isinstance(entry, Mapping) or entry.get('design_index') != idx:
            errors.append(f'design {idx}: invalid fine_checks entry structure')
            continue
        row = by_idx.get(idx)
        if row is None or row.get('status') != 'completed' or idx not in coarse_ev_by_idx:
            errors.append(f'design {idx}: fine check references missing, failed, or invalid coarse design')
            continue
        rel_dir = entry.get('directory')
        if not isinstance(rel_dir, str) or not rel_dir:
            errors.append(f'design {idx}: missing fine_checks directory path')
            continue
        dir_rel = Path(rel_dir)
        if (
            dir_rel.is_absolute()
            or '..' in dir_rel.parts
            or len(dir_rel.parts) != 2
            or dir_rel.parts[0] != 'fine_checks'
            or not (dir_rel.parts[1] == f'design_{idx:04d}' or dir_rel.parts[1].startswith(f'design_{idx:04d}_'))
        ):
            errors.append(f'design {idx}: invalid or mismatched fine_checks directory {rel_dir!r}')
            continue
        fine_dir = root / dir_rel
        record_file = fine_dir / 'fine_check.json'
        if not fine_dir.is_dir() or not record_file.is_file():
            errors.append(f'design {idx}: missing fine-grid evidence file {rel_dir}/fine_check.json')
            continue
        try:
            raw_bytes = record_file.read_bytes()
            saved_sha = entry.get('record_sha256')
            if not isinstance(saved_sha, str) or len(saved_sha) != 64:
                raise FineCheckEvidenceError(f'design {idx}: missing or invalid record_sha256')
            if _sha256_bytes(raw_bytes) != saved_sha:
                raise FineCheckEvidenceError(
                    f'design {idx}: fine_check.json SHA-256 mismatch (concurrent tamper or corruption)'
                )
            fc_doc = json.loads(raw_bytes.decode('utf-8'))
            _audit_single_fine_check_dir(
                root=root,
                idx=idx,
                row=row,
                fine_dir=fine_dir,
                expected_rel_dir=rel_dir,
                fc_doc=fc_doc,
                space=space,
                requirements=requirements,
                policy=policy,
                expected_cids=expected_cids,
                raw_coarse_ev=coarse_ev_by_idx[idx],
                allow_pre_4d_archive=allow_pre_4d_archive,
            )
            # Bind optimization.json fine_checks[idx] strictly (exact match) to audited fine_check.json.
            for mkey in _FINE_CHECK_ENTRY_MIRROR_KEYS:
                if entry.get(mkey) != fc_doc.get(mkey):
                    raise FineCheckEvidenceError(
                        f'design {idx}: optimization.json fine_checks.{mkey} disagrees with audited fine_check.json'
                    )
            if allow_pre_4d_archive:
                if 'water_subcooling_margin' in fc_doc or 'water_subcooling_margin' in entry:
                    raise FineCheckEvidenceError(
                        f'design {idx}: pre-4d archive fine_checks entry must not carry water_subcooling_margin'
                    )
                if 'fine_dp_metric_tol' in fc_doc or 'fine_dp_metric_tol' in entry:
                    raise FineCheckEvidenceError(
                        f'design {idx}: pre-4d archive fine_checks entry must not carry fine_dp_metric_tol'
                    )
            else:
                if 'water_subcooling_margin' not in entry or entry.get('water_subcooling_margin') != fc_doc.get('water_subcooling_margin'):
                    raise FineCheckEvidenceError(
                        f'design {idx}: optimization.json fine_checks.water_subcooling_margin disagrees with audited fine_check.json'
                    )
            # Bind history[idx] mirror fields strictly (exact match) to audited fine_check.json.
            if row.get('point_verification_status') != fc_doc['point_verification_status']:
                raise FineCheckEvidenceError(
                    f'design {idx}: history.point_verification_status disagrees with audited fine_check.json'
                )
            if row.get('fine_check_directory') != fc_doc['directory']:
                raise FineCheckEvidenceError(
                    f'design {idx}: history.fine_check_directory disagrees with audited fine_check.json'
                )
            if row.get('fine_objectives') != fc_doc.get('fine_objectives'):
                raise FineCheckEvidenceError(
                    f'design {idx}: history.fine_objectives disagrees with audited fine_check.json'
                )
            fc_rnd = fc_doc['rounding']
            if row.get('rounded_x_decision') != fc_rnd.get('rounded_x_decision'):
                raise FineCheckEvidenceError(
                    f'design {idx}: history.rounded_x_decision disagrees with audited fine_check.json'
                )
            if row.get('rounded_params') != fc_rnd.get('rounded_params'):
                raise FineCheckEvidenceError(
                    f'design {idx}: history.rounded_params disagrees with audited fine_check.json'
                )
            if row.get('rounded_coarse_objectives') != fc_rnd.get('rounded_coarse_objectives'):
                raise FineCheckEvidenceError(
                    f'design {idx}: history.rounded_coarse_objectives disagrees with audited fine_check.json'
                )
            exp_du = fc_rnd['delta_U_fine'] if fc_rnd.get('delta_U_fine') is not None else fc_rnd.get('delta_U_coarse')
            exp_dr = fc_rnd['delta_R_fine'] if fc_rnd.get('delta_R_fine') is not None else fc_rnd.get('delta_R_coarse')
            if row.get('rounding_delta_U') != exp_du:
                raise FineCheckEvidenceError(
                    f'design {idx}: history.rounding_delta_U disagrees with audited fine_check.json'
                )
            if row.get('rounding_delta_R') != exp_dr:
                raise FineCheckEvidenceError(
                    f'design {idx}: history.rounding_delta_R disagrees with audited fine_check.json'
                )
            if row.get('fine_low_re_heat_share_max') != fc_doc['low_re_heat_share']['fine_max']:
                raise FineCheckEvidenceError(
                    f'design {idx}: history.fine_low_re_heat_share_max disagrees with audited fine_check.json'
                )
            audited_fine_checks[idx] = fc_doc
        except Exception as exc:
            errors.append(str(exc))

    # Audit every automatic water-subcooling deferral record on disk.
    for key, entry in deferrals.items():
        if not isinstance(key, str) or not key.isdigit():
            errors.append(f'invalid auto_fine_check_deferrals key: {key!r}')
            continue
        idx = int(key)
        if not isinstance(entry, Mapping) or entry.get('design_index') != idx:
            errors.append(f'design {idx}: invalid auto_fine_check_deferrals entry structure')
            continue
        row = by_idx.get(idx)
        if row is None or row.get('status') != 'completed' or idx not in coarse_ev_by_idx:
            errors.append(f'design {idx}: deferral references missing, failed, or invalid coarse design')
            continue
        rel_dir = entry.get('directory')
        if not isinstance(rel_dir, str) or not rel_dir:
            errors.append(f'design {idx}: missing deferral directory path')
            continue
        dir_rel = Path(rel_dir)
        if (
            dir_rel.is_absolute()
            or '..' in dir_rel.parts
            or len(dir_rel.parts) != 2
            or dir_rel.parts[0] != 'fine_checks'
            or not dir_rel.parts[1].startswith(f'deferral_design_{idx:04d}_')
        ):
            errors.append(f'design {idx}: invalid or mismatched deferral directory {rel_dir!r}')
            continue
        def_dir = root / dir_rel
        record_file = def_dir / 'deferral.json'
        if not def_dir.is_dir() or not record_file.is_file():
            errors.append(f'design {idx}: missing deferral evidence file {rel_dir}/deferral.json')
            continue
        try:
            raw_bytes = record_file.read_bytes()
            saved_sha = entry.get('record_sha256')
            if not isinstance(saved_sha, str) or len(saved_sha) != 64:
                raise FineCheckEvidenceError(f'design {idx}: deferral missing or invalid record_sha256')
            if _sha256_bytes(raw_bytes) != saved_sha:
                raise FineCheckEvidenceError(
                    f'design {idx}: deferral.json SHA-256 mismatch (concurrent tamper or corruption)'
                )
            def_doc = json.loads(raw_bytes.decode('utf-8'))
            _audit_single_deferral_dir(
                root=root,
                idx=idx,
                row=row,
                def_dir=def_dir,
                expected_rel_dir=rel_dir,
                def_doc=def_doc,
                space=space,
                requirements=requirements,
                policy=policy,
                expected_cids=expected_cids,
                raw_coarse_ev=coarse_ev_by_idx[idx],
                fine_checks={
                    str(k): {
                        **audited_fine_checks[k],
                        'published_revision': (fine_checks.get(str(k)) or {}).get('published_revision'),
                    }
                    for k in audited_fine_checks
                },
                enforce_prop_ceiling=_enforce_water_prop_ceiling(frozen, space),
                deferral_revision=(
                    entry.get('published_revision')
                    if type(entry.get('published_revision')) is int
                    else None
                ),
            )
            for mkey in _DEFERRAL_ENTRY_MIRROR_KEYS:
                if entry.get(mkey) != def_doc.get(mkey):
                    raise FineCheckEvidenceError(
                        f'design {idx}: optimization.json auto_fine_check_deferrals.{mkey} disagrees with audited deferral.json'
                    )
            if str(idx) in fine_checks:
                fc_entry = fine_checks[str(idx)]
                if not isinstance(fc_entry, Mapping) or fc_entry.get('trigger') != 'on_demand':
                    raise FineCheckEvidenceError(
                        f'design {idx}: deferred design cannot also have an automatic fine_checks entry'
                    )
                fc_rev = fc_entry.get('published_revision')
                def_rev = entry.get('published_revision')
                if type(fc_rev) is not int or type(def_rev) is not int or fc_rev <= def_rev:
                    raise FineCheckEvidenceError(
                        f'design {idx}: on-demand fine check revision ({fc_rev!r}) must follow deferral revision ({def_rev!r})'
                    )
            audited_deferrals[idx] = def_doc
        except Exception as exc:
            errors.append(str(exc))

    # Reject any unchecked history row claiming fine-check status or fine-check fields.
    for idx, row in by_idx.items():
        if row.get('status') != 'completed' or str(idx) in fine_checks:
            continue
        st = row.get('point_verification_status')
        if st is not None and st != 'pending_fine_check':
            errors.append(f'design {idx}: unchecked history row claims status {st!r}')
        for stray_key in ('fine_check_directory', 'fine_objectives', 'rounded_x_decision', 'rounded_params'):
            if row.get(stray_key) is not None:
                errors.append(f'design {idx}: unchecked history row carries unexpected {stray_key}')

    # Validate unique continuous revision sequence across fine_checks and auto_fine_check_deferrals (1..N).
    n_events = len(fine_checks) + len(deferrals)
    if 'recommendation_revision' in record or n_events > 0:
        rec_rev = record.get('recommendation_revision')
        if type(rec_rev) is not int or rec_rev != n_events:
            errors.append(
                f'optimization.json.recommendation_revision ({rec_rev!r}) must equal number of fine-check/deferral events ({n_events})'
            )
    if n_events > 0:
        pub_revs: list[int] = []
        for label_map, src_map in (('fine_checks', fine_checks), ('auto_fine_check_deferrals', deferrals)):
            for k_str, entry in src_map.items():
                if not isinstance(entry, Mapping):
                    continue
                pr = entry.get('published_revision')
                if type(pr) is not int or pr < 1 or pr > n_events:
                    errors.append(
                        f'design {k_str}: {label_map}.published_revision ({pr!r}) must be an integer in 1..{n_events}'
                    )
                else:
                    pub_revs.append(pr)
        if len(pub_revs) == n_events and set(pub_revs) != set(range(1, n_events + 1)):
            errors.append(
                f'published_revision values {sorted(pub_revs)!r} must form a unique continuous sequence 1..{n_events}'
            )

    # Validate study-wide automatic fine-check budget, normalized config, and tolerance consistency.
    fc_cfg_saved = record.get('fine_check_config')
    frozen_fc_raw = frozen.get('fine_check')
    if allow_pre_4d_archive and any(isinstance(c, Mapping) and 'fine_dp_metric_tol' in c for c in (fc_cfg_saved, frozen_fc_raw)):
        errors.append('pre-4d archive fine_check config must not carry fine_dp_metric_tol')
    try:
        norm_fc_cfg = normalize_fine_check_config(fc_cfg_saved) if fc_cfg_saved is not None else None
        frozen_fc_cfg = normalize_fine_check_config(frozen_fc_raw) if frozen_fc_raw is not None else None
    except Exception as exc:
        errors.append(f'invalid fine_check_config: {exc}')
        norm_fc_cfg = None
        frozen_fc_cfg = None
    if norm_fc_cfg is not None and frozen_fc_cfg is not None:
        tol_diff = norm_fc_cfg['fine_metric_tol'] != frozen_fc_cfg['fine_metric_tol']
        dp_diff = (not allow_pre_4d_archive) and (norm_fc_cfg['fine_dp_metric_tol'] != frozen_fc_cfg['fine_dp_metric_tol'])
        if tol_diff or dp_diff:
            errors.append('fine_check_config tolerances disagree with frozen optimization-input.json fine_check')
    eff_tol_cfg = norm_fc_cfg if norm_fc_cfg is not None else frozen_fc_cfg
    seen_point_tols: set[tuple[float, float | None]] = set()
    for idx, fc_doc in audited_fine_checks.items():
        pt_tol = float(fc_doc['fine_metric_tol'])
        pt_dp = None if allow_pre_4d_archive else float(fc_doc['fine_dp_metric_tol'])
        if eff_tol_cfg is not None:
            if pt_tol != float(eff_tol_cfg['fine_metric_tol']) or (
                not allow_pre_4d_archive and pt_dp != float(eff_tol_cfg['fine_dp_metric_tol'])
            ):
                errors.append(f'design {idx}: fine_check.json tolerances disagree with study fine_check_config')
        else:
            seen_point_tols.add((pt_tol, pt_dp))
    if eff_tol_cfg is None and len(seen_point_tols) > 1:
        errors.append('committed fine_checks disagree on fine-check tolerances')
    auto_attempted, _auto_flips, allowed_total, _max_checks = _auto_budget_state(record, norm_fc_cfg)
    if auto_attempted > allowed_total or auto_attempted > MAX_AUTO_FINE_CHECKS:
        errors.append(
            f'automatic fine checks attempted ({auto_attempted}) exceeds study-wide budget '
            f'(allowed={allowed_total}, cap={MAX_AUTO_FINE_CHECKS})'
        )

    # Validate top-level recommendation summary fields directly from audited per-point evidence.
    rec_summary: dict[str, Any] | None = None
    if not errors:
        try:
            eff_fc_cfg = norm_fc_cfg if norm_fc_cfg is not None else (
                normalize_fine_check_config(frozen.get('fine_check')) if frozen.get('fine_check') is not None else None
            )
            audited_history: list[dict[str, Any]] = []
            for row in history:
                if not isinstance(row, Mapping):
                    continue
                row_copy = dict(row)
                idx = row_copy.get('index')
                if row_copy.get('status') == 'completed' and type(idx) is int and idx in coarse_ev_by_idx:
                    row_copy['objectives'] = coarse_ev_by_idx[idx]['objectives']
                    if idx in audited_fine_checks:
                        row_copy['fine_objectives'] = audited_fine_checks[idx].get('fine_objectives')
                        row_copy['point_verification_status'] = audited_fine_checks[idx]['point_verification_status']
                audited_history.append(row_copy)
            audited_record = {
                **dict(record),
                'history': audited_history,
                'fine_checks': {str(k): v for k, v in audited_fine_checks.items()},
                'auto_fine_check_deferrals': {str(k): v for k, v in audited_deferrals.items()},
                'fine_check_config': eff_fc_cfg,
            }
            rec_summary = expected_study_recommendation_summary(audited_record, fine_check_config=eff_fc_cfg)
            for top_key in (
                'verification_coverage',
                'recommendation_track',
                'recommendation_label_zh',
                'coarse_pareto_indices',
                'formal_coarse_pareto_indices',
                'exploration_coarse_pareto_indices',
                'verified_pareto_indices',
                'formal_verified_pareto_indices',
                'exploration_verified_pareto_indices',
                'recommended_indices',
            ):
                if top_key in record and record.get(top_key) != rec_summary[top_key]:
                    errors.append(
                        f'optimization.json.{top_key} ({record.get(top_key)!r}) disagrees with audited evidence '
                        f'({rec_summary[top_key]!r})'
                    )
            if isinstance(record.get('fine_check_summary'), Mapping):
                saved_fcs = record['fine_check_summary']
                exp_fcs = rec_summary['fine_check_summary']
                for skey in (
                    'enabled',
                    'auto_budget_target',
                    'auto_budget_max',
                    'auto_checks_attempted',
                    'auto_fine_checks_attempted',
                    'auto_deferrals_count',
                    'auto_deferred_indices',
                    'on_demand_checks_attempted',
                    'total_checked',
                    'counts_by_status',
                    'auto_checked_indices',
                    'on_demand_checked_indices',
                ):
                    if skey in saved_fcs and saved_fcs[skey] != exp_fcs[skey]:
                        errors.append(
                            f'optimization.json.fine_check_summary.{skey} disagrees with audited evidence'
                        )
        except Exception as exc:
            errors.append(str(exc))

    if errors and strict:
        raise FineCheckEvidenceError('; '.join(errors))
    audited_coarse_water_margins = {
        idx: _annotate_water_margin_stage(ev['water_subcooling_margin'], 'raw_coarse')
        for idx, ev in coarse_ev_by_idx.items()
    }
    return {
        'valid': not errors,
        'errors': errors,
        'checked_indices': sorted(checked),
        'audited_fine_checks': audited_fine_checks,
        'audited_deferrals': audited_deferrals,
        'audited_coarse_evidence': coarse_ev_by_idx,
        'audited_coarse_water_margins': audited_coarse_water_margins,
        'recommendation_summary': rec_summary,
    }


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


def _snapshot_study_readonly_to_staging(source_dir: Path, destination_dir: Path) -> tuple[Path, Path]:
    """Copy a saved study read-only into a sibling staging dir without writing to source_dir.

    Verifies that optimization-input.json and optimization.json bytes do not change across the
    copy so the staged snapshot is consistent, and never creates destination_dir until publish.
    """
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
    """Atomically publish a staged output_dir study after a final cancellation check."""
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
    fine_dp_metric_tol: float = FINE_DP_METRIC_TOL,
    trigger: str,
    control: RunControl,
    workers: int | None,
    on_update=None,
    pause_check=None,
    allow_water_subcooling_deferral: bool = False,
    water_pairs: Sequence[tuple[str, str]] = (),
    water_tier_subcool_K: float = FINE_CHECK_WATER_SUBCOOLING_TIER_K,
    water_tier_prop_bias_K: float = FINE_CHECK_WATER_PROP_BIAS_FLOOR_K,
    water_bias_source_indices: Sequence[int] = (),
    enforce_water_prop_ceiling: bool | None = None,
) -> tuple[Path, dict[str, Any], str, bool]:
    """Run one single-point fine check with manufacturable rounding in an isolated staging directory.

    Returns ``(staging_dir, record_dict, record_sha256, is_deferred)``.
    """
    control.check_cancelled()
    _check_pause(pause_check, study_dir)
    coarse_dir = study_dir / row['directory']
    raw_coarse_inputs = space.build_condition_configs(row['x_decision'])
    raw_coarse_ev = _load_batch_evidence(
        coarse_dir, requirements, expected_cids, policy,
        label=f'coarse design {design_index}',
        expected_grid=space.coarse_grid,
        expected_fixed_port_x_cells=space.base_config.flags.fixed_port_x_cells,
        expected_inputs=raw_coarse_inputs,
        water_margin_mode='require',
    )

    rounding = round_parametric_design(space, row['x_decision'])
    fine_root = study_dir / 'fine_checks'
    fine_root.mkdir(parents=True, exist_ok=True)
    run_tag = uuid4().hex[:12]
    staging_dir = fine_root / f'.staging_design_{design_index:04d}_{run_tag}'
    rc_staging_dir = fine_root / f'.staging_coarse_{design_index:04d}_{run_tag}'
    final_rel_dir = f'fine_checks/design_{design_index:04d}_{run_tag}'
    started = perf_counter()

    try:
        control.check_cancelled()
        _check_pause(pause_check, study_dir)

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
                'fine_dp_metric_tol': float(fine_dp_metric_tol),
                'policy': deepcopy(policy),
                'rounding': rounding_record,
                'low_re_heat_share': _build_low_re_record(raw_coarse_ev, None, None),
                'water_subcooling_margin': _build_water_subcooling_record(raw_coarse_ev, None, None),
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
            return staging_dir, fc_record, record_sha, False

        rounded_x = rounding['rounded_x_decision']
        assert rounded_x is not None
        rounded_space = _space_with_rounded_ports(space, rounding)
        worker_count = condition_worker_count(workers, len(expected_cids), control)

        if rounding['same_as_raw']:
            rounded_coarse_ev = raw_coarse_ev
            coarse_rounded_rel_dir = str(row['directory'])
        else:
            rounded_coarse_inputs = rounded_space.build_condition_configs(rounded_x)
            batch_extra = {'pause_check': pause_check} if pause_check is not None else {}
            evaluate_compact_condition_batch(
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
                collect_water_subcooling_margin=True,
                on_update=on_update,
                **batch_extra,
            )
            control.check_cancelled()
            _check_pause(pause_check, study_dir)
            rounded_coarse_ev = _load_batch_evidence(
                rc_staging_dir, requirements, expected_cids, policy,
                label=f'rounded coarse design {design_index}',
                expected_grid=space.coarse_grid,
                expected_fixed_port_x_cells=space.base_config.flags.fixed_port_x_cells,
                expected_inputs=rounded_coarse_inputs,
                require_completed_batch=True,
                water_margin_mode='require',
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
                'fine_dp_metric_tol': float(fine_dp_metric_tol),
                'policy': deepcopy(policy),
                'rounding': rounding_record,
                'low_re_heat_share': _build_low_re_record(raw_coarse_ev, rounded_coarse_ev, None),
                'water_subcooling_margin': _build_water_subcooling_record(raw_coarse_ev, rounded_coarse_ev, None),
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
            return staging_dir, fc_record, record_sha, False

        # Priority (c): clean rounded_coarse on a Tier-1 water candidate that drops below active Tier-1 bounds.
        if allow_water_subcooling_deferral and water_pairs:
            enforce_prop = (not resolve_preparation_extrap_allow(space.base_config)
                            if enforce_water_prop_ceiling is None else bool(enforce_water_prop_ceiling))
            prop_upper_K = _water_prop_upper_K()
            t_kw = dict(b_subcool_K=float(water_tier_subcool_K), b_prop_K=float(water_tier_prop_bias_K),
                        prop_upper_K=prop_upper_K, enforce_prop_ceiling=enforce_prop)
            raw_is_t1, _, raw_min_margin, raw_max_tmax = _water_tier_metrics(raw_coarse_ev.get('water_subcooling_margin'), water_pairs, **t_kw)
            rc_is_t1, _, rc_min_margin, rc_max_tmax = _water_tier_metrics(rounded_coarse_ev.get('water_subcooling_margin'), water_pairs, **t_kw)
            if raw_is_t1 and not rc_is_t1:
                def_final_rel_dir = f'fine_checks/deferral_design_{design_index:04d}_{run_tag}'
                def_rc_rel_dir = (
                    str(row['directory'])
                    if rounding['same_as_raw']
                    else f'{def_final_rel_dir}/coarse_rounded'
                )
                staging_dir.mkdir(parents=True, exist_ok=False)
                if not rounding['same_as_raw']:
                    os.replace(rc_staging_dir, staging_dir / 'coarse_rounded')
                elapsed_s = perf_counter() - started
                def_rounding_record = {
                    **rounding,
                    'coarse_rounded_directory': def_rc_rel_dir,
                    'raw_coarse_objectives': deepcopy(raw_coarse_ev['objectives']),
                    'rounded_coarse_objectives': deepcopy(rounded_coarse_ev['objectives']),
                    'fine_objectives': None,
                    'delta_U_coarse': delta_u_c,
                    'delta_R_coarse': delta_r_c,
                    'delta_U_fine': None,
                    'delta_R_fine': None,
                }
                def_record: dict[str, Any] = {
                    'format': DEFERRAL_FORMAT,
                    'design_index': design_index,
                    'trigger': 'automatic',
                    'directory': def_final_rel_dir,
                    'record_file': f'{def_final_rel_dir}/deferral.json',
                    'reason': 'rounded_coarse_water_subcooling_below_tier',
                    'tier_threshold_K': float(water_tier_subcool_K),
                    'water_prop_upper_K': float(prop_upper_K) if enforce_prop else None,
                    'water_tmax_bias_K': float(water_tier_prop_bias_K) if enforce_prop else None,
                    'bias_source_indices': sorted(int(v) for v in water_bias_source_indices),
                    'raw_coarse_min_margin_lo_K': float(raw_min_margin) if raw_min_margin is not None else None,
                    'rounded_coarse_min_margin_lo_K': (
                        float(rc_min_margin) if rc_min_margin is not None else None
                    ),
                    'raw_coarse_max_tmax_K': float(raw_max_tmax) if raw_max_tmax is not None else None,
                    'rounded_coarse_max_tmax_K': float(rc_max_tmax) if rc_max_tmax is not None else None,
                    'coarse_grid': list(space.coarse_grid),
                    'coarse_fixed_port_x_cells': (
                        list(space.base_config.flags.fixed_port_x_cells)
                        if space.base_config.flags.fixed_port_x_cells is not None
                        else None
                    ),
                    'policy': deepcopy(policy),
                    'rounding': def_rounding_record,
                    'water_subcooling_margin': _build_water_subcooling_record(raw_coarse_ev, rounded_coarse_ev, None),
                    'raw_coarse_summary': raw_coarse_ev['stage_summary'],
                    'coarse_summary': rounded_coarse_ev['stage_summary'],
                    'elapsed_s': float(elapsed_s),
                }
                payload_text = json.dumps(def_record, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
                record_path = staging_dir / 'deferral.json'
                write_text(record_path, payload_text)
                record_sha = _sha256_file(record_path)
                return staging_dir, def_record, record_sha, True

        fine_inputs = build_fine_condition_configs(rounded_space, rounded_x, fine_grid, fine_fixed_port_x_cells)
        control.check_cancelled()
        _check_pause(pause_check, study_dir)
        batch_extra = {'pause_check': pause_check} if pause_check is not None else {}
        evaluate_compact_condition_batch(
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
            collect_water_subcooling_margin=True,
            on_update=on_update,
            **batch_extra,
        )
        control.check_cancelled()
        _check_pause(pause_check, study_dir)
        if not rounding['same_as_raw']:
            os.replace(rc_staging_dir, staging_dir / 'coarse_rounded')
        elapsed_s = perf_counter() - started

        fine_ev = _load_batch_evidence(
            staging_dir, requirements, expected_cids, policy,
            label=f'fine design {design_index}',
            expected_grid=fine_grid,
            expected_fixed_port_x_cells=fine_fixed_port_x_cells,
            expected_inputs=fine_inputs,
            require_completed_batch=True,
            water_margin_mode='require',
        )
        verdict = _evaluate_fine_vs_coarse(
            rounded_coarse_ev, fine_ev, fine_metric_tol=fine_metric_tol, fine_dp_metric_tol=fine_dp_metric_tol,
        )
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
            'fine_dp_metric_tol': float(fine_dp_metric_tol),
            'policy': deepcopy(policy),
            'rounding': rounding_record,
            'low_re_heat_share': _build_low_re_record(raw_coarse_ev, rounded_coarse_ev, fine_ev),
            'water_subcooling_margin': _build_water_subcooling_record(raw_coarse_ev, rounded_coarse_ev, fine_ev),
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
        return staging_dir, fc_record, record_sha, False
    except PausedRun as exc:
        shutil.rmtree(rc_staging_dir, ignore_errors=True)
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise PausedRun(study_dir / 'optimization.json') from exc
    except BaseException:
        shutil.rmtree(rc_staging_dir, ignore_errors=True)
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def _check_study_tolerance_consistency(
    record: Mapping[str, Any],
    frozen: Mapping[str, Any],
    *,
    req_tol: float,
    req_dp_tol: float,
) -> None:
    """Reject a fine-check request whose tolerances differ from the study's stored config or committed checks."""
    raw_stored = record.get('fine_check_config')
    if raw_stored is None:
        raw_stored = frozen.get('fine_check')
    stored_cfg = normalize_fine_check_config(raw_stored) if raw_stored is not None else None
    if stored_cfg is not None:
        s_tol, s_dp = float(stored_cfg['fine_metric_tol']), float(stored_cfg['fine_dp_metric_tol'])
        if s_tol != req_tol or s_dp != req_dp_tol:
            raise FineCheckBudgetConflictError(
                f'study already has stored fine-check tolerances (fine_metric_tol={s_tol}, '
                f'fine_dp_metric_tol={s_dp}); requested ({req_tol}, {req_dp_tol}) differs; '
                f'a new study is needed for a different tolerance'
            )
    for key, entry in (record.get('fine_checks') or {}).items():
        if not isinstance(entry, Mapping):
            continue
        e_tol = entry.get('fine_metric_tol')
        e_dp = entry.get('fine_dp_metric_tol')
        if e_tol != req_tol or e_dp != req_dp_tol:
            raise FineCheckBudgetConflictError(
                f'study already has a committed fine check (design {key}) with stored tolerances '
                f'(fine_metric_tol={e_tol}, fine_dp_metric_tol={e_dp}); requested ({req_tol}, {req_dp_tol}) '
                f'differs; a new study is needed for a different tolerance'
            )


def _preflight_study_tolerance_conflict(
    source_dir: Path,
    src_frozen: Any,
    *,
    req_tol: float,
    req_dp_tol: float,
) -> None:
    """Fail fast read-only on tolerance conflict before staging, parent mkdir, or locking."""
    if not isinstance(src_frozen, Mapping):
        return
    src_report_path = source_dir / 'optimization.json'
    if not src_report_path.is_file():
        return
    try:
        src_record = json.loads(src_report_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return
    if not isinstance(src_record, Mapping) or src_record.get('status') != 'completed':
        return
    try:
        _check_study_tolerance_consistency(src_record, src_frozen, req_tol=req_tol, req_dp_tol=req_dp_tol)
    except FineCheckBudgetConflictError:
        raise
    except ValueError:
        return


def _commit_staged_fine_check(
    study_dir: Path,
    design_index: int,
    staging_dir: Path,
    fc_record: dict[str, Any],
    record_sha: str,
    *,
    base_fingerprint: str,
    expected_revision: int | None = None,
    control: RunControl = RunControl(),
    pause_check=None,
    budget_cfg: Mapping[str, Any] | None = None,
    time_to_first_verified_s: float | None = None,
    auto_fine_check_elapsed_s: float | None = None,
) -> dict[str, Any]:
    """Commit one staged fine-check result under exclusive lock with full disk re-verification."""
    input_path = study_dir / 'optimization-input.json'
    report_path = study_dir / 'optimization.json'
    final_rel = Path(str(fc_record['directory']))
    final_dir = study_dir / final_rel

    try:
        with _acquire_study_lock(study_dir):
            control.check_cancelled()
            _check_pause(pause_check, study_dir)
            if not input_path.is_file() or not report_path.is_file():
                raise FineCheckEvidenceError('study files disappeared before fine-check commit')
            try:
                frozen = json.loads(input_path.read_text(encoding='utf-8'))
                latest_record = json.loads(report_path.read_text(encoding='utf-8'))
            except Exception as exc:
                raise FineCheckEvidenceError(f'corrupt study JSON during fine-check commit: {exc}') from exc
            if not isinstance(latest_record, dict):
                raise FineCheckEvidenceError('optimization.json must be a JSON object')
            if latest_record.get('status') != 'completed':
                raise ValueError(
                    f'fine checks require a completed parametric study, got status={latest_record.get("status")!r}'
                )

            # Reject any concurrent tamper of frozen inputs or coarse history.
            current_fp = _study_coarse_fingerprint(input_path, latest_record)
            if current_fp != base_fingerprint:
                raise FineCheckEvidenceError(
                    'concurrent tamper detected in optimization-input.json or coarse history before fine-check commit'
                )

            # Audit all coarse rows and existing committed fine checks before publishing.
            audit_fine_check_evidence(study_dir, latest_record, frozen=frozen, strict=True)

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
            if str(design_index) in existing_checks:
                raise StaleRecommendationError(
                    f'design {design_index} already has a committed fine check at revision {current_rev}'
                )

            _check_study_tolerance_consistency(
                latest_record,
                frozen,
                req_tol=float(fc_record['fine_metric_tol']),
                req_dp_tol=float(fc_record['fine_dp_metric_tol']),
            )
            # Enforce study-wide automatic budget and on-disk config consistency under lock before publishing.
            if fc_record.get('trigger') == 'automatic':
                on_disk_cfg_raw = latest_record.get('fine_check_config')
                on_disk_cfg = normalize_fine_check_config(on_disk_cfg_raw) if on_disk_cfg_raw is not None else None
                if budget_cfg is not None:
                    expected_cfg = normalize_fine_check_config(budget_cfg)
                    if on_disk_cfg is not None and on_disk_cfg != expected_cfg:
                        raise StaleRecommendationError(
                            'fine_check_config changed concurrently before automatic fine-check commit'
                        )
                eff_budget_cfg = on_disk_cfg if on_disk_cfg is not None else budget_cfg
                auto_attempted, _auto_flips, allowed_total, _max_checks = _auto_budget_state(
                    latest_record, eff_budget_cfg,
                )
                if auto_attempted >= allowed_total or auto_attempted >= MAX_AUTO_FINE_CHECKS:
                    raise StaleRecommendationError(
                        f'study-wide automatic fine-check budget already exhausted '
                        f'({auto_attempted}/{allowed_total}, cap={MAX_AUTO_FINE_CHECKS})'
                    )

            # Re-verify staged evidence from disk against frozen inputs and coarse batch before publish.
            space, requirements, policy, expected_cids = _reconstruct_space_and_policy(
                frozen, check_runtime_extrap_drift=True,
            )
            row = latest_record['history'][design_index]
            raw_coarse_inputs = space.build_condition_configs(row['x_decision'])
            raw_coarse_ev = _load_batch_evidence(
                study_dir / row['directory'], requirements, expected_cids, policy,
                label=f'coarse design {design_index}',
                expected_grid=space.coarse_grid,
                expected_fixed_port_x_cells=space.base_config.flags.fixed_port_x_cells,
                expected_inputs=raw_coarse_inputs,
                water_margin_mode='require',
            )
            staged_record_path = staging_dir / 'fine_check.json'
            if not staged_record_path.is_file():
                raise FineCheckEvidenceError(f'design {design_index}: staged fine_check.json disappeared')
            staged_bytes = staged_record_path.read_bytes()
            if _sha256_bytes(staged_bytes) != record_sha:
                raise FineCheckEvidenceError(f'design {design_index}: staged fine_check.json SHA mismatch')
            staged_doc = json.loads(staged_bytes.decode('utf-8'))
            _audit_single_fine_check_dir(
                root=study_dir,
                idx=design_index,
                row=row,
                fine_dir=staging_dir,
                expected_rel_dir=str(fc_record['directory']),
                fc_doc=staged_doc,
                space=space,
                requirements=requirements,
                policy=policy,
                expected_cids=expected_cids,
                raw_coarse_ev=raw_coarse_ev,
            )

            # Final cancellation/pause check inside the exclusive lock immediately before atomic commit.
            control.check_cancelled()
            _check_pause(pause_check, study_dir)

            new_rev = current_rev + 1
            summary_entry = {
                'design_index': design_index,
                'trigger': staged_doc['trigger'],
                'directory': staged_doc['directory'],
                'record_file': staged_doc['record_file'],
                'record_sha256': record_sha,
                'coarse_grid': staged_doc['coarse_grid'],
                'fine_grid': staged_doc['fine_grid'],
                'fine_fixed_port_x_cells': staged_doc['fine_fixed_port_x_cells'],
                'fine_metric_tol': staged_doc['fine_metric_tol'],
                'fine_dp_metric_tol': staged_doc['fine_dp_metric_tol'],
                'rounding': staged_doc['rounding'],
                'low_re_heat_share': staged_doc['low_re_heat_share'],
                'water_subcooling_margin': staged_doc['water_subcooling_margin'],
                'point_verification_status': staged_doc['point_verification_status'],
                'failure_kind': staged_doc['failure_kind'],
                'flip_reasons': staged_doc['flip_reasons'],
                'comparison': staged_doc['comparison'],
                'diagnostic_comparison': staged_doc['diagnostic_comparison'],
                'raw_coarse_summary': staged_doc['raw_coarse_summary'],
                'coarse_summary': staged_doc['coarse_summary'],
                'fine_summary': staged_doc['fine_summary'],
                'fine_objectives': staged_doc['fine_objectives'],
                'fine_constraint_checks': staged_doc['fine_constraint_checks'],
                'elapsed_s': staged_doc['elapsed_s'],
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
            payload_text = json.dumps(latest_record, ensure_ascii=False, allow_nan=False, indent=2) + '\n'

            # Move unique-named staging directory into place, then atomically replace optimization.json.
            # If writing optimization.json fails, remove the newly moved directory so retry is clean.
            os.replace(staging_dir, final_dir)
            try:
                write_text(report_path, payload_text)
            except BaseException:
                shutil.rmtree(final_dir, ignore_errors=True)
                raise
            return latest_record
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def _select_next_auto_candidate(
    rec: Mapping[str, Any],
    space: ParametricSpace,
    *,
    k_fine: int,
    objective_mode: str,
    verified_water_margins: Mapping[int, Mapping[str, Any] | None] | None = None,
    enforce_water_prop_ceiling: bool | None = None,
) -> tuple[int | None, bool]:
    """Select the next automatic fine-check design index and report whether another Tier-1 candidate remains."""
    history = rec.get('history') or ()
    fine_checks = rec.get('fine_checks') or {}
    deferrals = rec.get('auto_fine_check_deferrals') or {}
    deferred_set = {int(k) for k in deferrals.keys() if isinstance(k, str) and k.isdigit()}
    water_pairs = _study_water_pairs(space)
    enforce_prop = (
        not resolve_preparation_extrap_allow(space.base_config)
        if enforce_water_prop_ceiling is None
        else bool(enforce_water_prop_ceiling)
    )
    prop_upper_K = _water_prop_upper_K() if water_pairs else 0.0
    b_subcool_K, b_prop_K, _ = _effective_water_tier_thresholds(fine_checks, water_pairs)
    by_idx = {
        int(row['index']): row
        for row in history
        if isinstance(row, Mapping) and 'index' in row
    }

    f_active: list[int] = []
    f_passed_set: set[int] = set()
    f_pending = 0
    e_active: list[int] = []
    e_passed_set: set[int] = set()

    for row in history:
        if not isinstance(row, Mapping) or row.get('status') != 'completed' or not bool(row.get('feasible')):
            continue
        idx = int(row['index'])
        st = str((fine_checks.get(str(idx)) or {}).get('point_verification_status', 'pending_fine_check'))
        is_formal = bool(row.get('coarse_formal_eligible'))
        is_expl = bool(row.get('coarse_exploration_eligible')) and not is_formal
        if is_formal:
            if st == 'passed_formal':
                f_passed_set.add(idx)
                f_active.append(idx)
            elif st == 'pending_fine_check':
                f_pending += 1
                f_active.append(idx)
        elif is_expl:
            if st == 'passed_exploration':
                e_passed_set.add(idx)
                e_active.append(idx)
            elif st == 'pending_fine_check':
                e_active.append(idx)

    def _pick_from_pool(pool_active: list[int], passed_set: set[int]) -> tuple[int | None, bool]:
        if len(passed_set) >= k_fine:
            return None, False
        if not water_pairs:
            reps = select_representative_points(history, pool_active, objective_mode=objective_mode, k_target=k_fine)
            for idx in reps:
                if str(idx) not in fine_checks:
                    return idx, False
            return None, False

        pool_rows = [by_idx[i] for i in sorted(set(pool_active)) if i in by_idx]
        if not pool_rows:
            return None, False
        y_mat = _objective_matrix(pool_rows, objective_mode, use_fine=False)
        front_mask = _pareto_mask_max(y_mat)
        front_indices = [int(r['index']) for r, keep in zip(pool_rows, front_mask) if keep]
        if not front_indices:
            return None, False

        raw_headroom_by_idx: dict[int, float | None] = {}
        tier1_passed: set[int] = set()
        tier1_unchecked: list[int] = []
        tier2_passed: set[int] = set()
        tier2_unchecked: list[int] = []
        for idx in front_indices:
            wm_source = (
                verified_water_margins[idx]
                if verified_water_margins is not None and idx in verified_water_margins
                else by_idx[idx].get('water_subcooling_margin')
            )
            is_tier1, headroom, _m_min, _t_max = _water_tier_metrics(
                wm_source,
                water_pairs,
                b_subcool_K=b_subcool_K,
                b_prop_K=b_prop_K,
                prop_upper_K=prop_upper_K,
                enforce_prop_ceiling=enforce_prop,
            )
            raw_headroom_by_idx[idx] = headroom
            if idx in passed_set:
                if is_tier1:
                    tier1_passed.add(idx)
                else:
                    tier2_passed.add(idx)
            elif str(idx) not in fine_checks and idx not in deferred_set:
                if is_tier1:
                    tier1_unchecked.append(idx)
                else:
                    tier2_unchecked.append(idx)

        if tier1_unchecked:
            tier1_rank_pool = sorted(tier1_passed | set(tier1_unchecked))
            reps = select_representative_points(
                history, tier1_rank_pool, objective_mode=objective_mode, k_target=k_fine,
            )
            for idx in reps:
                if str(idx) not in fine_checks and idx not in deferred_set:
                    remaining = [i for i in tier1_unchecked if i != idx]
                    has_other = False
                    if remaining:
                        next_pool = sorted(tier1_passed | set(remaining))
                        next_reps = select_representative_points(
                            history, next_pool, objective_mode=objective_mode, k_target=k_fine,
                        )
                        has_other = any(
                            str(i) not in fine_checks and i not in deferred_set and i != idx
                            for i in next_reps
                        )
                    return idx, has_other
            return None, False

        if tier1_passed:
            return None, False

        if tier2_unchecked:
            # Group all non-deferred Tier-2 front members (retaining already-passed Tier-2 points)
            # by priority: worst predicted headroom descending first, missing water data strictly last.
            # Within the highest-priority group with unchecked members, rank representatives with
            # actual remaining K_target = k_fine - higher_passed so PR 4c representative order holds on ties.
            groups: dict[tuple[int, float], list[int]] = {}
            for idx in sorted(tier2_passed | set(tier2_unchecked)):
                hr = raw_headroom_by_idx[idx]
                gkey = (0, -float(hr)) if hr is not None else (1, 0.0)
                groups.setdefault(gkey, []).append(idx)
            higher_passed = 0
            for gkey in sorted(groups.keys()):
                g_members = groups[gkey]
                g_unchecked = [i for i in g_members if i not in tier2_passed]
                if not g_unchecked:
                    higher_passed += len(g_members)
                    continue
                k_rem = k_fine - higher_passed
                if k_rem <= 0:
                    return None, False
                reps = select_representative_points(
                    history, g_members, objective_mode=objective_mode, k_target=k_rem,
                )
                for idx in reps:
                    if str(idx) not in fine_checks and idx not in deferred_set:
                        return idx, False
                # No new representative remains in this priority group (e.g., an unchecked point shares
                # the same deduplicated (U, R) with an already-passed member of this group). Subtract
                # only the actual passed count from this group and continue to lower-priority groups.
                higher_passed += sum(1 for i in g_members if i in tier2_passed)
                continue
            return None, False
        return None, False

    if f_active:
        cand, has_other = _pick_from_pool(f_active, f_passed_set)
        if cand is not None:
            return cand, has_other
        if f_passed_set or f_pending > 0:
            return None, False

    if not f_passed_set and f_pending == 0 and e_active:
        return _pick_from_pool(e_active, e_passed_set)
    return None, False


def _commit_staged_deferral(
    study_dir: Path,
    design_index: int,
    staging_dir: Path,
    def_record: dict[str, Any],
    record_sha: str,
    *,
    base_fingerprint: str,
    expected_revision: int | None = None,
    control: RunControl = RunControl(),
    pause_check=None,
    budget_cfg: Mapping[str, Any] | None = None,
    auto_fine_check_elapsed_s: float | None = None,
) -> dict[str, Any]:
    """Commit one staged automatic water-subcooling deferral under exclusive lock."""
    input_path = study_dir / 'optimization-input.json'
    report_path = study_dir / 'optimization.json'
    final_rel = Path(str(def_record['directory']))
    final_dir = study_dir / final_rel

    try:
        with _acquire_study_lock(study_dir):
            control.check_cancelled()
            _check_pause(pause_check, study_dir)
            if not input_path.is_file() or not report_path.is_file():
                raise FineCheckEvidenceError('study files disappeared before deferral commit')
            try:
                frozen = json.loads(input_path.read_text(encoding='utf-8'))
                latest_record = json.loads(report_path.read_text(encoding='utf-8'))
            except Exception as exc:
                raise FineCheckEvidenceError(f'corrupt study JSON during deferral commit: {exc}') from exc
            if not isinstance(latest_record, dict):
                raise FineCheckEvidenceError('optimization.json must be a JSON object')
            if latest_record.get('status') != 'completed':
                raise ValueError(
                    f'fine checks require a completed parametric study, got status={latest_record.get("status")!r}'
                )

            current_fp = _study_coarse_fingerprint(input_path, latest_record)
            if current_fp != base_fingerprint:
                raise FineCheckEvidenceError(
                    'concurrent tamper detected in optimization-input.json or coarse history before deferral commit'
                )

            audit_fine_check_evidence(study_dir, latest_record, frozen=frozen, strict=True)

            current_rev = int(latest_record.get('recommendation_revision', 0))
            if expected_revision is not None and current_rev != expected_revision:
                raise StaleRecommendationError(
                    f'late deferral for design {design_index} expected revision {expected_revision}, '
                    f'but study is already at newer revision {current_rev}'
                )
            existing_checks = latest_record.get('fine_checks')
            if not isinstance(existing_checks, dict):
                existing_checks = {}
                latest_record['fine_checks'] = existing_checks
            existing_deferrals = latest_record.get('auto_fine_check_deferrals')
            if not isinstance(existing_deferrals, dict):
                existing_deferrals = {}
                latest_record['auto_fine_check_deferrals'] = existing_deferrals
            if str(design_index) in existing_checks or str(design_index) in existing_deferrals:
                raise StaleRecommendationError(
                    f'design {design_index} already has a committed fine check or deferral at revision {current_rev}'
                )

            on_disk_cfg_raw = latest_record.get('fine_check_config')
            on_disk_cfg = normalize_fine_check_config(on_disk_cfg_raw) if on_disk_cfg_raw is not None else None
            if budget_cfg is not None:
                expected_cfg = normalize_fine_check_config(budget_cfg)
                if on_disk_cfg is not None and on_disk_cfg != expected_cfg:
                    raise StaleRecommendationError(
                        'fine_check_config changed concurrently before automatic deferral commit'
                    )
            eff_budget_cfg = on_disk_cfg if on_disk_cfg is not None else budget_cfg
            auto_attempted, _auto_flips, allowed_total, _max_checks = _auto_budget_state(
                latest_record, eff_budget_cfg,
            )
            if auto_attempted + 1 >= allowed_total or auto_attempted + 1 >= MAX_AUTO_FINE_CHECKS:
                raise StaleRecommendationError(
                    f'cannot defer design {design_index} on the last remaining automatic slot '
                    f'({auto_attempted + 1}/{allowed_total}, cap={MAX_AUTO_FINE_CHECKS})'
                )

            space, requirements, policy, expected_cids = _reconstruct_space_and_policy(frozen)
            k_fine = int(eff_budget_cfg['k_fine']) if isinstance(eff_budget_cfg, Mapping) else DEFAULT_K_FINE
            sel_idx, has_other_tier1 = _select_next_auto_candidate(
                latest_record,
                space,
                k_fine=k_fine,
                objective_mode=str(latest_record.get('objective_mode', 'pareto_q_dp')),
            )
            if sel_idx != design_index or not has_other_tier1:
                raise StaleRecommendationError(
                    f'design {design_index} is no longer eligible for water-subcooling deferral at revision {current_rev}'
                )

            row = latest_record['history'][design_index]
            raw_coarse_inputs = space.build_condition_configs(row['x_decision'])
            raw_coarse_ev = _load_batch_evidence(
                study_dir / row['directory'], requirements, expected_cids, policy,
                label=f'coarse design {design_index}',
                expected_grid=space.coarse_grid,
                expected_fixed_port_x_cells=space.base_config.flags.fixed_port_x_cells,
                expected_inputs=raw_coarse_inputs,
                water_margin_mode='require',
            )
            staged_record_path = staging_dir / 'deferral.json'
            if not staged_record_path.is_file():
                raise FineCheckEvidenceError(f'design {design_index}: staged deferral.json disappeared')
            staged_bytes = staged_record_path.read_bytes()
            if _sha256_bytes(staged_bytes) != record_sha:
                raise FineCheckEvidenceError(f'design {design_index}: staged deferral.json SHA mismatch')
            staged_doc = json.loads(staged_bytes.decode('utf-8'))
            _audit_single_deferral_dir(
                root=study_dir,
                idx=design_index,
                row=row,
                def_dir=staging_dir,
                expected_rel_dir=str(def_record['directory']),
                def_doc=staged_doc,
                space=space,
                requirements=requirements,
                policy=policy,
                expected_cids=expected_cids,
                raw_coarse_ev=raw_coarse_ev,
                fine_checks=existing_checks,
                enforce_prop_ceiling=_enforce_water_prop_ceiling(frozen, space),
            )

            control.check_cancelled()
            _check_pause(pause_check, study_dir)

            new_rev = current_rev + 1
            deferral_entry = {
                'design_index': design_index,
                'trigger': staged_doc['trigger'],
                'directory': staged_doc['directory'],
                'record_file': staged_doc['record_file'],
                'record_sha256': record_sha,
                'reason': staged_doc['reason'],
                'tier_threshold_K': staged_doc['tier_threshold_K'],
                'water_prop_upper_K': staged_doc['water_prop_upper_K'],
                'water_tmax_bias_K': staged_doc['water_tmax_bias_K'],
                'bias_source_indices': staged_doc['bias_source_indices'],
                'raw_coarse_min_margin_lo_K': staged_doc['raw_coarse_min_margin_lo_K'],
                'rounded_coarse_min_margin_lo_K': staged_doc['rounded_coarse_min_margin_lo_K'],
                'raw_coarse_max_tmax_K': staged_doc['raw_coarse_max_tmax_K'],
                'rounded_coarse_max_tmax_K': staged_doc['rounded_coarse_max_tmax_K'],
                'coarse_grid': staged_doc['coarse_grid'],
                'rounding': staged_doc['rounding'],
                'water_subcooling_margin': staged_doc['water_subcooling_margin'],
                'raw_coarse_summary': staged_doc['raw_coarse_summary'],
                'coarse_summary': staged_doc['coarse_summary'],
                'elapsed_s': staged_doc['elapsed_s'],
                'published_revision': new_rev,
            }
            existing_deferrals[str(design_index)] = deferral_entry
            latest_record['recommendation_revision'] = new_rev

            fc_summary = latest_record.get('fine_check_summary')
            if not isinstance(fc_summary, dict):
                fc_summary = {}
                latest_record['fine_check_summary'] = fc_summary
            if auto_fine_check_elapsed_s is not None:
                fc_summary['auto_fine_check_elapsed_s'] = float(auto_fine_check_elapsed_s)

            apply_parametric_recommendations(latest_record)
            payload_text = json.dumps(latest_record, ensure_ascii=False, allow_nan=False, indent=2) + '\n'

            os.replace(staging_dir, final_dir)
            try:
                write_text(report_path, payload_text)
            except BaseException:
                shutil.rmtree(final_dir, ignore_errors=True)
                raise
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
    fine_dp_metric_tol: float = FINE_DP_METRIC_TOL,
    expected_revision: int | None = None,
    control: RunControl = RunControl(),
    workers: int | None = None,
    on_update=None,
) -> dict[str, Any]:
    """Run an on-demand single-point fine-grid check and publish atomically.

    If ``output_dir`` is given, opens ``study_dir`` strictly read-only, stages a consistent snapshot
    in a sibling staging directory, and atomically moves it to ``output_dir`` only on final success.
    Otherwise updates ``study_dir`` in place under an exclusive lock with tamper, cancellation, and
    late-result revision protection.
    """
    reject_boolean(design_index)
    if type(design_index) is not int or design_index < 0:
        raise ValueError(f'design_index must be an integer >= 0, got {design_index!r}')
    if expected_revision is not None:
        reject_boolean(expected_revision)
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError(f'expected_revision must be an integer >= 0, got {expected_revision!r}')
    tol = validate_fine_metric_tol(fine_metric_tol)
    dp_tol = validate_fine_dp_metric_tol(fine_dp_metric_tol)
    control.check_cancelled()

    source_dir = Path(study_dir).resolve(strict=True)
    # Fail fast before staging, locking, writing, or solving if runtime extrap policy drifted.
    src_input_path = source_dir / 'optimization-input.json'
    if src_input_path.is_file():
        src_frozen = json.loads(src_input_path.read_text(encoding='utf-8'))
        if isinstance(src_frozen, Mapping) and 'layer1_prescreen_policy' in src_frozen and isinstance(src_frozen.get('conditions'), list):
            _check_runtime_preparation_extrap_policy(src_frozen, _saved_conditions(src_frozen), 'optimization-input.json')
        _preflight_study_tolerance_conflict(source_dir, src_frozen, req_tol=tol, req_dp_tol=dp_tol)
    if output_dir is not None:
        stage_dir, target_dir = _snapshot_study_readonly_to_staging(source_dir, Path(output_dir))
        try:
            frozen = json.loads((stage_dir / 'optimization-input.json').read_text(encoding='utf-8'))
            record = json.loads((stage_dir / 'optimization.json').read_text(encoding='utf-8'))
            if record.get('status') != 'completed':
                raise ValueError(
                    f'fine checks require a completed parametric study, got status={record.get("status")!r}'
                )
            space, requirements, policy, expected_cids = _reconstruct_space_and_policy(
                frozen, check_runtime_extrap_drift=True,
            )
            audit_fine_check_evidence(stage_dir, record, frozen=frozen, strict=True)
            resolved_grid, resolved_fixed = resolve_parametric_fine_grid(
                space, fine_grid=fine_grid, fine_fixed_port_x_cells=fine_fixed_port_x_cells,
            )
            history = record.get('history') or []
            if design_index >= len(history) or history[design_index].get('status') != 'completed':
                raise ValueError(f'design_index {design_index} is not a completed parametric design')
            current_rev = int(record.get('recommendation_revision', 0))
            if expected_revision is not None and current_rev != expected_revision:
                raise StaleRecommendationError(
                    f'expected revision {expected_revision}, but study is at revision {current_rev}'
                )
            if str(design_index) in (record.get('fine_checks') or {}):
                raise StaleRecommendationError(f'design {design_index} already has a committed fine check')
            _check_study_tolerance_consistency(record, frozen, req_tol=tol, req_dp_tol=dp_tol)

            base_fp = _study_coarse_fingerprint(stage_dir / 'optimization-input.json', record)
            row = deepcopy(history[design_index])
            staging_dir, fc_record, record_sha, _is_deferred = _run_single_point_solve(
                study_dir=stage_dir,
                design_index=design_index,
                row=row,
                space=space,
                requirements=requirements,
                policy=policy,
                expected_cids=expected_cids,
                fine_grid=resolved_grid,
                fine_fixed_port_x_cells=resolved_fixed,
                fine_metric_tol=tol,
                fine_dp_metric_tol=dp_tol,
                trigger='on_demand',
                control=control,
                workers=workers,
                on_update=on_update,
            )
            result = _commit_staged_fine_check(
                stage_dir,
                design_index,
                staging_dir,
                fc_record,
                record_sha,
                base_fingerprint=base_fp,
                expected_revision=expected_revision,
                control=control,
            )
            _publish_staged_study_dir(stage_dir, target_dir, control)
            return result
        except BaseException:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise

    # In-place update: read snapshot under brief lock, solve in isolated staging dir, commit under lock.
    with _acquire_study_lock(source_dir):
        input_path = source_dir / 'optimization-input.json'
        report_path = source_dir / 'optimization.json'
        if not input_path.is_file() or not report_path.is_file():
            raise FineCheckEvidenceError('study_dir must contain optimization-input.json and optimization.json')
        frozen = json.loads(input_path.read_text(encoding='utf-8'))
        record = json.loads(report_path.read_text(encoding='utf-8'))
        if record.get('status') != 'completed':
            raise ValueError(
                f'fine checks require a completed parametric study, got status={record.get("status")!r}'
            )
        space, requirements, policy, expected_cids = _reconstruct_space_and_policy(
            frozen, check_runtime_extrap_drift=True,
        )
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
        _check_study_tolerance_consistency(record, frozen, req_tol=tol, req_dp_tol=dp_tol)
        base_fp = _study_coarse_fingerprint(input_path, record)
        row = deepcopy(history[design_index])

    staging_dir, fc_record, record_sha, _is_deferred = _run_single_point_solve(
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
        fine_dp_metric_tol=dp_tol,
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
        control=control,
    )


def run_automatic_fine_checks(
    study_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    fine_check: Mapping[str, Any] | None = None,
    expected_revision: int | None = None,
    control: RunControl = RunControl(),
    workers: int | None = None,
    on_update=None,
    pause_check=None,
    _progress: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run formal-first automatic fine checks (study-wide budget <= k_fine + max_extra <= 5).

    If ``output_dir`` is given, opens ``study_dir`` strictly read-only, stages in a sibling
    directory, and publishes ``output_dir`` atomically only when finished cleanly.
    """
    cfg = normalize_fine_check_config(fine_check) if fine_check is not None else default_fine_check_config(enabled=True)
    assert cfg is not None
    if expected_revision is not None:
        reject_boolean(expected_revision)
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError(f'expected_revision must be an integer >= 0, got {expected_revision!r}')
    control.check_cancelled()

    source_dir = Path(study_dir).resolve(strict=True)
    _check_pause(pause_check, source_dir)
    # Fail fast before staging, locking, writing, or solving if runtime extrap policy drifted.
    src_input_path = source_dir / 'optimization-input.json'
    if src_input_path.is_file():
        src_frozen = json.loads(src_input_path.read_text(encoding='utf-8'))
        if isinstance(src_frozen, Mapping) and 'layer1_prescreen_policy' in src_frozen and isinstance(src_frozen.get('conditions'), list):
            _check_runtime_preparation_extrap_policy(src_frozen, _saved_conditions(src_frozen), 'optimization-input.json')
        _preflight_study_tolerance_conflict(
            source_dir, src_frozen, req_tol=float(cfg['fine_metric_tol']), req_dp_tol=float(cfg['fine_dp_metric_tol']),
        )
    stage_dir: Path | None = None
    publish_target: Path | None = None
    if output_dir is not None:
        stage_dir, publish_target = _snapshot_study_readonly_to_staging(source_dir, Path(output_dir))
        work_dir = stage_dir
    else:
        work_dir = source_dir

    try:
        # Validate, check expected_revision and budget compatibility, then persist normalized fine_check_config under lock.
        with _acquire_study_lock(work_dir):
            control.check_cancelled()
            _check_pause(pause_check, work_dir)
            input_path = work_dir / 'optimization-input.json'
            report_path = work_dir / 'optimization.json'
            if not input_path.is_file() or not report_path.is_file():
                raise FineCheckEvidenceError('study_dir must contain optimization-input.json and optimization.json')
            frozen = json.loads(input_path.read_text(encoding='utf-8'))
            latest = json.loads(report_path.read_text(encoding='utf-8'))
            if latest.get('status') != 'completed':
                raise ValueError(
                    f'fine checks require a completed parametric study, got status={latest.get("status")!r}'
                )
            space, requirements, policy, expected_cids = _reconstruct_space_and_policy(
                frozen, check_runtime_extrap_drift=True,
            )
            audit_res = audit_fine_check_evidence(work_dir, latest, frozen=frozen, strict=True)
            verified_coarse_water_margins = audit_res['audited_coarse_water_margins']
            resolved_grid, resolved_fixed = resolve_parametric_fine_grid(
                space,
                fine_grid=cfg['fine_grid'],
                fine_fixed_port_x_cells=cfg['fine_fixed_port_x_cells'],
            )
            current_rev = int(latest.get('recommendation_revision', 0))
            if expected_revision is not None and current_rev != expected_revision:
                raise StaleRecommendationError(
                    f'expected revision {expected_revision}, but study is already at revision {current_rev}'
                )
            # Reject tolerance drift and budget shrinkage below already recorded checks before any write.
            _check_study_tolerance_consistency(
                latest, frozen, req_tol=float(cfg['fine_metric_tol']), req_dp_tol=float(cfg['fine_dp_metric_tol']),
            )
            auto_attempted, _auto_flips, new_allowed_total, new_max_checks = _auto_budget_state(latest, cfg)
            if auto_attempted > new_allowed_total or auto_attempted > new_max_checks:
                raise FineCheckBudgetConflictError(
                    f'automatic fine_check budget (k_fine={cfg["k_fine"]}, '
                    f'max_extra_after_flips={cfg["max_extra_after_flips"]}, allowed={new_allowed_total}) '
                    f'is smaller than already recorded automatic fine checks ({auto_attempted})'
                )
            base_fp = _study_coarse_fingerprint(input_path, latest)
            latest['fine_check_config'] = deepcopy(cfg)
            latest.setdefault('fine_checks', {})
            latest.setdefault('auto_fine_check_deferrals', {})
            latest.setdefault('recommendation_revision', current_rev)
            apply_parametric_recommendations(latest, fine_check_config=cfg)
            write_text(
                report_path,
                json.dumps(latest, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
            )
            if _progress is not None:
                _progress['revision'] = current_rev
                _progress['fine_check_config'] = deepcopy(cfg)

        if not cfg['enabled']:
            if stage_dir is not None and publish_target is not None:
                _publish_staged_study_dir(stage_dir, publish_target, control)
            return latest

        k_fine = int(cfg['k_fine'])
        tol = float(cfg['fine_metric_tol'])
        dp_tol = float(cfg['fine_dp_metric_tol'])
        objective_mode = str(latest.get('objective_mode', 'pareto_q_dp'))
        water_pairs = _study_water_pairs(space)
        enforce_prop = _enforce_water_prop_ceiling(frozen, space)
        auto_started = perf_counter()
        first_verified_s: float | None = None

        while True:
            control.check_cancelled()
            _check_pause(pause_check, work_dir)
            auto_attempted, _auto_flips, allowed_total, _max_checks = _auto_budget_state(latest, cfg)
            if auto_attempted >= allowed_total or auto_attempted >= MAX_AUTO_FINE_CHECKS:
                break
            b_subcool_K, b_prop_K, bias_sources = _effective_water_tier_thresholds(
                latest.get('fine_checks') or {}, water_pairs,
            )
            next_idx, has_other_tier1 = _select_next_auto_candidate(
                latest,
                space,
                k_fine=k_fine,
                objective_mode=objective_mode,
                verified_water_margins=verified_coarse_water_margins,
                enforce_water_prop_ceiling=enforce_prop,
            )
            if next_idx is None:
                break
            allow_defer = bool(
                water_pairs
                and has_other_tier1
                and (auto_attempted + 1 < allowed_total)
                and (auto_attempted + 1 < MAX_AUTO_FINE_CHECKS)
            )
            row = deepcopy(latest['history'][next_idx])
            staging_dir, staged_record, record_sha, is_deferred = _run_single_point_solve(
                study_dir=work_dir,
                design_index=next_idx,
                row=row,
                space=space,
                requirements=requirements,
                policy=policy,
                expected_cids=expected_cids,
                fine_grid=resolved_grid,
                fine_fixed_port_x_cells=resolved_fixed,
                fine_metric_tol=tol,
                fine_dp_metric_tol=dp_tol,
                trigger='automatic',
                control=control,
                workers=workers,
                on_update=on_update,
                pause_check=pause_check,
                allow_water_subcooling_deferral=allow_defer,
                water_pairs=water_pairs,
                water_tier_subcool_K=b_subcool_K,
                water_tier_prop_bias_K=b_prop_K,
                water_bias_source_indices=bias_sources,
                enforce_water_prop_ceiling=enforce_prop,
            )
            elapsed_now = perf_counter() - auto_started
            if is_deferred:
                latest = _commit_staged_deferral(
                    work_dir,
                    next_idx,
                    staging_dir,
                    staged_record,
                    record_sha,
                    base_fingerprint=base_fp,
                    expected_revision=int(latest.get('recommendation_revision', 0)),
                    control=control,
                    pause_check=pause_check,
                    budget_cfg=cfg,
                    auto_fine_check_elapsed_s=elapsed_now,
                )
            else:
                if first_verified_s is None and staged_record['point_verification_status'] in ('passed_formal', 'passed_exploration'):
                    first_verified_s = elapsed_now
                latest = _commit_staged_fine_check(
                    work_dir,
                    next_idx,
                    staging_dir,
                    staged_record,
                    record_sha,
                    base_fingerprint=base_fp,
                    expected_revision=int(latest.get('recommendation_revision', 0)),
                    control=control,
                    pause_check=pause_check,
                    budget_cfg=cfg,
                    time_to_first_verified_s=first_verified_s,
                    auto_fine_check_elapsed_s=elapsed_now,
                )
            if _progress is not None:
                _progress['revision'] = int(latest.get('recommendation_revision', 0))
                _progress['fine_check_config'] = deepcopy(latest.get('fine_check_config'))

        # Record final automatic elapsed time under lock without clobbering any newer concurrent commit.
        with _acquire_study_lock(work_dir):
            control.check_cancelled()
            _check_pause(pause_check, work_dir)
            latest = json.loads((work_dir / 'optimization.json').read_text(encoding='utf-8'))
            current_fp = _study_coarse_fingerprint(work_dir / 'optimization-input.json', latest)
            if current_fp != base_fp:
                raise FineCheckEvidenceError('concurrent tamper detected before finalizing automatic fine checks')
            fc_sum = latest.get('fine_check_summary')
            if isinstance(fc_sum, dict):
                fc_sum['auto_fine_check_elapsed_s'] = float(perf_counter() - auto_started)
                if first_verified_s is not None and fc_sum.get('time_to_first_verified_s') is None:
                    fc_sum['time_to_first_verified_s'] = float(first_verified_s)
            write_text(
                work_dir / 'optimization.json',
                json.dumps(latest, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
            )

        if stage_dir is not None and publish_target is not None:
            _publish_staged_study_dir(stage_dir, publish_target, control)
        return latest
    except BaseException:
        if stage_dir is not None and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise
