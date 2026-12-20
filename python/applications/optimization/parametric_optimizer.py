from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from importlib import import_module
import json
import math
from pathlib import Path
import shutil
from time import perf_counter
from typing import Any

import numpy as np
from scipy import __version__ as scipy_version
from scipy.spatial import cKDTree
from scipy.stats import qmc

from tm1.data_types.compute_config import ComputeConfig
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.file_io.text_file import write_text
from tm1.postprocess.research_admission import DEFAULT_MAX_LOW_RE_HEAT_SHARE
from tm1.postprocess.verification_policy import (
    PARAMETRIC_MAX_LOW_RE_HEAT_SHARE,
    PER_SIDE_ACCURACY_STATEMENT,
    validate_parametric_research_policy,
)
from tm1.run_control.cancellation import CancelledError
from tm1.run_control.logutil import get_logger
from tm1.run_control.module_ports import RunControl
from tm1.run_control.paused_run import PausedRun

from .multi_condition import (
    ConditionInput,
    condition_worker_count,
    evaluate_compact_condition_batch,
)
from .parametric_fine_check import (
    DEFAULT_CONSECUTIVE_FAILURE_STOP,
    DEFAULT_FAILURE_EXCLUSION_RADIUS,
    DEFAULT_POOL_GLOBAL,
    DEFAULT_POOL_LOCAL,
    DEFAULT_POOL_MAX_GLOBAL,
    FINE_CHECK_WATER_SUBCOOLING_TIER_K,
    PARAMETRIC_OPTIMIZATION_FORMAT,
    RECOMMENDATION_LABELS_ZH,
    VERIFIED_PARETO_SCOPE,
    StaleRecommendationError,
    _acquire_study_lock,
    _batch_has_fatal_failure,
    _bo_has_two_distinct_usable_initial_designs,
    _check_runtime_preparation_extrap_policy,
    _extract_space_kwargs,
    _extract_water_margins_from_batch_doc,
    _outside_saved_search,
    _saved_conditions,
    apply_parametric_recommendations,
    audit_fine_check_evidence,
    normalize_fine_check_config,
    resolve_parametric_fine_grid,
    run_automatic_fine_checks,
)
from .parametric_objectives import (
    evaluate_parametric_observation,
    parametric_model_observation,
    parametric_model_schema,
    parametric_reference_point,
    validate_parametric_requirements,
)
from .parametric_space import (
    DEFAULT_MIN_CELLS_PER_AXIS,
    DEFAULT_MIN_PORT_WIDTH_M,
    PORT_VARIABLES,
    PRESCREEN_REJECTION_STAGES,
    ParametricSpace,
    build_parametric_space,
    check_study_drag_basis_consistency,
)

_log = get_logger(__name__)

DEFAULT_DEDUPE_TOL = 1e-6
DEFAULT_LOCAL_SIGMA = 0.05
DEFAULT_ACQ_MAX_BATCH_SIZE = 4096
DEFAULT_BO_FAILURE_MODEL = 'gp_failure_handling_v1'
SOBOL_FAILURE_MODEL = 'none'
DEFAULT_FAILURE_P_MIN = 0.70
DEFAULT_FAILURE_LOG_P_MIN = math.log(DEFAULT_FAILURE_P_MIN)
DEFAULT_MARGIN_MIN_SPREAD = 1e-6
DEFAULT_WATER_SUBCOOLING_T_BUF_K = 5.0
DEFAULT_WATER_SUBCOOLING_ACTIVATE_K = 15.0
DEFAULT_WATER_SUBCOOLING_MIN_SPREAD_K = 1e-3
_FAILURE_MODEL_SEED_OFFSET = 1_000_003
_MARGIN_MODEL_SEED_OFFSET = 2_000_003
_FAILURE_GUARD_MODES = frozenset({
    'inactive',
    'no_fittable_channel',
    'floor_active',
    'feasibility_first_fallback',
})

_FAILURE_KINDS = ('choked_flow', 'water_state', 'not_converged', 'applicability', 'preparation', 'other')
_NEW_FAILURE_PROPOSAL_KEYS = frozenset({
    'failure_model_active',
    'failure_fit_elapsed_s',
    'failure_eval_elapsed_s',
    'failure_train_usable',
    'failure_train_failed',
    'failure_margin_channels',
    'failure_residual_active',
    'failure_guard_mode',
    'failure_p_min',
    'base_acq_values',
    'selected_p_usable',
    'selected_log_p_usable',
    'pool_p_usable_summary',
})
_BO_PROPOSAL_ONLY_KEYS = frozenset({'acq_values'}) | _NEW_FAILURE_PROPOSAL_KEYS
_POOL_P_USABLE_SUMMARY_KEYS = frozenset({
    'min',
    'median',
    'max',
    'frac_ge_0_5',
    'max_log_p',
    'pool_safe_count',
    'frac_ge_p_min',
})
_FAILURE_MODEL_SUMMARY_KEYS = frozenset({
    'model',
    'activation',
    'p_min',
    'water_subcooling_T_buf_K',
    'water_subcooling_activate_K',
    'fine_check_water_subcooling_tier_K',
    'trigger_active_iterations',
    'active_iterations',
    'no_fittable_channel_iterations',
    'margin_active_iterations',
    'residual_active_iterations',
    'fallback_iterations',
    'total_failure_fit_elapsed_s',
    'total_failure_eval_elapsed_s',
})

def _expected_failure_model_for_method(method: Any) -> str:
    if method == 'sobol':
        return SOBOL_FAILURE_MODEL
    if method in ('qlognehvi', 'qlognei'):
        return DEFAULT_BO_FAILURE_MODEL
    raise ValueError(f'parametric_v1 supports method qlognehvi, qlognei, or sobol; got {method!r}')

def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{label} must be a finite number, got {value!r}')
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f'{label} must be finite, got {value!r}')
    return num

def _empty_stage_rejection_counts() -> dict[str, int]:
    return {stage: 0 for stage in PRESCREEN_REJECTION_STAGES}

def _summarize_failure_model(method: str, proposals: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if method == 'sobol':
        return {
            'model': SOBOL_FAILURE_MODEL,
            'activation': 'none',
            'p_min': None,
            'water_subcooling_T_buf_K': None,
            'water_subcooling_activate_K': None,
            'fine_check_water_subcooling_tier_K': float(FINE_CHECK_WATER_SUBCOOLING_TIER_K),
            'trigger_active_iterations': 0,
            'active_iterations': 0,
            'no_fittable_channel_iterations': 0,
            'margin_active_iterations': 0,
            'residual_active_iterations': 0,
            'fallback_iterations': 0,
            'total_failure_fit_elapsed_s': 0.0,
            'total_failure_eval_elapsed_s': 0.0,
        }
    trigger_active_iterations = 0
    active_iterations = 0
    no_fittable_channel_iterations = 0
    margin_active_iterations = 0
    residual_active_iterations = 0
    fallback_iterations = 0
    total_fit = 0.0
    total_eval = 0.0
    for prop in proposals:
        gm = prop.get('failure_guard_mode')
        if gm != 'inactive':
            trigger_active_iterations += 1
        if gm == 'no_fittable_channel':
            no_fittable_channel_iterations += 1
        if prop.get('failure_model_active'):
            active_iterations += 1
            if prop.get('failure_margin_channels'):
                margin_active_iterations += 1
            if prop.get('failure_residual_active'):
                residual_active_iterations += 1
            if gm == 'feasibility_first_fallback':
                fallback_iterations += 1
        total_fit += float(prop.get('failure_fit_elapsed_s', 0.0))
        total_eval += float(prop.get('failure_eval_elapsed_s', 0.0))
    return {
        'model': DEFAULT_BO_FAILURE_MODEL,
        'activation': 'first_non_analytic_failure_or_water_subcooling_below_15K',
        'p_min': float(DEFAULT_FAILURE_P_MIN),
        'water_subcooling_T_buf_K': float(DEFAULT_WATER_SUBCOOLING_T_BUF_K),
        'water_subcooling_activate_K': float(DEFAULT_WATER_SUBCOOLING_ACTIVATE_K),
        'fine_check_water_subcooling_tier_K': float(FINE_CHECK_WATER_SUBCOOLING_TIER_K),
        'trigger_active_iterations': trigger_active_iterations,
        'active_iterations': active_iterations,
        'no_fittable_channel_iterations': no_fittable_channel_iterations,
        'margin_active_iterations': margin_active_iterations,
        'residual_active_iterations': residual_active_iterations,
        'fallback_iterations': fallback_iterations,
        'total_failure_fit_elapsed_s': float(total_fit),
        'total_failure_eval_elapsed_s': float(total_eval),
    }

class _CandidatePoolExhausted(RuntimeError):

    def __init__(self, stats: dict[str, Any]):
        super().__init__('No analytically feasible, non-excluded candidates remained in the expanded discrete pool')
        self.stats = stats

def _bo_versions() -> dict[str, str]:
    return {name: import_module(name).__version__ for name in ('torch', 'botorch', 'gpytorch')}

_ALLOWED_HISTORY_ROW_KEYS = frozenset({
    'index',
    'iteration',
    'phase',
    'x_decision',
    'params',
    'directory',
    'status',
    'reason',
    'failure_kind',
    'objectives',
    'constraint_checks',
    'model_y',
    'feasible',
    'coarse_formal_eligible',
    'coarse_exploration_eligible',
    'point_verification_status',
    'condition_eligibility',
    'drag_sources',
    'water_subcooling_margin',
    'fine_check_directory',
    'fine_objectives',
    'rounded_x_decision',
    'rounded_params',
    'rounded_coarse_objectives',
    'rounding_delta_U',
    'rounding_delta_R',
    'fine_low_re_heat_share_max',
    'elapsed_s',
})

def _batch_failure_kind(batch: Mapping[str, Any]) -> str:
    return next(
        (
            str(row['failure_kind'])
            for row in batch.get('conditions', ())
            if isinstance(row, Mapping) and row.get('status') == 'failed' and row.get('failure_kind')
        ),
        'other',
    )

def _pareto_mask_max(Y: np.ndarray, *, valid: np.ndarray | None = None) -> np.ndarray:
    n = Y.shape[0]
    mask = np.isfinite(Y).all(axis=1)
    if valid is not None:
        mask &= valid
    for i in range(n):
        if not mask[i]:
            continue
        for j in range(n):
            if i == j or not mask[j]:
                continue
            if np.all(Y[j] >= Y[i]) and np.any(Y[j] > Y[i]):
                mask[i] = False
                break
    return mask

def compute_hypervolume(
    Y_obj: Sequence[Sequence[float]] | np.ndarray,
    ref_point: Sequence[float] | None,
    *,
    feasible_mask: Sequence[bool] | np.ndarray | None = None,
) -> float | None:
    if ref_point is None:
        return None
    ref = np.asarray(ref_point, dtype=np.float64)
    if ref.shape != (2,) or not np.all(np.isfinite(ref)):
        raise ValueError(f'ref_point must be a finite length-2 sequence, got {ref_point!r}')
    pts = np.asarray(Y_obj, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] == 0:
        return 0.0
    valid = np.all(np.isfinite(pts), axis=1) & (pts[:, 0] > ref[0]) & (pts[:, 1] > ref[1])
    if feasible_mask is not None:
        valid &= np.asarray(feasible_mask, dtype=bool)
    pts = pts[valid]
    if pts.shape[0] == 0:
        return 0.0
    front = pts[_pareto_mask_max(pts)]
    front = np.unique(front, axis=0)
    order = np.argsort(front[:, 0], kind='mergesort')
    front = front[order]
    area = 0.0
    prev_x = float(ref[0])
    ref_y = float(ref[1])
    for x_val, y_val in front:
        dx = float(x_val) - prev_x
        dy = float(y_val) - ref_y
        if dx > 0.0 and dy > 0.0:
            area += dx * dy
            prev_x = float(x_val)
    return float(area)

def _normalize_x(X: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64).reshape(-1, lower.size)
    return (arr - lower) / (upper - lower)

def _linf_min_distances(U_cand: np.ndarray, U_ref: np.ndarray) -> np.ndarray:
    n = U_cand.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if U_ref.shape[0] == 0:
        return np.full(n, np.inf, dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    chunk = max(1, 262144 // max(U_ref.shape[0] * max(U_cand.shape[1], 1), 1))
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        diff = np.abs(U_cand[start:stop, None, :] - U_ref[None, :, :])
        out[start:stop] = np.min(np.max(diff, axis=2), axis=1)
    return out

def _dedupe_unit_pool(U: np.ndarray, tol: float) -> np.ndarray:
    n = U.shape[0]
    if n <= 1:
        return np.ones(n, dtype=bool)
    keep = np.ones(n, dtype=bool)
    search_r = float(tol) * (1.0 + 1e-12) if tol > 0.0 else 0.0
    pairs = cKDTree(U).query_pairs(r=search_r, p=np.inf)
    for i, j in sorted(pairs):
        if keep[i] and float(np.max(np.abs(U[i] - U[j]))) <= tol:
            keep[j] = False
    return keep

def _generate_local_perturbations(
    anchors_unit: np.ndarray,
    *,
    n_local: int,
    seed: int,
    sigma: float = DEFAULT_LOCAL_SIGMA,
) -> np.ndarray:
    dim = anchors_unit.shape[1]
    if n_local <= 0 or anchors_unit.shape[0] == 0:
        return np.empty((0, dim), dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, anchors_unit.shape[0], size=n_local)
    centers = anchors_unit[idx]
    samples = centers + rng.normal(0.0, sigma, size=(n_local, dim))
    for _ in range(8):
        oob = (samples <= 0.0) | (samples >= 1.0)
        if not np.any(oob):
            return samples
        redraw = centers + rng.normal(0.0, sigma, size=(n_local, dim))
        samples = np.where(oob, redraw, samples)
    oob = (samples <= 0.0) | (samples >= 1.0)
    while np.any(oob):
        n_oob = int(np.count_nonzero(oob))
        samples[oob] = centers[oob] + rng.normal(0.0, sigma, size=n_oob)
        oob = (samples <= 0.0) | (samples >= 1.0)
    return samples

def _next_power_of_two(n: int) -> int:
    return 1 << (max(n, 1) - 1).bit_length()

def _sobol_block_unit(dim: int, seed: int, count: int, *, skip: int = 0) -> np.ndarray:
    if count <= 0:
        return np.empty((0, dim), dtype=np.float64)
    engine = qmc.Sobol(d=dim, scramble=True, seed=seed)
    total = skip + count
    m = _next_power_of_two(total).bit_length() - 1
    block = engine.random_base2(m)
    return np.asarray(block[skip:total], dtype=np.float64)

def select_initial_designs(
    space: ParametricSpace,
    *,
    n_init: int,
    seed: int,
    initial_candidates: Sequence[Sequence[float]] | None = None,
    max_trials: int | None = None,
    dedupe_tol: float = DEFAULT_DEDUPE_TOL,
    capacity_reference: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, int, dict[str, Any], list[tuple[Any, Any]]]:
    if type(n_init) is not int or n_init < 1:
        raise ValueError(f'n_init must be an integer >= 1, got {n_init!r}')
    if type(seed) is not int or seed < 0:
        raise ValueError(f'seed must be an integer >= 0, got {seed!r}')
    limit = max(2048, 64 * n_init) if max_trials is None else int(max_trials)
    if limit < n_init:
        raise ValueError(f'max_trials ({limit}) must be at least n_init ({n_init})')

    lower, upper = space.lower, space.upper
    port_vars_active = bool(set(space.variables) & PORT_VARIABLES)
    accepted: list[np.ndarray] = []
    accepted_unit: list[np.ndarray] = []
    observed_masks: list[tuple[Any, Any]] = []
    seed_tested = seed_accepted = seed_excluded_analytic = seed_excluded_dedupe = seed_invalid = 0
    rejection_counts = _empty_stage_rejection_counts()

    def try_accept(vec: np.ndarray) -> tuple[bool, str, str | None]:
        u = (vec - lower) / (upper - lower)
        if accepted_unit:
            ref = np.asarray(accepted_unit, dtype=np.float64)
            if float(np.min(np.max(np.abs(ref - u), axis=1))) <= dedupe_tol:
                return False, 'dedupe', None
        check = space.check_analytic_feasibility(
            vec,
            observed_port_masks=observed_masks if port_vars_active else None,
        )
        if not check['feasible']:
            return False, 'analytic', check.get('rejection_stage')
        accepted.append(vec.copy())
        accepted_unit.append(u.copy())
        if port_vars_active and check['port_fraction_state'] is not None and check['port_mask_signature'] is not None:
            observed_masks.append((check['port_fraction_state'], check['port_mask_signature']))
        return True, 'accepted', None

    if initial_candidates is not None:
        for raw in initial_candidates:
            if len(accepted) >= n_init:
                break
            seed_tested += 1
            try:
                vec = np.asarray(reject_boolean(raw), dtype=np.float64)
            except (TypeError, ValueError):
                seed_invalid += 1
                continue
            if vec.ndim != 1 or vec.size != space.dim or not np.all(np.isfinite(vec)):
                seed_invalid += 1
                continue
            ok, reason, stage = try_accept(vec)
            if ok:
                seed_accepted += 1
            elif reason == 'dedupe':
                seed_excluded_dedupe += 1
            else:
                seed_excluded_analytic += 1
                if stage in rejection_counts:
                    rejection_counts[stage] += 1

    sobol_tested = 0
    sobol_accepted = 0
    sobol_excluded_analytic = 0
    sobol_excluded_dedupe = 0
    sobol_cursor = 0
    accepted_sobol_indices: list[int] = []

    if len(accepted) < n_init:
        cap_ref = capacity_reference if capacity_reference is not None else space.build_capacity_reference()
        sobol_unit = _sobol_block_unit(space.dim, seed, limit)
        sobol_phys = lower + sobol_unit * (upper - lower)
        chunk = max(64, 8 * n_init)
        for start in range(0, limit, chunk):
            if len(accepted) >= n_init:
                break
            stop = min(start + chunk, limit)
            sub_phys = sobol_phys[start:stop]
            mask, batch_stats = space.screen_candidates_with_stats(
                sub_phys,
                capacity_reference=cap_ref,
                observed_port_masks=observed_masks if port_vars_active else None,
            )
            stage_codes = batch_stats['stage_codes']
            for offset in range(stop - start):
                idx = start + offset
                sobol_tested += 1
                sobol_cursor = idx + 1
                if not mask[offset]:
                    sobol_excluded_analytic += 1
                    code = int(stage_codes[offset])
                    if 1 <= code <= len(PRESCREEN_REJECTION_STAGES):
                        rejection_counts[PRESCREEN_REJECTION_STAGES[code - 1]] += 1
                    continue
                ok, reason, stage = try_accept(sub_phys[offset])
                if ok:
                    sobol_accepted += 1
                    accepted_sobol_indices.append(idx)
                    if len(accepted) >= n_init:
                        break
                elif reason == 'dedupe':
                    sobol_excluded_dedupe += 1
                else:
                    sobol_excluded_analytic += 1
                    if stage in rejection_counts:
                        rejection_counts[stage] += 1

    if len(accepted) < n_init:
        raise ValueError(
            f'analytic pre-screen found only {len(accepted)} feasible initial designs '
            f'out of {n_init} required after testing {seed_tested} seed and {sobol_tested} Sobol candidates'
        )

    total_tested = seed_tested + sobol_tested
    total_excluded_analytic = seed_excluded_analytic + sobol_excluded_analytic
    seed_rejected = seed_excluded_analytic + seed_excluded_dedupe + seed_invalid
    summary = {
        'seed_tested': seed_tested,
        'seed_accepted': seed_accepted,
        'seed_rejected': seed_rejected,
        'seed_excluded_analytic': seed_excluded_analytic,
        'seed_excluded_dedupe': seed_excluded_dedupe,
        'seed_invalid': seed_invalid,
        'sobol_tested': sobol_tested,
        'sobol_accepted': sobol_accepted,
        'sobol_excluded_analytic': sobol_excluded_analytic,
        'sobol_excluded_dedupe': sobol_excluded_dedupe,
        'sobol_admitted_indices': accepted_sobol_indices,
        'rejection_counts': rejection_counts,
        'exclusion_ratio': float(total_excluded_analytic / total_tested) if total_tested > 0 else 0.0,
    }
    return np.asarray(accepted, dtype=np.float64), sobol_cursor, summary, observed_masks

def build_filtered_candidate_pool(
    space: ParametricSpace,
    *,
    seed: int,
    evaluated_X: np.ndarray,
    failed_X: np.ndarray,
    anchors_X: np.ndarray | None = None,
    q_batch: int = 1,
    failure_exclusion_radius: float = DEFAULT_FAILURE_EXCLUSION_RADIUS,
    dedupe_tol: float = DEFAULT_DEDUPE_TOL,
    pool_global: int = DEFAULT_POOL_GLOBAL,
    pool_local: int = DEFAULT_POOL_LOCAL,
    pool_max_global: int = DEFAULT_POOL_MAX_GLOBAL,
    observed_port_masks: Sequence[tuple[Any, Any]] | None = None,
    capacity_reference: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    lower, upper = space.lower, space.upper
    dim = space.dim
    eval_unit = _normalize_x(evaluated_X, lower, upper) if len(evaluated_X) else np.empty((0, dim), dtype=np.float64)
    fail_unit = _normalize_x(failed_X, lower, upper) if len(failed_X) else np.empty((0, dim), dtype=np.float64)
    anc_unit = (
        _normalize_x(anchors_X, lower, upper)
        if anchors_X is not None and len(anchors_X) > 0
        else np.empty((0, dim), dtype=np.float64)
    )
    cap_ref = capacity_reference if capacity_reference is not None else space.build_capacity_reference()
    port_vars_active = bool(set(space.variables) & PORT_VARIABLES)
    masks_arg = observed_port_masks if port_vars_active else None

    round_globals = [pool_global]
    if pool_max_global > pool_global:
        mid = min(pool_global * 4, pool_max_global)
        round_globals.append(mid)
        round_globals.append(pool_max_global)
    else:
        round_globals.extend([pool_max_global, pool_max_global])

    total_generated = 0
    total_excluded_dedupe = 0
    total_excluded_failure = 0
    total_excluded_analytic = 0
    total_rejection_counts = _empty_stage_rejection_counts()
    replaced_feasible = 0
    rounds_log: list[dict[str, Any]] = []
    rounds_used = 0
    surviving_unit = np.empty((0, dim), dtype=np.float64)
    surviving_phys = np.empty((0, dim), dtype=np.float64)

    for round_idx, n_global in enumerate(round_globals):
        if round_idx > 0 and surviving_unit.shape[0] > 0:
            replaced_feasible += int(surviving_unit.shape[0])
        rounds_used = round_idx + 1
        round_seed = seed + 100003 * round_idx
        global_unit = _sobol_block_unit(dim, round_seed, n_global)
        n_local = (pool_local * (2 ** round_idx)) if anc_unit.shape[0] > 0 else 0
        local_unit = _generate_local_perturbations(anc_unit, n_local=n_local, seed=round_seed + 7919)
        pool_unit = np.vstack((global_unit, local_unit)) if local_unit.shape[0] > 0 else global_unit
        n_raw = pool_unit.shape[0]
        total_generated += n_raw

        if eval_unit.shape[0] > 0:
            keep = _linf_min_distances(pool_unit, eval_unit) > dedupe_tol
        else:
            keep = np.ones(n_raw, dtype=bool)
        excluded_dedupe = int(np.count_nonzero(~keep))
        total_excluded_dedupe += excluded_dedupe

        if failure_exclusion_radius > 0.0 and fail_unit.shape[0] > 0 and np.any(keep):
            alive_idx = np.flatnonzero(keep)
            far = _linf_min_distances(pool_unit[alive_idx], fail_unit) > failure_exclusion_radius
            excluded_failure = int(np.count_nonzero(~far))
            keep[alive_idx[~far]] = False
        else:
            excluded_failure = 0
        total_excluded_failure += excluded_failure

        if np.any(keep):
            alive_idx = np.flatnonzero(keep)
            phys_alive = lower + pool_unit[alive_idx] * (upper - lower)
            analytic_ok, screen_stats = space.screen_candidates_with_stats(
                phys_alive,
                capacity_reference=cap_ref,
                observed_port_masks=masks_arg,
            )
            excluded_analytic = int(np.count_nonzero(~analytic_ok))
            round_rej = dict(screen_stats['rejection_counts'])
            for stage in PRESCREEN_REJECTION_STAGES:
                total_rejection_counts[stage] += int(round_rej[stage])
            keep[alive_idx[~analytic_ok]] = False
        else:
            excluded_analytic = 0
            round_rej = _empty_stage_rejection_counts()
        total_excluded_analytic += excluded_analytic

        extra_dups = 0
        if np.any(keep):
            cand_unit = pool_unit[keep]
            unique_mask = _dedupe_unit_pool(cand_unit, dedupe_tol)
            extra_dups = int(np.count_nonzero(~unique_mask))
            total_excluded_dedupe += extra_dups
            cand_unit = cand_unit[unique_mask]
            cand_phys = np.clip(lower + cand_unit * (upper - lower), lower, upper)
            surviving_unit = cand_unit
            surviving_phys = cand_phys
        else:
            surviving_unit = np.empty((0, dim), dtype=np.float64)
            surviving_phys = np.empty((0, dim), dtype=np.float64)

        rounds_log.append({
            'round': round_idx + 1,
            'generated': n_raw,
            'excluded_dedupe': excluded_dedupe + extra_dups,
            'excluded_failure_radius': excluded_failure,
            'excluded_analytic': excluded_analytic,
            'rejection_counts': round_rej,
            'surviving': int(surviving_unit.shape[0]),
        })
        if surviving_unit.shape[0] >= q_batch:
            break

    stats = {
        'pool_total': total_generated,
        'pool_feasible': int(surviving_unit.shape[0]),
        'excluded_dedupe': total_excluded_dedupe,
        'excluded_failure_radius': total_excluded_failure,
        'excluded_analytic': total_excluded_analytic,
        'rejection_counts': total_rejection_counts,
        'replaced_feasible': replaced_feasible,
        'rounds_used': rounds_used,
        'rounds': rounds_log,
        'has_feasible_anchors': bool(anc_unit.shape[0] > 0),
        'exclusion_ratio': float(total_excluded_analytic / total_generated) if total_generated > 0 else 0.0,
    }
    if surviving_unit.shape[0] < q_batch:
        raise _CandidatePoolExhausted(stats)
    return surviving_unit, surviving_phys, stats

def _finite_share_value(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    num = float(value)
    return num if math.isfinite(num) else None

def _channel_label(kind: str, cid: str, side: str) -> str:
    return f'{kind}:{cid}.{side}'

def _is_explicit_low_re_exceedance_token(reject: Any, side: str) -> bool:
    if not isinstance(reject, str):
        return False
    if reject == f'{side}: low Re heat share exceeds the limit':
        return True
    for prefix in (
        f'{side}:low_re_heat_share_exceeds_5pct_cap(',
        f'{side}:low_re_heat_share_exceeds_cap(',
        f'{side}:low_re_heat_share_exceeds_limit(',
    ):
        if reject.startswith(prefix) and reject.endswith(')'):
            return True
    return False

def _is_allowed_low_re_reject(reject: Any, violating_sides: frozenset[str]) -> bool:
    if not isinstance(reject, str):
        return False
    if reject in ('design_reject:applicability', 'optimization_reject:applicability'):
        return True
    for side in violating_sides:
        if _is_explicit_low_re_exceedance_token(reject, side):
            return True
        parts = reject.split(':')
        if (
            len(parts) == 5
            and parts[0] == 'unapproved_extrapolation'
            and parts[1] == 'final'
            and parts[2] == side
            and parts[4] in ('outside_limit', 'within_margin')
        ):
            src_parts = parts[3].split('/', 2)
            if (
                len(src_parts) == 3
                and src_parts[0] in ('nu', 'nu_raw')
                and src_parts[1] in ('air', 'water')
                and bool(src_parts[2])
            ):
                return True
    return False

def _extract_failure_channels_from_prefix(
    history_prefix: Sequence[Mapping[str, Any]],
    condition_ids: Sequence[str],
    *,
    allow_low_re_corners: bool,
    max_low_re_heat_share: float,
    min_spread: float = DEFAULT_MARGIN_MIN_SPREAD,
    water_subcooling_T_buf_K: float = DEFAULT_WATER_SUBCOOLING_T_BUF_K,
    water_subcooling_activate_K: float = DEFAULT_WATER_SUBCOOLING_ACTIVATE_K,
    water_subcooling_min_spread_K: float = DEFAULT_WATER_SUBCOOLING_MIN_SPREAD_K,
) -> dict[str, Any]:
    terminal_rows = [
        row
        for row in history_prefix
        if isinstance(row, Mapping) and row.get('status') in ('completed', 'failed')
    ]
    failed_rows = [row for row in terminal_rows if row.get('status') == 'failed']
    n_failed = len(failed_rows)

    water_obs: dict[tuple[str, str], tuple[list[list[float]], list[float]]] = {}
    water_trigger_active = False
    for cid in condition_ids:
        for side in ('A', 'B'):
            xs: list[list[float]] = []
            margins: list[float] = []
            for row in terminal_rows:
                wm = row.get('water_subcooling_margin')
                if not isinstance(wm, Mapping):
                    continue
                c_map = wm.get(cid)
                if not isinstance(c_map, Mapping):
                    continue
                entry = c_map.get(side)
                if not isinstance(entry, Mapping) or entry.get('status') != 'available':
                    continue
                val = _finite_share_value(entry.get('margin_min_lo_K'))
                if val is None:
                    continue
                xs.append(list(row['x_decision']))
                margins.append(val)
                if val < water_subcooling_activate_K:
                    water_trigger_active = True
            if margins:
                water_obs[(cid, side)] = (xs, margins)

    trigger_active = (n_failed >= 1) or water_trigger_active
    if not trigger_active:
        return {
            'trigger_active': False,
            'water_trigger_active': False,
            'active_channel_keys': [],
            'active_channel_labels': [],
            'margin_datasets': {},
            'residual_active': False,
            'residual_failed_x': [],
            'non_residual_x': [list(row['x_decision']) for row in terminal_rows],
            'n_failed': 0,
        }

    active_channel_keys: list[tuple[str, str, str]] = []
    margin_datasets: dict[tuple[str, str, str], tuple[list[list[float]], list[float]]] = {}

    t_buf = float(water_subcooling_T_buf_K)
    for cid in condition_ids:
        for side in ('A', 'B'):
            obs = water_obs.get((cid, side))
            if obs is None:
                continue
            xs, margins = obs
            if (
                len(margins) >= 2
                and (max(margins) - min(margins)) > water_subcooling_min_spread_K
                and (n_failed >= 1 or min(margins) < water_subcooling_activate_K)
            ):
                key = ('water_subcooling', cid, side)
                active_channel_keys.append(key)
                margin_datasets[key] = (xs, [t_buf - m for m in margins])

    tau = float(max_low_re_heat_share)
    low_re_channel_enabled = bool(n_failed >= 1 and allow_low_re_corners and tau < 1.0)
    if low_re_channel_enabled:
        for cid in condition_ids:
            for side in ('A', 'B'):
                xs = []
                shares: list[float] = []
                for row in terminal_rows:
                    cond_elig = row.get('condition_eligibility')
                    if not isinstance(cond_elig, Mapping):
                        continue
                    el = cond_elig.get(cid)
                    if not isinstance(el, Mapping):
                        continue
                    share_map = el.get('low_re_heat_share')
                    if not isinstance(share_map, Mapping):
                        continue
                    val = _finite_share_value(share_map.get(side))
                    if val is None:
                        continue
                    xs.append(list(row['x_decision']))
                    shares.append(val)
                if len(shares) >= 2 and (max(shares) - min(shares)) > min_spread:
                    key = ('low_re_heat_share', cid, side)
                    active_channel_keys.append(key)
                    margin_datasets[key] = (xs, [s - tau for s in shares])

    active_low_re_pairs = frozenset(
        (cid, side) for kind, cid, side in active_channel_keys if kind == 'low_re_heat_share'
    )
    residual_failed_x: list[list[float]] = []
    non_residual_x: list[list[float]] = []

    for row in terminal_rows:
        x_dec = list(row['x_decision'])
        if row.get('status') != 'failed':
            non_residual_x.append(x_dec)
            continue
        is_explained = False
        if low_re_channel_enabled and row.get('failure_kind') == 'applicability':
            cond_elig = row.get('condition_eligibility')
            if isinstance(cond_elig, Mapping):
                rejected_cids: list[str] = []
                elig_valid = True
                for cid in condition_ids:
                    el = cond_elig.get(cid)
                    if not isinstance(el, Mapping):
                        elig_valid = False
                        break
                    if not (bool(el.get('formal_eligible')) or bool(el.get('exploration_eligible'))):
                        rejected_cids.append(cid)
                if elig_valid and rejected_cids:
                    all_cids_explained = True
                    for cid in rejected_cids:
                        el = cond_elig[cid]
                        share_map = el.get('low_re_heat_share')
                        if not isinstance(share_map, Mapping):
                            all_cids_explained = False
                            break
                        violating_sides: list[str] = []
                        for side in ('A', 'B'):
                            if (cid, side) not in active_low_re_pairs:
                                continue
                            val = _finite_share_value(share_map.get(side))
                            if val is not None and val > tau:
                                violating_sides.append(side)
                        if not violating_sides:
                            all_cids_explained = False
                            break
                        v_set = frozenset(violating_sides)
                        rejects = el.get('unapproved_rejects')
                        if not isinstance(rejects, Sequence) or isinstance(rejects, (str, bytes)) or not rejects:
                            all_cids_explained = False
                            break
                        if not all(
                            any(_is_explicit_low_re_exceedance_token(tok, side) for tok in rejects)
                            for side in v_set
                        ):
                            all_cids_explained = False
                            break
                        if not all(_is_allowed_low_re_reject(tok, v_set) for tok in rejects):
                            all_cids_explained = False
                            break
                    is_explained = all_cids_explained
        if is_explained:
            non_residual_x.append(x_dec)
        else:
            residual_failed_x.append(x_dec)

    return {
        'trigger_active': True,
        'water_trigger_active': water_trigger_active,
        'active_channel_keys': active_channel_keys,
        'active_channel_labels': [_channel_label(kind, cid, side) for kind, cid, side in active_channel_keys],
        'margin_datasets': margin_datasets,
        'residual_active': len(residual_failed_x) >= 1 and len(non_residual_x) >= 2,
        'residual_failed_x': residual_failed_x,
        'non_residual_x': non_residual_x,
        'n_failed': n_failed,
    }

@contextmanager
def _single_thread_torch():
    import torch

    orig_threads = int(torch.get_num_threads())
    if orig_threads == 1:
        yield
        return
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(orig_threads)

@contextmanager
def _double_dtype_torch():
    import torch

    orig_dtype = torch.get_default_dtype()
    if orig_dtype == torch.float64:
        yield
        return
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(orig_dtype)

def _fit_margin_gp(train_X_unit, margin_y, *, seed: int, channel_index: int = 0):
    import torch
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Standardize
    from gpytorch.mlls import ExactMarginalLogLikelihood

    if (
        train_X_unit.ndim != 2
        or margin_y.ndim != 2
        or train_X_unit.shape[0] != margin_y.shape[0]
        or margin_y.shape[1] != 1
    ):
        raise ValueError('margin GP inputs must be 2D tensors with shapes (N, d) and (N, 1)')
    if train_X_unit.shape[0] < 2:
        raise ValueError('margin GP requires at least two observations')
    if not (torch.all(torch.isfinite(train_X_unit)) and torch.all(torch.isfinite(margin_y))):
        raise ValueError('margin GP inputs must be finite')

    train_X_unit = train_X_unit.to(dtype=torch.float64)
    margin_y = margin_y.to(dtype=torch.float64)
    with _single_thread_torch(), _double_dtype_torch(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) + _MARGIN_MODEL_SEED_OFFSET + int(channel_index))
        model = SingleTaskGP(
            train_X_unit,
            margin_y,
            outcome_transform=Standardize(m=1),
        )
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    return model

def _margin_log_prob(margin_model, X):
    import torch

    if X.ndim != 3:
        raise ValueError(f'margin log-probability input must have shape (B, q, d), got {tuple(X.shape)}')
    X_f64 = X.to(dtype=torch.float64)
    with _double_dtype_torch(), torch.no_grad():
        posterior = margin_model.posterior(X_f64, observation_noise=True)
        mean = posterior.mean.squeeze(-1)
        var = posterior.variance.squeeze(-1)
        if mean.ndim != 2 or var.ndim != 2 or mean.shape != var.shape or mean.shape != X.shape[:2]:
            raise ValueError(
                f'margin GP posterior shapes {tuple(mean.shape)}/{tuple(var.shape)} '
                f'disagree with input batch shape {tuple(X.shape[:2])}'
            )
        if not (torch.all(torch.isfinite(mean)) and torch.all(torch.isfinite(var))):
            raise ValueError('margin GP posterior returned non-finite mean or variance')
        std = var.clamp_min(0.0).sqrt().clamp_min(1e-12)
        z = -mean / std
        log_p_each = torch.special.log_ndtr(z)
        if not torch.all(torch.isfinite(log_p_each)):
            raise ValueError('margin log_ndtr returned non-finite values')
        log_p = log_p_each.sum(dim=-1)
        if log_p.ndim != 1 or log_p.shape[0] != X.shape[0] or not torch.all(torch.isfinite(log_p)):
            raise ValueError('margin log probability returned invalid shape or non-finite values')
        return log_p

def _fit_usability_gp(train_X_ok, train_X_fail, *, seed: int):
    import torch
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Standardize
    from gpytorch.constraints import GreaterThan, Interval
    from gpytorch.kernels import MaternKernel, ScaleKernel
    from gpytorch.likelihoods import GaussianLikelihood
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from gpytorch.priors import GammaPrior, LogNormalPrior

    if train_X_ok.ndim != 2 or train_X_fail.ndim != 2 or train_X_ok.shape[1] != train_X_fail.shape[1]:
        raise ValueError('usability GP inputs must be 2D tensors with matching feature dimension')
    if train_X_ok.shape[0] < 2 or train_X_fail.shape[0] < 1:
        raise ValueError('usability GP requires at least two usable designs and one failed design')

    X_all = torch.cat((train_X_ok.to(dtype=torch.float64), train_X_fail.to(dtype=torch.float64)), dim=0)
    Y_bin = torch.cat(
        (
            torch.ones((train_X_ok.shape[0], 1), dtype=torch.float64, device='cpu'),
            torch.zeros((train_X_fail.shape[0], 1), dtype=torch.float64, device='cpu'),
        ),
        dim=0,
    )
    dim = int(X_all.shape[1])
    with _single_thread_torch(), _double_dtype_torch(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) + _FAILURE_MODEL_SEED_OFFSET)
        covar = ScaleKernel(
            base_kernel=MaternKernel(
                nu=2.5,
                ard_num_dims=dim,
                lengthscale_prior=GammaPrior(3.0, 6.0),
                lengthscale_constraint=GreaterThan(0.15, transform=None, initial_value=0.35),
            ),
            outputscale_prior=GammaPrior(2.0, 0.15),
        )
        noise_prior = LogNormalPrior(loc=-4.0, scale=1.0)
        likelihood = GaussianLikelihood(
            noise_prior=noise_prior,
            noise_constraint=Interval(
                1e-4,
                0.05,
                transform=None,
                initial_value=min(float(noise_prior.mode), 0.02),
            ),
        )
        model = SingleTaskGP(
            X_all,
            Y_bin,
            covar_module=covar,
            likelihood=likelihood,
            outcome_transform=Standardize(m=1),
        )
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    return model

def _usability_log_prob(fail_model, X):
    import torch

    if X.ndim != 3:
        raise ValueError(f'usability log-probability input must have shape (B, q, d), got {tuple(X.shape)}')
    X_f64 = X.to(dtype=torch.float64)
    with _double_dtype_torch(), torch.no_grad():
        posterior = fail_model.posterior(X_f64, observation_noise=False)
        mean = posterior.mean.squeeze(-1)
        var = posterior.variance.squeeze(-1)
        if mean.ndim != 2 or var.ndim != 2 or mean.shape != var.shape or mean.shape != X.shape[:2]:
            raise ValueError(
                f'usability GP posterior shapes {tuple(mean.shape)}/{tuple(var.shape)} '
                f'disagree with input batch shape {tuple(X.shape[:2])}'
            )
        if not (torch.all(torch.isfinite(mean)) and torch.all(torch.isfinite(var))):
            raise ValueError('usability GP posterior returned non-finite mean or variance')
        std = var.clamp_min(0.0).sqrt().clamp_min(1e-12)
        z = (mean - 0.5) / std
        log_p_each = torch.special.log_ndtr(z)
        if not torch.all(torch.isfinite(log_p_each)):
            raise ValueError('usability log_ndtr returned non-finite values')
        log_p = log_p_each.sum(dim=-1)
        if log_p.ndim != 1 or log_p.shape[0] != X.shape[0] or not torch.all(torch.isfinite(log_p)):
            raise ValueError('usability log probability returned invalid shape or non-finite values')
        return log_p

def _combined_failure_log_prob(margin_models: Sequence[Any], residual_model: Any | None, X):
    import torch

    if X.ndim != 3:
        raise ValueError(f'combined failure log-probability input must have shape (B, q, d), got {tuple(X.shape)}')
    if not margin_models and residual_model is None:
        raise ValueError('combined failure model requires at least one active margin or residual channel')
    total = torch.zeros(X.shape[0], dtype=torch.float64, device=X.device)
    for margin_model in margin_models:
        total = total + _margin_log_prob(margin_model, X)
    if residual_model is not None:
        total = total + _usability_log_prob(residual_model, X)
    if total.ndim != 1 or total.shape[0] != X.shape[0] or not torch.all(torch.isfinite(total)):
        raise ValueError('combined failure log probability returned invalid shape or non-finite values')
    return total

def _evaluate_pool_failure_log_prob(
    margin_models: Sequence[Any],
    residual_model: Any | None,
    choices_tensor,
    *,
    max_batch_size: int,
    p_min: float = DEFAULT_FAILURE_P_MIN,
) -> tuple[np.ndarray, dict[str, Any], float]:
    import torch

    if isinstance(p_min, bool) or not isinstance(p_min, (int, float)) or not (0.0 < float(p_min) < 1.0):
        raise ValueError(f'p_min must be a float in (0, 1), got {p_min!r}')
    if choices_tensor.ndim != 2 or choices_tensor.shape[0] == 0:
        raise ValueError('candidate pool for failure evaluation must be a non-empty 2D tensor')
    t0 = perf_counter()
    choices_f64 = choices_tensor.to(dtype=torch.float64)
    chunks = []
    with _single_thread_torch(), _double_dtype_torch(), torch.no_grad():
        for chunk in choices_f64.split(max_batch_size):
            chunks.append(_combined_failure_log_prob(margin_models, residual_model, chunk.unsqueeze(-2)))
    log_p = torch.cat(chunks, dim=0)
    elapsed_s = perf_counter() - t0
    log_p_np = np.asarray(log_p.detach().cpu().numpy(), dtype=np.float64).reshape(-1)
    n_pool = int(choices_tensor.shape[0])
    if log_p_np.size != n_pool or not np.all(np.isfinite(log_p_np)):
        raise ValueError('failure model returned empty or non-finite pool log probabilities')
    log_p_np = np.where(log_p_np == 0.0, 0.0, log_p_np)
    if np.any(log_p_np > 0.0):
        raise ValueError('failure model returned positive log probability')

    log_p_min = float(math.log(float(p_min)))
    pool_safe_count = int(np.count_nonzero(log_p_np >= log_p_min))
    p_np = np.exp(log_p_np)
    max_lp = float(np.max(log_p_np))
    if max_lp == 0.0:
        max_lp = 0.0
    summary = {
        'min': float(np.min(p_np)),
        'median': float(np.median(p_np)),
        'max': float(np.max(p_np)),
        'frac_ge_0_5': float(np.mean(p_np >= 0.5)),
        'max_log_p': max_lp,
        'pool_safe_count': pool_safe_count,
        'frac_ge_p_min': float(pool_safe_count / n_pool),
    }
    return log_p_np, summary, float(elapsed_s)

def _eval_base_acq_batched(acq_base, X_2d, *, max_batch_size: int) -> np.ndarray:
    import torch

    if X_2d.ndim != 2 or X_2d.shape[0] == 0:
        raise ValueError('base acquisition evaluation requires a non-empty 2D tensor')
    chunks = []
    with torch.no_grad():
        for chunk in X_2d.split(max_batch_size):
            val = acq_base(chunk.unsqueeze(-2))
            if val.ndim != 1 or val.shape[0] != chunk.shape[0]:
                raise ValueError(
                    f'base acquisition shape {tuple(val.shape)} disagrees with batch size {chunk.shape[0]}'
                )
            if not torch.all(torch.isfinite(val)):
                raise ValueError('base acquisition returned non-finite values')
            chunks.append(val)
    arr = np.asarray(torch.cat(chunks, dim=0).detach().cpu().numpy(), dtype=np.float64).reshape(-1)
    if arr.size != int(X_2d.shape[0]) or not np.all(np.isfinite(arr)):
        raise ValueError('base acquisition returned empty or non-finite values')
    return arr

def _fit_failure_models_from_prefix(
    space: ParametricSpace,
    history_prefix: Sequence[Mapping[str, Any]],
    condition_ids: Sequence[str],
    *,
    seed: int,
    allow_low_re_corners: bool,
    max_low_re_heat_share: float,
) -> tuple[list[Any], Any | None, dict[str, Any]]:
    import torch

    lower, upper = space.lower, space.upper
    decomp = _extract_failure_channels_from_prefix(
        history_prefix,
        condition_ids,
        allow_low_re_corners=bool(allow_low_re_corners),
        max_low_re_heat_share=float(max_low_re_heat_share),
    )
    margin_models: list[Any] = []
    for ch_idx, ch_key in enumerate(decomp['active_channel_keys']):
        xs_phys, g_vals = decomp['margin_datasets'][ch_key]
        u_obs = torch.as_tensor(
            _normalize_x(np.asarray(xs_phys, dtype=np.float64).reshape(-1, space.dim), lower, upper),
            dtype=torch.float64,
            device='cpu',
        )
        g_obs = torch.as_tensor(
            np.asarray(g_vals, dtype=np.float64).reshape(-1, 1),
            dtype=torch.float64,
            device='cpu',
        )
        margin_models.append(_fit_margin_gp(u_obs, g_obs, seed=seed, channel_index=ch_idx))
    residual_model = None
    if decomp['residual_active']:
        u_non_res = torch.as_tensor(
            _normalize_x(
                np.asarray(decomp['non_residual_x'], dtype=np.float64).reshape(-1, space.dim),
                lower,
                upper,
            ),
            dtype=torch.float64,
            device='cpu',
        )
        u_res_fail = torch.as_tensor(
            _normalize_x(
                np.asarray(decomp['residual_failed_x'], dtype=np.float64).reshape(-1, space.dim),
                lower,
                upper,
            ),
            dtype=torch.float64,
            device='cpu',
        )
        residual_model = _fit_usability_gp(u_non_res, u_res_fail, seed=seed)
    return margin_models, residual_model, decomp

def _select_guarded_discrete_candidates(
    acq_base,
    choices_tensor,
    log_p_np: np.ndarray,
    *,
    q_batch: int,
    p_min: float = DEFAULT_FAILURE_P_MIN,
    max_batch_size: int = DEFAULT_ACQ_MAX_BATCH_SIZE,
) -> dict[str, Any]:
    import torch

    if isinstance(p_min, bool) or not isinstance(p_min, (int, float)) or not (0.0 < float(p_min) < 1.0):
        raise ValueError(f'p_min must be a float in (0, 1), got {p_min!r}')
    n_pool = int(choices_tensor.shape[0])
    if choices_tensor.ndim != 2 or type(q_batch) is not int or q_batch < 1 or n_pool < q_batch:
        raise ValueError(f'guarded discrete selection requires N >= q_batch >= 1, got N={n_pool}, q={q_batch!r}')
    lp_arr = np.asarray(log_p_np, dtype=np.float64).reshape(-1)
    if lp_arr.size != n_pool or not np.all(np.isfinite(lp_arr)):
        raise ValueError('guarded discrete selection requires finite 1D log_p matching pool size')
    lp_arr = np.where(lp_arr == 0.0, 0.0, lp_arr)
    if np.any(lp_arr > 0.0):
        raise ValueError('guarded discrete selection received positive log_p')

    log_p_min = float(math.log(float(p_min)))
    safe_indices = [i for i in range(n_pool) if float(lp_arr[i]) >= log_p_min]
    unsafe_indices = [i for i in range(n_pool) if float(lp_arr[i]) < log_p_min]
    k_safe = len(safe_indices)
    guard_mode = 'floor_active' if k_safe >= q_batch else 'feasibility_first_fallback'

    selected_indices: list[int] = []
    acq_values: list[float] = []
    base_acq_values: list[float] = []
    selected_log_p: list[float] = []
    selected_p: list[float] = []

    base_X_pending = acq_base.X_pending
    candidate_tensors = []
    try:
        for step in range(q_batch):
            if step < k_safe:
                active_indices = safe_indices
                idx_tensor = torch.as_tensor(active_indices, dtype=torch.long, device=choices_tensor.device)
                base_vals = _eval_base_acq_batched(
                    acq_base,
                    choices_tensor.index_select(0, idx_tensor),
                    max_batch_size=max_batch_size,
                )
                lp_vals = lp_arr[active_indices]
                weighted_vals = base_vals + lp_vals
                if not np.all(np.isfinite(weighted_vals)):
                    raise ValueError('failure-weighted acquisition returned non-finite values')
                local_best = int(np.argmax(weighted_vals))
            else:
                active_indices = unsafe_indices
                idx_tensor = torch.as_tensor(active_indices, dtype=torch.long, device=choices_tensor.device)
                base_vals = _eval_base_acq_batched(
                    acq_base,
                    choices_tensor.index_select(0, idx_tensor),
                    max_batch_size=max_batch_size,
                )
                lp_vals = lp_arr[active_indices]
                weighted_vals = base_vals + lp_vals
                if not np.all(np.isfinite(weighted_vals)):
                    raise ValueError('failure-weighted diagnostic acquisition returned non-finite values')
                local_best = max(
                    range(len(active_indices)),
                    key=lambda pos: (float(lp_vals[pos]), float(base_vals[pos]), -int(active_indices[pos])),
                )

            chosen_orig = active_indices.pop(local_best)
            chosen_base = float(base_vals[local_best])
            chosen_lp = float(lp_vals[local_best])
            if chosen_lp == 0.0:
                chosen_lp = 0.0
            chosen_weighted = float(weighted_vals[local_best])

            selected_indices.append(chosen_orig)
            base_acq_values.append(chosen_base)
            selected_log_p.append(chosen_lp)
            selected_p.append(float(math.exp(chosen_lp)))
            acq_values.append(chosen_weighted)

            if step + 1 < q_batch:
                candidate_tensors.append(choices_tensor[chosen_orig : chosen_orig + 1])
                pending_cat = torch.cat(candidate_tensors, dim=-2)
                acq_base.set_X_pending(
                    torch.cat([base_X_pending, pending_cat], dim=-2)
                    if base_X_pending is not None
                    else pending_cat
                )
    finally:
        acq_base.set_X_pending(base_X_pending)

    selected_unit = choices_tensor[
        torch.as_tensor(selected_indices, dtype=torch.long, device=choices_tensor.device)
    ]
    return {
        'selected_indices': selected_indices,
        'selected_unit': selected_unit,
        'acq_values': acq_values,
        'base_acq_values': base_acq_values,
        'selected_log_p_usable': selected_log_p,
        'selected_p_usable': selected_p,
        'guard_mode': guard_mode,
        'pool_safe_count': k_safe,
    }

def _make_checked_base_acquisition(base_acq):
    import torch
    from botorch.acquisition import AcquisitionFunction

    class _FiniteCheckedLogAcquisition(AcquisitionFunction):
        def __init__(self, inner):
            super().__init__(model=inner.model)
            self.base_acq = inner

        @property
        def X_pending(self):
            return self.base_acq.X_pending

        def set_X_pending(self, X_pending=None):
            self.base_acq.set_X_pending(X_pending)

        def forward(self, X):
            if X.ndim != 3:
                raise ValueError(f'acquisition input must have shape (B, q, d), got {tuple(X.shape)}')
            base_val = self.base_acq(X)
            if base_val.ndim != 1 or base_val.shape[0] != X.shape[0]:
                raise ValueError(
                    f'base acquisition shape {tuple(base_val.shape)} disagrees with batch size {X.shape[0]}'
                )
            if not torch.all(torch.isfinite(base_val)):
                raise ValueError('base acquisition returned non-finite values')
            return base_val

    return _FiniteCheckedLogAcquisition(base_acq)

def _propose_parametric_bo(
    space: ParametricSpace,
    X_completed: np.ndarray,
    Y_completed: np.ndarray,
    requirements: Mapping[str, Any],
    ref_point: Sequence[float] | None,
    *,
    method: str,
    q_batch: int,
    seed: int,
    evaluated_X: np.ndarray,
    failed_X: np.ndarray,
    anchors_X: np.ndarray | None = None,
    history_prefix: Sequence[Mapping[str, Any]] | None = None,
    condition_ids: Sequence[str] | None = None,
    allow_low_re_corners: bool = False,
    max_low_re_heat_share: float = DEFAULT_MAX_LOW_RE_HEAT_SHARE,
    failure_exclusion_radius: float = DEFAULT_FAILURE_EXCLUSION_RADIUS,
    dedupe_tol: float = DEFAULT_DEDUPE_TOL,
    pool_global: int = DEFAULT_POOL_GLOBAL,
    pool_local: int = DEFAULT_POOL_LOCAL,
    pool_max_global: int = DEFAULT_POOL_MAX_GLOBAL,
    observed_port_masks: Sequence[tuple[Any, Any]] | None = None,
    capacity_reference: Mapping[str, Any] | None = None,
    on_stage=None,
) -> tuple[np.ndarray, dict[str, Any]]:
    import torch
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
    from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
    from botorch.acquisition.objective import GenericMCObjective
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Standardize
    from botorch.optim import optimize_acqf_discrete
    from botorch.sampling.normal import SobolQMCNormalSampler
    from gpytorch.mlls import ExactMarginalLogLikelihood

    schema = parametric_model_schema(requirements)
    mode = schema['objective_mode']
    if mode == 'pareto_q_dp' and method != 'qlognehvi':
        raise ValueError(f'pareto_q_dp BO requires method="qlognehvi", got {method!r}')
    if mode in ('min_mass', 'min_volume') and method != 'qlognei':
        raise ValueError(f'{mode} BO requires method="qlognei", got {method!r}')
    expected_cols = len(schema['objective_columns']) + len(schema['extra_constraint_columns'])
    X_arr = np.asarray(X_completed, dtype=np.float64).reshape(-1, space.dim)
    Y_arr = np.asarray(Y_completed, dtype=np.float64)
    if Y_arr.ndim != 2 or Y_arr.shape != (X_arr.shape[0], expected_cols):
        raise ValueError(
            f'Y_completed shape {Y_arr.shape} disagrees with expected ({X_arr.shape[0]}, {expected_cols})'
        )
    if X_arr.shape[0] < 2 or np.unique(X_arr, axis=0).shape[0] < 2:
        raise ValueError('BO requires at least two distinct usable designs')
    X_fail_arr = (
        np.asarray(failed_X, dtype=np.float64).reshape(-1, space.dim)
        if len(failed_X)
        else np.empty((0, space.dim), dtype=np.float64)
    )
    if X_fail_arr.shape[0] > 0 and not np.all(np.isfinite(X_fail_arr)):
        raise ValueError('failed_X must contain finite coordinates')

    n_usable = int(X_arr.shape[0])
    n_failed = int(X_fail_arr.shape[0])

    t_prescreen0 = perf_counter()
    pool_unit, pool_phys, pool_stats = build_filtered_candidate_pool(
        space,
        seed=seed,
        evaluated_X=evaluated_X,
        failed_X=X_fail_arr,
        anchors_X=anchors_X,
        q_batch=q_batch,
        failure_exclusion_radius=failure_exclusion_radius,
        dedupe_tol=dedupe_tol,
        pool_global=pool_global,
        pool_local=pool_local,
        pool_max_global=pool_max_global,
        observed_port_masks=observed_port_masks,
        capacity_reference=capacity_reference,
    )
    prescreen_elapsed_s = perf_counter() - t_prescreen0

    lower, upper = space.lower, space.upper
    train_X = torch.as_tensor(_normalize_x(X_arr, lower, upper), dtype=torch.float64, device='cpu')
    train_Y = torch.as_tensor(Y_arr, dtype=torch.float64, device='cpu')
    choices_tensor = torch.as_tensor(pool_unit, dtype=torch.float64, device='cpu')

    failure_model_active = False
    failure_fit_elapsed_s = 0.0
    failure_eval_elapsed_s = 0.0
    failure_margin_channels: list[str] = []
    failure_residual_active = False
    failure_guard_mode = 'inactive'
    failure_p_min: float | None = None
    pool_p_usable_summary: dict[str, Any] | None = None
    guarded_result: dict[str, Any] | None = None

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if on_stage is not None:
            on_stage('model_fit')
        t_fit0 = perf_counter()
        model = SingleTaskGP(train_X, train_Y, outcome_transform=Standardize(m=Y_arr.shape[1]))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        obj_fit_elapsed_s = perf_counter() - t_fit0

        if on_stage is not None:
            on_stage('proposal')
        t_acq_base0 = perf_counter()
        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([128]), seed=seed)
        if method == 'qlognehvi':
            if ref_point is None:
                raise ValueError('qlognehvi requires a finite reference point')
            constraints = []
            if schema['has_q_min'] and schema['heat_aggregation'] == 'worst_ratio':
                constraints.append(lambda samples: 1.0 - samples[..., 0])
            constraints.append(lambda samples: -samples[..., 1] - 1.0)
            for col_idx in range(2, Y_arr.shape[1]):
                constraints.append(lambda samples, index=col_idx: samples[..., index])
            acq_base = qLogNoisyExpectedHypervolumeImprovement(
                model=model,
                ref_point=[float(ref_point[0]), float(ref_point[1])],
                X_baseline=train_X,
                sampler=sampler,
                objective=IdentityMCMultiOutputObjective(outcomes=[0, 1]),
                constraints=constraints,
                prune_baseline=True,
            )
        else:
            acq_base = qLogNoisyExpectedImprovement(
                model=model,
                X_baseline=train_X,
                sampler=sampler,
                prune_baseline=True,
                objective=GenericMCObjective(lambda samples, X=None: samples[..., 0]),
                constraints=[
                    lambda samples, index=col_idx: samples[..., index]
                    for col_idx in range(1, Y_arr.shape[1])
                ],
            )
        acq_base_elapsed_s = perf_counter() - t_acq_base0

        margin_models: list[Any] = []
        residual_model = None
        trigger_active = n_failed >= 1
        if history_prefix is not None:
            cids = tuple(condition_ids) if condition_ids is not None else ()
            t_fail_fit0 = perf_counter()
            margin_models, residual_model, decomp = _fit_failure_models_from_prefix(
                space,
                history_prefix,
                cids,
                seed=seed,
                allow_low_re_corners=bool(allow_low_re_corners),
                max_low_re_heat_share=float(max_low_re_heat_share),
            )
            if decomp['n_failed'] != n_failed:
                raise ValueError(
                    f'history_prefix failed count ({decomp["n_failed"]}) disagrees with failed_X ({n_failed})'
                )
            trigger_active = bool(decomp['trigger_active'])
            failure_margin_channels = list(decomp['active_channel_labels'])
            failure_residual_active = bool(decomp['residual_active'])
            if margin_models or residual_model is not None:
                failure_fit_elapsed_s = perf_counter() - t_fail_fit0
        elif n_failed >= 1:
            t_fail_fit0 = perf_counter()
            failure_margin_channels = []
            failure_residual_active = True
            train_X_fail = torch.as_tensor(_normalize_x(X_fail_arr, lower, upper), dtype=torch.float64, device='cpu')
            residual_model = _fit_usability_gp(train_X, train_X_fail, seed=seed)
            failure_fit_elapsed_s = perf_counter() - t_fail_fit0

        if trigger_active and (margin_models or residual_model is not None):
            failure_model_active = True
            t_opt0 = perf_counter()
            log_p_np, pool_p_usable_summary, failure_eval_elapsed_s = _evaluate_pool_failure_log_prob(
                margin_models,
                residual_model,
                choices_tensor,
                max_batch_size=DEFAULT_ACQ_MAX_BATCH_SIZE,
                p_min=DEFAULT_FAILURE_P_MIN,
            )
            guarded_result = _select_guarded_discrete_candidates(
                acq_base,
                choices_tensor,
                log_p_np,
                q_batch=q_batch,
                p_min=DEFAULT_FAILURE_P_MIN,
                max_batch_size=DEFAULT_ACQ_MAX_BATCH_SIZE,
            )
            opt_elapsed_s = perf_counter() - t_opt0
            selected_unit = guarded_result['selected_unit']
            failure_guard_mode = str(guarded_result['guard_mode'])
            failure_p_min = float(DEFAULT_FAILURE_P_MIN)
        else:
            failure_model_active = False
            failure_guard_mode = 'no_fittable_channel' if trigger_active else 'inactive'
            t_opt0 = perf_counter()
            checked_acq = _make_checked_base_acquisition(acq_base)
            selected_unit, acq_vals = optimize_acqf_discrete(
                checked_acq,
                q=q_batch,
                choices=choices_tensor,
                max_batch_size=DEFAULT_ACQ_MAX_BATCH_SIZE,
                unique=True,
            )
            opt_elapsed_s = perf_counter() - t_opt0

        fit_elapsed_s = obj_fit_elapsed_s + failure_fit_elapsed_s
        acq_elapsed_s = acq_base_elapsed_s + opt_elapsed_s

    sel_np = selected_unit.detach().cpu().numpy().reshape(q_batch, space.dim)
    if not np.all(np.isfinite(sel_np)):
        raise ValueError('discrete acquisition returned non-finite candidate coordinates')
    proposed_rows: list[np.ndarray] = []
    for row_idx in range(q_batch):
        dists = np.max(np.abs(pool_unit - sel_np[row_idx]), axis=1)
        best_idx = int(np.argmin(dists))
        best_dist = float(dists[best_idx])
        if not np.isfinite(best_dist) or best_dist > 1e-12:
            raise ValueError(
                f'discrete acquisition returned a point outside the screened candidate pool '
                f'(min L_inf distance={best_dist:.3e})'
            )
        proposed_rows.append(pool_phys[best_idx].copy())
    proposed = np.asarray(proposed_rows, dtype=np.float64)
    port_vars_active = bool(set(space.variables) & PORT_VARIABLES)
    masks_local = list(observed_port_masks) if (port_vars_active and observed_port_masks) else []
    for row_idx in range(q_batch):
        verdict = space.check_analytic_feasibility(
            proposed[row_idx],
            observed_port_masks=masks_local if port_vars_active else None,
        )
        if not verdict['feasible']:
            raise ValueError(
                f'proposed parametric design failed authoritative analytic pre-screen: {verdict["reasons"]}'
            )
        if port_vars_active and verdict['port_fraction_state'] is not None and verdict['port_mask_signature'] is not None:
            masks_local.append((verdict['port_fraction_state'], verdict['port_mask_signature']))

    if failure_model_active:
        assert guarded_result is not None
        acq_list = list(guarded_result['acq_values'])
        base_acq_values = list(guarded_result['base_acq_values'])
        selected_log_p_usable: list[float] | None = list(guarded_result['selected_log_p_usable'])
        selected_p_usable: list[float] | None = list(guarded_result['selected_p_usable'])
        if len(acq_list) != q_batch or not all(math.isfinite(v) for v in acq_list):
            raise ValueError('guarded discrete selection returned invalid or non-finite acquisition values')
        for idx_step in range(q_batch):
            if abs(acq_list[idx_step] - (base_acq_values[idx_step] + selected_log_p_usable[idx_step])) > 1e-10:
                raise ValueError('failure-weighted step acquisition disagrees with base + log_p')
    else:
        acq_list = [float(v) for v in acq_vals.detach().cpu().reshape(-1).tolist()]
        if len(acq_list) != q_batch or not all(math.isfinite(v) for v in acq_list):
            raise ValueError('discrete acquisition returned invalid or non-finite acquisition values')
        base_acq_values = list(acq_list)
        selected_p_usable = None
        selected_log_p_usable = None

    stats = {
        **pool_stats,
        'acq_values': acq_list,
        'base_acq_values': base_acq_values,
        'failure_model_active': failure_model_active,
        'failure_fit_elapsed_s': float(failure_fit_elapsed_s),
        'failure_eval_elapsed_s': float(failure_eval_elapsed_s),
        'failure_train_usable': n_usable,
        'failure_train_failed': n_failed,
        'failure_margin_channels': failure_margin_channels,
        'failure_residual_active': failure_residual_active,
        'failure_guard_mode': failure_guard_mode,
        'failure_p_min': failure_p_min,
        'selected_p_usable': selected_p_usable,
        'selected_log_p_usable': selected_log_p_usable,
        'pool_p_usable_summary': pool_p_usable_summary,
        'prescreen_elapsed_s': float(prescreen_elapsed_s),
        'fit_elapsed_s': float(fit_elapsed_s),
        'acq_elapsed_s': float(acq_elapsed_s),
    }
    return proposed, stats

def _propose_sobol_step(
    space: ParametricSpace,
    *,
    seed: int,
    sobol_cursor: int,
    q_batch: int,
    evaluated_X: np.ndarray,
    dedupe_tol: float = DEFAULT_DEDUPE_TOL,
    max_trials: int = DEFAULT_POOL_MAX_GLOBAL,
    observed_port_masks: Sequence[tuple[Any, Any]] | None = None,
    capacity_reference: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    t0 = perf_counter()
    lower, upper = space.lower, space.upper
    eval_unit = _normalize_x(evaluated_X, lower, upper) if len(evaluated_X) else np.empty((0, space.dim), dtype=np.float64)
    cap_ref = capacity_reference if capacity_reference is not None else space.build_capacity_reference()
    port_vars_active = bool(set(space.variables) & PORT_VARIABLES)
    masks_local = list(observed_port_masks) if (port_vars_active and observed_port_masks) else []

    picked: list[np.ndarray] = []
    picked_unit: list[np.ndarray] = []
    tested = 0
    excluded_analytic = 0
    excluded_dedupe = 0
    rejection_counts = _empty_stage_rejection_counts()
    cursor = sobol_cursor

    chunk = max(64, 16 * q_batch)
    while len(picked) < q_batch and tested < max_trials:
        draw = min(chunk, max_trials - tested)
        sub_unit = _sobol_block_unit(space.dim, seed, draw, skip=cursor)
        sub_phys = np.clip(lower + sub_unit * (upper - lower), lower, upper)
        mask, batch_stats = space.screen_candidates_with_stats(
            sub_phys,
            capacity_reference=cap_ref,
            observed_port_masks=masks_local if port_vars_active else None,
        )
        stage_codes = batch_stats['stage_codes']
        for offset in range(draw):
            cursor += 1
            tested += 1
            if not mask[offset]:
                excluded_analytic += 1
                code = int(stage_codes[offset])
                if 1 <= code <= len(PRESCREEN_REJECTION_STAGES):
                    rejection_counts[PRESCREEN_REJECTION_STAGES[code - 1]] += 1
                continue
            u = sub_unit[offset]
            ref_parts = [p for p in (eval_unit, np.asarray(picked_unit, dtype=np.float64).reshape(-1, space.dim)) if p.shape[0] > 0]
            if ref_parts:
                ref_all = np.vstack(ref_parts)
                if float(np.min(np.max(np.abs(ref_all - u), axis=1))) <= dedupe_tol:
                    excluded_dedupe += 1
                    continue
            verdict = space.check_analytic_feasibility(
                sub_phys[offset],
                observed_port_masks=masks_local if port_vars_active else None,
            )
            if not verdict['feasible']:
                excluded_analytic += 1
                stage = verdict.get('rejection_stage')
                if stage in rejection_counts:
                    rejection_counts[stage] += 1
                continue
            picked.append(sub_phys[offset].copy())
            picked_unit.append(u.copy())
            if port_vars_active and verdict['port_fraction_state'] is not None and verdict['port_mask_signature'] is not None:
                masks_local.append((verdict['port_fraction_state'], verdict['port_mask_signature']))
            if len(picked) >= q_batch:
                break

    elapsed_s = perf_counter() - t0
    stats = {
        'pool_total': tested,
        'pool_feasible': len(picked),
        'excluded_dedupe': excluded_dedupe,
        'excluded_failure_radius': 0,
        'excluded_analytic': excluded_analytic,
        'rejection_counts': rejection_counts,
        'rounds_used': 1,
        'exclusion_ratio': float(excluded_analytic / tested) if tested > 0 else 0.0,
        'prescreen_elapsed_s': float(elapsed_s),
        'fit_elapsed_s': 0.0,
        'acq_elapsed_s': 0.0,
    }
    if len(picked) < q_batch:
        raise _CandidatePoolExhausted(stats)
    return np.asarray(picked, dtype=np.float64), cursor, stats

_FORBIDDEN_LEGACY_RECOMMENDATION_KEYS = frozenset({
    'formal_recommended_indices',
    'exploration_recommended_indices',
    'fine_pareto_indices',
})

def _summarize_design_drag_sources(design_cond_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    basis = check_study_drag_basis_consistency(design_cond_rows)
    if not basis['consistent']:
        raise ValueError(
            'parametric design mixed incompatible per-side drag sources across conditions: '
            + '; '.join(basis['signatures'])
        )
    summary: dict[str, Any] = {}
    for side in ('A', 'B'):
        entries: list[dict[str, Any]] = []
        for cond_row in design_cond_rows:
            elig = cond_row.get('eligibility')
            ds = elig.get('drag_sources') if isinstance(elig, Mapping) else None
            if not isinstance(ds, Mapping):
                ds = cond_row.get('drag_sources')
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

def _summarize_coarse_qualification(
    cond_elig: Mapping[str, Any],
    ids: Sequence[str],
) -> tuple[bool, bool]:
    eligs = [cond_elig.get(cid) for cid in ids]
    if not eligs or not all(isinstance(e, Mapping) for e in eligs):
        return False, False
    unapproved = [r for e in eligs for r in (e.get('unapproved_rejects') or ())]
    exceptions = [r for e in eligs for r in (e.get('exceptions_used') or ())]
    transfers = [r for e in eligs for r in (e.get('transfer_flags') or ())]
    extraps = [r for e in eligs for r in (e.get('extrapolation_flags') or ())]
    design_ok = all(bool(e.get('design_eligible')) for e in eligs)
    research_ok = all(bool(e.get('research_admitted')) for e in eligs)
    coarse_formal = (
        design_ok
        and all(bool(e.get('formal_eligible')) for e in eligs)
        and not exceptions
        and not transfers
        and not extraps
        and not unapproved
    )
    coarse_expl = (
        not coarse_formal
        and research_ok
        and all(
            bool(e.get('formal_eligible')) or bool(e.get('exploration_eligible'))
            for e in eligs
        )
        and bool(exceptions)
        and not unapproved
    )
    return coarse_formal, coarse_expl

def _validate_saved_parametric_policy(mapping: Mapping[str, Any], label: str) -> dict[str, Any]:
    return validate_parametric_research_policy(
        allow_low_re_corners=mapping.get('allow_low_re_corners', False),
        max_low_re_heat_share=mapping.get('max_low_re_heat_share', DEFAULT_MAX_LOW_RE_HEAT_SHARE),
        allow_nu_re_extrapolation=mapping.get('allow_nu_re_extrapolation', False),
        allow_df_speed_admission=mapping.get('allow_df_speed_admission', False),
        allow_calibration_transfer=mapping.get('allow_calibration_transfer', False),
    )


def _fixed_parametric_input(mapping: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in mapping.items() if k not in ('n_iter', 'fine_check')}


def _check_saved_parametric_search(
    record: Mapping[str, Any],
    frozen: Mapping[str, Any],
    initial_designs: Sequence[Sequence[float]],
    initial_sobol_cursor: int,
    space: ParametricSpace,
    requirements: Mapping[str, Any],
    source_root: Path,
    *,
    verify_pending_failure_guard: bool = False,
) -> None:
    if record.get('format') != PARAMETRIC_OPTIMIZATION_FORMAT:
        raise ValueError(f'expected {PARAMETRIC_OPTIMIZATION_FORMAT} study archive')
    _validate_saved_parametric_policy(record, 'optimization.json')
    history = record.get('history')
    if not isinstance(history, list):
        raise ValueError('saved optimization.json is missing history list')
    if record.get('fine_checks') or record.get('auto_fine_check_deferrals'):
        audit_fine_check_evidence(
            source_root, record, frozen=frozen, strict=True,
            allow_incomplete_study=(record.get('status') != 'completed'),
        )

def run_parametric_optimization(
    conditions: Sequence[ConditionInput],
    *,
    output_dir: str | Path,
    variables: Sequence[str],
    bounds: Sequence[tuple[float, float]],
    parametric_requirements: Mapping[str, Any],
    port_template: str | Mapping[str, Any] = 'full_open',
    arrangement: str = 'cross',
    method: str = 'qlognehvi',
    n_init: int = 8,
    n_iter: int = 12,
    q_batch: int = 1,
    seed: int = 7,
    initial_candidates: Sequence[Sequence[float]] | None = None,
    min_cells_per_axis: int = DEFAULT_MIN_CELLS_PER_AXIS,
    min_port_width_m: float = DEFAULT_MIN_PORT_WIDTH_M,
    allow_low_re_corners: bool = False,
    max_low_re_heat_share: float = PARAMETRIC_MAX_LOW_RE_HEAT_SHARE,
    allow_df_speed_admission: bool = False,
    allow_calibration_transfer: bool | None = None,
    allow_nu_re_extrapolation: bool = False,
    fine_check: Mapping[str, Any] | None = None,
    control: RunControl = RunControl(),
    workers: int | None = None,
    on_update=None,
    pause_check=None,
    on_output_created=None,
) -> dict[str, Any]:
    return _run_parametric_optimization(
        conditions,
        output_dir=output_dir,
        variables=variables,
        bounds=bounds,
        parametric_requirements=parametric_requirements,
        port_template=port_template,
        arrangement=arrangement,
        method=method,
        n_init=n_init,
        n_iter=n_iter,
        q_batch=q_batch,
        seed=seed,
        initial_candidates=initial_candidates,
        min_cells_per_axis=min_cells_per_axis,
        min_port_width_m=min_port_width_m,
        allow_low_re_corners=allow_low_re_corners,
        max_low_re_heat_share=max_low_re_heat_share,
        allow_df_speed_admission=allow_df_speed_admission,
        allow_calibration_transfer=allow_calibration_transfer,
        allow_nu_re_extrapolation=allow_nu_re_extrapolation,
        fine_check=fine_check,
        control=control,
        workers=workers,
        on_update=on_update,
        pause_check=pause_check,
        on_output_created=on_output_created,
    )

def resume_parametric_optimization(
    checkpoint_file: str | Path,
    *,
    output_dir: str | Path,
    control: RunControl = RunControl(),
    workers: int | None = None,
    on_update=None,
    pause_check=None,
    on_output_created=None,
) -> dict[str, Any]:
    source = Path(checkpoint_file).resolve(strict=True)
    if source.name != 'optimization.json':
        raise ValueError('select optimization.json to continue a search')
    destination = _outside_saved_search(
        source.parent, output_dir, 'the recovery directory must be outside the saved search',
    )
    record = json.loads(source.read_text(encoding='utf-8'))
    if not isinstance(record, dict):
        raise ValueError('saved optimization.json must be a JSON object')
    _validate_saved_parametric_policy(record, 'optimization.json')
    frozen = _fixed_parametric_input(source.with_name('optimization-input.json'))
    space_kwargs = _extract_space_kwargs(frozen)
    return _run_parametric_optimization(
        _saved_conditions(frozen),
        output_dir=destination,
        parametric_requirements=frozen['parametric_requirements'],
        method=frozen['method'],
        n_init=frozen['n_init'],
        n_iter=frozen['n_iter'],
        q_batch=frozen['q_batch'],
        seed=frozen['seed'],
        initial_candidates=frozen.get('initial_candidates'),
        allow_low_re_corners=frozen['allow_low_re_corners'],
        max_low_re_heat_share=frozen['max_low_re_heat_share'],
        allow_df_speed_admission=frozen['allow_df_speed_admission'],
        allow_calibration_transfer=frozen['allow_calibration_transfer'],
        allow_nu_re_extrapolation=frozen['allow_nu_re_extrapolation'],
        fine_check=frozen.get('fine_check'),
        control=control,
        workers=workers,
        on_update=on_update,
        pause_check=pause_check,
        on_output_created=on_output_created,
        resume_from=(source.parent, record, frozen),
        **space_kwargs,
    )

def repeat_parametric_optimization(
    input_file: str | Path,
    *,
    output_dir: str | Path,
    on_output_created,
    control: RunControl = RunControl(),
    workers: int | None = None,
    on_update=None,
    pause_check=None,
) -> dict[str, Any]:
    given = Path(input_file).absolute()
    source = given.resolve(strict=True)
    if source.name != 'optimization-input.json':
        raise ValueError('select optimization-input.json to repeat a search')
    destination = Path(output_dir).resolve()
    for directory in (given.parent, source.parent):
        if (directory / 'optimization.json').exists():
            destination = _outside_saved_search(
                directory, output_dir, 'the new search directory must be outside the saved search',
            )
    frozen = _fixed_parametric_input(source)
    saved_conds = _saved_conditions(frozen)
    _check_runtime_preparation_extrap_policy(frozen, saved_conds, 'optimization-input.json')
    space_kwargs = _extract_space_kwargs(frozen)
    return _run_parametric_optimization(
        saved_conds,
        output_dir=destination,
        parametric_requirements=frozen['parametric_requirements'],
        method=frozen['method'],
        n_init=frozen['n_init'],
        n_iter=frozen['n_iter'],
        q_batch=frozen['q_batch'],
        seed=frozen['seed'],
        initial_candidates=frozen.get('initial_candidates'),
        allow_low_re_corners=frozen['allow_low_re_corners'],
        max_low_re_heat_share=frozen['max_low_re_heat_share'],
        allow_df_speed_admission=frozen['allow_df_speed_admission'],
        allow_calibration_transfer=frozen['allow_calibration_transfer'],
        allow_nu_re_extrapolation=frozen['allow_nu_re_extrapolation'],
        fine_check=frozen.get('fine_check'),
        control=control,
        workers=workers,
        on_update=on_update,
        pause_check=pause_check,
        on_output_created=on_output_created,
        **space_kwargs,
    )

def _run_parametric_optimization(
    conditions: Sequence[ConditionInput], *, output_dir: str | Path, variables: Sequence[str],
    bounds: Sequence[tuple[float, float]], parametric_requirements: Mapping[str, Any],
    port_template: Mapping[str, Any] | None = None, arrangement: str | None = None,
    method: str = 'qlognehvi', n_init: int = 8, n_iter: int = 12, q_batch: int = 1, seed: int = 7,
    initial_candidates: Sequence[Sequence[float]] | None = None,
    min_cells_per_axis: int = DEFAULT_MIN_CELLS_PER_AXIS, min_port_width_m: float = DEFAULT_MIN_PORT_WIDTH_M,
    allow_low_re_corners: bool = False, max_low_re_heat_share: float = PARAMETRIC_MAX_LOW_RE_HEAT_SHARE,
    allow_df_speed_admission: bool = False, allow_calibration_transfer: bool | None = None,
    allow_nu_re_extrapolation: bool = False, fine_check: Mapping[str, Any] | None = None,
    control: RunControl = RunControl(), workers: int | None = None, on_update=None, pause_check=None,
    on_output_created=None, resume_from: tuple[Path, dict[str, Any], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if method not in ('qlognehvi', 'qlognei', 'sobol'):
        raise ValueError(f'parametric_v1 supports method qlognehvi, qlognei, or sobol; got {method!r}')
    for name, value, minimum in (('n_init', n_init, 1), ('n_iter', n_iter, 0), ('q_batch', q_batch, 1), ('seed', seed, 0)):
        if type(value) is not int or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
    excl_radius, max_consecutive_failures = DEFAULT_FAILURE_EXCLUSION_RADIUS, DEFAULT_CONSECUTIVE_FAILURE_STOP

    raw_inputs = deepcopy(tuple(conditions))
    if not raw_inputs or len(raw_inputs) > 4:
        raise ValueError('parametric_v1 requires 1 to 4 operating conditions')
    for cid, cfg, _, _ in raw_inputs:
        if isinstance(cfg, ComputeConfig) and cfg.zones.enabled:
            raise ValueError(f'{cid}: parametric_v1 requires uniform cell geometry (zones disabled)')
    ids = tuple(row[0] for row in raw_inputs)
    requirements = validate_parametric_requirements(parametric_requirements, ids)
    mode = requirements['objective_mode']
    if (mode == 'pareto_q_dp' and method not in ('qlognehvi', 'sobol')) or (mode in ('min_mass', 'min_volume') and method not in ('qlognei', 'sobol')):
        raise ValueError(f'{mode} does not support method={method!r}')

    normalized_inputs = tuple(
        (cid, replace(cfg, fluid_A=replace(cfg.fluid_A, mass_flow_kg_s=float(a)), fluid_B=replace(cfg.fluid_B, mass_flow_kg_s=float(b))), float(a), float(b))
        for cid, cfg, a, b in raw_inputs
    )
    space = build_parametric_space(
        normalized_inputs, variables=variables, bounds=bounds, port_template=port_template, arrangement=arrangement,
        objective_mode=mode, allow_df_speed_admission=allow_df_speed_admission, allow_low_re_corners=allow_low_re_corners,
        max_low_re_heat_share=max_low_re_heat_share, allow_calibration_transfer=allow_calibration_transfer,
        allow_nu_re_extrapolation=allow_nu_re_extrapolation, solid_density_kg_m3=requirements['solid_density_kg_m3'],
        material_label=requirements['material_label'], M_max_kg=requirements.get('M_max_kg'),
        V_max_m3=requirements.get('V_max_m3'), min_cells_per_axis=min_cells_per_axis, min_port_width_m=min_port_width_m,
    )
    policy = validate_parametric_research_policy(
        space.allow_low_re_corners, space.max_low_re_heat_share, allow_nu_re_extrapolation=False,
        allow_df_speed_admission=space.allow_df_speed_admission, allow_calibration_transfer=space.allow_calibration_transfer,
    )
    fc_config = normalize_fine_check_config(fine_check)
    if fc_config is not None:
        resolve_parametric_fine_grid(space, fine_grid=fc_config['fine_grid'], fine_fixed_port_x_cells=fc_config['fine_fixed_port_x_cells'])
    workers = condition_worker_count(workers, len(normalized_inputs), control)
    versions = {'scipy': scipy_version, **(_bo_versions() if method != 'sobol' else {})}

    norm_initial_candidates: list[list[float]] | None = None
    if initial_candidates is not None:
        norm_initial_candidates = []
        for item in initial_candidates:
            vec = np.asarray(reject_boolean(item), dtype=np.float64)
            if vec.ndim != 1 or vec.size != space.dim or not np.all(np.isfinite(vec)):
                raise ValueError(f'each initial candidate must contain {space.dim} finite numbers')
            norm_initial_candidates.append(vec.tolist())

    cap_ref = space.build_capacity_reference()
    initial_designs, initial_sobol_cursor, init_prescreen, observed_port_masks = select_initial_designs(
        space, n_init=n_init, seed=seed, initial_candidates=norm_initial_candidates, capacity_reference=cap_ref,
    )
    budget = n_init + n_iter * q_batch
    schema = parametric_model_schema(requirements)
    model_cols = list(schema['objective_columns']) + list(schema['extra_constraint_columns'])
    obj_directions = {'pareto_q_dp': {'U': 'maximize', 'R': 'minimize'}, 'min_mass': {'core_mass_kg': 'minimize'}}.get(mode, {'envelope_volume_m3': 'minimize'})
    root = Path(output_dir).resolve()
    frozen: dict[str, Any] = {
        'format': PARAMETRIC_OPTIMIZATION_FORMAT, 'method': method,
        'failure_model': _expected_failure_model_for_method(method),
        'layer1_prescreen_policy': space.layer1_prescreen_policy(),
        'backend': control.backend, 'seed': seed, 'dimension': 3,
        'n_init': n_init, 'n_iter': n_iter, 'q_batch': q_batch,
        'failure_exclusion_radius': excl_radius, 'max_consecutive_failures': max_consecutive_failures,
        'allow_low_re_corners': policy['allow_low_re_corners'],
        'max_low_re_heat_share': policy['max_low_re_heat_share'],
        'allow_df_speed_admission': policy['allow_df_speed_admission'],
        'allow_calibration_transfer': policy['allow_calibration_transfer'],
        'allow_nu_re_extrapolation': False, 'software_versions': versions,
        'parametric_space': space.to_dict(), 'parametric_requirements': deepcopy(requirements),
        'initial_candidates': deepcopy(norm_initial_candidates),
        'conditions': [{'condition_id': cid, 'config': cfg.to_dict(), 'mass_flow_A_kg_s': a, 'mass_flow_B_kg_s': b} for cid, cfg, a, b in normalized_inputs],
    }
    if fc_config is not None:
        frozen['fine_check'] = deepcopy(fc_config)

    if resume_from is not None:
        source_root, saved, saved_input = resume_from
        if saved_input != frozen:
            raise ValueError('saved parametric input or software versions differ from this execution')
        _check_saved_parametric_search(saved, frozen, initial_designs, initial_sobol_cursor, space, requirements, source_root, verify_pending_failure_guard=True)
        from tm1.file_io.file_snapshot import copy_saved_file

        def copy_archive_file(src, dst):
            nonlocal on_output_created
            if on_output_created is not None:
                on_output_created(root); on_output_created = None
            return copy_saved_file(src, dst)

        shutil.copytree(source_root, root, copy_function=copy_archive_file,
                        ignore=lambda d, _: {'optimization.json', '.tm1-study.lock'} if Path(d) == source_root else set())
    else:
        root.mkdir(parents=True, exist_ok=False)
        if on_output_created is not None:
            on_output_created(root)
        write_text(root / 'optimization-input.json', json.dumps(frozen, ensure_ascii=False, allow_nan=False, indent=2) + '\n')

    history: list[dict[str, Any]] = []
    record: dict[str, Any] = {
        **deepcopy(frozen), 'workers': workers, 'design_budget': budget, 'baseline_batches': 0,
        'status': 'running', 'stage': 'initial', 'reason': None, 'stop_reason': None, 'iteration': 0,
        'objective_mode': mode, 'objective_directions': obj_directions, 'model_objectives': model_cols,
        'derived_constraints': deepcopy(schema['derived_constraints']),
        'ref_point': None, 'hypervolume': None,
        'hypervolume_status': 'not_applicable' if mode != 'pareto_q_dp' else 'unavailable',
        'hypervolume_history': [], 'formal_hypervolume': None, 'exploration_hypervolume': None,
        'formal_hypervolume_history': [], 'exploration_hypervolume_history': [],
        'verification_coverage': 'none', 'recommendation_track': 'not_final_checked',
        'recommendation_label_zh': RECOMMENDATION_LABELS_ZH['not_final_checked'],
        'recommendation_revision': 0, 'fine_check_config': deepcopy(fc_config),
        'fine_checks': {}, 'auto_fine_check_deferrals': {},
        'verified_pareto_indices': [], 'formal_verified_pareto_indices': [],
        'exploration_verified_pareto_indices': [], 'recommended_indices': [],
        'verified_pareto_scope': VERIFIED_PARETO_SCOPE,
        'initial_designs': initial_designs.tolist(), 'initial_sobol_cursor': initial_sobol_cursor,
        'analytic_prescreen': {
            'initial': deepcopy(init_prescreen), 'iterations': [],
            'total_tested': init_prescreen['seed_tested'] + init_prescreen['sobol_tested'],
            'total_excluded_analytic': init_prescreen['seed_excluded_analytic'] + init_prescreen['sobol_excluded_analytic'],
            'rejection_counts': deepcopy(init_prescreen['rejection_counts']),
            'analytic_exclusion_ratio': init_prescreen['exclusion_ratio'],
        },
        'proposals': [], 'history': history, 'pareto_indices': [], 'coarse_pareto_indices': [],
        'formal_coarse_pareto_indices': [], 'exploration_coarse_pareto_indices': [],
        'nearest_infeasible_index': None, 'n_evaluated': 0, 'n_usable': 0, 'n_failed': 0,
        'n_feasible': 0, 'n_coarse_formal': 0, 'n_coarse_exploration': 0,
        'consecutive_non_analytic_failures': 0, 'failure_counts': {k: 0 for k in _FAILURE_KINDS},
        'failure_model_summary': _summarize_failure_model(method, ()), 'usable_fraction': None,
        'per_side_accuracy_statement': deepcopy(PER_SIDE_ACCURACY_STATEMENT),
    }
    resumed_exhausted_iteration: int | None = None
    if resume_from is not None:
        history = deepcopy(saved['history'])
        record.update(history=history, proposals=deepcopy(saved['proposals']), ref_point=deepcopy(saved.get('ref_point')),
                      elapsed_s=float(saved.get('elapsed_s', 0.0)), resumed_from=str(source_root))
        saved_ps = saved.get('analytic_prescreen')
        if isinstance(saved_ps, Mapping) and isinstance(saved_ps.get('iterations'), list):
            record['analytic_prescreen']['iterations'] = deepcopy(saved_ps['iterations'])
        if (saved.get('stop_reason') == 'candidate_pool_exhausted' and saved.get('stage') in ('fine_check', 'finished')
                and len(record['analytic_prescreen']['iterations']) == len(record['proposals']) + 1
                and saved.get('iteration') == len(record['proposals']) + 1
                and len(history) == n_init + len(record['proposals']) * q_batch):
            last_ps = record['analytic_prescreen']['iterations'][-1]
            if last_ps.get('iteration') == len(record['proposals']) + 1 and type(last_ps.get('pool_feasible')) is int and 0 <= last_ps['pool_feasible'] < q_batch:
                resumed_exhausted_iteration = len(record['proposals']) + 1
                record.update(stage='fine_check', iteration=resumed_exhausted_iteration, stop_reason='candidate_pool_exhausted',
                              reason=saved.get('reason') or 'Candidate pool exhausted')
        if isinstance(saved.get('fine_check_config'), Mapping):
            active_fc = normalize_fine_check_config(saved['fine_check_config'])
            if active_fc is not None:
                resolve_parametric_fine_grid(space, fine_grid=active_fc['fine_grid'], fine_fixed_port_x_cells=active_fc['fine_fixed_port_x_cells'])
                fc_config = deepcopy(active_fc)
                record['fine_check_config'] = deepcopy(active_fc)
        if isinstance(saved.get('fine_checks'), Mapping):
            record['fine_checks'] = deepcopy(dict(saved['fine_checks']))
        if isinstance(saved.get('auto_fine_check_deferrals'), Mapping):
            record['auto_fine_check_deferrals'] = deepcopy(dict(saved['auto_fine_check_deferrals']))
        if record['fine_checks'] or record['auto_fine_check_deferrals']:
            record['recommendation_revision'] = int(saved.get('recommendation_revision', 0))
            if isinstance(saved.get('fine_check_summary'), Mapping):
                record['fine_check_summary'] = deepcopy(dict(saved['fine_check_summary']))

    port_vars_active = bool(set(space.variables) & PORT_VARIABLES)
    if resume_from is not None and port_vars_active:
        for prop in record['proposals']:
            for x_vec in prop['x_decisions']:
                chk = space.check_analytic_feasibility(x_vec, observed_port_masks=observed_port_masks)
                if not chk['feasible']:
                    raise ValueError(f'resumed parametric proposal failed analytic feasibility: {chk["reasons"]}')
                if chk['port_fraction_state'] is not None and chk['port_mask_signature'] is not None:
                    observed_port_masks.append((chk['port_fraction_state'], chk['port_mask_signature']))

    cursor = 0
    sobol_cursor = int(record['proposals'][-1]['sobol_cursor']) if method == 'sobol' and record['proposals'] and 'sobol_cursor' in record['proposals'][-1] else initial_sobol_cursor
    all_completed_condition_rows: list[dict[str, Any]] = []

    def observations() -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
        rows = [r for r in history if r['status'] == 'completed']
        return (np.asarray([r['x_decision'] for r in rows], dtype=np.float64).reshape(-1, space.dim),
                np.asarray([r['model_y'] for r in rows], dtype=np.float64).reshape(-1, len(model_cols)), rows)

    def evaluated_and_failed_x() -> tuple[np.ndarray, np.ndarray]:
        return (np.asarray([r['x_decision'] for r in history if r['status'] in ('completed', 'failed')], dtype=np.float64).reshape(-1, space.dim),
                np.asarray([r['x_decision'] for r in history if r['status'] == 'failed'], dtype=np.float64).reshape(-1, space.dim))

    def trailing_failures(limit: int | None = None) -> int:
        count = 0
        for row in reversed(history if limit is None else history[:limit]):
            if row['status'] == 'failed':
                count += 1
            elif row['status'] == 'completed':
                break
        return count

    def record_iteration_prescreen(entry: dict[str, Any]) -> None:
        iters_list = record['analytic_prescreen']['iterations']
        if iters_list and iters_list[-1].get('iteration') == entry['iteration']:
            iters_list[-1] = entry
        else:
            iters_list.append(entry)

    def refresh_prescreen_totals() -> None:
        init_p = record['analytic_prescreen']['initial']
        tested = int(init_p['seed_tested'] + init_p['sobol_tested'])
        excl = int(init_p['seed_excluded_analytic'] + init_p['sobol_excluded_analytic'])
        rej = _empty_stage_rejection_counts()
        for src in (init_p, *record['analytic_prescreen']['iterations']):
            if src is not init_p:
                tested += int(src['pool_total']); excl += int(src['excluded_analytic'])
            rc = src.get('rejection_counts')
            if isinstance(rc, Mapping):
                for stage in PRESCREEN_REJECTION_STAGES:
                    rej[stage] += int(rc.get(stage, 0))
        record['analytic_prescreen'].update(
            total_tested=tested, total_excluded_analytic=excl, rejection_counts=rej,
            analytic_exclusion_ratio=float(excl / tested) if tested > 0 else 0.0,
        )

    started, prior_elapsed = perf_counter(), float(record.get('elapsed_s', 0.0))
    batch_started: float | None = None
    proposal_started: float | None = None
    condition_states: list[dict[str, Any]] = []

    def notify() -> None:
        if on_update is None:
            return
        now = perf_counter()
        finished = [r for r in history if r['status'] in ('completed', 'failed') and 'elapsed_s' in r]
        proposals = record['proposals']
        pending_p = max(0, n_iter - len(proposals)) if method != 'sobol' else 0
        eta: float | None = None
        if finished and (not pending_p or proposals):
            mb = float(np.mean([r['elapsed_s'] for r in finished]))
            eta = max(0, budget - len(finished)) * mb - (min(now - batch_started, mb) if batch_started is not None else 0.0)
            if pending_p:
                mp = float(np.mean([r['elapsed_s'] for r in proposals]))
                eta += pending_p * mp - (min(now - proposal_started, mp) if proposal_started is not None else 0.0)
            eta = max(0.0, eta)
        if record['status'] != 'running':
            eta = 0.0 if record['status'] == 'completed' else None
        on_update(dict(report=deepcopy(record), conditions=deepcopy(condition_states), elapsed_s=prior_elapsed + now - started, eta_s=eta))

    def batch_update(states: list[dict[str, Any]]) -> None:
        nonlocal condition_states
        condition_states = states
        notify()

    notifications: dict[str, Any] = {**({'on_update': batch_update} if on_update is not None else {}), **({'pause_check': pause_check} if pause_check is not None else {})}

    def publish(primary_error: BaseException | None = None) -> None:
        try:
            _, values, rows = observations()
            n_obj = 2 if mode == 'pareto_q_dp' else 1
            feas_m = np.asarray([bool(r['feasible']) for r in rows], dtype=bool)
            formal_m = np.asarray([bool(r['feasible']) and bool(r.get('coarse_formal_eligible')) for r in rows], dtype=bool)
            expl_m = np.asarray([bool(r['feasible']) and bool(r.get('coarse_exploration_eligible')) and not bool(r.get('coarse_formal_eligible')) for r in rows], dtype=bool)
            obj_vals = values[:, :n_obj]
            c_idx = [r['index'] for r, k in zip(rows, _pareto_mask_max(obj_vals, valid=feas_m)) if k]
            f_idx = [r['index'] for r, k in zip(rows, _pareto_mask_max(obj_vals, valid=formal_m)) if k]
            e_idx = [r['index'] for r, k in zip(rows, _pareto_mask_max(obj_vals, valid=expl_m)) if k]
            failed_rows = [r for r in history if r['status'] == 'failed']
            n_eval, n_feas = len(rows) + len(failed_rows), int(np.count_nonzero(feas_m))
            counts = {k: 0 for k in _FAILURE_KINDS}
            for fr in failed_rows:
                k = str(fr.get('failure_kind', 'other'))
                counts[k if k in counts else 'other'] += 1
            record.update(
                pareto_indices=c_idx, coarse_pareto_indices=c_idx,
                formal_coarse_pareto_indices=f_idx, exploration_coarse_pareto_indices=e_idx,
                n_feasible=n_feas,
                n_coarse_formal=sum(bool(r.get('coarse_formal_eligible')) for r in rows),
                n_coarse_exploration=sum(bool(r.get('coarse_exploration_eligible')) for r in rows),
                nearest_infeasible_index=(int(min(rows, key=lambda r: (float(r['objectives']['max_violation']), int(r['index'])))['index']) if n_feas == 0 and rows else None),
                n_evaluated=n_eval, n_usable=len(rows), n_failed=len(failed_rows),
                usable_fraction=float(len(rows) / n_eval) if n_eval > 0 else None,
                consecutive_non_analytic_failures=trailing_failures(), failure_counts=counts,
            )
            if mode == 'pareto_q_dp':
                ref_pt = record.get('ref_point')
                if ref_pt is not None and rows:
                    record.update(
                        hypervolume=compute_hypervolume(obj_vals, ref_pt, feasible_mask=feas_m),
                        formal_hypervolume=compute_hypervolume(obj_vals, ref_pt, feasible_mask=formal_m),
                        exploration_hypervolume=compute_hypervolume(obj_vals, ref_pt, feasible_mask=expl_m),
                        hypervolume_status='available',
                    )
                else:
                    record.update(hypervolume=None, formal_hypervolume=None, exploration_hypervolume=None, hypervolume_status='unavailable')
                hv_h, fhv_h, ehv_h = [], [], []
                if ref_pt is not None:
                    sy, sf, sfo, sex = [], [], [], []
                    for r in history:
                        if r['status'] not in ('completed', 'failed'):
                            continue
                        if r['status'] == 'completed':
                            sy.append(r['model_y'][:2])
                            isf = bool(r['feasible']); isfo = isf and bool(r.get('coarse_formal_eligible'))
                            sf.append(isf); sfo.append(isfo); sex.append(isf and bool(r.get('coarse_exploration_eligible')) and not isfo)
                        hv_h.append(compute_hypervolume(sy, ref_pt, feasible_mask=sf))
                        fhv_h.append(compute_hypervolume(sy, ref_pt, feasible_mask=sfo))
                        ehv_h.append(compute_hypervolume(sy, ref_pt, feasible_mask=sex))
                record.update(hypervolume_history=hv_h, formal_hypervolume_history=fhv_h, exploration_hypervolume_history=ehv_h)
            else:
                record.update(ref_point=None, hypervolume=None, formal_hypervolume=None, exploration_hypervolume=None,
                              hypervolume_status='not_applicable', hypervolume_history=[], formal_hypervolume_history=[], exploration_hypervolume_history=[])
            refresh_prescreen_totals()
            record['failure_model_summary'] = _summarize_failure_model(method, record['proposals'])
            apply_parametric_recommendations(record, fine_check_config=fc_config)
            record['elapsed_s'] = prior_elapsed + perf_counter() - started
            with _acquire_study_lock(root):
                write_text(root / 'optimization.json', json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
        except Exception as save_error:
            if primary_error is None:
                raise
            primary_error.add_note(f'Could not save {root / "optimization.json"}: {save_error!r}')
            _log.exception('Could not save parametric optimization checkpoint')
            raise primary_error
        try:
            notify()
        except Exception as callback_error:
            if primary_error is None:
                raise
            primary_error.add_note(f'Search update failed: {callback_error}')
            raise primary_error

    def check_stop() -> None:
        control.check_cancelled()
        if pause_check is not None and pause_check():
            raise PausedRun(root / 'optimization.json')

    def set_stage(stage: str) -> None:
        record['stage'] = stage; publish(); check_stop()

    highest_progress = int(100 * sum(r['status'] in ('completed', 'failed') for r in history) / max(budget, 1))

    def batch_control(unit: int) -> RunControl:
        highest = 0
        def progress(percent: int) -> None:
            nonlocal highest, highest_progress
            highest = max(highest, percent)
            highest_progress = max(highest_progress, int(100 * (unit + highest / 100.0) / max(budget, 1)))
            control.report_progress(highest_progress)
        return replace(control, progress=progress if control.progress is not None else None)

    def evaluate_batch(conds: Sequence[ConditionInput], directory: str, unit: int) -> dict[str, Any]:
        return evaluate_compact_condition_batch(
            conds, output_dir=root / directory, baseline=None, control=batch_control(unit), workers=workers,
            resume_saved=resume_from is not None, allow_nu_re_extrapolation=False,
            allow_low_re_corners=policy['allow_low_re_corners'], max_low_re_heat_share=policy['max_low_re_heat_share'],
            allow_df_speed_admission=policy['allow_df_speed_admission'], allow_calibration_transfer=policy['allow_calibration_transfer'],
            mid_solve_checkpoint=False, low_re_eligibility_cap=policy['max_low_re_heat_share'],
            include_low_re_margin=policy['allow_low_re_corners'], collect_water_subcooling_margin=True, **notifications,
        )

    def evaluate_design(x: np.ndarray, iteration: int) -> bool:
        nonlocal batch_started, condition_states, cursor
        previous = deepcopy(history[cursor]) if cursor < len(history) else None
        if previous is None:
            x_list = np.asarray(x, dtype=np.float64).tolist()
            row: dict[str, Any] = {
                'index': cursor, 'iteration': iteration, 'phase': 'initial' if iteration == 0 else 'iteration',
                'x_decision': x_list, 'params': space.decode_decision(x_list), 'directory': f'design_{cursor:04d}',
                'status': 'running', 'reason': None, 'objectives': None, 'constraint_checks': None,
                'model_y': None, 'feasible': None, 'coarse_formal_eligible': None, 'coarse_exploration_eligible': None,
                'point_verification_status': None, 'condition_eligibility': None, 'drag_sources': None,
                'water_subcooling_margin': None,
            }
            history.append(row)
        else:
            row = history[cursor]
        cursor += 1
        check_stop()
        if row['status'] == 'failed':
            batch_control(row['index']).report_progress(100)
            return trailing_failures(cursor) >= max_consecutive_failures
        if row['status'] != 'completed':
            row.update(status='running', reason=None); row.pop('failure_kind', None)
        condition_states, batch_started = [], perf_counter()
        publish()
        primary_error: BaseException | None = None
        try:
            check_stop()
            result = evaluate_batch(space.build_condition_configs(row['x_decision']), row['directory'], row['index'])
            if result['status'] != 'completed':
                if previous is not None and previous['status'] == 'completed':
                    raise ValueError('retained parametric design no longer has a completed batch')
                if _batch_has_fatal_failure(result):
                    raise RuntimeError(f'fatal non-physical condition failure in {row["directory"]}: {result.get("reason")}')
                row.update(
                    status='failed', reason=result.get('reason') or 'condition batch failed',
                    failure_kind=_batch_failure_kind(result), objectives=None, constraint_checks=None,
                    model_y=None, feasible=None, coarse_formal_eligible=None, coarse_exploration_eligible=None,
                    point_verification_status=None,
                    condition_eligibility={c['condition_id']: c.get('eligibility') for c in result.get('conditions', ())},
                    drag_sources=None,
                    water_subcooling_margin=_extract_water_margins_from_batch_doc(result, ids, stage='raw_coarse', require_present=True),
                )
                return trailing_failures(cursor) >= max_consecutive_failures

            summaries = result['summaries']
            objectives, checks = evaluate_parametric_observation(summaries, requirements)
            y = parametric_model_observation(objectives, requirements)
            if not np.all(np.isfinite(y)):
                raise ValueError('completed parametric condition batch returned nonfinite objectives')
            cond_elig = {cid: summaries[cid].get('eligibility') for cid in ids}
            coarse_formal, coarse_expl = _summarize_coarse_qualification(cond_elig, ids)
            design_cond_rows = list(result.get('conditions', ()))
            basis_check = check_study_drag_basis_consistency([*all_completed_condition_rows, *design_cond_rows])
            if not basis_check['consistent']:
                raise ValueError('parametric study mixed incompatible per-side drag sources: ' + '; '.join(basis_check['signatures']))
            all_completed_condition_rows.extend(design_cond_rows)
            saved_fc = (record.get('fine_checks') or {}).get(str(row['index']))
            pvs = saved_fc.get('point_verification_status') if isinstance(saved_fc, Mapping) and saved_fc.get('point_verification_status') else 'pending_fine_check'
            row.pop('failure_kind', None)
            row.update(
                status='completed', reason=None, objectives=objectives, constraint_checks=checks, model_y=y,
                feasible=bool(objectives['feasible']), coarse_formal_eligible=coarse_formal,
                coarse_exploration_eligible=coarse_expl, point_verification_status=pvs,
                condition_eligibility=cond_elig, drag_sources=_summarize_design_drag_sources(design_cond_rows),
                water_subcooling_margin=_extract_water_margins_from_batch_doc(result, ids, stage='raw_coarse', require_present=True),
            )
            if mode == 'pareto_q_dp' and record.get('ref_point') is None:
                record['ref_point'] = parametric_reference_point(requirements, n_completed=1)
            return False
        except (CancelledError, PausedRun) as exc:
            primary_error = exc
            if previous is None or previous['status'] != 'completed':
                row.update(status='paused' if isinstance(exc, PausedRun) else 'cancelled', reason=str(exc))
            raise
        except Exception as exc:
            primary_error = exc
            record.update(status='failed', stop_reason='fatal_error')
            if record.get('fine_checks') or record.get('auto_fine_check_deferrals'):
                record.update(fine_checks={}, auto_fine_check_deferrals={}, recommendation_revision=0)
                for hr in history:
                    if isinstance(hr, dict):
                        for fk in ('fine_check_directory', 'fine_objectives', 'rounded_x_decision', 'rounded_params',
                                   'rounded_coarse_objectives', 'rounding_delta_U', 'rounding_delta_R', 'fine_low_re_heat_share_max'):
                            hr.pop(fk, None)
                        if hr.get('status') == 'completed':
                            hr['point_verification_status'] = 'pending_fine_check'
            row.pop('failure_kind', None)
            row.update(status='error', reason=f'{type(exc).__name__}: {exc}', objectives=None, constraint_checks=None,
                       model_y=None, feasible=None, coarse_formal_eligible=None, coarse_exploration_eligible=None,
                       point_verification_status=None, drag_sources=None)
            raise
        finally:
            row['elapsed_s'] = float(previous['elapsed_s']) if previous is not None and previous['status'] == 'completed' else float((previous or {}).get('elapsed_s', 0.0)) + perf_counter() - batch_started
            batch_started = None
            try:
                publish(primary_error)
            finally:
                primary_error = None

    entered_fine_check = False
    fc_progress: dict[str, Any] = {'revision': int(record.get('recommendation_revision', 0)), 'fine_check_config': deepcopy(fc_config)}

    def finalize_after_fine_check(primary_error: BaseException | None = None) -> None:
        try:
            with _acquire_study_lock(root):
                report_path = root / 'optimization.json'
                on_disk = json.loads(report_path.read_text(encoding='utf-8'))
                disk_fc = normalize_fine_check_config(on_disk['fine_check_config']) if isinstance(on_disk.get('fine_check_config'), Mapping) else None
                eff_fc = disk_fc if disk_fc is not None else fc_config
                if primary_error is not None and (int(on_disk.get('recommendation_revision', 0)) != int(fc_progress['revision']) or (disk_fc is not None and disk_fc != fc_progress['fine_check_config'])):
                    history[:] = on_disk['history']; record.clear(); record.update(on_disk); record['history'] = history
                    return
                on_disk['elapsed_s'] = prior_elapsed + perf_counter() - started
                if primary_error is None:
                    on_disk['stage'] = 'finished'
                elif isinstance(primary_error, (CancelledError, PausedRun)):
                    on_disk.update(status='paused' if isinstance(primary_error, PausedRun) else 'cancelled', stage='fine_check', reason=str(primary_error))
                    apply_parametric_recommendations(on_disk, fine_check_config=eff_fc)
                else:
                    on_disk.update(status='failed', stop_reason='fatal_error', reason=f'{type(primary_error).__name__}: {primary_error}')
                    apply_parametric_recommendations(on_disk, fine_check_config=eff_fc)
                write_text(report_path, json.dumps(on_disk, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
                history[:] = on_disk['history']; record.clear(); record.update(on_disk); record['history'] = history
        except Exception as save_error:
            if primary_error is None:
                raise
            primary_error.add_note(f'Could not save {root / "optimization.json"}: {save_error!r}')
            raise primary_error
        try:
            notify()
        except Exception as callback_error:
            if primary_error is None:
                raise
            primary_error.add_note(f'Search update failed: {callback_error}')
            raise primary_error

    def maybe_run_auto_fine_checks() -> None:
        nonlocal entered_fine_check
        if record['status'] != 'completed' or fc_config is None:
            return
        if not fc_config['enabled']:
            apply_parametric_recommendations(record, fine_check_config=fc_config)
            return
        record['stage'] = 'fine_check'; publish()
        fc_progress.update(revision=int(record.get('recommendation_revision', 0)), fine_check_config=deepcopy(fc_config))
        entered_fine_check = True
        try:
            updated = run_automatic_fine_checks(
                root, output_dir=None, fine_check=fc_config, expected_revision=int(record.get('recommendation_revision', 0)),
                control=control, workers=workers, pause_check=pause_check, _progress=fc_progress,
            )
        except StaleRecommendationError as exc:
            _log.warning('Built-in automatic fine checks stopped after concurrent recommendation update: %s', exc)
            return
        history[:] = updated['history']; record.clear(); record.update(updated); record['history'] = history

    def _finish_early(stop_reason: str, reason: str) -> dict[str, Any]:
        n_usable_now = len(observations()[2])
        if stop_reason == 'consecutive_non_analytic_failures' and n_usable_now < 2 and mode == 'pareto_q_dp' and (n_iter > 0 and method != 'sobol' or n_usable_now == 0):
            record['ref_point'] = None
        record.update(status='completed' if n_usable_now > 0 else 'failed', stage='finished', stop_reason=stop_reason, reason=reason)
        maybe_run_auto_fine_checks()
        return record

    publish()
    primary_error: BaseException | None = None
    try:
        check_stop()
        if resumed_exhausted_iteration is None:
            record['stage'] = 'initial'
        for x in initial_designs:
            if evaluate_design(x, 0):
                return _finish_early('consecutive_non_analytic_failures', f'Stopped after {trailing_failures()} consecutive non-analytic design failures (limit K_fail_stop={max_consecutive_failures})')

        initial_rows = [r for r in history[:n_init] if r['status'] == 'completed']
        if mode == 'pareto_q_dp':
            record['ref_point'] = parametric_reference_point(requirements, n_completed=len(initial_rows))
        if n_iter > 0 and method != 'sobol' and not _bo_has_two_distinct_usable_initial_designs(history, n_init, space.dim):
            record.update(ref_point=None, status='failed', stage='finished', stop_reason='insufficient_usable_initial_designs',
                          reason='BO requires at least two distinct usable initial designs')
            return record

        publish()
        for iteration in range(1, n_iter + 1):
            check_stop()
            replaying = iteration <= len(record['proposals'])
            if resumed_exhausted_iteration is None:
                record.update(stage='evaluation' if replaying else 'proposal', iteration=iteration)
            condition_states, proposal_started = [], perf_counter()
            publish()
            if replaying:
                proposed = np.asarray(record['proposals'][iteration - 1]['x_decisions'], dtype=np.float64)
            elif resumed_exhausted_iteration == iteration:
                return _finish_early('candidate_pool_exhausted', saved.get('reason') or 'Candidate pool exhausted')
            elif method == 'sobol':
                eval_x, _ = evaluated_and_failed_x()
                try:
                    proposed, sobol_cursor, step_stats = _propose_sobol_step(
                        space, seed=seed, sobol_cursor=sobol_cursor, q_batch=q_batch,
                        evaluated_X=eval_x, observed_port_masks=observed_port_masks, capacity_reference=cap_ref,
                    )
                except _CandidatePoolExhausted as exc:
                    record_iteration_prescreen({'iteration': iteration, **exc.stats})
                    return _finish_early('candidate_pool_exhausted', str(exc))
                record_iteration_prescreen({'iteration': iteration, **step_stats})
                record['proposals'].append({
                    'iteration': iteration, 'x_decisions': proposed.tolist(), 'elapsed_s': perf_counter() - proposal_started,
                    'prescreen_elapsed_s': step_stats['prescreen_elapsed_s'], 'fit_elapsed_s': 0.0, 'acq_elapsed_s': 0.0, 'sobol_cursor': sobol_cursor,
                })
            else:
                X_obs, Y_obs, obs_rows = observations()
                eval_x, fail_x = evaluated_and_failed_x()
                prefix_rows = [r for r in history if r['status'] in ('completed', 'failed')]
                anchor_set = set(record['coarse_pareto_indices'])
                anchors_x = np.asarray([r['x_decision'] for r in obs_rows if r['index'] in anchor_set], dtype=np.float64).reshape(-1, space.dim)
                try:
                    proposed, ps = _propose_parametric_bo(
                        space, X_obs, Y_obs, requirements, record.get('ref_point'), method=method, q_batch=q_batch,
                        seed=seed + iteration, evaluated_X=eval_x, failed_X=fail_x, anchors_X=anchors_x,
                        history_prefix=prefix_rows, condition_ids=ids, allow_low_re_corners=allow_low_re_corners,
                        max_low_re_heat_share=max_low_re_heat_share, failure_exclusion_radius=excl_radius,
                        observed_port_masks=observed_port_masks, capacity_reference=cap_ref, on_stage=set_stage,
                    )
                except _CandidatePoolExhausted as exc:
                    record_iteration_prescreen({'iteration': iteration, **exc.stats})
                    return _finish_early('candidate_pool_exhausted', str(exc))
                record_iteration_prescreen({'iteration': iteration, **{k: ps[k] for k in ('pool_total', 'pool_feasible', 'excluded_dedupe', 'excluded_failure_radius', 'excluded_analytic', 'rejection_counts', 'replaced_feasible', 'rounds_used', 'rounds', 'has_feasible_anchors', 'exclusion_ratio')}})
                record['proposals'].append({
                    'iteration': iteration, 'x_decisions': proposed.tolist(), 'elapsed_s': perf_counter() - proposal_started,
                    **{k: ps[k] for k in ('prescreen_elapsed_s', 'fit_elapsed_s', 'acq_elapsed_s', 'acq_values', 'failure_model_active', 'failure_fit_elapsed_s', 'failure_eval_elapsed_s', 'failure_train_usable', 'failure_train_failed', 'failure_margin_channels', 'failure_residual_active', 'failure_guard_mode', 'failure_p_min', 'base_acq_values', 'selected_p_usable', 'selected_log_p_usable', 'pool_p_usable_summary')},
                })
            if not replaying and port_vars_active:
                for x_vec in proposed:
                    chk = space.check_analytic_feasibility(x_vec)
                    if chk['port_fraction_state'] is not None and chk['port_mask_signature'] is not None:
                        observed_port_masks.append((chk['port_fraction_state'], chk['port_mask_signature']))
            if proposed.shape != (q_batch, space.dim) or not np.all(np.isfinite(proposed)) or np.any(proposed < space.lower) or np.any(proposed > space.upper):
                raise ValueError('proposed parametric decisions must be finite and inside box bounds')
            proposal_started = None
            if resumed_exhausted_iteration is None:
                record['stage'] = 'evaluation'
            publish()
            for x in proposed:
                if evaluate_design(x, iteration):
                    return _finish_early('consecutive_non_analytic_failures', f'Stopped after {trailing_failures()} consecutive non-analytic design failures (limit K_fail_stop={max_consecutive_failures})')

        check_stop()
        usable_rows = observations()[2]
        if not usable_rows and mode == 'pareto_q_dp':
            record['ref_point'] = None
        record.update(status='completed' if usable_rows else 'failed', stage='finished', reason=None if usable_rows else 'No usable design observations')
        maybe_run_auto_fine_checks()
        if usable_rows:
            control.report_progress(100)
    except (CancelledError, PausedRun) as exc:
        primary_error = exc
        record.update(status='paused' if isinstance(exc, PausedRun) else 'cancelled', reason=str(exc))
        raise
    except Exception as exc:
        primary_error = exc
        record.update(status='failed', stop_reason='fatal_error', reason=f'{type(exc).__name__}: {exc}')
        for row in history:
            if row['status'] == 'running':
                row.pop('failure_kind', None); row.update(status='error', reason=record['reason'])
        raise
    finally:
        try:
            if entered_fine_check:
                finalize_after_fine_check(primary_error)
            else:
                publish(primary_error)
        finally:
            primary_error = None
    return record
