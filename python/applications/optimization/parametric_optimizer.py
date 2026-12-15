"""Parametric 3D Bayesian optimization engine, failure rules, coarse persistence, and fine checks.

This module implements ``optimization_parametric_v1`` independently from the
continuous-field D1 path in ``multi_condition_optimizer.py``. Proposals use a
pre-filtered discrete candidate pool (Layer 1 analytic feasibility on both raw
and rounded designs, deduplication, and normalized L-infinity failure
exclusion). When at least one non-analytic physical failure is observed or any
converged water condition drops below ``15.0 K`` subcooling margin, BO
proposals activate the decoupled two-channel failure model
``gp_failure_handling_v1`` (continuous water-subcooling and low-Re margin GP
channels plus an orthogonal residual usability GP) together with the locked
``G-1`` override guard (``p_min = 0.70``) and feasibility-first fallback in log
space without altering the objective GP or ``X_baseline``. Automatic and
on-demand fine-grid verification and formal-first recommendations live in
``parametric_fine_check.py``.
"""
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
    saved_condition_config,
    validate_condition_water_subcooling_margin,
)
from .parametric_fine_check import (
    DEFAULT_CONSECUTIVE_FAILURE_STOP,
    DEFAULT_FAILURE_EXCLUSION_RADIUS,
    FINE_CHECK_WATER_SUBCOOLING_TIER_K,
    PARAMETRIC_OPTIMIZATION_FORMAT,
    RECOMMENDATION_LABELS_ZH,
    VERIFIED_PARETO_SCOPE,
    StaleRecommendationError,
    _acquire_study_lock,
    _batch_has_fatal_failure,
    _check_runtime_preparation_extrap_policy,
    _extract_space_kwargs,
    _extract_water_margins_from_batch_doc,
    _outside_saved_search,
    _saved_conditions,
    _validate_layer1_prescreen_policy,
    _validate_saved_parametric_policy as _validate_saved_parametric_policy_base,
    apply_parametric_recommendations,
    audit_fine_check_evidence,
    expected_study_recommendation_summary,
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
DEFAULT_POOL_GLOBAL = 2048
DEFAULT_POOL_LOCAL = 512
DEFAULT_POOL_MAX_GLOBAL = 16384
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
    """Compute top-level failure_model_summary directly from recorded proposals."""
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
    """Raised when deterministic pool expansion finds fewer than q_batch valid candidates."""

    def __init__(self, stats: dict[str, Any]):
        super().__init__('No analytically feasible, non-excluded candidates remained in the expanded discrete pool')
        self.stats = stats


def _bo_versions() -> dict[str, str]:
    """Import optional BO dependencies before spending any physical evaluations."""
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
    """Boolean mask of non-dominated rows under maximization semantics."""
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
    """Compute exact 2D dominated hypervolume under maximization of (U, -R) without Torch."""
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
    # Deduplicate identical objective points, then sort by x ascending (y strictly descending).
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
    """Compute min L-infinity distance in unit space from each row of U_cand to U_ref."""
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
    """Keep rows in order while discarding duplicates within L-infinity <= tol."""
    n = U.shape[0]
    if n <= 1:
        return np.ones(n, dtype=bool)
    keep = np.ones(n, dtype=bool)
    # Query slightly above tol for floating-point safety, then verify exact <= tol in index order.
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
    """Draw deterministic truncated-Gaussian perturbations around feasible anchor points in (0, 1)^d."""
    dim = anchors_unit.shape[1]
    if n_local <= 0 or anchors_unit.shape[0] == 0:
        return np.empty((0, dim), dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, anchors_unit.shape[0], size=n_local)
    centers = anchors_unit[idx]
    samples = centers + rng.normal(0.0, sigma, size=(n_local, dim))
    # Keep the deterministic 8-pass vectorized sequence for interior draws.
    for _ in range(8):
        oob = (samples <= 0.0) | (samples >= 1.0)
        if not np.any(oob):
            return samples
        redraw = centers + rng.normal(0.0, sigma, size=(n_local, dim))
        samples = np.where(oob, redraw, samples)
    # Continue deterministic rejection resampling only on remaining out-of-box coordinates (no boundary clipping).
    oob = (samples <= 0.0) | (samples >= 1.0)
    while np.any(oob):
        n_oob = int(np.count_nonzero(oob))
        samples[oob] = centers[oob] + rng.normal(0.0, sigma, size=n_oob)
        oob = (samples <= 0.0) | (samples >= 1.0)
    return samples


def _next_power_of_two(n: int) -> int:
    return 1 << (max(n, 1) - 1).bit_length()


def _sobol_block_unit(dim: int, seed: int, count: int, *, skip: int = 0) -> np.ndarray:
    """Draw ``count`` deterministic scrambled Sobol points in [0, 1]^d starting at index ``skip``."""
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
    """Select and freeze ``n_init`` distinct analytically feasible initial designs before 3D solves."""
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
        # Screen in chunks so we rarely screen more points than needed while preserving exact order.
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
    """Build and pre-filter a discrete candidate pool with up to two deterministic expansion rounds."""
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

    # Initial round + up to 2 deterministic expansion rounds, capped at pool_max_global.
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

        # 1. Dedupe against previously evaluated designs.
        if eval_unit.shape[0] > 0:
            keep = _linf_min_distances(pool_unit, eval_unit) > dedupe_tol
        else:
            keep = np.ones(n_raw, dtype=bool)
        excluded_dedupe = int(np.count_nonzero(~keep))
        total_excluded_dedupe += excluded_dedupe

        # 2. Failure exclusion radius around non-analytic failure points.
        if failure_exclusion_radius > 0.0 and fail_unit.shape[0] > 0 and np.any(keep):
            alive_idx = np.flatnonzero(keep)
            far = _linf_min_distances(pool_unit[alive_idx], fail_unit) > failure_exclusion_radius
            excluded_failure = int(np.count_nonzero(~far))
            keep[alive_idx[~far]] = False
        else:
            excluded_failure = 0
        total_excluded_failure += excluded_failure

        # 3. Full Layer 1 analytic pre-screen (ordered stages).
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

        # 4. Dedupe within the surviving pool.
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
    """Return True iff reject explicitly names a low-Re heat-share cap exceedance on side."""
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
    """Return True iff an unapproved_rejects token is an allowed low-Re companion of violating_sides.

    Matches verification_policy.py:454-467 and research_admission.py:609 without ever
    allowing high-Re tokens (such as ``outside the permitted range`` or
    ``unapproved_nu_re_extrapolation``).
    """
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
    """Build active continuous margin channels (water subcooling, low-Re) and residual failures.

    Trigger state is separated from fittable channels:
    - ``trigger_active`` is True when ``n_failed >= 1`` or any converged water condition
      records ``margin_min_lo_K < water_subcooling_activate_K`` (proactive D2-D activation).
    - Channel 1 keys are 3-tuples ``(kind, cid, side)`` in deterministic order:
      all ``'water_subcooling'`` channels first, then ``'low_re_heat_share'`` channels.
      * ``('water_subcooling', cid, side)``: finite ``margin_min_lo_K`` values across
        converged prefix observations; active when ``len >= 2``, range ``> 1e-3 K``, and
        (``n_failed >= 1`` or ``min_margin < water_subcooling_activate_K``). Target
        ``g = T_buf - m`` (feasible iff ``<= 0``). Never exempts failures from Channel 2.
      * ``('low_re_heat_share', cid, side)``: active only when ``n_failed >= 1``,
        ``allow_low_re_corners == True``, ``max_low_re_heat_share < 1.0``, ``len >= 2``,
        and spread ``> min_spread``. Target ``g = share - tau``.
    - Channel 2 (residual binary GP): every failed row enters Channel 2 unless every
      rejected condition is explained exclusively by active ``low_re_heat_share``
      overshoots with explicit low-Re heat-share exceedance tokens and no unrelated rejects.
    """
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

    # 1a. Continuous water-subcooling margin channels.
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

    # 1b. Continuous low-Re heat-share margin channels (dormant at 0 failures or cap >= 1.0).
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
    """Run failure-model GP fitting and evaluation on 1 Torch CPU thread and restore prior count."""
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
    """Run failure-model GP construction, fitting, and evaluation in float64 and restore caller dtype."""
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
    """Fit one continuous margin SingleTaskGP (C1_default_rbf_obs) in an isolated RNG context.

    Uses BoTorch defaults (ConstantMean, ARD RBFKernel with Hvarfner dimension-scaled
    lengthscale prior, default GaussianLikelihood, Standardize(m=1)) over unit inputs.
    Target ``margin_y`` is feasible iff ``<= 0`` (``T_buf - margin`` for water subcooling,
    ``low_re_heat_share - max_low_re_heat_share`` for low-Re applicability).
    """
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
    """Evaluate closed-form log Phi(-mu_g / std_pred) with observation noise, returning shape (B,)."""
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
    """Fit the orthogonal residual binary usability SingleTaskGP (S4b) in an isolated Torch RNG context.

    Binds the approved S4b configuration: ConstantMean, ScaleKernel(Matern 5/2 ARD,
    GammaPrior(3, 6), GreaterThan(0.15, transform=None, initial_value=0.35),
    outputscale_prior=GammaPrior(2, 0.15)), GaussianLikelihood(LogNormalPrior(-4, 1),
    Interval(1e-4, 0.05, transform=None, initial_value=min(mode, 0.02))), and
    Standardize(m=1) over normalized unit inputs.
    """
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
    """Evaluate closed-form log Phi((mu - 0.5) / std) on the latent posterior, returning shape (B,)."""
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
    """Evaluate joint log P_ok(X) = sum_m log P_m(X) + log P_res(X) in log space, shape (B,)."""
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
    """Evaluate joint log P_ok once across the filtered pool and compute safe-set summary."""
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
    """Evaluate a base log acquisition over a 2D candidate tensor in chunks with finiteness checks."""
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
    """Extract active channels from prefix rows and fit margin and optional residual GPs."""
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
    """Select ``q_batch`` distinct pool candidates under the G-1(p_min) guard.

    Single-batch contract: callers must pass a fresh ``acq_base`` instance per
    proposal batch. Restores ``acq_base.X_pending`` in ``finally``.

    Uses one exact float64 threshold ``log_p_min = math.log(p_min)``:
    - Safe subset: ``log_p >= log_p_min`` (size ``k``).
    - If ``k >= q_batch`` (``guard_mode = 'floor_active'``): sequentially pick
      from remaining safe candidates by ``argmax(base_acq(X | pending) + log_p)``
      with ties broken by lowest original pool index.
    - If ``k < q_batch`` (``guard_mode = 'feasibility_first_fallback'``): pick
      the first ``k`` safe candidates by ``base_acq(X | pending) + log_p``, then
      pick the remaining ``q_batch - k`` candidates from below-floor candidates by
      exact lexicographic ``(log_p desc, base_acq desc, orig_pool_idx asc)``.
    """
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
    """Wrap an acquisition function to reject non-finite values before argmax."""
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
    """Propose ``q_batch`` parametric designs via pre-filtered discrete pool selection.

    Independent from ``multi_condition_optimizer._propose_bo``. Supports explicit
    two-objective ``[U, -R]`` projection with derived M2 / explicit M1 / outlet
    constraints for ``qlognehvi`` and single-objective ``-core_mass_kg`` or
    ``-envelope_volume_m3`` with explicit performance constraints for ``qlognei``.
    When ``len(failed_X) >= 1`` or any converged water condition drops below
    ``15.0 K`` subcooling margin, activates the decoupled two-channel failure
    model ``gp_failure_handling_v1`` and the ``G-1(0.70)`` override guard without
    changing the objective GP or ``X_baseline``.
    """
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
    # Match each selected discrete unit point back to its exact screened pool_phys row (no off-pool fallback).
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
    # Authoritative analytic check on every proposed design before leaving proposal stage.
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
    """Advance the paired scrambled Sobol stream with analytic pre-screen and deduplication."""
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
    """Build a design-level drag-source summary from this design's own condition rows only."""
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
    """Aggregate coarse formal and exploration qualification using direct shared verification policy fields."""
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


def _verify_saved_design_batch(
    source_root: Path,
    row: Mapping[str, Any],
    space: ParametricSpace,
    frozen: Mapping[str, Any],
    expected_cids: Sequence[str],
) -> dict[str, Any] | None:
    """Verify saved design batch.json and batch-input.json against policy, inputs, and fatal-error rules."""
    index = int(row['index'])
    status = row['status']
    batch_dir = source_root / row['directory']
    batch_path = batch_dir / 'batch.json'
    if not batch_path.is_file():
        if status in ('completed', 'failed'):
            raise ValueError(f'{status} parametric design {index} is missing saved batch.json evidence')
        return None
    batch_doc = json.loads(batch_path.read_text(encoding='utf-8'))
    if not isinstance(batch_doc, dict):
        raise ValueError(f'parametric design {index} batch.json must be a JSON object')
    if batch_doc.get('format') != 'condition_batch_v1' or batch_doc.get('backend') != 'cpp':
        raise ValueError(
            f'parametric design {index} batch.json has unsupported format or backend: '
            f'{batch_doc.get("format")!r}/{batch_doc.get("backend")!r}'
        )
    # Reject policy drift, invalid policy types, or high-Re bypass in any saved batch record.
    if batch_doc.get('allow_nu_re_extrapolation', False) is not False:
        raise ValueError(f'parametric design {index} batch.json enables forbidden allow_nu_re_extrapolation')
    for bool_key in ('allow_low_re_corners', 'allow_df_speed_admission', 'allow_calibration_transfer'):
        raw_bool = batch_doc.get(bool_key, False)
        if type(raw_bool) is not bool:
            raise ValueError(f'parametric design {index} batch.json {bool_key} must be a boolean, got {raw_bool!r}')
        if raw_bool is not bool(frozen[bool_key]):
            raise ValueError(f'parametric design {index} batch.json policy differs from frozen study policy')
    if 'max_low_re_heat_share' in batch_doc:
        if 'allow_low_re_corners' not in batch_doc:
            raise ValueError(f'parametric design {index} batch.json missing allow_low_re_corners')
        raw_share = batch_doc['max_low_re_heat_share']
        if isinstance(raw_share, bool) or not isinstance(raw_share, (int, float)) or not np.isfinite(raw_share):
            raise ValueError(
                f'parametric design {index} batch.json max_low_re_heat_share must be a finite number, got {raw_share!r}'
            )
        batch_share = float(raw_share)
    else:
        # research_admission.low_re_corner_settings omits both keys only for (False, 0.05).
        if (
            'allow_low_re_corners' in batch_doc
            or bool(frozen['allow_low_re_corners']) is not False
            or float(frozen['max_low_re_heat_share']) != DEFAULT_MAX_LOW_RE_HEAT_SHARE
        ):
            raise ValueError(f'parametric design {index} batch.json missing max_low_re_heat_share')
        batch_share = DEFAULT_MAX_LOW_RE_HEAT_SHARE
    if batch_share != float(frozen['max_low_re_heat_share']):
        raise ValueError(f'parametric design {index} batch.json policy differs from frozen study policy')
    cond_rows = batch_doc.get('conditions')
    if not isinstance(cond_rows, list):
        raise ValueError(f'parametric design {index} batch.json missing conditions list')
    batch_cids = [c.get('condition_id') for c in cond_rows if isinstance(c, Mapping)]
    if batch_cids != list(expected_cids):
        raise ValueError(f'parametric design {index} batch.json condition IDs differ from study')
    # Always require and verify batch-input.json against this design's exact decoded configs and mass flows.
    batch_input_path = batch_dir / 'batch-input.json'
    if not batch_input_path.is_file():
        raise ValueError(f'parametric design {index} is missing batch-input.json')
    saved_inputs = json.loads(batch_input_path.read_text(encoding='utf-8'))
    expected_inputs = space.build_condition_configs(row['x_decision'])
    if not isinstance(saved_inputs, list) or len(saved_inputs) != len(expected_inputs):
        raise ValueError(f'parametric design {index} batch-input.json condition count differs')
    expected_cfg_dicts: list[dict[str, Any]] = []
    for (cid, cfg, flow_a, flow_b), saved_in in zip(expected_inputs, saved_inputs, strict=True):
        if saved_in.get('condition_id') != cid:
            raise ValueError(f'parametric design {index} batch-input.json condition_id differs')
        req_cfg = cfg.to_dict()
        arch_cfg = saved_condition_config(saved_in, prepared_grid=True).to_dict()
        for settings in (req_cfg, arch_cfg):
            for side in 'AB':
                settings['fluid_' + side].update(u_mps=None, mass_flow_kg_s=None)
        if (
            req_cfg != arch_cfg
            or float(flow_a) != float(saved_in['mass_flow_A_kg_s'])
            or float(flow_b) != float(saved_in['mass_flow_B_kg_s'])
        ):
            raise ValueError(f'parametric design {index} batch-input.json inputs differ from design decision')
        expected_cfg_dicts.append(req_cfg)
    # Cross-check per-condition case_id, saved case.yaml, and condition input.json ownership when present.
    import yaml
    for (cid, _, _, _), req_cfg, c_row in zip(expected_inputs, expected_cfg_dicts, cond_rows, strict=True):
        case_id = c_row.get('case_id')
        if case_id is not None and (not isinstance(case_id, str) or not case_id.endswith(f':{cid}')):
            raise ValueError(f'parametric design {index} condition {cid!r} has invalid case_id {case_id!r}')
        case_file = c_row.get('case_file')
        if isinstance(case_file, str) and case_file:
            cf_rel = Path(case_file)
            if cf_rel.is_absolute() or '..' in cf_rel.parts:
                raise ValueError(f'parametric design {index} condition {cid!r} has invalid case_file path')
            cf_path = batch_dir / cf_rel
            if cf_path.is_file():
                saved_case = yaml.safe_load(cf_path.read_text(encoding='utf-8'))
                if not isinstance(saved_case, Mapping) or saved_case.get('case_id') != case_id:
                    raise ValueError(
                        f'parametric design {index} condition {cid!r} case.yaml case_id differs from batch.json'
                    )
        c_dir = c_row.get('directory')
        if isinstance(c_dir, str) and c_dir:
            cd_rel = Path(c_dir)
            if cd_rel.is_absolute() or '..' in cd_rel.parts:
                raise ValueError(f'parametric design {index} condition {cid!r} has invalid directory path')
            for yaml_rel in (cd_rel / 'case.yaml', cd_rel / 'run' / 'case.yaml'):
                cand_yaml = batch_dir / yaml_rel
                if cand_yaml.is_file():
                    saved_run_case = yaml.safe_load(cand_yaml.read_text(encoding='utf-8'))
                    if not isinstance(saved_run_case, Mapping) or saved_run_case.get('case_id') != case_id:
                        raise ValueError(
                            f'parametric design {index} condition {cid!r} {yaml_rel.as_posix()} case_id differs from batch.json'
                        )
            cond_input_path = batch_dir / cd_rel / 'input.json'
            if cond_input_path.is_file():
                cond_in_cfg = ComputeConfig.from_dict(
                    json.loads(cond_input_path.read_text(encoding='utf-8')),
                    prepared_grid=True,
                ).to_dict()
                for side in 'AB':
                    cond_in_cfg['fluid_' + side].update(u_mps=None, mass_flow_kg_s=None)
                if cond_in_cfg != req_cfg:
                    raise ValueError(
                        f'parametric design {index} condition {cid!r} input.json differs from design decision'
                    )
    # Reject any fatal batch failure (including dual-write crash where optimization.json stayed 'running').
    if _batch_has_fatal_failure(batch_doc):
        raise ValueError(f'parametric design {index} batch.json recorded a fatal non-physical error')
    if status == 'failed':
        if batch_doc.get('status') != 'failed':
            raise ValueError(f'failed parametric design {index} batch.json does not confirm a batch failure')
        if not any(isinstance(c, Mapping) and c.get('status') == 'failed' for c in cond_rows):
            raise ValueError(f'failed parametric design {index} batch.json has no failed condition row')
        if any(not isinstance(c, Mapping) or c.get('status') not in ('completed', 'failed') for c in cond_rows):
            raise ValueError(f'failed parametric design {index} batch.json has unfinished condition rows')
        if _batch_failure_kind(batch_doc) != row['failure_kind']:
            raise ValueError(f'failed parametric design {index} failure_kind differs from saved batch.json')
    elif status == 'completed':
        # A completed design interrupted during resume recheck may briefly leave batch status paused/cancelled
        # while all condition rows remain completed; still reject failed/running batches or unfinished conditions.
        if batch_doc.get('status') not in ('completed', 'paused', 'cancelled'):
            raise ValueError(f'completed parametric design {index} batch.json does not confirm completion')
        if not all(isinstance(c, Mapping) and c.get('status') == 'completed' for c in cond_rows):
            raise ValueError(f'completed parametric design {index} batch.json has unfinished condition rows')
    return batch_doc


def _validate_saved_parametric_policy(
    data: Mapping[str, Any],
    label: str,
    *,
    allow_pre_4d_archive: bool = False,
    is_input: bool = False,
) -> None:
    """Reject any JSON or resume tampering with parametric low-Re, high-Re, Layer 1, or failure-model switches."""
    _validate_saved_parametric_policy_base(data, label)
    method = data.get('method')
    expected_failure_model = _expected_failure_model_for_method(method)
    if is_input and 'failure_model_summary' in data:
        raise ValueError(f'{label}: frozen parametric input must not carry failure_model_summary')
    if allow_pre_4d_archive:
        if 'failure_model' in data or 'failure_model_summary' in data or 'layer1_prescreen_policy' in data:
            raise ValueError(
                f'{label}: pre-4d archive mode rejects mixed records carrying failure_model or layer1_prescreen_policy keys'
            )
    else:
        if 'failure_model' not in data:
            raise ValueError(f'{label}: missing required failure_model (expected {expected_failure_model!r})')
        if data.get('failure_model') != expected_failure_model:
            raise ValueError(
                f'{label}: failure_model is locked at {expected_failure_model!r} for method {method!r}, '
                f'got {data.get("failure_model")!r}'
            )
        if 'layer1_prescreen_policy' not in data:
            raise ValueError(f'{label}: missing required layer1_prescreen_policy')
        _validate_layer1_prescreen_policy(data['layer1_prescreen_policy'], label)


def _fixed_parametric_input(path: Path) -> dict[str, Any]:
    frozen = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(frozen, dict):
        raise ValueError('saved parametric input must be a JSON object')
    _validate_saved_parametric_policy(frozen, str(path.name), is_input=True)
    return frozen


def _validate_proposal_failure_diagnostics(
    proposal: Mapping[str, Any],
    *,
    method: str,
    iteration: int,
    q_batch: int,
    prefix_usable: int,
    prefix_failed: int,
    history_prefix: Sequence[Mapping[str, Any]],
    condition_ids: Sequence[str],
    allow_low_re_corners: bool,
    max_low_re_heat_share: float,
    pool_feasible: int | None,
    allow_pre_4d_archive: bool,
) -> None:
    """Validate per-proposal failure-model diagnostics against the terminal history prefix."""
    for timing_key in ('elapsed_s', 'prescreen_elapsed_s', 'fit_elapsed_s', 'acq_elapsed_s'):
        if timing_key not in proposal:
            raise ValueError(f'saved parametric proposal {iteration} missing {timing_key}')
        if _finite_number(proposal[timing_key], f'proposal[{iteration}].{timing_key}') < 0.0:
            raise ValueError(f'saved parametric proposal {iteration} {timing_key} must be >= 0')

    if method == 'sobol':
        forbidden = sorted(_BO_PROPOSAL_ONLY_KEYS.intersection(proposal.keys()))
        if forbidden:
            raise ValueError(
                f'saved parametric Sobol proposal {iteration} must not carry BO/failure keys: {forbidden}'
            )
        return

    if allow_pre_4d_archive:
        mixed_keys = sorted(_NEW_FAILURE_PROPOSAL_KEYS.intersection(proposal.keys()))
        if mixed_keys:
            raise ValueError(
                f'pre-4d proposal {iteration} must not carry mixed failure diagnostic keys: {mixed_keys}'
            )
        acq_raw = proposal.get('acq_values')
        if not isinstance(acq_raw, list) or len(acq_raw) != q_batch:
            raise ValueError(f'saved parametric proposal {iteration} acq_values must have length {q_batch}')
        for idx, val in enumerate(acq_raw):
            _finite_number(val, f'proposal[{iteration}].acq_values[{idx}]')
        return

    missing_keys = sorted(_BO_PROPOSAL_ONLY_KEYS - set(proposal.keys()))
    if missing_keys:
        raise ValueError(f'saved parametric BO proposal {iteration} missing required keys: {missing_keys}')

    expected_decomp = _extract_failure_channels_from_prefix(
        history_prefix,
        condition_ids,
        allow_low_re_corners=allow_low_re_corners,
        max_low_re_heat_share=max_low_re_heat_share,
    )
    expected_trigger = bool(expected_decomp['trigger_active'])
    expected_fittable = bool(expected_decomp['active_channel_keys'] or expected_decomp['residual_active'])
    expected_active = bool(expected_trigger and expected_fittable)

    active = proposal['failure_model_active']
    if type(active) is not bool:
        raise ValueError(f'saved parametric BO proposal {iteration} failure_model_active must be a boolean')
    if active is not expected_active:
        raise ValueError(
            f'saved parametric BO proposal {iteration} failure_model_active={active!r} disagrees with '
            f'prefix expectation ({expected_active!r}, trigger={expected_trigger!r}, fittable={expected_fittable!r})'
        )

    train_usable = proposal['failure_train_usable']
    train_failed = proposal['failure_train_failed']
    if type(train_usable) is not int or train_usable < 2 or train_usable != prefix_usable:
        raise ValueError(
            f'saved parametric BO proposal {iteration} failure_train_usable={train_usable!r} '
            f'disagrees with prefix usable count {prefix_usable}'
        )
    if type(train_failed) is not int or train_failed < 0 or train_failed != prefix_failed:
        raise ValueError(
            f'saved parametric BO proposal {iteration} failure_train_failed={train_failed!r} '
            f'disagrees with prefix failed count {prefix_failed}'
        )

    fail_fit_s = _finite_number(proposal['failure_fit_elapsed_s'], f'proposal[{iteration}].failure_fit_elapsed_s')
    fail_eval_s = _finite_number(proposal['failure_eval_elapsed_s'], f'proposal[{iteration}].failure_eval_elapsed_s')
    if fail_fit_s < 0.0 or fail_eval_s < 0.0:
        raise ValueError(f'saved parametric BO proposal {iteration} failure timings must be >= 0')

    acq_raw = proposal['acq_values']
    base_raw = proposal['base_acq_values']
    if not isinstance(acq_raw, list) or len(acq_raw) != q_batch:
        raise ValueError(f'saved parametric BO proposal {iteration} acq_values must have length {q_batch}')
    if not isinstance(base_raw, list) or len(base_raw) != q_batch:
        raise ValueError(f'saved parametric BO proposal {iteration} base_acq_values must have length {q_batch}')
    acq_vals = [_finite_number(v, f'proposal[{iteration}].acq_values[{i}]') for i, v in enumerate(acq_raw)]
    base_vals = [_finite_number(v, f'proposal[{iteration}].base_acq_values[{i}]') for i, v in enumerate(base_raw)]

    margin_ch = proposal['failure_margin_channels']
    res_active = proposal['failure_residual_active']
    guard_mode = proposal['failure_guard_mode']
    p_min_val = proposal['failure_p_min']
    sel_p = proposal['selected_p_usable']
    sel_log_p = proposal['selected_log_p_usable']
    pool_sum = proposal['pool_p_usable_summary']

    if not active:
        expected_inactive_mode = 'no_fittable_channel' if expected_trigger else 'inactive'
        if fail_fit_s != 0.0 or fail_eval_s != 0.0:
            raise ValueError(f'inactive BO proposal {iteration} must record zero failure fit/eval time')
        if guard_mode != expected_inactive_mode:
            raise ValueError(
                f'inactive BO proposal {iteration} must set failure_guard_mode={expected_inactive_mode!r}, '
                f'got {guard_mode!r}'
            )
        if not isinstance(margin_ch, list) or margin_ch != []:
            raise ValueError(f'inactive BO proposal {iteration} must set failure_margin_channels=[]')
        if res_active is not False:
            raise ValueError(f'inactive BO proposal {iteration} must set failure_residual_active=False')
        if p_min_val is not None:
            raise ValueError(f'inactive BO proposal {iteration} must set failure_p_min=None')
        if sel_p is not None or sel_log_p is not None or pool_sum is not None:
            raise ValueError(
                f'inactive BO proposal {iteration} must set selected_p_usable, selected_log_p_usable, '
                f'and pool_p_usable_summary to None'
            )
        if acq_vals != base_vals:
            raise ValueError(f'inactive BO proposal {iteration} acq_values must equal base_acq_values')
        return

    if (
        not isinstance(margin_ch, list)
        or not all(isinstance(ch, str) for ch in margin_ch)
        or margin_ch != expected_decomp['active_channel_labels']
    ):
        raise ValueError(
            f'active BO proposal {iteration} failure_margin_channels={margin_ch!r} disagrees with '
            f'prefix channels {expected_decomp["active_channel_labels"]!r}'
        )
    if type(res_active) is not bool or res_active is not expected_decomp['residual_active']:
        raise ValueError(
            f'active BO proposal {iteration} failure_residual_active={res_active!r} disagrees with '
            f'prefix residual flag {expected_decomp["residual_active"]!r}'
        )
    if not margin_ch and not res_active:
        raise ValueError(f'active BO proposal {iteration} must activate at least one margin or residual channel')

    if isinstance(p_min_val, bool) or not isinstance(p_min_val, (int, float)) or float(p_min_val) != DEFAULT_FAILURE_P_MIN:
        raise ValueError(
            f'active BO proposal {iteration} failure_p_min is locked at {DEFAULT_FAILURE_P_MIN}, got {p_min_val!r}'
        )
    log_p_min = float(math.log(float(p_min_val)))

    if not isinstance(sel_p, list) or len(sel_p) != q_batch:
        raise ValueError(f'active BO proposal {iteration} selected_p_usable must have length {q_batch}')
    if not isinstance(sel_log_p, list) or len(sel_log_p) != q_batch:
        raise ValueError(f'active BO proposal {iteration} selected_log_p_usable must have length {q_batch}')
    p_vals = [_finite_number(v, f'proposal[{iteration}].selected_p_usable[{i}]') for i, v in enumerate(sel_p)]
    lp_vals = [_finite_number(v, f'proposal[{iteration}].selected_log_p_usable[{i}]') for i, v in enumerate(sel_log_p)]
    for i, (a_v, b_v, p_v, lp_v) in enumerate(zip(acq_vals, base_vals, p_vals, lp_vals, strict=True)):
        if p_v < 0.0 or p_v > 1.0:
            raise ValueError(f'active BO proposal {iteration} selected_p_usable[{i}]={p_v!r} outside [0, 1]')
        if lp_v > 0.0:
            raise ValueError(f'active BO proposal {iteration} selected_log_p_usable[{i}]={lp_v!r} > 0')
        if abs(p_v - math.exp(lp_v)) > 1e-9:
            raise ValueError(
                f'active BO proposal {iteration} selected_p_usable[{i}]={p_v!r} disagrees with exp({lp_v!r})'
            )
        if abs(a_v - (b_v + lp_v)) > 1e-9:
            raise ValueError(
                f'active BO proposal {iteration} acq_values[{i}]={a_v!r} disagrees with '
                f'base_acq_values[{i}] + selected_log_p_usable[{i}]'
            )

    if not isinstance(pool_sum, Mapping) or set(pool_sum.keys()) != _POOL_P_USABLE_SUMMARY_KEYS:
        raise ValueError(
            f'active BO proposal {iteration} pool_p_usable_summary must be a mapping with keys '
            f'{sorted(_POOL_P_USABLE_SUMMARY_KEYS)}'
        )
    if type(pool_feasible) is not int or pool_feasible < q_batch:
        raise ValueError(
            f'active BO proposal {iteration} requires valid analytic_prescreen pool_feasible >= {q_batch}, '
            f'got {pool_feasible!r}'
        )
    s_min = _finite_number(pool_sum['min'], f'proposal[{iteration}].pool_p_usable_summary.min')
    s_med = _finite_number(pool_sum['median'], f'proposal[{iteration}].pool_p_usable_summary.median')
    s_max = _finite_number(pool_sum['max'], f'proposal[{iteration}].pool_p_usable_summary.max')
    s_frac = _finite_number(pool_sum['frac_ge_0_5'], f'proposal[{iteration}].pool_p_usable_summary.frac_ge_0_5')
    s_mlp = _finite_number(pool_sum['max_log_p'], f'proposal[{iteration}].pool_p_usable_summary.max_log_p')
    s_safe = pool_sum['pool_safe_count']
    s_frac_pmin = _finite_number(pool_sum['frac_ge_p_min'], f'proposal[{iteration}].pool_p_usable_summary.frac_ge_p_min')
    if not (0.0 <= s_min <= s_med <= s_max <= 1.0):
        raise ValueError(f'active BO proposal {iteration} pool_p_usable_summary quantiles out of order or [0, 1]')
    if not (0.0 <= s_frac <= 1.0):
        raise ValueError(f'active BO proposal {iteration} pool_p_usable_summary.frac_ge_0_5 outside [0, 1]')
    if s_mlp > 0.0:
        raise ValueError(f'active BO proposal {iteration} pool_p_usable_summary.max_log_p must be <= 0')
    if abs(s_max - math.exp(s_mlp)) > 1e-9:
        raise ValueError(
            f'active BO proposal {iteration} pool_p_usable_summary.max={s_max!r} disagrees with exp(max_log_p={s_mlp!r})'
        )
    if type(s_safe) is not int or s_safe < 0 or s_safe > pool_feasible:
        raise ValueError(
            f'active BO proposal {iteration} pool_safe_count={s_safe!r} outside [0, {pool_feasible}]'
        )
    if not math.isclose(s_frac_pmin, s_safe / pool_feasible, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f'active BO proposal {iteration} frac_ge_p_min={s_frac_pmin!r} disagrees with '
            f'pool_safe_count/pool_feasible={s_safe / pool_feasible!r}'
        )
    count_ge_0_5 = int(round(s_frac * pool_feasible))
    if not math.isclose(s_frac, count_ge_0_5 / pool_feasible, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f'active BO proposal {iteration} frac_ge_0_5={s_frac!r} is not an integer fraction of pool_feasible={pool_feasible}'
        )
    if count_ge_0_5 < s_safe:
        raise ValueError(
            f'active BO proposal {iteration} frac_ge_0_5={s_frac!r} (count {count_ge_0_5}) '
            f'is below pool_safe_count/pool_feasible={s_safe / pool_feasible!r} (count {s_safe})'
        )
    if s_max < 0.5 and count_ge_0_5 != 0:
        raise ValueError(f'active BO proposal {iteration} frac_ge_0_5={s_frac!r} contradicts pool max={s_max!r} < 0.5')
    if s_min >= 0.5 and count_ge_0_5 != pool_feasible:
        raise ValueError(f'active BO proposal {iteration} frac_ge_0_5={s_frac!r} contradicts pool min={s_min!r} >= 0.5')
    if (s_safe == 0) != (s_mlp < log_p_min):
        raise ValueError(
            f'active BO proposal {iteration} pool_safe_count={s_safe} disagrees with '
            f'max_log_p={s_mlp!r} against log(p_min)={log_p_min!r}'
        )

    expected_guard_mode = 'floor_active' if s_safe >= q_batch else 'feasibility_first_fallback'
    if guard_mode != expected_guard_mode:
        raise ValueError(
            f'active BO proposal {iteration} failure_guard_mode={guard_mode!r} disagrees with '
            f'pool_safe_count={s_safe} and q_batch={q_batch} (expected {expected_guard_mode!r})'
        )
    for i, lp_v in enumerate(lp_vals):
        if lp_v > s_mlp:
            raise ValueError(
                f'active BO proposal {iteration} selected_log_p_usable[{i}]={lp_v!r} exceeds pool max_log_p={s_mlp!r}'
            )

    if guard_mode == 'floor_active':
        for i, lp_v in enumerate(lp_vals):
            if lp_v < log_p_min:
                raise ValueError(
                    f'floor_active BO proposal {iteration} selected_log_p_usable[{i}]={lp_v!r} '
                    f'is below log(p_min)={log_p_min!r}'
                )
    else:
        safe_prefix = min(s_safe, q_batch)
        for i in range(safe_prefix):
            if lp_vals[i] < log_p_min:
                raise ValueError(
                    f'fallback BO proposal {iteration} safe prefix selected_log_p_usable[{i}]={lp_vals[i]!r} '
                    f'is below log(p_min)={log_p_min!r}'
                )
        for i in range(safe_prefix, q_batch):
            if lp_vals[i] >= log_p_min:
                raise ValueError(
                    f'fallback BO proposal {iteration} fallback pick selected_log_p_usable[{i}]={lp_vals[i]!r} '
                    f'is not below log(p_min)={log_p_min!r}'
                )
            if i > safe_prefix and lp_vals[i] > lp_vals[i - 1]:
                raise ValueError(
                    f'fallback BO proposal {iteration} fallback slice selected_log_p_usable[{i}]={lp_vals[i]!r} '
                    f'increases above previous fallback pick {lp_vals[i - 1]!r}'
                )
        if s_safe == 0 and abs(lp_vals[0] - s_mlp) > 1e-9:
            raise ValueError(
                f'zero-safe fallback BO proposal {iteration} selected_log_p_usable[0]={lp_vals[0]!r} '
                f'disagrees with pool max_log_p={s_mlp!r}'
            )
    if 0 < s_safe <= q_batch and abs(max(lp_vals[:s_safe]) - s_mlp) > 1e-9:
        raise ValueError(
            f'active BO proposal {iteration} safe prefix max {max(lp_vals[:s_safe])!r} '
            f'must equal pool max_log_p={s_mlp!r} when 0 < pool_safe_count={s_safe} <= q_batch={q_batch}'
        )


def _validate_failure_model_summary(
    record: Mapping[str, Any],
    proposals: Sequence[Mapping[str, Any]],
    method: str,
) -> None:
    """Validate top-level failure_model_summary against recomputed proposal totals."""
    summary = record.get('failure_model_summary')
    if not isinstance(summary, Mapping) or set(summary.keys()) != _FAILURE_MODEL_SUMMARY_KEYS:
        raise ValueError(
            f'optimization.json failure_model_summary must be a mapping with keys {sorted(_FAILURE_MODEL_SUMMARY_KEYS)}'
        )
    expected = _summarize_failure_model(method, proposals)
    if summary.get('model') != expected['model'] or summary.get('activation') != expected['activation']:
        raise ValueError(
            f'optimization.json failure_model_summary model/activation differs from expected '
            f'{expected["model"]!r}/{expected["activation"]!r}'
        )
    for num_key in (
        'p_min',
        'water_subcooling_T_buf_K',
        'water_subcooling_activate_K',
        'fine_check_water_subcooling_tier_K',
    ):
        got_v = summary.get(num_key)
        exp_v = expected[num_key]
        if exp_v is None:
            if got_v is not None:
                raise ValueError(f'optimization.json failure_model_summary.{num_key} must be None for method {method!r}')
        else:
            if isinstance(got_v, bool) or not isinstance(got_v, (int, float)) or float(got_v) != exp_v:
                raise ValueError(
                    f'optimization.json failure_model_summary.{num_key}={got_v!r} disagrees with {exp_v!r}'
                )
    for count_key in (
        'trigger_active_iterations',
        'active_iterations',
        'no_fittable_channel_iterations',
        'margin_active_iterations',
        'residual_active_iterations',
        'fallback_iterations',
    ):
        val = summary.get(count_key)
        if type(val) is not int or val != expected[count_key]:
            raise ValueError(
                f'optimization.json failure_model_summary.{count_key}={val!r} '
                f'disagrees with proposals ({expected[count_key]})'
            )
    tot_fit = _finite_number(summary.get('total_failure_fit_elapsed_s'), 'failure_model_summary.total_failure_fit_elapsed_s')
    tot_eval = _finite_number(summary.get('total_failure_eval_elapsed_s'), 'failure_model_summary.total_failure_eval_elapsed_s')
    if tot_fit < 0.0 or not math.isclose(tot_fit, expected['total_failure_fit_elapsed_s'], rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError('optimization.json failure_model_summary.total_failure_fit_elapsed_s disagrees with proposals')
    if tot_eval < 0.0 or not math.isclose(tot_eval, expected['total_failure_eval_elapsed_s'], rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError('optimization.json failure_model_summary.total_failure_eval_elapsed_s disagrees with proposals')


def _verify_pending_bo_proposal_guard(
    space: ParametricSpace,
    requirements: Mapping[str, Any],
    frozen: Mapping[str, Any],
    *,
    iteration: int,
    proposal: Mapping[str, Any],
    values: np.ndarray,
    prefix_rows: Sequence[Mapping[str, Any]],
    eval_x_pre: np.ndarray,
    fail_x_pre: np.ndarray,
    masks_pre: Sequence[tuple[Any, Any]] | None,
    pool_feasible_saved: int,
    capacity_reference: Mapping[str, Any],
) -> None:
    """Re-verify pending active BO proposal coordinates against the reconstructed pool and failure model."""
    import torch

    q_batch = int(frozen['q_batch'])
    step_seed = int(frozen['seed']) + iteration
    expected_cids = tuple(row['condition_id'] for row in frozen['conditions'])
    mode = str(requirements['objective_mode'])
    n_obj = 2 if mode == 'pareto_q_dp' else 1

    completed_pre = [row for row in prefix_rows if row.get('status') == 'completed']
    y_pre = np.asarray([row['model_y'][:n_obj] for row in completed_pre], dtype=np.float64).reshape(-1, n_obj)
    feas_pre = np.asarray([bool(row['feasible']) for row in completed_pre], dtype=bool)
    front_pre = _pareto_mask_max(y_pre, valid=feas_pre)
    anchors_pre = np.asarray(
        [row['x_decision'] for row, keep in zip(completed_pre, front_pre, strict=True) if keep],
        dtype=np.float64,
    ).reshape(-1, space.dim)

    pool_unit_pre, pool_phys_pre, pool_stats_pre = build_filtered_candidate_pool(
        space,
        seed=step_seed,
        evaluated_X=eval_x_pre,
        failed_X=fail_x_pre,
        anchors_X=anchors_pre,
        q_batch=q_batch,
        failure_exclusion_radius=DEFAULT_FAILURE_EXCLUSION_RADIUS,
        observed_port_masks=masks_pre,
        capacity_reference=capacity_reference,
    )
    if int(pool_stats_pre['pool_feasible']) != int(pool_feasible_saved):
        raise ValueError(
            f'pending BO proposal {iteration} pool_feasible={pool_feasible_saved} disagrees with '
            f'reconstructed pool size {pool_stats_pre["pool_feasible"]}'
        )

    matched_indices: list[int] = []
    for row_idx, x_vec in enumerate(values):
        exact_matches = np.flatnonzero(np.all(pool_phys_pre == x_vec, axis=1))
        if exact_matches.size == 0:
            raise ValueError(
                f'pending BO proposal {iteration} x_decisions[{row_idx}] lies outside the reconstructed discrete pool'
            )
        if exact_matches.size > 1:
            raise ValueError(
                f'pending BO proposal {iteration} x_decisions[{row_idx}] matches multiple reconstructed pool rows'
            )
        matched_indices.append(int(exact_matches[0]))
    if len(set(matched_indices)) != q_batch:
        raise ValueError(f'pending BO proposal {iteration} contains duplicate reconstructed pool candidates')

    margin_models, residual_model, _ = _fit_failure_models_from_prefix(
        space,
        prefix_rows,
        expected_cids,
        seed=step_seed,
        allow_low_re_corners=bool(frozen.get('allow_low_re_corners', False)),
        max_low_re_heat_share=float(frozen.get('max_low_re_heat_share', DEFAULT_MAX_LOW_RE_HEAT_SHARE)),
    )
    choices_t = torch.as_tensor(pool_unit_pre, dtype=torch.float64, device='cpu')
    re_log_p, re_summary, _ = _evaluate_pool_failure_log_prob(
        margin_models,
        residual_model,
        choices_t,
        max_batch_size=DEFAULT_ACQ_MAX_BATCH_SIZE,
        p_min=DEFAULT_FAILURE_P_MIN,
    )

    pool_sum = proposal['pool_p_usable_summary']
    re_k = int(re_summary['pool_safe_count'])
    if re_k != int(pool_sum['pool_safe_count']):
        raise ValueError(
            f'pending BO proposal {iteration} pool_safe_count={pool_sum["pool_safe_count"]} disagrees with '
            f'recomputed safe count {re_k}'
        )
    if abs(float(re_summary['max_log_p']) - float(pool_sum['max_log_p'])) > 1e-9:
        raise ValueError(
            f'pending BO proposal {iteration} max_log_p={pool_sum["max_log_p"]!r} disagrees with '
            f'recomputed {re_summary["max_log_p"]!r}'
        )
    if abs(float(re_summary['frac_ge_0_5']) - float(pool_sum['frac_ge_0_5'])) > 1e-12:
        raise ValueError(
            f'pending BO proposal {iteration} frac_ge_0_5={pool_sum["frac_ge_0_5"]!r} disagrees with '
            f'recomputed {re_summary["frac_ge_0_5"]!r}'
        )

    expected_gm = 'floor_active' if re_k >= q_batch else 'feasibility_first_fallback'
    if proposal['failure_guard_mode'] != expected_gm:
        raise ValueError(
            f'pending BO proposal {iteration} failure_guard_mode={proposal["failure_guard_mode"]!r} '
            f'disagrees with recomputed {expected_gm!r}'
        )

    log_p_min = float(math.log(DEFAULT_FAILURE_P_MIN))
    actual_lps = [float(re_log_p[idx]) for idx in matched_indices]
    saved_lps = [float(v) for v in proposal['selected_log_p_usable']]
    for j, (act_lp, sav_lp) in enumerate(zip(actual_lps, saved_lps, strict=True)):
        if abs(act_lp - sav_lp) > 1e-9:
            raise ValueError(
                f'pending BO proposal {iteration} x_decisions[{j}] recomputed log_p={act_lp!r} disagrees with '
                f'recorded selected_log_p_usable[{j}]={sav_lp!r}'
            )

    if expected_gm == 'floor_active':
        for j, act_lp in enumerate(actual_lps):
            if act_lp < log_p_min:
                raise ValueError(
                    f'pending floor_active BO proposal {iteration} x_decisions[{j}] recomputed log_p={act_lp!r} '
                    f'violates log(p_min)={log_p_min!r}'
                )
    else:
        safe_prefix = min(re_k, q_batch)
        for j in range(safe_prefix):
            if actual_lps[j] < log_p_min:
                raise ValueError(
                    f'pending fallback BO proposal {iteration} safe prefix x_decisions[{j}] recomputed '
                    f'log_p={actual_lps[j]!r} is below log(p_min)={log_p_min!r}'
                )
        unsafe_sorted = np.sort(re_log_p[re_log_p < log_p_min])[::-1]
        for offset, j in enumerate(range(safe_prefix, q_batch)):
            if actual_lps[j] >= log_p_min:
                raise ValueError(
                    f'pending fallback BO proposal {iteration} fallback x_decisions[{j}] recomputed '
                    f'log_p={actual_lps[j]!r} is not below log(p_min)={log_p_min!r}'
                )
            if abs(actual_lps[j] - float(unsafe_sorted[offset])) > 1e-9:
                raise ValueError(
                    f'pending fallback BO proposal {iteration} fallback x_decisions[{j}] recomputed '
                    f'log_p={actual_lps[j]!r} disagrees with feasibility-first rank {offset} ({float(unsafe_sorted[offset])!r})'
                )


def _check_saved_parametric_search(
    record: Mapping[str, Any],
    frozen: Mapping[str, Any],
    initial_designs: np.ndarray,
    initial_sobol_cursor: int,
    space: ParametricSpace,
    requirements: Mapping[str, Any],
    source_root: Path,
    *,
    allow_pre_4d_archive: bool = False,
    verify_pending_failure_guard: bool = False,
) -> None:
    _validate_saved_parametric_policy(
        record,
        'optimization.json',
        allow_pre_4d_archive=allow_pre_4d_archive,
        is_input=False,
    )
    if record.get('stop_reason') == 'fatal_error':
        raise ValueError('cannot resume from a fatal error parametric study record')
    forbidden_present = sorted(_FORBIDDEN_LEGACY_RECOMMENDATION_KEYS.intersection(record.keys()))
    if forbidden_present:
        raise ValueError(f'parametric study must not carry unsupported recommendation keys: {forbidden_present}')

    raw_active_fc = (
        record.get('fine_check_config')
        if isinstance(record.get('fine_check_config'), Mapping)
        else frozen.get('fine_check')
    )
    fc_cfg = normalize_fine_check_config(raw_active_fc)
    if record.get('fine_checks') or record.get('auto_fine_check_deferrals'):
        audit_fine_check_evidence(
            source_root,
            record,
            frozen=frozen,
            strict=True,
            allow_incomplete_study=True,
            allow_pre_4d_archive=allow_pre_4d_archive,
        )
    rec_summary = expected_study_recommendation_summary(record, fine_check_config=fc_cfg)
    if record.get('verification_coverage') != rec_summary['verification_coverage']:
        raise ValueError(
            f'saved verification_coverage {record.get("verification_coverage")!r} '
            f'disagrees with evidence ({rec_summary["verification_coverage"]!r})'
        )
    expected_track = rec_summary['recommendation_track']
    if record.get('recommendation_track') != expected_track:
        raise ValueError(
            f'saved recommendation_track {record.get("recommendation_track")!r} '
            f'disagrees with evidence ({expected_track!r})'
        )
    for idx_key in (
        'verified_pareto_indices',
        'recommended_indices',
        'formal_verified_pareto_indices',
        'exploration_verified_pareto_indices',
    ):
        if idx_key in record and record.get(idx_key) != rec_summary[idx_key]:
            raise ValueError(
                f'saved {idx_key} {record.get(idx_key)!r} disagrees with evidence ({rec_summary[idx_key]!r})'
            )

    for key, value in frozen.items():
        if key == 'conditions':
            current, saved = deepcopy(record.get(key)), deepcopy(value)
            if not isinstance(current, list) or len(current) != len(saved):
                raise ValueError('saved parametric conditions differ from the fixed input')
            for rows in (current, saved):
                for row in rows:
                    for side in 'AB':
                        row['config']['fluid_' + side].update(u_mps=None, mass_flow_kg_s=None)
            if current != saved:
                raise ValueError('saved parametric conditions differ from the fixed input')
        elif record.get(key) != value:
            raise ValueError(f'saved parametric search {key} differs from the fixed input')

    n_init = int(frozen['n_init'])
    n_iter = int(frozen['n_iter'])
    q_batch = int(frozen['q_batch'])
    budget = n_init + n_iter * q_batch
    if (
        record.get('design_budget') != budget
        or record.get('baseline_batches') != 0
        or 'baseline' in record
        or record.get('initial_designs') != initial_designs.tolist()
        or record.get('initial_sobol_cursor') != initial_sobol_cursor
    ):
        raise ValueError('saved parametric budget, baseline contract, or initial designs differ')

    history = record.get('history')
    if not isinstance(history, list):
        raise ValueError('saved parametric history must be a list')
    if any(isinstance(row, Mapping) and row.get('status') == 'error' for row in history):
        raise ValueError('cannot resume from a parametric study record containing fatal error rows')

    lower, upper = space.lower, space.upper
    decisions: list[tuple[int, list[float]]] = [(0, x) for x in initial_designs.tolist()]
    proposals = record.get('proposals')
    if not isinstance(proposals, list) or len(proposals) > n_iter:
        raise ValueError('saved parametric search has invalid proposals')
    expected_cids = [row['condition_id'] for row in frozen['conditions']]
    terminal_row_states = {'completed', 'failed'}
    replay_cursor = initial_sobol_cursor
    replay_eval_unit = _normalize_x(initial_designs, lower, upper)
    replay_eval = initial_designs.copy()
    replay_fail_list: list[list[float]] = []
    if proposals:
        # Every saved proposal requires a complete, terminal initial design prefix before iteration 1.
        if len(history) < n_init or any(
            not isinstance(row, Mapping) or row.get('status') not in terminal_row_states
            for row in history[:n_init]
        ):
            raise ValueError('saved parametric proposal exists before initial designs finished')
        replay_fail_list.extend(
            row['x_decision'] for row in history[:n_init] if row.get('status') == 'failed'
        )
    replay_masks: list[tuple[Any, Any]] = []
    port_vars_active = bool(set(space.variables) & PORT_VARIABLES)
    if port_vars_active:
        for x_init in initial_designs:
            chk = space.check_analytic_feasibility(x_init)
            if not chk['feasible']:
                raise ValueError('saved parametric initial design failed analytic pre-screen')
            if chk['port_fraction_state'] is not None and chk['port_mask_signature'] is not None:
                replay_masks.append((chk['port_fraction_state'], chk['port_mask_signature']))
    prescreen_doc = record.get('analytic_prescreen')
    prescreen_iters = prescreen_doc.get('iterations') if isinstance(prescreen_doc, Mapping) else None
    if frozen['method'] != 'sobol' and not allow_pre_4d_archive and proposals:
        if not isinstance(prescreen_iters, list) or len(prescreen_iters) < len(proposals):
            raise ValueError('saved parametric BO record is missing analytic_prescreen.iterations for proposals')
    replay_cap = space.build_capacity_reference() if frozen['method'] == 'sobol' and proposals else None
    pending_bo_checks: list[dict[str, Any]] = []
    for iteration, proposal in enumerate(proposals, 1):
        if not isinstance(proposal, Mapping):
            raise ValueError(f'saved parametric proposal {iteration} must be a JSON object')
        iter_start = n_init + (iteration - 1) * q_batch
        # Prior iteration prefix must be complete and terminal before this proposal can exist.
        if iteration > 1 and (
            len(history) < iter_start
            or any(
                not isinstance(row, Mapping) or row.get('status') not in terminal_row_states
                for row in history[:iter_start]
            )
        ):
            raise ValueError(f'saved parametric proposal {iteration} exists before prior iteration finished')
        prefix_rows = history[:iter_start]
        prefix_usable = sum(1 for row in prefix_rows if row.get('status') == 'completed')
        prefix_failed = sum(1 for row in prefix_rows if row.get('status') == 'failed')
        pool_feasible_val: int | None = None
        if frozen['method'] != 'sobol' and not allow_pre_4d_archive:
            assert isinstance(prescreen_iters, list)
            ps_row = prescreen_iters[iteration - 1]
            if not isinstance(ps_row, Mapping) or ps_row.get('iteration') != iteration:
                raise ValueError(f'saved parametric BO analytic_prescreen.iterations[{iteration - 1}] mismatch')
            pool_feasible_val = ps_row.get('pool_feasible')
        _validate_proposal_failure_diagnostics(
            proposal,
            method=str(frozen['method']),
            iteration=iteration,
            q_batch=q_batch,
            prefix_usable=prefix_usable,
            prefix_failed=prefix_failed,
            history_prefix=prefix_rows,
            condition_ids=expected_cids,
            allow_low_re_corners=bool(frozen.get('allow_low_re_corners', False)),
            max_low_re_heat_share=float(frozen.get('max_low_re_heat_share', DEFAULT_MAX_LOW_RE_HEAT_SHARE)),
            pool_feasible=pool_feasible_val,
            allow_pre_4d_archive=allow_pre_4d_archive,
        )
        values = np.asarray(proposal['x_decisions'], dtype=np.float64)
        if (
            proposal.get('iteration') != iteration
            or values.shape != (q_batch, space.dim)
            or not np.all(np.isfinite(values))
            or np.any(values < lower)
            or np.any(values > upper)
        ):
            raise ValueError('saved parametric proposal identity or bounds differ')
        iter_end = iter_start + q_batch
        has_pending = len(history) < iter_end or any(
            not isinstance(row, Mapping) or row.get('status') not in terminal_row_states
            for row in history[iter_start:iter_end]
        )
        if (
            verify_pending_failure_guard
            and frozen['method'] != 'sobol'
            and not allow_pre_4d_archive
            and proposal.get('failure_model_active') is True
            and has_pending
        ):
            assert type(pool_feasible_val) is int
            pending_bo_checks.append({
                'iteration': iteration,
                'proposal': proposal,
                'values': values.copy(),
                'prefix_rows': list(prefix_rows),
                'eval_x_pre': replay_eval.copy(),
                'fail_x_pre': (
                    np.asarray(replay_fail_list, dtype=np.float64).reshape(-1, space.dim)
                    if replay_fail_list
                    else np.empty((0, space.dim), dtype=np.float64)
                ),
                'masks_pre': list(replay_masks) if port_vars_active else None,
                'pool_feasible_saved': pool_feasible_val,
            })
        if frozen['method'] == 'sobol':
            expected_sobol, replay_cursor, _ = _propose_sobol_step(
                space,
                seed=int(frozen['seed']),
                sobol_cursor=replay_cursor,
                q_batch=q_batch,
                evaluated_X=replay_eval,
                observed_port_masks=replay_masks if port_vars_active else None,
                capacity_reference=replay_cap,
            )
            if not np.array_equal(values, expected_sobol):
                raise ValueError('saved parametric Sobol proposals differ from the seeded sequence')
            if proposal.get('sobol_cursor') != replay_cursor:
                raise ValueError('saved parametric Sobol cursor differs from the seeded sequence')
            replay_eval = np.vstack((replay_eval, expected_sobol))
            replay_eval_unit = np.vstack((replay_eval_unit, _normalize_x(expected_sobol, lower, upper)))
            if port_vars_active:
                for x_vec in expected_sobol:
                    chk = space.check_analytic_feasibility(x_vec)
                    if chk['port_fraction_state'] is not None and chk['port_mask_signature'] is not None:
                        replay_masks.append((chk['port_fraction_state'], chk['port_mask_signature']))
        else:
            # Verify every BO proposal chronologically against dedupe, failure radius, and full analytic constraints.
            fail_unit_now = (
                _normalize_x(np.asarray(replay_fail_list, dtype=np.float64), lower, upper)
                if replay_fail_list
                else np.empty((0, space.dim), dtype=np.float64)
            )
            for x_vec in values:
                u_vec = _normalize_x(x_vec.reshape(1, -1), lower, upper)
                if replay_eval_unit.shape[0] > 0:
                    if float(_linf_min_distances(u_vec, replay_eval_unit)[0]) <= DEFAULT_DEDUPE_TOL:
                        raise ValueError('saved parametric BO proposal duplicates a previously evaluated or batch design')
                if fail_unit_now.shape[0] > 0:
                    if float(_linf_min_distances(u_vec, fail_unit_now)[0]) <= DEFAULT_FAILURE_EXCLUSION_RADIUS:
                        raise ValueError('saved parametric BO proposal lies inside the failure exclusion radius')
                chk = space.check_analytic_feasibility(
                    x_vec,
                    observed_port_masks=replay_masks if port_vars_active else None,
                )
                if not chk['feasible']:
                    raise ValueError(
                        f'saved parametric BO proposal failed authoritative analytic pre-screen: {chk["reasons"]}'
                    )
                if port_vars_active and chk['port_fraction_state'] is not None and chk['port_mask_signature'] is not None:
                    replay_masks.append((chk['port_fraction_state'], chk['port_mask_signature']))
                replay_eval = np.vstack((replay_eval, x_vec.reshape(1, -1)))
                replay_eval_unit = np.vstack((replay_eval_unit, u_vec))
        # Advance true physical failed points observed in this iteration before checking the next iteration.
        iter_end = iter_start + q_batch
        for row in history[iter_start:iter_end]:
            if isinstance(row, Mapping) and row.get('status') == 'failed' and 'x_decision' in row:
                replay_fail_list.append(row['x_decision'])
        decisions.extend((iteration, x) for x in values.tolist())

    if len(history) > len(decisions):
        raise ValueError('saved parametric history exceeds the proposed design budget')
    states = {'not_run', 'running', 'completed', 'failed', 'paused', 'cancelled'}
    seen_non_terminal = False
    for index, (row, (iteration, decision)) in enumerate(zip(history, decisions)):
        if (
            not isinstance(row, Mapping)
            or row.get('index') != index
            or row.get('directory') != f'design_{index:04d}'
            or row.get('iteration') != iteration
            or row.get('x_decision') != decision
            or row.get('status') not in states
        ):
            raise ValueError('saved parametric history differs from the proposed design sequence')
        extra_row_keys = sorted(set(row.keys()) - _ALLOWED_HISTORY_ROW_KEYS)
        if extra_row_keys:
            raise ValueError(f'saved parametric design {index} contains unsupported keys: {extra_row_keys}')
        if seen_non_terminal and row['status'] in terminal_row_states:
            raise ValueError(f'saved parametric design {index} is terminal after an unfinished earlier row')
        if row['status'] not in terminal_row_states:
            seen_non_terminal = True
        expected_params = space.decode_decision(decision)
        if row.get('params') != expected_params:
            raise ValueError(f'saved parametric design {index} params differ from decoded decision')
        batch_doc = _verify_saved_design_batch(source_root, row, space, frozen, expected_cids)
        if batch_doc is not None:
            for c_row in batch_doc['conditions']:
                cid_s = str(c_row['condition_id'])
                c_status = c_row.get('status')
                c_label = f'saved parametric design {index}[{cid_s}]'
                if allow_pre_4d_archive:
                    validate_condition_water_subcooling_margin(c_row, c_label, forbid_present=True)
                elif c_status in ('completed', 'failed'):
                    validate_condition_water_subcooling_margin(c_row, c_label, require_present=True)
                elif 'water_subcooling_margin' in c_row:
                    validate_condition_water_subcooling_margin(c_row, c_label, require_present=False)
        if row['status'] == 'completed':
            if 'failure_kind' in row:
                raise ValueError('completed parametric design must not carry failure_kind')
            saved_fc = (record.get('fine_checks') or {}).get(str(index))
            expected_pvs = (
                saved_fc.get('point_verification_status')
                if isinstance(saved_fc, Mapping)
                else 'pending_fine_check'
            )
            if row.get('point_verification_status') != expected_pvs:
                raise ValueError(
                    f'completed parametric design {index} point_verification_status '
                    f'{row.get("point_verification_status")!r} disagrees with {expected_pvs!r}'
                )
            y = parametric_model_observation(row['objectives'], requirements)
            if row.get('model_y') != y or not np.all(np.isfinite(y)):
                raise ValueError('saved parametric objectives differ from model observations')
            if row.get('feasible') != bool(row['objectives']['feasible']):
                raise ValueError('saved parametric feasibility differs from objectives')
            cond_elig = row.get('condition_eligibility')
            if not isinstance(cond_elig, Mapping) or set(cond_elig.keys()) != set(expected_cids):
                raise ValueError(f'completed parametric design {index} condition_eligibility keys differ from study')
            if batch_doc is not None:
                for c_row in batch_doc['conditions']:
                    cid = c_row['condition_id']
                    if cond_elig.get(cid) != c_row.get('eligibility'):
                        raise ValueError(
                            f'completed parametric design {index} condition_eligibility[{cid!r}] differs from batch.json'
                        )
                expected_ds = _summarize_design_drag_sources(batch_doc['conditions'])
                if row.get('drag_sources') != expected_ds:
                    raise ValueError(f'completed parametric design {index} drag_sources differ from batch.json')
                if allow_pre_4d_archive:
                    if 'water_subcooling_margin' in row:
                        raise ValueError(
                            f'pre-4d archive completed design {index} must not carry water_subcooling_margin'
                        )
                    _extract_water_margins_from_batch_doc(
                        batch_doc, expected_cids, stage='raw_coarse', forbid_present=True,
                    )
                else:
                    if 'water_subcooling_margin' not in row or not isinstance(row.get('water_subcooling_margin'), Mapping):
                        raise ValueError(
                            f'completed parametric design {index} is missing required water_subcooling_margin'
                        )
                    exp_wm = _extract_water_margins_from_batch_doc(
                        batch_doc, expected_cids, stage='raw_coarse', require_present=True,
                    )
                    if row.get('water_subcooling_margin') != exp_wm:
                        raise ValueError(
                            f'completed parametric design {index} water_subcooling_margin differs from batch.json'
                        )
            expected_formal, expected_expl = _summarize_coarse_qualification(cond_elig, expected_cids)
            if (
                row.get('coarse_formal_eligible') is not expected_formal
                or row.get('coarse_exploration_eligible') is not expected_expl
            ):
                raise ValueError(
                    f'completed parametric design {index} coarse qualification differs from condition eligibility'
                )
        else:
            if row.get('objectives') is not None or row.get('model_y') is not None:
                raise ValueError('unfinished or failed parametric design has usable observations')
            if row.get('point_verification_status') is not None:
                raise ValueError('unfinished or failed parametric design must not carry point_verification_status')
            if row['status'] == 'failed':
                if row.get('failure_kind') not in _FAILURE_KINDS:
                    raise ValueError('failed parametric design requires a valid failure_kind')
                cond_elig = row.get('condition_eligibility')
                if not isinstance(cond_elig, Mapping) or set(cond_elig.keys()) != set(expected_cids):
                    raise ValueError(f'failed parametric design {index} condition_eligibility keys differ from study')
                if batch_doc is not None:
                    for c_row in batch_doc['conditions']:
                        cid = c_row['condition_id']
                        if cond_elig.get(cid) != c_row.get('eligibility'):
                            raise ValueError(
                                f'failed parametric design {index} condition_eligibility[{cid!r}] differs from batch.json'
                            )
                    if allow_pre_4d_archive:
                        if 'water_subcooling_margin' in row:
                            raise ValueError(
                                f'pre-4d archive failed design {index} must not carry water_subcooling_margin'
                            )
                        _extract_water_margins_from_batch_doc(
                            batch_doc, expected_cids, stage='raw_coarse', forbid_present=True,
                        )
                    else:
                        if 'water_subcooling_margin' not in row or not isinstance(row.get('water_subcooling_margin'), Mapping):
                            raise ValueError(
                                f'failed parametric design {index} is missing required water_subcooling_margin'
                            )
                        exp_wm = _extract_water_margins_from_batch_doc(
                            batch_doc, expected_cids, stage='raw_coarse', require_present=True,
                        )
                        if row.get('water_subcooling_margin') != exp_wm:
                            raise ValueError(
                                f'failed parametric design {index} water_subcooling_margin differs from batch.json'
                            )

    expected_ref = parametric_reference_point(
        requirements,
        n_completed=sum(1 for row in history if row['status'] == 'completed'),
    )
    if record.get('ref_point') is not None and record.get('ref_point') != expected_ref:
        raise ValueError('saved parametric reference point differs from requirements')
    if not allow_pre_4d_archive:
        if 'auto_fine_check_deferrals' not in record or not isinstance(record.get('auto_fine_check_deferrals'), Mapping):
            raise ValueError('saved parametric record is missing required auto_fine_check_deferrals mapping')
        _validate_failure_model_summary(record, proposals, str(frozen['method']))
        _validate_analytic_prescreen_record(
            record,
            method=str(frozen['method']),
            n_proposals=len(proposals),
            stop_reason=record.get('stop_reason'),
            require_completed_counts=(
                record.get('status') == 'completed'
                or record.get('stop_reason') == 'candidate_pool_exhausted'
            ),
            allow_pre_4d_archive=False,
        )
        if record.get('stop_reason') == 'candidate_pool_exhausted':
            ps_iters_chk = record['analytic_prescreen']['iterations']
            last_ps_chk = ps_iters_chk[-1]
            if (
                len(history) != len(decisions)
                or last_ps_chk['pool_total'] <= 0
                or not (0 <= last_ps_chk['pool_feasible'] < q_batch)
            ):
                raise ValueError(
                    'saved candidate_pool_exhausted record disagrees with final prescreen iteration counts'
                )
    else:
        _validate_analytic_prescreen_record(
            record,
            method=str(frozen['method']),
            n_proposals=len(proposals),
            stop_reason=record.get('stop_reason'),
            require_completed_counts=False,
            allow_pre_4d_archive=True,
        )
    if pending_bo_checks:
        bo_cap_ref = replay_cap if replay_cap is not None else space.build_capacity_reference()
        for item in pending_bo_checks:
            _verify_pending_bo_proposal_guard(
                space,
                requirements,
                frozen,
                iteration=item['iteration'],
                proposal=item['proposal'],
                values=item['values'],
                prefix_rows=item['prefix_rows'],
                eval_x_pre=item['eval_x_pre'],
                fail_x_pre=item['fail_x_pre'],
                masks_pre=item['masks_pre'],
                pool_feasible_saved=item['pool_feasible_saved'],
                capacity_reference=bo_cap_ref,
            )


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


def _validate_analytic_prescreen_record(
    record: Mapping[str, Any],
    *,
    method: str,
    n_proposals: int,
    stop_reason: Any,
    require_completed_counts: bool,
    allow_pre_4d_archive: bool,
) -> None:
    """Validate PR 4d analytic_prescreen required fields, per-round counts, and cumulative sums."""
    ps = record.get('analytic_prescreen')
    if allow_pre_4d_archive:
        if isinstance(ps, Mapping):
            init_p = ps.get('initial')
            iters_p = ps.get('iterations')
            has_new_ps = (
                'rejection_counts' in ps
                or (isinstance(init_p, Mapping) and 'rejection_counts' in init_p)
                or (
                    isinstance(iters_p, list)
                    and any(
                        isinstance(it, Mapping)
                        and (
                            'rejection_counts' in it
                            or (
                                isinstance(it.get('rounds'), list)
                                and any(isinstance(rd, Mapping) and 'rejection_counts' in rd for rd in it['rounds'])
                            )
                        )
                        for it in iters_p
                    )
                )
            )
            if has_new_ps:
                raise ValueError('pre-4d archive must not carry PR 4d analytic_prescreen.rejection_counts')
        return

    if not isinstance(ps, Mapping):
        raise ValueError('saved parametric record is missing required analytic_prescreen mapping')
    init_p = ps.get('initial')
    if not isinstance(init_p, Mapping):
        raise ValueError('saved analytic_prescreen is missing required initial mapping')
    for k in ('seed_tested', 'sobol_tested', 'seed_excluded_analytic', 'sobol_excluded_analytic'):
        v = init_p.get(k)
        if type(v) is not int or v < 0:
            raise ValueError(f'analytic_prescreen.initial.{k} must be a non-negative integer, got {v!r}')
    if init_p['seed_excluded_analytic'] > init_p['seed_tested']:
        raise ValueError('analytic_prescreen.initial.seed_excluded_analytic exceeds seed_tested')
    if init_p['sobol_excluded_analytic'] > init_p['sobol_tested']:
        raise ValueError('analytic_prescreen.initial.sobol_excluded_analytic exceeds sobol_tested')
    init_excl = int(init_p['seed_excluded_analytic']) + int(init_p['sobol_excluded_analytic'])
    init_rej = _validate_stage_rejection_counts(init_p.get('rejection_counts'), 'analytic_prescreen.initial')
    if sum(init_rej.values()) != init_excl:
        raise ValueError(
            f'analytic_prescreen.initial rejection_counts sum ({sum(init_rej.values())}) '
            f'disagrees with initial excluded_analytic ({init_excl})'
        )

    iters_p = ps.get('iterations')
    if not isinstance(iters_p, list):
        raise ValueError('saved analytic_prescreen.iterations must be a list')
    if require_completed_counts:
        expected_iters = n_proposals + 1 if stop_reason == 'candidate_pool_exhausted' else n_proposals
        if len(iters_p) != expected_iters:
            raise ValueError(
                f'completed analytic_prescreen.iterations length {len(iters_p)} differs from expected {expected_iters}'
            )

    total_tested = int(init_p['seed_tested']) + int(init_p['sobol_tested'])
    total_excl = init_excl
    cum_rej = dict(init_rej)
    for idx_it, it_p in enumerate(iters_p, 1):
        it_label = f'analytic_prescreen.iterations[{idx_it - 1}]'
        if not isinstance(it_p, Mapping) or type(it_p.get('iteration')) is not int or it_p.get('iteration') != idx_it:
            raise ValueError(f'{it_label}: invalid iteration entry or index')
        for k in ('pool_total', 'pool_feasible', 'excluded_analytic'):
            v = it_p.get(k)
            if type(v) is not int or v < 0:
                raise ValueError(f'{it_label}.{k} must be a non-negative integer, got {v!r}')
        if it_p['excluded_analytic'] > it_p['pool_total']:
            raise ValueError(f'{it_label}.excluded_analytic exceeds pool_total')
        if it_p['pool_feasible'] > it_p['pool_total']:
            raise ValueError(f'{it_label}.pool_feasible exceeds pool_total')
        it_rej = _validate_stage_rejection_counts(it_p.get('rejection_counts'), it_label)
        if sum(it_rej.values()) != int(it_p['excluded_analytic']):
            raise ValueError(
                f'{it_label}: rejection_counts sum ({sum(it_rej.values())}) '
                f'disagrees with excluded_analytic ({it_p["excluded_analytic"]})'
            )
        rounds = it_p.get('rounds')
        is_bo = method != 'sobol'
        if is_bo:
            rounds_used = it_p.get('rounds_used')
            if type(rounds_used) is not int or rounds_used < 1:
                raise ValueError(f'{it_label}.rounds_used must be an integer >= 1, got {rounds_used!r}')
            if not isinstance(rounds, list) or len(rounds) != rounds_used:
                raise ValueError(
                    f'{it_label}.rounds must be a list of length rounds_used ({rounds_used}), '
                    f'got {type(rounds).__name__ if not isinstance(rounds, list) else len(rounds)}'
                )
        elif rounds is not None and not isinstance(rounds, list):
            raise ValueError(f'{it_label}.rounds must be a list')

        if isinstance(rounds, list) and rounds:
            rd_gen_sum = 0
            rd_dedupe_sum = 0
            rd_fail_rad_sum = 0
            rd_excl_sum = 0
            rd_rej_sum = _empty_stage_rejection_counts()
            for r_idx, rd in enumerate(rounds, 1):
                r_label = f'{it_label}.rounds[{r_idx - 1}]'
                if not isinstance(rd, Mapping):
                    raise ValueError(f'{r_label} must be a mapping')
                if type(rd.get('round')) is not int or rd.get('round') != r_idx:
                    raise ValueError(f'{r_label}.round must be {r_idx}, got {rd.get("round")!r}')
                for rk in ('generated', 'excluded_dedupe', 'excluded_failure_radius', 'excluded_analytic', 'surviving'):
                    rv = rd.get(rk)
                    if type(rv) is not int or rv < 0:
                        raise ValueError(f'{r_label}.{rk} must be a non-negative integer, got {rv!r}')
                if (
                    rd['excluded_dedupe']
                    + rd['excluded_failure_radius']
                    + rd['excluded_analytic']
                    + rd['surviving']
                    != rd['generated']
                ):
                    raise ValueError(
                        f'{r_label}: excluded_dedupe + excluded_failure_radius + excluded_analytic + surviving '
                        f'disagrees with generated ({rd["generated"]})'
                    )
                r_excl = int(rd['excluded_analytic'])
                r_rej = _validate_stage_rejection_counts(rd.get('rejection_counts'), r_label)
                if sum(r_rej.values()) != r_excl:
                    raise ValueError(
                        f'{r_label}: rejection_counts sum ({sum(r_rej.values())}) '
                        f'disagrees with excluded_analytic ({r_excl})'
                    )
                rd_gen_sum += int(rd['generated'])
                rd_dedupe_sum += int(rd['excluded_dedupe'])
                rd_fail_rad_sum += int(rd['excluded_failure_radius'])
                rd_excl_sum += r_excl
                for st in PRESCREEN_REJECTION_STAGES:
                    rd_rej_sum[st] += r_rej[st]
            if rd_gen_sum != int(it_p['pool_total']):
                raise ValueError(
                    f'{it_label}: sum(rounds.generated) ({rd_gen_sum}) disagrees with pool_total ({it_p["pool_total"]})'
                )
            if int(rounds[-1]['surviving']) != int(it_p['pool_feasible']):
                raise ValueError(
                    f'{it_label}: final round surviving ({rounds[-1]["surviving"]}) '
                    f'disagrees with pool_feasible ({it_p["pool_feasible"]})'
                )
            if is_bo or 'excluded_dedupe' in it_p:
                if 'excluded_dedupe' not in it_p or type(it_p['excluded_dedupe']) is not int or rd_dedupe_sum != it_p['excluded_dedupe']:
                    raise ValueError(
                        f'{it_label}: sum(rounds.excluded_dedupe) ({rd_dedupe_sum}) '
                        f'disagrees with excluded_dedupe ({it_p.get("excluded_dedupe")!r})'
                    )
            if is_bo or 'excluded_failure_radius' in it_p:
                if (
                    'excluded_failure_radius' not in it_p
                    or type(it_p['excluded_failure_radius']) is not int
                    or rd_fail_rad_sum != it_p['excluded_failure_radius']
                ):
                    raise ValueError(
                        f'{it_label}: sum(rounds.excluded_failure_radius) ({rd_fail_rad_sum}) '
                        f'disagrees with excluded_failure_radius ({it_p.get("excluded_failure_radius")!r})'
                    )
            if is_bo or 'replaced_feasible' in it_p:
                expected_replaced = sum(int(rd['surviving']) for rd in rounds[:-1])
                if (
                    'replaced_feasible' not in it_p
                    or type(it_p['replaced_feasible']) is not int
                    or it_p['replaced_feasible'] != expected_replaced
                ):
                    raise ValueError(
                        f'{it_label}: replaced_feasible ({it_p.get("replaced_feasible")!r}) '
                        f'disagrees with prior rounds surviving sum ({expected_replaced})'
                    )
            if rd_excl_sum != int(it_p['excluded_analytic']) or rd_rej_sum != it_rej:
                raise ValueError(f'{it_label}: per-round rejection counts disagree with iteration totals')
        total_tested += int(it_p['pool_total'])
        total_excl += int(it_p['excluded_analytic'])
        for st in PRESCREEN_REJECTION_STAGES:
            cum_rej[st] += it_rej[st]

    saved_tested = ps.get('total_tested')
    saved_excl = ps.get('total_excluded_analytic')
    if type(saved_tested) is not int or saved_tested != total_tested:
        raise ValueError(f'analytic_prescreen.total_tested={saved_tested!r} disagrees with sum ({total_tested})')
    if type(saved_excl) is not int or saved_excl != total_excl:
        raise ValueError(
            f'analytic_prescreen.total_excluded_analytic={saved_excl!r} disagrees with sum ({total_excl})'
        )
    saved_cum_rej = _validate_stage_rejection_counts(ps.get('rejection_counts'), 'analytic_prescreen')
    if saved_cum_rej != cum_rej:
        raise ValueError(
            f'analytic_prescreen.rejection_counts={saved_cum_rej!r} disagrees with cumulative sum ({cum_rej!r})'
        )
    exp_ratio = float(total_excl / total_tested) if total_tested > 0 else 0.0
    saved_ratio = _finite_number(ps.get('analytic_exclusion_ratio'), 'analytic_prescreen.analytic_exclusion_ratio')
    if not math.isclose(saved_ratio, exp_ratio, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f'analytic_prescreen.analytic_exclusion_ratio={saved_ratio!r} disagrees with {exp_ratio!r}'
        )


def _record_has_any_pr4d_markers(frozen: Mapping[str, Any], record: Mapping[str, Any]) -> bool:
    """Return True if frozen or record contains any PR 4d-exclusive or retired failure-model key."""
    if any(k in frozen for k in ('failure_model', 'failure_model_summary', 'layer1_prescreen_policy')):
        return True
    if any(
        k in record
        for k in ('failure_model', 'failure_model_summary', 'layer1_prescreen_policy', 'auto_fine_check_deferrals')
    ):
        return True
    proposals_raw = record.get('proposals')
    if isinstance(proposals_raw, list) and any(
        isinstance(p, Mapping) and bool(_NEW_FAILURE_PROPOSAL_KEYS.intersection(p.keys()))
        for p in proposals_raw
    ):
        return True
    history_raw = record.get('history')
    if isinstance(history_raw, list) and any(
        isinstance(row, Mapping) and 'water_subcooling_margin' in row
        for row in history_raw
    ):
        return True
    ps_raw = record.get('analytic_prescreen')
    if isinstance(ps_raw, Mapping):
        if 'rejection_counts' in ps_raw:
            return True
        init_raw = ps_raw.get('initial')
        if isinstance(init_raw, Mapping) and 'rejection_counts' in init_raw:
            return True
        iters_raw = ps_raw.get('iterations')
        if isinstance(iters_raw, list) and any(
            isinstance(it, Mapping)
            and (
                'rejection_counts' in it
                or (
                    isinstance(it.get('rounds'), list)
                    and any(isinstance(rd, Mapping) and 'rejection_counts' in rd for rd in it['rounds'])
                )
            )
            for it in iters_raw
        ):
            return True
    fc_raw = record.get('fine_checks')
    if isinstance(fc_raw, Mapping) and any(
        isinstance(entry, Mapping) and 'water_subcooling_margin' in entry
        for entry in fc_raw.values()
    ):
        return True
    fcs_raw = record.get('fine_check_summary')
    if isinstance(fcs_raw, Mapping) and any(
        k in fcs_raw for k in ('auto_fine_checks_attempted', 'auto_deferrals_count', 'auto_deferred_indices')
    ):
        return True
    return False


def _validate_completed_archive_summaries(
    record: Mapping[str, Any],
    *,
    mode: str,
    n_init: int,
    n_iter: int,
    q_batch: int,
    allow_pre_4d_archive: bool = False,
) -> None:
    """Validate terminal stop-reason evidence and recomputed top-level summary fields from history."""
    history = record['history']
    proposals = record['proposals']
    stop_reason = record.get('stop_reason')
    budget = n_init + n_iter * q_batch

    streak = 0
    first_k_stop_idx: int | None = None
    for idx, row in enumerate(history):
        if row['status'] == 'failed':
            streak += 1
            if streak >= DEFAULT_CONSECUTIVE_FAILURE_STOP and first_k_stop_idx is None:
                first_k_stop_idx = idx
        else:
            streak = 0

    if stop_reason is None:
        if len(history) != budget or len(proposals) != n_iter:
            raise ValueError('completed parametric archive without stop_reason has incomplete history or proposals')
        if first_k_stop_idx is not None:
            raise ValueError(
                f'completed parametric archive without stop_reason reached K_fail_stop at design {first_k_stop_idx}'
            )
    elif stop_reason == 'consecutive_non_analytic_failures':
        if first_k_stop_idx is None:
            raise ValueError(
                f'consecutive_non_analytic_failures archive never reached K_fail_stop={DEFAULT_CONSECUTIVE_FAILURE_STOP}'
            )
        if first_k_stop_idx != len(history) - 1:
            raise ValueError(
                f'consecutive_non_analytic_failures archive first reached K_fail_stop at design {first_k_stop_idx} '
                f'instead of final design {len(history) - 1}'
            )
    elif stop_reason == 'candidate_pool_exhausted':
        if first_k_stop_idx is not None:
            raise ValueError(
                f'candidate_pool_exhausted archive reached K_fail_stop earlier at design {first_k_stop_idx}'
            )
        if len(proposals) >= n_iter:
            raise ValueError('candidate_pool_exhausted archive cannot have all n_iter proposals completed')
        expected_evals = n_init + len(proposals) * q_batch
        if len(history) != expected_evals:
            raise ValueError(
                f'candidate_pool_exhausted archive history length {len(history)} disagrees with completed batches {expected_evals}'
            )
        prescreen_doc = record.get('analytic_prescreen')
        ps_iters = prescreen_doc.get('iterations') if isinstance(prescreen_doc, Mapping) else None
        if not isinstance(ps_iters, list) or len(ps_iters) != len(proposals) + 1:
            raise ValueError('candidate_pool_exhausted archive is missing final exhausted analytic_prescreen iteration')
        last_ps = ps_iters[-1]
        if not isinstance(last_ps, Mapping) or last_ps.get('iteration') != len(proposals) + 1:
            raise ValueError('candidate_pool_exhausted archive final analytic_prescreen iteration index mismatch')
        pf = last_ps.get('pool_feasible')
        if type(pf) is not int or pf < 0 or pf >= q_batch:
            raise ValueError(
                f'candidate_pool_exhausted archive final pool_feasible={pf!r} does not show exhaustion (< {q_batch})'
            )

    usable_rows = [row for row in history if row['status'] == 'completed']
    failed_rows = [row for row in history if row['status'] == 'failed']
    n_usable = len(usable_rows)
    n_failed = len(failed_rows)
    n_evaluated = n_usable + n_failed
    n_obj = 2 if mode == 'pareto_q_dp' else 1
    obj_vals = np.asarray([row['model_y'][:n_obj] for row in usable_rows], dtype=np.float64).reshape(-1, n_obj)
    feas_mask = np.asarray([bool(row['feasible']) for row in usable_rows], dtype=bool)
    formal_mask = np.asarray(
        [bool(row['feasible']) and bool(row.get('coarse_formal_eligible')) for row in usable_rows],
        dtype=bool,
    )
    expl_mask = np.asarray(
        [
            bool(row['feasible'])
            and bool(row.get('coarse_exploration_eligible'))
            and not bool(row.get('coarse_formal_eligible'))
            for row in usable_rows
        ],
        dtype=bool,
    )
    front_all = _pareto_mask_max(obj_vals, valid=feas_mask)
    front_formal = _pareto_mask_max(obj_vals, valid=formal_mask)
    front_expl = _pareto_mask_max(obj_vals, valid=expl_mask)

    expected_counts = {
        'n_evaluated': n_evaluated,
        'n_usable': n_usable,
        'n_failed': n_failed,
        'n_feasible': int(np.count_nonzero(feas_mask)),
        'n_coarse_formal': int(np.count_nonzero([bool(row.get('coarse_formal_eligible')) for row in usable_rows])),
        'n_coarse_exploration': int(np.count_nonzero([bool(row.get('coarse_exploration_eligible')) for row in usable_rows])),
        'consecutive_non_analytic_failures': streak,
    }
    for key, exp_val in expected_counts.items():
        if type(record.get(key)) is not int or record.get(key) != exp_val:
            raise ValueError(f'completed parametric archive {key}={record.get(key)!r} disagrees with history ({exp_val})')

    uf_saved = _finite_number(record.get('usable_fraction'), 'usable_fraction')
    if not math.isclose(uf_saved, n_usable / n_evaluated, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError('completed parametric archive usable_fraction disagrees with history')

    exp_fail_counts = {kind: 0 for kind in _FAILURE_KINDS}
    for frow in failed_rows:
        kind = str(frow.get('failure_kind', 'other'))
        exp_fail_counts[kind if kind in exp_fail_counts else 'other'] += 1
    if record.get('failure_counts') != exp_fail_counts:
        raise ValueError('completed parametric archive failure_counts disagrees with history')

    exp_coarse = [row['index'] for row, keep in zip(usable_rows, front_all, strict=True) if keep]
    exp_formal_front = [row['index'] for row, keep in zip(usable_rows, front_formal, strict=True) if keep]
    exp_expl_front = [row['index'] for row, keep in zip(usable_rows, front_expl, strict=True) if keep]
    if record.get('pareto_indices') != exp_coarse or record.get('coarse_pareto_indices') != exp_coarse:
        raise ValueError('completed parametric archive coarse_pareto_indices disagrees with history')
    if record.get('formal_coarse_pareto_indices') != exp_formal_front:
        raise ValueError('completed parametric archive formal_coarse_pareto_indices disagrees with history')
    if record.get('exploration_coarse_pareto_indices') != exp_expl_front:
        raise ValueError('completed parametric archive exploration_coarse_pareto_indices disagrees with history')

    if expected_counts['n_feasible'] == 0 and usable_rows:
        exp_nearest = int(min(usable_rows, key=lambda r: (float(r['objectives']['max_violation']), int(r['index'])))['index'])
    else:
        exp_nearest = None
    if record.get('nearest_infeasible_index') != exp_nearest:
        raise ValueError('completed parametric archive nearest_infeasible_index disagrees with history')

    if mode == 'pareto_q_dp':
        ref_pt = record.get('ref_point')
        if ref_pt is not None:
            if record.get('hypervolume_status') != 'available':
                raise ValueError('completed parametric archive hypervolume_status must be "available"')
            hv_checks = [('hypervolume', feas_mask)]
            if not allow_pre_4d_archive or 'formal_hypervolume' in record:
                hv_checks.append(('formal_hypervolume', formal_mask))
            if not allow_pre_4d_archive or 'exploration_hypervolume' in record:
                hv_checks.append(('exploration_hypervolume', expl_mask))
            for key, mask_val in hv_checks:
                exp_hv = compute_hypervolume(obj_vals, ref_pt, feasible_mask=mask_val)
                got_hv = _finite_number(record.get(key), key)
                assert exp_hv is not None
                if not math.isclose(got_hv, exp_hv, rel_tol=0.0, abs_tol=1e-12):
                    raise ValueError(f'completed parametric archive {key}={got_hv!r} disagrees with history ({exp_hv!r})')
            hv_hist: list[float] = []
            seen_y: list[list[float]] = []
            seen_f: list[bool] = []
            for row in history:
                if row['status'] == 'completed':
                    seen_y.append(row['model_y'][:2])
                    seen_f.append(bool(row['feasible']))
                val_hv = compute_hypervolume(seen_y, ref_pt, feasible_mask=seen_f)
                assert val_hv is not None
                hv_hist.append(val_hv)
            saved_hv_hist = record.get('hypervolume_history')
            if not isinstance(saved_hv_hist, list) or len(saved_hv_hist) != len(hv_hist):
                raise ValueError('completed parametric archive hypervolume_history length disagrees with history')
            for idx_hv, (g_hv, e_hv) in enumerate(zip(saved_hv_hist, hv_hist, strict=True)):
                if not math.isclose(_finite_number(g_hv, f'hypervolume_history[{idx_hv}]'), e_hv, rel_tol=0.0, abs_tol=1e-12):
                    raise ValueError(f'completed parametric archive hypervolume_history[{idx_hv}] disagrees with history')
        else:
            if record.get('hypervolume_status') != 'unavailable' or record.get('hypervolume') is not None:
                raise ValueError('completed parametric archive without ref_point must mark hypervolume unavailable')
    else:
        if record.get('hypervolume_status') != 'not_applicable' or record.get('hypervolume') is not None:
            raise ValueError('completed single-objective parametric archive must mark hypervolume not_applicable')


def validate_completed_parametric_archive(
    study_dir: str | Path,
    *,
    allow_pre_4d_archive: bool = False,
) -> dict[str, Any]:
    """Validate a completed ``optimization_parametric_v1`` archive read-only.

    Strict PR 4d Layer 1 policy, failure-model fields, and per-proposal
    diagnostics are required by default. Pass ``allow_pre_4d_archive=True``
    only for read-only loading of completed uniform pre-4d archives (all
    PR 4d failure-model and Layer 1 policy keys must be uniformly absent;
    mixed, half-upgraded, or retired ``gp_usability_v1``/``gp_margin_usability_v2``
    records are always rejected). ``resume_parametric_optimization`` and
    ``repeat_parametric_optimization`` never enable this flag.
    """
    if type(allow_pre_4d_archive) is not bool:
        raise ValueError('allow_pre_4d_archive must be a boolean')
    root = Path(study_dir).resolve(strict=True)
    record_path = root / 'optimization.json'
    input_path = root / 'optimization-input.json'
    if not record_path.is_file():
        raise ValueError(f'completed parametric archive is missing optimization.json: {root}')
    if not input_path.is_file():
        raise ValueError(f'completed parametric archive is missing optimization-input.json: {root}')
    record = json.loads(record_path.read_text(encoding='utf-8'))
    frozen = json.loads(input_path.read_text(encoding='utf-8'))
    if not isinstance(record, dict):
        raise ValueError('saved optimization.json must be a JSON object')
    if not isinstance(frozen, dict):
        raise ValueError('saved optimization-input.json must be a JSON object')
    if record.get('status') != 'completed':
        raise ValueError(f'completed parametric archive requires status="completed", got {record.get("status")!r}')
    stop_reason = record.get('stop_reason')
    if stop_reason not in (None, 'consecutive_non_analytic_failures', 'candidate_pool_exhausted'):
        raise ValueError(f'completed parametric archive has unsupported stop_reason: {stop_reason!r}')

    is_pure_pre = not _record_has_any_pr4d_markers(frozen, record)
    use_pre_mode = bool(allow_pre_4d_archive and is_pure_pre)

    _validate_saved_parametric_policy(
        frozen,
        'optimization-input.json',
        allow_pre_4d_archive=use_pre_mode,
        is_input=True,
    )
    _validate_saved_parametric_policy(
        record,
        'optimization.json',
        allow_pre_4d_archive=use_pre_mode,
        is_input=False,
    )

    method = frozen['method']
    n_init = frozen.get('n_init')
    n_iter = frozen.get('n_iter')
    q_batch = frozen.get('q_batch')
    seed = frozen.get('seed')
    for name, value, minimum in (
        ('n_init', n_init, 1),
        ('n_iter', n_iter, 0),
        ('q_batch', q_batch, 1),
        ('seed', seed, 0),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f'saved parametric input {name} must be an integer >= {minimum}')

    raw_inputs = tuple(_saved_conditions(frozen))
    if not raw_inputs or len(raw_inputs) > 4:
        raise ValueError('saved parametric archive requires 1 to 4 operating conditions')
    for cid, cfg, _, _ in raw_inputs:
        if isinstance(cfg, ComputeConfig) and cfg.zones.enabled:
            raise ValueError(f'{cid}: parametric_v1 requires uniform cell geometry (zones disabled)')
    ids = tuple(row[0] for row in raw_inputs)
    requirements = validate_parametric_requirements(frozen['parametric_requirements'], ids)
    mode = requirements['objective_mode']
    if mode == 'pareto_q_dp' and method not in ('qlognehvi', 'sobol'):
        raise ValueError('pareto_q_dp requires method="qlognehvi" or "sobol"')
    if mode in ('min_mass', 'min_volume') and method not in ('qlognei', 'sobol'):
        raise ValueError(f'{mode} requires method="qlognei" or "sobol"')

    normalized_inputs = tuple(
        (
            cid,
            replace(
                cfg,
                fluid_A=replace(cfg.fluid_A, mass_flow_kg_s=float(a)),
                fluid_B=replace(cfg.fluid_B, mass_flow_kg_s=float(b)),
            ),
            float(a),
            float(b),
        )
        for cid, cfg, a, b in raw_inputs
    )
    space_kwargs = _extract_space_kwargs(frozen)
    if use_pre_mode:
        space_l1_kwargs: dict[str, Any] = {
            'screen_rounded': False,
            'screen_air_1d_df': False,
            'screen_inlet_re': False,
        }
    else:
        l1_pol = _validate_layer1_prescreen_policy(frozen['layer1_prescreen_policy'], 'optimization-input.json')
        space_l1_kwargs = {
            'screen_rounded': True,
            'screen_air_1d_df': True,
            'screen_inlet_re': True,
            'preparation_extrap_allow': bool(l1_pol['effective_preparation_extrap_allow']),
        }
    space = build_parametric_space(
        normalized_inputs,
        objective_mode=mode,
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

    norm_initial_candidates: list[list[float]] | None = None
    if frozen.get('initial_candidates') is not None:
        norm_initial_candidates = []
        for item in frozen['initial_candidates']:
            vec = np.asarray(reject_boolean(item), dtype=np.float64)
            if vec.ndim != 1 or vec.size != space.dim or not np.all(np.isfinite(vec)):
                raise ValueError(f'each initial candidate must contain {space.dim} finite numbers')
            norm_initial_candidates.append(vec.tolist())

    cap_ref = space.build_capacity_reference()
    initial_designs, initial_sobol_cursor, _, _ = select_initial_designs(
        space,
        n_init=n_init,
        seed=seed,
        initial_candidates=norm_initial_candidates,
        capacity_reference=cap_ref,
    )
    _check_saved_parametric_search(
        record,
        frozen,
        initial_designs,
        initial_sobol_cursor,
        space,
        requirements,
        root,
        allow_pre_4d_archive=use_pre_mode,
    )
    history = record['history']
    if any(row.get('status') not in ('completed', 'failed') for row in history):
        raise ValueError('completed parametric archive must contain only terminal completed/failed rows')
    if not any(row.get('status') == 'completed' for row in history):
        raise ValueError('completed parametric archive must contain at least one usable design')
    _validate_completed_archive_summaries(
        record,
        mode=mode,
        n_init=n_init,
        n_iter=n_iter,
        q_batch=q_batch,
        allow_pre_4d_archive=use_pre_mode,
    )
    return record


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
    """Start a parametric 3D optimization study and retain fixed inputs for recovery."""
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
    """Validate and continue a saved optimization_parametric_v1 search in a new directory."""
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
    """Start a fresh parametric search from a saved optimization-input.json."""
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
    resume_from: tuple[Path, dict[str, Any], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if method not in ('qlognehvi', 'qlognei', 'sobol'):
        raise ValueError(f'parametric_v1 supports method qlognehvi, qlognei, or sobol; got {method!r}')
    for name, value, minimum in (
        ('n_init', n_init, 1),
        ('n_iter', n_iter, 0),
        ('q_batch', q_batch, 1),
        ('seed', seed, 0),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
    excl_radius = DEFAULT_FAILURE_EXCLUSION_RADIUS
    max_consecutive_failures = DEFAULT_CONSECUTIVE_FAILURE_STOP

    raw_inputs = deepcopy(tuple(conditions))
    if not raw_inputs or len(raw_inputs) > 4:
        raise ValueError('parametric_v1 requires 1 to 4 operating conditions')
    for cid, cfg, _, _ in raw_inputs:
        if isinstance(cfg, ComputeConfig) and cfg.zones.enabled:
            raise ValueError(f'{cid}: parametric_v1 requires uniform cell geometry (zones disabled)')
    ids = tuple(row[0] for row in raw_inputs)
    requirements = validate_parametric_requirements(parametric_requirements, ids)
    mode = requirements['objective_mode']
    if mode == 'pareto_q_dp' and method not in ('qlognehvi', 'sobol'):
        raise ValueError('pareto_q_dp requires method="qlognehvi" or "sobol"')
    if mode in ('min_mass', 'min_volume') and method not in ('qlognei', 'sobol'):
        raise ValueError(f'{mode} requires method="qlognei" or "sobol"')

    normalized_inputs = tuple(
        (
            cid,
            replace(
                cfg,
                fluid_A=replace(cfg.fluid_A, mass_flow_kg_s=float(a)),
                fluid_B=replace(cfg.fluid_B, mass_flow_kg_s=float(b)),
            ),
            float(a),
            float(b),
        )
        for cid, cfg, a, b in raw_inputs
    )

    space = build_parametric_space(
        normalized_inputs,
        variables=variables,
        bounds=bounds,
        port_template=port_template,
        arrangement=arrangement,
        objective_mode=mode,
        allow_df_speed_admission=allow_df_speed_admission,
        allow_low_re_corners=allow_low_re_corners,
        max_low_re_heat_share=max_low_re_heat_share,
        allow_calibration_transfer=allow_calibration_transfer,
        allow_nu_re_extrapolation=allow_nu_re_extrapolation,
        solid_density_kg_m3=requirements['solid_density_kg_m3'],
        material_label=requirements['material_label'],
        M_max_kg=requirements.get('M_max_kg'),
        V_max_m3=requirements.get('V_max_m3'),
        min_cells_per_axis=min_cells_per_axis,
        min_port_width_m=min_port_width_m,
    )
    policy = validate_parametric_research_policy(
        space.allow_low_re_corners,
        space.max_low_re_heat_share,
        allow_nu_re_extrapolation=False,
        allow_df_speed_admission=space.allow_df_speed_admission,
        allow_calibration_transfer=space.allow_calibration_transfer,
    )
    fc_config = normalize_fine_check_config(fine_check)
    if fc_config is not None:
        resolve_parametric_fine_grid(
            space,
            fine_grid=fc_config['fine_grid'],
            fine_fixed_port_x_cells=fc_config['fine_fixed_port_x_cells'],
        )
    workers = condition_worker_count(workers, len(normalized_inputs), control)

    # Check BO dependency availability before writing files or running solves.
    versions = {'scipy': scipy_version}
    if method != 'sobol':
        versions.update(_bo_versions())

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
        space,
        n_init=n_init,
        seed=seed,
        initial_candidates=norm_initial_candidates,
        capacity_reference=cap_ref,
    )

    budget = n_init + n_iter * q_batch
    schema = parametric_model_schema(requirements)
    model_cols = list(schema['objective_columns']) + list(schema['extra_constraint_columns'])
    if mode == 'pareto_q_dp':
        obj_directions = {'U': 'maximize', 'R': 'minimize'}
    elif mode == 'min_mass':
        obj_directions = {'core_mass_kg': 'minimize'}
    else:
        obj_directions = {'envelope_volume_m3': 'minimize'}

    root = Path(output_dir).resolve()
    failure_model = _expected_failure_model_for_method(method)
    layer1_policy = space.layer1_prescreen_policy()
    frozen: dict[str, Any] = {
        'format': PARAMETRIC_OPTIMIZATION_FORMAT,
        'method': method,
        'failure_model': failure_model,
        'layer1_prescreen_policy': layer1_policy,
        'backend': control.backend,
        'seed': seed,
        'dimension': 3,
        'n_init': n_init,
        'n_iter': n_iter,
        'q_batch': q_batch,
        'failure_exclusion_radius': excl_radius,
        'max_consecutive_failures': max_consecutive_failures,
        'allow_low_re_corners': policy['allow_low_re_corners'],
        'max_low_re_heat_share': policy['max_low_re_heat_share'],
        'allow_df_speed_admission': policy['allow_df_speed_admission'],
        'allow_calibration_transfer': policy['allow_calibration_transfer'],
        'allow_nu_re_extrapolation': False,
        'software_versions': versions,
        'parametric_space': space.to_dict(),
        'parametric_requirements': deepcopy(requirements),
        'initial_candidates': deepcopy(norm_initial_candidates),
        'conditions': [
            {
                'condition_id': cid,
                'config': cfg.to_dict(),
                'mass_flow_A_kg_s': a,
                'mass_flow_B_kg_s': b,
            }
            for cid, cfg, a, b in normalized_inputs
        ],
    }
    if fc_config is not None:
        frozen['fine_check'] = deepcopy(fc_config)

    if resume_from is not None:
        source_root, saved, saved_input = resume_from
        if saved_input != frozen:
            raise ValueError('saved parametric input or software versions differ from this execution')
        _check_saved_parametric_search(
            saved,
            frozen,
            initial_designs,
            initial_sobol_cursor,
            space,
            requirements,
            source_root,
            verify_pending_failure_guard=True,
        )
        from tm1.file_io.file_snapshot import copy_saved_file

        def copy_archive_file(src, dst):
            nonlocal on_output_created
            if on_output_created is not None:
                on_output_created(root)
                on_output_created = None
            return copy_saved_file(src, dst)

        shutil.copytree(
            source_root,
            root,
            copy_function=copy_archive_file,
            ignore=lambda directory, names: (
                {'optimization.json', '.tm1-study.lock'} if Path(directory) == source_root else set()
            ),
        )
    else:
        root.mkdir(parents=True, exist_ok=False)
        if on_output_created is not None:
            on_output_created(root)
        write_text(
            root / 'optimization-input.json',
            json.dumps(frozen, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
        )

    history: list[dict[str, Any]] = []
    record: dict[str, Any] = {
        **deepcopy(frozen),
        'workers': workers,
        'design_budget': budget,
        'baseline_batches': 0,
        'status': 'running',
        'stage': 'initial',
        'reason': None,
        'stop_reason': None,
        'iteration': 0,
        'objective_mode': mode,
        'objective_directions': obj_directions,
        'model_objectives': model_cols,
        'derived_constraints': deepcopy(schema['derived_constraints']),
        'ref_point': None,
        'hypervolume': None,
        'hypervolume_status': 'not_applicable' if mode != 'pareto_q_dp' else 'unavailable',
        'hypervolume_history': [],
        'formal_hypervolume': None,
        'exploration_hypervolume': None,
        'formal_hypervolume_history': [],
        'exploration_hypervolume_history': [],
        'verification_coverage': 'none',
        'recommendation_track': 'not_final_checked',
        'recommendation_label_zh': RECOMMENDATION_LABELS_ZH['not_final_checked'],
        'recommendation_revision': 0,
        'fine_check_config': deepcopy(fc_config),
        'fine_checks': {},
        'auto_fine_check_deferrals': {},
        'verified_pareto_indices': [],
        'formal_verified_pareto_indices': [],
        'exploration_verified_pareto_indices': [],
        'recommended_indices': [],
        'verified_pareto_scope': VERIFIED_PARETO_SCOPE,
        'initial_designs': initial_designs.tolist(),
        'initial_sobol_cursor': initial_sobol_cursor,
        'analytic_prescreen': {
            'initial': deepcopy(init_prescreen),
            'iterations': [],
            'total_tested': init_prescreen['seed_tested'] + init_prescreen['sobol_tested'],
            'total_excluded_analytic': init_prescreen['seed_excluded_analytic'] + init_prescreen['sobol_excluded_analytic'],
            'rejection_counts': deepcopy(init_prescreen['rejection_counts']),
            'analytic_exclusion_ratio': init_prescreen['exclusion_ratio'],
        },
        'proposals': [],
        'history': history,
        'pareto_indices': [],
        'coarse_pareto_indices': [],
        'formal_coarse_pareto_indices': [],
        'exploration_coarse_pareto_indices': [],
        'nearest_infeasible_index': None,
        'n_evaluated': 0,
        'n_usable': 0,
        'n_failed': 0,
        'n_feasible': 0,
        'n_coarse_formal': 0,
        'n_coarse_exploration': 0,
        'consecutive_non_analytic_failures': 0,
        'failure_counts': {kind: 0 for kind in _FAILURE_KINDS},
        'failure_model_summary': _summarize_failure_model(method, ()),
        'usable_fraction': None,
        'per_side_accuracy_statement': deepcopy(PER_SIDE_ACCURACY_STATEMENT),
    }
    resumed_exhausted_iteration: int | None = None
    if resume_from is not None:
        # Reconstruct from canonical template rather than copying untrusted top-level keys from saved report.
        history = deepcopy(saved['history'])
        record['history'] = history
        record['proposals'] = deepcopy(saved['proposals'])
        record['ref_point'] = deepcopy(saved.get('ref_point'))
        saved_prescreen = saved.get('analytic_prescreen')
        if isinstance(saved_prescreen, Mapping) and isinstance(saved_prescreen.get('iterations'), list):
            record['analytic_prescreen']['iterations'] = deepcopy(saved_prescreen['iterations'])
        if (
            saved.get('stop_reason') == 'candidate_pool_exhausted'
            and saved.get('stage') == 'fine_check'
            and len(record['analytic_prescreen']['iterations']) == len(record['proposals']) + 1
        ):
            last_saved_ps = record['analytic_prescreen']['iterations'][-1]
            if (
                last_saved_ps.get('iteration') == len(record['proposals']) + 1
                and type(last_saved_ps.get('pool_feasible')) is int
                and 0 <= last_saved_ps['pool_feasible'] < q_batch
            ):
                resumed_exhausted_iteration = len(record['proposals']) + 1
        record['elapsed_s'] = float(saved.get('elapsed_s', 0.0))
        record['resumed_from'] = str(source_root)
        if isinstance(saved.get('fine_check_config'), Mapping):
            active_saved_fc = normalize_fine_check_config(saved['fine_check_config'])
            if active_saved_fc is not None:
                resolve_parametric_fine_grid(
                    space,
                    fine_grid=active_saved_fc['fine_grid'],
                    fine_fixed_port_x_cells=active_saved_fc['fine_fixed_port_x_cells'],
                )
                fc_config = deepcopy(active_saved_fc)
                record['fine_check_config'] = deepcopy(active_saved_fc)
        if isinstance(saved.get('fine_checks'), Mapping):
            record['fine_checks'] = deepcopy(dict(saved['fine_checks']))
        if isinstance(saved.get('auto_fine_check_deferrals'), Mapping):
            record['auto_fine_check_deferrals'] = deepcopy(dict(saved['auto_fine_check_deferrals']))
        if record['fine_checks'] or record['auto_fine_check_deferrals']:
            record['recommendation_revision'] = int(saved.get('recommendation_revision', 0))
            if isinstance(saved.get('fine_check_summary'), Mapping):
                record['fine_check_summary'] = deepcopy(dict(saved['fine_check_summary']))

    # Track port masks from resumed proposals/history so mask degeneration stays consistent.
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
    sobol_cursor = (
        int(record['proposals'][-1]['sobol_cursor'])
        if method == 'sobol' and record['proposals'] and 'sobol_cursor' in record['proposals'][-1]
        else initial_sobol_cursor
    )
    all_completed_condition_rows: list[dict[str, Any]] = []

    def observations() -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
        rows = [row for row in history if row['status'] == 'completed']
        x_mat = np.asarray([row['x_decision'] for row in rows], dtype=np.float64).reshape(-1, space.dim)
        y_mat = np.asarray([row['model_y'] for row in rows], dtype=np.float64).reshape(-1, len(model_cols))
        return x_mat, y_mat, rows

    def evaluated_and_failed_x() -> tuple[np.ndarray, np.ndarray]:
        eval_rows = [row['x_decision'] for row in history if row['status'] in ('completed', 'failed')]
        fail_rows = [row['x_decision'] for row in history if row['status'] == 'failed']
        return (
            np.asarray(eval_rows, dtype=np.float64).reshape(-1, space.dim),
            np.asarray(fail_rows, dtype=np.float64).reshape(-1, space.dim),
        )

    def trailing_failures(limit: int | None = None) -> int:
        rows_slice = history if limit is None else history[:limit]
        count = 0
        for row in reversed(rows_slice):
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
        rej_totals = _empty_stage_rejection_counts()
        init_rej = init_p.get('rejection_counts')
        if isinstance(init_rej, Mapping):
            for stage in PRESCREEN_REJECTION_STAGES:
                rej_totals[stage] += int(init_rej.get(stage, 0))
        for it_p in record['analytic_prescreen']['iterations']:
            tested += int(it_p['pool_total'])
            excl += int(it_p['excluded_analytic'])
            it_rej = it_p.get('rejection_counts')
            if isinstance(it_rej, Mapping):
                for stage in PRESCREEN_REJECTION_STAGES:
                    rej_totals[stage] += int(it_rej.get(stage, 0))
        record['analytic_prescreen']['total_tested'] = tested
        record['analytic_prescreen']['total_excluded_analytic'] = excl
        record['analytic_prescreen']['rejection_counts'] = rej_totals
        record['analytic_prescreen']['analytic_exclusion_ratio'] = float(excl / tested) if tested > 0 else 0.0

    started = perf_counter()
    prior_elapsed = float(record.get('elapsed_s', 0.0))
    batch_started: float | None = None
    proposal_started: float | None = None
    condition_states: list[dict[str, Any]] = []

    def notify() -> None:
        if on_update is None:
            return
        now = perf_counter()
        finished = [row for row in history if row['status'] in ('completed', 'failed') and 'elapsed_s' in row]
        proposals = record['proposals']
        pending_proposals = max(0, n_iter - len(proposals)) if method != 'sobol' else 0
        eta: float | None = None
        if finished and (not pending_proposals or proposals):
            mean_batch = float(np.mean([row['elapsed_s'] for row in finished]))
            pending_batches = max(0, budget - len(finished))
            eta = pending_batches * mean_batch
            if batch_started is not None:
                eta -= min(now - batch_started, mean_batch)
            if pending_proposals:
                mean_proposal = float(np.mean([row['elapsed_s'] for row in proposals]))
                eta += pending_proposals * mean_proposal
                if proposal_started is not None:
                    eta -= min(now - proposal_started, mean_proposal)
            eta = max(0.0, eta)
        if record['status'] != 'running':
            eta = 0.0 if record['status'] == 'completed' else None
        on_update(dict(
            report=deepcopy(record),
            conditions=deepcopy(condition_states),
            elapsed_s=prior_elapsed + now - started,
            eta_s=eta,
        ))

    def batch_update(states: list[dict[str, Any]]) -> None:
        nonlocal condition_states
        condition_states = states
        notify()

    notifications: dict[str, Any] = {'on_update': batch_update} if on_update is not None else {}
    if pause_check is not None:
        notifications['pause_check'] = pause_check

    def publish(primary_error: BaseException | None = None) -> None:
        try:
            _, values, rows = observations()
            n_obj = 2 if mode == 'pareto_q_dp' else 1
            feas_mask = np.asarray([bool(row['feasible']) for row in rows], dtype=bool)
            formal_mask = np.asarray(
                [bool(row['feasible']) and bool(row.get('coarse_formal_eligible')) for row in rows],
                dtype=bool,
            )
            expl_mask = np.asarray(
                [
                    bool(row['feasible'])
                    and bool(row.get('coarse_exploration_eligible'))
                    and not bool(row.get('coarse_formal_eligible'))
                    for row in rows
                ],
                dtype=bool,
            )
            obj_vals = values[:, :n_obj]
            front_all = _pareto_mask_max(obj_vals, valid=feas_mask)
            front_formal = _pareto_mask_max(obj_vals, valid=formal_mask)
            front_expl = _pareto_mask_max(obj_vals, valid=expl_mask)

            coarse_indices = [row['index'] for row, keep in zip(rows, front_all) if keep]
            record['pareto_indices'] = coarse_indices
            record['coarse_pareto_indices'] = coarse_indices
            record['formal_coarse_pareto_indices'] = [row['index'] for row, keep in zip(rows, front_formal) if keep]
            record['exploration_coarse_pareto_indices'] = [row['index'] for row, keep in zip(rows, front_expl) if keep]

            n_feasible = int(np.count_nonzero(feas_mask))
            record['n_feasible'] = n_feasible
            record['n_coarse_formal'] = int(np.count_nonzero(
                [bool(row.get('coarse_formal_eligible')) for row in rows]
            ))
            record['n_coarse_exploration'] = int(np.count_nonzero(
                [bool(row.get('coarse_exploration_eligible')) for row in rows]
            ))
            if n_feasible == 0 and rows:
                nearest = min(rows, key=lambda r: (float(r['objectives']['max_violation']), int(r['index'])))
                record['nearest_infeasible_index'] = int(nearest['index'])
            else:
                record['nearest_infeasible_index'] = None

            failed_rows = [row for row in history if row['status'] == 'failed']
            n_evaluated = len(rows) + len(failed_rows)
            record['n_evaluated'] = n_evaluated
            record['n_usable'] = len(rows)
            record['n_failed'] = len(failed_rows)
            record['usable_fraction'] = float(len(rows) / n_evaluated) if n_evaluated > 0 else None
            record['consecutive_non_analytic_failures'] = trailing_failures()
            counts = {kind: 0 for kind in _FAILURE_KINDS}
            for frow in failed_rows:
                kind = str(frow.get('failure_kind', 'other'))
                counts[kind if kind in counts else 'other'] += 1
            record['failure_counts'] = counts

            if mode == 'pareto_q_dp':
                ref_pt = record.get('ref_point')
                if ref_pt is not None and len(rows) > 0:
                    record['hypervolume'] = compute_hypervolume(obj_vals, ref_pt, feasible_mask=feas_mask)
                    record['formal_hypervolume'] = compute_hypervolume(obj_vals, ref_pt, feasible_mask=formal_mask)
                    record['exploration_hypervolume'] = compute_hypervolume(obj_vals, ref_pt, feasible_mask=expl_mask)
                    record['hypervolume_status'] = 'available'
                else:
                    record['hypervolume'] = None
                    record['formal_hypervolume'] = None
                    record['exploration_hypervolume'] = None
                    record['hypervolume_status'] = 'unavailable'
                # Recompute monotonic overall and per-track hypervolume histories across all evaluated steps.
                hv_hist: list[float | None] = []
                formal_hv_hist: list[float | None] = []
                expl_hv_hist: list[float | None] = []
                if ref_pt is not None:
                    seen_y: list[list[float]] = []
                    seen_f: list[bool] = []
                    seen_formal: list[bool] = []
                    seen_expl: list[bool] = []
                    for row in history:
                        if row['status'] not in ('completed', 'failed'):
                            continue
                        if row['status'] == 'completed':
                            seen_y.append(row['model_y'][:2])
                            is_feas = bool(row['feasible'])
                            is_formal = is_feas and bool(row.get('coarse_formal_eligible'))
                            is_expl = is_feas and bool(row.get('coarse_exploration_eligible')) and not is_formal
                            seen_f.append(is_feas)
                            seen_formal.append(is_formal)
                            seen_expl.append(is_expl)
                        hv_hist.append(compute_hypervolume(seen_y, ref_pt, feasible_mask=seen_f))
                        formal_hv_hist.append(compute_hypervolume(seen_y, ref_pt, feasible_mask=seen_formal))
                        expl_hv_hist.append(compute_hypervolume(seen_y, ref_pt, feasible_mask=seen_expl))
                record['hypervolume_history'] = hv_hist
                record['formal_hypervolume_history'] = formal_hv_hist
                record['exploration_hypervolume_history'] = expl_hv_hist
            else:
                record['ref_point'] = None
                record['hypervolume'] = None
                record['formal_hypervolume'] = None
                record['exploration_hypervolume'] = None
                record['hypervolume_status'] = 'not_applicable'
                record['hypervolume_history'] = []
                record['formal_hypervolume_history'] = []
                record['exploration_hypervolume_history'] = []

            refresh_prescreen_totals()
            record['failure_model_summary'] = _summarize_failure_model(method, record['proposals'])
            apply_parametric_recommendations(record, fine_check_config=fc_config)
            record['elapsed_s'] = prior_elapsed + perf_counter() - started
            with _acquire_study_lock(root):
                write_text(
                    root / 'optimization.json',
                    json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
                )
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
        record['stage'] = stage
        publish()
        check_stop()

    highest_progress = int(
        100 * sum(row['status'] in ('completed', 'failed') for row in history) / max(budget, 1)
    )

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
            conds,
            output_dir=root / directory,
            baseline=None,
            control=batch_control(unit),
            workers=workers,
            resume_saved=resume_from is not None,
            allow_nu_re_extrapolation=False,
            allow_low_re_corners=policy['allow_low_re_corners'],
            max_low_re_heat_share=policy['max_low_re_heat_share'],
            allow_df_speed_admission=policy['allow_df_speed_admission'],
            allow_calibration_transfer=policy['allow_calibration_transfer'],
            mid_solve_checkpoint=False,
            low_re_eligibility_cap=policy['max_low_re_heat_share'],
            include_low_re_margin=policy['allow_low_re_corners'],
            collect_water_subcooling_margin=True,
            **notifications,
        )

    def evaluate_design(x: np.ndarray, iteration: int) -> bool:
        """Evaluate one design; return True if consecutive non-analytic failures hit K_fail_stop."""
        nonlocal batch_started, condition_states, cursor
        previous = deepcopy(history[cursor]) if cursor < len(history) else None
        if previous is None:
            x_list = np.asarray(x, dtype=np.float64).tolist()
            row: dict[str, Any] = {
                'index': cursor,
                'iteration': iteration,
                'phase': 'initial' if iteration == 0 else 'iteration',
                'x_decision': x_list,
                'params': space.decode_decision(x_list),
                'directory': f'design_{cursor:04d}',
                'status': 'running',
                'reason': None,
                'objectives': None,
                'constraint_checks': None,
                'model_y': None,
                'feasible': None,
                'coarse_formal_eligible': None,
                'coarse_exploration_eligible': None,
                'point_verification_status': None,
                'condition_eligibility': None,
                'drag_sources': None,
                'water_subcooling_margin': None,
            }
            history.append(row)
        else:
            row = history[cursor]
        cursor += 1
        check_stop()
        if row['status'] == 'failed':
            failed_batch_path = root / row['directory'] / 'batch.json'
            if not failed_batch_path.is_file():
                raise ValueError(f'failed parametric design {row["index"]} is missing batch.json on resume')
            failed_batch_doc = json.loads(failed_batch_path.read_text(encoding='utf-8'))
            exp_fail_wm = _extract_water_margins_from_batch_doc(
                failed_batch_doc, ids, stage='raw_coarse', require_present=True,
            )
            if row.get('water_subcooling_margin') != exp_fail_wm:
                raise ValueError(
                    f'failed parametric design {row["index"]} water_subcooling_margin differs from batch.json'
                )
            batch_control(row['index']).report_progress(100)
            return trailing_failures(cursor) >= max_consecutive_failures
        if row['status'] != 'completed':
            row.update(status='running', reason=None)
            row.pop('failure_kind', None)
        condition_states = []
        batch_started = perf_counter()
        publish()
        primary_error: BaseException | None = None
        try:
            check_stop()
            candidates = space.build_condition_configs(row['x_decision'])
            result = evaluate_batch(candidates, row['directory'], row['index'])
            if result['status'] != 'completed':
                if previous is not None and previous['status'] == 'completed':
                    raise ValueError('retained parametric design no longer has a completed batch')
                if _batch_has_fatal_failure(result):
                    raise RuntimeError(
                        f'fatal non-physical condition failure in {row["directory"]}: {result.get("reason")}'
                    )
                row.update(
                    status='failed',
                    reason=result.get('reason') or 'condition batch failed',
                    failure_kind=_batch_failure_kind(result),
                    objectives=None,
                    constraint_checks=None,
                    model_y=None,
                    feasible=None,
                    coarse_formal_eligible=None,
                    coarse_exploration_eligible=None,
                    point_verification_status=None,
                    condition_eligibility={
                        c['condition_id']: c.get('eligibility')
                        for c in result.get('conditions', ())
                    },
                    drag_sources=None,
                    water_subcooling_margin=_extract_water_margins_from_batch_doc(
                        result, ids, stage='raw_coarse', require_present=True,
                    ),
                )
                return trailing_failures(cursor) >= max_consecutive_failures

            summaries = result['summaries']
            objectives, checks = evaluate_parametric_observation(summaries, requirements)
            if previous is not None and previous['status'] == 'completed':
                if objectives != previous['objectives']:
                    raise ValueError('retained parametric design objectives differ from saved observation')
                if checks != previous['constraint_checks']:
                    raise ValueError('retained parametric constraint checks differ from saved observation')
            y = parametric_model_observation(objectives, requirements)
            if not np.all(np.isfinite(y)):
                raise ValueError('completed parametric condition batch returned nonfinite objectives')

            cond_elig = {cid: summaries[cid].get('eligibility') for cid in ids}
            coarse_formal, coarse_expl = _summarize_coarse_qualification(cond_elig, ids)
            design_cond_rows = list(result.get('conditions', ()))
            basis_check = check_study_drag_basis_consistency([*all_completed_condition_rows, *design_cond_rows])
            if not basis_check['consistent']:
                raise ValueError(
                    'parametric study mixed incompatible per-side drag sources: '
                    + '; '.join(basis_check['signatures'])
                )
            design_drag_summary = _summarize_design_drag_sources(design_cond_rows)
            all_completed_condition_rows.extend(design_cond_rows)

            row.pop('failure_kind', None)
            row.update(
                status='completed',
                reason=None,
                objectives=objectives,
                constraint_checks=checks,
                model_y=y,
                feasible=bool(objectives['feasible']),
                coarse_formal_eligible=coarse_formal,
                coarse_exploration_eligible=coarse_expl,
                point_verification_status='pending_fine_check',
                condition_eligibility=cond_elig,
                drag_sources=design_drag_summary,
                water_subcooling_margin=_extract_water_margins_from_batch_doc(
                    result, ids, stage='raw_coarse', require_present=True,
                ),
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
            record['status'] = 'failed'
            record['stop_reason'] = 'fatal_error'
            # Isolate invalidated fine-check state when a resumed/existing row fails fatally,
            # so the fatal-error diagnostic remains cleanly reopenable with empty recommendations.
            if record.get('fine_checks') or record.get('auto_fine_check_deferrals'):
                record['fine_checks'] = {}
                record['auto_fine_check_deferrals'] = {}
                record['recommendation_revision'] = 0
                for h_row in history:
                    if isinstance(h_row, dict):
                        for fc_key in (
                            'fine_check_directory',
                            'fine_objectives',
                            'rounded_x_decision',
                            'rounded_params',
                            'rounded_coarse_objectives',
                            'rounding_delta_U',
                            'rounding_delta_R',
                            'fine_low_re_heat_share_max',
                        ):
                            h_row.pop(fc_key, None)
                        if h_row.get('status') == 'completed':
                            h_row['point_verification_status'] = 'pending_fine_check'
            # Never leave a row that failed verification as 'completed' or 'failed' contributing to fronts/counts.
            row.pop('failure_kind', None)
            row.update(
                status='error',
                reason=f'{type(exc).__name__}: {exc}',
                objectives=None,
                constraint_checks=None,
                model_y=None,
                feasible=None,
                coarse_formal_eligible=None,
                coarse_exploration_eligible=None,
                point_verification_status=None,
                drag_sources=None,
            )
            raise
        finally:
            row['elapsed_s'] = float((previous or {}).get('elapsed_s', 0.0)) + perf_counter() - batch_started
            if previous is not None and previous['status'] == 'completed':
                row['elapsed_s'] = float(previous['elapsed_s'])
            batch_started = None
            try:
                publish(primary_error)
            finally:
                primary_error = None

    entered_fine_check = False
    fc_progress: dict[str, Any] = {
        'revision': int(record.get('recommendation_revision', 0)),
        'fine_check_config': deepcopy(fc_config),
    }

    def finalize_after_fine_check(primary_error: BaseException | None = None) -> None:
        try:
            with _acquire_study_lock(root):
                report_path = root / 'optimization.json'
                on_disk = json.loads(report_path.read_text(encoding='utf-8'))
                disk_rev = int(on_disk.get('recommendation_revision', 0))
                raw_disk_fc = on_disk.get('fine_check_config')
                disk_fc_cfg = (
                    normalize_fine_check_config(raw_disk_fc)
                    if isinstance(raw_disk_fc, Mapping)
                    else None
                )
                effective_fc_cfg = disk_fc_cfg if disk_fc_cfg is not None else fc_config
                own_rev = int(fc_progress['revision'])
                own_cfg = fc_progress['fine_check_config']
                concurrent_newer = (
                    disk_rev != own_rev
                    or (disk_fc_cfg is not None and own_cfg is not None and disk_fc_cfg != own_cfg)
                    or (disk_fc_cfg is not None and own_cfg is None)
                )
                if primary_error is not None and concurrent_newer:
                    # A concurrent writer already committed a newer revision or budget config.
                    # Never overwrite its committed state, budget target/max, or status with a late pause/cancel/error.
                    history[:] = on_disk['history']
                    record.clear()
                    record.update(on_disk)
                    record['history'] = history
                    return
                on_disk['elapsed_s'] = prior_elapsed + perf_counter() - started
                if primary_error is None:
                    on_disk['stage'] = 'finished'
                elif isinstance(primary_error, (CancelledError, PausedRun)):
                    on_disk['status'] = 'paused' if isinstance(primary_error, PausedRun) else 'cancelled'
                    on_disk['stage'] = 'fine_check'
                    on_disk['reason'] = str(primary_error)
                    apply_parametric_recommendations(on_disk, fine_check_config=effective_fc_cfg)
                else:
                    on_disk['status'] = 'failed'
                    on_disk['stop_reason'] = 'fatal_error'
                    on_disk['reason'] = f'{type(primary_error).__name__}: {primary_error}'
                    apply_parametric_recommendations(on_disk, fine_check_config=effective_fc_cfg)
                write_text(
                    report_path,
                    json.dumps(on_disk, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
                )
                history[:] = on_disk['history']
                record.clear()
                record.update(on_disk)
                record['history'] = history
        except Exception as save_error:
            if primary_error is None:
                raise
            primary_error.add_note(f'Could not save {root / "optimization.json"}: {save_error!r}')
            _log.exception('Could not finalize parametric optimization report after fine checks')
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
        record['stage'] = 'fine_check'
        publish()
        fc_progress['revision'] = int(record.get('recommendation_revision', 0))
        fc_progress['fine_check_config'] = deepcopy(fc_config)
        entered_fine_check = True
        try:
            updated = run_automatic_fine_checks(
                root,
                output_dir=None,
                fine_check=fc_config,
                expected_revision=int(record.get('recommendation_revision', 0)),
                control=control,
                workers=workers,
                pause_check=pause_check,
                _progress=fc_progress,
            )
        except StaleRecommendationError as exc:
            # Optimistic concurrency conflict is not a study failure: keep the valid completed study and
            # newer on-disk recommendation intact so callers can verify remaining designs cleanly.
            _log.warning('Built-in automatic fine checks stopped after concurrent recommendation update: %s', exc)
            return
        history[:] = updated['history']
        record.clear()
        record.update(updated)
        record['history'] = history

    def stop_on_consecutive_failures() -> dict[str, Any]:
        n_usable_now = len(observations()[2])
        if n_usable_now < 2 and mode == 'pareto_q_dp' and (n_iter > 0 and method != 'sobol' or n_usable_now == 0):
            record['ref_point'] = None
        record.update(
            status='completed' if n_usable_now > 0 else 'failed',
            stage='finished',
            stop_reason='consecutive_non_analytic_failures',
            reason=(
                f'Stopped after {trailing_failures()} consecutive non-analytic design failures '
                f'(limit K_fail_stop={max_consecutive_failures})'
            ),
        )
        maybe_run_auto_fine_checks()
        return record

    publish()
    primary_error: BaseException | None = None
    try:
        check_stop()
        record['stage'] = 'initial'
        for x in initial_designs:
            if evaluate_design(x, 0):
                return stop_on_consecutive_failures()

        initial_rows = [row for row in history[:n_init] if row['status'] == 'completed']
        X_init = np.asarray([row['x_decision'] for row in initial_rows], dtype=np.float64).reshape(-1, space.dim)
        if mode == 'pareto_q_dp':
            record['ref_point'] = parametric_reference_point(requirements, n_completed=len(initial_rows))

        if n_iter > 0 and method != 'sobol' and (len(X_init) < 2 or np.unique(X_init, axis=0).shape[0] < 2):
            record['ref_point'] = None
            record.update(
                status='failed',
                stage='finished',
                stop_reason='insufficient_usable_initial_designs',
                reason='BO requires at least two distinct usable initial designs',
            )
            return record

        publish()
        for iteration in range(1, n_iter + 1):
            check_stop()
            replaying = iteration <= len(record['proposals'])
            record.update(
                stage='evaluation' if replaying else 'proposal',
                iteration=iteration,
            )
            condition_states = []
            proposal_started = perf_counter()
            publish()
            if replaying:
                proposed = np.asarray(record['proposals'][iteration - 1]['x_decisions'], dtype=np.float64)
            elif resumed_exhausted_iteration == iteration:
                n_usable_now = len(observations()[2])
                record.update(
                    status='completed' if n_usable_now > 0 else 'failed',
                    stage='finished',
                    stop_reason='candidate_pool_exhausted',
                    reason='No analytically feasible, non-excluded candidates remained in the expanded discrete pool',
                )
                maybe_run_auto_fine_checks()
                return record
            elif method == 'sobol':
                eval_x, _ = evaluated_and_failed_x()
                try:
                    proposed, sobol_cursor, step_stats = _propose_sobol_step(
                        space,
                        seed=seed,
                        sobol_cursor=sobol_cursor,
                        q_batch=q_batch,
                        evaluated_X=eval_x,
                        observed_port_masks=observed_port_masks,
                        capacity_reference=cap_ref,
                    )
                except _CandidatePoolExhausted as exc:
                    record_iteration_prescreen({'iteration': iteration, **exc.stats})
                    n_usable_now = len(observations()[2])
                    record.update(
                        status='completed' if n_usable_now > 0 else 'failed',
                        stage='finished',
                        stop_reason='candidate_pool_exhausted',
                        reason=str(exc),
                    )
                    maybe_run_auto_fine_checks()
                    return record
                record_iteration_prescreen({'iteration': iteration, **step_stats})
                record['proposals'].append({
                    'iteration': iteration,
                    'x_decisions': proposed.tolist(),
                    'elapsed_s': perf_counter() - proposal_started,
                    'prescreen_elapsed_s': step_stats['prescreen_elapsed_s'],
                    'fit_elapsed_s': 0.0,
                    'acq_elapsed_s': 0.0,
                    'sobol_cursor': sobol_cursor,
                })
            else:
                X_obs, Y_obs, obs_rows = observations()
                eval_x, fail_x = evaluated_and_failed_x()
                prefix_rows = [row for row in history if row['status'] in ('completed', 'failed')]
                anchor_indices = set(record['coarse_pareto_indices'])
                anchors_x = (
                    np.asarray([r['x_decision'] for r in obs_rows if r['index'] in anchor_indices], dtype=np.float64)
                    .reshape(-1, space.dim)
                )
                try:
                    proposed, prop_stats = _propose_parametric_bo(
                        space,
                        X_obs,
                        Y_obs,
                        requirements,
                        record.get('ref_point'),
                        method=method,
                        q_batch=q_batch,
                        seed=seed + iteration,
                        evaluated_X=eval_x,
                        failed_X=fail_x,
                        anchors_X=anchors_x,
                        history_prefix=prefix_rows,
                        condition_ids=ids,
                        allow_low_re_corners=allow_low_re_corners,
                        max_low_re_heat_share=max_low_re_heat_share,
                        failure_exclusion_radius=excl_radius,
                        observed_port_masks=observed_port_masks,
                        capacity_reference=cap_ref,
                        on_stage=set_stage,
                    )
                except _CandidatePoolExhausted as exc:
                    record_iteration_prescreen({'iteration': iteration, **exc.stats})
                    n_usable_now = len(observations()[2])
                    record.update(
                        status='completed' if n_usable_now > 0 else 'failed',
                        stage='finished',
                        stop_reason='candidate_pool_exhausted',
                        reason=str(exc),
                    )
                    maybe_run_auto_fine_checks()
                    return record
                record_iteration_prescreen({
                    'iteration': iteration,
                    'pool_total': prop_stats['pool_total'],
                    'pool_feasible': prop_stats['pool_feasible'],
                    'excluded_dedupe': prop_stats['excluded_dedupe'],
                    'excluded_failure_radius': prop_stats['excluded_failure_radius'],
                    'excluded_analytic': prop_stats['excluded_analytic'],
                    'rejection_counts': prop_stats['rejection_counts'],
                    'replaced_feasible': prop_stats['replaced_feasible'],
                    'rounds_used': prop_stats['rounds_used'],
                    'rounds': prop_stats['rounds'],
                    'has_feasible_anchors': prop_stats['has_feasible_anchors'],
                    'exclusion_ratio': prop_stats['exclusion_ratio'],
                })
                record['proposals'].append({
                    'iteration': iteration,
                    'x_decisions': proposed.tolist(),
                    'elapsed_s': perf_counter() - proposal_started,
                    'prescreen_elapsed_s': prop_stats['prescreen_elapsed_s'],
                    'fit_elapsed_s': prop_stats['fit_elapsed_s'],
                    'acq_elapsed_s': prop_stats['acq_elapsed_s'],
                    'acq_values': prop_stats['acq_values'],
                    'failure_model_active': prop_stats['failure_model_active'],
                    'failure_fit_elapsed_s': prop_stats['failure_fit_elapsed_s'],
                    'failure_eval_elapsed_s': prop_stats['failure_eval_elapsed_s'],
                    'failure_train_usable': prop_stats['failure_train_usable'],
                    'failure_train_failed': prop_stats['failure_train_failed'],
                    'failure_margin_channels': prop_stats['failure_margin_channels'],
                    'failure_residual_active': prop_stats['failure_residual_active'],
                    'failure_guard_mode': prop_stats['failure_guard_mode'],
                    'failure_p_min': prop_stats['failure_p_min'],
                    'base_acq_values': prop_stats['base_acq_values'],
                    'selected_p_usable': prop_stats['selected_p_usable'],
                    'selected_log_p_usable': prop_stats['selected_log_p_usable'],
                    'pool_p_usable_summary': prop_stats['pool_p_usable_summary'],
                })

            if not replaying and port_vars_active:
                for x_vec in proposed:
                    chk = space.check_analytic_feasibility(x_vec)
                    if chk['port_fraction_state'] is not None and chk['port_mask_signature'] is not None:
                        observed_port_masks.append((chk['port_fraction_state'], chk['port_mask_signature']))

            if (
                proposed.shape != (q_batch, space.dim)
                or not np.all(np.isfinite(proposed))
                or np.any(proposed < space.lower)
                or np.any(proposed > space.upper)
            ):
                raise ValueError('proposed parametric decisions must be finite and inside box bounds')

            proposal_started = None
            record['stage'] = 'evaluation'
            publish()
            for x in proposed:
                if evaluate_design(x, iteration):
                    return stop_on_consecutive_failures()

        check_stop()
        usable_rows = observations()[2]
        if not usable_rows and mode == 'pareto_q_dp':
            record['ref_point'] = None
        record.update(
            status='completed' if usable_rows else 'failed',
            stage='finished',
            reason=None if usable_rows else 'No usable design observations',
        )
        maybe_run_auto_fine_checks()
        if usable_rows:
            control.report_progress(100)
    except (CancelledError, PausedRun) as exc:
        primary_error = exc
        status = 'paused' if isinstance(exc, PausedRun) else 'cancelled'
        record.update(status=status, reason=str(exc))
        raise
    except Exception as exc:
        primary_error = exc
        record.update(status='failed', stop_reason='fatal_error', reason=f'{type(exc).__name__}: {exc}')
        for row in history:
            if row['status'] == 'running':
                row.pop('failure_kind', None)
                row.update(status='error', reason=record['reason'])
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
