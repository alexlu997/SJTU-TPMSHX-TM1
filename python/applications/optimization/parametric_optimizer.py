"""Parametric 3D Bayesian optimization engine, failure rules, coarse persistence, and fine checks.

This module implements ``optimization_parametric_v1`` independently from the
continuous-field D1 path in ``multi_condition_optimizer.py``. Proposals use a
pre-filtered discrete candidate pool (analytic feasibility, deduplication, and
normalized L-infinity failure exclusion) followed by BoTorch
``optimize_acqf_discrete``. Automatic and on-demand fine-grid verification and
formal-first recommendations live in ``parametric_fine_check.py``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from importlib import import_module
import json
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
)
from .parametric_fine_check import (
    DEFAULT_CONSECUTIVE_FAILURE_STOP,
    DEFAULT_FAILURE_EXCLUSION_RADIUS,
    PARAMETRIC_OPTIMIZATION_FORMAT,
    RECOMMENDATION_LABELS_ZH,
    VERIFIED_PARETO_SCOPE,
    StaleRecommendationError,
    _acquire_study_lock,
    _batch_has_fatal_failure,
    _extract_space_kwargs,
    _outside_saved_search,
    _saved_conditions,
    _validate_saved_parametric_policy,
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

_FAILURE_KINDS = ('choked_flow', 'water_state', 'not_converged', 'applicability', 'preparation', 'other')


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

    def try_accept(vec: np.ndarray) -> tuple[bool, str]:
        u = (vec - lower) / (upper - lower)
        if accepted_unit:
            ref = np.asarray(accepted_unit, dtype=np.float64)
            if float(np.min(np.max(np.abs(ref - u), axis=1))) <= dedupe_tol:
                return False, 'dedupe'
        check = space.check_analytic_feasibility(
            vec,
            observed_port_masks=observed_masks if port_vars_active else None,
        )
        if not check['feasible']:
            return False, 'analytic'
        accepted.append(vec.copy())
        accepted_unit.append(u.copy())
        if port_vars_active and check['port_fraction_state'] is not None and check['port_mask_signature'] is not None:
            observed_masks.append((check['port_fraction_state'], check['port_mask_signature']))
        return True, 'accepted'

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
            ok, reason = try_accept(vec)
            if ok:
                seed_accepted += 1
            elif reason == 'dedupe':
                seed_excluded_dedupe += 1
            else:
                seed_excluded_analytic += 1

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
            mask = space.screen_candidates(
                sub_phys,
                capacity_reference=cap_ref,
                observed_port_masks=observed_masks if port_vars_active else None,
            )
            for offset in range(stop - start):
                idx = start + offset
                sobol_tested += 1
                sobol_cursor = idx + 1
                if not mask[offset]:
                    sobol_excluded_analytic += 1
                    continue
                ok, reason = try_accept(sub_phys[offset])
                if ok:
                    sobol_accepted += 1
                    accepted_sobol_indices.append(idx)
                    if len(accepted) >= n_init:
                        break
                elif reason == 'dedupe':
                    sobol_excluded_dedupe += 1
                else:
                    sobol_excluded_analytic += 1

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
    replaced_feasible = 0
    rounds_log: list[dict[str, int]] = []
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

        # 3. Full analytic pre-screen.
        if np.any(keep):
            alive_idx = np.flatnonzero(keep)
            phys_alive = lower + pool_unit[alive_idx] * (upper - lower)
            analytic_ok = space.screen_candidates(
                phys_alive,
                capacity_reference=cap_ref,
                observed_port_masks=masks_arg,
            )
            excluded_analytic = int(np.count_nonzero(~analytic_ok))
            keep[alive_idx[~analytic_ok]] = False
        else:
            excluded_analytic = 0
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
        'replaced_feasible': replaced_feasible,
        'rounds_used': rounds_used,
        'rounds': rounds_log,
        'has_feasible_anchors': bool(anc_unit.shape[0] > 0),
        'exclusion_ratio': float(total_excluded_analytic / total_generated) if total_generated > 0 else 0.0,
    }
    if surviving_unit.shape[0] < q_batch:
        raise _CandidatePoolExhausted(stats)
    return surviving_unit, surviving_phys, stats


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
    failure_exclusion_radius: float = DEFAULT_FAILURE_EXCLUSION_RADIUS,
    dedupe_tol: float = DEFAULT_DEDUPE_TOL,
    pool_global: int = DEFAULT_POOL_GLOBAL,
    pool_local: int = DEFAULT_POOL_LOCAL,
    pool_max_global: int = DEFAULT_POOL_MAX_GLOBAL,
    observed_port_masks: Sequence[tuple[Any, Any]] | None = None,
    capacity_reference: Mapping[str, Any] | None = None,
    on_stage=None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Propose ``q_batch`` parametric designs via pre-filtered discrete pool + optimize_acqf_discrete.

    Independent from ``multi_condition_optimizer._propose_bo``. Supports explicit
    two-objective ``[U, -R]`` projection with derived M2 / explicit M1 / outlet
    constraints for ``qlognehvi`` and single-objective ``-core_mass_kg`` or
    ``-envelope_volume_m3`` with explicit performance constraints for ``qlognei``.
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

    t_prescreen0 = perf_counter()
    pool_unit, pool_phys, pool_stats = build_filtered_candidate_pool(
        space,
        seed=seed,
        evaluated_X=evaluated_X,
        failed_X=failed_X,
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

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if on_stage is not None:
            on_stage('model_fit')
        t_fit0 = perf_counter()
        model = SingleTaskGP(train_X, train_Y, outcome_transform=Standardize(m=Y_arr.shape[1]))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        fit_elapsed_s = perf_counter() - t_fit0

        if on_stage is not None:
            on_stage('proposal')
        t_acq0 = perf_counter()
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
            acquisition = qLogNoisyExpectedHypervolumeImprovement(
                model=model,
                ref_point=[float(ref_point[0]), float(ref_point[1])],
                X_baseline=train_X,
                sampler=sampler,
                objective=IdentityMCMultiOutputObjective(outcomes=[0, 1]),
                constraints=constraints,
                prune_baseline=True,
            )
        else:
            acquisition = qLogNoisyExpectedImprovement(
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
        selected_unit, acq_vals = optimize_acqf_discrete(
            acquisition,
            q=q_batch,
            choices=choices_tensor,
            max_batch_size=4096,
            unique=True,
        )
        acq_elapsed_s = perf_counter() - t_acq0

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

    acq_list = [float(v) for v in acq_vals.detach().cpu().reshape(-1).tolist()]
    stats = {
        **pool_stats,
        'acq_values': acq_list,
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
    cursor = sobol_cursor

    chunk = max(64, 16 * q_batch)
    while len(picked) < q_batch and tested < max_trials:
        draw = min(chunk, max_trials - tested)
        sub_unit = _sobol_block_unit(space.dim, seed, draw, skip=cursor)
        sub_phys = np.clip(lower + sub_unit * (upper - lower), lower, upper)
        mask = space.screen_candidates(
            sub_phys,
            capacity_reference=cap_ref,
            observed_port_masks=masks_local if port_vars_active else None,
        )
        for offset in range(draw):
            cursor += 1
            tested += 1
            if not mask[offset]:
                excluded_analytic += 1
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


def _fixed_parametric_input(path: Path) -> dict[str, Any]:
    frozen = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(frozen, dict):
        raise ValueError('saved parametric input must be a JSON object')
    _validate_saved_parametric_policy(frozen, str(path.name))
    return frozen


def _check_saved_parametric_search(
    record: Mapping[str, Any],
    frozen: Mapping[str, Any],
    initial_designs: np.ndarray,
    initial_sobol_cursor: int,
    space: ParametricSpace,
    requirements: Mapping[str, Any],
    source_root: Path,
) -> None:
    _validate_saved_parametric_policy(record, 'optimization.json')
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
    if record.get('fine_checks'):
        audit_fine_check_evidence(source_root, record, frozen=frozen, strict=True, allow_incomplete_study=True)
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
    replay_cap = space.build_capacity_reference() if frozen['method'] == 'sobol' and proposals else None
    for iteration, proposal in enumerate(proposals, 1):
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
        values = np.asarray(proposal['x_decisions'], dtype=np.float64)
        if (
            proposal.get('iteration') != iteration
            or values.shape != (q_batch, space.dim)
            or not np.all(np.isfinite(values))
            or np.any(values < lower)
            or np.any(values > upper)
        ):
            raise ValueError('saved parametric proposal identity or bounds differ')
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

    expected_ref = parametric_reference_point(
        requirements,
        n_completed=sum(1 for row in history if row['status'] == 'completed'),
    )
    if record.get('ref_point') is not None and record.get('ref_point') != expected_ref:
        raise ValueError('saved parametric reference point differs from requirements')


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
    frozen: dict[str, Any] = {
        'format': PARAMETRIC_OPTIMIZATION_FORMAT,
        'method': method,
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
            saved, frozen, initial_designs, initial_sobol_cursor, space, requirements, source_root,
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
        'usable_fraction': None,
        'per_side_accuracy_statement': deepcopy(PER_SIDE_ACCURACY_STATEMENT),
    }
    if resume_from is not None:
        # Reconstruct from canonical template rather than copying untrusted top-level keys from saved report.
        history = deepcopy(saved['history'])
        record['history'] = history
        record['proposals'] = deepcopy(saved['proposals'])
        record['ref_point'] = deepcopy(saved.get('ref_point'))
        saved_prescreen = saved.get('analytic_prescreen')
        if isinstance(saved_prescreen, Mapping) and isinstance(saved_prescreen.get('iterations'), list):
            record['analytic_prescreen']['iterations'] = deepcopy(saved_prescreen['iterations'])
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

    def refresh_prescreen_totals() -> None:
        init_p = record['analytic_prescreen']['initial']
        tested = int(init_p['seed_tested'] + init_p['sobol_tested'])
        excl = int(init_p['seed_excluded_analytic'] + init_p['sobol_excluded_analytic'])
        for it_p in record['analytic_prescreen']['iterations']:
            tested += int(it_p['pool_total'])
            excl += int(it_p['excluded_analytic'])
        record['analytic_prescreen']['total_tested'] = tested
        record['analytic_prescreen']['total_excluded_analytic'] = excl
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
            if record.get('fine_checks'):
                record['fine_checks'] = {}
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
                    record['analytic_prescreen']['iterations'].append({'iteration': iteration, **exc.stats})
                    n_usable_now = len(observations()[2])
                    record.update(
                        status='completed' if n_usable_now > 0 else 'failed',
                        stage='finished',
                        stop_reason='candidate_pool_exhausted',
                        reason=str(exc),
                    )
                    maybe_run_auto_fine_checks()
                    return record
                record['analytic_prescreen']['iterations'].append({'iteration': iteration, **step_stats})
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
                        failure_exclusion_radius=excl_radius,
                        observed_port_masks=observed_port_masks,
                        capacity_reference=cap_ref,
                        on_stage=set_stage,
                    )
                except _CandidatePoolExhausted as exc:
                    record['analytic_prescreen']['iterations'].append({'iteration': iteration, **exc.stats})
                    n_usable_now = len(observations()[2])
                    record.update(
                        status='completed' if n_usable_now > 0 else 'failed',
                        stage='finished',
                        stop_reason='candidate_pool_exhausted',
                        reason=str(exc),
                    )
                    maybe_run_auto_fine_checks()
                    return record
                record['analytic_prescreen']['iterations'].append({
                    'iteration': iteration,
                    'pool_total': prop_stats['pool_total'],
                    'pool_feasible': prop_stats['pool_feasible'],
                    'excluded_dedupe': prop_stats['excluded_dedupe'],
                    'excluded_failure_radius': prop_stats['excluded_failure_radius'],
                    'excluded_analytic': prop_stats['excluded_analytic'],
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
