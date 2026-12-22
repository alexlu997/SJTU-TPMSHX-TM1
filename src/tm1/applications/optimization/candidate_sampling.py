from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc

from tm1.data_types.numeric_inputs import reject_boolean

from .fine_check_policy import (
    DEFAULT_FAILURE_EXCLUSION_RADIUS,
    DEFAULT_POOL_GLOBAL,
    DEFAULT_POOL_LOCAL,
    DEFAULT_POOL_MAX_GLOBAL,
)
from .parametric_space import (
    PORT_VARIABLES,
    PRESCREEN_REJECTION_STAGES,
    ParametricSpace,
)

DEFAULT_DEDUPE_TOL = 1e-6
DEFAULT_LOCAL_SIGMA = 0.05

def _empty_stage_rejection_counts() -> dict[str, int]:
    return {stage: 0 for stage in PRESCREEN_REJECTION_STAGES}


class _CandidatePoolExhausted(RuntimeError):

    def __init__(self, stats: dict[str, Any]):
        super().__init__('No analytically feasible, non-excluded candidates remained in the expanded discrete pool')
        self.stats = stats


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

