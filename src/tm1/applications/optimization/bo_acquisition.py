from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from time import perf_counter
from typing import Any

import numpy as np

from tm1.postprocess.research_admission import DEFAULT_MAX_LOW_RE_HEAT_SHARE

from .bo_failure_model import (
    DEFAULT_ACQ_MAX_BATCH_SIZE,
    DEFAULT_FAILURE_P_MIN,
    _eval_base_acq_batched,
    _evaluate_pool_failure_log_prob,
    _fit_failure_models_from_prefix,
    _fit_usability_gp,
)
from .candidate_sampling import (
    DEFAULT_DEDUPE_TOL,
    _CandidatePoolExhausted,
    _empty_stage_rejection_counts,
    _normalize_x,
    _sobol_block_unit,
    build_filtered_candidate_pool,
)
from .fine_check_policy import (
    DEFAULT_FAILURE_EXCLUSION_RADIUS,
    DEFAULT_POOL_GLOBAL,
    DEFAULT_POOL_LOCAL,
    DEFAULT_POOL_MAX_GLOBAL,
)
from .parametric_objectives import parametric_model_schema
from .parametric_space import PORT_VARIABLES, PRESCREEN_REJECTION_STAGES, ParametricSpace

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

