from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from importlib import import_module
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from tm1.postprocess.research_admission import DEFAULT_MAX_LOW_RE_HEAT_SHARE
from tm1.postprocess.verification_policy import (
    validate_parametric_research_policy,
)

from .candidate_sampling import _normalize_x
from .fine_check_policy import (
    FINE_CHECK_WATER_SUBCOOLING_TIER_K,
    PARAMETRIC_OPTIMIZATION_FORMAT,
)
from .fine_check_recommendations import audit_fine_check_evidence
from .parametric_space import (
    PRESCREEN_REJECTION_STAGES,
    ParametricSpace,
    check_study_drag_basis_consistency,
)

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

