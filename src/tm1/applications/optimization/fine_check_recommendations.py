from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import numpy as np

from .fine_check_evidence import (
    _annotate_water_margin_stage,
    _load_batch_evidence,
    _reconstruct_space_and_policy,
)
from .fine_check_policy import (
    DEFAULT_CONSECUTIVE_FAILURE_STOP,
    DEFAULT_MAX_EXTRA_AFTER_FLIPS,
    MAX_AUTO_FINE_CHECKS,
    MAX_EXTRA_AFTER_FLIPS,
    MAX_K_FINE,
    PARAMETRIC_OPTIMIZATION_FORMAT,
    POINT_VERIFICATION_STATUSES,
    RECOMMENDATION_LABELS_ZH,
    VERIFIED_PARETO_SCOPE,
    FineCheckEvidenceError,
    _CHECKED_POINT_STATUSES,
    _ELIMINATED_POINT_STATUSES,
    normalize_fine_check_config,
)
from .parametric_space import (
    ParametricSpace,
    resolve_preparation_extrap_allow,
)
from .pareto_metrics import (
    DEFAULT_K_FINE,
    _objective_matrix,
    _pareto_mask_max,
)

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
