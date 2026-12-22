from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from tm1.data_types.portable_data import mutable_data
from tm1.file_io.metrics_io import load_metrics
from tm1.model_configs.model_parameters import load_model_parameters
from tm1.postprocess.verification_policy import (
    BO_FINE_METRIC_NATIVE_SPECS,
    FINE_DP_METRIC_TOL,
    bo_expected_metric_specs,
    check_fine_grid_flips,
    compare_coarse_fine_metrics,
    summarize_stage_conditions,
    validate_fine_dp_metric_tol,
    validate_fine_metric_tol,
    validate_parametric_research_policy,
)

from .fine_check_policy import (
    FINE_CHECK_WATER_PROP_BIAS_FLOOR_K,
    FINE_CHECK_WATER_SUBCOOLING_TIER_K,
    FineCheckEvidenceError,
    _extract_space_kwargs,
    _recompute_condition_eligibility,
    _saved_conditions,
    _validate_saved_parametric_policy,
)
from .multi_condition import (
    ConditionInput,
    validate_condition_water_subcooling_margin,
    validate_water_margin_side_entry,
)
from .parametric_objectives import (
    evaluate_parametric_observation,
    validate_parametric_requirements,
)
from .parametric_space import (
    LAYER1_PRESCREEN_VERSION,
    ParametricSpace,
    build_parametric_space,
    check_study_drag_basis_consistency,
    resolve_preparation_extrap_allow,
)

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

