from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, replace
import json, shutil, signal
from math import fsum, isfinite
from pathlib import Path
from uuid import uuid4

import numpy as np

from tm1.data_types.compute_config import ComputeConfig, reject_retired_research_options
from tm1.data_types.field_result import FieldResult
from tm1.data_types.metric_spec import full_metric_version
from tm1.data_types.performance_result import PerformanceResult
from tm1.file_io.file_snapshot import copy_saved_file, copy_snapshot, register_runtime_snapshot, retain_runtime
from tm1.file_io.text_file import write_text
from tm1.model_configs.model_parameters import load_preparation_df_parameters
from tm1.physical_models.range_policy import assess_range
from tm1.postprocess.claims import EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED, claim_fields
from tm1.postprocess.research_admission import (
    DEFAULT_MAX_LOW_RE_HEAT_SHARE as DEFAULT_MAX_LOW_RE_HEAT_SHARE,
    evaluate_research_acceptance as _optimization_acceptance,
    low_re_corner_settings as low_re_corner_settings,
    research_admission_settings as research_admission_settings,
)
from tm1.postprocess.verification_policy import (
    MAX_APPROVED_LOW_RE_HEAT_SHARE, detect_transfer_and_extrapolation_flags, drag_source_entry,
)
from tm1.preprocess.api import (
    prepare_fixed_mass_flow_case, resolve_fixed_mass_flow_config as resolve_fixed_mass_flow_config,
)
from tm1.preprocess.inlet_flow import total_inlet_mass_capacity
from tm1.run_control.cancellation import CancelledError
from tm1.run_control.logutil import get_logger
from tm1.run_control.module_ports import RunControl
from tm1.run_control.paused_run import PausedRun

_log = get_logger(__name__)
ConditionResult = tuple[str, FieldResult, PerformanceResult]
ConditionInput = tuple[str, ComputeConfig, float, float]
_METRICS = ('Q_B', 'dP_A', 'dP_B')
WATER_TSAT_SCAN_UPPER_K = 647.2
WATER_TSAT_FINE_STEP_K = 0.01

def _is_finite_real(val) -> bool: return not isinstance(val, bool) and isinstance(val, (int, float)) and isfinite(float(val))
def _exc_text(exc, *, include_type: bool = False) -> str: return '\n'.join((f'{type(exc).__name__}: {exc}' if include_type else str(exc), *getattr(exc, '__notes__', ())))
def _is_boiling_boundary_error(exc) -> bool:
    msg, reason = str(exc), getattr(getattr(exc, 'failure', None), 'reason', None)
    return (reason == 6 and 'only stable single-phase liquid water is supported' in msg) or (reason == 7 and 'Saturation pressure' in msg)
def _write_json(path: Path, data) -> None: write_text(path, json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
def _require(cond: bool, msg: str, err_cls=ValueError) -> None:
    if not cond: raise err_cls(msg)

def _ascending_grid_with_endpoint(start: float, end: float, step: float) -> np.ndarray:
    _require(isfinite(start) and isfinite(end) and isfinite(step) and step > 0.0 and end > start, f'Invalid sweep range [{start}, {end}] step={step}')
    core = np.arange(start, end, step, dtype=np.float64)
    if core.size == 0 or (end - float(core[-1])) > 1e-12: return np.append(core, float(end))
    core[-1] = float(end)
    return core

def _native_water_tsat_bounds(T_verified_liq: float, P_Pa: float, *, step_fine: float = WATER_TSAT_FINE_STEP_K, t_max_scan: float = WATER_TSAT_SCAN_UPPER_K) -> tuple[float, float]:
    from tm1.cpp_interface import _native_properties
    t_liq, p_val = float(T_verified_liq), float(P_Pa)
    _require(isfinite(t_liq) and isfinite(p_val) and p_val > 0.0, f'Invalid water state inputs T={T_verified_liq!r}, P={P_Pa!r}')
    try: _native_properties.paired_state('water_pt', np.array([t_liq], dtype=np.float64), np.array([p_val], dtype=np.float64))
    except _native_properties.StateError as exc: raise ValueError(f'Initial liquid state failed at T={t_liq} K, P={p_val} Pa: {exc}') from exc
    lo, hi = t_liq, float(t_max_scan)
    for stage, step, label, fmt, zero_msg in ((1, 1.0, 'Stage-1 coarse', '.3f', f'Verified liquid start failed in stage 1 at T={t_liq}, P={p_val}'), (2, float(step_fine), 'Stage-2 fine', '.4f', None)):
        grid = _ascending_grid_with_endpoint(lo, hi, step)
        try:
            _native_properties.paired_state('water_pt', grid, np.full_like(grid, p_val))
            raise ValueError(f'{label} scan exhausted up to {grid[-1]:{fmt}} K without phase exit at P={p_val} Pa')
        except _native_properties.StateError as exc:
            if not _is_boiling_boundary_error(exc): raise ValueError(f'Non-boiling water_pt error in stage {stage} at P={p_val} Pa: {exc}') from exc
            idx = int(exc.failure.index)
            if idx == 0: raise ValueError(zero_msg or f'Stage-2 liquid lower end failed at T={lo}, P={p_val}') from exc
            lo, hi = float(grid[idx - 1]), float(grid[idx])
    _require(hi > lo, f'Degenerate zero-width bracket at P={p_val} Pa')
    return lo, hi

def exact_field_subcooling_margin_K(T_field: np.ndarray, P_field: np.ndarray, *, step_fine: float = WATER_TSAT_FINE_STEP_K, t_max_scan: float = WATER_TSAT_SCAN_UPPER_K) -> dict:
    tb_f, pb_f = np.asarray(T_field, dtype=np.float64).ravel(), np.asarray(P_field, dtype=np.float64).ravel()
    _require(tb_f.size > 0 and tb_f.size == pb_f.size, f'Water temperature/pressure fields must be nonempty with equal size, got {tb_f.size}/{pb_f.size}')
    _require(bool(np.all(np.isfinite(tb_f)) and np.all(np.isfinite(pb_f))), 'Water temperature and pressure fields must be finite')
    idx_tmax, idx_pmin = int(np.argmax(tb_f)), int(np.argmin(pb_f))
    tmax, p_at_tmax, p_min, t_at_pmin = float(tb_f[idx_tmax]), float(pb_f[idx_tmax]), float(pb_f[idx_pmin]), float(tb_f[idx_pmin])
    tsat_lo, tsat_hi = _native_water_tsat_bounds(tmax, p_at_tmax, step_fine=step_fine, t_max_scan=t_max_scan)
    m_lo, m_hi, best_cell, n_eval = tsat_lo - tmax, tsat_hi - tmax, idx_tmax, 1
    tsat_pmin_lo, _ = _native_water_tsat_bounds(t_at_pmin, p_min, step_fine=step_fine, t_max_scan=t_max_scan)
    for j in np.flatnonzero(tb_f >= (tsat_pmin_lo - m_hi)).tolist():
        if j == idx_tmax: continue
        tj, pj = float(tb_f[j]), float(pb_f[j])
        ts_lo, ts_hi = _native_water_tsat_bounds(tj, pj, step_fine=step_fine, t_max_scan=t_max_scan)
        n_eval += 1
        c_lo, c_hi = ts_lo - tj, ts_hi - tj
        if c_lo < m_lo or (c_lo == m_lo and c_hi < m_hi): m_lo, m_hi, best_cell = c_lo, c_hi, j
    return {'margin_min_lo_K': float(m_lo), 'margin_min_hi_K': float(m_hi), 'margin_mid_K': 0.5 * float(m_lo + m_hi),
            'bracket_width_K': float(m_hi - m_lo), 'tmax_K': tmax, 'p_at_tmax_Pa': p_at_tmax, 'p_min_Pa': p_min,
            't_at_pmin_K': t_at_pmin, 'best_cell_flat_idx': best_cell, 'tmax_cell_flat_idx': idx_tmax, 'candidate_cells_checked': int(n_eval)}

def extract_water_subcooling_margins(field, *, step_fine: float = WATER_TSAT_FINE_STEP_K) -> dict[str, dict | None]:
    out: dict[str, dict | None] = {'A': None, 'B': None}
    rs, fmap = getattr(field, 'run_status', None), getattr(field, 'fields', None)
    if not isinstance(rs, Mapping) or rs.get('execution') != 'completed' or rs.get('converged') is not True or not isinstance(fmap, Mapping):
        return out
    meta = m if isinstance(m := getattr(field, 'metadata', None), Mapping) else {}
    params = p if isinstance(p := meta.get('parameters'), Mapping) else {}
    rset = r if isinstance(r := params.get('run_settings'), Mapping) else {}
    exec_sides = es if isinstance(es := (meta.get('execution_record') or {}).get('sides') if isinstance(meta.get('execution_record'), Mapping) else None, Mapping) else {}
    unavail = lambda pf, err: {'margin_min_lo_K': None, 'margin_min_hi_K': None, 'bracket_width_K': None, 'tmax_K': None,
                               'p_at_tmax_Pa': None, 'p_min_Pa': None, 'pressure_field': pf, 'status': 'diagnostic_unavailable', 'diagnostic_error': err}
    for side in ('A', 'B'):
        if (params.get(f'fluid_type_{side}') or (rset.get(f'fluid_{side}') or {}).get('type') or (exec_sides.get(side) or {}).get('fluid')) != 'water':
            continue
        t_key, p_key = f'T{side.lower()}', f'P_report_{side}'
        t_arr, p_arr = fmap.get(t_key), fmap.get(p_key)
        p_field = p_key if p_arr is not None else None
        if p_arr is None and side == 'B' and t_arr is not None and (params.get('solve_b') is False or (params.get('solve_b') is None and params.get('fluid_B_cfg') is None)):
            p_in_b = params.get('P_inB') or (params.get('fluid_B_cfg') or {}).get('P_in_Pa') or (rset.get('fluid_B') or {}).get('P_in_Pa')
            if p_in_b is not None and not isinstance(p_in_b, bool) and isfinite(float(p_in_b)):
                p_arr, p_field = np.full_like(np.asarray(t_arr, dtype=np.float64), float(p_in_b), dtype=np.float64), 'fluid_B.P_in_Pa'
        if t_arr is None or p_arr is None or p_field is None:
            out[side] = unavail(p_field, f'missing {t_key} or pressure field for side {side}')
            continue
        try: res = exact_field_subcooling_margin_K(t_arr, p_arr, step_fine=step_fine)
        except ValueError as exc: out[side] = unavail(p_field, str(exc))
        else: out[side] = {**{k: float(res[k]) for k in ('margin_min_lo_K', 'margin_min_hi_K', 'bracket_width_K', 'tmax_K', 'p_at_tmax_Pa', 'p_min_Pa')}, 'pressure_field': p_field, 'status': 'available', 'diagnostic_error': None}
    return out

def validate_water_margin_side_entry(entry, label: str) -> None:
    if entry is None: return
    _require(isinstance(entry, Mapping), f'{label}: water_subcooling_margin side entry must be a mapping or None')
    status = entry.get('status')
    if status == 'available':
        _require('margin_min_lo_K' in entry, f'{label}: available water_subcooling_margin is missing margin_min_lo_K')
        lo_v, hi_v = entry.get('margin_min_lo_K'), entry.get('margin_min_hi_K')
        _require(_is_finite_real(lo_v), f'{label}: water_subcooling_margin.margin_min_lo_K must be finite')
        if hi_v is not None:
            _require(_is_finite_real(hi_v), f'{label}: water_subcooling_margin.margin_min_hi_K must be finite')
            _require(float(hi_v) >= float(lo_v) - 1e-12, f'{label}: water_subcooling_margin.margin_min_hi_K < margin_min_lo_K')
        _require(entry.get('diagnostic_error') is None, f'{label}: available water_subcooling_margin must have diagnostic_error=None')
    elif status == 'diagnostic_unavailable':
        for k in ('margin_min_lo_K', 'margin_min_hi_K'):
            _require(entry.get(k) is None, f'{label}: diagnostic_unavailable water_subcooling_margin must have {k}=None')
        _require(isinstance(err := entry.get('diagnostic_error'), str) and bool(err.strip()), f'{label}: diagnostic_unavailable water_subcooling_margin requires a non-empty diagnostic_error')
    else:
        raise ValueError(f'{label}: unsupported water_subcooling_margin status {status!r}')

def validate_condition_water_subcooling_margin(cond_row, label: str, *, require_present: bool = False, forbid_present: bool = False) -> Mapping | None:
    _require(not (require_present and forbid_present), 'cannot both require and forbid water_subcooling_margin')
    _require(isinstance(cond_row, Mapping), f'{label}: condition entry must be a mapping')
    if forbid_present:
        _require('water_subcooling_margin' not in cond_row, f'{label}: pre-4d archive must not carry water_subcooling_margin')
        return None
    if 'water_subcooling_margin' not in cond_row:
        _require(not require_present, f'{label}: missing required water_subcooling_margin')
        return None
    raw_wm = cond_row['water_subcooling_margin']
    _require(isinstance(raw_wm, Mapping) and set(raw_wm.keys()) == {'A', 'B'}, f'{label}: water_subcooling_margin must be a mapping with keys A and B')
    for side in ('A', 'B'): validate_water_margin_side_entry(raw_wm[side], f'{label}[{side}]')
    return raw_wm

def validate_inlet_temperatures(condition_id, temperature_a, temperature_b, *, error_text='condition {}: the A inlet must be hotter than the B inlet and both temperatures must be finite'):
    _require(isfinite(temperature_a) and isfinite(temperature_b) and temperature_a > temperature_b, error_text.format(condition_id))

def _failed_condition(row, error, *, populate_evidence=True):
    from tm1.run_control.diagnostics import ChokedFlowError, WaterStateError
    stage = row.get('stage')
    fatal = isinstance(error, OSError) or not isinstance(error, (ValueError, ArithmeticError, RuntimeError)) or stage not in ('prepare', 'solve', 'validate_result', 'postprocess', 'qualification', 'comparison')
    reasons = (row.get('qualification') or {}).get('optimization', {}).get('reasons', ())
    kind = ('other' if fatal else 'choked_flow' if isinstance(error, ChokedFlowError) else 'water_state' if isinstance(error, WaterStateError)
            else 'preparation' if stage == 'prepare' else 'not_converged' if ('convergence' in reasons or isinstance(error, _Unconverged))
            else 'applicability' if 'applicability' in reasons else 'other')
    row.update(status='failed', failure_kind=kind, reason=_exc_text(error, include_type=True))
    if populate_evidence: _ensure_failed_evidence(row)
    return fatal

def _json_safe(value):
    from tm1.data_types.portable_data import mutable_data
    def _clean(item):
        if isinstance(item, dict): return {str(k): _clean(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)): return [_clean(v) for v in item]
        return None if (isinstance(item, float) and not isfinite(item)) else item
    return _clean(mutable_data(value))

def _base_smooth_df_metadata(df_mode, existing=None):
    merged = _json_safe(existing) if isinstance(existing, Mapping) else {}
    if df_mode != 'cfd_smooth': return merged
    dfp = load_preparation_df_parameters()
    base = {'mode': 'cfd_smooth', 'campaign': str(dfp['cfd_campaign']), 'scope': str(dfp['cfd_scope'])}
    merged.setdefault('mode', 'cfd_smooth')
    for s in ('A', 'B'): merged[s] = {**base, **(merged[s] if isinstance(merged.get(s), Mapping) else {})}
    return merged

def _resolve_df_mode(params, *, raw_df_meta=None, fallback=None):
    rset = params.get('run_settings') if isinstance(params, Mapping) else None
    return ((raw_df_meta.get('mode') if isinstance(raw_df_meta, Mapping) else None) or (params.get('df_mode') if isinstance(params, Mapping) else None)
            or (rset.get('df_mode') if isinstance(rset, Mapping) else None) or fallback)

def _collect_drag_sources(df_app, df_meta, df_mode):
    return {s: _json_safe(e) for s in ('A', 'B') if (e := drag_source_entry(s, df_app.get(s), df_meta.get(s), df_mode))}

def _build_scope(df_mode, *, model_scope=None, extrapolated=None, ranges=None, exp_val=EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED):
    return {'model_scope': model_scope, 'experimental_validation': exp_val, 'extrapolated': extrapolated,
            'ranges': [] if ranges is None else ranges, 'df_mode': str(df_mode) if df_mode is not None else None}

def _prepared_range_evidence(case_metadata, df_app):
    ranges, any_extrap = [], False
    raw_inputs = case_metadata.get('applicability_inputs') if isinstance(case_metadata, Mapping) else None
    if isinstance(raw_inputs, Sequence) and not isinstance(raw_inputs, (str, bytes)):
        for s in raw_inputs:
            if not isinstance(s, Mapping): continue
            assessed = assess_range(s)
            status, cap = str(assessed['status']), s.get('captured') is True
            extrap = status in ('within_margin', 'outside_limit')
            any_extrap |= extrap
            allowed, omin, omax = assessed.get('allowed_bounds'), s.get('minimum'), s.get('maximum')
            ranges.append(_json_safe({
                'group': 'inlet', 'side': str(s.get('side', '')), 'quantity': str(s.get('quantity', '')),
                'source': list(s.get('source') or ()), 'unit': s.get('unit'), 'status': status,
                'bounds_status': 'recorded' if cap else 'unavailable',
                'observed_min': float(omin[0]) if cap and isinstance(omin, Sequence) and omin else None,
                'observed_max': float(omax[0]) if cap and isinstance(omax, Sequence) and omax else None,
                'allowed_min': float(allowed[0]) if cap and allowed is not None else None,
                'allowed_max': float(allowed[1]) if cap and allowed is not None else None, 'extrapolated': extrap,
            }))
    if isinstance(df_app, Mapping) and any(isinstance(df_app.get(s), Mapping) and df_app[s].get('extrapolated') is True for s in ('A', 'B')):
        any_extrap = True
    return ranges, (True if any_extrap else None)

def _prepared_df_evidence(case, config):
    params = getattr(case, 'parameters', None)
    if not isinstance(params, Mapping): return {}
    df_app = _json_safe(params['df_application']) if isinstance(params.get('df_application'), Mapping) else {}
    df_mode, case_meta = _resolve_df_mode(params, fallback=getattr(config, 'df_mode', None)), getattr(case, 'metadata', None)
    df_meta = _base_smooth_df_metadata(df_mode, case_meta.get('df_metadata') if isinstance(case_meta, Mapping) else None)
    ranges, extrap = _prepared_range_evidence(case_meta, df_app)
    evidence = {'df_mode': str(df_mode) if df_mode is not None else None, 'df_application': df_app, 'df_metadata': df_meta,
                'drag_sources': _collect_drag_sources(df_app, df_meta, df_mode), 'scope': _build_scope(df_mode, extrapolated=extrap, ranges=ranges)}
    if _is_finite_real(u_a := params.get('u_A')) and _is_finite_real(u_b := params.get('u_B')):
        evidence['resolved_inlet_u_mps'] = {'A': float(u_a), 'B': float(u_b)}
    return evidence

def _ensure_failed_evidence(row):
    df_app = _json_safe(row['df_application']) if isinstance(row.get('df_application'), Mapping) else {}
    df_meta = _json_safe(row['df_metadata']) if isinstance(row.get('df_metadata'), Mapping) else {}
    df_mode, stage = row.get('df_mode'), row.get('stage') or 'batch'
    drag_sources = _json_safe(row['drag_sources']) if isinstance(row.get('drag_sources'), Mapping) else {}
    if row.get('eligibility') is None:
        tf, ts, ef = [], [], []
        if df_app or df_meta or df_mode:
            det = _json_safe(detect_transfer_and_extrapolation_flags({'parameters': {'df_application': df_app, 'df_mode': df_mode}, 'df_metadata': df_meta}, {}, {}, {}))
            tf, ts, ef = list(det.get('transfer_flags') or ()), list(det.get('transfer_sources') or ()), list(det.get('extrapolation_flags') or ())
            if not drag_sources and det.get('drag_sources'): drag_sources = det['drag_sources']
        row['eligibility'] = {
            'design_eligible': False, 'strict_optimization_passed': False, 'research_admitted': False,
            'formal_eligible': False, 'exploration_eligible': False, 'exceptions_used': [],
            'transfer_flags': tf, 'transfer_sources': ts, 'extrapolation_flags': ef,
            'unapproved_rejects': list(dict.fromkeys([f'{stage}_failed', *(f'unapproved_transfer:{f}' for f in tf), *(f'unapproved_extrapolation:{f}' for f in ef)])),
            'low_re_heat_share': {'A': None, 'B': None}, 'drag_sources': drag_sources,
        }
    elif isinstance(row['eligibility'], dict):
        row['eligibility'].update(formal_eligible=False, exploration_eligible=False)
        if not row['eligibility'].get('drag_sources') and drag_sources: row['eligibility']['drag_sources'] = drag_sources
        if not row['eligibility'].get('unapproved_rejects'): row['eligibility']['unapproved_rejects'] = [f'{stage}_failed']
    qual = q if isinstance(q := row.get('qualification'), Mapping) else {}
    has_extrap = bool(row['eligibility'].get('extrapolation_flags'))
    if row.get('scope') is None:
        row['scope'] = _build_scope(df_mode, model_scope=_json_safe(qual.get('model_scope')) if 'model_scope' in qual else None, extrapolated=True if has_extrap else None)
    elif isinstance(row['scope'], dict):
        if row['scope'].get('model_scope') is None and 'model_scope' in qual: row['scope']['model_scope'] = _json_safe(qual.get('model_scope'))
        if row['scope'].get('extrapolated') is None and has_extrap: row['scope']['extrapolated'] = True

def _field_evidence_before_release(
    field, qualification, acceptance, *, fallback_df_application=None, fallback_df_mode=None,
    low_re_eligibility_cap=MAX_APPROVED_LOW_RE_HEAT_SHARE, include_low_re_margin=False, collect_water_subcooling_margin=False,
):
    meta = m if isinstance(m := getattr(field, 'metadata', None), Mapping) else {}
    params = p if isinstance(p := meta.get('parameters'), Mapping) else {}
    df_app = _json_safe(params['df_application']) if isinstance(params.get('df_application'), Mapping) else (_json_safe(fallback_df_application) if isinstance(fallback_df_application, Mapping) else {})
    df_mode = _resolve_df_mode(params, raw_df_meta=meta.get('df_metadata'), fallback=fallback_df_mode)
    df_meta = _base_smooth_df_metadata(df_mode, meta.get('df_metadata'))
    qmap, amap = (qualification if isinstance(qualification, Mapping) else {}), (acceptance if isinstance(acceptance, Mapping) else None)
    claims = (_json_safe(claim_fields('bo_condition', qmap, applicability_evidence=meta.get('applicability_evidence'), study_acceptance=amap))
              if qmap.get('definition') == 'result_qualification_v1'
              else {'ranges': [], 'extrapolated': None, 'experimental_validation': EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED})
    elig = _json_safe(detect_transfer_and_extrapolation_flags(
        {**meta, **({'df_metadata': df_meta} if df_meta else {})}, qmap, claims, amap or {},
        max_low_re_heat_share_cap=low_re_eligibility_cap, allow_low_re_within_margin=include_low_re_margin,
    ))
    if not elig.get('drag_sources'): elig['drag_sources'] = _collect_drag_sources(df_app, df_meta, df_mode)
    evidence = {
        'df_mode': str(df_mode) if df_mode is not None else None, 'df_application': df_app, 'df_metadata': df_meta,
        'drag_sources': elig['drag_sources'], 'claims': claims, 'eligibility': elig,
        'scope': _build_scope(df_mode, model_scope=_json_safe(qmap.get('model_scope')) if 'model_scope' in qmap else None,
                              exp_val=claims.get('experimental_validation', EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED),
                              extrapolated=claims.get('extrapolated'), ranges=claims.get('ranges', [])),
    }
    if collect_water_subcooling_margin:
        qconv, qreq = qmap.get('convergence'), (qmap['design'].get('requirements') if isinstance(qmap.get('design'), Mapping) else None)
        unconv = (isinstance(qconv, Mapping) and qconv.get('passed') is False) or (isinstance(qreq, Mapping) and qreq.get('convergence') is False)
        evidence['water_subcooling_margin'] = {'A': None, 'B': None} if unconv else _json_safe(extract_water_subcooling_margins(field))
    return evidence

class _Unconverged(ValueError): pass

def _reject_retired_result_inputs(field, prefix=None):
    meta = field.metadata
    if isinstance(params := meta.get('parameters'), Mapping):
        try: reject_retired_research_options(params)
        except ValueError as exc:
            detail = str(exc).replace('Remove these research options', 'Recompute with the current model')
            raise ValueError(f'{prefix}: {detail}' if prefix else detail) from None
    exec_rec = meta.get('execution_record')
    for settings in (meta.get('effective_settings'), exec_rec.get('effective_settings') if isinstance(exec_rec, Mapping) else None):
        if isinstance(settings, Mapping) and isinstance(flow := settings.get('flow'), Mapping):
            if retired := sorted(k for k in flow if k in ('roughness_mode', 'roughness_height_m')):
                detail = f'Air roughness overrides are retired: {retired}. Recompute with the current model.'
                raise ValueError(f'{prefix}: {detail}' if prefix else detail)

def _full_result_metadata(field):
    _reject_retired_result_inputs(field)
    meta, dim = field.metadata, field.metadata.get('dimension')
    _require(dim in (2, 3) and field.grid['dimension'] == dim and meta.get('quantity_basis') == {2: 'per_unit_depth', 3: 'total'}[dim]
             and meta.get('mode', 'full') == 'full' and meta.get('thermal_mode') in ('model_h', 'true_h', 'conservative_energy'),
             'batch comparison requires full 2D/3D enthalpy results with native units')
    p = meta['parameters']
    _require(meta['df_metadata']['mode'] == (p['df_mode'] if dim == 3 else p['run_settings']['df_mode']), 'result D-F mode disagrees with prepared parameters')
    return meta

def _check_baseline_case(reference, case, flow_a, flow_b):
    meta = _full_result_metadata(reference)
    _require(meta['dimension'] == case.grid['dimension'], 'baseline and candidate dimensions differ')
    _require(meta['design_mode'] == 'uniform', 'baseline must retain the original uniform design')
    params = meta['parameters']
    if case.grid['dimension'] == 2:
        from tm1.data_types.portable_data import mutable_data
        prev, curr = (mutable_data(v['run_settings']) for v in (params, case.parameters))
        for s in (prev, curr):
            if s['flags'].get('wall_refine_3d') is False: del s['flags']['wall_refine_3d']
            for side in ('A', 'B'): s['fluid_' + side].pop('u_mps')
        _require(prev == curr and params['_environment'] == case.parameters['_environment'], 'baseline and candidate fixed 2D inputs differ')
        fixed_keys = ()
    else:
        fixed_keys = ('L', 'H', 'Lz', 'tpms_type', 'k_s', 'delta_levelset', 'fluid_type_A', 'fluid_type_B', 'T_inA', 'T_inB',
                      'P_inA', 'P_inB', 'fluid_A_cfg', 'fluid_B_cfg', 'df_mode', 'sco2_nu', 'variable_rho_cp', 'envelope_mode', '_environment')
    for k in fixed_keys: _require(params[k] == case.parameters[k], f'baseline and candidate differ in fixed input {k}')
    for k in ('max_iter_simple', 'max_outer_ltne', 'outer_tol_K', 'convergence_mode', 'mom_tol', 'mass_local_tol', 'mass_global_tol',
              'T_s_init', 'simple_velocity_relaxation', 'enthalpy_algorithm', 'enthalpy_temperature_tol_K', 'model_h_max_iterations',
              'model_h_temperature_tol_K', 'model_h_q_relative_tol', 'ltne_enthalpy_outer', 'ltne_enthalpy_nsweep', 'ltne_enthalpy_omega',
              'ltne_enthalpy_tol', 'ltne_enthalpy_coupled_energy_tol', 'ltne_enthalpy_equation_energy_tol', 'require_enthalpy_update_on_temperature'):
        d = False if k == 'require_enthalpy_update_on_temperature' else None
        _require(params.get(k, d) == case.parameters.get(k, d), f'baseline and candidate solver setting {k} differs')
    _require(reference.model_refs == case.model_refs, 'baseline and candidate model resources differ')
    for axis in 'xyz'[:case.grid['dimension']]:
        _require(bool(np.array_equal(reference.grid['d' + axis], case.grid['d' + axis])), 'baseline and candidate evaluation grids differ')
    for name, pkey in (('L_field_m', 'L_cell_m'), ('t_field_m', 't_wall_m')):
        _require(bool(np.all(meta['design_fields'][name] == case.parameters[pkey])), f'baseline {name} differs from original uniform geometry')
    for side, target in (('A', flow_a), ('B', flow_b)):
        _require(bool(np.isclose(params['u_' + side] * total_inlet_mass_capacity(meta['design_fields'], params, reference.grid, side), target, rtol=1e-12, atol=0.)), f'baseline and candidate prescribed mass flow {side} differs')

def _validate_condition_field(field, case, config):
    _require(field.case_id == case.case_id, 'returned result does not belong to the prepared case')
    meta, dim = _full_result_metadata(field), case.grid['dimension']
    exp_th = 'true_h' if {'co2', 'sco2'}.intersection((config.fluid_A.type, config.fluid_B.type)) else 'model_h'
    if exp_th == 'true_h' and config.solver.enthalpy_algorithm != 'legacy_h_fou': exp_th = 'conservative_energy'
    _require(meta['thermal_mode'] == exp_th, 'returned thermal mode disagrees with the configured fluids')
    res_mode = meta['parameters']['df_mode'] if dim == 3 else meta['parameters']['run_settings']['df_mode']
    _require(field.model_refs == case.model_refs and meta['dimension'] == dim and res_mode == config.df_mode and meta['design_mode'] == case.metadata['design_mode'], 'returned result changes prepared model or design mode')
    for name, vals in case.design_fields.items():
        _require(bool(np.array_equal(meta['design_fields'][name], vals)), f'returned result changes prepared design field {name}')

def _condition_output_paths(directory):
    run = directory / 'run'
    return {k: f'{directory.name}/run/{n}' for k, n in (('run_file', 'run.json'), ('checkpoint_file', 'checkpoint.h5'),
            ('result_file', 'failed-result.h5'), ('result_file', 'results.h5'), ('metrics_file', 'metrics.json')) if (run / n).is_file()}

def _solve_condition(case, config, directory, control, update, checkpoint_file=None, pause_check=None, *, mid_solve_checkpoint=True):
    from tm1.applications.execution.recovery import compute_prepared_run, resume_run
    from tm1.postprocess.api import evaluate
    def evaluate_field(field):
        update(stage='validate_result'); _validate_condition_field(field, case, config); control.check_cancelled()
        update(stage='postprocess'); perf = evaluate(field); update(stage='save_result')
        return perf
    update(stage='open_run')
    started = False
    def prepared(pct):
        nonlocal started
        if not started and pct == 20: started = True; update(stage='solve')
    primary_error = None
    try:
        kw = dict(checkpoint_interval_s=60., control=control, pause_check=pause_check, evaluate=evaluate_field, progress_cb=prepared)
        if checkpoint_file is None: _, field, perf = compute_prepared_run(case, directory / 'run', **kw, **({} if mid_solve_checkpoint else {'mid_solve_checkpoint': False}))
        else: _, field, perf = resume_run(checkpoint_file, directory / 'run', **kw)
    except BaseException as error:
        primary_error = error
        raise
    finally:
        try: update(**_condition_output_paths(directory))
        except Exception as save_error:
            if primary_error is None: raise
            primary_error.add_note(f'Could not record native output paths: {save_error}')
            _log.exception('Could not record native condition outputs')
        primary_error = None
    return field, perf

_batch_cancel = _batch_events = _batch_pause = None

@contextmanager
def _terminal_interrupt_held():
    if not hasattr(signal, 'pthread_sigmask'): yield; return
    prev = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
    try: yield
    finally: signal.pthread_sigmask(signal.SIG_SETMASK, prev)

def _init_condition_worker(cancel, events, pause):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    global _batch_cancel, _batch_events, _batch_pause
    _batch_cancel, _batch_events, _batch_pause = cancel, events, pause

def _run_native_condition(index, case_file, directory, library, threads, checkpoint_file=None, mid_solve_checkpoint=True):
    import os
    from tm1.data_types.portable_data import mutable_data
    from tm1.file_io.case_io import load_case
    directory, changes = Path(directory), dict(worker_pid=os.getpid(), cpu_threads=threads)
    update = lambda **vals: (changes.update(vals), _batch_events.put((index, 'update', vals)))
    cb = lambda name: (lambda *args: _batch_events.put((index, name, args)))
    tables = directory.parent / 'workers' / str(os.getpid()) / 'tables'
    tables.mkdir(parents=True, exist_ok=True)
    control = RunControl(backend='cpp', native_library=library, native_table_directory=str(tables), cpu_threads=threads,
                         cancel_check=_batch_cancel.is_set, progress=cb('progress'), iteration=cb('iteration'),
                         outer_iteration=cb('outer_iteration'), residual=cb('residual'))
    try:
        control.check_cancelled(); register_runtime_snapshot(library); case = load_case(case_file)
        config = ComputeConfig.from_dict(mutable_data(case.config_snapshot), prepared_grid=True)
        _solve_condition(case, config, directory, control, update, checkpoint_file, _batch_pause.is_set, **({} if mid_solve_checkpoint else {'mid_solve_checkpoint': False}))
        changes.update(status='computed', reason=None)
    except PausedRun as err: changes.update(status='paused', reason=str(err), pause_notes=getattr(err, '__notes__', []))
    except CancelledError as err: changes.update(status='cancelled', reason=_exc_text(err))
    except Exception as err:
        if _failed_condition(changes, err, populate_evidence=False): raise
    return changes

def condition_worker_count(workers: int | None, count: int, control: RunControl) -> int:
    budget = control.native_cpu_threads()
    if workers is None: workers = min(4, max(1, budget // 2))
    _require(type(workers) is int and workers >= 1, 'workers must be a positive integer or None')
    return min(workers, count, budget)

def evaluate_condition_batch(
    conditions: Sequence[ConditionInput], *, output_dir: str | Path, baseline: Sequence[ConditionResult] | None = None,
    control: RunControl = RunControl(), workers: int | None = None, allow_nu_re_extrapolation: bool = False,
    allow_low_re_corners: bool = False, max_low_re_heat_share: float = DEFAULT_MAX_LOW_RE_HEAT_SHARE,
    allow_df_speed_admission: bool = False, allow_calibration_transfer: bool = False,
) -> dict:
    return _evaluate_condition_batch(conditions, output_dir=output_dir, baseline=baseline, control=control, collect_fields=True, workers=workers,
                                     allow_nu_re_extrapolation=allow_nu_re_extrapolation, allow_low_re_corners=allow_low_re_corners,
                                     max_low_re_heat_share=max_low_re_heat_share, allow_df_speed_admission=allow_df_speed_admission,
                                     allow_calibration_transfer=allow_calibration_transfer)

def saved_condition_config(row: dict, *, prepared_grid: bool = False) -> ComputeConfig:
    data = deepcopy(row['config'])
    for side in 'AB': data['fluid_' + side]['mass_flow_kg_s'] = row[f'mass_flow_{side}_kg_s']
    return ComputeConfig.from_dict(data, prepared_grid=prepared_grid)

def resume_condition_batch(batch_file, *, output_dir, control=RunControl(backend='cpp'), workers=None):
    from tm1.file_io.metrics_io import load_metrics
    from tm1.file_io.result_io import load_result
    path, dest = Path(batch_file).resolve(strict=True), Path(output_dir).resolve()
    _require(not any(p.exists() and p.samefile(path.parent) for p in (dest, *dest.parents)), 'the recovery directory must be outside the saved batch')
    record = json.loads(path.read_text(encoding='utf-8'))
    _require(record.get('format') == 'condition_batch_v1' and record.get('backend') == 'cpp', 'batch recovery requires a saved native condition batch')
    inputs = json.loads((path.parent / 'batch-input.json').read_text(encoding='utf-8'))
    conditions = [(r['condition_id'], saved_condition_config(r, prepared_grid=True), r['mass_flow_A_kg_s'], r['mass_flow_B_kg_s']) for r in inputs]
    _require([r[0] for r in conditions] == [r['condition_id'] for r in record['conditions']], 'saved batch input and condition membership differ')
    baseline = None if record.get('baseline_files') is None else [(r['condition_id'], load_result(path.parent / r['result_file']), load_metrics(path.parent / r['metrics_file'])) for r in record['baseline_files']]
    return _evaluate_condition_batch(
        conditions, output_dir=output_dir, baseline=baseline, control=control, collect_fields=True, workers=workers, resume_from=(path.parent, record),
        allow_nu_re_extrapolation=record.get('allow_nu_re_extrapolation', False), allow_low_re_corners=record.get('allow_low_re_corners', False),
        max_low_re_heat_share=record.get('max_low_re_heat_share', DEFAULT_MAX_LOW_RE_HEAT_SHARE),
        allow_df_speed_admission=record.get('allow_df_speed_admission', False), allow_calibration_transfer=record.get('allow_calibration_transfer', False),
    )

def evaluate_compact_condition_batch(
    conditions: Sequence[ConditionInput], *, output_dir: str | Path, baseline: dict[str, dict] | None = None,
    control: RunControl = RunControl(), workers: int | None = None, on_update=None, pause_check=None,
    allow_nu_re_extrapolation: bool = False, resume_saved: bool = False, allow_low_re_corners: bool = False,
    max_low_re_heat_share: float = DEFAULT_MAX_LOW_RE_HEAT_SHARE, allow_df_speed_admission: bool = False,
    allow_calibration_transfer: bool = False, mid_solve_checkpoint: bool = True,
    low_re_eligibility_cap: float = MAX_APPROVED_LOW_RE_HEAT_SHARE, include_low_re_margin: bool = False, collect_water_subcooling_margin: bool = False,
) -> dict:
    root = Path(output_dir).resolve()
    recovery = dict(resume_from=(root, json.loads((root / 'batch.json').read_text(encoding='utf-8'))), keep_failed=True) if (resume_saved and (root / 'batch.json').exists()) else {}
    return _evaluate_condition_batch(
        conditions, output_dir=root, baseline=baseline, control=control, workers=workers, on_update=on_update, pause_check=pause_check,
        allow_nu_re_extrapolation=allow_nu_re_extrapolation, allow_low_re_corners=allow_low_re_corners, max_low_re_heat_share=max_low_re_heat_share,
        allow_df_speed_admission=allow_df_speed_admission, allow_calibration_transfer=allow_calibration_transfer, mid_solve_checkpoint=mid_solve_checkpoint,
        low_re_eligibility_cap=low_re_eligibility_cap, include_low_re_margin=include_low_re_margin,
        collect_water_subcooling_margin=collect_water_subcooling_margin, **recovery,
    )

def _check_saved_condition(case, config, flow_a, flow_b, case_id, *, saved_config=None):
    from tm1.data_types.portable_data import mutable_data
    _require(case.case_id == case_id, 'saved condition and prepared-case identity differ')
    resolved = mutable_data(case.config_snapshot)
    retired = resolved['flags'].pop('wall_refine_3d', False)
    _require(type(retired) is bool and retired is (False if saved_config is None else saved_config['flags'].get('wall_refine_3d', False)), 'saved condition grid setting differs from its prepared input')
    requested = config.to_dict()
    for side, target in (('A', flow_a), ('B', flow_b)):
        requested['fluid_' + side].update(u_mps=resolved['fluid_' + side]['u_mps'], mass_flow_kg_s=None)
        _require(bool(np.isclose(case.parameters['u_' + side] * total_inlet_mass_capacity(case.design_fields, case.parameters, case.grid, side), target, rtol=1e-12, atol=0.)), f'saved condition mass flow {side} differs')
    _require(requested == resolved, 'saved condition configuration differs from its prepared input')

def _evaluate_condition_batch(
    conditions, *, output_dir, baseline=None, control=RunControl(), collect_fields=False, workers=None, resume_from=None,
    on_update=None, pause_check=None, keep_failed=False, allow_nu_re_extrapolation=False, allow_low_re_corners=False,
    max_low_re_heat_share=DEFAULT_MAX_LOW_RE_HEAT_SHARE, allow_df_speed_admission=False, allow_calibration_transfer=False,
    mid_solve_checkpoint=True, low_re_eligibility_cap=MAX_APPROVED_LOW_RE_HEAT_SHARE, include_low_re_margin=False, collect_water_subcooling_margin=False,
):
    for name, val in (('mid_solve_checkpoint', mid_solve_checkpoint), ('include_low_re_margin', include_low_re_margin),
                      ('collect_water_subcooling_margin', collect_water_subcooling_margin), ('allow_nu_re_extrapolation', allow_nu_re_extrapolation)):
        _require(type(val) is bool, f'{name} must be a boolean')
    _require(_is_finite_real(low_re_eligibility_cap) and 0.0 <= float(low_re_eligibility_cap) <= 1.0, 'low_re_eligibility_cap must be a fraction from 0 to 1')
    low_re_eligibility_cap = float(low_re_eligibility_cap)

    from tm1.file_io.case_io import load_case, save_case
    from tm1.file_io.metrics_io import load_metrics, save_metrics
    from tm1.file_io.result_io import load_result, save_result
    from tm1.run_control.module_ports import resolve_control

    control = resolve_control(control)
    corner_policy = research_admission_settings(allow_low_re_corners, max_low_re_heat_share, allow_df_speed_admission=allow_df_speed_admission, allow_calibration_transfer=allow_calibration_transfer)
    metric_policy = dict(allow_nu_re_extrapolation=allow_nu_re_extrapolation, corner_limit=max_low_re_heat_share if allow_low_re_corners else None,
                         allow_df_speed_admission=allow_df_speed_admission, allow_calibration_transfer=allow_calibration_transfer)
    inputs = tuple(conditions)
    ids = tuple(r[0] for r in inputs)
    _require(bool(ids) and all(isinstance(x, str) and x for x in ids) and len(set(ids)) == len(ids), 'conditions require unique, nonempty condition IDs')
    worker_count = condition_worker_count(workers, len(inputs), control)
    for cid, cfg, fa, fb in inputs:
        _require(isinstance(cfg, ComputeConfig), f'condition {cid}: config must be ComputeConfig', TypeError)
        validate_inlet_temperatures(cid, cfg.fluid_A.T_in_K, cfg.fluid_B.T_in_K)
        _require(all(isfinite(v) and v > 0 for v in (fa, fb)), f'condition {cid}: mass flows must be finite and positive')
    fkeys = ('geometry', 'zones', 'bc_A', 'bc_B', 'flags', 'solver', 'df_mode', 'sco2_nu', 'envelope_mode', 'extrap')
    first = asdict(inputs[0][1])
    for cid, cfg, _, _ in inputs[1:]:
        curr = asdict(cfg)
        _require(not any(curr[k] != first[k] for k in fkeys) and not any(curr['fluid_' + s]['type'] != first['fluid_' + s]['type'] for s in 'AB'), f'condition {cid}: design and evaluation settings must be fixed')

    reference, references, reference_metrics = {}, {}, {}
    if baseline is not None:
        if collect_fields:
            reference, references = _condition_metrics(baseline, ids, 'baseline', qualify=False), {n: f for n, f, _ in baseline}
            identities = {n: dict(case_id=f.case_id, result_id=f.result_id) for n, f, _ in baseline}
        else:
            _require(set(baseline) == set(ids), 'baseline: condition membership mismatch')
            reference = {n: r['performance'] for n, r in baseline.items()}
            identities = {n: dict(case_id=r['case_id'], result_id=r['result_id']) for n, r in baseline.items()}
        reference_metrics = {n: dict(**identities[n], metrics_id=p.result_id, metrics={k: asdict(p.metrics[k]) for k in _METRICS}) for n, p in reference.items()}

    if resume_from is not None:
        source_root, source_record = Path(resume_from[0]).resolve(), resume_from[1]
        _require(not any(source_record.get(k, d) != v for k, v, d in (
            ('allow_nu_re_extrapolation', allow_nu_re_extrapolation, False), ('allow_low_re_corners', allow_low_re_corners, False),
            ('max_low_re_heat_share', max_low_re_heat_share, DEFAULT_MAX_LOW_RE_HEAT_SHARE),
            ('allow_df_speed_admission', allow_df_speed_admission, False), ('allow_calibration_transfer', allow_calibration_transfer, False),
        )), 'saved batch Nu Re acceptance differs from the requested policy')
        source_inputs = json.loads((source_root / 'batch-input.json').read_text(encoding='utf-8'))
        _require(source_record.get('format') == 'condition_batch_v1' and source_record.get('backend') == 'cpp'
                 and tuple(r['condition_id'] for r in source_record['conditions']) == ids
                 and tuple(r['condition_id'] for r in source_inputs) == ids, 'saved batch input and condition membership differ')
        for (_, cfg, a, b), saved in zip(inputs, source_inputs):
            req, arch = cfg.to_dict(), saved_condition_config(saved, prepared_grid=True).to_dict()
            for s in (req, arch):
                for side in 'AB': s['fluid_' + side].update(u_mps=None, mass_flow_kg_s=None)
            _require(req == arch and a == saved['mass_flow_A_kg_s'] and b == saved['mass_flow_B_kg_s'], 'saved batch inputs differ from the requested conditions')
        for row in source_record['conditions']:
            for k in ('directory', 'case_file', 'result_file', 'metrics_file', 'checkpoint_file'):
                if row.get(k) is not None: (source_root / row[k]).resolve().relative_to(source_root)
            if collect_water_subcooling_margin and (row.get('status') in ('completed', 'failed') or 'water_subcooling_margin' in row):
                validate_condition_water_subcooling_margin(row, f'saved batch condition {row["condition_id"]!r}', require_present=row.get('status') in ('completed', 'failed'))

    root = Path(output_dir).resolve()
    retained = resume_from is not None and source_root == root
    root.mkdir(parents=True, exist_ok=retained)
    batch_id = str(uuid4())
    history = [dict(condition_id=cid, directory=f'condition_{i:03d}', case_id=f'{batch_id}:{cid}', status='not_run',
                    stage=None, reason=None, case_file=None, result_file=None, metrics_file=None, qualification=None,
                    recovery_mode='new', baseline=reference_metrics.get(cid), mass_flow_A_kg_s=fa, mass_flow_B_kg_s=fb)
               for i, (cid, _, fa, fb) in enumerate(inputs, 1)]
    if resume_from is not None:
        for row, prev in zip(history, source_record['conditions']):
            if retained: row.update(prev)
            else: row['case_id'] = prev['case_id']
    worker_threads = max(1, control.native_cpu_threads() // worker_count)
    record = dict(format='condition_batch_v1', batch_id=batch_id, backend=control.backend, status='running', reason=None,
                  conditions=history, objectives=None, workers=worker_count, native_cpu_budget=control.native_cpu_threads(),
                  allow_nu_re_extrapolation=allow_nu_re_extrapolation, **corner_policy,
                  resumed_from=str(resume_from[0]) if resume_from is not None else None)
    results, summaries, design = [], {}, {}

    def check_stop():
        control.check_cancelled()
        if pause_check is not None and pause_check(): raise PausedRun(root / 'batch.json')

    def notify():
        if on_update is not None: on_update([{k: r[k] for k in ('condition_id', 'status', 'stage', 'reason')} for r in history])

    def publish(primary_error=None):
        if collect_water_subcooling_margin:
            for item in history:
                if item.get('status') == 'failed' and 'water_subcooling_margin' not in item: item['water_subcooling_margin'] = {'A': None, 'B': None}
        try: _write_json(root / 'batch.json', record)
        except Exception as err:
            if primary_error is None: raise
            primary_error.add_note(f'Could not save {root / "batch.json"}: {err!r}')
            _log.exception('Could not save condition batch checkpoint')
            raise primary_error
        try: notify()
        except Exception as err:
            if primary_error is None: raise
            primary_error.add_note(f'Condition update failed: {err}')
            raise primary_error

    def check_baseline(cid, case, fa, fb, row):
        if baseline is None: return
        row['stage'] = 'comparison'; notify()
        if collect_fields: bf = references[cid]
        else:
            row['stage'] = 'read_baseline'
            bf = load_result(baseline[cid]['result_file'])
            _require(bf.result_id == reference[cid].source_result_id, 'baseline performance source does not match the saved field result')
            row['stage'] = 'comparison'
        _condition_metrics([(cid, bf, reference[cid])], (cid,), 'baseline', **metric_policy)
        _check_baseline_case(bf, case, fa, fb)

    def prepare_condition(condition, row, directory):
        cid, config, fa, fb = condition
        check_stop()
        if retained and directory.exists():
            suffix = 1
            while directory.with_name(f'{directory.name}_resume_{suffix:03d}').exists(): suffix += 1
            directory = directory.with_name(f'{directory.name}_resume_{suffix:03d}')
            row['directory'] = directory.name
        directory.mkdir()
        _write_json(directory / 'input.json', config.to_dict())
        row['stage'] = 'prepare'; notify(); check_stop()
        case = None
        if resume_from is not None:
            row['stage'] = 'read_case'
            saved_input = next(x for x in source_inputs if x['condition_id'] == cid)
            prev = next(x for x in source_record['conditions'] if x['condition_id'] == cid)
            row.pop('resume_checkpoint', None)
            ckpt = source_root / (prev.get('checkpoint_file') or f"{prev['directory']}/run/checkpoint.h5")
            if ckpt.is_file():
                from tm1.applications.execution.recovery import read_run_checkpoint
                _, case, _ = read_run_checkpoint(ckpt)
                row['resume_checkpoint'], row['recovery_mode'] = str(ckpt), 'checkpoint'
            elif prev['case_file'] is not None:
                case, row['recovery_mode'] = load_case(source_root / prev['case_file']), 'prepared_restart'
            if case is not None: _check_saved_condition(case, config, fa, fb, row['case_id'], saved_config=saved_input['config'])
            elif saved_input['config']['flags'].get('wall_refine_3d') is True:
                row['stage'] = 'prepare'
                raise ValueError('wall_refine_3d is retired; this condition needs a saved grid or archived source version')
        if case is None:
            row['stage'] = 'prepare'
            case = prepare_fixed_mass_flow_case(config, mass_flow_A_kg_s=fa, mass_flow_B_kg_s=fb, case_id=row['case_id'])
        row['stage'] = 'save_case'; row.update(_prepared_df_evidence(case, config)); notify()
        save_case(case, directory / 'case.yaml'); row['case_file'] = f"{row['directory']}/case.yaml"; publish()
        check_baseline(cid, case, fa, fb, row); check_stop()
        return case, directory

    def finish_condition(cid, case, row, field, perf):
        res = (cid, field, perf)
        if collect_fields: results.append(res)
        row['stage'] = 'qualification'; notify(); row['qualification'] = _json_safe(perf.qualification)
        accs, quals = {}, {}
        try: design.update(_condition_metrics([res], (cid,), 'candidate', acceptances=accs, qualifications=quals, include_low_re_margin=include_low_re_margin, **metric_policy))
        finally:
            if cid in quals: row['qualification'] = _json_safe(quals[cid])
            if cid in accs: row['acceptance'] = _json_safe(accs[cid])
            row.update(_field_evidence_before_release(
                field, row['qualification'], row.get('acceptance'), fallback_df_application=row.get('df_application'),
                fallback_df_mode=row.get('df_mode'), low_re_eligibility_cap=low_re_eligibility_cap,
                include_low_re_margin=include_low_re_margin, collect_water_subcooling_margin=collect_water_subcooling_margin,
            ))
        if not collect_fields:
            summaries[cid] = dict(case_id=case.case_id, result_id=field.result_id, result_file=root / row['result_file'],
                                  performance=perf, config_snapshot=case.config_snapshot,
                                  **{k: row[k] for k in ('acceptance', 'qualification', 'claims', 'eligibility', 'scope', 'df_application', 'df_metadata', 'drag_sources')},
                                  **({'water_subcooling_margin': row.get('water_subcooling_margin')} if collect_water_subcooling_margin else {}))
        row.update(status='completed', reason=None)

    def run_parallel():
        from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
        from concurrent.futures.process import BrokenProcessPool
        from multiprocessing import get_context
        from queue import Empty
        context = get_context('spawn')
        with _terminal_interrupt_held(): started = context.Manager()
        with started as manager:
            cancel, events, pause = manager.Event(), manager.Queue(), manager.Event()
            pool = ProcessPoolExecutor(max_workers=worker_count, mp_context=context, initializer=_init_condition_worker, initargs=(cancel, events, pause))
            pending, next_i, progress, error = {}, 0, [0] * len(inputs), None
            def abort(caught):
                nonlocal error
                error = caught; cancel.set()
            try:
                while pending or (next_i < len(inputs) and error is None):
                    if error is None or isinstance(error, PausedRun):
                        try:
                            control.check_cancelled()
                            if error is None and pause_check is not None and pause_check(): error = PausedRun(root / 'batch.json'); pause.set()
                        except BaseException as caught: abort(caught)
                    while error is None and len(pending) < worker_count and next_i < len(inputs):
                        idx, next_i = next_i, next_i + 1
                        row = history[idx]
                        if row['status'] in ('completed', 'failed'): progress[idx] = 100; continue
                        row.update(status='running', stage='input'); publish()
                        try:
                            case, _ = prepare_condition(inputs[idx], row, root / row['directory']); del case; check_stop()
                            with _terminal_interrupt_held():
                                args = (idx, str(root / row['case_file']), str(root / row['directory']), control.native_library, worker_threads, row.get('resume_checkpoint'))
                                future = pool.submit(_run_native_condition, *(args if mid_solve_checkpoint else (*args, False)))
                            pending[future] = idx
                            with pool._shutdown_lock: pool._executor_manager_thread_wakeup.wakeup()
                        except PausedRun as caught: row.update(status='paused', reason=str(caught)); error = caught; pause.set()
                        except CancelledError as caught: row.update(status='cancelled', reason=str(caught)); abort(caught)
                        except Exception as caught:
                            fatal, progress[idx] = _failed_condition(row, caught), 100
                            if fatal or isinstance(caught, BrokenProcessPool): abort(caught)
                        publish()
                    if not pending: continue
                    done, _ = wait(pending, timeout=.1, return_when=FIRST_COMPLETED)
                    changed = False
                    while True:
                        try: idx, name, vals = events.get_nowait()
                        except Empty: break
                        if name == 'update': history[idx].update(vals); changed = True
                        elif error is None:
                            try:
                                if name == 'progress':
                                    progress[idx] = max(progress[idx], vals[0]); control.report_progress(int(sum(progress) / len(inputs)))
                                elif (cb := getattr(control, name)) is not None: cb(*vals)
                            except BaseException as caught: abort(caught)
                    if changed: publish()
                    for future in done:
                        idx = pending.pop(future)
                        row, worker_returned = history[idx], False
                        try:
                            row.update(future.result()); worker_returned = True
                            if row['status'] == 'computed':
                                row['stage'] = 'read_result'
                                finish_condition(inputs[idx][0], load_case(root / row['case_file']), row, load_result(root / row['result_file']), load_metrics(root / row['metrics_file']))
                            elif row['status'] == 'failed': _ensure_failed_evidence(row)
                            elif row['status'] == 'paused':
                                if error is None: error = PausedRun(root / 'batch.json'); pause.set()
                                for note in row['pause_notes']: error.add_note(f'{row["condition_id"]}: {note}')
                            elif row['status'] == 'cancelled' and error is None: abort(CancelledError(row['reason']))
                        except Exception as caught:
                            row.update(_condition_output_paths(root / row['directory']))
                            if _failed_condition(row, caught) or not worker_returned:
                                if error is None or isinstance(error, (PausedRun, CancelledError)): error = caught
                                cancel.set()
                        progress[idx] = 100; publish()
                    if error is None:
                        try: control.report_progress(int(sum(progress) / len(inputs)))
                        except BaseException as caught: abort(caught)
                if isinstance(error, PausedRun):
                    try: control.check_cancelled()
                    except BaseException as caught:
                        for note in getattr(error, '__notes__', ()): caught.add_note(note)
                        error = caught
                if error is not None: raise error
            finally:
                try: cancel.set()
                finally: pool.shutdown(wait=True, cancel_futures=True)

    publish()
    primary_error = None
    try:
        saved_inputs = [dict(condition_id=n, config=cfg.to_dict(), mass_flow_A_kg_s=a, mass_flow_B_kg_s=b) for n, cfg, a, b in inputs]
        if resume_from is not None:
            for row, prev in zip(saved_inputs, source_inputs):
                if prev['config']['flags'].get('wall_refine_3d') is True: row['config']['flags']['wall_refine_3d'] = True
        _write_json(root / 'batch-input.json', saved_inputs)
        record['baseline_files'] = None
        if baseline is not None:
            record['baseline_files'] = []
            (root / 'references').mkdir(exist_ok=retained)
            for idx, name in enumerate(ids):
                files = dict(condition_id=name, result_file=f'references/{idx:03d}.h5', metrics_file=f'references/{idx:03d}.json')
                if collect_fields: save_result(references[name], root / files['result_file'])
                else: load_result(baseline[name]['result_file']); copy_snapshot(baseline[name]['result_file'], root / files['result_file'])
                save_metrics(reference[name], root / files['metrics_file']); record['baseline_files'].append(files)
        check_stop()
        _require(control.native_library is not None and Path(control.native_library).is_absolute(), 'native batches require an absolute native library path')
        library = Path(control.native_library).resolve(strict=True)
        (root / 'runtime').mkdir(exist_ok=retained)
        control = replace(control, native_library=str(retain_runtime(library, root / 'runtime' / library.name)))
        record['native_file'] = 'runtime/' + library.name; publish()
        if resume_from is not None:
            for (name, cfg, a, b), row, prev, saved_input in zip(inputs, history, source_record['conditions'], source_inputs):
                if keep_failed and prev['status'] == 'failed':
                    row.update(prev, recovery_mode='failed_copy')
                    if not retained and (src_dir := source_root / prev['directory']).is_dir(): shutil.copytree(src_dir, root / row['directory'], copy_function=copy_saved_file)
                    publish(); continue
                if prev['status'] != 'completed': continue
                row['stage'] = 'reuse'
                try:
                    case = load_case(source_root / prev['case_file'])
                    _check_saved_condition(case, cfg, a, b, row['case_id'], saved_config=saved_input['config'])
                    field, perf = load_result(source_root / prev['result_file']), load_metrics(source_root / prev['metrics_file'])
                    _validate_condition_field(field, case, cfg); check_baseline(name, case, a, b, row)
                    _condition_metrics([(name, field, perf)], (name,), 'saved', include_low_re_margin=include_low_re_margin, **metric_policy)
                    if not retained: shutil.copytree(source_root / prev['directory'], root / row['directory'], copy_function=copy_saved_file)
                    row.update({k: prev[k] for k in ('case_file', 'result_file', 'metrics_file')}, **_condition_output_paths(root / row['directory']),
                               reused_from=str(source_root / prev['directory']), recovery_mode='completed_copy', **_prepared_df_evidence(case, cfg))
                    finish_condition(name, case, row, field, perf); del case, field, perf
                except Exception as err: _failed_condition(row, err); raise
                publish()
        if worker_count > 1:
            run_parallel()
        else:
            for idx, (condition, row) in enumerate(zip(inputs, history)):
                check_stop()
                if row['status'] in ('completed', 'failed'): continue
                row.update(status='running', stage='input'); publish()
                c_err = None
                try:
                    case, cdir = prepare_condition(condition, row, root / row['directory']); check_stop()
                    prog = None if control.progress is None else (lambda pct, i=idx: control.report_progress(int(100 * (i + pct / 100) / len(inputs))))
                    field, perf = _solve_condition(case, condition[1], cdir, replace(control, progress=prog), lambda **c: (row.update(c), publish()),
                                                   row.get('resume_checkpoint'), pause_check, **({} if mid_solve_checkpoint else {'mid_solve_checkpoint': False}))
                    finish_condition(condition[0], case, row, field, perf)
                except (PausedRun, CancelledError) as exc:
                    c_err = exc; row.update(status='paused' if isinstance(exc, PausedRun) else 'cancelled', reason=_exc_text(exc)); raise
                except Exception as exc:
                    c_err = exc
                    if _failed_condition(row, exc): raise
                finally:
                    try: publish(c_err)
                    finally: c_err = None
                control.report_progress(int(100 * (idx + 1) / len(inputs)))
        check_stop()
        if any(row['status'] != 'completed' for row in history):
            record.update(status='failed', reason='One or more conditions failed; no aggregate objectives')
        elif baseline is not None:
            try: record['objectives'] = _aggregate_metrics(ids, reference, design)
            except ValueError as exc: record.update(status='failed', reason=f'Aggregate rejected: {exc}')
            else: record['status'] = 'completed'
        else: record['status'] = 'completed'
    except (CancelledError, PausedRun) as exc:
        primary_error = exc; record.update(status='paused' if isinstance(exc, PausedRun) else 'cancelled', reason=str(exc), objectives=None); raise
    except Exception as exc:
        primary_error = exc; record.update(status='failed', reason=_exc_text(exc, include_type=True), objectives=None)
        for row in history:
            if row['status'] == 'running': _failed_condition(row, exc)
        raise
    finally:
        try: publish(primary_error)
        finally: primary_error = None
    if collect_fields:
        order = {n: i for i, n in enumerate(ids)}
        results.sort(key=lambda item: order[item[0]])
    return {**record, **({'results': results} if collect_fields else {'summaries': summaries})}

def _condition_metrics(
    rows: Sequence[ConditionResult], condition_ids: tuple[str, ...], label: str, *, qualify=True,
    allow_nu_re_extrapolation=False, acceptances=None, qualifications=None, corner_limit=None,
    allow_df_speed_admission=False, allow_calibration_transfer=False, include_low_re_margin=False,
) -> dict[str, PerformanceResult]:
    results = {}
    for cid, field, perf in rows:
        prefix = f'{label} condition {cid}'
        _require(cid not in results, f'{prefix}: duplicate condition')
        _require(perf.source_result_id == field.result_id, f'{prefix}: performance source does not match field result')
        _require(field.run_status.get('execution') == 'completed' and field.run_status.get('converged') is True, f'{prefix}: run must be completed and converged', _Unconverged)
        dim = field.grid.get('dimension', field.metadata.get('dimension'))
        for name in _METRICS:
            m = perf.metrics.get(name)
            _require(m is not None and m.status == 'available', f'{prefix}: {name} unavailable: {"missing metric" if m is None else m.reason}')
            _require(m.value is not None and isfinite(m.value), f'{prefix}: {name} must be finite')
            _require(not (name == 'Q_B' and dim in (2, 3) and m.spec.unit != ('W/m' if dim == 2 else 'W')), f'{prefix}: Q_B unit disagrees with the result dimension')
        if qualify:
            _reject_retired_result_inputs(field, prefix)
            from tm1.postprocess.api import evaluate_qualification
            qual = evaluate_qualification(field, perf.metrics)
            if qualifications is not None: qualifications[cid] = qual
            acc = _optimization_acceptance(field, qual, allow_nu_re_extrapolation, corner_limit=corner_limit,
                                           allow_df_speed_admission=allow_df_speed_admission, allow_calibration_transfer=allow_calibration_transfer, include_low_re_margin=include_low_re_margin)
            if acceptances is not None: acceptances[cid] = acc
            if not acc['passed']:
                fail_reasons = list(qual['optimization']['reasons'])
                if not fail_reasons and isinstance(crec := acc.get('low_re_corners'), Mapping) and crec.get('reasons'): fail_reasons = [str(r) for r in crec['reasons']]
                raise ValueError(f'{prefix}: optimization qualification failed: ' + '; '.join(fail_reasons))
        results[cid] = perf
    _require(set(results) == set(condition_ids), f'{label}: condition membership mismatch; missing={sorted(set(condition_ids) - set(results))}, extra={sorted(set(results) - set(condition_ids))}')
    return results

def aggregate_multi_condition(condition_ids: Sequence[str], baseline: Sequence[ConditionResult], candidate: Sequence[ConditionResult]) -> dict[str, float]:
    ids = tuple(condition_ids)
    _require(bool(ids) and all(isinstance(x, str) and x for x in ids), 'condition_ids must contain nonempty string IDs')
    _require(len(set(ids)) == len(ids), 'condition_ids must not contain duplicates')
    return _aggregate_metrics(ids, _condition_metrics(baseline, ids, 'baseline'), _condition_metrics(candidate, ids, 'candidate'))

def _aggregate_metrics(ids, reference, design):
    heat_gains, pressure_ratios = [], []
    for cid in ids:
        ratios = {}
        for name in _METRICS:
            base, curr = reference[cid].metrics[name], design[cid].metrics[name]
            bv, cv = (-base.value, -curr.value) if name == 'Q_B' else (base.value, curr.value)
            _require(bv > 0, f'baseline condition {cid}: {"-Q_B" if name == "Q_B" else name} must be positive')
            _require((base.spec.unit, base.spec.definition_version) == (curr.spec.unit, curr.spec.definition_version), f'condition {cid}: {name} metric definitions differ')
            _require(base.spec.definition_version == full_metric_version(name), f'condition {cid}: re-evaluate native results before comparing the current {name} definition')
            _require(isfinite(ratio := cv / bv), f'condition {cid}: {name} ratio is not finite')
            ratios[name] = ratio
        heat_gains.append(ratios['Q_B'] - 1.0); pressure_ratios.append(0.5 * ratios['dP_A'] + 0.5 * ratios['dP_B'])
    scores = {'heat_gain_percent': 100.0 * fsum(v / len(ids) for v in heat_gains), 'pressure_ratio': fsum(v / len(ids) for v in pressure_ratios)}
    _require(all(isfinite(v) for v in scores.values()), 'aggregate objectives must be finite')
    return scores
