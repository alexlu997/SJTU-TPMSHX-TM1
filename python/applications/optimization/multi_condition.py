"""Fixed-flow preparation and equal-weight multi-condition objectives."""
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, replace
import json
from math import fsum, isfinite
from pathlib import Path
import signal
from uuid import uuid4

import numpy as np

from tm1.run_control.cancellation import CancelledError
from tm1.data_types.compute_config import ComputeConfig, reject_retired_research_options
from tm1.data_types.field_result import FieldResult
from tm1.data_types.metric_spec import full_metric_version
from tm1.run_control.module_ports import RunControl
from tm1.run_control.paused_run import PausedRun
from tm1.data_types.performance_result import PerformanceResult
from tm1.file_io.file_snapshot import copy_saved_file, copy_snapshot, register_runtime_snapshot, retain_runtime
from tm1.model_configs.model_parameters import load_preparation_df_parameters
from tm1.physical_models.range_policy import assess_range
from tm1.run_control.logutil import get_logger
from tm1.preprocess.api import (
    prepare_fixed_mass_flow_case,
    resolve_fixed_mass_flow_config as resolve_fixed_mass_flow_config,
)
from tm1.preprocess.inlet_flow import total_inlet_mass_capacity


from tm1.postprocess.claims import EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED, claim_fields
from tm1.postprocess.research_admission import (
    DEFAULT_MAX_LOW_RE_HEAT_SHARE as DEFAULT_MAX_LOW_RE_HEAT_SHARE,
    evaluate_research_acceptance as _optimization_acceptance,
    low_re_corner_settings as low_re_corner_settings,
    research_admission_settings as research_admission_settings,
)
from tm1.postprocess.verification_policy import (
    MAX_APPROVED_LOW_RE_HEAT_SHARE,
    detect_transfer_and_extrapolation_flags,
    drag_source_entry,
)


_log = get_logger(__name__)

ConditionResult = tuple[str, FieldResult, PerformanceResult]
ConditionInput = tuple[str, ComputeConfig, float, float]
_METRICS = ('Q_B', 'dP_A', 'dP_B')
WATER_TSAT_SCAN_UPPER_K = 647.2
WATER_TSAT_FINE_STEP_K = 0.01


def _is_boiling_boundary_error(exc) -> bool:
    """Return True only for liquid-vapor phase exit or CoolProp saturation-neighborhood exclusion.

    On an isobaric warming sweep starting from a verified liquid state, native
    fluid_properties.cpp:66-77 throws:
    - reason 6 + 'only stable single-phase liquid water is supported' on phase exit
    - reason 7 + 'Saturation pressure' inside CoolProp's saturation band.
    High-pressure liquid, freezing/solid/metastable, and other errors stay diagnostic.
    """
    msg = str(exc)
    failure = getattr(exc, 'failure', None)
    reason = getattr(failure, 'reason', None)
    if reason == 6 and 'only stable single-phase liquid water is supported' in msg:
        return True
    if reason == 7 and 'Saturation pressure' in msg:
        return True
    return False


def _ascending_grid_with_endpoint(start: float, end: float, step: float) -> np.ndarray:
    """Build ascending float64 grid from start to end, always including exact endpoint end."""
    if not (isfinite(start) and isfinite(end) and isfinite(step) and step > 0.0 and end > start):
        raise ValueError(f'Invalid sweep range [{start}, {end}] step={step}')
    core = np.arange(start, end, step, dtype=np.float64)
    if core.size == 0 or (end - float(core[-1])) > 1e-12:
        return np.append(core, float(end))
    core[-1] = float(end)
    return core


def _native_water_tsat_bounds(
    T_verified_liq: float,
    P_Pa: float,
    *,
    step_fine: float = WATER_TSAT_FINE_STEP_K,
    t_max_scan: float = WATER_TSAT_SCAN_UPPER_K,
) -> tuple[float, float]:
    """Bracket T_sat(P_Pa) upward from a verified liquid temperature via native paired_state('water_pt').

    Requires BOTH a verified liquid lower end and a genuine phase-exit upper end at both stages,
    explicitly testing the scan upper endpoint in stage 1 and the confirmed non-liquid upper
    endpoint in stage 2. Never returns a zero-width bracket on exhaustion.
    """
    from tm1.cpp_interface import _native_properties

    t_liq = float(T_verified_liq)
    p_val = float(P_Pa)
    if not (isfinite(t_liq) and isfinite(p_val) and p_val > 0.0):
        raise ValueError(f'Invalid water state inputs T={T_verified_liq!r}, P={P_Pa!r}')
    try:
        _native_properties.paired_state('water_pt', np.array([t_liq], dtype=np.float64), np.array([p_val], dtype=np.float64))
    except _native_properties.StateError as exc:
        raise ValueError(f'Initial liquid state failed at T={t_liq} K, P={p_val} Pa: {exc}') from exc

    t1 = _ascending_grid_with_endpoint(t_liq, float(t_max_scan), 1.0)
    p1 = np.full_like(t1, p_val)
    try:
        _native_properties.paired_state('water_pt', t1, p1)
        raise ValueError(f'Stage-1 coarse scan exhausted up to {t1[-1]:.3f} K without phase exit at P={p_val} Pa')
    except _native_properties.StateError as exc:
        if not _is_boiling_boundary_error(exc):
            raise ValueError(f'Non-boiling water_pt error in stage 1 at P={p_val} Pa: {exc}') from exc
        idx1 = int(exc.failure.index)
        if idx1 == 0:
            raise ValueError(f'Verified liquid start failed in stage 1 at T={t_liq}, P={p_val}') from exc
        lo1 = float(t1[idx1 - 1])
        hi1 = float(t1[idx1])

    t2 = _ascending_grid_with_endpoint(lo1, hi1, float(step_fine))
    p2 = np.full_like(t2, p_val)
    try:
        _native_properties.paired_state('water_pt', t2, p2)
        raise ValueError(f'Stage-2 fine scan exhausted up to {t2[-1]:.4f} K without phase exit at P={p_val} Pa')
    except _native_properties.StateError as exc:
        if not _is_boiling_boundary_error(exc):
            raise ValueError(f'Non-boiling water_pt error in stage 2 at P={p_val} Pa: {exc}') from exc
        idx2 = int(exc.failure.index)
        if idx2 == 0:
            raise ValueError(f'Stage-2 liquid lower end failed at T={lo1}, P={p_val}') from exc
        lo2 = float(t2[idx2 - 1])
        hi2 = float(t2[idx2])
        if not (hi2 > lo2):
            raise ValueError(f'Degenerate zero-width bracket at P={p_val} Pa')
        return lo2, hi2


def exact_field_subcooling_margin_K(
    T_field: np.ndarray,
    P_field: np.ndarray,
    *,
    step_fine: float = WATER_TSAT_FINE_STEP_K,
    t_max_scan: float = WATER_TSAT_SCAN_UPPER_K,
) -> dict:
    """Compute min_j(T_sat(P_j) - T_j) across all real cells using native paired_state bounds."""
    tb_f = np.asarray(T_field, dtype=np.float64).ravel()
    pb_f = np.asarray(P_field, dtype=np.float64).ravel()
    if tb_f.size == 0 or tb_f.size != pb_f.size:
        raise ValueError(f'Water temperature/pressure fields must be nonempty with equal size, got {tb_f.size}/{pb_f.size}')
    if not (np.all(np.isfinite(tb_f)) and np.all(np.isfinite(pb_f))):
        raise ValueError('Water temperature and pressure fields must be finite')

    idx_tmax = int(np.argmax(tb_f))
    tmax = float(tb_f[idx_tmax])
    p_at_tmax = float(pb_f[idx_tmax])
    idx_pmin = int(np.argmin(pb_f))
    p_min = float(pb_f[idx_pmin])
    t_at_pmin = float(tb_f[idx_pmin])

    tsat_tmax_lo, tsat_tmax_hi = _native_water_tsat_bounds(
        tmax, p_at_tmax, step_fine=step_fine, t_max_scan=t_max_scan,
    )
    m_upper = tsat_tmax_hi - tmax
    m_best_lo = tsat_tmax_lo - tmax
    m_best_hi = m_upper
    best_cell = idx_tmax

    tsat_pmin_lo, _ = _native_water_tsat_bounds(
        t_at_pmin, p_min, step_fine=step_fine, t_max_scan=t_max_scan,
    )
    cand_idx = np.flatnonzero(tb_f >= (tsat_pmin_lo - m_upper))
    n_evaluated = 1
    for j in cand_idx.tolist():
        if j == idx_tmax:
            continue
        tj = float(tb_f[j])
        pj = float(pb_f[j])
        ts_lo, ts_hi = _native_water_tsat_bounds(
            tj, pj, step_fine=step_fine, t_max_scan=t_max_scan,
        )
        n_evaluated += 1
        cand_lo = ts_lo - tj
        cand_hi = ts_hi - tj
        if cand_lo < m_best_lo or (cand_lo == m_best_lo and cand_hi < m_best_hi):
            m_best_lo = cand_lo
            m_best_hi = cand_hi
            best_cell = j
    return {
        'margin_min_lo_K': float(m_best_lo),
        'margin_min_hi_K': float(m_best_hi),
        'margin_mid_K': 0.5 * float(m_best_lo + m_best_hi),
        'bracket_width_K': float(m_best_hi - m_best_lo),
        'tmax_K': tmax,
        'p_at_tmax_Pa': p_at_tmax,
        'p_min_Pa': p_min,
        't_at_pmin_K': t_at_pmin,
        'best_cell_flat_idx': best_cell,
        'tmax_cell_flat_idx': idx_tmax,
        'candidate_cells_checked': int(n_evaluated),
    }


def extract_water_subcooling_margins(
    field,
    *,
    step_fine: float = WATER_TSAT_FINE_STEP_K,
) -> dict[str, dict | None]:
    """Extract per-side water subcooling margins from an executed, converged FieldResult.

    Unconverged or non-completed fields never extract margins and return ``{'A': None, 'B': None}``.
    Diagnostic bracketing errors (supercritical pressure, freezing/solid, exhaustion, non-boiling
    errors) are recorded in-band with ``margin_min_lo_K = None`` rather than faked as physical fails.
    """
    out: dict[str, dict | None] = {'A': None, 'B': None}
    run_status = getattr(field, 'run_status', None)
    if (
        not isinstance(run_status, Mapping)
        or run_status.get('execution') != 'completed'
        or run_status.get('converged') is not True
    ):
        return out

    raw_meta = getattr(field, 'metadata', None)
    meta = raw_meta if isinstance(raw_meta, Mapping) else {}
    params = meta.get('parameters') if isinstance(meta.get('parameters'), Mapping) else {}
    run_settings = params.get('run_settings') if isinstance(params.get('run_settings'), Mapping) else {}
    exec_rec = meta.get('execution_record') if isinstance(meta.get('execution_record'), Mapping) else {}
    exec_sides = exec_rec.get('sides') if isinstance(exec_rec.get('sides'), Mapping) else {}
    fields_map = getattr(field, 'fields', None)
    if not isinstance(fields_map, Mapping):
        return out

    for side in ('A', 'B'):
        ftype = (
            params.get(f'fluid_type_{side}')
            or (run_settings.get(f'fluid_{side}') or {}).get('type')
            or (exec_sides.get(side) or {}).get('fluid')
        )
        if ftype != 'water':
            continue
        t_key = f'T{side.lower()}'
        t_arr = fields_map.get(t_key)
        p_key = f'P_report_{side}'
        p_arr = fields_map.get(p_key)
        pressure_field: str | None = p_key if p_arr is not None else None
        if p_arr is None and side == 'B':
            solve_b = params.get('solve_b')
            b_unsolved = (solve_b is False) or (solve_b is None and params.get('fluid_B_cfg') is None)
            if b_unsolved and t_arr is not None:
                p_in_b = (
                    params.get('P_inB')
                    or (params.get('fluid_B_cfg') or {}).get('P_in_Pa')
                    or (run_settings.get('fluid_B') or {}).get('P_in_Pa')
                )
                if p_in_b is not None and not isinstance(p_in_b, bool) and isfinite(float(p_in_b)):
                    p_arr = np.full_like(np.asarray(t_arr, dtype=np.float64), float(p_in_b), dtype=np.float64)
                    pressure_field = 'fluid_B.P_in_Pa'
        if t_arr is None or p_arr is None or pressure_field is None:
            out[side] = {
                'margin_min_lo_K': None,
                'margin_min_hi_K': None,
                'bracket_width_K': None,
                'tmax_K': None,
                'p_at_tmax_Pa': None,
                'p_min_Pa': None,
                'pressure_field': pressure_field,
                'status': 'diagnostic_unavailable',
                'diagnostic_error': f'missing {t_key} or pressure field for side {side}',
            }
            continue
        try:
            res = exact_field_subcooling_margin_K(t_arr, p_arr, step_fine=step_fine)
        except ValueError as exc:
            out[side] = {
                'margin_min_lo_K': None,
                'margin_min_hi_K': None,
                'bracket_width_K': None,
                'tmax_K': None,
                'p_at_tmax_Pa': None,
                'p_min_Pa': None,
                'pressure_field': pressure_field,
                'status': 'diagnostic_unavailable',
                'diagnostic_error': str(exc),
            }
        else:
            out[side] = {
                'margin_min_lo_K': float(res['margin_min_lo_K']),
                'margin_min_hi_K': float(res['margin_min_hi_K']),
                'bracket_width_K': float(res['bracket_width_K']),
                'tmax_K': float(res['tmax_K']),
                'p_at_tmax_Pa': float(res['p_at_tmax_Pa']),
                'p_min_Pa': float(res['p_min_Pa']),
                'pressure_field': pressure_field,
                'status': 'available',
                'diagnostic_error': None,
            }
    return out


def validate_water_margin_side_entry(entry, label: str) -> None:
    """Validate one per-side water subcooling entry from a saved batch or report.

    Accept None, status='available' with a finite margin_min_lo_K and no diagnostic_error,
    or status='diagnostic_unavailable' with null bounds and a nonempty diagnostic_error.
    """
    if entry is None:
        return
    if not isinstance(entry, Mapping):
        raise ValueError(f'{label}: water_subcooling_margin side entry must be a mapping or None')
    status = entry.get('status')
    if status == 'available':
        if 'margin_min_lo_K' not in entry:
            raise ValueError(f'{label}: available water_subcooling_margin is missing margin_min_lo_K')
        lo_val = entry.get('margin_min_lo_K')
        if isinstance(lo_val, bool) or not isinstance(lo_val, (int, float)) or not isfinite(float(lo_val)):
            raise ValueError(f'{label}: water_subcooling_margin.margin_min_lo_K must be finite')
        hi_val = entry.get('margin_min_hi_K')
        if hi_val is not None:
            if isinstance(hi_val, bool) or not isinstance(hi_val, (int, float)) or not isfinite(float(hi_val)):
                raise ValueError(f'{label}: water_subcooling_margin.margin_min_hi_K must be finite')
            if float(hi_val) < float(lo_val) - 1e-12:
                raise ValueError(f'{label}: water_subcooling_margin.margin_min_hi_K < margin_min_lo_K')
        if entry.get('diagnostic_error') is not None:
            raise ValueError(f'{label}: available water_subcooling_margin must have diagnostic_error=None')
        return
    if status == 'diagnostic_unavailable':
        if entry.get('margin_min_lo_K') is not None:
            raise ValueError(
                f'{label}: diagnostic_unavailable water_subcooling_margin must have margin_min_lo_K=None'
            )
        if entry.get('margin_min_hi_K') is not None:
            raise ValueError(
                f'{label}: diagnostic_unavailable water_subcooling_margin must have margin_min_hi_K=None'
            )
        diag_err = entry.get('diagnostic_error')
        if not isinstance(diag_err, str) or not diag_err.strip():
            raise ValueError(
                f'{label}: diagnostic_unavailable water_subcooling_margin requires a non-empty diagnostic_error'
            )
        return
    raise ValueError(f'{label}: unsupported water_subcooling_margin status {status!r}')


def validate_condition_water_subcooling_margin(
    cond_row,
    label: str,
    *,
    require_present: bool = False,
    forbid_present: bool = False,
) -> Mapping | None:
    """Validate one condition row's water_subcooling_margin mapping and both side entries."""
    if require_present and forbid_present:
        raise ValueError('cannot both require and forbid water_subcooling_margin')
    if not isinstance(cond_row, Mapping):
        raise ValueError(f'{label}: condition entry must be a mapping')
    has_wm = 'water_subcooling_margin' in cond_row
    if forbid_present:
        if has_wm:
            raise ValueError(f'{label}: pre-4d archive must not carry water_subcooling_margin')
        return None
    if not has_wm:
        if require_present:
            raise ValueError(f'{label}: missing required water_subcooling_margin')
        return None
    raw_wm = cond_row['water_subcooling_margin']
    if not isinstance(raw_wm, Mapping) or set(raw_wm.keys()) != {'A', 'B'}:
        raise ValueError(f'{label}: water_subcooling_margin must be a mapping with keys A and B')
    for side in ('A', 'B'):
        validate_water_margin_side_entry(raw_wm[side], f'{label}[{side}]')
    return raw_wm


def validate_inlet_temperatures(condition_id, temperature_a, temperature_b, *,
                                error_text='condition {}: the A inlet must be hotter than the B inlet '
                                           'and both temperatures must be finite'):
    """Check the inlet temperatures for the signed batch heat objective."""
    if not (isfinite(temperature_a) and isfinite(temperature_b) and temperature_a > temperature_b):
        raise ValueError(error_text.format(condition_id))


def _failed_condition(row, error, *, populate_evidence=True):
    """Save the failed member and identify errors that stop the batch."""
    from tm1.run_control.diagnostics import ChokedFlowError, WaterStateError

    stage = row.get('stage')
    fatal = (isinstance(error, OSError) or not isinstance(error, (ValueError, ArithmeticError, RuntimeError))
             or stage not in ('prepare', 'solve', 'validate_result', 'postprocess', 'qualification', 'comparison'))
    reasons = (row.get('qualification') or {}).get('optimization', {}).get('reasons', ())
    if fatal:
        kind = 'other'
    elif isinstance(error, ChokedFlowError):
        kind = 'choked_flow'
    elif isinstance(error, WaterStateError):
        kind = 'water_state'
    elif stage == 'prepare':
        kind = 'preparation'
    elif 'convergence' in reasons or isinstance(error, _Unconverged):
        kind = 'not_converged'
    elif 'applicability' in reasons:
        kind = 'applicability'
    else:
        kind = 'other'
    row.update(status='failed', failure_kind=kind, reason='\n'.join(
        (f'{type(error).__name__}: {error}', *getattr(error, '__notes__', ()))))
    if populate_evidence:
        _ensure_failed_evidence(row)
    return fatal


def _json_safe(value):
    """Convert nested mappings, sequences, and nonfinite floats to JSON-safe Python objects."""
    from tm1.data_types.portable_data import mutable_data

    def _clean(item):
        if isinstance(item, dict):
            return {str(k): _clean(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [_clean(v) for v in item]
        if isinstance(item, float) and not isfinite(item):
            return None
        return item

    return _clean(mutable_data(value))


def _base_smooth_df_metadata(df_mode, existing=None):
    """Fill canonical smooth-wall campaign/scope defaults without overriding real per-side metadata."""
    merged = _json_safe(existing) if isinstance(existing, Mapping) else {}
    if df_mode != 'cfd_smooth':
        return merged
    df_params = load_preparation_df_parameters()
    base_side = {
        'mode': 'cfd_smooth',
        'campaign': str(df_params['cfd_campaign']),
        'scope': str(df_params['cfd_scope']),
    }
    merged.setdefault('mode', 'cfd_smooth')
    for side in ('A', 'B'):
        side_meta = dict(base_side)
        if isinstance(merged.get(side), Mapping):
            side_meta.update(merged[side])
        merged[side] = side_meta
    return merged


def _prepared_range_evidence(case_metadata, df_app):
    """Assess recorded preparation applicability samples into JSON-safe inlet range entries."""
    ranges = []
    any_extrap = False
    raw_inputs = case_metadata.get('applicability_inputs') if isinstance(case_metadata, Mapping) else None
    if isinstance(raw_inputs, Sequence) and not isinstance(raw_inputs, (str, bytes)):
        for sample in raw_inputs:
            if not isinstance(sample, Mapping):
                continue
            assessed = assess_range(sample)
            status = str(assessed['status'])
            captured = sample.get('captured') is True
            extrap = status in ('within_margin', 'outside_limit')
            if extrap:
                any_extrap = True
            allowed = assessed.get('allowed_bounds')
            obs_min = sample.get('minimum')
            obs_max = sample.get('maximum')
            ranges.append(_json_safe({
                'group': 'inlet',
                'side': str(sample.get('side', '')),
                'quantity': str(sample.get('quantity', '')),
                'source': list(sample.get('source') or ()),
                'unit': sample.get('unit'),
                'status': status,
                'bounds_status': 'recorded' if captured else 'unavailable',
                'observed_min': float(obs_min[0]) if captured and isinstance(obs_min, Sequence) and obs_min else None,
                'observed_max': float(obs_max[0]) if captured and isinstance(obs_max, Sequence) and obs_max else None,
                'allowed_min': float(allowed[0]) if captured and allowed is not None else None,
                'allowed_max': float(allowed[1]) if captured and allowed is not None else None,
                'extrapolated': extrap,
            }))
    if isinstance(df_app, Mapping):
        for side in ('A', 'B'):
            side_app = df_app.get(side)
            if isinstance(side_app, Mapping) and side_app.get('extrapolated') is True:
                any_extrap = True
    return ranges, (True if any_extrap else None)


def _prepared_df_evidence(case, config):
    """Extract df_application, per-side drag sources, prepared scope, and inlet speeds before solve."""
    params = getattr(case, 'parameters', None)
    if not isinstance(params, Mapping):
        return {}
    raw_df_app = params.get('df_application')
    df_app = _json_safe(raw_df_app) if isinstance(raw_df_app, Mapping) else {}
    run_settings = params.get('run_settings')
    df_mode = (
        params.get('df_mode')
        or (run_settings.get('df_mode') if isinstance(run_settings, Mapping) else None)
        or getattr(config, 'df_mode', None)
    )
    case_meta = getattr(case, 'metadata', None)
    raw_df_meta = case_meta.get('df_metadata') if isinstance(case_meta, Mapping) else None
    df_meta = _base_smooth_df_metadata(df_mode, raw_df_meta)
    drag_sources = {}
    for side in ('A', 'B'):
        entry = drag_source_entry(side, df_app.get(side), df_meta.get(side), df_mode)
        if entry:
            drag_sources[side] = _json_safe(entry)
    ranges, extrapolated = _prepared_range_evidence(case_meta, df_app)
    evidence = {
        'df_mode': str(df_mode) if df_mode is not None else None,
        'df_application': df_app,
        'df_metadata': df_meta,
        'drag_sources': drag_sources,
        'scope': {
            'model_scope': None,
            'experimental_validation': EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED,
            'extrapolated': extrapolated,
            'ranges': ranges,
            'df_mode': str(df_mode) if df_mode is not None else None,
        },
    }
    u_a, u_b = params.get('u_A'), params.get('u_B')
    if (isinstance(u_a, (int, float)) and not isinstance(u_a, bool) and isfinite(u_a)
            and isinstance(u_b, (int, float)) and not isinstance(u_b, bool) and isfinite(u_b)):
        evidence['resolved_inlet_u_mps'] = {'A': float(u_a), 'B': float(u_b)}
    return evidence


def _ensure_failed_evidence(row):
    """Retain prepared drag_sources, transfer/extrapolation flags, and scope on failed rows."""
    df_app = _json_safe(row.get('df_application')) if isinstance(row.get('df_application'), Mapping) else {}
    df_meta = _json_safe(row.get('df_metadata')) if isinstance(row.get('df_metadata'), Mapping) else {}
    df_mode = row.get('df_mode')
    drag_sources = _json_safe(row.get('drag_sources')) if isinstance(row.get('drag_sources'), Mapping) else {}
    stage = row.get('stage') or 'batch'
    if row.get('eligibility') is None:
        transfer_flags = []
        transfer_sources = []
        extrapolation_flags = []
        if df_app or df_meta or df_mode:
            prepared_meta = {
                'parameters': {'df_application': df_app, 'df_mode': df_mode},
                'df_metadata': df_meta,
            }
            detected = _json_safe(detect_transfer_and_extrapolation_flags(prepared_meta, {}, {}, {}))
            transfer_flags = list(detected.get('transfer_flags') or ())
            transfer_sources = list(detected.get('transfer_sources') or ())
            extrapolation_flags = list(detected.get('extrapolation_flags') or ())
            if not drag_sources and detected.get('drag_sources'):
                drag_sources = detected['drag_sources']
        rejects = [f'{stage}_failed']
        rejects.extend(f'unapproved_transfer:{flag}' for flag in transfer_flags)
        rejects.extend(f'unapproved_extrapolation:{flag}' for flag in extrapolation_flags)
        row['eligibility'] = {
            'design_eligible': False,
            'strict_optimization_passed': False,
            'research_admitted': False,
            'formal_eligible': False,
            'exploration_eligible': False,
            'exceptions_used': [],
            'transfer_flags': transfer_flags,
            'transfer_sources': transfer_sources,
            'extrapolation_flags': extrapolation_flags,
            'unapproved_rejects': list(dict.fromkeys(rejects)),
            'low_re_heat_share': {'A': None, 'B': None},
            'drag_sources': drag_sources,
        }
    elif isinstance(row['eligibility'], dict):
        row['eligibility']['formal_eligible'] = False
        row['eligibility']['exploration_eligible'] = False
        if not row['eligibility'].get('drag_sources') and drag_sources:
            row['eligibility']['drag_sources'] = drag_sources
        rejects = list(row['eligibility'].get('unapproved_rejects') or ())
        if not rejects:
            rejects.append(f'{stage}_failed')
            row['eligibility']['unapproved_rejects'] = rejects
    if row.get('scope') is None:
        qual = row.get('qualification') if isinstance(row.get('qualification'), Mapping) else {}
        extrapolated = True if row['eligibility'].get('extrapolation_flags') else None
        row['scope'] = {
            'model_scope': _json_safe(qual.get('model_scope')) if 'model_scope' in qual else None,
            'experimental_validation': EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED,
            'extrapolated': extrapolated,
            'ranges': [],
            'df_mode': df_mode,
        }
    elif isinstance(row['scope'], dict):
        qual = row.get('qualification') if isinstance(row.get('qualification'), Mapping) else {}
        if row['scope'].get('model_scope') is None and 'model_scope' in qual:
            row['scope']['model_scope'] = _json_safe(qual.get('model_scope'))
        if row['scope'].get('extrapolated') is None and row['eligibility'].get('extrapolation_flags'):
            row['scope']['extrapolated'] = True


def _field_evidence_before_release(
    field,
    qualification,
    acceptance,
    *,
    fallback_df_application=None,
    fallback_df_mode=None,
    low_re_eligibility_cap=MAX_APPROVED_LOW_RE_HEAT_SHARE,
    include_low_re_margin=False,
    collect_water_subcooling_margin=False,
):
    """Capture full eligibility, claims, scope, and df_application before field release."""
    raw_meta = getattr(field, 'metadata', None)
    meta = raw_meta if isinstance(raw_meta, Mapping) else {}
    params = meta.get('parameters') if isinstance(meta.get('parameters'), Mapping) else {}
    raw_df_app = params.get('df_application')
    df_app = (
        _json_safe(raw_df_app) if isinstance(raw_df_app, Mapping)
        else _json_safe(fallback_df_application) if isinstance(fallback_df_application, Mapping)
        else {}
    )
    raw_df_meta = meta.get('df_metadata')
    run_settings = params.get('run_settings')
    df_mode = (
        (raw_df_meta.get('mode') if isinstance(raw_df_meta, Mapping) else None)
        or params.get('df_mode')
        or (run_settings.get('df_mode') if isinstance(run_settings, Mapping) else None)
        or fallback_df_mode
    )
    df_meta = _base_smooth_df_metadata(df_mode, raw_df_meta)
    qual_map = qualification if isinstance(qualification, Mapping) else {}
    acc_map = acceptance if isinstance(acceptance, Mapping) else None
    if qual_map.get('definition') == 'result_qualification_v1':
        claims = _json_safe(claim_fields(
            'bo_condition',
            qual_map,
            applicability_evidence=meta.get('applicability_evidence'),
            study_acceptance=acc_map,
        ))
    else:
        claims = {
            'ranges': [],
            'extrapolated': None,
            'experimental_validation': EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED,
        }
    enriched_meta = dict(meta)
    if df_meta:
        enriched_meta['df_metadata'] = df_meta
    eligibility = _json_safe(detect_transfer_and_extrapolation_flags(
        enriched_meta, qual_map, claims, acc_map or {},
        max_low_re_heat_share_cap=low_re_eligibility_cap,
        allow_low_re_within_margin=include_low_re_margin,
    ))
    if not eligibility.get('drag_sources'):
        merged = {}
        for side in ('A', 'B'):
            entry = drag_source_entry(side, df_app.get(side), df_meta.get(side), df_mode)
            if entry:
                merged[side] = _json_safe(entry)
        eligibility['drag_sources'] = merged
    scope = {
        'model_scope': _json_safe(qual_map.get('model_scope')) if 'model_scope' in qual_map else None,
        'experimental_validation': claims.get('experimental_validation', EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED),
        'extrapolated': claims.get('extrapolated'),
        'ranges': claims.get('ranges', []),
        'df_mode': str(df_mode) if df_mode is not None else None,
    }
    evidence = {
        'df_mode': str(df_mode) if df_mode is not None else None,
        'df_application': df_app,
        'df_metadata': df_meta,
        'drag_sources': eligibility['drag_sources'],
        'claims': claims,
        'eligibility': eligibility,
        'scope': scope,
    }
    if collect_water_subcooling_margin:
        qual_conv = qual_map.get('convergence')
        qual_req = qual_map.get('design', {}).get('requirements') if isinstance(qual_map.get('design'), Mapping) else None
        qual_unconverged = (
            (isinstance(qual_conv, Mapping) and qual_conv.get('passed') is False)
            or (isinstance(qual_req, Mapping) and qual_req.get('convergence') is False)
        )
        evidence['water_subcooling_margin'] = (
            {'A': None, 'B': None}
            if qual_unconverged
            else _json_safe(extract_water_subcooling_margins(field))
        )
    return evidence


class _Unconverged(ValueError):
    """The member did not complete a converged solve."""


def _reject_retired_result_inputs(field, prefix=None):
    """Reject stored results carrying retired roughness inputs from optimization."""
    metadata = field.metadata
    parameters = metadata.get('parameters')
    if isinstance(parameters, Mapping):
        try:
            reject_retired_research_options(parameters)
        except ValueError as exc:
            detail = str(exc).replace('Remove these research options', 'Recompute with the current model')
            raise ValueError(f'{prefix}: {detail}' if prefix else detail) from None
    execution = metadata.get('execution_record')
    for settings in (metadata.get('effective_settings'),
                     execution.get('effective_settings') if isinstance(execution, Mapping) else None):
        if isinstance(settings, Mapping):
            flow = settings.get('flow')
            if isinstance(flow, Mapping):
                retired = sorted(key for key in flow if key in ('roughness_mode', 'roughness_height_m'))
                if retired:
                    detail = f'Air roughness overrides are retired: {retired}. Recompute with the current model.'
                    raise ValueError(f'{prefix}: {detail}' if prefix else detail)


def _full_result_metadata(field):
    _reject_retired_result_inputs(field)
    metadata = field.metadata
    dimension = metadata.get('dimension')
    if (dimension not in (2, 3) or field.grid['dimension'] != dimension
            or metadata.get('quantity_basis') != {2: 'per_unit_depth', 3: 'total'}[dimension]
            or metadata.get('mode', 'full') != 'full'
            or metadata.get('thermal_mode') not in ('model_h', 'true_h', 'conservative_energy')):
        raise ValueError('batch comparison requires full 2D/3D enthalpy results with native units')
    parameters = metadata['parameters']
    df_mode = parameters['df_mode'] if dimension == 3 else parameters['run_settings']['df_mode']
    if metadata['df_metadata']['mode'] != df_mode:
        raise ValueError('result D-F mode disagrees with prepared parameters')
    return metadata


def _check_baseline_case(reference, case, flow_a, flow_b):
    """Pair like-for-like inputs, allowing candidate inlet speed to change."""
    metadata = _full_result_metadata(reference)
    if metadata['dimension'] != case.grid['dimension']:
        raise ValueError('baseline and candidate dimensions differ')
    if metadata['design_mode'] != 'uniform':
        raise ValueError('baseline must retain the original uniform design')
    parameters = metadata['parameters']
    if case.grid['dimension'] == 2:
        from tm1.data_types.portable_data import mutable_data
        previous, current = (mutable_data(values['run_settings'])
                             for values in (parameters, case.parameters))
        for settings in (previous, current):
            if settings['flags'].get('wall_refine_3d') is False:
                del settings['flags']['wall_refine_3d']
            for side in ('A', 'B'):
                settings['fluid_' + side].pop('u_mps')
        if previous != current or parameters['_environment'] != case.parameters['_environment']:
            raise ValueError('baseline and candidate fixed 2D inputs differ')
        fixed_keys = ()
    else:
        fixed_keys = ('L', 'H', 'Lz', 'tpms_type', 'k_s', 'delta_levelset',
                'fluid_type_A', 'fluid_type_B', 'T_inA', 'T_inB', 'P_inA', 'P_inB',
                'fluid_A_cfg', 'fluid_B_cfg', 'df_mode', 'sco2_nu',
                'variable_rho_cp', 'envelope_mode', '_environment')
    for key in fixed_keys:
        if parameters[key] != case.parameters[key]:
            raise ValueError(f'baseline and candidate differ in fixed input {key}')
    for key in ('max_iter_simple', 'max_outer_ltne', 'outer_tol_K', 'convergence_mode',
                'mom_tol', 'mass_local_tol', 'mass_global_tol', 'T_s_init',
                'simple_velocity_relaxation', 'enthalpy_algorithm', 'enthalpy_temperature_tol_K',
                'model_h_max_iterations', 'model_h_temperature_tol_K', 'model_h_q_relative_tol',
                'ltne_enthalpy_outer', 'ltne_enthalpy_nsweep', 'ltne_enthalpy_omega',
                'ltne_enthalpy_tol', 'ltne_enthalpy_coupled_energy_tol',
                'ltne_enthalpy_equation_energy_tol', 'require_enthalpy_update_on_temperature'):
        default = False if key == 'require_enthalpy_update_on_temperature' else None
        if parameters.get(key, default) != case.parameters.get(key, default):
            raise ValueError(f'baseline and candidate solver setting {key} differs')
    if reference.model_refs != case.model_refs:
        raise ValueError('baseline and candidate model resources differ')
    for axis in 'xyz'[:case.grid['dimension']]:
        if not np.array_equal(reference.grid['d' + axis], case.grid['d' + axis]):
            raise ValueError('baseline and candidate evaluation grids differ')
    for name, parameter in (('L_field_m', 'L_cell_m'), ('t_field_m', 't_wall_m')):
        if not np.all(metadata['design_fields'][name] == case.parameters[parameter]):
            raise ValueError(f'baseline {name} differs from original uniform geometry')
    for side, target in (('A', flow_a), ('B', flow_b)):
        prescribed = parameters['u_' + side] * total_inlet_mass_capacity(
            metadata['design_fields'], parameters, reference.grid, side)
        # This checks serialized input arithmetic, not measured flow accuracy.
        if not np.isclose(prescribed, target, rtol=1e-12, atol=0.):
            raise ValueError(f'baseline and candidate prescribed mass flow {side} differs')



def _validate_condition_field(field, case, config):
    if field.case_id != case.case_id:
        raise ValueError('returned result does not belong to the prepared case')
    metadata = _full_result_metadata(field)
    dimension = case.grid['dimension']
    expected_thermal = ('true_h' if {'co2', 'sco2'}.intersection(
        (config.fluid_A.type, config.fluid_B.type)) else 'model_h')
    if expected_thermal == 'true_h' and config.solver.enthalpy_algorithm != 'legacy_h_fou':
        expected_thermal = 'conservative_energy'
    if metadata['thermal_mode'] != expected_thermal:
        raise ValueError('returned thermal mode disagrees with the configured fluids')
    result_mode = (metadata['parameters']['df_mode'] if dimension == 3
                   else metadata['parameters']['run_settings']['df_mode'])
    if (field.model_refs != case.model_refs or metadata['dimension'] != dimension
            or result_mode != config.df_mode
            or metadata['design_mode'] != case.metadata['design_mode']):
        raise ValueError('returned result changes prepared model or design mode')
    for name, values in case.design_fields.items():
        if not np.array_equal(metadata['design_fields'][name], values):
            raise ValueError(f'returned result changes prepared design field {name}')


def _condition_output_paths(directory):
    run = directory / 'run'
    paths = {}
    for key, name in (('run_file', 'run.json'), ('checkpoint_file', 'checkpoint.h5'),
                      ('result_file', 'failed-result.h5'), ('result_file', 'results.h5'),
                      ('metrics_file', 'metrics.json')):
        if (run / name).is_file():
            paths[key] = f'{directory.name}/run/{name}'
    return paths


def _solve_condition(case, config, directory, control, update, checkpoint_file=None, pause_check=None,
                     *, mid_solve_checkpoint=True):
    from tm1.postprocess.api import evaluate

    def evaluate_field(field):
        update(stage='validate_result')
        _validate_condition_field(field, case, config)
        control.check_cancelled()
        update(stage='postprocess')
        performance = evaluate(field)
        update(stage='save_result')
        return performance

    update(stage='open_run')
    started = False

    def prepared(percent):
        nonlocal started
        # compute() reports 20 after it saves the prepared input.
        if not started and percent == 20:
            started = True
            update(stage='solve')
    from tm1.applications.execution.recovery import compute_prepared_run, resume_run
    primary_error = None
    try:
        if checkpoint_file is None:
            run_kwargs = {} if mid_solve_checkpoint else {'mid_solve_checkpoint': False}
            _, field, performance = compute_prepared_run(case, directory / 'run',
                checkpoint_interval_s=60., control=control, pause_check=pause_check,
                evaluate=evaluate_field, progress_cb=prepared, **run_kwargs)
        else:
            _, field, performance = resume_run(checkpoint_file, directory / 'run',
                checkpoint_interval_s=60., control=control, pause_check=pause_check,
                evaluate=evaluate_field, progress_cb=prepared)
    except BaseException as error:
        primary_error = error
        raise
    finally:
        try:
            update(**_condition_output_paths(directory))
        except Exception as save_error:
            if primary_error is None:
                raise
            primary_error.add_note(f'Could not record native output paths: {save_error}')
            _log.exception('Could not record native condition outputs')
        # Drop the traceback cycle before the next batch member.
        primary_error = None
    return field, performance


_batch_cancel = None
_batch_events = None
_batch_pause = None


@contextmanager
def _terminal_interrupt_held():
    """Hold Ctrl+C in this thread while it starts child processes.

    A terminal sends Ctrl+C to all processes in the group. A new child inherits the
    blocked signal, so it cannot stop before it ignores the signal. This process
    gets the held signal after the start and pauses or cancels the batch.
    Windows has no signal mask; there, each child ignores the signal after its start.
    """
    if not hasattr(signal, 'pthread_sigmask'):
        yield
        return
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


def _init_condition_worker(cancel, events, pause):
    # A terminal sends Ctrl+C to all processes in the group. The parent owns the
    # pause and the cancellation; it stops this process through the shared events.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    global _batch_cancel, _batch_events, _batch_pause
    _batch_cancel, _batch_events, _batch_pause = cancel, events, pause


def _run_native_condition(index, case_file, directory, library, threads, checkpoint_file=None,
                          mid_solve_checkpoint=True):
    import os
    from tm1.file_io.case_io import load_case
    from tm1.data_types.portable_data import mutable_data

    directory = Path(directory)
    changes = dict(worker_pid=os.getpid(), cpu_threads=threads)
    def update(**values):
        changes.update(values)
        _batch_events.put((index, 'update', values))
    def callback(name):
        return lambda *args: _batch_events.put((index, name, args))
    tables = directory.parent / 'workers' / str(os.getpid()) / 'tables'
    tables.mkdir(parents=True, exist_ok=True)
    control = RunControl(backend='cpp', native_library=library,
        native_table_directory=str(tables), cpu_threads=threads,
        cancel_check=_batch_cancel.is_set, progress=callback('progress'),
        iteration=callback('iteration'), outer_iteration=callback('outer_iteration'),
        residual=callback('residual'))
    try:
        control.check_cancelled()
        register_runtime_snapshot(library)
        case = load_case(case_file)
        config = ComputeConfig.from_dict(mutable_data(case.config_snapshot), prepared_grid=True)
        solve_kwargs = {} if mid_solve_checkpoint else {'mid_solve_checkpoint': False}
        _solve_condition(case, config, directory, control, update, checkpoint_file, _batch_pause.is_set,
                         **solve_kwargs)
        changes.update(status='computed', reason=None)
    except PausedRun as error:
        changes.update(status='paused', reason=str(error), pause_notes=getattr(error, '__notes__', []))
    except CancelledError as error:
        changes.update(status='cancelled', reason='\n'.join((str(error), *getattr(error, '__notes__', ()))))
    except Exception as error:
        if _failed_condition(changes, error, populate_evidence=False):
            raise
    return changes


def condition_worker_count(workers: int | None, count: int, control: RunControl) -> int:
    """Limit the worker count to the number of conditions and the native CPU budget.

    With ``workers=None``, request one worker per two CPU slots, up to four workers.
    A single CPU slot supports one worker.
    """
    budget = control.native_cpu_threads()
    if workers is None:
        workers = min(4, max(1, budget // 2))
    if type(workers) is not int or workers < 1:
        raise ValueError('workers must be a positive integer or None')
    return min(workers, count, budget)


def evaluate_condition_batch(
    conditions: Sequence[ConditionInput], *, output_dir: str | Path,
    baseline: Sequence[ConditionResult] | None = None,
    control: RunControl = RunControl(), workers: int | None = None,
    allow_nu_re_extrapolation: bool = False, allow_low_re_corners: bool = False,
    max_low_re_heat_share: float = DEFAULT_MAX_LOW_RE_HEAT_SHARE,
    allow_df_speed_admission: bool = False,
    allow_calibration_transfer: bool = False,
) -> dict:
    """Run one design's fixed conditions and keep each member's evidence.

    Each input is ``(condition_id, config, mass_flow_A_kg_s, mass_flow_B_kg_s)``.
    Use the same design and fixed condition list for every comparison. The
    common result qualification includes the original model bounds. A
    ``completed`` batch does not establish experimental accuracy. Total input mass
    flows retain kg/s; 2D native metrics retain their per-unit-depth units.

    A new output directory is required. Every requested member appears in
    ``batch.json``, including failures and conditions not run after cancellation.
    Native results and metrics are saved before rejecting unconverged results.
    Ordinary condition failures do not discard later conditions; cancellation
    persists the current record and propagates ``CancelledError``. Only a fully
    completed batch with a supplied baseline can produce aggregate objectives.
    Native runs save checkpoints at safe boundaries with a 60-second interval.
    ``workers=None`` selects up to four native processes within the CPU limit.
    Automatic allocation keeps at least two CPU slots per worker when available.
    Set ``workers=1`` for serial execution.
    Explicit Nu Re extrapolation permits only air/water Nu range failures.
    The batch keeps the strict qualification and the accepted range evidence.
    Callbacks run in the parent. The return value adds
    in-memory ``results`` to the JSON record in the requested order.
    """
    return _evaluate_condition_batch(conditions, output_dir=output_dir, baseline=baseline,
                                     control=control, collect_fields=True, workers=workers,
                                     allow_nu_re_extrapolation=allow_nu_re_extrapolation,
                                     allow_low_re_corners=allow_low_re_corners,
                                     max_low_re_heat_share=max_low_re_heat_share,
                                     allow_df_speed_admission=allow_df_speed_admission,
                                     allow_calibration_transfer=allow_calibration_transfer)


def saved_condition_config(row: dict, *, prepared_grid: bool = False) -> ComputeConfig:
    """Read a saved condition with the prescribed mass flow for each inlet.

    Use ``prepared_grid=True`` to read settings for a grid that was already prepared.
    Preparation validates the resolved inlet speeds.
    """
    data = deepcopy(row['config'])
    for side in 'AB':
        data['fluid_'+side]['mass_flow_kg_s'] = row[f'mass_flow_{side}_kg_s']
    return ComputeConfig.from_dict(data, prepared_grid=prepared_grid)


def resume_condition_batch(batch_file, *, output_dir, control=RunControl(backend='cpp'), workers=None):
    """Keep completed members and continue saved native states in a new batch."""
    from tm1.file_io.result_io import load_result
    from tm1.file_io.metrics_io import load_metrics

    path = Path(batch_file).resolve(strict=True)
    destination = Path(output_dir).resolve()
    if any(parent.exists() and parent.samefile(path.parent)
           for parent in (destination, *destination.parents)):
        raise ValueError('the recovery directory must be outside the saved batch')
    record = json.loads(path.read_text(encoding='utf-8'))
    if record.get('format') != 'condition_batch_v1' or record.get('backend') != 'cpp':
        raise ValueError('batch recovery requires a saved native condition batch')
    inputs = json.loads((path.parent / 'batch-input.json').read_text(encoding='utf-8'))
    conditions = [(row['condition_id'], saved_condition_config(row, prepared_grid=True),
                   row['mass_flow_A_kg_s'], row['mass_flow_B_kg_s']) for row in inputs]
    if [row[0] for row in conditions] != [row['condition_id'] for row in record['conditions']]:
        raise ValueError('saved batch input and condition membership differ')
    baseline = None
    if record.get('baseline_files') is not None:
        baseline = [(row['condition_id'], load_result(path.parent / row['result_file']),
                     load_metrics(path.parent / row['metrics_file'])) for row in record['baseline_files']]
    return _evaluate_condition_batch(conditions, output_dir=output_dir, baseline=baseline,
        control=control, collect_fields=True, workers=workers, resume_from=(path.parent, record),
        allow_nu_re_extrapolation=record.get('allow_nu_re_extrapolation', False),
        allow_low_re_corners=record.get('allow_low_re_corners', False),
        max_low_re_heat_share=record.get('max_low_re_heat_share', DEFAULT_MAX_LOW_RE_HEAT_SHARE),
        allow_df_speed_admission=record.get('allow_df_speed_admission', False),
        allow_calibration_transfer=record.get('allow_calibration_transfer', False))


def evaluate_compact_condition_batch(
    conditions: Sequence[ConditionInput], *, output_dir: str | Path,
    baseline: dict[str, dict] | None = None, control: RunControl = RunControl(),
    workers: int | None = None, on_update=None, pause_check=None,
    allow_nu_re_extrapolation: bool = False, resume_saved: bool = False,
    allow_low_re_corners: bool = False, max_low_re_heat_share: float = DEFAULT_MAX_LOW_RE_HEAT_SHARE,
    allow_df_speed_admission: bool = False, allow_calibration_transfer: bool = False,
    mid_solve_checkpoint: bool = True,
    low_re_eligibility_cap: float = MAX_APPROVED_LOW_RE_HEAT_SHARE,
    include_low_re_margin: bool = False,
    collect_water_subcooling_margin: bool = False,
) -> dict:
    """Run or continue one batch and return compact member summaries.

    The inputs, checks and saved files are those of ``evaluate_condition_batch``.
    The return value adds ``summaries`` instead of in-memory fields. Each summary
    keeps the case and result IDs, the saved result path, the evaluated metrics,
    the resolved configuration and the acceptance record. The batch releases each
    field before the next member starts. ``baseline`` is the ``summaries`` value of
    an earlier compact batch. ``on_update`` receives the condition statuses after
    each change. If ``pause_check`` returns true, the batch saves ``batch.json``
    and raises ``PausedRun``.

    If ``resume_saved`` is true and ``output_dir`` contains a ``batch.json``,
    continue that record in place. The saved inputs, member identities and Nu Re
    policy must agree with the request. Completed members are checked and reused.
    Failed members keep their saved evidence and do not run again. Other members
    continue from a saved checkpoint or prepared case. A member without either
    file starts a new preparation. If ``output_dir`` has no ``batch.json``, the
    call starts a new batch.
    """
    # The record keeps this path as ``resumed_from``.
    root = Path(output_dir).resolve()
    recovery = {}
    if resume_saved and (root / 'batch.json').exists():
        record = json.loads((root / 'batch.json').read_text(encoding='utf-8'))
        recovery = dict(resume_from=(root, record), keep_failed=True)
    return _evaluate_condition_batch(conditions, output_dir=root, baseline=baseline,
        control=control, workers=workers, on_update=on_update, pause_check=pause_check,
        allow_nu_re_extrapolation=allow_nu_re_extrapolation, allow_low_re_corners=allow_low_re_corners,
        max_low_re_heat_share=max_low_re_heat_share,
        allow_df_speed_admission=allow_df_speed_admission,
        allow_calibration_transfer=allow_calibration_transfer,
        mid_solve_checkpoint=mid_solve_checkpoint,
        low_re_eligibility_cap=low_re_eligibility_cap,
        include_low_re_margin=include_low_re_margin,
        collect_water_subcooling_margin=collect_water_subcooling_margin, **recovery)


def _check_saved_condition(case, config, flow_a, flow_b, case_id, *, saved_config=None):
    from tm1.data_types.portable_data import mutable_data

    if case.case_id != case_id:
        raise ValueError('saved condition and prepared-case identity differ')
    resolved = mutable_data(case.config_snapshot)
    retired = resolved['flags'].pop('wall_refine_3d', False)
    expected = False if saved_config is None else saved_config['flags'].get('wall_refine_3d', False)
    if type(retired) is not bool or retired is not expected:
        raise ValueError('saved condition grid setting differs from its prepared input')
    requested = config.to_dict()
    for side, target in (('A', flow_a), ('B', flow_b)):
        fluid = 'fluid_'+side
        requested[fluid]['u_mps'] = resolved[fluid]['u_mps']
        requested[fluid]['mass_flow_kg_s'] = None
        actual = case.parameters['u_'+side] * total_inlet_mass_capacity(
            case.design_fields, case.parameters, case.grid, side)
        if not np.isclose(actual, target, rtol=1e-12, atol=0.):
            raise ValueError(f'saved condition mass flow {side} differs')
    if requested != resolved:
        raise ValueError('saved condition configuration differs from its prepared input')


def _evaluate_condition_batch(conditions, *, output_dir, baseline=None,
                              control=RunControl(), collect_fields=False, workers=None, resume_from=None,
                              on_update=None, pause_check=None, keep_failed=False,
                              allow_nu_re_extrapolation=False, allow_low_re_corners=False,
                              max_low_re_heat_share=DEFAULT_MAX_LOW_RE_HEAT_SHARE,
                              allow_df_speed_admission=False, allow_calibration_transfer=False,
                              mid_solve_checkpoint=True,
                              low_re_eligibility_cap=MAX_APPROVED_LOW_RE_HEAT_SHARE,
                              include_low_re_margin=False,
                              collect_water_subcooling_margin=False):
    """Run the batch for the public entries that select fields or compact summaries."""
    if type(mid_solve_checkpoint) is not bool:
        raise ValueError('mid_solve_checkpoint must be a boolean')
    if type(include_low_re_margin) is not bool:
        raise ValueError('include_low_re_margin must be a boolean')
    if type(collect_water_subcooling_margin) is not bool:
        raise ValueError('collect_water_subcooling_margin must be a boolean')
    if (isinstance(low_re_eligibility_cap, bool)
            or not isinstance(low_re_eligibility_cap, (int, float))
            or not isfinite(low_re_eligibility_cap)
            or not 0.0 <= float(low_re_eligibility_cap) <= 1.0):
        raise ValueError('low_re_eligibility_cap must be a fraction from 0 to 1')
    low_re_eligibility_cap = float(low_re_eligibility_cap)
    from tm1.file_io.case_io import load_case, save_case
    from tm1.file_io.result_io import load_result, save_result
    from tm1.file_io.metrics_io import load_metrics, save_metrics
    import shutil
    from tm1.file_io.text_file import write_text

    from tm1.run_control.module_ports import resolve_control
    control = resolve_control(control)

    if type(allow_nu_re_extrapolation) is not bool:
        raise ValueError('allow_nu_re_extrapolation must be a boolean')
    corner_policy = research_admission_settings(
        allow_low_re_corners, max_low_re_heat_share,
        allow_df_speed_admission=allow_df_speed_admission,
        allow_calibration_transfer=allow_calibration_transfer,
    )
    corner_limit = max_low_re_heat_share if allow_low_re_corners else None
    inputs = tuple(conditions)
    ids = tuple(row[0] for row in inputs)
    if (not ids or any(not isinstance(item, str) or not item for item in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('conditions require unique, nonempty condition IDs')
    worker_count = condition_worker_count(workers, len(inputs), control)
    for condition_id, config, flow_a, flow_b in inputs:
        if not isinstance(config, ComputeConfig):
            raise TypeError(f'condition {condition_id}: config must be ComputeConfig')
        validate_inlet_temperatures(condition_id, config.fluid_A.T_in_K, config.fluid_B.T_in_K)
        if not all(isfinite(value) and value > 0 for value in (flow_a, flow_b)):
            raise ValueError(f'condition {condition_id}: mass flows must be finite and positive')
    frozen_keys = ('geometry', 'zones', 'bc_A', 'bc_B', 'flags', 'solver', 'df_mode',
                   'sco2_nu', 'envelope_mode', 'extrap')
    first = asdict(inputs[0][1])
    for condition_id, config, _, _ in inputs[1:]:
        current = asdict(config)
        if (any(current[key] != first[key] for key in frozen_keys)
                or any(current['fluid_' + s]['type'] != first['fluid_' + s]['type'] for s in 'AB')):
            raise ValueError(f'condition {condition_id}: design and evaluation settings must be fixed')
    reference = {}
    references = {}
    reference_metrics = {}
    if baseline is not None:
        if collect_fields:
            reference = _condition_metrics(baseline, ids, 'baseline', qualify=False)
            references = {name: field for name, field, _ in baseline}
            identities = {name: dict(case_id=field.case_id, result_id=field.result_id)
                          for name, field, _ in baseline}
        else:
            if set(baseline) != set(ids):
                raise ValueError('baseline: condition membership mismatch')
            reference = {name: row['performance'] for name, row in baseline.items()}
            identities = {name: dict(case_id=row['case_id'], result_id=row['result_id'])
                          for name, row in baseline.items()}
        reference_metrics = {name: dict(**identities[name], metrics_id=performance.result_id,
            metrics={key: asdict(performance.metrics[key]) for key in _METRICS})
            for name, performance in reference.items()}

    if resume_from is not None:
        source_root, source_record = resume_from
        source_root = Path(source_root).resolve()
        if (source_record.get('allow_nu_re_extrapolation', False) != allow_nu_re_extrapolation
                or source_record.get('allow_low_re_corners', False) != allow_low_re_corners
                or source_record.get('max_low_re_heat_share', DEFAULT_MAX_LOW_RE_HEAT_SHARE) != max_low_re_heat_share
                or source_record.get('allow_df_speed_admission', False) != allow_df_speed_admission
                or source_record.get('allow_calibration_transfer', False) != allow_calibration_transfer):
            raise ValueError('saved batch Nu Re acceptance differs from the requested policy')
        source_inputs = json.loads((source_root / 'batch-input.json').read_text(encoding='utf-8'))
        if (source_record.get('format') != 'condition_batch_v1' or source_record.get('backend') != 'cpp'
                or tuple(row['condition_id'] for row in source_record['conditions']) != ids
                or tuple(row['condition_id'] for row in source_inputs) != ids):
            raise ValueError('saved batch input and condition membership differ')
        for (_, config, a, b), saved in zip(inputs, source_inputs):
            requested = config.to_dict()
            archived = saved_condition_config(saved, prepared_grid=True).to_dict()
            for settings in (requested, archived):
                for side in 'AB':
                    settings['fluid_'+side].update(u_mps=None, mass_flow_kg_s=None)
            if (requested != archived or a != saved['mass_flow_A_kg_s']
                    or b != saved['mass_flow_B_kg_s']):
                raise ValueError('saved batch inputs differ from the requested conditions')
        for row in source_record['conditions']:
            for key in ('directory', 'case_file', 'result_file', 'metrics_file', 'checkpoint_file'):
                if row.get(key) is not None:
                    (source_root / row[key]).resolve().relative_to(source_root)
            if collect_water_subcooling_margin:
                row_status = row.get('status')
                cid_s = row['condition_id']
                if row_status in ('completed', 'failed'):
                    validate_condition_water_subcooling_margin(
                        row, f'saved batch condition {cid_s!r}', require_present=True,
                    )
                elif 'water_subcooling_margin' in row:
                    validate_condition_water_subcooling_margin(
                        row, f'saved batch condition {cid_s!r}', require_present=False,
                    )
    root = Path(output_dir).resolve()
    # Search recovery first copies the complete archive to a new task directory.
    retained = resume_from is not None and source_root == root
    root.mkdir(parents=True, exist_ok=retained)
    batch_id = str(uuid4())
    history = [dict(condition_id=condition_id, directory=f'condition_{index:03d}',
                    case_id=f'{batch_id}:{condition_id}', status='not_run', stage=None,
                    reason=None, case_file=None, result_file=None, metrics_file=None, qualification=None,
                    recovery_mode='new',
                    baseline=reference_metrics.get(condition_id),
                    mass_flow_A_kg_s=flow_a, mass_flow_B_kg_s=flow_b)
               for index, (condition_id, _, flow_a, flow_b) in enumerate(inputs, 1)]
    if resume_from is not None:
        for row, previous in zip(history, source_record['conditions']):
            if retained:
                row.update(previous)
            else:
                row['case_id'] = previous['case_id']
    worker_threads = max(1, control.native_cpu_threads() // worker_count)
    record = dict(format='condition_batch_v1', batch_id=batch_id, backend=control.backend, status='running', reason=None,
                  conditions=history, objectives=None, workers=worker_count,
                  native_cpu_budget=control.native_cpu_threads(),
                  allow_nu_re_extrapolation=allow_nu_re_extrapolation, **corner_policy,
                  resumed_from=str(resume_from[0]) if resume_from is not None else None)
    results = []
    summaries = {}
    design = {}

    def check_stop():
        control.check_cancelled()
        if pause_check is not None and pause_check():
            raise PausedRun(root / 'batch.json')

    def notify():
        if on_update is not None:
            on_update([{key: row[key] for key in ('condition_id', 'status', 'stage', 'reason')}
                       for row in history])

    def publish(primary_error=None):
        if collect_water_subcooling_margin:
            for item in history:
                if item.get('status') == 'failed' and 'water_subcooling_margin' not in item:
                    item['water_subcooling_margin'] = {'A': None, 'B': None}
        try:
            write_text(root / 'batch.json',
                       json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
        except Exception as save_error:
            if primary_error is None:
                raise
            primary_error.add_note(f'Could not save {root / "batch.json"}: {save_error!r}')
            _log.exception('Could not save condition batch checkpoint')
            raise primary_error
        try:
            notify()
        except Exception as callback_error:
            if primary_error is None:
                raise
            primary_error.add_note(f'Condition update failed: {callback_error}')
            raise primary_error

    def check_baseline(condition_id, case, flow_a, flow_b, row):
        if baseline is not None:
            row['stage'] = 'comparison'
            notify()
            if collect_fields:
                _condition_metrics([(condition_id, references[condition_id], reference[condition_id])],
                                   (condition_id,), 'baseline',
                                   allow_nu_re_extrapolation=allow_nu_re_extrapolation, corner_limit=corner_limit,
                                   allow_df_speed_admission=allow_df_speed_admission,
                                   allow_calibration_transfer=allow_calibration_transfer)
                _check_baseline_case(references[condition_id], case, flow_a, flow_b)
            else:
                row['stage'] = 'read_baseline'
                baseline_field = load_result(baseline[condition_id]['result_file'])
                if baseline_field.result_id != reference[condition_id].source_result_id:
                    raise ValueError('baseline performance source does not match the saved field result')
                row['stage'] = 'comparison'
                _condition_metrics([(condition_id, baseline_field, reference[condition_id])],
                                   (condition_id,), 'baseline',
                                   allow_nu_re_extrapolation=allow_nu_re_extrapolation, corner_limit=corner_limit,
                                   allow_df_speed_admission=allow_df_speed_admission,
                                   allow_calibration_transfer=allow_calibration_transfer)
                _check_baseline_case(baseline_field, case, flow_a, flow_b)
                del baseline_field

    def prepare_condition(condition, row, directory):
        condition_id, config, flow_a, flow_b = condition
        check_stop()
        if retained and directory.exists():
            suffix = 1
            while directory.with_name(f'{directory.name}_resume_{suffix:03d}').exists():
                suffix += 1
            directory = directory.with_name(f'{directory.name}_resume_{suffix:03d}')
            row['directory'] = directory.name
        directory.mkdir()
        write_text(directory / 'input.json', json.dumps(config.to_dict(),
            ensure_ascii=False, allow_nan=False, indent=2) + '\n')
        row['stage'] = 'prepare'
        notify()
        check_stop()
        case = None
        if resume_from is not None:
            row['stage'] = 'read_case'
            saved_input = next(item for item in source_inputs if item['condition_id'] == condition_id)
            previous = next(item for item in source_record['conditions'] if item['condition_id'] == condition_id)
            row.pop('resume_checkpoint', None)
            checkpoint = source_root / (previous.get('checkpoint_file')
                or f"{previous['directory']}/run/checkpoint.h5")
            if checkpoint.is_file():
                from tm1.applications.execution.recovery import read_run_checkpoint
                _, case, _ = read_run_checkpoint(checkpoint)
                row['resume_checkpoint'] = str(checkpoint)
                row['recovery_mode'] = 'checkpoint'
            elif previous['case_file'] is not None:
                case = load_case(source_root / previous['case_file'])
                row['recovery_mode'] = 'prepared_restart'
            if case is not None:
                _check_saved_condition(case, config, flow_a, flow_b, row['case_id'],
                                       saved_config=saved_input['config'])
            elif saved_input['config']['flags'].get('wall_refine_3d') is True:
                row['stage'] = 'prepare'
                raise ValueError('wall_refine_3d is retired; this condition needs a saved grid or archived source version')
        if case is None:
            row['stage'] = 'prepare'
            case = prepare_fixed_mass_flow_case(config, mass_flow_A_kg_s=flow_a,
                mass_flow_B_kg_s=flow_b, case_id=row['case_id'])
        row['stage'] = 'save_case'
        row.update(_prepared_df_evidence(case, config))
        notify()
        save_case(case, directory / 'case.yaml')
        row['case_file'] = f"{row['directory']}/case.yaml"
        publish()
        check_baseline(condition_id, case, flow_a, flow_b, row)
        check_stop()
        return case, directory

    def run_condition(index, condition, row, directory):
        condition_id, config, _, _ = condition
        case, directory = prepare_condition(condition, row, directory)
        check_stop()
        progress = (None if control.progress is None else
                    lambda percent, i=index: control.report_progress(
                        int(100 * (i + percent / 100) / len(inputs))))
        def update(**changes):
            row.update(changes)
            publish()
        solve_kwargs = {} if mid_solve_checkpoint else {'mid_solve_checkpoint': False}
        field, performance = _solve_condition(case, config, directory,
            replace(control, progress=progress), update, row.get('resume_checkpoint'), pause_check,
            **solve_kwargs)
        finish_condition(condition_id, case, row, field, performance)

    def finish_condition(condition_id, case, row, field, performance):
        result = (condition_id, field, performance)
        if collect_fields:
            results.append(result)
        row['stage'] = 'qualification'
        notify()
        row['qualification'] = _json_safe(performance.qualification)
        acceptances = {}
        qualifications = {}
        try:
            design.update(_condition_metrics([result], (condition_id,), 'candidate',
                allow_nu_re_extrapolation=allow_nu_re_extrapolation,
                acceptances=acceptances, qualifications=qualifications, corner_limit=corner_limit,
                allow_df_speed_admission=allow_df_speed_admission,
                allow_calibration_transfer=allow_calibration_transfer,
                include_low_re_margin=include_low_re_margin))
        finally:
            if condition_id in qualifications:
                row['qualification'] = _json_safe(qualifications[condition_id])
            if condition_id in acceptances:
                row['acceptance'] = _json_safe(acceptances[condition_id])
            # Extract full eligibility, scope, claims, df_application, and optional water margin before field release.
            row.update(_field_evidence_before_release(
                field,
                row['qualification'],
                row.get('acceptance'),
                fallback_df_application=row.get('df_application'),
                fallback_df_mode=row.get('df_mode'),
                low_re_eligibility_cap=low_re_eligibility_cap,
                include_low_re_margin=include_low_re_margin,
                collect_water_subcooling_margin=collect_water_subcooling_margin,
            ))
        if not collect_fields:
            summary_row = dict(case_id=case.case_id, result_id=field.result_id,
                result_file=root / row['result_file'], performance=performance,
                config_snapshot=case.config_snapshot, acceptance=row['acceptance'],
                qualification=row['qualification'], claims=row['claims'],
                eligibility=row['eligibility'], scope=row['scope'],
                df_application=row['df_application'], df_metadata=row['df_metadata'],
                drag_sources=row['drag_sources'])
            if collect_water_subcooling_margin:
                summary_row['water_subcooling_margin'] = row.get('water_subcooling_margin')
            summaries[condition_id] = summary_row
        row.update(status='completed', reason=None)

    def run_parallel():
        from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
        from concurrent.futures.process import BrokenProcessPool
        from multiprocessing import get_context
        from queue import Empty
        from tm1.file_io.case_io import load_case
        from tm1.file_io.metrics_io import load_metrics

        def finish_saved(index, row):
            row['stage'] = 'read_result'
            case = load_case(root / row['case_file'])
            field = load_result(root / row['result_file'])
            performance = load_metrics(root / row['metrics_file'])
            finish_condition(inputs[index][0], case, row, field, performance)

        context = get_context('spawn')
        with _terminal_interrupt_held():
            started = context.Manager()
        with started as manager:
            cancel, events, pause = manager.Event(), manager.Queue(), manager.Event()
            pool = ProcessPoolExecutor(max_workers=worker_count, mp_context=context,
                initializer=_init_condition_worker, initargs=(cancel, events, pause))
            pending, next_index = {}, 0
            progress = [0] * len(inputs)
            error = None
            try:
                while pending or (next_index < len(inputs) and error is None):
                    if error is None or isinstance(error, PausedRun):
                        try:
                            control.check_cancelled()
                            if error is None and pause_check is not None and pause_check():
                                error = PausedRun(root / 'batch.json')
                                pause.set()
                        except BaseException as caught:
                            error = caught
                            cancel.set()
                    while error is None and len(pending) < worker_count and next_index < len(inputs):
                        index = next_index
                        next_index += 1
                        row = history[index]
                        if row['status'] in ('completed', 'failed'):
                            progress[index] = 100
                            continue
                        row.update(status='running', stage='input')
                        publish()
                        try:
                            case, _ = prepare_condition(inputs[index], row, root / row['directory'])
                            del case
                            check_stop()
                            with _terminal_interrupt_held():
                                submit_args = (
                                    index,
                                    str(root / row['case_file']),
                                    str(root / row['directory']),
                                    control.native_library,
                                    worker_threads,
                                    row.get('resume_checkpoint'),
                                )
                                if not mid_solve_checkpoint:
                                    submit_args = (*submit_args, False)
                                future = pool.submit(_run_native_condition, *submit_args)
                            pending[future] = index
                            # CPython's submit() can wake the manager before it registers a new worker.
                            # Wake the manager again so its wait includes the new worker's sentinel.
                            with pool._shutdown_lock:
                                pool._executor_manager_thread_wakeup.wakeup()
                        except PausedRun as caught:
                            row.update(status='paused', reason=str(caught))
                            error = caught
                            pause.set()
                        except CancelledError as caught:
                            row.update(status='cancelled', reason=str(caught))
                            error = caught
                            cancel.set()
                        except Exception as caught:
                            fatal = _failed_condition(row, caught)
                            progress[index] = 100
                            if fatal or isinstance(caught, BrokenProcessPool):
                                error = caught
                                cancel.set()
                        publish()
                    if not pending:
                        continue
                    done, _ = wait(pending, timeout=.1, return_when=FIRST_COMPLETED)
                    changed = False
                    while True:
                        try:
                            index, name, values = events.get_nowait()
                        except Empty:
                            break
                        if name == 'update':
                            history[index].update(values)
                            changed = True
                        elif error is None:
                            try:
                                if name == 'progress':
                                    progress[index] = max(progress[index], values[0])
                                    control.report_progress(int(sum(progress) / len(inputs)))
                                else:
                                    callback = getattr(control, name)
                                    if callback is not None:
                                        callback(*values)
                            except BaseException as caught:
                                error = caught
                                cancel.set()
                    if changed:
                        publish()
                    for future in done:
                        index = pending.pop(future)
                        row = history[index]
                        worker_returned = False
                        try:
                            row.update(future.result())
                            worker_returned = True
                            if row['status'] == 'computed':
                                finish_saved(index, row)
                            elif row['status'] == 'failed':
                                _ensure_failed_evidence(row)
                            elif row['status'] == 'paused':
                                if error is None:
                                    error = PausedRun(root / 'batch.json')
                                    pause.set()
                                for note in row['pause_notes']:
                                    error.add_note(f'{row["condition_id"]}: {note}')
                            elif row['status'] == 'cancelled' and error is None:
                                error = CancelledError(row['reason'])
                                cancel.set()
                        except Exception as caught:
                            row.update(_condition_output_paths(root / row['directory']))
                            fatal = _failed_condition(row, caught)
                            if fatal or not worker_returned:
                                if error is None or isinstance(error, (PausedRun, CancelledError)):
                                    error = caught
                                cancel.set()
                        progress[index] = 100
                        publish()
                    if error is None:
                        try:
                            control.report_progress(int(sum(progress) / len(inputs)))
                        except BaseException as caught:
                            error = caught
                            cancel.set()
                if isinstance(error, PausedRun):
                    try:
                        control.check_cancelled()
                    except BaseException as caught:
                        for note in getattr(error, '__notes__', ()):
                            caught.add_note(note)
                        error = caught
                if error is not None:
                    raise error
            finally:
                try:
                    cancel.set()
                finally:
                    pool.shutdown(wait=True, cancel_futures=True)

    publish()
    primary_error = None
    try:
        saved_inputs = [dict(condition_id=name, config=config.to_dict(),
            mass_flow_A_kg_s=a, mass_flow_B_kg_s=b) for name, config, a, b in inputs]
        if resume_from is not None:
            for row, previous in zip(saved_inputs, source_inputs):
                # Keep the saved grid identity for later recovery.
                if previous['config']['flags'].get('wall_refine_3d') is True:
                    row['config']['flags']['wall_refine_3d'] = True
        write_text(root / 'batch-input.json', json.dumps(saved_inputs,
            ensure_ascii=False, allow_nan=False, indent=2)+'\n')
        record['baseline_files'] = None
        if baseline is not None:
            record['baseline_files'] = []
            (root / 'references').mkdir(exist_ok=retained)
            for index, name in enumerate(ids):
                field = references[name] if collect_fields else load_result(baseline[name]['result_file'])
                files = dict(condition_id=name, result_file=f'references/{index:03d}.h5',
                             metrics_file=f'references/{index:03d}.json')
                if collect_fields:
                    save_result(field, root / files['result_file'])
                else:
                    copy_snapshot(baseline[name]['result_file'], root / files['result_file'])
                save_metrics(reference[name], root / files['metrics_file'])
                record['baseline_files'].append(files)
                del field
        check_stop()
        if control.native_library is None or not Path(control.native_library).is_absolute():
            raise ValueError('native batches require an absolute native library path')
        library = Path(control.native_library).resolve(strict=True)
        (root / 'runtime').mkdir(exist_ok=retained)
        runtime_file = root / 'runtime' / library.name
        execution_library = retain_runtime(library, runtime_file)
        control = replace(control, native_library=str(execution_library))
        record['native_file'] = 'runtime/'+library.name
        publish()
        if resume_from is not None:
            for condition, row, previous, saved_input in zip(inputs, history, source_record['conditions'], source_inputs):
                if keep_failed and previous['status'] == 'failed':
                    row.update(previous, recovery_mode='failed_copy')
                    source_directory = source_root / previous['directory']
                    if not retained and source_directory.is_dir():
                        shutil.copytree(source_directory, root / row['directory'], copy_function=copy_saved_file)
                    publish()
                    continue
                if previous['status'] != 'completed':
                    continue
                name, config, a, b = condition
                row['stage'] = 'reuse'
                try:
                    case = load_case(source_root / previous['case_file'])
                    _check_saved_condition(case, config, a, b, row['case_id'],
                                           saved_config=saved_input['config'])
                    field = load_result(source_root / previous['result_file'])
                    performance = load_metrics(source_root / previous['metrics_file'])
                    _validate_condition_field(field, case, config)
                    check_baseline(name, case, a, b, row)
                    _condition_metrics([(name, field, performance)], (name,), 'saved',
                        allow_nu_re_extrapolation=allow_nu_re_extrapolation, corner_limit=corner_limit,
                        allow_df_speed_admission=allow_df_speed_admission,
                        allow_calibration_transfer=allow_calibration_transfer,
                        include_low_re_margin=include_low_re_margin)
                    if not retained:
                        shutil.copytree(source_root / previous['directory'], root / row['directory'],
                                        copy_function=copy_saved_file)
                    row.update({key: previous[key] for key in ('case_file', 'result_file', 'metrics_file')})
                    row.update(_condition_output_paths(root / row['directory']))
                    row['reused_from'] = str(source_root / previous['directory'])
                    row['recovery_mode'] = 'completed_copy'
                    row.update(_prepared_df_evidence(case, config))
                    finish_condition(name, case, row, field, performance)
                    del case, field, performance
                except Exception as error:
                    _failed_condition(row, error)
                    raise
                publish()
        if worker_count > 1:
            run_parallel()
        else:
            for index, ((condition_id, config, flow_a, flow_b), row) in enumerate(zip(inputs, history)):
                check_stop()
                if row['status'] in ('completed', 'failed'):
                    continue
                directory = root / row['directory']
                row.update(status='running', stage='input')
                publish()
                condition_error = None
                try:
                    run_condition(index, (condition_id, config, flow_a, flow_b), row, directory)
                except PausedRun as exc:
                    condition_error = exc
                    row.update(status='paused', reason='\n'.join((str(exc), *getattr(exc, '__notes__', ()))))
                    raise
                except CancelledError as exc:
                    condition_error = exc
                    row.update(status='cancelled', reason='\n'.join((str(exc), *getattr(exc, '__notes__', ()))))
                    raise
                except Exception as exc:
                    condition_error = exc
                    if _failed_condition(row, exc):
                        raise
                finally:
                    try:
                        publish(condition_error)
                    finally:
                        # The exception traceback holds the last member's fields.
                        condition_error = None
                control.report_progress(int(100 * (index + 1) / len(inputs)))
        check_stop()
        if any(row['status'] != 'completed' for row in history):
            record.update(status='failed', reason='One or more conditions failed; no aggregate objectives')
        elif baseline is not None:
            try:
                record['objectives'] = _aggregate_metrics(ids, reference, design)
            except ValueError as exc:
                record.update(status='failed', reason=f'Aggregate rejected: {exc}')
            else:
                record['status'] = 'completed'
        else:
            record['status'] = 'completed'
    except (CancelledError, PausedRun) as exc:
        primary_error = exc
        record.update(status='paused' if isinstance(exc, PausedRun) else 'cancelled',
                      reason=str(exc), objectives=None)
        raise
    except Exception as exc:
        primary_error = exc
        record.update(status='failed', reason=f'{type(exc).__name__}: {exc}', objectives=None)
        for row in history:
            if row['status'] == 'running':
                _failed_condition(row, exc)
        raise
    finally:
        try:
            publish(primary_error)
        finally:
            primary_error = None
    if collect_fields:
        order = {name: index for index, name in enumerate(ids)}
        results.sort(key=lambda item: order[item[0]])
    return {**record, **({'results': results} if collect_fields else {'summaries': summaries})}


def _condition_metrics(rows: Sequence[ConditionResult], condition_ids: tuple[str, ...],
                       label: str, *, qualify=True, allow_nu_re_extrapolation=False,
                       acceptances=None, qualifications=None, corner_limit=None,
                       allow_df_speed_admission=False, allow_calibration_transfer=False,
                       include_low_re_margin=False) -> dict[str, PerformanceResult]:
    results = {}
    for condition_id, field, performance in rows:
        prefix = f'{label} condition {condition_id}'
        if condition_id in results:
            raise ValueError(f'{prefix}: duplicate condition')
        if performance.source_result_id != field.result_id:
            raise ValueError(f'{prefix}: performance source does not match field result')
        if (field.run_status.get('execution') != 'completed'
                or field.run_status.get('converged') is not True):
            raise _Unconverged(f'{prefix}: run must be completed and converged')
        dimension = field.grid.get('dimension', field.metadata.get('dimension'))
        for name in _METRICS:
            metric = performance.metrics.get(name)
            if metric is None or metric.status != 'available':
                reason = 'missing metric' if metric is None else metric.reason
                raise ValueError(f'{prefix}: {name} unavailable: {reason}')
            if metric.value is None or not isfinite(metric.value):
                raise ValueError(f'{prefix}: {name} must be finite')
            if (name == 'Q_B' and dimension in (2, 3)
                    and metric.spec.unit != ('W/m' if dimension == 2 else 'W')):
                raise ValueError(f'{prefix}: Q_B unit disagrees with the result dimension')
        if qualify:
            _reject_retired_result_inputs(field, prefix)
            from tm1.postprocess.api import evaluate_qualification
            qualification = evaluate_qualification(field, performance.metrics)
            if qualifications is not None:
                qualifications[condition_id] = qualification
            acceptance = _optimization_acceptance(
                field, qualification, allow_nu_re_extrapolation, corner_limit=corner_limit,
                allow_df_speed_admission=allow_df_speed_admission,
                allow_calibration_transfer=allow_calibration_transfer,
                include_low_re_margin=include_low_re_margin,
            )
            if acceptances is not None:
                acceptances[condition_id] = acceptance
            if not acceptance['passed']:
                fail_reasons = list(qualification['optimization']['reasons'])
                corner_rec = acceptance.get('low_re_corners')
                if not fail_reasons and isinstance(corner_rec, Mapping) and corner_rec.get('reasons'):
                    fail_reasons = [str(r) for r in corner_rec['reasons']]
                raise ValueError(f'{prefix}: optimization qualification failed: '
                                 + '; '.join(fail_reasons))
        results[condition_id] = performance
    if set(results) != set(condition_ids):
        missing = sorted(set(condition_ids) - set(results))
        extra = sorted(set(results) - set(condition_ids))
        raise ValueError(f'{label}: condition membership mismatch; missing={missing}, extra={extra}')
    return results


def aggregate_multi_condition(
    condition_ids: Sequence[str],
    baseline: Sequence[ConditionResult],
    candidate: Sequence[ConditionResult],
) -> dict[str, float]:
    """Compare one design with the fixed uniform baseline at every condition.

    Each row pairs an explicit operating-condition ID with the native field
    result and its evaluated metrics. IDs are independent of design case IDs.
    All requested conditions must occur exactly once on each side. Invalid or
    unavailable runs raise ``ValueError`` instead of contributing a penalty or
    changing the averaging denominator. The common qualification owns result
    optimization permission. Model accuracy can remain unverified for sCO2.
    The caller owns the identity of the fixed baseline design.

    The fixed heat metric is ``-Q_B``: useful B-side heat uptake, preserving
    the Shanghai benchmark objective for CO2/sCO2. Native ``Q_B`` is signed heat loss, so it
    is negated, never made absolute; the generic A-side ``Q`` is not consumed.
    Heat gain is maximized; the independent pressure ratio is minimized. Metric
    definitions and units must match the baseline for each condition. No Pa
    floor, pressure cap, absolute gain, or objective scalarization is applied.
    """
    ids = tuple(condition_ids)
    if not ids or any(not isinstance(item, str) or not item for item in ids):
        raise ValueError('condition_ids must contain nonempty string IDs')
    if len(set(ids)) != len(ids):
        raise ValueError('condition_ids must not contain duplicates')
    reference = _condition_metrics(baseline, ids, 'baseline')
    design = _condition_metrics(candidate, ids, 'candidate')
    return _aggregate_metrics(ids, reference, design)


def _aggregate_metrics(ids, reference, design):
    heat_gains, pressure_ratios = [], []
    for condition_id in ids:
        ratios = {}
        for name in _METRICS:
            base = reference[condition_id].metrics[name]
            current = design[condition_id].metrics[name]
            base_value = -base.value if name == 'Q_B' else base.value
            current_value = -current.value if name == 'Q_B' else current.value
            if base_value <= 0:
                denominator = '-Q_B' if name == 'Q_B' else name
                raise ValueError(f'baseline condition {condition_id}: {denominator} must be positive')
            if ((base.spec.unit, base.spec.definition_version)
                    != (current.spec.unit, current.spec.definition_version)):
                raise ValueError(f'condition {condition_id}: {name} metric definitions differ')
            if base.spec.definition_version != full_metric_version(name):
                raise ValueError(f'condition {condition_id}: re-evaluate native results '
                                 f'before comparing the current {name} definition')
            ratio = current_value / base_value
            if not isfinite(ratio):
                raise ValueError(f'condition {condition_id}: {name} ratio is not finite')
            ratios[name] = ratio
        heat_gains.append(ratios['Q_B'] - 1.0)
        pressure_ratios.append(0.5 * ratios['dP_A'] + 0.5 * ratios['dP_B'])
    scores = {
        'heat_gain_percent': 100.0 * fsum(value / len(ids) for value in heat_gains),
        'pressure_ratio': fsum(value / len(ids) for value in pressure_ratios),
    }
    if not all(isfinite(value) for value in scores.values()):
        raise ValueError('aggregate objectives must be finite')
    return scores
