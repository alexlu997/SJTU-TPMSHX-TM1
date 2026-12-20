from __future__ import annotations
from contextvars import ContextVar
from dataclasses import dataclass, field
import math
import os

import numpy as np
from scipy.optimize import brentq
from tm1.cpp_interface import _native_flow
from tm1.cpp_interface._native_result_checks import final_condition
from tm1.model_configs.model_parameters import load_model_parameters, load_quick_design_parameters
from tm1.physical_models.design_fluids import fluid_props, nu_re_window
from tm1.physical_models.fluid_props import QuickDesignWaterFieldError
from tm1.physical_models.tpms_calc import geometry as tpms_geometry
from tm1.preprocess.quick_design import candidate_drag_basis, pressure_fractions as dP_fracs, resolve_study_drag_basis
from tm1.run_control.cancellation import CancelledError
from tm1.run_control.diagnostics import QuickDesignDragVelocityError, diagnostic_record
from tm1.run_control.module_ports import RunControl
from tm1.run_control.run_warnings import RangeRecord, range_diagnostics, warning_messages, warning_scope
from .forward import forward

_MODEL_PARAMETERS = load_model_parameters()
_AIR_CP_RANGE = tuple(_MODEL_PARAMETERS['air']['cp_temperature_range_K'])
_QUICK_FLUIDS = tuple(n for n in ('air', 'water', 'sco2') if f'{n}_re_range' in _MODEL_PARAMETERS['nu'])
_QUICK_PARAMETERS = load_quick_design_parameters()
K_STEEL, GEOM_N, LTNE_TOL = _QUICK_PARAMETERS['k_s'], _QUICK_PARAMETERS['geometry_resolution'], _QUICK_PARAMETERS['tol']
DP_DEGEN_FRAC = 0.30      # 单侧归一化压损 > 此 = 压降近进口压 → 退化 (超音速/迎风缩崩)
S_MAX = float(os.environ.get("TPMSHX_BUILD_S_MAX", "0.450"))
LX_MAX = float(os.environ.get("TPMSHX_BUILD_LX_MAX", "0.450"))
N_MIN, BISECT_IT, TOL, SIZING_TOL = 4, 28, 1e-4, 1e-4
GOLDEN_IT, S_REFINE_TOL, WATER_SEARCH_EVALS, RHO_S = 10, 0.004, 64, 7900.0
_WATER_SEARCH_CACHE: ContextVar[dict | None] = ContextVar('_water_search_cache', default=None)
_FINAL_REASONS = {
    'quick.not_converged_final': 'not-converged@final', 'quick.nonfinite_final': 'nonfinite@final',
    'quick.outlet_above_target': 'T_out>target@final', 'quick.duty_below_target': 'Q<target@final',
    'quick.pressure_final': 'dP>lim@final',
}
_FINAL_WARNINGS = ('热Re↓外推', '热Re↑外推', '冷Re↓外推', '冷Re↑外推', '热dP退化', '冷dP退化')
_NAN_CASE_FIELDS = {k: math.nan for k in (
    'T_air_out', 'T_cold_out', 'Q_W', 'Q_cold_W', 'dP_hot_frac',
    'dP_hot_pa', 'dP_cold_frac', 'dP_cold_pa', 'Re_hot', 'Re_cold')}

def _water_cache_key(case, topo, l, t, s, arrangement, tgt, k_s, prop_model, height, lo, hi, df_mode):
    return (case.case, case.hot_fluid, case.T_in_h, case.P_in_h, case.mdot_h,
            case.cold_fluid, case.T_in_c, case.P_in_c, case.mdot_c, case.Q, case.dPlim_h, case.dPlim_c, case.dT,
            topo, l, t, s, arrangement, tgt, k_s, prop_model, height, lo, hi, df_mode)

def t_target(case) -> float:
    if case.dT is not None:
        return _native_flow.temperature_target(case.T_in_h, case.dT, None, None, None)
    return _native_flow.temperature_target(case.T_in_h, None, case.Q, case.mdot_h, fluid_props(case.hot_fluid, case.T_in_h, case.P_in_h).cp)

def _resolve_envelope_cap(value: float | None, default: float, name: str) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')
    return float(value)

def _dp_fracs_call(case, topo, l, t, s, Lx, arrangement, height, df_mode):
    return (dP_fracs(case, topo, l, t, s, Lx, arrangement, height=height) if df_mode == 'cfd_smooth'
            else dP_fracs(case, topo, l, t, s, Lx, arrangement, height=height, df_mode=df_mode))

def solve_Lx(case, topo, l, t, s, arrangement, target=None, k_s=K_STEEL, prop_model="const", seed=None,
             height=None, control=None, max_length_m: float | None = None, df_mode: str = "cfd_smooth",
             min_length_m: float | None = None):
    if target is not None and not math.isfinite(target):
        raise ValueError('solve_Lx target must be finite')
    lx_max = _resolve_envelope_cap(max_length_m, LX_MAX, 'max_length_m')
    tgt = target if target is not None else (t_target(case) if case.dT is not None else None)
    evaluation_failed, control, prev = False, control or RunControl(), {"f": seed, "last": None}

    def deficit(result):
        nonlocal evaluation_failed
        value = result.T_out_hot - tgt if tgt is not None else case.Q - result.Q_hot
        if not math.isfinite(value):
            evaluation_failed = True; raise ValueError('solve_Lx residual must be finite')
        return value

    def ev(Lx, tol, *, cold=False):
        nonlocal evaluation_failed
        control.check_cancelled()
        try:
            r = forward(case, topo, l, t, s, Lx, arrangement, init=None if cold else prev["f"],
                        k_s=k_s, prop_model=prop_model, tol=tol, height=height, df_mode=df_mode, control=control)
            deficit(r)  # Includes the final tightened solve, outside brentq.
        except (QuickDesignWaterFieldError, QuickDesignDragVelocityError):
            prev["f"] = None; raise  # An invalid field must never seed another solve.
        except ValueError:
            evaluation_failed = True; raise
        prev["f"], prev["last"] = r.fields, r
        return r

    lo = max(2.0 * l / 1000.0, 1e-3, float(min_length_m) if min_length_m is not None else 0.0)
    hi = lx_max
    if lo > hi:
        return None, None

    def search_water_interval(first_error):
        has_cb = control.progress is not None or control.cancel_check is not None
        cache = None if has_cb else _WATER_SEARCH_CACHE.get()
        key = None if cache is None else _water_cache_key(case, topo, l, t, s, arrangement, tgt, k_s, prop_model, height, lo, hi, df_mode)
        if cache is not None and key in cache:
            control.check_cancelled(); return cache[key]
        fixed_qtol = not has_cb and _QUICK_PARAMETERS['arrangements'].get(arrangement, {}).get('qtol') is not None
        samples, intervals, used, best, last_error = {}, [(lo, hi)], 0, None, first_error

        def sample(length):
            nonlocal used, best, last_error
            used += 1
            try:
                res = ev(length, LTNE_TOL if fixed_qtol else SIZING_TOL, cold=True)
                val = deficit(res)
                if val <= 0 and used < WATER_SEARCH_EVALS:
                    used += 1
                    if not fixed_qtol:
                        res = ev(length, LTNE_TOL, cold=True); val = deficit(res)
                    if val <= 0 and (best is None or length < best[0]):
                        best = (length, res)
                samples[length] = val
            except QuickDesignWaterFieldError as exc:
                last_error, samples[length] = exc, None

        sample(lo); sample(hi)
        while intervals and used < WATER_SEARCH_EVALS:
            a, b = min(intervals, key=lambda iv: (
                0 if samples[iv[0]] is not None and samples[iv[1]] is not None
                else 1 if (samples[iv[0]] is None) != (samples[iv[1]] is None) else 2, -(iv[1] - iv[0])))
            intervals.remove((a, b))
            fa, fb = samples[a], samples[b]
            if (best is not None and a >= best[0]) or b - a <= TOL or (fa is not None and fb is not None and fa > 0 and fb > 0):
                continue
            m = 0.5 * (a + b); sample(m); intervals.extend(((a, m), (m, b)))
        if best is not None:
            if cache is not None:
                cache[key] = best
            return best
        problem = QuickDesignWaterFieldError(
            f'water-state-search-exhausted after {used} cold evaluations in Lx=[{lo:g}, {hi:g}] m; no verified candidate: {last_error}')
        problem.details = dict(condition_id=case.case, cold_evaluations=used, Lx_bounds_m=(lo, hi))
        raise problem from last_error

    try:
        if deficit(ev(hi, SIZING_TOL)) > 0: return None, None
        if deficit(ev(lo, SIZING_TOL)) <= 0: return lo, ev(lo, LTNE_TOL)
        try:
            Lx_root = brentq(lambda Lx: deficit(ev(Lx, SIZING_TOL)), lo, hi, xtol=TOL, maxiter=BISECT_IT)
        except QuickDesignWaterFieldError: raise
        except ValueError:
            if evaluation_failed: raise  # Invalid evaluations are not SciPy's changed-bracket condition.
            a, b = lo, hi
            for _ in range(BISECT_IT):
                m = 0.5 * (a + b); a, b = (m, b) if deficit(ev(m, SIZING_TOL)) > 0 else (a, m)
            Lx_root = b
        Lx_root = min(Lx_root + TOL, hi)
        return Lx_root, ev(Lx_root, LTNE_TOL)
    except QuickDesignWaterFieldError as exc:
        return search_water_interval(exc)

@dataclass
class Design:
    feasible: bool
    topo: str = ""; l: float = 0.0; t: float = 0.0
    s: float = 0.0; Lx: float = 0.0; arrangement: str = "cross"
    V: float = 0.0; weight: float = 0.0
    dP_hot_max: float = 0.0; dP_cold_max: float = 0.0
    T_out_hot_max: float = 0.0; reason: str = ""
    percase: list = field(default_factory=list)   # 每工况明细 @ 定尺几何 (供工况明细表)
    height: float = 0.0; Re_hot_max: float = 0.0; Re_cold_max: float = 0.0
    validity: str = ""; code: str | None = None; details: tuple = ()

def _with_drag_basis(design: Design, drag_basis: dict | None) -> Design:
    if drag_basis is not None:
        design.drag_basis = drag_basis
    return design
def _candidate(topo, l, t, phase, stage, **ev): return dict(phase=phase, stage=stage, topology=topo, L_cell_mm=l, t_wall_mm=t, **ev)
def _target_kind(case): return 'outlet_temperature' if case.dT is not None else 'duty'
def _rejected(topo, l, t, arrangement, record, *, drag_basis=None):
    return _with_drag_basis(Design(False, topo, l, t, arrangement=arrangement, reason=record['message'],
                                   code=record['code'], details=(record,)), drag_basis)
def _warning_records(records, typed_records, condition_id):
    ranges = range_diagnostics({k: v for k, v in records.items() if isinstance(v, RangeRecord)}, 'quick_design')
    return tuple(dict(row, details=dict(row['details'], condition_id=condition_id))
                 for row in (*ranges, *typed_records) if row['details']['severity'] == 'warning')
def _cool_proxy(case) -> float:
    tgt = t_target(case) if _native_flow.cooling_proxy_needs_target(case.T_in_h, case.T_in_c) else 0.
    return _native_flow.cooling_proxy(case.T_in_h, case.T_in_c, tgt, case.mdot_h)
def _larger(cur, ratio, case, frac):
    return (ratio, case, frac) if (ratio > cur[0] or (cur[1] is None and ratio == cur[0])) else cur
def _velocity_window_record(topo, l, t, phase, stage, case, exc, **extra):
    return diagnostic_record('quick.df_velocity_window', f'df-velocity-window: {exc}',
                             _candidate(topo, l, t, phase, stage, condition_id=case.case, **exc.details, **extra))
def _step_bound(cur, limit, cand, upward: bool):
    nxt = (min(limit, cand) if cand > cur else min(limit, math.nextafter(cur, limit))) if upward else (
           max(limit, cand) if cand < cur else max(limit, math.nextafter(cur, limit)))
    return nxt if (nxt > cur if upward else nxt < cur) else None

def _final_evidence(code, result, case, target, exceeded, nonfinite):
    if code == 'quick.not_converged_final':
        b, = (row['details'] for row in result.diagnostic_records if row['code'] == 'quick.thermal_budget')
        return dict(stop=b['stop'], iterations=b['iterations'], **{'pass': b['pass']})
    if code == 'quick.nonfinite_final': return dict(metric_names=nonfinite)
    if code == 'quick.outlet_above_target': return dict(T_out_hot_K=result.T_out_hot, T_target_K=target['K'])
    if code == 'quick.duty_below_target': return dict(Q_W=result.Q_hot, Q_target_W=case.Q)
    return dict(limiting_sides=tuple(s for s, flag in zip('AB', exceeded) if flag),
                dP_hot_frac=result.dP_hot_frac, dP_cold_frac=result.dP_cold_frac,
                dP_hot_limit_frac=case.dPlim_h, dP_cold_limit_frac=case.dPlim_c)

def _maxnorm_dP_sides(cases, topo, l, t, s, Lx, arrangement, height=None, df_mode: str = "cfd_smooth") -> tuple[tuple, tuple]:
    hot = cold = (0.0, None, None)
    for c in cases:
        dh, dc = _dp_fracs_call(c, topo, l, t, s, Lx, arrangement, height, df_mode)
        hot, cold = _larger(hot, dh / c.dPlim_h, c, dh), _larger(cold, dc / c.dPlim_c, c, dc)
    return hot, cold

def _pressure_evidence(Lx, hot, cold):
    ev = dict(Lx_m=Lx, limiting_sides=tuple(s for s, (r, _, _) in zip('AB', (hot, cold)) if r > 1.0))
    for name, (_, c, frac) in (('hot', hot), ('cold', cold)):
        if c is not None:
            ev.update({f'dP_{name}_frac': frac, f'dP_{name}_limit_frac': c.dPlim_h if name == 'hot' else c.dPlim_c, f'{name}_condition_id': c.case})
    return ev

def _window_lx_bounds(cases, topo, l, t, s, arrangement, lo_lx, lx_max, height):
    lx_lo, lx_hi, hi_clamp = lo_lx, lx_max, None
    with warning_scope({}), np.errstate(all='ignore'):
        for c in cases:
            for _ in range(8):
                for is_lo in (True, False):
                    lx_probe = lx_lo if is_lo else lx_hi
                    try:
                        dP_fracs(c, topo, l, t, s, lx_probe, arrangement, height=height, df_mode='experimental')
                    except QuickDesignDragVelocityError as exc:
                        d = exc.details
                        if d['side'] == 'A' or arrangement != 'cross':
                            return None, None, (c, exc, lx_probe), hi_clamp
                        u_obs, (u_lo, u_hi) = d['inlet_u_mps'], d['application_u_mps']
                        if u_obs < u_lo:
                            hi_clamp = (c, exc)
                        if is_lo and u_obs > u_hi and lx_lo < lx_hi and (nxt := _step_bound(lx_lo, lx_hi, lx_lo * (u_obs / u_hi), True)) is not None:
                            lx_lo = nxt; break
                        if not is_lo and u_obs < u_lo and lx_hi > lx_lo and (nxt := _step_bound(lx_hi, lx_lo, lx_hi * (u_obs / u_lo), False)) is not None:
                            lx_hi = nxt; break
                        return None, None, (c, exc, lx_probe), hi_clamp
                else:
                    break
            else:
                return None, None, (c, QuickDesignDragVelocityError(
                    f'failed to bracket experimental velocity window in Lx=[{lo_lx:g}, {lx_max:g}] m'), lx_lo), hi_clamp
    return lx_lo, lx_hi, None, hi_clamp

def _window_s_bounds(cases, topo, l, t, s_lo, s_hi, arrangement, lo_lx, lx_max, height):
    w_lo, w_hi, s_power, hi_clamp, last_err = s_lo, s_hi, (2.0 if height is None else 1.0), None, None

    def _tighten(s_probe, is_lo, c, exc, lx_probe):
        nonlocal w_lo, w_hi, hi_clamp, last_err
        last_err, d = (c, exc, s_probe), exc.details
        u_obs, (u_lo, u_hi) = d['inlet_u_mps'], d['application_u_mps']
        side_b_cross = d['side'] != 'A' and arrangement == 'cross'
        if side_b_cross and height is not None:
            return False
        if u_obs < u_lo:
            hi_clamp = (c, exc, s_probe)
        up = u_obs > u_hi
        if not (up or u_obs < u_lo) or (is_lo != up) or (s_probe >= w_hi if up else s_probe <= w_lo):
            return False
        u_lim, lx_ref = (u_hi, lx_max) if up else (u_lo, lo_lx)
        scale = (u_obs * lx_probe / (lx_ref * u_lim)) if side_b_cross else (u_obs / u_lim) ** (1.0 / s_power)
        if (nxt := _step_bound(w_lo if up else w_hi, w_hi if up else w_lo, s_probe * scale, up)) is None:
            return False
        if up: w_lo = nxt
        else: w_hi = nxt
        return True

    for _ in range(20):
        for s_probe, is_lo in ((w_lo, True), (w_hi, False)):
            if (res := _window_lx_bounds(cases, topo, l, t, s_probe, arrangement, lo_lx, lx_max, height))[0] is None:
                if not _tighten(s_probe, is_lo, *res[2]):
                    return None, None, last_err, hi_clamp
                break
        else:
            return w_lo, w_hi, None, hi_clamp
    return None, None, last_err, hi_clamp

def _Lx_all(cases, topo, l, t, s, arrangement, k_s=K_STEEL, prop_model="const", seed=None, height=None,
            control=None, max_length_m: float | None = None, df_mode: str = "cfd_smooth", min_length_m: float | None = None):
    mx, governing = 0.0, None
    for c in cases:
        Lx, r = solve_Lx(c, topo, l, t, s, arrangement, k_s=k_s, prop_model=prop_model, seed=seed, height=height,
                         control=control, max_length_m=max_length_m, df_mode=df_mode, min_length_m=min_length_m)
        if Lx is None:
            return None, c
        if r is not None:
            seed = r.fields
        if governing is None or Lx > mx:
            governing, mx = c, max(mx, Lx)
    return mx, governing

def _pressure_length(cases, topo, l, t, s, arrangement, Lx_floor, height=None,
                     max_length_m: float | None = None, df_mode: str = "cfd_smooth"):
    lx_max = _resolve_envelope_cap(max_length_m, LX_MAX, 'max_length_m')
    if Lx_floor > lx_max:
        return None, {}
    hot, cold = _maxnorm_dP_sides(cases, topo, l, t, s, Lx_floor, arrangement, height, df_mode=df_mode)
    if hot[0] > 1.0 or (cold[0] > 1.0 and arrangement != 'cross'):
        return None, _pressure_evidence(Lx_floor, hot, cold)
    if cold[0] <= 1.0:
        return Lx_floor, {}
    lo, hi = Lx_floor, lx_max
    hot, cold = _maxnorm_dP_sides(cases, topo, l, t, s, hi, arrangement, height, df_mode=df_mode)
    if cold[0] > 1.0:
        return None, _pressure_evidence(hi, hot, cold)
    while (mid := (lo + hi) / 2.0) != lo and mid != hi:
        lo, hi = (mid, hi) if _maxnorm_dP_sides(cases, topo, l, t, s, mid, arrangement, height, df_mode=df_mode)[1][0] > 1.0 else (lo, mid)
    hot, cold = _maxnorm_dP_sides(cases, topo, l, t, s, hi, arrangement, height, df_mode=df_mode)
    return (hi, {}) if hot[0] <= 1.0 else (None, _pressure_evidence(hi, hot, cold))

def _certificate_inputs_allowed(cases, geo, s_lo, lo_lx, arrangement, k_s, prop_model, height) -> bool:
    eps_a, d_h = geo['epsilon_A'], geo['D_h']
    if (arrangement == 'cross' and (isinstance(k_s, bool) or k_s != K_STEEL)) or not (
            math.isfinite(eps_a) and eps_a > 0.0 and math.isfinite(d_h) and d_h > 0.0):
        return False
    h_min = s_lo if height is None else height
    a_min_hot, a_min_cold = s_lo * h_min, (lo_lx if arrangement == 'cross' else s_lo) * h_min
    for c in cases:
        for fluid, t_in, p_in, mdot, a_min in ((c.hot_fluid, c.T_in_h, c.P_in_h, c.mdot_h, a_min_hot),
                                               (c.cold_fluid, c.T_in_c, c.P_in_c, c.mdot_c, a_min_cold)):
            if not isinstance(fluid, str):
                return False
            label = str.__str__(fluid)
            if (label not in _QUICK_FLUIDS or (prop_model == 'mean' and label == 'sco2')
                    or (label == 'air' and not (math.isfinite(t_in) and _AIR_CP_RANGE[0] <= t_in <= _AIR_CP_RANGE[1]))
                    or not (math.isfinite(mdot) and mdot > 0.0 and math.isfinite(a_min) and a_min > 0.0)):
                return False
            with warning_scope({}), np.errstate(all='ignore'):
                try:
                    mu_in = fluid_props(label, t_in, p_in).mu
                    re_max = mdot * d_h / (eps_a * a_min * mu_in) if (math.isfinite(mu_in) and mu_in > 0.0) else math.nan
                except (ValueError, ArithmeticError, RuntimeError):
                    return False
            if not (math.isfinite(re_max) and re_max >= nu_re_window(label)[0]):
                return False
    return True

def size_fixed_cell(cases, topo, l, t, arrangement="cross", rho_s=RHO_S, k_s=K_STEEL, prop_model="const",
                    height=None, control: RunControl | None = None, max_span_m: float | None = None,
                    max_length_m: float | None = None, df_mode: str = "cfd_smooth",
                    _study_drag_basis: dict | None = None) -> Design:
    def _run() -> Design:
        ctrl = control or RunControl(); ctrl.check_cancelled()
        if not math.isfinite(rho_s) or rho_s <= 0:
            raise ValueError('rho_s must be finite and positive')
        s_hi, lx_max = _resolve_envelope_cap(max_span_m, S_MAX, 'max_span_m'), _resolve_envelope_cap(max_length_m, LX_MAX, 'max_length_m')
        from .cases import validate_design_cases
        validate_design_cases(cases)
        resolved = (_study_drag_basis if _study_drag_basis is not None else
                    resolve_study_drag_basis(cases, [(topo, l, t)], df_mode=df_mode) if df_mode != 'cfd_smooth' else None)
        eff_df = resolved['effective_df_mode'] if resolved is not None else 'cfd_smooth'
        drag_basis = candidate_drag_basis(cases, topo, l, t, resolved)
        geo = tpms_geometry(topo, l, t, k_s, N=GEOM_N)
        EPS, _sz = geo["epsilon"], ((lambda sv: sv) if height is None else (lambda _sv: height))
        cool_gov = max(cases, key=_cool_proxy)
        s_lo, lo_lx = max(0.010, N_MIN * l / 1000.0), max(2.0 * l / 1000.0, 1e-3)
        kw_solve = dict(k_s=k_s, prop_model=prop_model, height=height, control=ctrl, df_mode=eff_df)
        if s_hi < s_lo or lx_max < lo_lx:
            return _rejected(topo, l, t, arrangement, diagnostic_record('quick.cooling_unreachable', 'cooling-unreachable',
                _candidate(topo, l, t, 'span_search', 'governing_condition', condition_id=cool_gov.case,
                           target_kind=_target_kind(cool_gov), Lx_bounds_m=(lo_lx, lx_max), span_bounds_m=(s_lo, s_hi))), drag_basis=drag_basis)
        s_hi_clamp = None
        if eff_df == 'experimental':
            w_lo, w_hi, win_err, s_hi_clamp = _window_s_bounds(cases, topo, l, t, s_lo, s_hi, arrangement, lo_lx, lx_max, height)
            if w_lo is None:
                return _rejected(topo, l, t, arrangement, _velocity_window_record(
                    topo, l, t, 'span_search', 'velocity_window', win_err[0], win_err[1], span_m=win_err[2]), drag_basis=drag_basis)
        else:
            w_lo, w_hi = s_lo, s_hi

        def _lx_win(s):
            return (lo_lx, lx_max, None, None) if eff_df != 'experimental' else _window_lx_bounds(
                cases, topo, l, t, s, arrangement, lo_lx, lx_max, height)

        def _hot_screen(s):
            lx_p = lx_lo_s if eff_df != 'cfd_smooth' and (lx_lo_s := _lx_win(s)[0]) is not None else lo_lx
            best = None
            for c in cases:
                dh = _dp_fracs_call(c, topo, l, t, s, lx_p, arrangement, height, eff_df)[0]
                if best is None or dh / c.dPlim_h > best[0]:
                    best = (dh / c.dPlim_h, c, dh, lx_p)
            return best

        def _screen_ev(s, sc):
            return dict(sample_span_m=s, Lx_m=sc[3], limiting_sides=('A',), pressure_limit_ratio=sc[0],
                        dP_hot_frac=sc[2], dP_hot_limit_frac=sc[1].dPlim_h, hot_condition_id=sc[1].case)

        state = {"seed": None, "cooled": False, "water_failure": None, "pressure": {},
                 "pressure_checked": False, "velocity_failure": None, "velocity_clamp": None}

        def _win_or_rec(s):
            lx_lo_s, lx_hi_s, err_s, clamp_lx = _lx_win(s)
            if lx_lo_s is None:
                state["velocity_failure"] = (err_s[0], err_s[1], s); return None, None
            if clamp_lx is not None:
                state["velocity_clamp"] = (clamp_lx[0], clamp_lx[1], s)
            return lx_lo_s, lx_hi_s

        def _eval_s(s):
            state["pressure_checked"] = False
            lx_lo_s, lx_hi_s = _win_or_rec(s)
            if lx_lo_s is None:
                return None, None
            if (sc := _hot_screen(s))[0] > 1.0:
                state["pressure"], state["pressure_checked"] = _screen_ev(s, sc), True; return None, None
            try:
                Lx_cool, r = solve_Lx(cool_gov, topo, l, t, s, arrangement, seed=state["seed"],
                                      max_length_m=lx_hi_s, min_length_m=lx_lo_s, **kw_solve)
            except QuickDesignWaterFieldError as exc:
                state["seed"], state["water_failure"] = None, (exc, s); return None, None
            except QuickDesignDragVelocityError as exc:
                state["seed"], state["velocity_failure"] = None, (cool_gov, exc, s); return None, None
            if Lx_cool is None:
                return None, None
            state["cooled"] = True
            if r is not None:
                state["seed"] = r.fields
            Lx, ev = _pressure_length(cases, topo, l, t, s, arrangement, max(Lx_cool, lx_lo_s),
                                      height=height, max_length_m=lx_hi_s, df_mode=eff_df)
            if Lx is None:
                if ev:
                    state["pressure"], state["pressure_checked"] = dict(ev, sample_span_m=s), True
                return None, None
            return _native_flow.volume(s, _sz(s), Lx), Lx

        if (screen := _hot_screen(w_hi))[0] > 1.0:
            rec = (_velocity_window_record(topo, l, t, 'span_search', 'velocity_window', s_hi_clamp[0], s_hi_clamp[1],
                                           span_m=s_hi_clamp[2], max_in_window_span_m=w_hi) if s_hi_clamp is not None
                   else diagnostic_record('quick.pressure_at_max_span', 'dP>lim@s_max', _candidate(
                       topo, l, t, 'span_search', 'hot_pressure_screen', arrangement=arrangement, span_m=s_hi, **_screen_ev(s_hi, screen))))
            return _rejected(topo, l, t, arrangement, rec, drag_basis=drag_basis)
        a = w_lo
        if _hot_screen(w_lo)[0] > 1.0:
            a_lo, a_hi = w_lo, w_hi
            for _ in range(30):
                m = 0.5 * (a_lo + a_hi); a_lo, a_hi = (m, a_hi) if _hot_screen(m)[0] > 1.0 else (a_lo, m)
            a = a_hi
        b, span_bounds, GR, INF = w_hi, (a, w_hi), 0.6180339887498949, float("inf")

        def _minimize_span(eval_fn):
            lo_s, hi_s, best = a, b, None
            def _upd(sv, vv, lv):
                nonlocal best
                if vv is not None and (best is None or vv < best[0]):
                    best = (vv, sv, lv)
            c, d = hi_s - GR * (hi_s - lo_s), lo_s + GR * (hi_s - lo_s)
            Vc, Lc = eval_fn(c); Vd, Ld = eval_fn(d); _upd(c, Vc, Lc); _upd(d, Vd, Ld)
            for _ in range(GOLDEN_IT):
                fc, fd = (Vc if Vc is not None else INF), (Vd if Vd is not None else INF)
                if fc <= fd and fc < INF:
                    hi_s, d, Vd, Ld = d, c, Vc, Lc; c = hi_s - GR * (hi_s - lo_s); Vc, Lc = eval_fn(c); _upd(c, Vc, Lc)
                else:
                    lo_s, c, Vc, Lc = c, d, Vd, Ld; d = lo_s + GR * (hi_s - lo_s); Vd, Ld = eval_fn(d); _upd(d, Vd, Ld)
                if hi_s - lo_s < S_REFINE_TOL:
                    break
            _upd(w_hi, *eval_fn(w_hi))
            return best

        def _failed_final(c, reason, record, exc_str, records):
            entry = dict(case=c.case, hot_fluid=c.hot_fluid, cold_fluid=c.cold_fluid, **_NAN_CASE_FIELDS,
                         energy_imbalance_rel=None, energy_imbalance_status='insufficient_data', energy_imbalance_reason=exc_str,
                         warnings=warning_messages(records), run_status={'execution': 'failed', 'converged': False},
                         acceptance_reasons=[reason], acceptance_records=(record,), warning_records=_warning_records(records, (), c.case))
            return False, True, entry, [reason], (record,), (), math.nan, math.nan, math.nan, math.nan, math.nan

        def _final_case(c, s_sel, lx_sel, *, record_water_failure=True):
            ctrl.check_cancelled()
            cond = _candidate(topo, l, t, 'final', 'final_forward', condition_id=c.case, span_m=s_sel, Lx_m=lx_sel)
            try:
                with warning_scope({}) as records:
                    r = forward(c, topo, l, t, s_sel, lx_sel, arrangement, **kw_solve)
            except QuickDesignWaterFieldError as exc:
                if not record_water_failure: return None
                reason, f = f'water-state-invalid@final: {exc}', exc.details
                rec = diagnostic_record('quick.water_invalid_final', reason, dict(
                    cond, **{k: f[k] for k in ('pass', 'side', 'cell_index', 'T_K', 'P_abs_Pa', 'layout')}, causes=(exc.diagnostic,)))
                return _failed_final(c, reason, rec, str(exc), records)
            except QuickDesignDragVelocityError as exc:
                if not record_water_failure: return None
                return _failed_final(c, f'df-velocity-window@final: {exc}',
                                     _velocity_window_record(topo, l, t, 'final', 'final_forward', c, exc, span_m=s_sel, Lx_m=lx_sel),
                                     str(exc), records)
            vals = (r.T_out_hot, r.T_out_cold, r.Q_hot, r.Q_cold, r.dP_hot_frac, r.dP_cold_frac, r.Re_hot, r.Re_cold)
            target = {}
            def temp_tgt(case=c): target['K'] = t_target(case); return target['K']
            codes, w_flags, exceeded, nonfinite = final_condition(
                vals, converged=r.run_status.get('converged', False), temperature_target=temp_tgt if c.dT is not None else None,
                duty_target=c.Q, pressure_limits=(c.dPlim_h, c.dPlim_c),
                re_bounds=(nu_re_window(c.hot_fluid), nu_re_window(c.cold_fluid)), degeneration=DP_DEGEN_FRAC)
            reasons = [_FINAL_REASONS[code] for code in codes]
            recs = tuple(diagnostic_record(code, rsn, dict(cond, **_final_evidence(code, r, c, target, exceeded, nonfinite)))
                         for code, rsn in zip(codes, reasons))
            c_warns = tuple(lbl for lbl, on in zip(_FINAL_WARNINGS, w_flags, strict=True) if on)
            en = r.energy_imbalance
            entry = dict(
                case=c.case, hot_fluid=c.hot_fluid, cold_fluid=c.cold_fluid, T_air_out=r.T_out_hot, T_cold_out=r.T_out_cold,
                Q_W=r.Q_hot, Q_cold_W=r.Q_cold, energy_imbalance_rel=en.value if en is not None else None,
                energy_imbalance_status=en.status if en is not None else 'insufficient_data',
                energy_imbalance_reason=en.reason if en is not None else '未提供能量不平衡诊断',
                dP_hot_frac=r.dP_hot_frac, dP_hot_pa=r.dP_hot_frac * c.P_in_h, dP_cold_frac=r.dP_cold_frac,
                dP_cold_pa=r.dP_cold_frac * c.P_in_c, Re_hot=r.Re_hot, Re_cold=r.Re_cold,
                warnings=list(dict.fromkeys((*warning_messages(records), *r.warnings))), run_status=r.run_status,
                acceptance_reasons=reasons, acceptance_records=recs, warning_records=_warning_records(records, r.diagnostic_records, c.case))
            return (not reasons, False, entry, reasons, recs, c_warns,
                    r.dP_hot_frac, r.dP_cold_frac, r.T_out_hot, r.Re_hot, r.Re_cold)

        def _build_design(s_sel, lx_sel, items) -> Design:
            percase, failures, rejected, warns = [], [], [], set()
            dPh = dPc = Tout_max = re_h_max = re_c_max = 0.0
            for c, (_, failed, entry, reasons, recs, c_warns, dph_i, dpc_i, tout_i, reh_i, rec_i) in items:
                percase.append(entry); failures.extend(f'case {c.case}: {r}' for r in reasons)
                rejected.extend(recs); warns.update(c_warns)
                if failed:
                    dPh = dPc = Tout_max = re_h_max = re_c_max = math.nan
                else:
                    dPh, dPc, Tout_max = max(dPh, dph_i), max(dPc, dpc_i), max(Tout_max, tout_i)
                    re_h_max, re_c_max = max(re_h_max, reh_i), max(re_c_max, rec_i)
            V = _native_flow.volume(s_sel, _sz(s_sel), lx_sel)
            return _with_drag_basis(
                Design(not failures, topo, l, t, s_sel, lx_sel, arrangement, V, (1.0 - EPS) * V * rho_s,
                       dPh, dPc, Tout_max, reason='; '.join(failures), percase=percase, height=(height or 0.0),
                       Re_hot_max=re_h_max, Re_cold_max=re_c_max, validity=";".join(sorted(warns)),
                       code=rejected[0]['code'] if rejected else None, details=tuple(rejected)), drag_basis)

        def _common_failure(phase, stage, *, include_clamp=False):
            if state["water_failure"] is not None:
                prob, width = state["water_failure"]
                return diagnostic_record('quick.water_search_exhausted', str(prob), dict(
                    _candidate(topo, l, t, phase, stage, span_m=width), **prob.details, causes=(prob.__cause__.diagnostic,)))
            vel_stage = 'velocity_window' if include_clamp else stage
            for src, extra in ((state["velocity_failure"], {}), (s_hi_clamp, {'max_in_window_span_m': w_hi}),
                               (state["velocity_clamp"] if include_clamp else None, {})):
                if src is not None:
                    return _velocity_window_record(topo, l, t, phase, vel_stage, src[0], src[1], span_m=src[2], **extra)
            return None

        class _Phase1ProbeError(Exception): pass

        def _eval_s_dp(sv):
            ctrl.check_cancelled()
            lx_lo_s, lx_hi_s = _lx_win(sv)[:2]
            if lx_lo_s is None: return None, None
            with warning_scope({}), np.errstate(all='ignore'):
                try:
                    lx_dp, _ = _pressure_length(cases, topo, l, t, sv, arrangement, lx_lo_s,
                                                height=height, max_length_m=lx_hi_s, df_mode=eff_df)
                except (ValueError, ArithmeticError, RuntimeError) as exc:
                    if isinstance(exc, CancelledError): raise
                    raise _Phase1ProbeError() from exc
            return (None, None) if lx_dp is None else (_native_flow.volume(sv, _sz(sv), lx_dp), lx_dp)

        if _certificate_inputs_allowed(cases, geo, s_lo, lo_lx, arrangement, k_s, prop_model, height):
            try:
                dp_best = _minimize_span(_eval_s_dp)
            except _Phase1ProbeError:
                dp_best = None
            if dp_best is not None:
                gov_idx, evaluated = next(i for i, c in enumerate(cases) if c is cool_gov), {}
                for idx in (gov_idx, *(i for i in range(len(cases)) if i != gov_idx)):
                    item = _final_case(cases[idx], dp_best[1], dp_best[2], record_water_failure=False)
                    if item is None or not item[0]:
                        evaluated = None; break
                    evaluated[idx] = item
                if evaluated is not None:
                    ctrl.check_cancelled()
                    return _build_design(dp_best[1], dp_best[2], [(cases[i], evaluated[i]) for i in range(len(cases))])

        best = _minimize_span(_eval_s)
        if best is None:
            record = _common_failure('span_search', 'governing_condition', include_clamp=True) or (
                diagnostic_record('quick.cooling_unreachable', 'cooling-unreachable', _candidate(
                    topo, l, t, 'span_search', 'governing_condition', condition_id=cool_gov.case,
                    target_kind=_target_kind(cool_gov), Lx_bounds_m=(lo_lx, lx_max), span_bounds_m=span_bounds))
                if not state["cooled"] else diagnostic_record('quick.pressure_at_max_span', 'dP>lim@s_max', _candidate(
                    topo, l, t, 'span_search', 'pressure_length', arrangement=arrangement, span_m=s_hi,
                    span_limit_pressure='rejected' if state["pressure_checked"] else 'not_checked',
                    **{'limiting_sides': (), **state["pressure"]})))
            return _rejected(topo, l, t, arrangement, record, drag_basis=drag_basis)

        _, s_star, _ = best
        s_seed, all_cond = state["seed"], {}

        def _allK(s):
            all_cond.clear(); all_cond["span_m"] = s
            lx_lo_s, lx_hi_s = _win_or_rec(s)
            if lx_lo_s is None:
                return None, None
            try:
                Lxf, gov = _Lx_all(cases, topo, l, t, s, arrangement, seed=s_seed,
                                   max_length_m=lx_hi_s, min_length_m=lx_lo_s, **kw_solve)
            except QuickDesignWaterFieldError as exc:
                state["water_failure"] = exc, s; return None, None
            except QuickDesignDragVelocityError as exc:
                state["velocity_failure"] = (cases[0], exc, s); return None, None
            all_cond["governing"] = gov
            if Lxf is None or Lxf > lx_hi_s:
                return None, None
            Lx, all_cond["pressure"] = _pressure_length(cases, topo, l, t, s, arrangement, max(Lxf, lx_lo_s),
                                                        height=height, max_length_m=lx_hi_s, df_mode=eff_df)
            return Lxf, Lx

        def _all_rec(reason):
            if (rec := _common_failure('all_condition', 'all_condition_bracket')) is not None:
                return rec
            det = _candidate(topo, l, t, 'all_condition', 'all_condition_bracket', span_m=all_cond["span_m"])
            if reason == 'cooling-unreachable':
                gov = all_cond["governing"]
                return diagnostic_record('quick.cooling_unreachable', reason, dict(
                    det, condition_id=gov.case, target_kind=_target_kind(gov),
                    Lx_bounds_m=(lo_lx, lx_max), span_bounds_m=(s_star_search, w_hi)))
            return diagnostic_record('quick.pressure_final', reason, dict(det, **{'limiting_sides': (), **all_cond.get("pressure", {})}))

        state["water_failure"] = state["velocity_failure"] = None
        s_star_search, (Lx_floor, Lx_star) = s_star, _allK(s_star)
        if Lx_star is None:
            lo_inf, s_feas, s = s_star, None, s_star
            for _ in range(10):
                s = min(s * 1.08, w_hi)
                if _allK(s)[1] is not None: s_feas = s; break
                lo_inf = s
                if s >= w_hi - 1e-9: break
            if s_feas is None:
                Lx_floor, Lx_star = _allK(w_hi)
                if Lx_star is None:
                    return _rejected(topo, l, t, arrangement, _all_rec(
                        "dP>lim@final" if Lx_floor is not None else "cooling-unreachable"), drag_basis=drag_basis)
                s_feas = w_hi
            lo, hi = lo_inf, s_feas
            for _ in range(12):
                m = 0.5 * (lo + hi); lo, hi = (m, hi) if _allK(m)[1] is None else (lo, m)
                if hi - lo < 0.0015: break
            s_star = hi
            if (Lx_star := _allK(s_star)[1]) is None:
                return _rejected(topo, l, t, arrangement, _all_rec("dP>lim@final"), drag_basis=drag_basis)
        return _build_design(s_star, Lx_star, [(c, _final_case(c, s_star, Lx_star)) for c in cases])

    token = _WATER_SEARCH_CACHE.set({})
    try: return _run()
    finally: _WATER_SEARCH_CACHE.reset(token)
