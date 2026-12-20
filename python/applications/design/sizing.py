from __future__ import annotations
from contextvars import ContextVar
import os
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq
from tm1.run_control.cancellation import CancelledError
from tm1.run_control.diagnostics import QuickDesignDragVelocityError, diagnostic_record
from tm1.run_control.run_warnings import RangeRecord, range_diagnostics, warning_scope, warning_messages
from tm1.run_control.module_ports import RunControl

from tm1.physical_models.tpms_calc import geometry as tpms_geometry
from tm1.physical_models.design_fluids import fluid_props, nu_re_window
from tm1.physical_models.fluid_props import QuickDesignWaterFieldError
from .forward import forward
from tm1.model_configs.model_parameters import load_model_parameters, load_quick_design_parameters
from tm1.preprocess.quick_design import (
    candidate_drag_basis,
    pressure_fractions as dP_fracs,
    resolve_study_drag_basis,
)

_MODEL_PARAMETERS = load_model_parameters()
_AIR_CP_RANGE = tuple(_MODEL_PARAMETERS['air']['cp_temperature_range_K'])
_QUICK_FLUIDS = tuple(name for name in ('air', 'water', 'sco2')
                      if f'{name}_re_range' in _MODEL_PARAMETERS['nu'])
_QUICK_PARAMETERS = load_quick_design_parameters()
K_STEEL = _QUICK_PARAMETERS['k_s']
GEOM_N = _QUICK_PARAMETERS['geometry_resolution']
LTNE_TOL = _QUICK_PARAMETERS['tol']
from tm1.cpp_interface import _native_flow
from tm1.cpp_interface._native_result_checks import final_condition

DP_DEGEN_FRAC = 0.30      # 单侧归一化压损 > 此 = 压降近进口压 → 退化 (超音速/迎风缩崩)

S_MAX = float(os.environ.get("TPMSHX_BUILD_S_MAX", "0.450"))
LX_MAX = float(os.environ.get("TPMSHX_BUILD_LX_MAX", "0.450"))
N_MIN = 4              # 每向最少晶胞 (均质化)
BISECT_IT, TOL = 28, 1e-4
SIZING_TOL = 1e-4      # 定尺搜索期放松 LTNE 残差 (终点再用 LTNE_TOL 收紧)
GOLDEN_IT = 10         # min-V over s 黄金分割步数 (~12 解, s 分辨率 <5mm; 优于旧 20 网格 22mm)
S_REFINE_TOL = 0.004   # s 区间收敛阈 [m] (4mm)
WATER_SEARCH_EVALS = 64  # Cold-start evaluations after a local water-field failure.
_WATER_SEARCH_CACHE: ContextVar[dict | None] = ContextVar('_water_search_cache', default=None)


def _water_cache_key(case, topo, l, t, s, arrangement, tgt, k_s, prop_model, height, lo, hi, df_mode):
    return (
        case.case, case.hot_fluid, case.T_in_h, case.P_in_h, case.mdot_h,
        case.cold_fluid, case.T_in_c, case.P_in_c, case.mdot_c,
        case.Q, case.dPlim_h, case.dPlim_c, case.dT,
        topo, l, t, s, arrangement, tgt, k_s, prop_model, height, lo, hi, df_mode,
    )

_FINAL_REASONS = {
    'quick.not_converged_final': 'not-converged@final',
    'quick.nonfinite_final': 'nonfinite@final',
    'quick.outlet_above_target': 'T_out>target@final',
    'quick.duty_below_target': 'Q<target@final',
    'quick.pressure_final': 'dP>lim@final',
}
_FINAL_WARNINGS = ('热Re↓外推', '热Re↑外推', '冷Re↓外推', '冷Re↑外推', '热dP退化', '冷dP退化')

def t_target(case) -> float:
    if case.dT is not None:
        return _native_flow.temperature_target(case.T_in_h, case.dT, None, None, None)
    cp_h = fluid_props(case.hot_fluid, case.T_in_h, case.P_in_h).cp
    return _native_flow.temperature_target(case.T_in_h, None, case.Q, case.mdot_h, cp_h)

def _resolve_envelope_cap(value: float | None, default: float, name: str) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')
    return float(value)

def solve_Lx(case, topo, l, t, s, arrangement, target=None, k_s=K_STEEL,
             prop_model="const", seed=None, height=None, control=None,
             max_length_m: float | None = None, df_mode: str = "cfd_smooth",
             min_length_m: float | None = None):
    if target is not None and not math.isfinite(target):
        raise ValueError('solve_Lx target must be finite')
    lx_max = _resolve_envelope_cap(max_length_m, LX_MAX, 'max_length_m')
    tgt = target if target is not None else (
        t_target(case) if case.dT is not None else None)
    evaluation_failed = False
    def deficit(result):
        nonlocal evaluation_failed
        value = result.T_out_hot - tgt if tgt is not None else case.Q - result.Q_hot
        if not math.isfinite(value):
            evaluation_failed = True
            raise ValueError('solve_Lx residual must be finite')
        return value
    control = control or RunControl()
    prev = {"f": seed, "last": None}
    def ev(Lx, tol, *, cold=False):
        nonlocal evaluation_failed
        control.check_cancelled()
        try:
            r = forward(case, topo, l, t, s, Lx, arrangement, init=None if cold else prev["f"],
                        k_s=k_s, prop_model=prop_model, tol=tol, height=height,
                        df_mode=df_mode, control=control)
            deficit(r)  # Includes the final tightened solve, outside brentq.
        except QuickDesignWaterFieldError:
            prev["f"] = None  # An invalid field must never seed another solve.
            raise
        except QuickDesignDragVelocityError:
            prev["f"] = None
            raise
        except ValueError:
            evaluation_failed = True
            raise
        prev["f"] = r.fields                # 续解种子 (链式)
        prev["last"] = r
        return r
    lo = max(2.0 * l / 1000.0, 1e-3)
    if min_length_m is not None:
        lo = max(lo, float(min_length_m))
    hi = lx_max
    if lo > hi:
        return None, None

    def search_water_interval(first_error):
        has_callbacks = control.progress is not None or control.cancel_check is not None
        cache = None if has_callbacks else _WATER_SEARCH_CACHE.get()
        cache_key = (None if cache is None else
                     _water_cache_key(case, topo, l, t, s, arrangement, tgt, k_s, prop_model, height, lo, hi, df_mode))
        if cache is not None and cache_key in cache:
            control.check_cancelled()
            return cache[cache_key]
        fixed_qtol = (
            not has_callbacks
            and _QUICK_PARAMETERS['arrangements'].get(arrangement, {}).get('qtol') is not None
        )
        samples, intervals = {}, [(lo, hi)]
        used, best, last_error = 0, None, first_error

        def sample(length):
            nonlocal used, best, last_error
            used += 1
            try:
                result = ev(length, LTNE_TOL if fixed_qtol else SIZING_TOL, cold=True)
                value = deficit(result)
                if value <= 0 and used < WATER_SEARCH_EVALS:
                    used += 1
                    if not fixed_qtol:
                        result = ev(length, LTNE_TOL, cold=True)
                        value = deficit(result)
                    if value <= 0 and (best is None or length < best[0]):
                        best = (length, result)
                samples[length] = value
            except QuickDesignWaterFieldError as exc:
                last_error = exc
                samples[length] = None

        sample(lo)
        sample(hi)
        while intervals and used < WATER_SEARCH_EVALS:
            def priority(interval):
                a, b = interval
                fa, fb = samples[a], samples[b]
                rank = (0 if fa is not None and fb is not None
                        else 1 if (fa is None) != (fb is None) else 2)
                return rank, -(b - a)
            a, b = min(intervals, key=priority)
            intervals.remove((a, b))
            fa, fb = samples[a], samples[b]
            if best is not None and a >= best[0]:
                continue
            if b - a <= TOL:
                continue
            if fa is not None and fb is not None and fa > 0 and fb > 0:
                continue
            m = 0.5 * (a + b)
            sample(m)
            intervals.extend(((a, m), (m, b)))
        if best is not None:
            if cache is not None:
                cache[cache_key] = best
            return best
        problem = QuickDesignWaterFieldError(
            f'water-state-search-exhausted after {used} cold evaluations '
            f'in Lx=[{lo:g}, {hi:g}] m; no verified candidate: {last_error}')
        problem.details = dict(condition_id=case.case, cold_evaluations=used, Lx_bounds_m=(lo, hi))
        raise problem from last_error

    try:
        f_hi = deficit(ev(hi, SIZING_TOL))
        if f_hi > 0:                             # 最长也欠冷
            return None, None
        f_lo = deficit(ev(lo, SIZING_TOL))
        if f_lo <= 0:                            # 最短已够
            return lo, ev(lo, LTNE_TOL)          # 终点收紧
        try:
            Lx_root = brentq(lambda Lx: deficit(ev(Lx, SIZING_TOL)),
                             lo, hi, xtol=TOL, maxiter=BISECT_IT)
        except QuickDesignWaterFieldError:
            raise
        except ValueError:
            if evaluation_failed:
                raise  # Invalid evaluations are not SciPy's changed-bracket condition.
            a, b = lo, hi
            for _ in range(BISECT_IT):
                m = 0.5 * (a + b)
                if deficit(ev(m, SIZING_TOL)) > 0:
                    a = m
                else:
                    b = m
            Lx_root = b
        Lx_root = min(Lx_root + TOL, hi)
        return Lx_root, ev(Lx_root, LTNE_TOL)
    except QuickDesignWaterFieldError as exc:
        return search_water_interval(exc)

RHO_S = 7900.0          # 304 SS [kg/m³]

@dataclass
class Design:
    feasible: bool
    topo: str = ""; l: float = 0.0; t: float = 0.0
    s: float = 0.0; Lx: float = 0.0; arrangement: str = "cross"
    V: float = 0.0; weight: float = 0.0
    dP_hot_max: float = 0.0; dP_cold_max: float = 0.0
    T_out_hot_max: float = 0.0; reason: str = ""
    percase: list = field(default_factory=list)   # 每工况明细 @ 定尺几何 (供工况明细表)
    height: float = 0.0          # 矩形迎风高 sz [m]; 0 = 方形 (H=W=s)
    Re_hot_max: float = 0.0      # 全工况热侧最大 Re (验证域判定)
    Re_cold_max: float = 0.0     # 全工况冷侧最大 Re
    validity: str = ""           # 验证域标记 (空=域内); A 外推 + B 退化
    code: str | None = None      # 首个失败记录的代码; 可行 = None
    details: tuple = ()          # 有序失败记录 {code, message, details}; 可行 = ()

def _with_drag_basis(design: Design, drag_basis: dict | None) -> Design:
    if drag_basis is not None:
        design.drag_basis = drag_basis
    return design

def _candidate(topo, l, t, phase, stage, **evidence):
    return dict(phase=phase, stage=stage, topology=topo, L_cell_mm=l, t_wall_mm=t, **evidence)

def _target_kind(case):
    return 'outlet_temperature' if case.dT is not None else 'duty'

def _search_exhausted(problem, details):
    return diagnostic_record('quick.water_search_exhausted', str(problem),
                             dict(details, **problem.details, causes=(problem.__cause__.diagnostic,)))

def _rejected(topo, l, t, arrangement, record, *, drag_basis=None):
    return _with_drag_basis(
        Design(False, topo, l, t, arrangement=arrangement, reason=record['message'],
               code=record['code'], details=(record,)),
        drag_basis,
    )

def _warning_records(records, typed_records, condition_id):
    ranges = range_diagnostics({key: value for key, value in records.items() if isinstance(value, RangeRecord)},
                               'quick_design')
    return tuple(dict(row, details=dict(row['details'], condition_id=condition_id))
                 for row in (*ranges, *typed_records) if row['details']['severity'] == 'warning')

def _final_evidence(code, result, case, target, exceeded, nonfinite):
    if code == 'quick.not_converged_final':
        budget, = (row['details'] for row in result.diagnostic_records if row['code'] == 'quick.thermal_budget')
        return dict(stop=budget['stop'], iterations=budget['iterations'], **{'pass': budget['pass']})
    if code == 'quick.nonfinite_final':
        return dict(metric_names=nonfinite)
    if code == 'quick.outlet_above_target':
        return dict(T_out_hot_K=result.T_out_hot, T_target_K=target['K'])
    if code == 'quick.duty_below_target':
        return dict(Q_W=result.Q_hot, Q_target_W=case.Q)
    return dict(limiting_sides=tuple(side for side, flag in zip('AB', exceeded) if flag),
                dP_hot_frac=result.dP_hot_frac, dP_cold_frac=result.dP_cold_frac,
                dP_hot_limit_frac=case.dPlim_h, dP_cold_limit_frac=case.dPlim_c)

def _cool_proxy(case) -> float:
    target = t_target(case) if _native_flow.cooling_proxy_needs_target(case.T_in_h, case.T_in_c) else 0.
    return _native_flow.cooling_proxy(case.T_in_h, case.T_in_c, target, case.mdot_h)

def _maxnorm_dP_sides(cases, topo, l, t, s, Lx, arrangement, height=None, df_mode: str = "cfd_smooth") -> tuple[tuple, tuple]:
    hot = cold = (0.0, None, None)
    for c in cases:
        if df_mode == 'cfd_smooth':
            dh, dc = dP_fracs(c, topo, l, t, s, Lx, arrangement, height=height)
        else:
            dh, dc = dP_fracs(c, topo, l, t, s, Lx, arrangement, height=height, df_mode=df_mode)
        hot, cold = _larger(hot, dh / c.dPlim_h, c, dh), _larger(cold, dc / c.dPlim_c, c, dc)
    return hot, cold

def _larger(current, ratio, case, fraction):
    if ratio > current[0] or (current[1] is None and ratio == current[0]):
        return ratio, case, fraction
    return current

def _pressure_evidence(Lx, hot, cold):
    evidence = dict(Lx_m=Lx, limiting_sides=tuple(side for side, (ratio, _, _) in zip('AB', (hot, cold))
                                                  if ratio > 1.0))
    for name, (_, case, fraction) in (('hot', hot), ('cold', cold)):
        if case is not None:
            evidence.update({f'dP_{name}_frac': fraction, f'dP_{name}_limit_frac': getattr(
                case, 'dPlim_h' if name == 'hot' else 'dPlim_c'), f'{name}_condition_id': case.case})
    return evidence

def _velocity_window_record(topo, l, t, phase, stage, case, exc, **extra):
    details = _candidate(topo, l, t, phase, stage, condition_id=case.case, **exc.details, **extra)
    return diagnostic_record('quick.df_velocity_window', f'df-velocity-window: {exc}', details)

def _window_lx_bounds(cases, topo, l, t, s, arrangement, lo_lx, lx_max, height):
    lx_lo, lx_hi = lo_lx, lx_max
    hi_clamp = None
    with warning_scope({}), np.errstate(all='ignore'):
        for c in cases:
            for _ in range(8):
                try:
                    dP_fracs(c, topo, l, t, s, lx_lo, arrangement, height=height, df_mode='experimental')
                except QuickDesignDragVelocityError as exc:
                    d = exc.details
                    if d['side'] == 'A' or arrangement != 'cross':
                        return None, None, (c, exc, lx_lo), hi_clamp
                    lx_probe = lx_lo
                    u_obs = d['inlet_u_mps']
                    u_lo, u_hi = d['application_u_mps']
                    if u_obs > u_hi:
                        if lx_probe >= lx_hi:
                            return None, None, (c, exc, lx_probe), hi_clamp
                        cand_lo = lx_probe * (u_obs / u_hi)
                        next_lo = min(lx_hi, cand_lo) if cand_lo > lx_lo else min(lx_hi, math.nextafter(lx_lo, lx_hi))
                        if next_lo <= lx_lo:
                            return None, None, (c, exc, lx_probe), hi_clamp
                        lx_lo = next_lo
                        continue
                    if u_obs < u_lo:
                        hi_clamp = (c, exc)
                        return None, None, (c, exc, lx_probe), hi_clamp
                    return None, None, (c, exc, lx_probe), hi_clamp
                try:
                    dP_fracs(c, topo, l, t, s, lx_hi, arrangement, height=height, df_mode='experimental')
                except QuickDesignDragVelocityError as exc:
                    d = exc.details
                    if d['side'] == 'A' or arrangement != 'cross':
                        return None, None, (c, exc, lx_hi), hi_clamp
                    lx_probe = lx_hi
                    u_obs = d['inlet_u_mps']
                    u_lo, u_hi = d['application_u_mps']
                    if u_obs < u_lo:
                        hi_clamp = (c, exc)
                        if lx_probe <= lx_lo:
                            return None, None, (c, exc, lx_probe), hi_clamp
                        cand_hi = lx_probe * (u_obs / u_lo)
                        next_hi = max(lx_lo, cand_hi) if cand_hi < lx_hi else max(lx_lo, math.nextafter(lx_hi, lx_lo))
                        if next_hi >= lx_hi:
                            return None, None, (c, exc, lx_probe), hi_clamp
                        lx_hi = next_hi
                        continue
                    return None, None, (c, exc, lx_probe), hi_clamp
                break
            else:
                return None, None, (c, QuickDesignDragVelocityError(
                    f'failed to bracket experimental velocity window in Lx=[{lo_lx:g}, {lx_max:g}] m'), lx_lo), hi_clamp
    return lx_lo, lx_hi, None, hi_clamp

def _window_s_bounds(cases, topo, l, t, s_lo, s_hi, arrangement, lo_lx, lx_max, height):
    w_lo, w_hi = s_lo, s_hi
    s_power = 2.0 if height is None else 1.0
    hi_clamp = None
    last_err = None

    def _tighten(s_probe, is_lo_endpoint, c, exc, lx_probe):
        nonlocal w_lo, w_hi, hi_clamp, last_err
        last_err = (c, exc, s_probe)
        d = exc.details
        u_obs = d['inlet_u_mps']
        u_lo, u_hi = d['application_u_mps']
        if d['side'] == 'A' or arrangement != 'cross':
            if u_obs > u_hi:
                if not is_lo_endpoint or s_probe >= w_hi:
                    return False
                cand_lo = s_probe * ((u_obs / u_hi) ** (1.0 / s_power))
                next_lo = min(w_hi, cand_lo) if cand_lo > w_lo else min(w_hi, math.nextafter(w_lo, w_hi))
                if next_lo <= w_lo:
                    return False
                w_lo = next_lo
                return True
            if u_obs < u_lo:
                hi_clamp = (c, exc, s_probe)
                if is_lo_endpoint or s_probe <= w_lo:
                    return False
                cand_hi = s_probe * ((u_obs / u_lo) ** (1.0 / s_power))
                next_hi = max(w_lo, cand_hi) if cand_hi < w_hi else max(w_lo, math.nextafter(w_hi, w_lo))
                if next_hi >= w_hi:
                    return False
                w_hi = next_hi
                return True
            return False
        if height is not None:
            return False
        if u_obs > u_hi:
            if not is_lo_endpoint or s_probe >= w_hi:
                return False
            cand_lo = s_probe * (u_obs * lx_probe / (lx_max * u_hi))
            next_lo = min(w_hi, cand_lo) if cand_lo > w_lo else min(w_hi, math.nextafter(w_lo, w_hi))
            if next_lo <= w_lo:
                return False
            w_lo = next_lo
            return True
        if u_obs < u_lo:
            hi_clamp = (c, exc, s_probe)
            if is_lo_endpoint or s_probe <= w_lo:
                return False
            cand_hi = s_probe * (u_obs * lx_probe / (lo_lx * u_lo))
            next_hi = max(w_lo, cand_hi) if cand_hi < w_hi else max(w_lo, math.nextafter(w_hi, w_lo))
            if next_hi >= w_hi:
                return False
            w_hi = next_hi
            return True
        return False

    for _ in range(20):
        lo_a, _, err_lo, _ = _window_lx_bounds(cases, topo, l, t, w_lo, arrangement, lo_lx, lx_max, height)
        if lo_a is None:
            if not _tighten(w_lo, True, *err_lo):
                return None, None, last_err, hi_clamp
            continue
        hi_a, _, err_hi, _ = _window_lx_bounds(cases, topo, l, t, w_hi, arrangement, lo_lx, lx_max, height)
        if hi_a is None:
            if not _tighten(w_hi, False, *err_hi):
                return None, None, last_err, hi_clamp
            continue
        return w_lo, w_hi, None, hi_clamp
    return None, None, last_err, hi_clamp

def _Lx_all(cases, topo, l, t, s, arrangement, k_s=K_STEEL, prop_model="const",
            seed=None, height=None, control=None, max_length_m: float | None = None,
            df_mode: str = "cfd_smooth", min_length_m: float | None = None):
    mx, governing = 0.0, None
    for c in cases:
        Lx, r = solve_Lx(c, topo, l, t, s, arrangement, k_s=k_s,
                         prop_model=prop_model, seed=seed, height=height, control=control,
                         max_length_m=max_length_m, df_mode=df_mode, min_length_m=min_length_m)
        if Lx is None:
            return None, c
        if r is not None:
            seed = r.fields                 # 链式续解
        if governing is None or Lx > mx:
            governing = c
        mx = max(mx, Lx)
    return mx, governing

def _pressure_length(cases, topo, l, t, s, arrangement, Lx_floor, height=None,
                     max_length_m: float | None = None, df_mode: str = "cfd_smooth"):
    lx_max = _resolve_envelope_cap(max_length_m, LX_MAX, 'max_length_m')
    if Lx_floor > lx_max:
        return None, {}
    hot, cold = _maxnorm_dP_sides(cases, topo, l, t, s, Lx_floor, arrangement, height, df_mode=df_mode)
    if hot[0] > 1.0:
        return None, _pressure_evidence(Lx_floor, hot, cold)
    if cold[0] <= 1.0:
        return Lx_floor, {}
    if arrangement != 'cross':
        return None, _pressure_evidence(Lx_floor, hot, cold)
    lo, hi = Lx_floor, lx_max
    hot, cold = _maxnorm_dP_sides(cases, topo, l, t, s, hi, arrangement, height, df_mode=df_mode)
    if cold[0] > 1.0:
        return None, _pressure_evidence(hi, hot, cold)
    while True:
        mid = (lo + hi) / 2.0
        if mid == lo or mid == hi:
            break
        if _maxnorm_dP_sides(cases, topo, l, t, s, mid, arrangement, height, df_mode=df_mode)[1][0] > 1.0:
            lo = mid
        else:
            hi = mid
    hot, cold = _maxnorm_dP_sides(cases, topo, l, t, s, hi, arrangement, height, df_mode=df_mode)
    if hot[0] <= 1.0:
        return hi, {}
    return None, _pressure_evidence(hi, hot, cold)

def _certificate_inputs_allowed(cases, geo, s_lo, lo_lx, arrangement, k_s, prop_model, height) -> bool:
    if arrangement == 'cross' and (isinstance(k_s, bool) or k_s != K_STEEL):
        return False
    eps_a = geo['epsilon_A']
    d_h = geo['D_h']
    if not (math.isfinite(eps_a) and eps_a > 0.0 and math.isfinite(d_h) and d_h > 0.0):
        return False
    h_min = s_lo if height is None else height
    a_min_hot = s_lo * h_min
    a_min_cold = (lo_lx if arrangement == 'cross' else s_lo) * h_min
    for c in cases:
        for fluid, t_in, p_in, mdot, a_min in (
            (c.hot_fluid, c.T_in_h, c.P_in_h, c.mdot_h, a_min_hot),
            (c.cold_fluid, c.T_in_c, c.P_in_c, c.mdot_c, a_min_cold),
        ):
            if not isinstance(fluid, str):
                return False
            label = str.__str__(fluid)
            if label not in _QUICK_FLUIDS:
                return False
            if prop_model == 'mean' and label == 'sco2':
                return False
            if label == 'air' and not (math.isfinite(t_in) and _AIR_CP_RANGE[0] <= t_in <= _AIR_CP_RANGE[1]):
                return False
            if not (math.isfinite(mdot) and mdot > 0.0 and math.isfinite(a_min) and a_min > 0.0):
                return False
            with warning_scope({}), np.errstate(all='ignore'):
                try:
                    mu_in = fluid_props(label, t_in, p_in).mu
                    if not (math.isfinite(mu_in) and mu_in > 0.0):
                        return False
                    re_max = mdot * d_h / (eps_a * a_min * mu_in)
                except (ValueError, ArithmeticError, RuntimeError):
                    return False
            if not (math.isfinite(re_max) and re_max >= nu_re_window(label)[0]):
                return False
    return True

def size_fixed_cell(cases, topo, l, t, arrangement="cross", rho_s=RHO_S,
                    k_s=K_STEEL, prop_model="const", height=None,
                    control: RunControl | None = None,
                    max_span_m: float | None = None,
                    max_length_m: float | None = None,
                    df_mode: str = "cfd_smooth",
                    _study_drag_basis: dict | None = None) -> Design:
    token = _WATER_SEARCH_CACHE.set({})
    try:
        return _size_fixed_cell(
            cases, topo, l, t, arrangement=arrangement, rho_s=rho_s,
            k_s=k_s, prop_model=prop_model, height=height, control=control,
            max_span_m=max_span_m, max_length_m=max_length_m,
            df_mode=df_mode, _study_drag_basis=_study_drag_basis)
    finally:
        _WATER_SEARCH_CACHE.reset(token)

def _size_fixed_cell(cases, topo, l, t, arrangement="cross", rho_s=RHO_S,
                     k_s=K_STEEL, prop_model="const", height=None,
                     control: RunControl | None = None,
                     max_span_m: float | None = None,
                     max_length_m: float | None = None,
                     df_mode: str = "cfd_smooth",
                     _study_drag_basis: dict | None = None) -> Design:
    control = control or RunControl()
    control.check_cancelled()
    if not math.isfinite(rho_s) or rho_s <= 0:
        raise ValueError('rho_s must be finite and positive')
    s_hi = _resolve_envelope_cap(max_span_m, S_MAX, 'max_span_m')
    lx_max = _resolve_envelope_cap(max_length_m, LX_MAX, 'max_length_m')
    from .cases import validate_design_cases
    validate_design_cases(cases)
    if _study_drag_basis is not None:
        resolved_basis = _study_drag_basis
        effective_df_mode = resolved_basis['effective_df_mode']
    elif df_mode != 'cfd_smooth':
        resolved_basis = resolve_study_drag_basis(cases, [(topo, l, t)], df_mode=df_mode)
        effective_df_mode = resolved_basis['effective_df_mode']
    else:
        resolved_basis = None
        effective_df_mode = 'cfd_smooth'
    drag_basis_record = candidate_drag_basis(cases, topo, l, t, resolved_basis)
    geo = tpms_geometry(topo, l, t, k_s, N=GEOM_N); EPS = geo["epsilon"]
    def _sz(sv):
        return sv if height is None else height        # z(高)向跨度 (方形=s)
    cool_gov = max(cases, key=_cool_proxy)              # 0-D 预选 (无解)
    s_lo = max(0.010, N_MIN * l / 1000.0)

    lo_lx = max(2.0 * l / 1000.0, 1e-3)                 # 最小流向晶胞长 (= solve_Lx 下界)
    if s_hi < s_lo or lx_max < lo_lx:
        return _rejected(topo, l, t, arrangement, diagnostic_record('quick.cooling_unreachable', 'cooling-unreachable',
            _candidate(topo, l, t, 'span_search', 'governing_condition', condition_id=cool_gov.case,
                       target_kind=_target_kind(cool_gov), Lx_bounds_m=(lo_lx, lx_max), span_bounds_m=(s_lo, s_hi))),
            drag_basis=drag_basis_record)

    s_hi_velocity_clamp = None
    if effective_df_mode == 'experimental':
        w_lo, w_hi, win_err, s_hi_velocity_clamp = _window_s_bounds(
            cases, topo, l, t, s_lo, s_hi, arrangement, lo_lx, lx_max, height)
        if w_lo is None:
            case_err, exc_err, s_err = win_err
            return _rejected(topo, l, t, arrangement, _velocity_window_record(
                topo, l, t, 'span_search', 'velocity_window', case_err, exc_err, span_m=s_err),
                drag_basis=drag_basis_record)
    else:
        w_lo, w_hi = s_lo, s_hi

    def _lx_window_for(s):
        if effective_df_mode != 'experimental':
            return lo_lx, lx_max, None, None
        return _window_lx_bounds(cases, topo, l, t, s, arrangement, lo_lx, lx_max, height)

    def _hot_screen(s):                                 # 全 K 热侧归一化 dP @Lx=lx_lo (解析, 无解)
        lx_probe = lo_lx
        if effective_df_mode != 'cfd_smooth':
            lx_lo_s, _, _, _ = _lx_window_for(s)
            if lx_lo_s is not None:
                lx_probe = lx_lo_s
        best = None
        for c in cases:
            if effective_df_mode == 'cfd_smooth':
                dh = dP_fracs(c, topo, l, t, s, lx_probe, arrangement, height=height)[0]
            else:
                dh = dP_fracs(c, topo, l, t, s, lx_probe, arrangement, height=height, df_mode=effective_df_mode)[0]
            if best is None or dh / c.dPlim_h > best[0]:
                best = (dh / c.dPlim_h, c, dh, lx_probe)
        return best

    def _dh_min(s):
        return _hot_screen(s)[0]

    def _screen_evidence(s, screen):
        ratio, case, fraction, lx_sampled = screen
        return dict(sample_span_m=s, Lx_m=lx_sampled, limiting_sides=('A',), pressure_limit_ratio=ratio,
                    dP_hot_frac=fraction, dP_hot_limit_frac=case.dPlim_h, hot_condition_id=case.case)

    state = {
        "seed": None, "cooled": False, "water_failure": None, "pressure": {},
        "pressure_checked": False, "velocity_failure": None, "velocity_clamp": None,
    }

    def _eval_s(s):
        state["pressure_checked"] = False
        lx_lo_s, lx_hi_s, err_s, clamp_lx = _lx_window_for(s)
        if lx_lo_s is None:
            state["velocity_failure"] = (err_s[0], err_s[1], s)
            return None, None
        if clamp_lx is not None:
            state["velocity_clamp"] = (clamp_lx[0], clamp_lx[1], s)
        screen = _hot_screen(s)
        if screen[0] > 1.0:                             # 热侧 dP 超限 (任何 Lx 不可行)
            state["pressure"], state["pressure_checked"] = _screen_evidence(s, screen), True
            return None, None
        try:
            Lx_cool, r = solve_Lx(cool_gov, topo, l, t, s, arrangement, k_s=k_s,
                                  prop_model=prop_model, seed=state["seed"], height=height,
                                  control=control, max_length_m=lx_hi_s, df_mode=effective_df_mode,
                                  min_length_m=lx_lo_s)
        except QuickDesignWaterFieldError as exc:
            state["seed"] = None
            state["water_failure"] = exc, s
            return None, None
        except QuickDesignDragVelocityError as exc:
            state["seed"] = None
            state["velocity_failure"] = (cool_gov, exc, s)
            return None, None
        if Lx_cool is None:                             # governing 冷不到
            return None, None
        state["cooled"] = True
        if r is not None:
            state["seed"] = r.fields                    # 携带场 (跨 s 平滑变)
        Lx, evidence = _pressure_length(cases, topo, l, t, s, arrangement, max(Lx_cool, lx_lo_s), height=height,
                                        max_length_m=lx_hi_s, df_mode=effective_df_mode)
        if Lx is None:
            if evidence:
                state["pressure"], state["pressure_checked"] = dict(evidence, sample_span_m=s), True
            return None, None
        return _native_flow.volume(s, _sz(s), Lx), Lx

    def _water_record(stage_phase, stage):
        problem, width = state["water_failure"]
        return _search_exhausted(problem, _candidate(topo, l, t, stage_phase, stage, span_m=width))

    screen = _hot_screen(w_hi)
    if screen[0] > 1.0:                                 # 最大迎风热侧 dP 仍超 → 无解
        if s_hi_velocity_clamp is not None:
            case_err, exc_err, s_err = s_hi_velocity_clamp
            return _rejected(topo, l, t, arrangement, _velocity_window_record(
                topo, l, t, 'span_search', 'velocity_window', case_err, exc_err,
                span_m=s_err, max_in_window_span_m=w_hi), drag_basis=drag_basis_record)
        return _rejected(topo, l, t, arrangement, diagnostic_record('quick.pressure_at_max_span', 'dP>lim@s_max',
            _candidate(topo, l, t, 'span_search', 'hot_pressure_screen', arrangement=arrangement,
                       span_m=s_hi, **_screen_evidence(s_hi, screen))), drag_basis=drag_basis_record)
    a = w_lo
    if _dh_min(w_lo) > 1.0:                             # 解析二分热侧 dP 可行下界 (廉价)
        a_lo, a_hi = w_lo, w_hi
        for _ in range(30):
            m = 0.5 * (a_lo + a_hi)
            if _dh_min(m) > 1.0: a_lo = m
            else: a_hi = m
        a = a_hi
    b = w_hi
    span_bounds = (a, w_hi)                             # 黄金分割实际搜索的宽度区间
    GR, INF = 0.6180339887498949, float("inf")

    def _minimize_span(eval_fn):
        lo_s, hi_s = a, b
        best = None                                     # (V, s, Lx)

        def _upd(sv, vv, lv):
            nonlocal best
            if vv is not None and (best is None or vv < best[0]):
                best = (vv, sv, lv)

        c = hi_s - GR * (hi_s - lo_s); d = lo_s + GR * (hi_s - lo_s)
        Vc, Lc = eval_fn(c); Vd, Ld = eval_fn(d)
        _upd(c, Vc, Lc); _upd(d, Vd, Ld)
        for _ in range(GOLDEN_IT):
            fc = Vc if Vc is not None else INF
            fd = Vd if Vd is not None else INF
            if fc == INF and fd == INF:                 # 皆不可行 → 推向更大 s (冷却随 s↑ 改善)
                lo_s, c, Vc, Lc = c, d, Vd, Ld
                d = lo_s + GR * (hi_s - lo_s); Vd, Ld = eval_fn(d); _upd(d, Vd, Ld)
            elif fc <= fd:                              # min 在 [lo_s,d] 内 → 收右界
                hi_s, d, Vd, Ld = d, c, Vc, Lc
                c = hi_s - GR * (hi_s - lo_s); Vc, Lc = eval_fn(c); _upd(c, Vc, Lc)
            else:                                       # min 在 [c,hi_s] 内 → 收左界
                lo_s, c, Vc, Lc = c, d, Vd, Ld
                d = lo_s + GR * (hi_s - lo_s); Vd, Ld = eval_fn(d); _upd(d, Vd, Ld)
            if hi_s - lo_s < S_REFINE_TOL:
                break
        _upd(w_hi, *eval_fn(w_hi))
        return best

    def _final_case(c, s_sel, lx_sel, *, record_water_failure=True):
        control.check_cancelled()
        condition = _candidate(topo, l, t, 'final', 'final_forward', condition_id=c.case,
                               span_m=s_sel, Lx_m=lx_sel)
        try:
            with warning_scope({}) as records:
                r = forward(c, topo, l, t, s_sel, lx_sel, arrangement, k_s=k_s,
                            prop_model=prop_model, height=height, df_mode=effective_df_mode, control=control)
        except QuickDesignWaterFieldError as exc:
            if not record_water_failure:
                return None
            reason = f'water-state-invalid@final: {exc}'
            facts = exc.details
            record = diagnostic_record('quick.water_invalid_final', reason, dict(
                condition, **{name: facts[name] for name in ('pass', 'side', 'cell_index', 'T_K', 'P_abs_Pa', 'layout')},
                causes=(exc.diagnostic,)))
            entry = dict(
                case=c.case, hot_fluid=c.hot_fluid, cold_fluid=c.cold_fluid,
                **{key: math.nan for key in (
                    'T_air_out', 'T_cold_out', 'Q_W', 'Q_cold_W', 'dP_hot_frac',
                    'dP_hot_pa', 'dP_cold_frac', 'dP_cold_pa', 'Re_hot', 'Re_cold')},
                energy_imbalance_rel=None, energy_imbalance_status='insufficient_data',
                energy_imbalance_reason=str(exc), warnings=warning_messages(records),
                run_status={'execution': 'failed', 'converged': False},
                acceptance_reasons=[reason], acceptance_records=(record,),
                warning_records=_warning_records(records, (), c.case))
            return False, True, entry, [reason], (record,), (), math.nan, math.nan, math.nan, math.nan, math.nan
        except QuickDesignDragVelocityError as exc:
            if not record_water_failure:
                return None
            reason = f'df-velocity-window@final: {exc}'
            record = _velocity_window_record(
                topo, l, t, 'final', 'final_forward', c, exc, span_m=s_sel, Lx_m=lx_sel)
            entry = dict(
                case=c.case, hot_fluid=c.hot_fluid, cold_fluid=c.cold_fluid,
                **{key: math.nan for key in (
                    'T_air_out', 'T_cold_out', 'Q_W', 'Q_cold_W', 'dP_hot_frac',
                    'dP_hot_pa', 'dP_cold_frac', 'dP_cold_pa', 'Re_hot', 'Re_cold')},
                energy_imbalance_rel=None, energy_imbalance_status='insufficient_data',
                energy_imbalance_reason=str(exc), warnings=warning_messages(records),
                run_status={'execution': 'failed', 'converged': False},
                acceptance_reasons=[reason], acceptance_records=(record,),
                warning_records=_warning_records(records, (), c.case))
            return False, True, entry, [reason], (record,), (), math.nan, math.nan, math.nan, math.nan, math.nan
        values = (r.T_out_hot, r.T_out_cold, r.Q_hot, r.Q_cold,
                  r.dP_hot_frac, r.dP_cold_frac, r.Re_hot, r.Re_cold)
        target = {}

        def temperature_target(case=c):
            target['K'] = t_target(case)
            return target['K']
        codes, warning_flags, exceeded, nonfinite = final_condition(
            values, converged=r.run_status.get('converged', False),
            temperature_target=temperature_target if c.dT is not None else None, duty_target=c.Q,
            pressure_limits=(c.dPlim_h, c.dPlim_c),
            re_bounds=(nu_re_window(c.hot_fluid), nu_re_window(c.cold_fluid)), degeneration=DP_DEGEN_FRAC)
        reasons = [_FINAL_REASONS[code] for code in codes]
        records_final = tuple(diagnostic_record(code, reason, dict(
            condition, **_final_evidence(code, r, c, target, exceeded, nonfinite)))
            for code, reason in zip(codes, reasons))
        case_warns = tuple(label for label, active in zip(_FINAL_WARNINGS, warning_flags, strict=True) if active)
        energy = r.energy_imbalance
        entry = dict(
            case=c.case, hot_fluid=c.hot_fluid, cold_fluid=c.cold_fluid,
            T_air_out=r.T_out_hot, T_cold_out=r.T_out_cold, Q_W=r.Q_hot,
            Q_cold_W=r.Q_cold,
            energy_imbalance_rel=energy.value if energy is not None else None,
            energy_imbalance_status=energy.status if energy is not None else 'insufficient_data',
            energy_imbalance_reason=energy.reason if energy is not None else '未提供能量不平衡诊断',
            dP_hot_frac=r.dP_hot_frac, dP_hot_pa=r.dP_hot_frac * c.P_in_h,
            dP_cold_frac=r.dP_cold_frac, dP_cold_pa=r.dP_cold_frac * c.P_in_c,
            Re_hot=r.Re_hot, Re_cold=r.Re_cold,
            warnings=list(dict.fromkeys((*warning_messages(records), *r.warnings))),
            run_status=r.run_status, acceptance_reasons=reasons, acceptance_records=records_final,
            warning_records=_warning_records(records, r.diagnostic_records, c.case))
        return (not reasons, False, entry, reasons, records_final, case_warns,
                r.dP_hot_frac, r.dP_cold_frac, r.T_out_hot, r.Re_hot, r.Re_cold)

    def _finalize(s_sel, lx_sel) -> Design:
        percase, dPh, dPc, Tout_max = [], 0.0, 0.0, 0.0
        failures, rejected = [], []
        re_h_max = re_c_max = 0.0
        warns = set()                                   # A 外推 + B 退化 标记
        for c in cases:
            (_, water_failed, entry, reasons, records_final, case_warns,
             dph_i, dpc_i, tout_i, reh_i, rec_i) = _final_case(c, s_sel, lx_sel)
            percase.append(entry)
            failures.extend(f'case {c.case}: {reason}' for reason in reasons)
            rejected.extend(records_final)
            warns.update(case_warns)
            if water_failed:
                dPh = dPc = Tout_max = re_h_max = re_c_max = math.nan
            else:
                dPh = max(dPh, dph_i); dPc = max(dPc, dpc_i)
                Tout_max = max(Tout_max, tout_i)
                re_h_max = max(re_h_max, reh_i); re_c_max = max(re_c_max, rec_i)
        V = _native_flow.volume(s_sel, _sz(s_sel), lx_sel)
        return _with_drag_basis(
            Design(not failures, topo, l, t, s_sel, lx_sel, arrangement,
                   V, (1.0 - EPS) * V * rho_s, dPh, dPc, Tout_max, reason='; '.join(failures),
                   percase=percase, height=(height or 0.0),
                   Re_hot_max=re_h_max, Re_cold_max=re_c_max,
                   validity=";".join(sorted(warns)),
                   code=rejected[0]['code'] if rejected else None, details=tuple(rejected)),
            drag_basis_record,
        )

    def _certify(s_sel, lx_sel) -> Design | None:
        gov_idx = next(i for i, c in enumerate(cases) if c is cool_gov)
        order = (gov_idx, *(i for i in range(len(cases)) if i != gov_idx))
        evaluated = {}
        for idx in order:
            item = _final_case(cases[idx], s_sel, lx_sel, record_water_failure=False)
            if item is None or not item[0]:
                return None
            evaluated[idx] = item
        percase, warns = [], set()
        dPh = dPc = Tout_max = re_h_max = re_c_max = 0.0
        for idx in range(len(cases)):
            (_, _, entry, _, _, case_warns,
             dph_i, dpc_i, tout_i, reh_i, rec_i) = evaluated[idx]
            percase.append(entry)
            warns.update(case_warns)
            dPh = max(dPh, dph_i); dPc = max(dPc, dpc_i)
            Tout_max = max(Tout_max, tout_i)
            re_h_max = max(re_h_max, reh_i); re_c_max = max(re_c_max, rec_i)
        V = _native_flow.volume(s_sel, _sz(s_sel), lx_sel)
        return _with_drag_basis(
            Design(True, topo, l, t, s_sel, lx_sel, arrangement,
                   V, (1.0 - EPS) * V * rho_s, dPh, dPc, Tout_max, reason='',
                   percase=percase, height=(height or 0.0),
                   Re_hot_max=re_h_max, Re_cold_max=re_c_max,
                   validity=";".join(sorted(warns)),
                   code=None, details=()),
            drag_basis_record,
        )

    class _Phase1ProbeError(Exception):
        pass

    def _eval_s_dp(sv):
        control.check_cancelled()
        lx_lo_s, lx_hi_s, err_s, _ = _lx_window_for(sv)
        if lx_lo_s is None:
            return None, None
        with warning_scope({}), np.errstate(all='ignore'):
            try:
                lx_dp, _ = _pressure_length(cases, topo, l, t, sv, arrangement, lx_lo_s, height=height,
                                            max_length_m=lx_hi_s, df_mode=effective_df_mode)
            except (ValueError, ArithmeticError, RuntimeError) as exc:
                if isinstance(exc, CancelledError):
                    raise
                raise _Phase1ProbeError() from exc
        if lx_dp is None:
            return None, None
        return _native_flow.volume(sv, _sz(sv), lx_dp), lx_dp

    if _certificate_inputs_allowed(cases, geo, s_lo, lo_lx, arrangement, k_s, prop_model, height):
        try:
            dp_best = _minimize_span(_eval_s_dp)
        except _Phase1ProbeError:
            dp_best = None
        if dp_best is not None:
            _, s_dp, lx_dp = dp_best
            cert = _certify(s_dp, lx_dp)
            if cert is not None:
                control.check_cancelled()
                return cert

    best = _minimize_span(_eval_s)
    if best is None:
        if state["water_failure"] is not None:
            record = _water_record('span_search', 'governing_condition')
        elif state["velocity_failure"] is not None:
            case_err, exc_err, s_err = state["velocity_failure"]
            record = _velocity_window_record(
                topo, l, t, 'span_search', 'velocity_window', case_err, exc_err, span_m=s_err)
        elif s_hi_velocity_clamp is not None:
            case_err, exc_err, s_err = s_hi_velocity_clamp
            record = _velocity_window_record(
                topo, l, t, 'span_search', 'velocity_window', case_err, exc_err,
                span_m=s_err, max_in_window_span_m=w_hi)
        elif state["velocity_clamp"] is not None:
            case_err, exc_err, s_err = state["velocity_clamp"]
            record = _velocity_window_record(
                topo, l, t, 'span_search', 'velocity_window', case_err, exc_err, span_m=s_err)
        elif not state["cooled"]:
            record = diagnostic_record('quick.cooling_unreachable', 'cooling-unreachable', _candidate(
                topo, l, t, 'span_search', 'governing_condition', condition_id=cool_gov.case,
                target_kind=_target_kind(cool_gov), Lx_bounds_m=(lo_lx, lx_max), span_bounds_m=span_bounds))
        else:
            record = diagnostic_record('quick.pressure_at_max_span', 'dP>lim@s_max', _candidate(
                topo, l, t, 'span_search', 'pressure_length', arrangement=arrangement, span_m=s_hi,
                span_limit_pressure='rejected' if state["pressure_checked"] else 'not_checked',
                **{'limiting_sides': (), **state["pressure"]}))
        return _rejected(topo, l, t, arrangement, record, drag_basis=drag_basis_record)
    _, s_star, _ = best
    s_seed = state["seed"]
    all_condition = {}                                  # 最近一次全-K 定尺的证据

    def _allK(s):
        all_condition.clear()
        all_condition["span_m"] = s
        lx_lo_s, lx_hi_s, err_s, clamp_lx = _lx_window_for(s)
        if lx_lo_s is None:
            state["velocity_failure"] = (err_s[0], err_s[1], s)
            return None, None
        if clamp_lx is not None:
            state["velocity_clamp"] = (clamp_lx[0], clamp_lx[1], s)
        try:
            Lxf, governing = _Lx_all(cases, topo, l, t, s, arrangement, k_s=k_s,
                                     prop_model=prop_model, seed=s_seed, height=height, control=control,
                                     max_length_m=lx_hi_s, df_mode=effective_df_mode,
                                     min_length_m=lx_lo_s)
        except QuickDesignWaterFieldError as exc:
            state["water_failure"] = exc, s
            return None, None
        except QuickDesignDragVelocityError as exc:
            state["velocity_failure"] = (cases[0], exc, s)
            return None, None
        all_condition["governing"] = governing
        if Lxf is None or Lxf > lx_hi_s:
            return None, None
        Lx, all_condition["pressure"] = _pressure_length(cases, topo, l, t, s, arrangement, max(Lxf, lx_lo_s),
                                                         height=height, max_length_m=lx_hi_s,
                                                         df_mode=effective_df_mode)
        return Lxf, Lx

    def _all_condition_record(reason):
        if state["water_failure"] is not None:
            return _water_record('all_condition', 'all_condition_bracket')
        if state["velocity_failure"] is not None:
            case_err, exc_err, s_err = state["velocity_failure"]
            return _velocity_window_record(
                topo, l, t, 'all_condition', 'all_condition_bracket', case_err, exc_err, span_m=s_err)
        if s_hi_velocity_clamp is not None:
            case_err, exc_err, s_err = s_hi_velocity_clamp
            return _velocity_window_record(
                topo, l, t, 'all_condition', 'all_condition_bracket', case_err, exc_err,
                span_m=s_err, max_in_window_span_m=w_hi)
        details = _candidate(topo, l, t, 'all_condition', 'all_condition_bracket', span_m=all_condition["span_m"])
        if reason == 'cooling-unreachable':
            governing = all_condition["governing"]
            return diagnostic_record('quick.cooling_unreachable', reason, dict(
                details, condition_id=governing.case, target_kind=_target_kind(governing),
                Lx_bounds_m=(lo_lx, lx_max), span_bounds_m=(s_star_search, w_hi)))
        return diagnostic_record('quick.pressure_final', reason, dict(
            details, **{'limiting_sides': (), **all_condition.get("pressure", {})}))

    state["water_failure"] = None
    state["velocity_failure"] = None
    s_star_search = s_star
    Lx_floor, Lx_star = _allK(s_star)
    if Lx_star is None:
        lo_inf, s_feas = s_star, None
        s = s_star
        for _ in range(10):
            s = min(s * 1.08, w_hi)
            if _allK(s)[1] is not None:
                s_feas = s; break
            lo_inf = s
            if s >= w_hi - 1e-9:
                break
        if s_feas is None:
            Lx_floor, Lx_star = _allK(w_hi)
            if Lx_star is None:
                return _rejected(topo, l, t, arrangement, _all_condition_record(
                    "dP>lim@final" if Lx_floor is not None else "cooling-unreachable"),
                    drag_basis=drag_basis_record)
            s_feas = w_hi
        lo, hi = lo_inf, s_feas                          # 小区间二分边界 (~1.5mm 够)
        for _ in range(12):
            m = 0.5 * (lo + hi)
            if _allK(m)[1] is None: lo = m
            else: hi = m
            if hi - lo < 0.0015: break
        s_star = hi
        Lx_floor, Lx_star = _allK(s_star)
        if Lx_star is None:                              # 安全兜底
            return _rejected(topo, l, t, arrangement, _all_condition_record("dP>lim@final"),
                             drag_basis=drag_basis_record)
    return _finalize(s_star, Lx_star)
