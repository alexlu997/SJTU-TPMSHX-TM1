from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from typing import Any

import numpy as np

ROUND_OUTER_DIM_M_STEP = Decimal('0.001')
ROUND_L_CELL_MM_STEP = Decimal('0.1')
ROUND_T_WALL_MM_STEP = Decimal('0.05')
ROUND_PORT_LENGTH_MM_STEP = Decimal('1')
ROUNDING_RULES_SPEC: dict[str, Any] = {
    'outer_dim_mm_step': 1.0, 'L_cell_mm_step': 0.1, 't_wall_mm_step': 0.05,
    'port_edge_mm_step': 1.0, 'port_length_mm_step': 1.0, 'port_center_mm_step': 0.5,
    'template_ports_rounded': True, 'full_open_port_rounding': False,
    'tie_mode': 'round_half_up', 'port_edge_tie_order': 'independent_half_up_then_nearest_in_box',
    'bound_rule': 'clamp_inward_to_nearest_in_box_step',
}
_STEP_BY_VAR = {
    'L_dom_m': ROUND_OUTER_DIM_M_STEP, 'H_dom_m': ROUND_OUTER_DIM_M_STEP, 'Lz_m': ROUND_OUTER_DIM_M_STEP,
    'L_cell_mm': ROUND_L_CELL_MM_STEP, 't_wall_mm': ROUND_T_WALL_MM_STEP,
}
_PORT_ROUNDED_VARS = frozenset({'w_frac', 'in_ctr_frac', 'out_ctr_frac'})


def _cross_spans_for_rounding(direction: int, L_dom: float, H_dom: float, Lz: float) -> tuple[float, float]:
    axis = int(direction) // 2
    return (float(H_dom), float(Lz)) if axis == 0 else ((float(L_dom), float(Lz)) if axis == 1 else (float(L_dom), float(H_dom)))


def _decimal_frac_in_bounds(num_dec: Decimal, den_dec: Decimal, lo: float, hi: float) -> float:
    return min(max(float(num_dec / den_dec), float(lo)), float(hi))


def _round_decimal_in_bounds(raw_val: float, lo: float, hi: float, step: Decimal) -> tuple[float | None, bool, bool]:
    lo_d, hi_d, raw_d = Decimal(str(float(lo))), Decimal(str(float(hi))), Decimal(str(float(raw_val)))
    k_min = int((lo_d / step).to_integral_value(rounding=ROUND_CEILING))
    while Decimal(k_min) * step < lo_d:
        k_min += 1
    while Decimal(k_min - 1) * step >= lo_d:
        k_min -= 1
    k_max = int((hi_d / step).to_integral_value(rounding=ROUND_FLOOR))
    while Decimal(k_max) * step > hi_d:
        k_max -= 1
    while Decimal(k_max + 1) * step <= hi_d:
        k_max += 1
    if k_min > k_max:
        return None, False, False
    k_near = int((raw_d / step).quantize(Decimal('1'), rounding=ROUND_HALF_UP))
    k_use = min(max(k_near, k_min), k_max)
    return min(max(float(Decimal(k_use) * step), float(lo)), float(hi)), (k_use != k_near), True


def _is_full_open_pair(ctr_frac: float, w_frac: float) -> bool:
    return abs(float(w_frac) - 1.0) <= 1e-12 and abs(float(ctr_frac) - 0.5) <= 1e-12


def _decimal_int_w_bounds(span_mm: Decimal, s_max: int, w_bounds: tuple[float, float] | None) -> tuple[int, int]:
    w_min, w_max = 1, s_max
    if w_bounds is not None:
        lo_d, hi_d = Decimal(str(float(w_bounds[0]))), Decimal(str(float(w_bounds[1])))
        w_min = max(1, int((lo_d * span_mm).to_integral_value(rounding=ROUND_CEILING)))
        while Decimal(w_min) / span_mm < lo_d:
            w_min += 1
        while w_min > 1 and Decimal(w_min - 1) / span_mm >= lo_d:
            w_min -= 1
        w_max = min(s_max, int((hi_d * span_mm).to_integral_value(rounding=ROUND_FLOOR)))
        while w_max >= 1 and Decimal(w_max) / span_mm > hi_d:
            w_max -= 1
        while w_max + 1 <= s_max and Decimal(w_max + 1) / span_mm <= hi_d:
            w_max += 1
    return w_min, w_max


def _decimal_int_elo_bounds(w_mm: int, span_mm: Decimal, s_max: int, ctr_bounds: tuple[float, float] | None) -> tuple[int, int]:
    elo_min, elo_max = 0, s_max - w_mm
    if elo_min > elo_max:
        return 1, 0
    if ctr_bounds is not None:
        lo_d, hi_d = Decimal(str(float(ctr_bounds[0]))), Decimal(str(float(ctr_bounds[1])))
        two_span, half_w = Decimal('2') * span_mm, Decimal(w_mm) / Decimal('2')
        elo_min = max(0, int((lo_d * span_mm - half_w).to_integral_value(rounding=ROUND_CEILING)))
        while Decimal(2 * elo_min + w_mm) / two_span < lo_d:
            elo_min += 1
        while elo_min > 0 and Decimal(2 * (elo_min - 1) + w_mm) / two_span >= lo_d:
            elo_min -= 1
        elo_max = min(s_max - w_mm, int((hi_d * span_mm - half_w).to_integral_value(rounding=ROUND_FLOOR)))
        while elo_max >= 0 and Decimal(2 * elo_max + w_mm) / two_span > hi_d:
            elo_max -= 1
        while elo_max + 1 <= s_max - w_mm and Decimal(2 * (elo_max + 1) + w_mm) / two_span <= hi_d:
            elo_max += 1
    return elo_min, elo_max


def _best_elo_for_width(raw_ctr_mm: Decimal, w_mm: int, elo_min: int, elo_max: int) -> tuple[int, bool]:
    near = int((raw_ctr_mm - Decimal(w_mm) / Decimal('2')).quantize(Decimal('1'), rounding=ROUND_HALF_UP))
    use = min(max(near, elo_min), elo_max)
    return use, (use != near)


def _round_single_port_edges_mm(
    ctr_frac: float, w_frac: float, span_m: float, *,
    w_bounds: tuple[float, float] | None = None, ctr_bounds: tuple[float, float] | None = None,
) -> tuple[int, int, bool, bool, bool]:
    span_mm = Decimal(str(float(span_m))) * Decimal('1000')
    s_max = int(span_mm.to_integral_value(rounding=ROUND_FLOOR))
    if s_max < 1:
        return 0, 0, False, False, False
    raw_ctr_mm, raw_w_mm = Decimal(str(float(ctr_frac))) * span_mm, Decimal(str(float(w_frac))) * span_mm
    raw_lo, raw_hi = raw_ctr_mm - raw_w_mm / Decimal('2'), raw_ctr_mm + raw_w_mm / Decimal('2')
    w_min, w_max = _decimal_int_w_bounds(span_mm, s_max, w_bounds)
    if w_min > w_max:
        return 0, 0, False, False, False
    ind_lo, ind_hi = int(raw_lo.quantize(Decimal('1'), rounding=ROUND_HALF_UP)), int(raw_hi.quantize(Decimal('1'), rounding=ROUND_HALF_UP))
    if w_min <= ind_hi - ind_lo <= w_max:
        lo_b, hi_b = _decimal_int_elo_bounds(ind_hi - ind_lo, span_mm, s_max, ctr_bounds)
        if lo_b <= ind_lo <= hi_b:
            return ind_lo, ind_hi, False, False, True

    w_start = min(max(int(raw_w_mm.quantize(Decimal('1'), rounding=ROUND_HALF_UP)), w_min), w_max)
    best_key, best_pair = None, None

    def _eval(wc: int) -> None:
        nonlocal best_key, best_pair
        lo_b, hi_b = _decimal_int_elo_bounds(wc, span_mm, s_max, ctr_bounds)
        if lo_b > hi_b:
            return
        e_lo, _ = _best_elo_for_width(raw_ctr_mm, wc, lo_b, hi_b)
        e_hi = e_lo + wc
        key = ((Decimal(e_lo) - raw_lo) ** 2 + (Decimal(e_hi) - raw_hi) ** 2, -e_lo, -e_hi)
        if best_key is None or key < best_key:
            best_key, best_pair = key, (e_lo, e_hi)

    _eval(w_start)
    for d in range(1, max(w_start - w_min, w_max - w_start) + 1):
        if best_key is not None and Decimal('0.5') * (max(Decimal('0'), Decimal(d) - Decimal('1')) ** 2) > best_key[0]:
            break
        if w_start - d >= w_min:
            _eval(w_start - d)
        if w_start + d <= w_max:
            _eval(w_start + d)
    if best_pair is None:
        return 0, 0, False, False, False
    e_lo, e_hi = best_pair
    w_use, w_clamped, c_clamped = e_hi - e_lo, False, False
    if w_bounds is not None or ctr_bounds is not None:
        u_lo, u_hi, _, _, u_ok = _round_single_port_edges_mm(ctr_frac, w_frac, span_m)
        if u_ok:
            w_clamped = w_bounds is not None and w_use != (u_hi - u_lo)
            if ctr_bounds is not None:
                _, cc = _best_elo_for_width(raw_ctr_mm, w_use, *_decimal_int_elo_bounds(w_use, span_mm, s_max, ctr_bounds))
                c_clamped = cc or ((e_lo + e_hi) != (u_lo + u_hi) and not w_clamped)
    return e_lo, e_hi, w_clamped, c_clamped, True


def _round_paired_ports_edges_mm(
    in_ctr_frac: float, out_ctr_frac: float, w_frac: float, span_m: float, *,
    w_bounds: tuple[float, float] | None = None,
    in_ctr_bounds: tuple[float, float] | None = None, out_ctr_bounds: tuple[float, float] | None = None,
) -> tuple[int, int, int, int, list[str], bool]:
    span_mm = Decimal(str(float(span_m))) * Decimal('1000')
    s_max = int(span_mm.to_integral_value(rounding=ROUND_FLOOR))
    if s_max < 1:
        return 0, 0, 0, 0, [], False
    raw_w = Decimal(str(float(w_frac))) * span_mm
    raw_ic, raw_oc = Decimal(str(float(in_ctr_frac))) * span_mm, Decimal(str(float(out_ctr_frac))) * span_mm
    hw = raw_w / Decimal('2')
    r_ilo, r_ihi, r_olo, r_ohi = raw_ic - hw, raw_ic + hw, raw_oc - hw, raw_oc + hw
    w_min, w_max = _decimal_int_w_bounds(span_mm, s_max, w_bounds)
    if w_min > w_max:
        return 0, 0, 0, 0, [], False
    i_ilo, i_ihi, i_olo, i_ohi = (int(v.quantize(Decimal('1'), rounding=ROUND_HALF_UP)) for v in (r_ilo, r_ihi, r_olo, r_ohi))
    if i_ihi - i_ilo == i_ohi - i_olo and w_min <= i_ihi - i_ilo <= w_max:
        imn, imx = _decimal_int_elo_bounds(i_ihi - i_ilo, span_mm, s_max, in_ctr_bounds)
        omn, omx = _decimal_int_elo_bounds(i_ihi - i_ilo, span_mm, s_max, out_ctr_bounds)
        if imn <= i_ilo <= imx and omn <= i_olo <= omx:
            return i_ilo, i_ihi, i_olo, i_ohi, [], True

    w_start = min(max(int(raw_w.quantize(Decimal('1'), rounding=ROUND_HALF_UP)), w_min), w_max)
    best_key, best_quad = None, None

    def _eval(wc: int) -> None:
        nonlocal best_key, best_quad
        imn, imx = _decimal_int_elo_bounds(wc, span_mm, s_max, in_ctr_bounds)
        omn, omx = _decimal_int_elo_bounds(wc, span_mm, s_max, out_ctr_bounds)
        if imn > imx or omn > omx:
            return
        ilo, _ = _best_elo_for_width(raw_ic, wc, imn, imx)
        olo, _ = _best_elo_for_width(raw_oc, wc, omn, omx)
        ihi, ohi = ilo + wc, olo + wc
        sq = (Decimal(ilo) - r_ilo) ** 2 + (Decimal(ihi) - r_ihi) ** 2 + (Decimal(olo) - r_olo) ** 2 + (Decimal(ohi) - r_ohi) ** 2
        key = (sq, -ilo, -ihi, -olo, -ohi)
        if best_key is None or key < best_key:
            best_key, best_quad = key, (ilo, ihi, olo, ohi)

    _eval(w_start)
    for d in range(1, max(w_start - w_min, w_max - w_start) + 1):
        if best_key is not None and (max(Decimal('0'), Decimal(d) - Decimal('1')) ** 2) > best_key[0]:
            break
        if w_start - d >= w_min:
            _eval(w_start - d)
        if w_start + d <= w_max:
            _eval(w_start + d)
    if best_quad is None:
        return 0, 0, 0, 0, [], False
    ilo, ihi, olo, ohi = best_quad
    w_use, clamped = ihi - ilo, []
    if w_bounds is not None or in_ctr_bounds is not None or out_ctr_bounds is not None:
        u_ilo, u_ihi, _, _, _, u_ok = _round_paired_ports_edges_mm(in_ctr_frac, out_ctr_frac, w_frac, span_m)
        if u_ok:
            if w_bounds is not None and w_use != (u_ihi - u_ilo):
                clamped.append('w_frac')
            for name, rc, bnd in (('in_ctr_frac', raw_ic, in_ctr_bounds), ('out_ctr_frac', raw_oc, out_ctr_bounds)):
                if bnd is not None and _best_elo_for_width(rc, w_use, *_decimal_int_elo_bounds(w_use, span_mm, s_max, bnd))[1]:
                    clamped.append(name)
    return ilo, ihi, olo, ohi, clamped, True


def round_parametric_geometry_details(space: Any, x_decision: Sequence[float] | np.ndarray) -> dict[str, Any]:
    raw_params = space.decode_decision(x_decision)
    raw_x = [float(v) for v in np.asarray(x_decision, dtype=np.float64).tolist()]
    raw_tpl, bounds_by_var = deepcopy(space.port_template), dict(zip(space.variables, space.bounds))
    rounded_by_var: dict[str, float] = {}
    bound_clamped: list[str] = []
    bound_errors: list[str] = []

    for name, (lo, hi), raw_val in zip(space.variables, space.bounds, raw_x):
        if name in _STEP_BY_VAR:
            val_r, clamped, ok = _round_decimal_in_bounds(raw_val, lo, hi, _STEP_BY_VAR[name])
            if not ok or val_r is None:
                bound_errors.append(f'rounding_no_grid_point_in_bounds:{name}[{lo:g},{hi:g}]')
            else:
                rounded_by_var[name] = val_r
                if clamped:
                    bound_clamped.append(name)
        elif name not in _PORT_ROUNDED_VARS:
            rounded_by_var[name] = float(raw_val)

    rL = rounded_by_var.get('L_dom_m', raw_params['L_dom_m'])
    rH = rounded_by_var.get('H_dom_m', raw_params['H_dom_m'])
    rLz = rounded_by_var.get('Lz_m', raw_params['Lz_m'])
    raw_ports_mm: dict[str, Any] = {}
    rnd_ports_mm: dict[str, Any] = {}
    rounded_tpl: dict[str, Any] = deepcopy(space.port_template)

    def _rec_raw(dst: dict[str, float], pfx: str, cf: float, wf: float, span_m: float) -> None:
        sd = Decimal(str(float(span_m))) * Decimal('1000')
        cd, wd = Decimal(str(float(cf))) * sd, Decimal(str(float(wf))) * sd
        dst.update({f'{pfx}_ctr_mm': float(cd), f'{pfx}_w_mm': float(wd), f'{pfx}_lo_mm': float(cd - wd / Decimal('2')), f'{pfx}_hi_mm': float(cd + wd / Decimal('2'))})

    def _rec_rnd(dst: dict[str, float], pfx: str, lo: int, hi: int) -> None:
        dst.update({f'{pfx}_lo_mm': float(lo), f'{pfx}_hi_mm': float(hi), f'{pfx}_w_mm': float(hi - lo), f'{pfx}_ctr_mm': float(Decimal(lo + hi) / Decimal('2'))})

    if space.port_template['kind'] != 'full_open':
        frac_a, frac_b = space._port_fraction_state(raw_params)
        w_act, ic_act, oc_act = 'w_frac' in bounds_by_var, 'in_ctr_frac' in bounds_by_var, 'out_ctr_frac' in bounds_by_var
        new_tpl: dict[str, Any] = {'kind': 'partial_template'}
        for side_key, ft in (('side_A', frac_a), ('side_B', frac_b)):
            _, d, ic, iw, oc, ow, izc, izw, ozc, ozw = ft
            in_full, out_full, iz_full, oz_full = _is_full_open_pair(ic, iw), _is_full_open_pair(oc, ow), _is_full_open_pair(izc, izw), _is_full_open_pair(ozc, ozw)
            if side_key == 'side_A' and in_full and out_full and iz_full and oz_full and 'side_A' not in space.port_template:
                continue
            raw_c1, raw_c2 = _cross_spans_for_rounding(d, raw_params['L_dom_m'], raw_params['H_dom_m'], raw_params['Lz_m'])
            c1, c2 = _cross_spans_for_rounding(d, rL, rH, rLz)
            c1_mm, c2_mm = Decimal(str(float(c1))) * Decimal('1000'), Decimal(str(float(c2))) * Decimal('1000')
            spec: dict[str, Any] = {'dir': int(d)}
            s_raw: dict[str, float] = {'c1_m': float(raw_c1)}
            s_rnd: dict[str, float] = {'c1_m': float(c1)}

            if side_key == 'side_B' and w_act:
                w_bnd, in_bnd, out_bnd = bounds_by_var['w_frac'], bounds_by_var.get('in_ctr_frac'), bounds_by_var.get('out_ctr_frac')
                _rec_raw(s_raw, 'in', ic, iw, raw_c1); _rec_raw(s_raw, 'out', oc, ow, raw_c1)
                ilo, ihi, olo, ohi, pcl, ok = _round_paired_ports_edges_mm(ic, oc, iw, c1, w_bounds=w_bnd, in_ctr_bounds=in_bnd, out_ctr_bounds=out_bnd)
                if not ok:
                    bound_errors.append(f'rounding_no_grid_point_in_bounds:side_B_ports(w_frac[{w_bnd[0]:g},{w_bnd[1]:g}])')
                else:
                    w_r = _decimal_frac_in_bounds(Decimal(ihi - ilo), c1_mm, *w_bnd)
                    ic_r = _decimal_frac_in_bounds(Decimal(ilo + ihi), Decimal('2') * c1_mm, *(in_bnd or (0.0, 1.0)))
                    oc_r = _decimal_frac_in_bounds(Decimal(olo + ohi), Decimal('2') * c1_mm, *(out_bnd or (0.0, 1.0)))
                    spec.update(in_w_frac=w_r, out_w_frac=w_r, in_ctr_frac=ic_r, out_ctr_frac=oc_r)
                    rounded_by_var['w_frac'] = w_r
                    if ic_act:
                        rounded_by_var['in_ctr_frac'] = ic_r
                    if oc_act:
                        rounded_by_var['out_ctr_frac'] = oc_r
                    for cn in pcl:
                        if cn not in bound_clamped:
                            bound_clamped.append(cn)
                    _rec_rnd(s_rnd, 'in', ilo, ihi); _rec_rnd(s_rnd, 'out', olo, ohi)
            else:
                for pfx, cf, wf, is_full, act, vname in (('in', ic, iw, in_full, ic_act, 'in_ctr_frac'), ('out', oc, ow, out_full, oc_act, 'out_ctr_frac')):
                    if is_full and not (side_key == 'side_B' and act):
                        spec[f'{pfx}_ctr_frac'], spec[f'{pfx}_w_frac'] = 0.5, 1.0
                    else:
                        bnd = bounds_by_var.get(vname) if side_key == 'side_B' else None
                        _rec_raw(s_raw, pfx, cf, wf, raw_c1)
                        elo, ehi, _, cc, ok = _round_single_port_edges_mm(cf, wf, c1, ctr_bounds=bnd)
                        if not ok:
                            bound_errors.append(f'rounding_no_grid_point_in_bounds:{side_key}.{pfx}')
                        else:
                            spec[f'{pfx}_w_frac'] = _decimal_frac_in_bounds(Decimal(ehi - elo), c1_mm, 0.0, 1.0)
                            spec[f'{pfx}_ctr_frac'] = _decimal_frac_in_bounds(Decimal(elo + ehi), Decimal('2') * c1_mm, *(bnd or (0.0, 1.0)))
                            if side_key == 'side_B' and act:
                                rounded_by_var[vname] = spec[f'{pfx}_ctr_frac']
                                if cc and vname not in bound_clamped:
                                    bound_clamped.append(vname)
                            _rec_rnd(s_rnd, pfx, elo, ehi)

            for pfx, cf, wf, is_full in (('in_z', izc, izw, iz_full), ('out_z', ozc, ozw, oz_full)):
                if not is_full:
                    s_raw['c2_m'], s_rnd['c2_m'] = float(raw_c2), float(c2)
                    _rec_raw(s_raw, pfx, cf, wf, raw_c2)
                    elo, ehi, _, _, ok = _round_single_port_edges_mm(cf, wf, c2)
                    if not ok:
                        bound_errors.append(f'rounding_no_grid_point_in_bounds:{side_key}.{pfx}')
                    else:
                        spec[f'{pfx}_w_frac'] = _decimal_frac_in_bounds(Decimal(ehi - elo), c2_mm, 0.0, 1.0)
                        spec[f'{pfx}_ctr_frac'] = _decimal_frac_in_bounds(Decimal(elo + ehi), Decimal('2') * c2_mm, 0.0, 1.0)
                        _rec_rnd(s_rnd, pfx, elo, ehi)

            if side_key == 'side_B':
                for d_mm in (s_raw, s_rnd):
                    if 'in_w_mm' in d_mm and d_mm.get('in_w_mm') == d_mm.get('out_w_mm'):
                        d_mm['w_mm'] = d_mm['in_w_mm']
                raw_ports_mm.update(s_raw); rnd_ports_mm.update(s_rnd)
            elif len(s_raw) > 1 or len(s_rnd) > 1:
                raw_ports_mm['side_A'], rnd_ports_mm['side_A'] = s_raw, s_rnd
            new_tpl[side_key] = spec
        rounded_tpl = new_tpl

    if bound_errors:
        return {
            'ok': False, 'reasons': bound_errors, 'raw_x_decision': raw_x, 'rounded_x_decision': None,
            'raw_params': raw_params, 'raw_port_template': raw_tpl, 'rounded_port_template': None,
            'raw_port_lengths_mm': raw_ports_mm or None, 'rounded_port_lengths_mm': None, 'bound_clamped_variables': bound_clamped,
        }
    return {
        'ok': True, 'reasons': [], 'raw_x_decision': raw_x, 'rounded_x_decision': [rounded_by_var[n] for n in space.variables],
        'raw_params': raw_params, 'raw_port_template': raw_tpl, 'rounded_port_template': rounded_tpl,
        'raw_port_lengths_mm': raw_ports_mm or None, 'rounded_port_lengths_mm': rnd_ports_mm or None, 'bound_clamped_variables': bound_clamped,
    }


def round_parametric_geometry(space: Any, x_decision: Sequence[float] | np.ndarray):
    d = round_parametric_geometry_details(space, x_decision)
    return d['rounded_x_decision'], d['rounded_port_template'], d['rounded_port_lengths_mm'], bool(d['ok']), list(d['reasons'])
