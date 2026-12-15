"""Pure unidirectional manufacturable geometry rounding for parametric_v1 designs.

This module implements exact Decimal half-up rounding, inward bound clamping,
paired-port edge rounding, and fixed-template edge rounding. It never imports
parametric_space or parametric_fine_check and never calls check_analytic_feasibility.
"""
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
    'outer_dim_mm_step': 1.0,
    'L_cell_mm_step': 0.1,
    't_wall_mm_step': 0.05,
    'port_edge_mm_step': 1.0,
    'port_length_mm_step': 1.0,
    'port_center_mm_step': 0.5,
    'template_ports_rounded': True,
    'full_open_port_rounding': False,
    'tie_mode': 'round_half_up',
    'port_edge_tie_order': 'independent_half_up_then_nearest_in_box',
    'bound_rule': 'clamp_inward_to_nearest_in_box_step',
}
_OUTER_DIM_VARS = frozenset({'L_dom_m', 'H_dom_m', 'Lz_m'})
_PORT_ROUNDED_VARS = frozenset({'w_frac', 'in_ctr_frac', 'out_ctr_frac'})


def _cross_spans_for_rounding(direction: int, L_dom: float, H_dom: float, Lz: float) -> tuple[float, float]:
    """Return (cross1_span, cross2_span) matching native 3D preparation."""
    axis = int(direction) // 2
    if axis == 0:
        return float(H_dom), float(Lz)
    if axis == 1:
        return float(L_dom), float(Lz)
    return float(L_dom), float(H_dom)


def _decimal_frac_in_bounds(
    num_dec: Decimal,
    den_dec: Decimal,
    lo: float,
    hi: float,
) -> float:
    """Convert exact Decimal ratio num_dec / den_dec to float, clamping only 1-ULP boundary drift."""
    val = float(num_dec / den_dec)
    return min(max(val, float(lo)), float(hi))


def _round_decimal_in_bounds(
    raw_val: float,
    lo: float,
    hi: float,
    step: Decimal,
) -> tuple[float | None, bool, bool]:
    """Round raw_val to an integer multiple of step using exact Decimal bounds, clamping inward to [lo, hi]."""
    lo_d = Decimal(str(float(lo)))
    hi_d = Decimal(str(float(hi)))
    raw_d = Decimal(str(float(raw_val)))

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
    val_f = min(max(float(Decimal(k_use) * step), float(lo)), float(hi))
    return val_f, (k_use != k_near), True


def _is_full_open_pair(ctr_frac: float, w_frac: float) -> bool:
    return abs(float(w_frac) - 1.0) <= 1e-12 and abs(float(ctr_frac) - 0.5) <= 1e-12


def _decimal_int_w_bounds(
    span_mm: Decimal,
    s_max: int,
    w_bounds: tuple[float, float] | None,
) -> tuple[int, int]:
    """Return exact integer millimeter width bounds [w_min, w_max] inside [1, s_max] and optional w_bounds."""
    w_min = 1
    w_max = s_max
    if w_bounds is not None:
        lo_d = Decimal(str(float(w_bounds[0])))
        hi_d = Decimal(str(float(w_bounds[1])))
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


def _decimal_int_elo_bounds(
    w_mm: int,
    span_mm: Decimal,
    s_max: int,
    ctr_bounds: tuple[float, float] | None,
) -> tuple[int, int]:
    """Return exact integer lower-edge bounds [elo_min, elo_max] for width w_mm inside [0, s_max] and ctr_bounds."""
    elo_min = 0
    elo_max = s_max - w_mm
    if elo_min > elo_max:
        return 1, 0
    if ctr_bounds is not None:
        lo_d = Decimal(str(float(ctr_bounds[0])))
        hi_d = Decimal(str(float(ctr_bounds[1])))
        two_span = Decimal('2') * span_mm
        half_w = Decimal(w_mm) / Decimal('2')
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


def _best_elo_for_width(
    raw_ctr_mm: Decimal,
    w_mm: int,
    elo_min: int,
    elo_max: int,
) -> tuple[int, bool]:
    """Return nearest integer lower edge (half-up on ties) clamped to [elo_min, elo_max], and whether clamped."""
    target = raw_ctr_mm - Decimal(w_mm) / Decimal('2')
    near = int(target.quantize(Decimal('1'), rounding=ROUND_HALF_UP))
    use = min(max(near, elo_min), elo_max)
    return use, (use != near)


def _round_single_port_edges_mm(
    ctr_frac: float,
    w_frac: float,
    span_m: float,
    *,
    w_bounds: tuple[float, float] | None = None,
    ctr_bounds: tuple[float, float] | None = None,
) -> tuple[int, int, bool, bool, bool]:
    """Round one local port's two physical edges (e_lo, e_hi) to integer mm inside span_m and optional box bounds.

    Returns (e_lo, e_hi, w_clamped, ctr_clamped, ok). Width is integer mm (e_hi - e_lo >= 1) and
    center (e_lo + e_hi) / 2 lies on a 0.5 mm step.
    """
    span_mm = Decimal(str(float(span_m))) * Decimal('1000')
    s_max = int(span_mm.to_integral_value(rounding=ROUND_FLOOR))
    if s_max < 1:
        return 0, 0, False, False, False
    raw_ctr_mm = Decimal(str(float(ctr_frac))) * span_mm
    raw_w_mm = Decimal(str(float(w_frac))) * span_mm
    raw_lo_mm = raw_ctr_mm - raw_w_mm / Decimal('2')
    raw_hi_mm = raw_ctr_mm + raw_w_mm / Decimal('2')

    w_min, w_max = _decimal_int_w_bounds(span_mm, s_max, w_bounds)
    if w_min > w_max:
        return 0, 0, False, False, False

    ind_lo = int(raw_lo_mm.quantize(Decimal('1'), rounding=ROUND_HALF_UP))
    ind_hi = int(raw_hi_mm.quantize(Decimal('1'), rounding=ROUND_HALF_UP))
    ind_w = ind_hi - ind_lo
    if w_min <= ind_w <= w_max:
        ind_elo_min, ind_elo_max = _decimal_int_elo_bounds(ind_w, span_mm, s_max, ctr_bounds)
        if ind_elo_min <= ind_lo <= ind_elo_max:
            return ind_lo, ind_hi, False, False, True

    w_near = int(raw_w_mm.quantize(Decimal('1'), rounding=ROUND_HALF_UP))
    w_start = min(max(w_near, w_min), w_max)
    best_key: tuple[Decimal, int, int] | None = None
    best_pair: tuple[int, int] | None = None

    def _eval_w(w_cand: int) -> None:
        nonlocal best_key, best_pair
        elo_min, elo_max = _decimal_int_elo_bounds(w_cand, span_mm, s_max, ctr_bounds)
        if elo_min > elo_max:
            return
        e_lo, _ = _best_elo_for_width(raw_ctr_mm, w_cand, elo_min, elo_max)
        e_hi = e_lo + w_cand
        sq_err = (Decimal(e_lo) - raw_lo_mm) ** 2 + (Decimal(e_hi) - raw_hi_mm) ** 2
        key = (sq_err, -e_lo, -e_hi)
        if best_key is None or key < best_key:
            best_key = key
            best_pair = (e_lo, e_hi)

    _eval_w(w_start)
    max_delta = max(w_start - w_min, w_max - w_start)
    for delta in range(1, max_delta + 1):
        if best_key is not None:
            min_w_err = max(Decimal('0'), Decimal(delta) - Decimal('1'))
            if Decimal('0.5') * (min_w_err ** 2) > best_key[0]:
                break
        if w_start - delta >= w_min:
            _eval_w(w_start - delta)
        if w_start + delta <= w_max:
            _eval_w(w_start + delta)

    if best_pair is None:
        return 0, 0, False, False, False

    e_lo, e_hi = best_pair
    w_use = e_hi - e_lo
    w_clamped = False
    ctr_clamped = False
    if w_bounds is not None or ctr_bounds is not None:
        u_lo, u_hi, _, _, u_ok = _round_single_port_edges_mm(ctr_frac, w_frac, span_m)
        if u_ok:
            if w_bounds is not None and w_use != (u_hi - u_lo):
                w_clamped = True
            if ctr_bounds is not None:
                _, c_clamped = _best_elo_for_width(
                    raw_ctr_mm, w_use, *_decimal_int_elo_bounds(w_use, span_mm, s_max, ctr_bounds),
                )
                ctr_clamped = c_clamped or ((e_lo + e_hi) != (u_lo + u_hi) and not w_clamped)
    return e_lo, e_hi, w_clamped, ctr_clamped, True


def _round_paired_ports_edges_mm(
    in_ctr_frac: float,
    out_ctr_frac: float,
    w_frac: float,
    span_m: float,
    *,
    w_bounds: tuple[float, float] | None = None,
    in_ctr_bounds: tuple[float, float] | None = None,
    out_ctr_bounds: tuple[float, float] | None = None,
) -> tuple[int, int, int, int, list[str], bool]:
    """Jointly round inlet and outlet edges sharing one integer width w_mm inside box bounds.

    Returns (in_e_lo, in_e_hi, out_e_lo, out_e_hi, clamped_vars, ok).
    """
    span_mm = Decimal(str(float(span_m))) * Decimal('1000')
    s_max = int(span_mm.to_integral_value(rounding=ROUND_FLOOR))
    if s_max < 1:
        return 0, 0, 0, 0, [], False

    raw_w_mm = Decimal(str(float(w_frac))) * span_mm
    raw_in_ctr = Decimal(str(float(in_ctr_frac))) * span_mm
    raw_out_ctr = Decimal(str(float(out_ctr_frac))) * span_mm
    half_raw_w = raw_w_mm / Decimal('2')
    raw_in_lo, raw_in_hi = raw_in_ctr - half_raw_w, raw_in_ctr + half_raw_w
    raw_out_lo, raw_out_hi = raw_out_ctr - half_raw_w, raw_out_ctr + half_raw_w

    w_min, w_max = _decimal_int_w_bounds(span_mm, s_max, w_bounds)
    if w_min > w_max:
        return 0, 0, 0, 0, [], False

    ind_in_lo = int(raw_in_lo.quantize(Decimal('1'), rounding=ROUND_HALF_UP))
    ind_in_hi = int(raw_in_hi.quantize(Decimal('1'), rounding=ROUND_HALF_UP))
    ind_out_lo = int(raw_out_lo.quantize(Decimal('1'), rounding=ROUND_HALF_UP))
    ind_out_hi = int(raw_out_hi.quantize(Decimal('1'), rounding=ROUND_HALF_UP))
    ind_w_in = ind_in_hi - ind_in_lo
    ind_w_out = ind_out_hi - ind_out_lo
    if ind_w_in == ind_w_out and w_min <= ind_w_in <= w_max:
        in_min, in_max = _decimal_int_elo_bounds(ind_w_in, span_mm, s_max, in_ctr_bounds)
        out_min, out_max = _decimal_int_elo_bounds(ind_w_in, span_mm, s_max, out_ctr_bounds)
        if in_min <= ind_in_lo <= in_max and out_min <= ind_out_lo <= out_max:
            return ind_in_lo, ind_in_hi, ind_out_lo, ind_out_hi, [], True

    w_near = int(raw_w_mm.quantize(Decimal('1'), rounding=ROUND_HALF_UP))
    w_start = min(max(w_near, w_min), w_max)
    best_key: tuple[Decimal, int, int, int, int] | None = None
    best_quad: tuple[int, int, int, int] | None = None

    def _eval_w(w_cand: int) -> None:
        nonlocal best_key, best_quad
        in_min, in_max = _decimal_int_elo_bounds(w_cand, span_mm, s_max, in_ctr_bounds)
        if in_min > in_max:
            return
        out_min, out_max = _decimal_int_elo_bounds(w_cand, span_mm, s_max, out_ctr_bounds)
        if out_min > out_max:
            return
        in_lo, _ = _best_elo_for_width(raw_in_ctr, w_cand, in_min, in_max)
        out_lo, _ = _best_elo_for_width(raw_out_ctr, w_cand, out_min, out_max)
        in_hi = in_lo + w_cand
        out_hi = out_lo + w_cand
        sq_err = (
            (Decimal(in_lo) - raw_in_lo) ** 2
            + (Decimal(in_hi) - raw_in_hi) ** 2
            + (Decimal(out_lo) - raw_out_lo) ** 2
            + (Decimal(out_hi) - raw_out_hi) ** 2
        )
        key = (sq_err, -in_lo, -in_hi, -out_lo, -out_hi)
        if best_key is None or key < best_key:
            best_key = key
            best_quad = (in_lo, in_hi, out_lo, out_hi)

    _eval_w(w_start)
    max_delta = max(w_start - w_min, w_max - w_start)
    for delta in range(1, max_delta + 1):
        if best_key is not None:
            min_w_err = max(Decimal('0'), Decimal(delta) - Decimal('1'))
            if (min_w_err ** 2) > best_key[0]:
                break
        if w_start - delta >= w_min:
            _eval_w(w_start - delta)
        if w_start + delta <= w_max:
            _eval_w(w_start + delta)

    if best_quad is None:
        return 0, 0, 0, 0, [], False

    in_lo, in_hi, out_lo, out_hi = best_quad
    w_use = in_hi - in_lo
    clamped: list[str] = []
    if w_bounds is not None or in_ctr_bounds is not None or out_ctr_bounds is not None:
        u_in_lo, u_in_hi, u_out_lo, u_out_hi, _, u_ok = _round_paired_ports_edges_mm(
            in_ctr_frac, out_ctr_frac, w_frac, span_m,
        )
        if u_ok:
            if w_bounds is not None and w_use != (u_in_hi - u_in_lo):
                clamped.append('w_frac')
            if in_ctr_bounds is not None:
                in_min, in_max = _decimal_int_elo_bounds(w_use, span_mm, s_max, in_ctr_bounds)
                _, c_in = _best_elo_for_width(raw_in_ctr, w_use, in_min, in_max)
                if c_in:
                    clamped.append('in_ctr_frac')
            if out_ctr_bounds is not None:
                out_min, out_max = _decimal_int_elo_bounds(w_use, span_mm, s_max, out_ctr_bounds)
                _, c_out = _best_elo_for_width(raw_out_ctr, w_use, out_min, out_max)
                if c_out:
                    clamped.append('out_ctr_frac')
    return in_lo, in_hi, out_lo, out_hi, clamped, True


def round_parametric_geometry_details(
    space: Any,
    x_decision: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Perform pure manufacturable geometry rounding without running analytic feasibility checks."""
    raw_params = space.decode_decision(x_decision)
    raw_x = [float(v) for v in np.asarray(x_decision, dtype=np.float64).tolist()]
    raw_tpl = deepcopy(space.port_template)
    bounds_by_var = dict(zip(space.variables, space.bounds))

    rounded_by_var: dict[str, float] = {}
    bound_clamped: list[str] = []
    bound_errors: list[str] = []

    for name, (lo, hi), raw_val in zip(space.variables, space.bounds, raw_x):
        if name in _OUTER_DIM_VARS:
            val_r, clamped, ok = _round_decimal_in_bounds(raw_val, lo, hi, ROUND_OUTER_DIM_M_STEP)
            if not ok or val_r is None:
                bound_errors.append(f'rounding_no_grid_point_in_bounds:{name}[{lo:g},{hi:g}]')
            else:
                rounded_by_var[name] = val_r
                if clamped:
                    bound_clamped.append(name)
        elif name == 'L_cell_mm':
            val_r, clamped, ok = _round_decimal_in_bounds(raw_val, lo, hi, ROUND_L_CELL_MM_STEP)
            if not ok or val_r is None:
                bound_errors.append(f'rounding_no_grid_point_in_bounds:{name}[{lo:g},{hi:g}]')
            else:
                rounded_by_var[name] = val_r
                if clamped:
                    bound_clamped.append(name)
        elif name == 't_wall_mm':
            val_r, clamped, ok = _round_decimal_in_bounds(raw_val, lo, hi, ROUND_T_WALL_MM_STEP)
            if not ok or val_r is None:
                bound_errors.append(f'rounding_no_grid_point_in_bounds:{name}[{lo:g},{hi:g}]')
            else:
                rounded_by_var[name] = val_r
                if clamped:
                    bound_clamped.append(name)
        elif name not in _PORT_ROUNDED_VARS:
            rounded_by_var[name] = float(raw_val)

    rounded_L = rounded_by_var.get('L_dom_m', raw_params['L_dom_m'])
    rounded_H = rounded_by_var.get('H_dom_m', raw_params['H_dom_m'])
    rounded_Lz = rounded_by_var.get('Lz_m', raw_params['Lz_m'])

    raw_port_lengths_mm: dict[str, Any] = {}
    rounded_port_lengths_mm: dict[str, Any] = {}
    rounded_port_template: dict[str, Any] = deepcopy(space.port_template)

    def _record_raw_edges(dst: dict[str, float], prefix: str, ctr_f: float, w_f: float, raw_span_m: float) -> None:
        span_dec = Decimal(str(float(raw_span_m))) * Decimal('1000')
        c_d = Decimal(str(float(ctr_f))) * span_dec
        w_d = Decimal(str(float(w_f))) * span_dec
        dst[f'{prefix}_ctr_mm'] = float(c_d)
        dst[f'{prefix}_w_mm'] = float(w_d)
        dst[f'{prefix}_lo_mm'] = float(c_d - w_d / Decimal('2'))
        dst[f'{prefix}_hi_mm'] = float(c_d + w_d / Decimal('2'))

    def _record_rnd_edges(dst: dict[str, float], prefix: str, e_lo: int, e_hi: int) -> None:
        dst[f'{prefix}_lo_mm'] = float(e_lo)
        dst[f'{prefix}_hi_mm'] = float(e_hi)
        dst[f'{prefix}_w_mm'] = float(e_hi - e_lo)
        dst[f'{prefix}_ctr_mm'] = float(Decimal(e_lo + e_hi) / Decimal('2'))

    if space.port_template['kind'] != 'full_open':
        frac_a, frac_b = space._port_fraction_state(raw_params)
        w_active = 'w_frac' in bounds_by_var
        in_ctr_active = 'in_ctr_frac' in bounds_by_var
        out_ctr_active = 'out_ctr_frac' in bounds_by_var

        new_tpl: dict[str, Any] = {'kind': 'partial_template'}
        for side_label, side_key, f_tuple in (('A', 'side_A', frac_a), ('B', 'side_B', frac_b)):
            _, direction, in_ctr, in_w, out_ctr, out_w, in_z_ctr, in_z_w, out_z_ctr, out_z_w = f_tuple
            in_full = _is_full_open_pair(in_ctr, in_w)
            out_full = _is_full_open_pair(out_ctr, out_w)
            in_z_full = _is_full_open_pair(in_z_ctr, in_z_w)
            out_z_full = _is_full_open_pair(out_z_ctr, out_z_w)
            if (
                side_key == 'side_A'
                and in_full
                and out_full
                and in_z_full
                and out_z_full
                and 'side_A' not in space.port_template
            ):
                continue
            raw_c1_m, raw_c2_m = _cross_spans_for_rounding(
                direction, raw_params['L_dom_m'], raw_params['H_dom_m'], raw_params['Lz_m'],
            )
            c1_m, c2_m = _cross_spans_for_rounding(direction, rounded_L, rounded_H, rounded_Lz)
            c1_mm = Decimal(str(float(c1_m))) * Decimal('1000')
            c2_mm = Decimal(str(float(c2_m))) * Decimal('1000')
            spec: dict[str, Any] = {'dir': int(direction)}
            side_raw_mm: dict[str, float] = {'c1_m': float(raw_c1_m)}
            side_rnd_mm: dict[str, float] = {'c1_m': float(c1_m)}

            use_paired_b = (
                side_key == 'side_B'
                and w_active
                and (not in_full or w_active or in_ctr_active)
                and (not out_full or w_active or out_ctr_active)
            )
            if use_paired_b:
                w_bnd = bounds_by_var['w_frac']
                in_bnd = bounds_by_var.get('in_ctr_frac')
                out_bnd = bounds_by_var.get('out_ctr_frac')
                _record_raw_edges(side_raw_mm, 'in', in_ctr, in_w, raw_c1_m)
                _record_raw_edges(side_raw_mm, 'out', out_ctr, out_w, raw_c1_m)
                in_lo, in_hi, out_lo, out_hi, p_clamped, ok = _round_paired_ports_edges_mm(
                    in_ctr, out_ctr, in_w, c1_m,
                    w_bounds=w_bnd, in_ctr_bounds=in_bnd, out_ctr_bounds=out_bnd,
                )
                if not ok:
                    bound_errors.append(
                        f'rounding_no_grid_point_in_bounds:side_B_ports(w_frac[{w_bnd[0]:g},{w_bnd[1]:g}])'
                    )
                else:
                    w_mm = in_hi - in_lo
                    w_r = _decimal_frac_in_bounds(Decimal(w_mm), c1_mm, w_bnd[0], w_bnd[1])
                    in_c_lo_b, in_c_hi_b = in_bnd if in_bnd is not None else (0.0, 1.0)
                    out_c_lo_b, out_c_hi_b = out_bnd if out_bnd is not None else (0.0, 1.0)
                    in_c_r = _decimal_frac_in_bounds(
                        Decimal(in_lo + in_hi), Decimal('2') * c1_mm, in_c_lo_b, in_c_hi_b,
                    )
                    out_c_r = _decimal_frac_in_bounds(
                        Decimal(out_lo + out_hi), Decimal('2') * c1_mm, out_c_lo_b, out_c_hi_b,
                    )
                    spec['in_w_frac'] = w_r
                    spec['out_w_frac'] = w_r
                    spec['in_ctr_frac'] = in_c_r
                    spec['out_ctr_frac'] = out_c_r
                    rounded_by_var['w_frac'] = w_r
                    if in_ctr_active:
                        rounded_by_var['in_ctr_frac'] = in_c_r
                    if out_ctr_active:
                        rounded_by_var['out_ctr_frac'] = out_c_r
                    for cname in p_clamped:
                        if cname not in bound_clamped:
                            bound_clamped.append(cname)
                    _record_rnd_edges(side_rnd_mm, 'in', in_lo, in_hi)
                    _record_rnd_edges(side_rnd_mm, 'out', out_lo, out_hi)
            else:
                if in_full and not (side_key == 'side_B' and in_ctr_active):
                    spec['in_ctr_frac'] = 0.5
                    spec['in_w_frac'] = 1.0
                else:
                    in_bnd = bounds_by_var.get('in_ctr_frac') if side_key == 'side_B' else None
                    _record_raw_edges(side_raw_mm, 'in', in_ctr, in_w, raw_c1_m)
                    e_lo, e_hi, _wc, cc, ok = _round_single_port_edges_mm(
                        in_ctr, in_w, c1_m, ctr_bounds=in_bnd,
                    )
                    if not ok:
                        bound_errors.append(f'rounding_no_grid_point_in_bounds:{side_key}.in')
                    else:
                        in_c_lo_b, in_c_hi_b = in_bnd if in_bnd is not None else (0.0, 1.0)
                        spec['in_w_frac'] = _decimal_frac_in_bounds(Decimal(e_hi - e_lo), c1_mm, 0.0, 1.0)
                        spec['in_ctr_frac'] = _decimal_frac_in_bounds(
                            Decimal(e_lo + e_hi), Decimal('2') * c1_mm, in_c_lo_b, in_c_hi_b,
                        )
                        if side_key == 'side_B' and in_ctr_active:
                            rounded_by_var['in_ctr_frac'] = spec['in_ctr_frac']
                            if cc and 'in_ctr_frac' not in bound_clamped:
                                bound_clamped.append('in_ctr_frac')
                        _record_rnd_edges(side_rnd_mm, 'in', e_lo, e_hi)

                if out_full and not (side_key == 'side_B' and out_ctr_active):
                    spec['out_ctr_frac'] = 0.5
                    spec['out_w_frac'] = 1.0
                else:
                    out_bnd = bounds_by_var.get('out_ctr_frac') if side_key == 'side_B' else None
                    _record_raw_edges(side_raw_mm, 'out', out_ctr, out_w, raw_c1_m)
                    e_lo, e_hi, _wc, cc, ok = _round_single_port_edges_mm(
                        out_ctr, out_w, c1_m, ctr_bounds=out_bnd,
                    )
                    if not ok:
                        bound_errors.append(f'rounding_no_grid_point_in_bounds:{side_key}.out')
                    else:
                        out_c_lo_b, out_c_hi_b = out_bnd if out_bnd is not None else (0.0, 1.0)
                        spec['out_w_frac'] = _decimal_frac_in_bounds(Decimal(e_hi - e_lo), c1_mm, 0.0, 1.0)
                        spec['out_ctr_frac'] = _decimal_frac_in_bounds(
                            Decimal(e_lo + e_hi), Decimal('2') * c1_mm, out_c_lo_b, out_c_hi_b,
                        )
                        if side_key == 'side_B' and out_ctr_active:
                            rounded_by_var['out_ctr_frac'] = spec['out_ctr_frac']
                            if cc and 'out_ctr_frac' not in bound_clamped:
                                bound_clamped.append('out_ctr_frac')
                        _record_rnd_edges(side_rnd_mm, 'out', e_lo, e_hi)

            if not in_z_full:
                side_raw_mm['c2_m'] = float(raw_c2_m)
                side_rnd_mm['c2_m'] = float(c2_m)
                _record_raw_edges(side_raw_mm, 'in_z', in_z_ctr, in_z_w, raw_c2_m)
                e_lo, e_hi, _wc, _cc, ok = _round_single_port_edges_mm(in_z_ctr, in_z_w, c2_m)
                if not ok:
                    bound_errors.append(f'rounding_no_grid_point_in_bounds:{side_key}.in_z')
                else:
                    spec['in_z_w_frac'] = _decimal_frac_in_bounds(Decimal(e_hi - e_lo), c2_mm, 0.0, 1.0)
                    spec['in_z_ctr_frac'] = _decimal_frac_in_bounds(
                        Decimal(e_lo + e_hi), Decimal('2') * c2_mm, 0.0, 1.0,
                    )
                    _record_rnd_edges(side_rnd_mm, 'in_z', e_lo, e_hi)

            if not out_z_full:
                side_raw_mm['c2_m'] = float(raw_c2_m)
                side_rnd_mm['c2_m'] = float(c2_m)
                _record_raw_edges(side_raw_mm, 'out_z', out_z_ctr, out_z_w, raw_c2_m)
                e_lo, e_hi, _wc, _cc, ok = _round_single_port_edges_mm(out_z_ctr, out_z_w, c2_m)
                if not ok:
                    bound_errors.append(f'rounding_no_grid_point_in_bounds:{side_key}.out_z')
                else:
                    spec['out_z_w_frac'] = _decimal_frac_in_bounds(Decimal(e_hi - e_lo), c2_mm, 0.0, 1.0)
                    spec['out_z_ctr_frac'] = _decimal_frac_in_bounds(
                        Decimal(e_lo + e_hi), Decimal('2') * c2_mm, 0.0, 1.0,
                    )
                    _record_rnd_edges(side_rnd_mm, 'out_z', e_lo, e_hi)

            if side_key == 'side_B':
                if (
                    'in_w_mm' in side_raw_mm
                    and 'out_w_mm' in side_raw_mm
                    and side_raw_mm['in_w_mm'] == side_raw_mm['out_w_mm']
                ):
                    side_raw_mm['w_mm'] = side_raw_mm['in_w_mm']
                if (
                    'in_w_mm' in side_rnd_mm
                    and 'out_w_mm' in side_rnd_mm
                    and side_rnd_mm['in_w_mm'] == side_rnd_mm['out_w_mm']
                ):
                    side_rnd_mm['w_mm'] = side_rnd_mm['in_w_mm']
                raw_port_lengths_mm.update(side_raw_mm)
                rounded_port_lengths_mm.update(side_rnd_mm)
            elif len(side_raw_mm) > 1 or len(side_rnd_mm) > 1:
                raw_port_lengths_mm['side_A'] = side_raw_mm
                rounded_port_lengths_mm['side_A'] = side_rnd_mm

            new_tpl[side_key] = spec

        rounded_port_template = new_tpl

    if bound_errors:
        return {
            'ok': False,
            'reasons': bound_errors,
            'raw_x_decision': raw_x,
            'rounded_x_decision': None,
            'raw_params': raw_params,
            'raw_port_template': raw_tpl,
            'rounded_port_template': None,
            'raw_port_lengths_mm': raw_port_lengths_mm or None,
            'rounded_port_lengths_mm': None,
            'bound_clamped_variables': bound_clamped,
        }

    rounded_x = [rounded_by_var[name] for name in space.variables]
    return {
        'ok': True,
        'reasons': [],
        'raw_x_decision': raw_x,
        'rounded_x_decision': rounded_x,
        'raw_params': raw_params,
        'raw_port_template': raw_tpl,
        'rounded_port_template': rounded_port_template,
        'raw_port_lengths_mm': raw_port_lengths_mm or None,
        'rounded_port_lengths_mm': rounded_port_lengths_mm or None,
        'bound_clamped_variables': bound_clamped,
    }


def round_parametric_geometry(
    space: Any,
    x_decision: Sequence[float] | np.ndarray,
) -> tuple[list[float] | None, dict[str, Any] | None, dict[str, Any] | None, bool, list[str]]:
    """Round continuous parametric geometry to manufacturable steps without analytic screening.

    Returns ``(rounded_x, rounded_port_template, rounded_port_lengths_mm, ok, reasons)``.
    """
    details = round_parametric_geometry_details(space, x_decision)
    return (
        details['rounded_x_decision'],
        details['rounded_port_template'],
        details['rounded_port_lengths_mm'],
        bool(details['ok']),
        list(details['reasons']),
    )
