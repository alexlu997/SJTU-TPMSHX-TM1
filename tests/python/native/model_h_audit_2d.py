"""Read-only model-h residuals and independent 2D ledger audit for native states."""
import math
import numpy as np

from tests.python.native.thermal_face_audit import _model_h


def _model_cp(t, coefficients):
    a, b, c, origin, _ = coefficients
    x = t - origin
    return a + b * x + c * x * x


def _reconstruct_face_derivative_2d(T, mass, direction, Tin, ifrac, sou, dx, dy, axis, i, j):
    """Reconstruct face temperature and exact active-branch partial derivatives dT_f / dT_k."""
    pos = i if axis == 0 else j
    count = T.shape[axis]
    m = float(mass[axis][i, j])
    u = min(max(pos - 1 if m >= 0.0 else pos, 0), count - 1)
    up = (u, j) if axis == 0 else (i, u)
    if pos == 0 or pos == count:
        inward = (m > 0.0) if pos == 0 else (m < 0.0)
        if inward:
            patch = j if axis == 0 else i
            declared_inlet = (axis == direction // 2) and (pos == (0 if direction % 2 == 0 else count)) and (ifrac[patch] > 0.0)
            if declared_inlet:
                return float(Tin[patch]), ()
            return float(T[up]), ((up, 1.0),)
    t_up = float(T[up])
    widths = dx if axis == 0 else dy
    offset = (0.5 if m >= 0.0 else -0.5) * float(widths[u])
    if sou and 0 < pos < count and 0 < u < count - 1:
        prev = (u - 1, j) if axis == 0 else (i, u - 1)
        nxt = (u + 1, j) if axis == 0 else (i, u + 1)
        dm = 0.5 * float(widths[u - 1] + widths[u])
        dp = 0.5 * float(widths[u] + widths[u + 1])
        a = (t_up - float(T[prev])) / dm
        b = (float(T[nxt]) - t_up) / dp
        if a * b <= 0.0:
            return t_up, ((up, 1.0),)
        if abs(a) <= abs(b):
            s = offset / dm
            return t_up + a * offset, ((up, 1.0 + s), (prev, -s))
        s = offset / dp
        return t_up + b * offset, ((up, 1.0 - s), (nxt, s))
    return t_up, ((up, 1.0),)


def _model_h_direct_and_newton_linear_flux(T, snapshot, mass, coefficients, direction, Tin, ifrac, sou, dx=None, dy=None):
    """Evaluate exact m*h(T_f) and 1-step Newton linearized m*(h(T_f_prev) + cp(T_f_prev)*dT_f_lin)."""
    dx = np.ones(T.shape[0]) if dx is None else dx
    dy = np.ones(T.shape[1]) if dy is None else dy
    direct = (np.zeros_like(mass[0], dtype=np.float64), np.zeros_like(mass[1], dtype=np.float64))
    linear = (np.zeros_like(mass[0], dtype=np.float64), np.zeros_like(mass[1], dtype=np.float64))
    for axis in range(2):
        for i in range(mass[axis].shape[0]):
            for j in range(mass[axis].shape[1]):
                m = float(mass[axis][i, j])
                if m == 0.0:
                    continue
                t_cur, _ = _reconstruct_face_derivative_2d(T, mass, direction, Tin, ifrac, sou, dx, dy, axis, i, j)
                direct[axis][i, j] = m * _model_h(t_cur, coefficients)
                t_prev, terms = _reconstruct_face_derivative_2d(snapshot, mass, direction, Tin, ifrac, sou, dx, dy, axis, i, j)
                dt_lin = sum(w * (float(T[cell]) - float(snapshot[cell])) for cell, w in terms)
                linear[axis][i, j] = m * (_model_h(t_prev, coefficients) + _model_cp(t_prev, coefficients) * dt_lin)
    return direct, linear


def _model_h_balance(Ta, Tb, Ts, K_A, K_B, K_s, hv_A, hv_B, dx, dy,
                     mass_A, mass_B, cp_A, cp_B, dir_A, dir_B,
                     Tin_A, Tin_B, frac_A, frac_B, sou_B, last_Ta, last_Tb,
                     sources=None):
    """Evaluate final nonlinear raw-state balances without another solve step.

    Optional `sources` is a 3-tuple `(S_A, S_B, S_s)` of volumetric source
    arrays in W/m^3 (or None for zero sources), used for independent ledger
    negative-control verification.
    """
    area = dx[:, None] * dy[None, :]
    if sources is None:
        src_a = src_b = src_s = None
    else:
        src_a, src_b, src_s = sources

    def divergence(face):
        return face[0][1:] - face[0][:-1] + face[1][:, 1:] - face[1][:, :-1]

    def conduction(T, K):
        fx, fy = np.zeros((T.shape[0] + 1, T.shape[1])), np.zeros((T.shape[0], T.shape[1] + 1))
        rx = 0.5 * (dx[:-1, None] * K[1:] + dx[1:, None] * K[:-1])
        ry = 0.5 * (dy[None, :-1] * K[:, 1:] + dy[None, 1:] * K[:, :-1])
        gx = np.divide(K[:-1] * K[1:], rx, out=np.zeros_like(rx), where=rx > 0)
        gy = np.divide(K[:, :-1] * K[:, 1:], ry, out=np.zeros_like(ry), where=ry > 0)
        fx[1:-1] = gx * dy[None, :] * (T[:-1] - T[1:])
        fy[:, 1:-1] = gy * dx[:, None] * (T[:, :-1] - T[:, 1:])
        return -divergence((fx, fy))

    def boundaries(face):
        return (-face[0][0], face[0][-1], -face[1][:, 0], face[1][:, -1])

    from tests.python.native.thermal_face_audit import FACE_NAMES, boundary_zeros, heat_ledger
    sides = {}
    advection, diffusion = [], []
    residuals = []
    defects = []
    exchanges = []
    source_integrals = []
    for label, T, K, hv, mass, cp, direction, tin, frac, sou, snapshot, src in (
            ('A', Ta, K_A, hv_A, mass_A, cp_A, dir_A, Tin_A, frac_A, True, last_Ta, src_a),
            ('B', Tb, K_B, hv_B, mass_B, cp_B, dir_B, Tin_B, frac_B, sou_B, last_Tb, src_b)):
        flux, linear_flux = _model_h_direct_and_newton_linear_flux(
            T, snapshot, mass, cp, direction, tin, frac, sou, dx, dy)
        defect = divergence(linear_flux) - divergence(flux)
        exchange = hv * (Ts - T) * area
        src_term = np.zeros_like(T) if src is None else src * area
        residual = -divergence(flux) + conduction(T, K) + exchange + src_term
        inlet = (0, slice(None)) if direction == 0 else ((-1, slice(None)) if direction == 1
                 else ((slice(None), 0) if direction == 2 else (slice(None), -1)))
        cross = dy if direction <= 1 else dx
        width = (dx[0] if direction == 0 else dx[-1]) if direction <= 1 else (dy[0] if direction == 2 else dy[-1])
        diffusion_in = 2 * K[inlet] * cross * frac / width * (tin - T[inlet])
        residual[inlet] += diffusion_in
        outward_mass = boundaries(mass)
        outward_h = boundaries(flux)
        adv, diff = boundary_zeros(T.shape), boundary_zeros(T.shape)
        adv.update({name: face[:, None] for name, face in zip(FACE_NAMES, outward_h)})
        diff[FACE_NAMES[direction]] = -diffusion_in[:, None]
        advection.append(adv)
        diffusion.append(diff)
        unknown = sum(int(np.count_nonzero((m < 0) & (frac <= 0))) if f == direction
                      else int(np.count_nonzero(m < 0)) for f, m in enumerate(outward_mass))
        q = -math.fsum(float(x) for f in outward_h for x in f.ravel())
        inlet_cond_sum = math.fsum(float(x) for x in diffusion_in.ravel())
        src_sum = math.fsum(float(x) for x in src_term.ravel())
        sides[label] = dict(
            Q_advective_W_per_m=q, inlet_conduction_W_per_m=inlet_cond_sum,
            exchange_W_per_m=float(exchange.sum()), source_W_per_m=src_sum,
            residual_sum_W_per_m=math.fsum(float(x) for x in residual.ravel()),
            residual_max_abs_W_per_m=float(np.max(np.abs(residual))),
            linearized_residual_sum_W_per_m=float((residual - defect).sum()),
            linearized_residual_max_abs_W_per_m=float(np.max(np.abs(residual - defect))),
            linearization_defect_sum_W_per_m=float(defect.sum()),
            linearization_defect_max_abs_W_per_m=float(np.max(np.abs(defect))),
            mass_net_out_kg_s_per_m=float(divergence(mass).sum()),
            mass_local_max_abs_kg_s_per_m=float(np.max(np.abs(divergence(mass)))),
            mass_in_kg_s_per_m=sum(float(np.maximum(-m, 0).sum()) for m in outward_mass),
            mass_out_kg_s_per_m=sum(float(np.maximum(m, 0).sum()) for m in outward_mass),
            boundary_mass_out_kg_s_per_m=[f.tolist() for f in outward_mass],
            boundary_h_out_W_per_m=[f.tolist() for f in outward_h],
            mass_faces_kg_s_per_m=[f.tolist() for f in mass],
            h_faces_W_per_m=[f.tolist() for f in flux],
            inlet_conduction_faces_W_per_m=diffusion_in.tolist(),
            cp_coefficients=list(cp), unknown_inflow_faces=unknown,
            physical_boundary_complete=(unknown == 0))
        side_scale = max(abs(float(exchange.sum())), 1.0)
        sides[label]['strict_normalization_W_per_m'] = side_scale
        sides[label]['residual_cellmax_rel'] = float(np.max(np.abs(residual))) * Ta.size / side_scale
        residuals.append(residual)
        defects.append(defect)
        exchanges.append(exchange)
        source_integrals.append(src_sum)
    solid_src = np.zeros_like(Ts) if src_s is None else src_s * area
    solid = conduction(Ts, K_s) - exchanges[0] - exchanges[1] + solid_src
    solid_src_sum = math.fsum(float(x) for x in solid_src.ravel())
    net = math.fsum(
        [-float(x) for s_adv in advection for face in s_adv.values() for x in face.ravel()]
        + [-float(x) for s_diff in diffusion for face in s_diff.values() for x in face.ravel()]
    )
    total_src = math.fsum([*source_integrals, solid_src_sum])
    scale = max(abs(sides['A']['exchange_W_per_m']), abs(sides['B']['exchange_W_per_m']), 1.0)
    solid_sum = math.fsum(float(x) for x in solid.ravel())
    residual_sum_total = math.fsum(
        [float(x) for r in residuals for x in r.ravel()] + [float(x) for x in solid.ravel()]
    )
    finite = all(np.all(np.isfinite(a)) for a in (
        Ta, Tb, Ts, K_A, K_B, K_s, hv_A, hv_B, dx, dy,
        *mass_A, *mass_B, cp_A, cp_B, last_Ta, last_Tb,
        *residuals, *defects, solid)) and np.isfinite(net)
    complete = all(s['physical_boundary_complete'] for s in sides.values())
    solid_cellmax = float(np.max(np.abs(solid))) * Ta.size / scale
    equations_ok = bool(finite and complete and solid_cellmax <= 0.01
                        and all(s['residual_cellmax_rel'] <= 0.01 for s in sides.values()))
    return dict(
        _physical_ledger=heat_ledger((*residuals, solid), advection, diffusion,
                                     (*source_integrals, solid_src_sum), complete),
        _phase_l1_W_per_m=dict(
            A=float(np.sum(np.abs(residuals[0]))),
            B=float(np.sum(np.abs(residuals[1]))),
            solid=float(np.sum(np.abs(solid))),
        ),
        units='W/m; kg/(s m)', state='raw final thermal return',
        boundary_order=['-x', '+x', '-y', '+y'], A=sides['A'], B=sides['B'],
        sou_A=True, sou_B=bool(sou_B), cell_count=int(Ta.size),
        dx_m=dx.tolist(), dy_m=dy.tolist(), area_m2=float(area.sum()),
        solid_boundary_W_per_m=0.0, solid_source_W_per_m=solid_src_sum,
        solid_residual_sum_W_per_m=solid_sum,
        solid_residual_max_abs_W_per_m=float(np.max(np.abs(solid))),
        solid_residual_cellmax_rel=solid_cellmax, equation_tolerance=0.01,
        residual_sum_W_per_m=residual_sum_total,
        telescoping_error_W_per_m=float(residual_sum_total - net - total_src),
        net_boundary_in_W_per_m=net, D2_W_per_m=scale,
        energy_imbalance_rel=abs(net + total_src) / scale, solid_imbalance_rel=abs(solid_sum) / scale,
        physical_boundary_complete=complete, finite=bool(finite),
        energy_ok=bool(finite and complete and abs(net + total_src) / scale <= 0.005),
        solid_ok=bool(finite and complete and abs(solid_sum) / scale <= 0.01),
        equations_ok=equations_ok,
        passed=bool(equations_ok and abs(net + total_src) / scale <= 0.005 and abs(solid_sum) / scale <= 0.01))


FORMAL_L1_TOL = 1e-7
FORMAL_NET_TOL = 1e-7
FORMAL_TELESCOPING_TOL_W_PER_M = 1e-11
FORMAL_LOCAL_MASS_TOL_KG_S_PER_M = 1e-8


def port_overlap_1d_exact(widths, lo, hi):
    """Exact geometric overlap fraction of each cell width with [lo, hi] (matches native/geometry/ports.cpp)."""
    w = np.asarray(widths, dtype=np.float64)
    if w.ndim != 1 or w.size == 0 or not np.all(np.isfinite(w)) or np.any(w <= 0.0):
        raise ValueError("port_overlap_1d_exact requires nonempty positive finite widths")
    edges = np.concatenate(([0.0], np.cumsum(w)))
    lo_f, hi_f = float(lo), float(hi)
    if not (np.isfinite(lo_f) and np.isfinite(hi_f)):
        raise ValueError("port_overlap_1d_exact requires finite port bounds")
    scale = max(abs(lo_f), abs(hi_f), abs(float(edges[-1])))
    roundoff = 8.0 * float(np.spacing(scale))
    overlap = np.minimum(edges[1:], hi_f) - np.maximum(edges[:-1], lo_f)
    overlap = np.where(np.abs(overlap) <= roundoff, 0.0, overlap)
    return np.clip(overlap / w, 0.0, 1.0)


def fine_geometric_openings_2d(case_parameters, fine_dx, fine_dy):
    """Compute true geometric inlet opening fractions on a 2D fine grid from port bounds."""
    out = []
    for side in ('A', 'B'):
        direction = int(case_parameters[f'dir_{side}'])
        widths = fine_dy if direction < 2 else fine_dx
        port = case_parameters[f'cfg{side}']
        ctr, w_in = float(port['in_ctr']), float(port['in_w'])
        out.append(port_overlap_1d_exact(widths, ctr - 0.5 * w_in, ctr + 0.5 * w_in))
    return tuple(out)


def prolong_signed_mass_faces_2d(coarse_mx, coarse_my, dx, dy, fine_dx, fine_dy):
    """Independent signed conservative prolongation of 2D coarse face mass fluxes to a fine grid."""
    dx = np.asarray(dx, dtype=np.float64)
    dy = np.asarray(dy, dtype=np.float64)
    fine_dx = np.asarray(fine_dx, dtype=np.float64)
    fine_dy = np.asarray(fine_dy, dtype=np.float64)
    coarse_mx = np.asarray(coarse_mx, dtype=np.float64).reshape(len(dx) + 1, len(dy))
    coarse_my = np.asarray(coarse_my, dtype=np.float64).reshape(len(dx), len(dy) + 1)

    x = np.concatenate(([0.0], np.cumsum(dx)))
    y = np.concatenate(([0.0], np.cumsum(dy)))
    xf = np.concatenate(([0.0], np.cumsum(fine_dx)))
    yf = np.concatenate(([0.0], np.cumsum(fine_dy)))
    xf[-1] = x[-1]
    yf[-1] = y[-1]

    overlap_x = np.maximum(0.0, np.minimum(xf[1:, None], x[None, 1:]) - np.maximum(xf[:-1, None], x[None, :-1]))
    overlap_y = np.maximum(0.0, np.minimum(yf[1:, None], y[None, 1:]) - np.maximum(yf[:-1, None], y[None, :-1]))

    jx = np.empty((len(xf), len(dy)), dtype=np.float64)
    for j in range(len(dy)):
        jx[:, j] = np.interp(xf, x, coarse_mx[:, j]) / dy[j]
    jy = np.empty((len(dx), len(yf)), dtype=np.float64)
    for i in range(len(dx)):
        jy[i, :] = np.interp(yf, y, coarse_my[i, :]) / dx[i]

    fine_mx = jx @ overlap_y.T
    fine_my = overlap_x @ jy
    return fine_mx, fine_my


def verify_signed_face_prolongation(coarse_level, fine_level, *, tol=1e-12):
    """Verify fine signed face mass fluxes match independent coarse-to-fine prolongation on both sides."""
    max_diffs = {}
    for side, label in enumerate('AB'):
        exp_mx, exp_my = prolong_signed_mass_faces_2d(
            coarse_level['mass_x'][side], coarse_level['mass_y'][side],
            coarse_level['dx'], coarse_level['dy'],
            fine_level['dx'], fine_level['dy'],
        )
        act_mx = np.asarray(fine_level['mass_x'][side], dtype=np.float64).reshape(exp_mx.shape)
        act_my = np.asarray(fine_level['mass_y'][side], dtype=np.float64).reshape(exp_my.shape)
        max_diffs[label] = float(max(np.max(np.abs(act_mx - exp_mx)), np.max(np.abs(act_my - exp_my))))
    overall = max(max_diffs.values())
    return dict(per_side_max_abs_kg_s_per_m=max_diffs, max_abs_kg_s_per_m=overall, passed=bool(overall <= tol))


def audit_2d_level_independent(thermal_level, *, fluids, directions, inlet_T, openings,
                               sou_b=True, sources=None):
    """Independent 2D energy/mass ledger for one thermal level (coarse main or fine Richardson).

    Uses the exact thermal-call K, hv, mass_x, mass_y, and returned three-field
    temperatures of the same call, normalizing by level max(|Q_A|, |Q_B|, 1 W/m),
    and enforces all four approved formal gates:
      - max_phase_l1_ratio <= 1e-7
      - energy_error_over_port_scale <= 1e-7
      - abs(telescoping_error_W_per_m) <= 1e-11 W/m
      - max_local_mass_gap_kg_s_per_m <= 1e-8 kg/(s*m)
    """
    from tm1.physical_models.tpms_props import model_h_coefficients

    dx = np.asarray(thermal_level['dx'], dtype=np.float64)
    dy = np.asarray(thermal_level['dy'], dtype=np.float64)
    shape = (len(dx), len(dy))
    ta, tb, ts = (np.asarray(thermal_level['temperature'][k], dtype=np.float64).reshape(shape) for k in range(3))
    ka, kb = (np.asarray(thermal_level['conductivity'][s], dtype=np.float64).reshape(shape) for s in range(2))
    ks = np.asarray(thermal_level['solid_conductivity'], dtype=np.float64).reshape(shape)
    hva, hvb = (np.asarray(thermal_level['hv'][s], dtype=np.float64).reshape(shape) for s in range(2))
    masses = [
        (np.asarray(thermal_level['mass_x'][s], dtype=np.float64).reshape(shape[0] + 1, shape[1]),
         np.asarray(thermal_level['mass_y'][s], dtype=np.float64).reshape(shape[0], shape[1] + 1))
        for s in range(2)
    ]
    profiles = [np.full(shape[1 - directions[s] // 2], float(inlet_T[s]), dtype=np.float64) for s in range(2)]
    coeffs = [model_h_coefficients(fluids[s]) for s in range(2)]
    bal = _model_h_balance(
        ta, tb, ts, ka, kb, ks, hva, hvb, dx, dy, masses[0], masses[1],
        coeffs[0], coeffs[1], directions[0], directions[1],
        profiles[0], profiles[1], openings[0], openings[1], sou_b, ta, tb,
        sources=sources,
    )
    q_a = bal['A']['Q_advective_W_per_m']
    q_b = bal['B']['Q_advective_W_per_m']
    port_scale = max(abs(q_a), abs(q_b), 1.0)
    total_src = 0.0 if sources is None else sum(
        float(np.sum(np.asarray(s, dtype=np.float64) * (dx[:, None] * dy[None, :])))
        for s in sources if s is not None
    )
    energy_err = max(
        abs(bal['net_boundary_in_W_per_m'] + total_src),
        abs(bal['A']['residual_sum_W_per_m']),
        abs(bal['B']['residual_sum_W_per_m']),
        abs(bal['solid_residual_sum_W_per_m']),
    )
    mass_rel = {}
    local_mass_abs = {}
    for side, label in enumerate('AB'):
        m_in = max(bal[label]['mass_in_kg_s_per_m'], 1e-30)
        local_abs = float(bal[label]['mass_local_max_abs_kg_s_per_m'])
        local_mass_abs[label] = local_abs
        mass_rel[label] = dict(
            global_rel=abs(bal[label]['mass_net_out_kg_s_per_m']) / m_in,
            local_max_rel=local_abs / m_in,
            local_max_abs_kg_s_per_m=local_abs,
        )
    max_local_mass_gap = max(local_mass_abs.values())
    l1_ratios = {k: v / port_scale for k, v in bal['_phase_l1_W_per_m'].items()}
    max_phase_l1_ratio = max(l1_ratios.values())
    energy_ratio = energy_err / port_scale
    telescoping_abs = abs(float(bal['telescoping_error_W_per_m']))
    gates = dict(
        finite_ok=bool(bal['finite']),
        boundary_complete_ok=bool(bal['physical_boundary_complete']),
        l1_ok=bool(np.isfinite(max_phase_l1_ratio) and max_phase_l1_ratio <= FORMAL_L1_TOL),
        net_ok=bool(np.isfinite(energy_ratio) and energy_ratio <= FORMAL_NET_TOL),
        telescoping_ok=bool(np.isfinite(telescoping_abs) and telescoping_abs <= FORMAL_TELESCOPING_TOL_W_PER_M),
        mass_ok=bool(np.isfinite(max_local_mass_gap) and max_local_mass_gap <= FORMAL_LOCAL_MASS_TOL_KG_S_PER_M),
    )
    formal_passed = all(gates.values())
    return dict(
        balance=bal,
        port_scale_W_per_m=port_scale,
        Q_A_W_per_m=q_a,
        Q_B_W_per_m=q_b,
        l1_ratios=l1_ratios,
        max_phase_l1_ratio=max_phase_l1_ratio,
        telescoping_error_W_per_m=bal['telescoping_error_W_per_m'],
        telescoping_abs_W_per_m=telescoping_abs,
        telescoping_rel=telescoping_abs / port_scale,
        energy_error_over_port_scale=energy_ratio,
        cell_max_rel=max(bal['A']['residual_cellmax_rel'], bal['B']['residual_cellmax_rel'],
                         bal['solid_residual_cellmax_rel']),
        mass_rel=mass_rel,
        local_mass_gap_kg_s_per_m=local_mass_abs,
        max_local_mass_gap_kg_s_per_m=max_local_mass_gap,
        boundary_complete=bal['physical_boundary_complete'],
        legacy_balance_passed=bool(bal['passed']),
        gates=gates,
        passed=formal_passed,
    )


def verify_2d_ledger_negative_controls(thermal_level, *, fluids, directions, inlet_T, openings, sou_b=True):
    """Run all mandatory NOTE §3 negative controls proving the formal 2D ledger gate rejects defects.

    Baseline must pass the formal 4-gate check first, then every control must fail `r['passed']`:
    1. 1-cell Ta perturbation -> fails L1/net gate and formal `passed`.
    2. 1-face signed mass flip -> fails local mass gate (`> 1e-8 kg/(s*m)`) and formal `passed`.
    3. 2-cell opposite-sign cancelling Ta perturbation -> fails L1 gate and formal `passed`.
    4. 2-cell opposite-sign cancelling manufactured source (zero net sum!) -> preserves net balance
       while failing L1 gate (`> 1e-7`) and formal `passed`.
    5. Unknown non-inlet inward mass face -> fails `boundary_complete` and formal `passed`.
    """
    base = audit_2d_level_independent(
        thermal_level, fluids=fluids, directions=directions,
        inlet_T=inlet_T, openings=openings, sou_b=sou_b,
    )
    assert base['passed'] and base['boundary_complete'], (
        f"baseline level must pass formal 4-gate check before negative controls: gates={base['gates']}"
    )

    def clone_level():
        return {
            'dx': np.array(thermal_level['dx'], copy=True),
            'dy': np.array(thermal_level['dy'], copy=True),
            'temperature': [np.array(t, copy=True) for t in thermal_level['temperature']],
            'conductivity': [np.array(k, copy=True) for k in thermal_level['conductivity']],
            'solid_conductivity': np.array(thermal_level['solid_conductivity'], copy=True),
            'hv': [np.array(h, copy=True) for h in thermal_level['hv']],
            'mass_x': [np.array(m, copy=True) for m in thermal_level['mass_x']],
            'mass_y': [np.array(m, copy=True) for m in thermal_level['mass_y']],
        }

    dx = np.asarray(thermal_level['dx'], dtype=np.float64)
    dy = np.asarray(thermal_level['dy'], dtype=np.float64)
    shape = (len(dx), len(dy))
    area = dx[:, None] * dy[None, :]
    hva = np.asarray(thermal_level['hv'][0], dtype=np.float64).reshape(shape)
    port_scale = base['port_scale_W_per_m']

    # Control 1: 1-cell Ta perturbation breaking formal gate
    c1 = clone_level()
    c1_cell = (min(1, shape[0] - 1), min(1, shape[1] - 1))
    cell_sens = max(float(hva[c1_cell] * area[c1_cell]), 1e-6)
    dt_one = max(1.0, 1e-5 * port_scale / cell_sens)
    c1['temperature'][0][c1_cell] += dt_one
    r1 = audit_2d_level_independent(c1, fluids=fluids, directions=directions, inlet_T=inlet_T, openings=openings, sou_b=sou_b)
    assert (not r1['passed']) and (not r1['gates']['l1_ok']), (
        f"negative control 1 (1-cell Ta) failed to trip formal gate: {r1['gates']}"
    )

    # Control 2: 1-face mass sign flip (non-zero interior face) breaking local mass gap > 1e-8 kg/(s*m)
    c2 = clone_level()
    mx_a = c2['mass_x'][0]
    my_a = c2['mass_y'][0]
    interior_mx = mx_a[1:-1, :] if mx_a.shape[0] > 2 else mx_a
    interior_my = my_a[:, 1:-1] if my_a.shape[1] > 2 else my_a
    if float(np.max(np.abs(interior_mx))) >= float(np.max(np.abs(interior_my))) and float(np.max(np.abs(interior_mx))) > 1e-7:
        idx = np.unravel_index(int(np.argmax(np.abs(interior_mx))), interior_mx.shape)
        if mx_a.shape[0] > 2:
            mx_a[idx[0] + 1, idx[1]] = -mx_a[idx[0] + 1, idx[1]]
        else:
            mx_a[idx] = -mx_a[idx]
    elif float(np.max(np.abs(interior_my))) > 1e-7:
        idx = np.unravel_index(int(np.argmax(np.abs(interior_my))), interior_my.shape)
        if my_a.shape[1] > 2:
            my_a[idx[0], idx[1] + 1] = -my_a[idx[0], idx[1] + 1]
        else:
            my_a[idx] = -my_a[idx]
    else:
        mx_a[min(1, mx_a.shape[0] - 1), 0] += 1e-5
    r2 = audit_2d_level_independent(c2, fluids=fluids, directions=directions, inlet_T=inlet_T, openings=openings, sou_b=sou_b)
    assert (not r2['passed']) and (not r2['gates']['mass_ok']) and r2['max_local_mass_gap_kg_s_per_m'] > FORMAL_LOCAL_MASS_TOL_KG_S_PER_M, (
        f"negative control 2 (1-face mass sign flip) failed to trip formal mass gate: {r2['gates']} gap={r2['max_local_mass_gap_kg_s_per_m']}"
    )

    # Control 3: 2-cell cancelling Ta perturbation (+dt, -dt)
    c3 = clone_level()
    p0 = (0, 0)
    p1 = (0, 1) if shape[1] > 1 else (1, 0)
    pair_sens = max(float(hva[p0] * area[p0] + hva[p1] * area[p1]), 1e-6)
    dt_cancel = max(1e-6, 5e-6 * port_scale / pair_sens)
    c3['temperature'][0][p0] += dt_cancel
    c3['temperature'][0][p1] -= dt_cancel
    r3 = audit_2d_level_independent(c3, fluids=fluids, directions=directions, inlet_T=inlet_T, openings=openings, sou_b=sou_b)
    assert (not r3['passed']) and (not r3['gates']['l1_ok']), (
        f"negative control 3 (2-cell cancelling Ta) failed to trip formal L1 gate: {r3['gates']}"
    )

    # Control 4: 2-cell cancelling manufactured source (+q, -q) with exact zero total source sum
    # Net global energy balance stays <= 1e-7, while phase L1 breaks > 1e-7 and fails formal gate!
    src_a = np.zeros(shape, dtype=np.float64)
    q_pert = 5e-7 * port_scale  # 2 * q_pert / port_scale = 1e-6 > 1e-7
    src_a[p0] = +q_pert / area[p0]
    src_a[p1] = -q_pert / area[p1]
    r4 = audit_2d_level_independent(
        thermal_level, fluids=fluids, directions=directions,
        inlet_T=inlet_T, openings=openings, sou_b=sou_b,
        sources=(src_a, np.zeros(shape), np.zeros(shape)),
    )
    assert (not r4['passed']) and (not r4['gates']['l1_ok']) and r4['gates']['net_ok'], (
        f"negative control 4 (2-cell cancelling manufactured source) failed: {r4['gates']} "
        f"l1={r4['max_phase_l1_ratio']:.3e} net={r4['energy_error_over_port_scale']:.3e}"
    )

    # Control 5: unknown non-inlet inward mass face breaking boundary completeness
    c5 = clone_level()
    m_scale = max(base['balance']['A']['mass_in_kg_s_per_m'], 1e-6)
    if directions[0] < 2:
        c5['mass_y'][0][0, 0] = 0.01 * m_scale
    else:
        c5['mass_x'][0][0, 0] = 0.01 * m_scale
    r5 = audit_2d_level_independent(c5, fluids=fluids, directions=directions, inlet_T=inlet_T, openings=openings, sou_b=sou_b)
    assert (not r5['boundary_complete']) and (not r5['passed']), (
        f"negative control 5 (unknown inflow) failed to trip formal gate: {r5['gates']}"
    )

    return {
        'baseline': base,
        'one_cell_ta_nc': r1,
        'mass_sign_flip_nc': r2,
        'two_cell_cancelling_ta_nc': r3,
        'two_cell_cancelling_source_nc': r4,
        'unknown_inflow_nc': r5,
    }


def verify_2d_ledger_small_perturbation_controls():
    """Run the two fixed-amplitude NOTE §3 small-perturbation 2D regressions.

    Both fixtures fix port normalization at 1.0 W/m and distinguish the formal 4-gate
    ledger (rejects at L1 ~ 1.00e-6 > 1e-7) from the legacy balance check (passes):
    1. 2-cell 2D fixture with 1e-6 K perturbation on Ta[0, 0].
    2. 2-cell balanced manufactured-source 2D fixture (S_A=-500, S_B=+500 W/m^3,
       interphase exchange 1000 W/m, port power 0 W/m) with 1e-7 K perturbation on Ta[0, 0].
    """
    # 1. Fixed 2-cell 1e-6 K perturbation (zero mass, zero K, hv = 1 W/(m^2*K), 1 m x 1 m cells).
    shape1 = (1, 2)
    zero_mx1, zero_my1 = np.zeros((2, 2)), np.zeros((1, 3))
    t_base1 = np.array([[300.0, 400.0]])
    lvl1_base = dict(
        dx=np.array([1.0]), dy=np.array([1.0, 1.0]),
        temperature=[t_base1.copy(), t_base1.copy(), t_base1.copy()],
        conductivity=[np.zeros(shape1), np.zeros(shape1)],
        solid_conductivity=np.zeros(shape1),
        hv=[np.ones(shape1), np.ones(shape1)],
        mass_x=[zero_mx1, zero_mx1], mass_y=[zero_my1, zero_my1],
    )
    ok1 = audit_2d_level_independent(
        lvl1_base, fluids=('air', 'water'), directions=(0, 1),
        inlet_T=(300.0, 300.0), openings=(np.ones(2), np.ones(2)), sou_b=True,
    )
    assert ok1['passed'] and ok1['port_scale_W_per_m'] == 1.0 and ok1['max_phase_l1_ratio'] <= 1e-14

    ta_bad1 = t_base1.copy()
    ta_bad1[0, 0] += 1e-6
    lvl1_bad = {**lvl1_base, 'temperature': [ta_bad1, t_base1.copy(), t_base1.copy()]}
    neg1 = audit_2d_level_independent(
        lvl1_bad, fluids=('air', 'water'), directions=(0, 1),
        inlet_T=(300.0, 300.0), openings=(np.ones(2), np.ones(2)), sou_b=True,
    )
    assert neg1['port_scale_W_per_m'] == 1.0
    assert abs(neg1['l1_ratios']['A'] - 1e-6) <= 1e-9
    assert abs(neg1['l1_ratios']['solid'] - 1e-6) <= 1e-9
    assert neg1['legacy_balance_passed'] is True
    assert (not neg1['gates']['l1_ok']) and (not neg1['passed'])

    # 2. Fixed 2-cell balanced manufactured-source fixture with 1e-7 K perturbation on Ta[0, 0].
    shape2 = (2, 1)
    zero_mx2, zero_my2 = np.zeros((3, 1)), np.zeros((2, 2))
    ta2 = np.full(shape2, 300.0)
    tb2 = np.full(shape2, 400.0)
    ts2 = np.full(shape2, 350.0)
    src_a2 = np.full(shape2, -500.0)
    src_b2 = np.full(shape2, 500.0)
    lvl2_base = dict(
        dx=np.ones(2), dy=np.ones(1),
        temperature=[ta2.copy(), tb2.copy(), ts2.copy()],
        conductivity=[np.zeros(shape2), np.zeros(shape2)],
        solid_conductivity=np.zeros(shape2),
        hv=[np.full(shape2, 10.0), np.full(shape2, 10.0)],
        mass_x=[zero_mx2, zero_mx2], mass_y=[zero_my2, zero_my2],
    )
    ok2 = audit_2d_level_independent(
        lvl2_base, fluids=('air', 'water'), directions=(0, 1),
        inlet_T=(300.0, 400.0), openings=(np.ones(1), np.ones(1)), sou_b=True,
        sources=(src_a2, src_b2, np.zeros(shape2)),
    )
    assert ok2['passed'] and ok2['port_scale_W_per_m'] == 1.0 and ok2['max_phase_l1_ratio'] <= 1e-14

    ta_bad2 = ta2.copy()
    ta_bad2[0, 0] += 1e-7
    lvl2_bad = {**lvl2_base, 'temperature': [ta_bad2, tb2.copy(), ts2.copy()]}
    neg2 = audit_2d_level_independent(
        lvl2_bad, fluids=('air', 'water'), directions=(0, 1),
        inlet_T=(300.0, 400.0), openings=(np.ones(1), np.ones(1)), sou_b=True,
        sources=(src_a2, src_b2, np.zeros(shape2)),
    )
    assert neg2['port_scale_W_per_m'] == 1.0
    assert neg2['Q_A_W_per_m'] == 0.0 and neg2['Q_B_W_per_m'] == 0.0
    assert abs(neg2['l1_ratios']['A'] - 1e-6) <= 1e-9
    assert abs(neg2['l1_ratios']['solid'] - 1e-6) <= 1e-9
    assert neg2['legacy_balance_passed'] is True
    assert (not neg2['gates']['l1_ok']) and (not neg2['passed'])

    return {'perturbation_1e6_K': neg1, 'manufactured_source_1e7_K': neg2}
