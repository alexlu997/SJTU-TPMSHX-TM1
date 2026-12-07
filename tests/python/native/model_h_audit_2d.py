"""Read-only model-h residuals and independent 2D ledger audit for native states."""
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
        q = -sum(float(f.sum()) for f in outward_h)
        src_sum = float(src_term.sum())
        sides[label] = dict(
            Q_advective_W_per_m=q, inlet_conduction_W_per_m=float(diffusion_in.sum()),
            exchange_W_per_m=float(exchange.sum()), source_W_per_m=src_sum,
            residual_sum_W_per_m=float(residual.sum()),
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
    solid_src_sum = float(solid_src.sum())
    net = sum(s['Q_advective_W_per_m'] + s['inlet_conduction_W_per_m'] for s in sides.values())
    total_src = sum(source_integrals) + solid_src_sum
    scale = max(abs(sides['A']['exchange_W_per_m']), abs(sides['B']['exchange_W_per_m']), 1.0)
    solid_sum = float(solid.sum())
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
        residual_sum_W_per_m=float(sum(r.sum() for r in residuals) + solid_sum),
        telescoping_error_W_per_m=float(sum(r.sum() for r in residuals) + solid_sum - net - total_src),
        net_boundary_in_W_per_m=net, D2_W_per_m=scale,
        energy_imbalance_rel=abs(net + total_src) / scale, solid_imbalance_rel=abs(solid_sum) / scale,
        physical_boundary_complete=complete, finite=bool(finite),
        energy_ok=bool(finite and complete and abs(net + total_src) / scale <= 0.005),
        solid_ok=bool(finite and complete and abs(solid_sum) / scale <= 0.01),
        equations_ok=equations_ok,
        passed=bool(equations_ok and abs(net + total_src) / scale <= 0.005 and abs(solid_sum) / scale <= 0.01))


def audit_2d_level_independent(thermal_level, *, fluids, directions, inlet_T, openings,
                               sou_b=True, sources=None):
    """Independent 2D energy/mass ledger for one thermal level (coarse main or fine Richardson).

    Uses the exact thermal-call K, hv, mass_x, mass_y, and returned three-field
    temperatures of the same call, normalizing by level max(|Q_A|, |Q_B|, 1 W/m).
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
    energy_err = max(
        abs(bal['net_boundary_in_W_per_m'] + (0.0 if sources is None else sum(float(np.sum(s * (dx[:, None] * dy[None, :]))) for s in sources if s is not None))),
        abs(bal['A']['residual_sum_W_per_m']),
        abs(bal['B']['residual_sum_W_per_m']),
        abs(bal['solid_residual_sum_W_per_m']),
    )
    mass_rel = {}
    for side, label in enumerate('AB'):
        m_in = max(bal[label]['mass_in_kg_s_per_m'], 1e-30)
        mass_rel[label] = dict(
            global_rel=abs(bal[label]['mass_net_out_kg_s_per_m']) / m_in,
            local_max_rel=bal[label]['mass_local_max_abs_kg_s_per_m'] / m_in,
        )
    l1_ratios = {k: v / port_scale for k, v in bal['_phase_l1_W_per_m'].items()}
    max_phase_l1_ratio = max(l1_ratios.values())
    return dict(
        balance=bal,
        port_scale_W_per_m=port_scale,
        Q_A_W_per_m=q_a,
        Q_B_W_per_m=q_b,
        l1_ratios=l1_ratios,
        max_phase_l1_ratio=max_phase_l1_ratio,
        telescoping_error_W_per_m=bal['telescoping_error_W_per_m'],
        telescoping_rel=abs(bal['telescoping_error_W_per_m']) / port_scale,
        energy_error_over_port_scale=energy_err / port_scale,
        cell_max_rel=max(bal['A']['residual_cellmax_rel'], bal['B']['residual_cellmax_rel'],
                         bal['solid_residual_cellmax_rel']),
        mass_rel=mass_rel,
        boundary_complete=bal['physical_boundary_complete'],
        passed=bal['passed'],
    )


def verify_2d_ledger_negative_controls(thermal_level, *, fluids, directions, inlet_T, openings, sou_b=True):
    """Run all 4 mandatory negative controls proving the 2D independent ledger rejects defects.

    1. Non-conservative mass face perturbation -> mass_rel rises above 1e-3.
    2. Temperature perturbation -> cell_max_rel & energy_error break gate.
    3. Unknown non-inlet inward mass face -> boundary_complete becomes False and passed becomes False.
    4. Unbalanced explicit volumetric source -> energy_error_over_port_scale breaks gate.
    """
    base = audit_2d_level_independent(
        thermal_level, fluids=fluids, directions=directions,
        inlet_T=inlet_T, openings=openings, sou_b=sou_b,
    )
    assert base['passed'] and base['boundary_complete'], 'baseline level must pass before negative controls'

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

    # Control 1: non-conservative interior mass face perturbation
    c1 = clone_level()
    m_scale = max(base['balance']['A']['mass_in_kg_s_per_m'], 1e-6)
    c1['mass_x'][0][1, 0] += 0.05 * m_scale
    r1 = audit_2d_level_independent(c1, fluids=fluids, directions=directions, inlet_T=inlet_T, openings=openings, sou_b=sou_b)
    assert r1['mass_rel']['A']['local_max_rel'] > 1e-2, 'negative control 1 (mass) failed to trigger'

    # Control 2: temperature perturbation breaking cell residual
    c2 = clone_level()
    c2['temperature'][0][0, 0] += 5.0
    r2 = audit_2d_level_independent(c2, fluids=fluids, directions=directions, inlet_T=inlet_T, openings=openings, sou_b=sou_b)
    assert (not r2['passed']) or r2['cell_max_rel'] > 0.01 or r2['energy_error_over_port_scale'] > 1e-3, (
        'negative control 2 (temperature) failed to trigger')

    # Control 3: unknown non-inlet inward mass face
    c3 = clone_level()
    d0 = directions[0]
    if d0 < 2:
        c3['mass_y'][0][0, 0] = 0.01 * m_scale  # y- is non-inlet when direction is x-/x+
    else:
        c3['mass_x'][0][0, 0] = 0.01 * m_scale  # x- is non-inlet when direction is y-/y+
    r3 = audit_2d_level_independent(c3, fluids=fluids, directions=directions, inlet_T=inlet_T, openings=openings, sou_b=sou_b)
    assert (not r3['boundary_complete']) and (not r3['passed']), 'negative control 3 (unknown inflow) failed to trigger'

    # Control 4: unbalanced explicit source term on the ledger
    shape = (len(thermal_level['dx']), len(thermal_level['dy']))
    area_total = float(np.sum(np.asarray(thermal_level['dx'])[:, None] * np.asarray(thermal_level['dy'])[None, :]))
    src_a = np.full(shape, 0.2 * base['port_scale_W_per_m'] / max(area_total, 1e-12), dtype=np.float64)
    r4 = audit_2d_level_independent(
        thermal_level, fluids=fluids, directions=directions,
        inlet_T=inlet_T, openings=openings, sou_b=sou_b,
        sources=(src_a, np.zeros(shape), np.zeros(shape)),
    )
    assert (not r4['passed']) and r4['energy_error_over_port_scale'] > 0.05, (
        'negative control 4 (source imbalance) failed to trigger')
    return {'baseline': base, 'mass_nc': r1, 'temp_nc': r2, 'inflow_nc': r3, 'source_nc': r4}
