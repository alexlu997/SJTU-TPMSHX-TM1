"""Raw result queries and the public conservation certificate."""
import numpy as np

from tm1.cpp_interface._native_values import non_boolean_float, reject_boolean

from tm1.cpp_interface import _native_result_metrics as native
from tm1.cpp_interface import _native_result_checks as checks


def pressure_face_values(pressure, stream_widths):
    """Extrapolate a +axis-1 pressure field to its physical end faces."""
    p = np.asarray(reject_boolean(pressure))
    if p.shape[1] < 2:
        return p[:, 0], p[:, -1]
    dy = np.asarray(reject_boolean(stream_widths))
    ri = native.pressure_ratio(dy[0], dy[1])
    ro = native.pressure_ratio(dy[-1], dy[-2])
    return (native.pressure_face(p[:, 0], p[:, 1], ri),
            native.pressure_face(p[:, -1], p[:, -2], ro))


def compute_phase2a(res):
    """Consume the existing strict certificate and actual model-h face ledger.

    The thermal operator owns its final-state face masks, advective fluxes and
    half-cell inlet diffusion. T5 uses the capacity-temperature operator and
    has no model-h ledger; its active-fluid strict certificate still applies.
    Rebuilding a budget from cell-centred velocities or guessed masks is not
    equivalent to either discrete operator.
    """
    balance = res['model_h_balance']
    active_b = res['_audit_fB'] is not None
    phases, ratios = {}, []
    for side in ('A', 'B'):
        keys = (f'eps_{side}_strict', f'eps_{side}_strict_cellmax')
        if side == 'B' and not active_b:
            phases[side] = None
            first = res[keys[0]]
            second = res[keys[1]] if first is None else None
            ratios.extend(None if value is None else float('nan') for value in (first, second))
            continue
        values = [non_boolean_float(value) if (value := res.get(key)) is not None else None for key in keys]
        ratios.extend(values)
        phases[side] = {metric: value if value is not None else float('nan')
                        for metric, value in zip(('global', 'cellmax'), values)}
        phases[side]['boundary'] = balance['sides'][side] if balance is not None else None
    ledger_complete = -1 if balance is None else int(balance['physical_boundary_complete'] is True)
    certificate = checks.phase2a(active_b, ratios, non_boolean_float(res['Q_sA']),
                                 non_boolean_float(res['Q_sB']),
                                 lambda: res['h_vB_field'], ledger_complete)
    return dict(sides=phases, eps_LTNE=certificate['eps_LTNE'],
                source_residual_W=certificate['source_residual_W'],
                source_normalization_W=certificate['source_normalization_W'],
                gates=certificate['gates'], boundary=balance)
