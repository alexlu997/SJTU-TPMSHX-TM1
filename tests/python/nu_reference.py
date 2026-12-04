"""Independent Nu expressions frozen at fad54db1.

Fixed data and numerical expressions do not import production model owners.
Range-record policy has separate regression coverage.
"""
import numpy as np


Pr_AIR = 0.72
NU_ROUGHNESS_FACTOR = 1.28
NU_LAM_FLOOR = 4.36
NU_COEFFS = {
    'Diamond': {'c': 0.0944, 'a': 0.8273, 'd': 0.226},
    'Gyroid': {'c': 0.126, 'a': 0.7898, 'd': 0.2409},
}
WATER_NU_COEFFS = {
    'Diamond': {'c': 0.3201, 'a': 0.6679},
    'Gyroid': {'c': 0.3941, 'a': 0.6435},
}
SCO2_NU_COEFFS = {
    'Diamond': {'c': 0.184809, 'a': 0.707421, 'd': -0.281792},
    'Gyroid': {'c': 0.192994, 'a': 0.722221, 'd': -0.044313},
}
CO2_THETA = {
    'Diamond': (5.116529451028265, 0.7145279830193259, 0.3962239747502244,
                -0.13822384274620997, 0.037642668209224774),
    'Gyroid': (5.132632037826328, 0.7203859410190846, 0.4010670336041154,
               0.070960180613071, 0.038179175396474085),
}


def _smooth_nu(tpms_type, Re, L_mm, D_h_mm, *, Pr=Pr_AIR):
    c = NU_COEFFS[tpms_type]
    return c['c'] * Pr ** (1/3) * Re ** c['a'] * (D_h_mm / L_mm) ** c['d']


def nu_from_Re(tpms_type, Re, eps_f, L_mm, D_h_mm, *, Pr=Pr_AIR):
    del eps_f
    Re_arr = np.asarray(Re, dtype=np.float64)
    return NU_ROUGHNESS_FACTOR * _smooth_nu(tpms_type, Re_arr, L_mm, D_h_mm, Pr=Pr)


def nu_vec(tpms_type, Re, L_mm, D_h_mm, *, Re_floor=10.0, Pr=Pr_AIR):
    Re_arr = np.maximum(np.asarray(Re, dtype=np.float64), Re_floor)
    return NU_ROUGHNESS_FACTOR * _smooth_nu(tpms_type, Re_arr, L_mm, D_h_mm, Pr=Pr)


def nu_water_topo(tpms_type, Re, Pr_water):
    Re_safe = np.maximum(Re, 1.0)
    co = WATER_NU_COEFFS[tpms_type]
    return co['c'] * Re_safe ** co['a'] * Pr_water ** (1 / 3)


def nu_sco2_topo(tpms_type, Re, Pr_sco2, L_mm, D_h_mm):
    if tpms_type not in SCO2_NU_COEFFS:
        raise NotImplementedError(
            f'sCO2 Nu fit only available for {sorted(SCO2_NU_COEFFS)} '
            f'(2026-07 sCO2 CFD campaign); {tpms_type!r} unsupported.')
    Re_safe = np.maximum(Re, 1.0)
    co = SCO2_NU_COEFFS[tpms_type]
    return (co['c'] * Re_safe ** co['a'] * Pr_sco2 ** (1 / 3)
            * (D_h_mm / L_mm) ** co['d'])


def nu_sco2_selected(tpms_type, Re, Pr, L_mm, D_h_mm, *, settings):
    settings.validate()
    base = nu_sco2_topo(tpms_type, Re, Pr, L_mm, D_h_mm)
    if settings.mode == 'cfd_smooth':
        return base
    alpha = settings.alpha_D if tpms_type == 'Diamond' else settings.alpha_G
    return alpha * base


def co2_nusselt(tpms, Re, Pr, L_mm, Dh_mm):
    re, pr, cell, dh = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (Re, Pr, L_mm, Dh_mm)))
    if not all(v.size and np.isfinite(v).all() and (v > 0).all()
               for v in (re, pr, cell, dh)):
        raise ValueError('CO2 closure inputs must be finite and positive')
    if tpms not in CO2_THETA:
        raise ValueError('CO2 supports Diamond and Gyroid only')
    b = CO2_THETA[tpms]
    x, y, z = np.log(re / 1e4), np.log(pr / 2.), np.log((dh / cell) / .5)
    result = 1.28 * np.exp(b[0] + b[1]*x + b[2]*y + b[3]*z + b[4]*x*x)
    return float(result) if result.ndim == 0 else result
