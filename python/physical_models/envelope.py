"""Compressible validity checks for the SIMPLE/LTNE solvers.

The full solver qualifies actual cell absolute pressures and local Mach
numbers, together with physical inlet-pressure matching in the coupled loop.
A positive/subsonic field with the wrong inlet pressure is not a solution of
the requested operating point.

The 1D Forchheimer estimate describes straight, isothermal flow. Its failure
is not proof that a turning, non-isothermal coupled flow has no solution.
``predict_outlet_p_sq`` retains that limited estimate; full 2D/3D startup
and bounded pressure updates live in the native pressure driver.
The final-field floor, nonfinite and Mach gates below remain unchanged.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from tm1.model_configs.model_parameters import load_model_parameters
from tm1.cpp_interface import _native_result_checks
from tm1.cpp_interface._native_values import non_boolean_float, reject_boolean
from tm1.run_control.diagnostics import ChokedFlowError

_MODEL_PARAMETERS = load_model_parameters()
R_AIR_DEFAULT = _MODEL_PARAMETERS['envelope']['r_air_default']
GAMMA_AIR = _MODEL_PARAMETERS['envelope']['gamma_air']

ENVELOPE_MODES = ('raise', 'warn', 'off')

# The native pressure check in native/numerics/pressure_reference.cpp uses the same
# model parameter. A minimum absolute pressure at or below the floor, including
# its relative tolerance, is outside the compressible envelope.
PRESSURE_FLOOR_PA = _MODEL_PARAMETERS['envelope']['pressure_floor_pa']


def predict_outlet_p_sq(P_in: float, T_in: float, C_est: float, L: float,
                        *, R: float = R_AIR_DEFAULT) -> float:
    """1D compressible Forchheimer outlet pressure squared.

    ``P_out^2 = P_in^2 - 2 R T C_est L`` with ``C_est = mu*G/K + cF*G^2`` and
    ``G = rho*u`` (mass flux, constant along the pipe). Returns a float that is
    nonpositive when that isothermal 1D model has no positive outlet state.
    """
    square = _native_result_checks.pressure_square(non_boolean_float(P_in))
    return _native_result_checks.outlet_pressure_squared(
        square, non_boolean_float(R), non_boolean_float(T_in), non_boolean_float(C_est), non_boolean_float(L))




def mach(vmax: float, T_ref: float, *, R: float = R_AIR_DEFAULT,
         gamma: float = GAMMA_AIR) -> float:
    """Mach number of speed ``vmax`` against the local sound speed at T_ref."""
    c = _native_result_checks.sound_speed(
        non_boolean_float(gamma), non_boolean_float(R), non_boolean_float(T_ref))
    return _native_result_checks.mach_from_sound(non_boolean_float(vmax), c)


def mach_field_max(vmag: ArrayLike, T_field: ArrayLike, *, R: float = R_AIR_DEFAULT,
                   gamma: float = GAMMA_AIR) -> float:
    """Conservative peak Mach over a field: max over cells of
    ``|v|_cell / sqrt(gamma R T_cell)``.

    Using each cell's LOCAL temperature (not the hot inlet T) matters because
    the peak |v| sits at the low-density / low-pressure end where the gas can be
    colder than the inlet — a colder cell has a lower sound speed and thus a
    HIGHER Mach, which a single hot-inlet sound speed would under-estimate.
    """
    if not (isinstance(vmag, np.ndarray) and vmag.size == 0):
        reject_boolean(vmag)
    v = np.asarray(vmag, dtype=np.float64)
    if v.size == 0:
        return 0.0
    T = _native_result_checks.field_temperature_floor(np.asarray(reject_boolean(T_field), dtype=np.float64))
    c = _native_result_checks.field_sound_speed(T, non_boolean_float(gamma), non_boolean_float(R))
    try:
        v, c = np.broadcast_arrays(v, c)
    except ValueError:
        shapes = ['(' + ','.join(map(str, value.shape)) + (',' if value.ndim == 1 else '') + ')'
                  for value in (v, c)]
        raise ValueError('operands could not be broadcast together with shapes ' + ' '.join(shapes) + ' ') from None
    return _native_result_checks.field_mach_max(v, c)


def assess_solution_validity(P_abs_min: float, vmax: float, T_ref: float, *,
                             mach_limit: float = 1.0, R: float = R_AIR_DEFAULT,
                             gamma: float = GAMMA_AIR,
                             ma_max: float | None = None) -> tuple[bool, list[str]]:
    """Post-solve physical-validity check on the converged fields.

    Return ``(valid, reasons)``. A nonfinite minimum pressure or peak Mach
    number is invalid. The minimum absolute pressure must exceed the floor
    plus its relative tolerance. The peak Mach number must be below mach_limit.
    Use ma_max when supplied. Otherwise compute Mach from vmax and T_ref.
    """
    reasons = []
    # A diverged solve can leave NaN/inf in the pressure/velocity field. Every
    # float comparison against NaN is False, so the floor/Mach branches below
    # would silently skip and report a NaN field as valid — the same silent
    # garbage this gate exists to catch, just via NaN instead of finite |v|.
    # Treat non-finite inputs as off-envelope explicitly (audit 2026-06-28).
    pressure_state = _native_result_checks.pressure_flags(P_abs_min, PRESSURE_FLOOR_PA, 1.0e-6)
    if pressure_state == 1:
        reasons.append(
            f"non-finite absolute pressure (min P = {P_abs_min}) — the solver "
            "diverged (NaN/inf field)")
    elif pressure_state == 2:
        reasons.append(
            f"pressure clipped to the {PRESSURE_FLOOR_PA:.0f} Pa floor "
            f"(min absolute P = {float(P_abs_min):.1f} Pa) — the solve left "
            "the compressible envelope")
    Ma = float(ma_max) if ma_max is not None else mach(vmax, T_ref, R=R,
                                                       gamma=gamma)
    mach_state = _native_result_checks.mach_limit_flags(Ma, mach_limit)
    if mach_state == 1:
        reasons.append(
            f"non-finite Mach (Ma = {Ma}) — the solver diverged "
            "(NaN/inf velocity or temperature field)")
    elif mach_state == 2:
        reasons.append(
            f"supersonic: Ma_max = {Ma:.2f} >= {float(mach_limit):g}")
    return (len(reasons) == 0, reasons)


def gate_solution(P_abs_min: float, vmax: float, T_ref: float, *,
                  mode: str = 'raise', dims: str = '3D', mach_limit: float = 1.0,
                  R: float = R_AIR_DEFAULT, gamma: float = GAMMA_AIR,
                  ma_max: float | None = None) -> tuple[bool, list[str]]:
    """Post-solve gate shared by the 2D and 3D pipelines.

    Runs :func:`assess_solution_validity`; with ``mode='raise'`` raise
    :class:`ChokedFlowError` (labelled by ``dims``) when the converged field is
    non-physical, otherwise just return ``(valid, reasons)``. ``'warn'`` /
    ``'off'`` never raise.

    ``mode`` is validated against :data:`ENVELOPE_MODES`, so an unknown mode fails
    loudly instead of silently degrading a ``'raise'`` intent into ``'off'``
    (audit 2026-06-28).
    """
    if mode not in ENVELOPE_MODES:
        raise ValueError(f"unknown envelope mode {mode!r}; "
                         f"expected one of {ENVELOPE_MODES}")
    valid, reasons = assess_solution_validity(
        P_abs_min, vmax, T_ref, mach_limit=mach_limit, R=R, gamma=gamma,
        ma_max=ma_max)
    if mode == 'raise' and not valid:
        raise ChokedFlowError(
            f"{dims} solver returned a non-physical field (caught post-solve): "
            + "; ".join(reasons)
            + ". Reduce the inlet velocity, shorten the streamwise domain, or "
              "raise the inlet pressure.")
    return valid, reasons
