from __future__ import annotations

from tm1.run_control.run_environment import _resolve_chi_s
import warnings

import numpy as np

from .tpms_geometry import compute_geometry as _tpms_geom
from .tpms_geometry import compute_geometry_fields as _tpms_geom_fields
from tm1.physical_models._native_gateway import _native_geometry
from tm1.physical_models._native_gateway import _native_properties
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.physical_models._native_gateway import record_range
from tm1.model_configs.model_parameters import load_model_parameters
from tm1.model_configs.units import CELSIUS_ZERO_K

_MODEL_PARAMETERS = load_model_parameters()

# ── Physical constants ────────────────────────────────────────
R = _MODEL_PARAMETERS['constants']['gas_constant']
M_air = _MODEL_PARAMETERS['constants']['air_molar_mass']
P_atm = _MODEL_PARAMETERS['constants']['standard_pressure_pa']

# ── Air property correlations ─────────────────────────────────

# Validity ranges for the fitted correlations (per docstrings below).
_AIR_T_RANGE = tuple(_MODEL_PARAMETERS['air']['temperature_range_K'])
_AIR_CP_RANGE = tuple(_MODEL_PARAMETERS['air']['cp_temperature_range_K'])
_WATER_T_RANGE = tuple(_MODEL_PARAMETERS['water']['temperature_range_K'])
_AIR_CP_COEFFICIENTS = tuple(_MODEL_PARAMETERS['air']['cp_coefficients'])
_WATER_CP = _MODEL_PARAMETERS['water']['cp']
_MODEL_H_REFERENCE = _MODEL_PARAMETERS['constants']['model_h_reference_K']
_AIR_SUTHERLAND = tuple(_MODEL_PARAMETERS['air']['sutherland'])
_AIR_CONDUCTIVITY = tuple(_MODEL_PARAMETERS['air']['conductivity'])
_WATER_DENSITY = tuple(_MODEL_PARAMETERS['water']['density'])
_WATER_VISCOSITY = tuple(_MODEL_PARAMETERS['water']['viscosity'])
_WATER_CONDUCTIVITY = tuple(_MODEL_PARAMETERS['water']['conductivity'])

def model_h_coefficients(fluid):
    if fluid == 'air':
        return (*_AIR_CP_COEFFICIENTS, CELSIUS_ZERO_K, _MODEL_H_REFERENCE)
    if fluid == 'water':
        return (_WATER_CP, 0.0, 0.0, CELSIUS_ZERO_K, _MODEL_H_REFERENCE)
    raise ValueError('model h supports only air and water')

_range_warnings_emitted = set()

def record_temperature_ranges(fluid, T, *, source='property_state'):
    if T is None:
        return
    if fluid == 'air':
        fits = (('air_viscosity', _AIR_T_RANGE),
                ('air_conductivity', _AIR_T_RANGE), ('air_cp', _AIR_CP_RANGE))
    elif fluid == 'water':
        fits = tuple((f'water_{name}', _WATER_T_RANGE)
                     for name in ('density', 'viscosity', 'conductivity', 'cp'))
    else:
        return
    for name, bounds in fits:
        record_range((source, name), T, bounds,
                     label=name, quantity='T', unit='K')

def _warn_range_once(name: str, T, lo: float, hi: float) -> None:
    T_arr = np.asarray(reject_boolean(T), dtype=float)
    if T_arr.size == 0:
        return
    if record_range(('property', name), T_arr, (lo, hi),
                    label=name, quantity='T', unit='K'):
        return
    T_min = float(T_arr.min())
    T_max = float(T_arr.max())
    message = _range_notice(name, T_min, T_max, lo, hi)
    if message is not None:
        warnings.warn(message, stacklevel=3)

def _range_notice(name, T_min, T_max, lo, hi):
    if T_min < lo or T_max > hi:
        message = (
            f"{name}: T=[{T_min:.1f}, {T_max:.1f}] K outside fitted range "
            f"[{lo:.1f}, {hi:.1f}] K — extrapolating.")
        key = (name, round(T_min, 1), round(T_max, 1))
        if key in _range_warnings_emitted:
            return
        _range_warnings_emitted.add(key)
        return message

def air_viscosity(T_K: float) -> float:
    _warn_range_once('air_viscosity', T_K, *_AIR_T_RANGE)
    return _native_properties.empirical(0, T_K)

def air_conductivity(T_K: float) -> float:
    _warn_range_once('air_conductivity', T_K, *_AIR_T_RANGE)
    return _native_properties.empirical(1, T_K)

def air_density(T_K, P_Pa: float = 101325.0):
    return _native_properties.empirical(2, T_K, P_Pa)

def air_cp(T_K):
    _warn_range_once('air_cp', T_K, *_AIR_CP_RANGE)
    return _native_properties.empirical(3, T_K)

# ── Water property correlations ───────────────────────────────

def water_density(T_K):
    _warn_range_once('water_density', T_K, *_WATER_T_RANGE)
    return _native_properties.empirical(4, T_K)

def water_viscosity(T_K):
    _warn_range_once('water_viscosity', T_K, *_WATER_T_RANGE)
    return _native_properties.empirical(5, T_K)

def water_conductivity(T_K):
    _warn_range_once('water_conductivity', T_K, *_WATER_T_RANGE)
    return _native_properties.empirical(6, T_K)

def water_cp(T_K):
    _warn_range_once('water_cp', T_K, *_WATER_T_RANGE)
    return _native_properties.empirical(7, T_K)

# ── Geometry-only interface (no fluid needed) ─────────────────

# Solid-conduction tortuosity correction chi_s: K_ss = chi_s*(1-eps)*k_s.
# The naive `K_ss = (1 - eps) * k_s` assumes parallel solid paths aligned
# with the heat-flow direction; the real curved sheet network conducts less.
#
# B2 (2026-07-06): chi_s is now FITTED from unit-cell periodic numerical
# homogenization (runs/tools/homogenize_chi_s.py — steady conduction on the
# production N=128 voxel geometry, the same |phi|<=C(t/L) mask as eps/A_0;
# per-point 3-axis isotropy 0.00% by cubic symmetry, full-solid/laminate
# analytic checks exact; data validation/chi_s_homogenization.csv).
# Linear fit over the production window t/L 0.03-0.20 (eps 0.27-0.91),
# max residual ~0.012:
#     chi_s = c0 + c1*(1-eps)
# Thin-wall caveat: at t/L <~ 0.05 the wall spans only ~4 voxels and the
# fit inherits a small low bias; N-refinement at the Shanghai point
# (Gyroid, eps 0.737) extrapolates chi 0.655(N=128) -> ~0.667 (thin-sheet
# theoretical limit 2/3), i.e. the baked values sit ~2% below continuum.
#
# Env var TPMSHX_CHI_S (a constant) still overrides everything — legacy
# escape hatch; the historical default was the uncalibrated 1.0.
def chi_s_eff(tpms_type: str, eps):
    result = _native_geometry.chi_fields(tpms_type, eps, chi_s=_resolve_chi_s())
    return float(result) if result.ndim == 0 else result

def geometry(tpms_type: str, L_cell_mm: float, t_mm: float, k_s: float,
             chi_s: float | None = None, N: int = 128) -> dict:
    result = _tpms_geom(tpms_type, L_cell_mm, t_mm, N)
    material = _native_geometry.material_fields(
        tpms_type, result['epsilon'], k_s, chi_s=_resolve_chi_s(chi_s))
    value = material['K_ss'][()]
    result['K_ss'] = value if isinstance(k_s, np.generic) else float(value)
    return result

def geometry_fields(tpms_type: str, L_field_mm, t_field_mm, k_s: float,
                    chi_s: float | None = None, N: int = 128) -> dict:
    fields = _tpms_geom_fields(tpms_type, L_field_mm, t_field_mm, N)
    material = _native_geometry.material_fields(
        tpms_type, fields['epsilon'], k_s, chi_s=_resolve_chi_s(chi_s))
    fields['K_ss'] = material['K_ss']
    return fields
