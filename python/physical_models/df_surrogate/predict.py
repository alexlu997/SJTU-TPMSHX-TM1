from __future__ import annotations

import warnings

import numpy as np

from tm1.data_types.numeric_inputs import reject_boolean
from tm1.model_configs.model_parameters import load_model_parameters
from tm1.run_control.run_warnings import record_warning
from tm1.physical_models._native_gateway import _native_df
from .backend import METHOD as SCO2_DF_METHOD  # noqa: F401 - public model identifier
from .backend import available_methods as available_methods
from .backend import get_backend, resolve_method as _resolve_method

R_AIR = load_model_parameters()['envelope']['r_air_default']

# One-shot warnings when the 1D pressure approximation has no positive outlet
# pressure solution, with separate records for each return policy.
_CHOKE_WARNED: set = set()

def reset_choke_warn_registry() -> None:
    _CHOKE_WARNED.clear()

def _get_model(tpms_type: str, method: str | None = None):
    return get_backend(tpms_type, _resolve_method(method))

# ==================================================================
# Public API
# ==================================================================

def predict_K_cF(tpms_type: str, L_mm: float, t_mm: float,
                 eps_f: float, method: str | None = None) -> tuple[float, float]:
    return _get_model(tpms_type, method).predict(L_mm, t_mm, eps_f)

def predict_K_cF_vec(tpms_type: str, L_mm: np.ndarray, t_mm: np.ndarray,
                     eps_f: np.ndarray, method: str | None = None
                     ) -> tuple[np.ndarray, np.ndarray]:
    L_arr = np.asarray(reject_boolean(L_mm), dtype=np.float64)
    t_arr = np.asarray(reject_boolean(t_mm), dtype=np.float64)
    e_arr = np.asarray(reject_boolean(eps_f), dtype=np.float64)
    shape = np.broadcast(L_arr, t_arr, e_arr).shape

    model = _get_model(tpms_type, method)
    L_flat = np.broadcast_to(L_arr, shape).ravel()
    t_flat = np.broadcast_to(t_arr, shape).ravel()
    K, cF = model.predict_batch(L_flat, t_flat)
    return K.reshape(shape), cF.reshape(shape)

def predict_dP(tpms_type: str, L_mm: float, t_mm: float, eps_f: float,
               u: float, rho: float, mu: float,
               L_channel_m: float, method: str | None = None) -> float:
    _get_model(tpms_type, method)
    return _native_df.pressure(tpms_type, L_mm, t_mm, u, rho, mu, L_channel_m)

def predict_dP_compressible(tpms_type: str, L_mm: float, t_mm: float,
                            eps_f: float, G: float, T: float,
                            P_in: float, mu: float,
                            L: float, strict: bool = False,
                            method: str | None = None) -> float:
    _get_model(tpms_type, method)
    result, P_out_sq, no_positive_outlet = _native_df.pressure(
        tpms_type, L_mm, t_mm, G, T, P_in, mu, L, compressible=True, strict=strict)
    if no_positive_outlet:
        _record_pressure_limit(tpms_type, L_mm, t_mm, P_out_sq, strict)
    return result

def pressure_limit_message(P_out_sq, strict):
    return_policy = ("returning NaN (strict=True)." if strict else
                     "returning P_in as a fallback dP (strict=False).")
    return (
        f"[D-F approximation] 1D isothermal air pressure model has no "
        f"positive outlet pressure solution (P_out^2={P_out_sq:.3e} <= 0); "
        f"{return_policy} This is not a physical choking diagnosis. "
        "Check mass flux, channel length and inlet pressure.")

def _record_pressure_limit(tpms_type, L_mm, t_mm, P_out_sq, strict):
    # No positive P_out: preserve each return policy without interpreting
    # failure of this approximation as a physical choking diagnosis.
    _choke_key = (tpms_type, round(float(L_mm), 2), round(float(t_mm), 2),
                  bool(strict))
    message = pressure_limit_message(P_out_sq, strict)
    if (not record_warning(('df_choke', *_choke_key), message)
            and _choke_key not in _CHOKE_WARNED):
        _CHOKE_WARNED.add(_choke_key)
        warnings.warn(message, stacklevel=3)
