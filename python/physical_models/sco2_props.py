from __future__ import annotations

from functools import lru_cache

from tm1.model_configs.model_parameters import load_model_parameters
from tm1.data_types.compute_config import SCO2_P_RANGE_PA as P_RANGE_PA  # noqa: F401 - public range constant
from tm1.data_types.numeric_inputs import non_boolean_float, reject_boolean
from tm1.physical_models._native_gateway import _native_properties
T_RANGE_K = tuple(load_model_parameters()['sco2']['temperature_range_K'])

def _validate_state(T_K, P_Pa, *, where=None) -> None:
    import numpy as _np
    T = _np.asarray(reject_boolean(T_K), dtype=float)
    P = _np.asarray(reject_boolean(P_Pa), dtype=float)
    try:
        _native_properties.sco2_validate(T, P)
    except _native_properties.StateError as error:
        message, failure = str(error), error.failure
    else:
        return
    _raise_state_error(message, failure, T, P, where=where)

def _raise_state_error(message, failure, T, P, *, where=None):
    import numpy as _np
    if failure.reason == 1:
        try:
            _np.broadcast_shapes(T.shape, P.shape)
        except ValueError:
            raise _native_properties._ufunc_shape_error(T.shape, P.shape) from None
    if where is not None:
        broadcast_T, broadcast_P = _np.broadcast_arrays(T, P)
        if not broadcast_T.size:
            raise IndexError('index 0 is out of bounds for axis 0 with size 0')
        candidates = []
        absent = _np.iinfo(_np.uintp).max
        for original, first in ((T, failure.first_t_index), (P, failure.first_p_index)):
            if first == absent:
                continue
            local = _np.unravel_index(first, original.shape)
            index = (0,) * (broadcast_T.ndim - original.ndim) + tuple(int(value) for value in local)
            candidates.append(int(_np.ravel_multi_index(index, broadcast_T.shape)))
        index = tuple(int(value) for value in _np.unravel_index(min(candidates), broadcast_T.shape))
        message += f'; {where}, index={index}, T={broadcast_T[index]} K, P={broadcast_P[index]} Pa'
    raise ValueError(message) from None

@_native_properties.cache_controls(_native_properties.SCO2_CACHE)
def _prop(key: str, T_K: float, P_Pa: float) -> float:
    try:
        return _native_properties.cached_sco2(key, non_boolean_float(T_K), non_boolean_float(P_Pa))
    except _native_properties.StateError as error:
        raise ValueError(str(error)) from None

def sco2_prop(key: str | tuple[str, ...], T_K, P_Pa):
    import numpy as _np
    T = _np.asarray(reject_boolean(T_K), dtype=float)
    P = _np.asarray(reject_boolean(P_Pa), dtype=float)
    if isinstance(key, str) and T.ndim == 0 and P.ndim == 0:
        return _prop(key, float(T), float(P))
    _validate_state(T, P)
    shape = _np.broadcast_shapes(T.shape, P.shape)
    Tf = _np.ascontiguousarray(_np.broadcast_to(T, shape)).ravel()
    Pf = _np.ascontiguousarray(_np.broadcast_to(P, shape)).ravel()
    try:
        out = _native_properties.sco2_pt(key, Tf, Pf)
    except _native_properties.StateError as error:
        raise ValueError(str(error)) from None
    if not isinstance(key, str):
        return _np.ascontiguousarray(_np.asarray(out, dtype=float)).reshape(
            (len(key),) + shape)
    return _np.asarray(out, dtype=float).reshape(shape)

@lru_cache(maxsize=4096)
def _sco2_temperature_cached(h_Jkg: float, P_Pa: float) -> float:
    _native_properties.sco2_scalar_pressure(float(P_Pa))
    try:
        return _native_properties.sco2_hp(float(h_Jkg), float(P_Pa), scalar=True)
    except _native_properties.StateError as error:
        raise ValueError(str(error)) from None

def sco2_temperature(h_Jkg: float, P_Pa: float) -> float:
    reject_boolean(h_Jkg)
    reject_boolean(P_Pa)
    return _sco2_temperature_cached(h_Jkg, P_Pa)

sco2_temperature.cache_info = _sco2_temperature_cached.cache_info  # type: ignore[attr-defined]
sco2_temperature.cache_clear = _sco2_temperature_cached.cache_clear  # type: ignore[attr-defined]
sco2_temperature.cache_parameters = _sco2_temperature_cached.cache_parameters  # type: ignore[attr-defined]

def sco2_temperature_from_enthalpy(h_Jkg, P_Pa):
    import numpy as _np
    h = _np.asarray(reject_boolean(h_Jkg), dtype=float)
    P = _np.asarray(reject_boolean(P_Pa), dtype=float)
    if h.ndim == 0 and P.ndim == 0:
        return sco2_temperature(float(h), float(P))
    shape = _np.broadcast_shapes(h.shape, P.shape)
    hf = _np.ascontiguousarray(_np.broadcast_to(h, shape)).ravel()
    Pf = _np.ascontiguousarray(_np.broadcast_to(P, shape)).ravel()
    try:
        return _native_properties.sco2_hp(hf, Pf).reshape(shape)
    except _native_properties.StateError as error:
        raise ValueError(str(error)) from None
