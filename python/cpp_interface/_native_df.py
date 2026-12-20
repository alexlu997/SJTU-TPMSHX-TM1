from __future__ import annotations
from collections import namedtuple
import errno, os
import numpy as np
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.model_configs.model_parameters import fixed_geometry_error
from . import _native_properties as _properties, extensions
from ._native_values import TOPOLOGY_CODES, count, geometry_topology, real_scalar

Selection = namedtuple('Selection', 'branch campaign scope flags scale_K scale_F application_u calibration_u runtime_u')
_FLUIDS = ('air', 'water', 'sco2', 'co2')
def _module(): return extensions.load('preparation').module
def _fluid_code(fluid): return _FLUIDS.index(fluid) if fluid in _FLUIDS else 4
def _raise_status(status, message, cause=0):
    if not status: return
    text = message or f'native preparation failed with code {status}'
    if status == 1: raise ValueError(text)
    if status == 2: raise MemoryError(text)
    if cause == 2: raise OverflowError(errno.ERANGE, os.strerror(errno.ERANGE))
    if cause: raise {1: ZeroDivisionError, 3: ValueError, 4: TypeError}[cause](text)
    if text == "Weights sum to zero, can't be normalized": raise ZeroDivisionError(text)
    raise RuntimeError(text)
def _call(name, *arguments):
    status, message, result = getattr(_module(), f'df_{name}')(*arguments)
    _raise_status(status, message)
    return result
def _pressure_failure(status, message, failure):
    if status:
        cause, events = failure
        if len(events) > _properties._EVENTS or cause > 4: raise RuntimeError('invalid native pressure failure diagnostics')
        _properties._floating_events(events)
        _raise_status(status, message, cause)
def _array(value):
    reject_boolean(value)
    return np.ascontiguousarray(np.asarray(value, dtype=np.float64)).ravel()
def _matching_fields(a, b, msg, *, ndim=None):
    reject_boolean(a); reject_boolean(b)
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if (ndim is not None and a.ndim != ndim) or a.shape != b.shape: raise ValueError(msg)
    return a, b, _array(a), _array(b)
def fixed(topology, lengths, walls):
    lengths, _, l_flat, t_flat = _matching_fields(lengths, walls, 'fixed DF fields must have matching extents')
    k, f = np.empty(lengths.shape, dtype=np.float64), np.empty(lengths.shape, dtype=np.float64)
    _call('fixed', TOPOLOGY_CODES[topology], l_flat, t_flat, k, f)
    return k, f
def _pack_pressure_args(topology, length, wall, *values, compressible=False, strict=False):
    reject_boolean(length); reject_boolean(wall)
    try: length, wall = float(length), float(wall)
    except ValueError as failure: raise ValueError(fixed_geometry_error()) from failure
    packed = [real_scalar(v, allow_nonfinite=True) for v in values]
    return [TOPOLOGY_CODES[topology], length, wall, *packed, *([bool(strict)] if compressible else [])], packed
def _unpack_compressible(payload, fallback, strict):
    dP, outlet_squared, no_pos, events = payload
    _properties._floating_events(events)
    return (fallback if no_pos and not strict else dP), outlet_squared, bool(no_pos)
def _finish_pressure_call(native_fn, arguments, packed, *, compressible=False, strict=False):
    status, message, fp_failure, payload = native_fn(*arguments)
    _pressure_failure(status, message, fp_failure)
    result, outlet_squared, no_pos = _unpack_compressible(payload, packed[2] if compressible else None, strict)
    return (result, outlet_squared, no_pos) if compressible else result
def pressure(topology, length, wall, *values, compressible=False, strict=False):
    args, packed = _pack_pressure_args(topology, length, wall, *values, compressible=compressible, strict=strict)
    fn = getattr(_module(), 'df_compressible' if compressible else 'df_incompressible')
    return _finish_pressure_call(fn, args, packed, compressible=compressible, strict=strict)
def pressure_caller(*, compressible=False):
    native_fn = getattr(_module(), 'df_compressible' if compressible else 'df_incompressible')
    def _bound_pressure(topology, length, wall, *values, strict=False):
        args, packed = _pack_pressure_args(topology, length, wall, *values, compressible=compressible, strict=strict)
        return _finish_pressure_call(native_fn, args, packed, compressible=compressible, strict=strict)
    return _bound_pressure
def pressure_gradient(rho, mu, u, permeability, inertial):
    shape, buffers = _properties._inputs((rho, mu, u, permeability, inertial))
    output = np.empty(buffers[0].size, dtype=np.float64)
    status, message, failure, events = _module().df_pressure_gradient(*buffers, output)
    _pressure_failure(status, message, failure)
    return _properties._restore(output, events, shape)
def compressible_slice_step(inv_k, eff_cf, mass_flux, temperature, inlet_pressure, viscosity, slice_length, *, strict=False):
    packed = [real_scalar(v, name=n, allow_nonfinite=True) for n, v in (
        ('inv_k', inv_k), ('eff_cf', eff_cf), ('mass_flux', mass_flux), ('temperature', temperature),
        ('inlet_pressure', inlet_pressure), ('viscosity', viscosity), ('slice_length', slice_length))]
    status, message, fp_failure, payload = _module().df_compressible_slice_step(*packed, bool(strict))
    _pressure_failure(status, message, fp_failure)
    return _unpack_compressible(payload, packed[4], strict)
def gyroid_air_hx_sf(lengths, walls):
    lengths, _, l_flat, t_flat = _matching_fields(lengths, walls, 'Gyroid air HX scale fields must have matching extents')
    output = np.empty(lengths.shape, dtype=np.float64)
    _call('gyroid_air_hx_sf', l_flat, t_flat, output)
    return output[()] if lengths.shape == () else output
def experiment_scope(topology, fluids, geometry_mode, cell, wall, symmetric, domain):
    code = geometry_topology(topology)
    if code not in (0, 1): raise ValueError(f'unsupported D-F experiment topology {topology!r} (code {code})')
    try: module = _module()
    except FileNotFoundError: return None
    except RuntimeError as error:
        if 'no default preparation extension' in str(error): return None
        raise
    length, height, depth = (domain + (0., 0., 0.))[:3]
    scope = module.df_experiment_scope(
        code, *(_fluid_code(f) for f in fluids), count(geometry_mode, name='geometry_mode'), bool(symmetric),
        real_scalar(cell, name='L_cell_mm', allow_nonfinite=True), real_scalar(wall, name='t_wall_mm', allow_nonfinite=True),
        *(real_scalar(v, allow_nonfinite=True) for v in (length, height, depth)), len(domain))
    return bool(scope & 1), bool(scope & 2), bool(scope & 4)
def selection(topology, fluid, lengths, walls, velocity=None, *, transfer=False, hx_design=False):
    if transfer and (topology != 'Gyroid' or fluid not in ('air', 'water')):
        raise ValueError('HX trend extrapolation is limited to Gyroid air/water')
    if fluid not in ('air', 'water', 'sco2'): raise ValueError(f'no approved experiment calibration for fluid {fluid!r}')
    args = [TOPOLOGY_CODES[topology], ('air', 'water', 'sco2').index(fluid), bool(transfer), _array(lengths), _array(walls)]
    try: raw = _call('correction_select', *args, None, False, hx_design)
    except ValueError as failure:
        if not str(failure).endswith(' HX experiment calibration requires inlet velocity') or velocity is None: raise
        try: raw = _call('correction_select', *args, _array(velocity), True, hx_design)
        except ValueError as invalid:
            if str(invalid) != 'HX velocity outside application window': raise
            from tm1.model_configs.model_parameters import load_preparation_df_parameters
            lo, hi = load_preparation_df_parameters()['hx']['application_u_mps'][fluid][topology]
            raise ValueError(f'{fluid} HX experiment calibration requires {lo:.6g}<=u<={hi:.6g} m/s for {topology}; got {summary(velocity)}') from invalid
    return Selection(*raw)
def scales(topology, selected, lengths, walls, velocity=None):
    reject_boolean(lengths); reject_boolean(walls)
    if selected.branch:
        reject_boolean(velocity)
        shape = np.broadcast(np.asarray(lengths), np.asarray(walls), np.asarray(velocity, dtype=float)).shape
    else: shape = np.broadcast(np.asarray(lengths, dtype=float), np.asarray(walls, dtype=float)).shape
    l_flat, t_flat = (_array(np.broadcast_to(v, shape)) for v in (lengths, walls))
    k, f = np.empty(shape, dtype=np.float64), np.empty(shape, dtype=np.float64)
    _call('correction_scales', TOPOLOGY_CODES[topology], tuple(selected), l_flat, t_flat, k, f)
    return k, f[()] if not selected.branch and shape == () else f
def apply_scale(base, scale, *, prepared=False):
    reject_boolean(base); reject_boolean(scale)
    base, scale = np.broadcast_arrays(np.asarray(base, dtype=float), np.asarray(scale, dtype=float))
    output = np.empty(base.shape, dtype=np.float64)
    _call('apply_scale', _array(base), _array(scale), bool(prepared), output)
    return output
def summary(value):
    reject_boolean(value)
    value = np.asarray(value, dtype=float)
    lo, hi, is_scalar = _call('summarize', _array(value), bool(value.ndim == 0 or value.size == 1))
    return lo if is_scalar else {'min': lo, 'max': hi}
def co2_factors():
    k, f = _call('co2_factors')
    return float(k), float(f)
def _pack_quick_side_selection_args(topology, fluid, cell_mm, wall_mm):
    return (geometry_topology(topology), _fluid_code(fluid),
            real_scalar(cell_mm, name='L_cell_mm'), real_scalar(wall_mm, name='t_wall_mm'))
def _finish_quick_side_selection_call(native_fn, packed_args):
    status, message, result = native_fn(*packed_args)
    _raise_status(status, message)
    supported, geom_transfer, scale_F, campaign, scope, reason = result
    return dict(supported=bool(supported), geometry_transfer=bool(geom_transfer), scale_F=float(scale_F),
                campaign=str(campaign), scope=str(scope), reason=str(reason))
def quick_side_selection(topology, fluid, cell_mm, wall_mm):
    return _finish_quick_side_selection_call(_module().df_quick_side_selection,
                                             _pack_quick_side_selection_args(topology, fluid, cell_mm, wall_mm))
def quick_side_selection_caller():
    native_fn = _module().df_quick_side_selection
    return lambda topology, fluid, cell_mm, wall_mm: _finish_quick_side_selection_call(
        native_fn, _pack_quick_side_selection_args(topology, fluid, cell_mm, wall_mm))
def _column_major(value):
    first, second = map(abs, value.strides)
    return 0 < first < second
def project_rows(lengths, walls, target_count, direction, widths=None, source_grid=None):
    reject_boolean(lengths); reject_boolean(walls)
    l0, t0 = np.asarray(lengths), np.asarray(walls)
    if l0.ndim != 2 or l0.shape != t0.shape: raise ValueError('projection requires matching two-dimensional L/t fields')
    dx0, dy0 = (None, None) if source_grid is None else tuple(np.asarray(reject_boolean(w)) for w in source_grid)
    dx, dy = (_array([] if w is None else w) for w in (dx0, dy0))
    n_target = count(target_count, name='target_count')
    lr, tr, indices = np.empty(n_target, dtype=np.float64), np.empty(n_target, dtype=np.float64), np.empty(n_target, dtype=np.int64)
    _call('project_rows', *l0.shape, _array(l0), _array(t0), _column_major(l0), _column_major(t0),
          count(direction, name='direction'), n_target, dx, dy, _array([] if widths is None else widths), lr, tr, indices)
    return lr, tr, indices
def row_means(permeability, inertial):
    p, i, k_flat, f_flat = _matching_fields(permeability, inertial, 'DF row means require matching two-dimensional fields', ndim=2)
    kr, fr = np.empty(p.shape[1], dtype=np.float64), np.empty(p.shape[1], dtype=np.float64)
    _call('row_means', *p.shape, k_flat, f_flat, _column_major(p), _column_major(i), kr, fr)
    return kr, fr
_UNPATCHED_PRESSURE = pressure
_UNPATCHED_QUICK_SIDE_SELECTION = quick_side_selection
