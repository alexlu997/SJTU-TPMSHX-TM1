"""Pack fixed D-F, correction, and projection inputs for the preparation extension."""
from __future__ import annotations

from collections import namedtuple
import errno
import os

import numpy as np

from tm1.data_types.numeric_inputs import reject_boolean
from tm1.model_configs.model_parameters import fixed_geometry_error

from . import _native_properties as _properties, extensions
from ._native_values import TOPOLOGY_CODES, count, geometry_topology, real_scalar


Selection = namedtuple(
    'Selection',
    'branch campaign scope flags scale_K scale_F application_u calibration_u runtime_u',
)


def _module():
    return extensions.load('preparation').module


def _raise_status(status, message, cause=0):
    if status:
        text = message or f'native preparation failed with code {status}'
        if status == 1:
            raise ValueError(text)
        if status == 2:
            raise MemoryError(text)
        if cause == 2:
            raise OverflowError(errno.ERANGE, os.strerror(errno.ERANGE))
        if cause:
            raise {1: ZeroDivisionError, 3: ValueError, 4: TypeError}[cause](text)
        if text == "Weights sum to zero, can't be normalized":
            raise ZeroDivisionError(text)
        raise RuntimeError(text)


def _call(name, *arguments):
    status, message, result = getattr(_module(), f'df_{name}')(*arguments)
    _raise_status(status, message)
    return result


def _pressure_failure(status, message, failure):
    if status:
        cause, events = failure
        if len(events) > _properties._EVENTS or cause > 4:
            raise RuntimeError('invalid native pressure failure diagnostics')
        _properties._floating_events(events)
        _raise_status(status, message, cause)


def _array(value):
    reject_boolean(value)
    return np.ascontiguousarray(np.asarray(value, dtype=np.float64)).ravel()


def fixed(topology, lengths, walls):
    reject_boolean(lengths)
    reject_boolean(walls)
    lengths, walls = np.asarray(lengths, dtype=np.float64), np.asarray(walls, dtype=np.float64)
    if lengths.shape != walls.shape:
        raise ValueError('fixed DF fields must have matching extents')
    shape = lengths.shape
    l_flat, t_flat = _array(lengths), _array(walls)
    k, f = np.empty(shape, dtype=np.float64), np.empty(shape, dtype=np.float64)
    _call('fixed', TOPOLOGY_CODES[topology], l_flat, t_flat, k, f)
    return k, f


def _pack_pressure_args(topology, length, wall, *values, compressible=False, strict=False):
    reject_boolean(length)
    reject_boolean(wall)
    try:
        length, wall = float(length), float(wall)
    except ValueError as failure:
        raise ValueError(fixed_geometry_error()) from failure
    packed = [real_scalar(value, allow_nonfinite=True) for value in values]
    arguments = [TOPOLOGY_CODES[topology], length, wall, *packed]
    if compressible:
        arguments.append(bool(strict))
    return arguments, packed


def _finish_pressure_call(native_fn, arguments, packed, *, compressible=False, strict=False):
    status, message, fp_failure, payload = native_fn(*arguments)
    _pressure_failure(status, message, fp_failure)
    dP, outlet_squared, no_positive_outlet, events = payload
    _properties._floating_events(events)
    result = packed[2] if compressible and no_positive_outlet and not strict else dP
    if compressible:
        return result, outlet_squared, bool(no_positive_outlet)
    return result


def pressure(topology, length, wall, *values, compressible=False, strict=False):
    # Preserve original argument validation and packing before resolving the native module.
    arguments, packed = _pack_pressure_args(
        topology, length, wall, *values, compressible=compressible, strict=strict,
    )
    name = 'df_compressible' if compressible else 'df_incompressible'
    native_fn = getattr(_module(), name)
    return _finish_pressure_call(native_fn, arguments, packed, compressible=compressible, strict=strict)


def pressure_caller(*, compressible=False):
    """Verify the preparation extension once and return a bound native pressure callable for one pool."""
    name = 'df_compressible' if compressible else 'df_incompressible'
    native_fn = getattr(_module(), name)

    def _bound_pressure(topology, length, wall, *values, strict=False):
        arguments, packed = _pack_pressure_args(
            topology, length, wall, *values, compressible=compressible, strict=strict,
        )
        return _finish_pressure_call(native_fn, arguments, packed, compressible=compressible, strict=strict)

    return _bound_pressure


def pressure_gradient(rho, mu, u, permeability, inertial):
    """Evaluate the original ordered gradient with supplied K/cF data."""
    shape, buffers = _properties._inputs((rho, mu, u, permeability, inertial))
    output = np.empty(buffers[0].size, dtype=np.float64)
    status, message, failure, events = _module().df_pressure_gradient(*buffers, output)
    _pressure_failure(status, message, failure)
    return _properties._restore(output, events, shape)


def compressible_slice_step(inv_k, eff_cf, mass_flux, temperature, inlet_pressure, viscosity, slice_length, *,
                            strict=False):
    """Evaluate one isothermal compressible Darcy-Forchheimer slice step from effective coefficients."""
    packed = [
        real_scalar(value, name=name, allow_nonfinite=True)
        for name, value in (
            ('inv_k', inv_k),
            ('eff_cf', eff_cf),
            ('mass_flux', mass_flux),
            ('temperature', temperature),
            ('inlet_pressure', inlet_pressure),
            ('viscosity', viscosity),
            ('slice_length', slice_length),
        )
    ]
    status, message, fp_failure, payload = _module().df_compressible_slice_step(*packed, bool(strict))
    _pressure_failure(status, message, fp_failure)
    dP, outlet_squared, no_positive_outlet, events = payload
    _properties._floating_events(events)
    result = packed[4] if no_positive_outlet and not strict else dP
    return result, outlet_squared, bool(no_positive_outlet)


def gyroid_air_hx_sf(lengths, walls):
    """Evaluate per-cell Gyroid air HX Rule C inertial scale factors."""
    reject_boolean(lengths)
    reject_boolean(walls)
    lengths, walls = np.asarray(lengths, dtype=np.float64), np.asarray(walls, dtype=np.float64)
    if lengths.shape != walls.shape:
        raise ValueError('Gyroid air HX scale fields must have matching extents')
    shape = lengths.shape
    l_flat, t_flat = _array(lengths), _array(walls)
    output = np.empty(shape, dtype=np.float64)
    _call('gyroid_air_hx_sf', l_flat, t_flat, output)
    return output[()] if shape == () else output


def experiment_scope(topology, fluids, geometry_mode, cell, wall, symmetric, domain):
    code = geometry_topology(topology)
    if code not in (0, 1):
        raise ValueError(f'unsupported D-F experiment topology {topology!r} (code {code})')
    try:
        module = _module()
    except FileNotFoundError:
        # Static checks can run before a preparation extension is installed.
        return None
    except RuntimeError as error:
        if 'no default preparation extension' in str(error):
            return None
        raise
    # The native selector uses code 4 for an unknown fluid.
    codes = [next((i for i, name in enumerate(('air', 'water', 'sco2', 'co2')) if name == fluid), 4)
             for fluid in fluids]
    length, height, depth = (domain + (0., 0., 0.))[:3]
    scope = module.df_experiment_scope(
        code, *codes, count(geometry_mode, name='geometry_mode'), bool(symmetric),
        real_scalar(cell, name='L_cell_mm', allow_nonfinite=True),
        real_scalar(wall, name='t_wall_mm', allow_nonfinite=True),
        real_scalar(length, allow_nonfinite=True),
        real_scalar(height, allow_nonfinite=True),
        real_scalar(depth, allow_nonfinite=True),
        len(domain))
    return bool(scope & 1), bool(scope & 2), bool(scope & 4)


def selection(topology, fluid, lengths, walls, velocity=None, *, transfer=False, hx_design=False):
    if transfer and (topology != 'Gyroid' or fluid not in ('air', 'water')):
        raise ValueError('HX trend extrapolation is limited to Gyroid air/water')
    if fluid not in ('air', 'water', 'sco2'):
        if transfer:
            raise ValueError('HX trend extrapolation is limited to Gyroid air/water')
        raise ValueError(f'no approved experiment calibration for fluid {fluid!r}')
    l_flat, t_flat = _array(lengths), _array(walls)
    arguments = [TOPOLOGY_CODES[topology], ('air', 'water', 'sco2').index(fluid), bool(transfer), l_flat, t_flat]
    # Native selection first checks geometry and can ignore a specimen's u.
    try:
        raw = _call('correction_select', *arguments, None, False, hx_design)
    except ValueError as failure:
        if not str(failure).endswith(' HX experiment calibration requires inlet velocity') or velocity is None:
            raise
        u_flat = _array(velocity)
        try:
            raw = _call('correction_select', *arguments, u_flat, True, hx_design)
        except ValueError as invalid:
            if str(invalid) != 'HX velocity outside application window':
                raise
            # The message keeps the original source-window and summary text.
            from tm1.model_configs.model_parameters import load_preparation_df_parameters
            lo, hi = load_preparation_df_parameters()['hx']['application_u_mps'][fluid][topology]
            raise ValueError(f'{fluid} HX experiment calibration requires {lo:.6g}<=u<='
                             f'{hi:.6g} m/s for {topology}; got {summary(velocity)}') from invalid
    return Selection(*raw)


def scales(topology, selected, lengths, walls, velocity=None):
    reject_boolean(lengths)
    reject_boolean(walls)
    if selected.branch:
        reject_boolean(velocity)
        shape = np.broadcast(np.asarray(lengths), np.asarray(walls), np.asarray(velocity, dtype=float)).shape
    else:
        shape = np.broadcast(np.asarray(lengths, dtype=float), np.asarray(walls, dtype=float)).shape
    l_flat, t_flat = (_array(np.broadcast_to(value, shape)) for value in (lengths, walls))
    k, f = np.empty(shape, dtype=np.float64), np.empty(shape, dtype=np.float64)
    _call('correction_scales', TOPOLOGY_CODES[topology], tuple(selected), l_flat, t_flat, k, f)
    return k, f[()] if not selected.branch and shape == () else f


def apply_scale(base, scale, *, prepared=False):
    reject_boolean(base)
    reject_boolean(scale)
    base, scale = np.broadcast_arrays(np.asarray(base, dtype=float), np.asarray(scale, dtype=float))
    shape = base.shape
    b, s = _array(base), _array(scale)
    output = np.empty(shape, dtype=np.float64)
    _call('apply_scale', b, s, bool(prepared), output)
    return output


def summary(value):
    reject_boolean(value)
    value = np.asarray(value, dtype=float)
    array = _array(value)
    minimum, maximum, is_scalar = _call('summarize', array, bool(value.ndim == 0 or value.size == 1))
    return minimum if is_scalar else {'min': minimum, 'max': maximum}


def co2_factors():
    k, f = _call('co2_factors')
    return float(k), float(f)


def _pack_quick_side_selection_args(topology, fluid, cell_mm, wall_mm):
    code = geometry_topology(topology)
    fluid_code = next((i for i, name in enumerate(('air', 'water', 'sco2', 'co2')) if name == fluid), 4)
    return (
        code,
        fluid_code,
        real_scalar(cell_mm, name='L_cell_mm'),
        real_scalar(wall_mm, name='t_wall_mm'),
    )


def _finish_quick_side_selection_call(native_fn, packed_args):
    status, message, result = native_fn(*packed_args)
    _raise_status(status, message)
    supported, geom_transfer, scale_F, campaign, scope, reason = result
    return dict(
        supported=bool(supported),
        geometry_transfer=bool(geom_transfer),
        scale_F=float(scale_F),
        campaign=str(campaign),
        scope=str(scope),
        reason=str(reason),
    )


def quick_side_selection(topology, fluid, cell_mm, wall_mm):
    """Query native Quick Design inertial factor selection from preparation_df_v1.json."""
    # Preserve original argument validation and packing before resolving the native module.
    packed_args = _pack_quick_side_selection_args(topology, fluid, cell_mm, wall_mm)
    return _finish_quick_side_selection_call(_module().df_quick_side_selection, packed_args)


def quick_side_selection_caller():
    """Verify the preparation extension once and return a bound Quick Design selector for one pool."""
    native_fn = _module().df_quick_side_selection

    def _bound_quick_side_selection(topology, fluid, cell_mm, wall_mm):
        packed_args = _pack_quick_side_selection_args(topology, fluid, cell_mm, wall_mm)
        return _finish_quick_side_selection_call(native_fn, packed_args)

    return _bound_quick_side_selection


def _column_major(value):
    # Keep the original reduction order before packing the values in C order.
    first, second = map(abs, value.strides)
    return 0 < first < second


def project_rows(lengths, walls, target_count, direction, widths=None, source_grid=None):
    reject_boolean(lengths)
    reject_boolean(walls)
    l0, t0 = np.asarray(lengths), np.asarray(walls)
    if l0.ndim != 2 or l0.shape != t0.shape:
        raise ValueError('projection requires matching two-dimensional L/t fields')
    l_flat, t_flat = _array(l0), _array(t0)
    dx0, dy0 = (None, None) if source_grid is None else tuple(np.asarray(reject_boolean(w)) for w in source_grid)
    dx, dy = (_array([]) if w is None else _array(w) for w in (dx0, dy0))
    target = _array([]) if widths is None else _array(widths)
    n_target = count(target_count, name='target_count')
    lr, tr = np.empty(n_target, dtype=np.float64), np.empty(n_target, dtype=np.float64)
    indices = np.empty(n_target, dtype=np.int64)
    _call('project_rows', *l0.shape, l_flat, t_flat,
          _column_major(l0), _column_major(t0), count(direction, name='direction'), n_target,
          dx, dy, target, lr, tr, indices)
    return lr, tr, indices


def row_means(permeability, inertial):
    reject_boolean(permeability)
    reject_boolean(inertial)
    permeability, inertial = np.asarray(permeability, dtype=float), np.asarray(inertial, dtype=float)
    if permeability.ndim != 2 or permeability.shape != inertial.shape:
        raise ValueError('DF row means require matching two-dimensional fields')
    k_flat, f_flat = _array(permeability), _array(inertial)
    kr, fr = np.empty(permeability.shape[1], dtype=np.float64), np.empty(permeability.shape[1], dtype=np.float64)
    _call('row_means', *permeability.shape, k_flat, f_flat,
          _column_major(permeability), _column_major(inertial), kr, fr)
    return kr, fr


_UNPATCHED_PRESSURE = pressure
_UNPATCHED_QUICK_SIDE_SELECTION = quick_side_selection
