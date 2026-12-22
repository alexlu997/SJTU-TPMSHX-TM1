import numpy as np

from tm1.cpp_interface import _native_geometry as _geometry
from tm1.data_types.numeric_inputs import reject_boolean

from ._native_values import count as _index, grid_count as _count, real_scalar

_WINDOWS = tuple(tuple(f'{end}_{name}' for name in ('ctr', 'w', 'z_ctr', 'z_w')) for end in ('in', 'out'))

def _scalar(value):
    return real_scalar(value, allow_nonfinite=True)

def _scalars(values):
    return [_scalar(value) for value in values]

def _widths(values):
    if not isinstance(values, np.ndarray):
        reject_boolean(values)
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError('grid widths must be one-dimensional')
    if array.dtype.kind not in 'fiu':
        raise TypeError(f'grid widths must contain real numbers, got {array.dtype}')
    return np.ascontiguousarray(array, dtype=np.float64)

def _port(config):
    if config is None:
        return 0, False, ((None,) * 4,) * 2
    windows = tuple(tuple(None if config.get(key) is None else real_scalar(config.get(key), name=key,
                                                                             allow_nonfinite=True)
                          for key in row) for row in _WINDOWS)
    return _index(config.get('dir', 0), name='dir'), True, windows

_GRID_DISPATCH = {
    'adaptive': lambda m: m.grid_adaptive,
    'aligned': lambda m: m.grid_aligned,
    'aligned_filter': lambda m: m.grid_aligned_filter,
    'breaks_2d': lambda m: m.grid_breaks_2d,
    'continuous_centres': lambda m: m.grid_continuous_centres,
    'fixed_port': lambda m: m.grid_fixed_port,
    'fractions': lambda m: m.grid_fractions,
    'overlap': lambda m: m.grid_overlap,
    'partial': lambda m: m.grid_partial,
    'port_edges': lambda m: m.grid_port_edges,
    'port_wall_axis': lambda m: m.grid_port_wall_axis,
    'rectangles': lambda m: m.grid_rectangles,
    'sigmoid_centres': lambda m: m.grid_sigmoid_centres,
    'suggest': lambda m: m.grid_suggest,
    'wall': lambda m: m.grid_wall,
    'wall_spec': lambda m: m.grid_wall_spec,
}

def _call(name, *arguments):
    resolver = _GRID_DISPATCH.get(name)
    if resolver is None:
        raise ValueError(f'unknown native grid entry: {name!r}')
    return _geometry._call('grid_' + name, resolver(_geometry._module()), *arguments)

def adaptive(length, height, diameter, alpha):
    result = _call('adaptive', _scalars((length, height)), _scalar(diameter), _scalar(alpha))
    return tuple(int(value) for value in result)

def aligned_bounds(length, breakpoints):
    points = _scalars(breakpoints)
    length = _scalar(length)
    keep = _call('aligned_filter', length, points)
    return sorted(set([0.] + [value for value, selected in zip(points, keep) if selected] + [length]))

def aligned(count, bounds):
    count = _count(count)
    result = np.empty(count, dtype=np.float64)
    _call('aligned', count, _scalars(bounds), result)
    return result

def wall(length, bulk, layers, first, growth):
    bulk, layers = _count(bulk), _count(layers)
    result = np.empty(bulk + 2 * layers, dtype=np.float64)
    _call('wall', _scalar(length), bulk, layers, _scalar(first), _scalar(growth), result)
    return result

def port_edges(lengths, ports, axis):
    return _call('port_edges', _scalars(lengths), [_port(port) for port in ports], _count(axis))

def breaks_2d(lengths, ports, axis):
    return _call('breaks_2d', _scalars(lengths), [_port(port) for port in ports], _count(axis))

def wall_spec(dimensions, knots):
    return _call('wall_spec', _count(dimensions), _count(knots))

def fixed_port_grid(lengths, counts, ports, x_cells, max_cells):
    widths = _call('fixed_port', _scalars(lengths), tuple(map(_count, counts)), [_port(p) for p in ports],
                   tuple(map(_count, x_cells)), _count(max_cells))
    return tuple(np.asarray(axis, dtype=np.float64) for axis in widths)

def port_wall_axis(dimensions, axis, count, bounds, bulk_bounds):
    count = _count(count)
    result = np.empty(count, dtype=np.float64)
    _call('port_wall_axis', _count(dimensions), _count(axis), count, _scalars(bounds), _scalars(bulk_bounds),
          result)
    return result

def suggest(lengths, diameter, budget, minimum):
    floor = [_count(value) for value in minimum]
    return tuple(_call('suggest', _scalars(lengths), _scalar(diameter), _count(budget), floor))

def rectangles(port, cross2_length):
    values = tuple(_call('rectangles', _port(port), _scalar(cross2_length)))
    return {'inlet_rect': values[:4], 'outlet_rect': values[4:]}

def overlap(widths, lower, upper, *, staggered=False):
    values = _widths(widths)
    if not values.size:
        raise IndexError('index -1 is out of bounds for axis 0 with size 0')
    result = np.empty(values.size + bool(staggered), dtype=np.float64)
    _call('overlap', values, _scalar(lower), _scalar(upper), bool(staggered), result)
    return result

def fractions(widths, lower, upper, *, uniform=False):
    values = _widths(widths)
    if not values.size:
        raise IndexError('index -1 is out of bounds for axis 0 with size 0')
    raw, profile = np.empty_like(values), np.empty_like(values)
    _call('fractions', values, _scalar(lower), _scalar(upper), bool(uniform), raw, profile)
    return raw, profile

def partial_masks(port, cross1, cross2, n_cross2):
    config = _port(port)
    first = _widths(cross1)
    second = None if cross2 is None else _widths(cross2)
    shape = (len(first), _count(n_cross2))
    inlet, outlet = np.empty(shape, dtype=np.float64), np.empty(shape, dtype=np.float64)
    _call('partial', config, first, second, shape[1], inlet, outlet)
    return inlet, outlet

def continuous_centres(count, length, widths=None):
    span = _scalar(length)
    count = _count(count)
    values = None if widths is None else _widths(widths)
    result = np.empty(count, dtype=np.float64)
    _call('continuous_centres', count, span, values, result)
    return result

def sigmoid_centres(count, length, widths=None):
    count = _count(count)
    values = None if widths is None else _widths(widths)
    result = np.empty(count if values is None else values.size, dtype=np.float64)
    _call('sigmoid_centres', count, _scalar(length), values, result)
    return result
