from functools import lru_cache

import numpy as np

from . import extensions
from ._native_values import geometry_topology, real_scalar
from tm1.data_types.numeric_inputs import reject_boolean

_SIZE_MAX = np.iinfo(np.uintp).max
_GEOMETRY_KEYS = ('epsilon', 'epsilon_A', 'epsilon_B', 'A_0', 'D_h', 'K_ss')
_MINIMUM_KEYS = ('L_mm', 't_mm', 'epsilon')

def _module():
    return extensions.load('geometry').module

def _invoke(operation, function, arguments):
    status, message, value = function(*arguments)
    if status:
        from ._native_diagnostics import native_error
        raise native_error('geometry', operation, status, message or f'native geometry failed with code {status}')
    return value

def _call(name, fn, *arguments):
    return _invoke(f'tpmshx_geometry_{name}_v1', fn, arguments)

def _resolution(value):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or value < 1 or value > _SIZE_MAX):
        raise ValueError('geometry resolution N must be a positive integer within size_t')
    return int(value)

@lru_cache(maxsize=2)
def _cached_index(topology, resolution):
    return _call('index_create', _module().index_create, topology, resolution)

def _index(topology, resolution):
    code, n = geometry_topology(topology), _resolution(resolution)
    return _cached_index(code, n), code

def _array(values):
    if not isinstance(values, np.ndarray):
        reject_boolean(values)
    source = np.asarray(values)
    if source.dtype.kind not in 'fiu':
        raise TypeError(f'geometry arrays must contain real numbers, got {source.dtype}')
    return np.require(source, dtype=np.float64, requirements=['C', 'A', 'E'])

def _scalar(value):
    return real_scalar(value, allow_nonfinite=True)

def _pair(cells, walls):
    cell, wall = _array(cells), _array(walls)
    if cell.shape != wall.shape:
        raise ValueError('L/t fields must have the same array shape')
    return cell, wall

def _override(value):
    return None if value is None else _scalar(value)

def _rows(shape, columns):
    return np.empty((*shape, columns), dtype=np.float64, order='C')

def _fields(rows, keys):
    return {key: np.array(rows[..., column], dtype=np.float64, order='C', copy=True)
            for column, key in enumerate(keys)}

def _bounds(values):
    result = _array(values)
    if result.shape != (2,):
        raise ValueError('geometry bounds require two values')
    return tuple(result.tolist())

def _phi3(values):
    phi = _array(values)
    if phi.ndim != 3:
        raise ValueError('raw geometry phi must have three dimensions')
    return phi

def _raw_levels(C, delta):
    C, delta = _scalar(C), _scalar(delta)
    return delta - C, delta + C

@lru_cache(maxsize=4)
def _cached_phi(module, topology, resolution):
    result = np.empty((resolution, resolution, resolution), dtype=np.float64, order='C')
    _invoke('tpmshx_geometry_phi_grid_v1', module.phi_grid, (topology, resolution, result))
    result.flags.writeable = False
    return result

def phi_grid(topology, N=128):
    code, n = geometry_topology(topology), _resolution(N)
    return _cached_phi(_module(), code, n)

def signed_wall_grid(topology, cell_mm, box_mm, sample_counts, t_mm, delta):
    code, box = geometry_topology(topology), _array(box_mm)
    shape = tuple(_resolution(n) for n in sample_counts)
    if box.shape != (3,) or len(shape) != 3 or min(shape) < 2:
        raise ValueError('the box needs three lengths and at least two samples per axis')
    walls, offsets = _array(t_mm), _array(delta)
    for name, field in (('t_mm', walls), ('delta', offsets)):
        if field.ndim and field.shape != shape:
            raise ValueError(f'{name} must be scalar or have sample shape {shape}')
    phi, lower, upper = (np.empty(shape, dtype=np.float64) for _ in range(3))
    _call('signed_wall_grid', _module().signed_wall_grid, code, _scalar(cell_mm), tuple(box.tolist()), shape,
          walls, offsets, phi, lower, upper)
    return {'phi': phi, 'lower': lower, 'upper': upper}


_PHASE_CODES = {'A': 0, 'B': 1, 'S': 2}


def lattice_surface(topology, cell_mm, box_mm, sample_counts, t_mm, delta, phase, *,
                    max_sample_points=4_000_000, max_vertices=2_500_000, max_triangles=4_000_000):
    code, box = geometry_topology(topology), _array(box_mm)
    shape = tuple(_resolution(n) for n in sample_counts)
    if box.shape != (3,) or len(shape) != 3 or min(shape) < 2:
        raise ValueError('the box needs three lengths and at least two samples per axis')
    if phase not in _PHASE_CODES:
        raise ValueError("phase must be 'A', 'B', or 'S'")
    walls, offsets = _array(t_mm), _array(delta)
    for name, field in (('t_mm', walls), ('delta', offsets)):
        if field.ndim and field.shape != shape:
            raise ValueError(f'{name} must be scalar or have sample shape {shape}')
    positions, normals, indices = _call(
        'lattice_surface', _module().lattice_surface,
        code, _scalar(cell_mm), tuple(box.tolist()), shape, walls, offsets,
        _PHASE_CODES[phase], _resolution(max_sample_points),
        _resolution(max_vertices), _resolution(max_triangles),
    )
    return {
        'positions': np.ascontiguousarray(positions, dtype=np.float32),
        'normals': np.ascontiguousarray(normals, dtype=np.float32),
        'indices': np.ascontiguousarray(indices, dtype=np.uint32),
    }

def threshold(topology, wall_over_cell):
    code, values = geometry_topology(topology), _array(wall_over_cell)
    result = np.empty(values.shape, dtype=np.float64, order='C')
    _call('threshold_batch', _module().threshold_batch, code, values, result)
    return result

def hydraulic_radius(diameter):
    values = _array(diameter)
    result = np.empty(values.shape, dtype=np.float64, order='C')
    _call('hydraulic_radius_batch', _module().hydraulic_radius_batch, values, result)
    return result

def standard_fields(topology, cells_mm, walls_mm, conductivity, *, chi_s=None, N=128):
    cells, walls = _pair(cells_mm, walls_mm)
    code = geometry_topology(topology)
    _invoke('tpmshx_geometry_standard_batch_v1', _module().validate_standard_dimensions, (cells, walls))
    index = _cached_index(code, _resolution(N))
    result = _rows(cells.shape, 6)
    _call('standard_batch', _module().standard_batch, index, code, cells, walls, _scalar(conductivity),
          _override(chi_s), result)
    return _fields(result, _GEOMETRY_KEYS)

def chi_fields(topology, epsilon, *, chi_s=None):
    code, values = geometry_topology(topology), _array(epsilon)
    result = np.empty(values.shape, dtype=np.float64, order='C')
    _call('chi_batch', _module().chi_batch, code, values, _override(chi_s), result)
    return result

def material_fields(topology, epsilon, conductivity, *, chi_s=None):
    code, values = geometry_topology(topology), _array(epsilon)
    result = _rows(values.shape, 2)
    _call('material_batch', _module().material_batch, code, values, _scalar(conductivity), _override(chi_s), result)
    return _fields(result, ('chi_s', 'K_ss'))

def lut_fields(topology, epsilon, area, conductivity, *, chi_s=None):
    code = geometry_topology(topology)
    values, areas = _pair(epsilon, area)
    result = _rows(values.shape, 7)
    _call('lut_batch', _module().lut_batch, code, values, areas, _scalar(conductivity), _override(chi_s), result)
    return _fields(result, (*_GEOMETRY_KEYS, 'r_h'))

def standard_minimum(topology, cell_bounds_mm, wall_bounds_mm):
    cells, walls = _bounds(cell_bounds_mm), _bounds(wall_bounds_mm)
    index, code = _index(topology, 128)
    result = np.empty(3, dtype=np.float64)
    _call('standard_minimum', _module().standard_minimum, index, code, cells, walls, result)
    return dict(zip(_MINIMUM_KEYS, result))

def co2_fields(topology, cells_mm, walls_mm, conductivity, *, chi_s=None):
    code = geometry_topology(topology)
    cells, walls = _pair(cells_mm, walls_mm)
    result = _rows(cells.shape, 6)
    _call('co2_batch', _module().co2_batch, code, cells, walls, _scalar(conductivity), _override(chi_s), result)
    return _fields(result, _GEOMETRY_KEYS)

def co2_minimum(topology, cell_bounds_mm, wall_bounds_mm, *, chi_s=None):
    code = geometry_topology(topology)
    cells, walls = _bounds(cell_bounds_mm), _bounds(wall_bounds_mm)
    result = np.empty(3, dtype=np.float64)
    _call('co2_minimum', _module().co2_minimum, code, cells, walls, _override(chi_s), result)
    return dict(zip(_MINIMUM_KEYS, result))

def eps_sides(phi, C, delta=0.):
    values = _array(phi)
    result = np.empty(3, dtype=np.float64)
    _call('eps_sides', _module().eps_sides, values, *_raw_levels(C, delta), result)
    return result

def _sides(name, fn, phi, C, delta, length_m, N, area_correction, mc):
    values = _phi3(phi)
    levels = _raw_levels(C, delta)
    result = np.empty(2, dtype=np.float64)
    _call(name, fn, values, *levels, _scalar(length_m), _scalar(N), _scalar(area_correction),
          int(mc) & 0xFFFFFFFF, result)
    return result

def area_sides(phi, C, delta, length_m, N, area_correction, *, mc=False):
    return _sides('area_sides', _module().area_sides, phi, C, delta, length_m, N, area_correction, mc)

def dh_sides(phi, C, delta, length_m, N, area_correction, *, mc=False):
    return _sides('dh_sides', _module().dh_sides, phi, C, delta, length_m, N, area_correction, mc)

def dh_from_sides(epsilon_a, epsilon_b, area_a, area_b):
    result = np.empty(2, dtype=np.float64)
    _call('dh_from_sides', _module().dh_from_sides, _scalar(epsilon_a), _scalar(epsilon_b),
          _scalar(area_a), _scalar(area_b), result)
    return result

def wall_thickness(phi, C, delta, length_m, N, area_correction):
    values = _phi3(phi)
    return np.float64(_call('wall_thickness', _module().wall_thickness, values, *_raw_levels(C, delta),
                            _scalar(length_m), _scalar(N), _scalar(area_correction)))

def wall_from_sides(epsilon_total, area_a, area_b):
    return np.float64(_call('wall_from_sides', _module().wall_from_sides,
                            _scalar(epsilon_total), _scalar(area_a), _scalar(area_b)))
