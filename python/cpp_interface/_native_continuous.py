"""Call the continuous-field entries of the native geometry module."""
import numpy as np

from . import _native_geometry
from ._native_values import count
from tm1.data_types.numeric_inputs import reject_boolean


def _call(name, *arguments):
    version = 2 if name.startswith('sigmoid_') else 1
    return _native_geometry._invoke(f'tpmshx_field_{name}_v{version}', getattr(_native_geometry._module(), name),
                                    arguments)


def _array(values):
    return np.require(reject_boolean(values), dtype=np.float64, requirements=['C', 'A', 'E'])


def _axes(values):
    arrays = [_array(axis) for axis in values]
    if any(axis.ndim != 1 for axis in arrays):
        raise ValueError('native field axes must be one-dimensional')
    return arrays


def _bounds(bounds):
    # The module double parameters keep the real-number conversion of the earlier C double boundary.
    return reject_boolean(bounds[0]), reject_boolean(bounds[1])


class XYFit:
    """Keep one captured fit until release."""
    def __init__(self, x, y, values, degree_x, degree_y):
        x, y, values = _array(x), _array(y), _array(values)
        self.fit = _call('xy_create', x, y, values, count(degree_x, name='degree_x'),
                         count(degree_y, name='degree_y'))

    def sample(self, values, coordinates, bounds):
        arrays = _axes(coordinates)
        if len(arrays) != 2:
            raise ValueError('XY fit requires two sampling axes')
        x, y = arrays
        values = _array(values)
        result = np.empty((x.size, y.size), dtype=np.float64, order='C')
        _call('xy_sample', self.fit, values, x, y, *_bounds(bounds), result)
        return result


def tensor_sample(nodes, values, order, coordinates, bounds):
    axes, samples = _axes(nodes), _axes(coordinates)
    if len(axes) not in (2, 3) or len(samples) != len(axes):
        raise ValueError('tensor sampling axes must match its two or three control axes')
    values = _array(values)
    result = np.empty(tuple(points.size for points in samples), dtype=np.float64, order='C')
    _call('tensor_sample', axes, values, count(order, name='order'), samples, *_bounds(bounds), result)
    return result
