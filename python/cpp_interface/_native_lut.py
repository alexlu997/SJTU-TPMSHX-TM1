"""Keep RGI table ownership and call the native linear LUT evaluator."""
import sys

import numpy as np

from tm1.data_types.numeric_inputs import reject_boolean
from . import extensions
from ._native_diagnostics import native_error
from ._native_properties import cache_controls
from ._native_values import count, geometry_topology


_SIZE_T_MAX = sys.maxsize * 2 + 1


def selected_image():
    return extensions.load('preparation')


def _double_array(value):
    reject_boolean(value)
    return np.require(value, dtype=np.float64, requirements=['C', 'A']).ravel()


def _check_status(operation, status, message):
    if status:
        raise native_error('preparation', operation, status, message)


class Table:
    """Pin one immutable value from the preparation extension."""
    def __init__(self, binding, native):
        self.binding = binding
        self._native = native

    @property
    def topology(self):
        return self._native.topology

    @property
    def resolution(self):
        return self._native.resolution

    @property
    def fast_flags(self):
        return tuple(self._native.fast_flags)

    def close(self):
        self._native.close()

    def arrays(self):
        shape = self._native.shape
        porosity = np.empty(shape, dtype=np.float64)
        area = np.empty(shape, dtype=np.float64)
        self._native.fill_arrays(porosity, area)
        return porosity, area

    def axis(self, index, descending):
        size = self._native.shape[index]
        values = np.empty(size, dtype=np.float64)
        self._native.fill_axis(index, bool(descending), values)
        return values

    def file_arrays(self, descending):
        """Restore the original order, precision and dtype of each imported grid."""
        shape = self._native.shape
        porosity, area = None, None
        tables = []
        for index in range(2):
            dtype_name, raw = self._native.file_field(index)
            if dtype_name:
                dtype = np.dtype(dtype_name)
                table = np.frombuffer(raw, dtype=dtype).copy().reshape(shape)
            else:
                if porosity is None:
                    porosity, area = self.arrays()
                table = porosity if index == 0 else area
                if descending:
                    table = np.flip(table, axis=descending)
            tables.append(table)
        return tuple(tables)

    def query(self, x, y):
        x_arr, y_arr = _double_array(x), _double_array(y)
        if x_arr.size != y_arr.size:
            raise ValueError('LUT query inputs must have the same number of values')
        epsilon = np.empty(x_arr.size, dtype=np.float64)
        area = np.empty(x_arr.size, dtype=np.float64)
        status, message, _ = self._native.sample(x_arr, y_arr, epsilon, area)
        _check_status('tpmshx_preparation_sigmoid_sample_v1', status, message)
        return epsilon, area


@cache_controls(4)
def table_value(topology, resolution, axes, *, find_only=False, tables=None, private=False, image=None):
    if image is None:
        loaded = selected_image()
    else:
        loaded = image.loaded if hasattr(image, 'loaded') else image
    cell_mm, wall_mm = (_double_array(axis) for axis in axes)
    porosity, area = None, None
    porosity_fast, area_fast = 1, 1
    file_fields = None
    operation = 0 if find_only else 1
    if tables is not None:
        epsilon, area_in = tables
        porosity, area = (_double_array(values) for values in tables)
        _, descending = _normalized_axes(axes)
        porosity_fast, area_fast = (_fast(_normalized_values(v, descending)) for v in (epsilon, area_in))
        fields = []
        for values in tables:
            reject_boolean(values)
            packed = np.ascontiguousarray(values)
            if packed.dtype != np.dtype(np.float64):
                fields.append((packed.dtype.str, packed.tobytes()))
            else:
                fields.append(('', b''))
        file_fields = tuple(fields)
        operation = 3 if private else 2
    resolution = count(resolution, name='N')
    if resolution <= 0 or resolution > _SIZE_T_MAX:
        raise ValueError('geometry resolution N must be a positive integer within size_t')
    status, message, native = loaded.module.sigmoid_table(
        operation, geometry_topology(topology), resolution,
        cell_mm, wall_mm, porosity, area, porosity_fast, area_fast, file_fields)
    _check_status('tpmshx_preparation_sigmoid_table_v1', status, message)
    return Table(loaded, native) if native is not None else None


def _normalized_axes(points):
    grid, descending = [], []
    for index, values in enumerate(points):
        reject_boolean(values)
        axis = np.asarray(values, dtype=float)
        if not np.all(axis[1:] > axis[:-1]):
            if np.all(axis[1:] < axis[:-1]):
                descending.append(index)
                axis = np.flip(axis)
            else:
                raise ValueError(f'The points in dimension {index} must be strictly ascending or descending')
        grid.append(np.ascontiguousarray(axis))
    return tuple(grid), tuple(descending)


def _normalized_values(original, descending):
    reject_boolean(original)
    values = np.asarray(original)
    if not np.issubdtype(values.dtype, np.inexact):
        values = values.astype(float)
    if descending:
        values = np.flip(original, axis=descending)
    return values


def _fast(values):
    return int(values.ndim == 2 and values.flags.writeable
               and values.dtype == np.dtype(np.float64) and values.dtype.byteorder == '=')


class LUT:
    """Retain original normalized array references and the creating extension."""
    def __init__(self, binding, x, y, epsilon, area):
        self.axes, descending = _normalized_axes((x, y))
        self.epsilon = _normalized_values(epsilon, descending)
        self.area = _normalized_values(area, descending)
        shape = tuple(axis.size for axis in self.axes)
        if self.epsilon.shape != shape or self.area.shape != shape:
            raise ValueError('LUT table shape must match both axes')
        if not all(np.isfinite(axis).all() for axis in self.axes):
            raise ValueError('normalized LUT axes must increase strictly')
        self.binding = binding

    def preparation_arrays(self):
        shape = tuple(axis.size for axis in self.axes)
        if self.epsilon.shape != shape or self.area.shape != shape:
            raise ValueError('LUT table shape no longer matches its captured axes')
        return (*self.axes, self.epsilon, self.area), (_fast(self.epsilon), _fast(self.area))

    def query(self, x, y):
        arrays, flags = self.preparation_arrays()
        packed = [_double_array(a) for a in arrays]
        x_arr, y_arr = _double_array(x), _double_array(y)
        if x_arr.size != y_arr.size:
            raise ValueError('LUT query inputs must have the same number of values')
        epsilon = np.empty(x_arr.size, dtype=np.float64)
        area = np.empty(x_arr.size, dtype=np.float64)
        loaded = self.binding.loaded if hasattr(self.binding, 'loaded') else self.binding
        status, message, _ = loaded.module.sigmoid_sample(*packed, *flags, x_arr, y_arr, epsilon, area)
        _check_status('tpmshx_preparation_sigmoid_sample_v1', status, message)
        return epsilon, area
