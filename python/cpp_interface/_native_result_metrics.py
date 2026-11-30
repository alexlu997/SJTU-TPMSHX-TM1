"""Read metric results from the native result module."""
import numpy as np

from . import _native_result as native


def _array_call(name, *values, shape=None):
    inputs = tuple(native.array(value) for value in values)
    if shape is None:
        try:
            shape = np.broadcast_shapes(*(value.shape for value in inputs))
        except ValueError:
            # The native operation reports the first shape error.
            shape = ()
    output = np.empty(shape, dtype=np.float64)
    native.call(name, *inputs, output)
    return output[()] if not shape else output


def pressure_ratio(first, second):
    return _array_call('pressure_ratio', first, second)


def pressure_face(first, second, ratio):
    return _array_call('pressure_face', first, second, ratio)


def capture_area(dx, dy):
    return native.call('capture_area', native.array(dx), native.array(dy))


def capture_area_weights(dx, dy):
    x, y = native.array(dx), native.array(dy)
    return _array_call('capture_area_weights', x, y, shape=(x.size, y.size))
