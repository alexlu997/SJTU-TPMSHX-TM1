"""Read selected zone statistics from the native result module."""
import numpy as np

from . import _native_result as core


def zone_mean(value, weights=None):
    return core.call('zone_mean', core.array(value), None if weights is None else core.array(weights))


def zone_std(value, weights=None):
    return core.call('zone_std', core.array(value), None if weights is None else core.array(weights))


def zone_minimum(value):
    return core.call('zone_minimum', core.array(value))


def zone_maximum(value):
    return core.call('zone_maximum', core.array(value))


def zone_spread(value):
    return core.call('zone_spread', core.array(value))


def zone_power_two(value):
    field = core.array(value)
    output = np.empty(field.shape, dtype=np.float64)
    core.call('zone_power_two', field, output)
    return output


def zone_speed_from_squared(u, v):
    first, second = core.array(u), core.array(v)
    output = np.empty(first.shape, dtype=np.float64)
    core.call('zone_speed_from_squared', first, second, output)
    return output


def zone_cv(deviation, mean):
    return core.call('zone_cv', core.scalar(deviation), core.scalar(mean))
