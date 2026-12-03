"""Ordered floating-point diagnostics stay separate from atomic numeric outputs."""
import warnings

import numpy as np
import pytest

from tests.python import float64_oracle as oracle
from tests.python import nu_reference, property_reference
from tm1.cpp_interface import _native_properties as native


def observation(function, mode, *, is_reference=False):
    with warnings.catch_warnings(record=True) as caught, np.errstate(all=mode):
        warnings.simplefilter('always')
        warnings.simplefilter('ignore', UserWarning)
        try:
            value = function()
        except Exception as error:
            if is_reference:
                args = tuple(oracle.warning_text(item) if isinstance(item, str) else item for item in error.args)
                result = ('error', type(error), args, oracle.warning_text(str(error)))
            else:
                result = ('error', type(error), error.args, str(error))
        else:
            result = ('value', type(value), value)
    notes = [(item.category, str(item.message)) for item in caught]
    if is_reference:
        notes = [(category, oracle.warning_text(text)) for category, text in notes]
    return result, notes


@pytest.mark.parametrize('mode', ['warn', 'raise', 'ignore'])
def test_float64_nu_zero_division_follows_errstate_policy(mode):
    expected = observation(lambda: oracle.call(
        lambda *values: nu_reference.nu_sco2_topo('Gyroid', *values),
        np.float16(1.), 1e200, 0., 1.), mode, is_reference=True)
    actual = observation(lambda: native.nusselt(
        3, 1, np.float16(1.), 1e200, 0., 1.), mode)
    assert actual == expected


@pytest.mark.parametrize('mode', ['warn', 'raise', 'ignore'])
def test_float64_power_overflow_follows_errstate_policy(mode):
    expected = observation(lambda: oracle.call(property_reference.air_cp, 1e200), mode, is_reference=True)
    actual = observation(lambda: native.empirical(3, 1e200), mode)
    assert actual == expected


def test_invalid_topology_leaves_result_unchanged():
    _, buffers = native._inputs((1., 1., 1., 1.))
    output = np.full(1, 101., dtype=np.float64)
    status, message, _, value = native._module().nu(3, 99, *buffers, 1., output)
    assert status == 1
    assert message and value is None
    np.testing.assert_array_equal(output, 101.)
