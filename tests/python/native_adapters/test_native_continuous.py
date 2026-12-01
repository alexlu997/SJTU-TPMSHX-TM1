"""Check field owners and independent SciPy behavior.

The existing continuous-field suites remain the main numerical acceptance.
The reference expressions below come from the pre-port evaluate_axes body.
They do not import a production field evaluator to calculate expected values.
"""

import os

import numpy as np
import pytest
from scipy.interpolate import RectBivariateSpline, make_interp_spline

from tm1.cpp_interface import _native_continuous as native
from tm1.cpp_interface import _native_geometry


@pytest.fixture
def fields():
    try:
        _native_geometry._module()
    except (FileNotFoundError, RuntimeError) as error:
        if os.environ.get('TPMSHX_REQUIRE_NATIVE_DEPS_TESTS') == '1':
            pytest.fail(str(error))
        pytest.skip(str(error))
    return native


def _data():
    x = np.array([0., .017, .043, .091, .182])
    y = np.array([0., .009, .021, .042])
    values = 5. + np.sin(x[:, None] * 13.) + .3 * np.cos(y[None, :] * 83.)
    return x, y, np.ascontiguousarray(values)


def _old_xy(x, y, values, coordinates, degree_x, degree_y, bounds):
    fit = RectBivariateSpline(x, y, values, kx=degree_x, ky=degree_y)
    sampled = fit(*coordinates, grid=True)
    np.clip(sampled, *bounds, out=sampled)
    return np.ascontiguousarray(sampled)


def _assert_field(actual, expected):
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    np.testing.assert_array_equal(np.isposinf(actual), np.isposinf(expected))
    np.testing.assert_array_equal(np.isneginf(actual), np.isneginf(expected))
    finite = np.isfinite(expected)
    np.testing.assert_allclose(actual[finite], expected[finite], rtol=0., atol=1e-13)
    assert actual.shape == expected.shape and actual.dtype == np.float64
    assert actual.flags.c_contiguous and actual.flags.writeable


@pytest.mark.parametrize('degree_x,degree_y', ((1, 3), (2, 2), (3, 1), (3, 3)))
def test_xy_keeps_the_captured_fit_and_current_constant_branch(fields, degree_x, degree_y):
    x, y, values = _data()
    current = values.copy()
    coordinates = (np.linspace(0., .182, 7), np.linspace(0., .042, 5))
    expected = _old_xy(x, y, values, coordinates, degree_x, degree_y, (.1, 20.))
    fit = fields.XYFit(x, y, values, degree_x, degree_y)
    x.fill(np.nan)
    y.fill(np.nan)
    values.fill(np.nan)
    actual = fit.sample(current, coordinates, (.1, 20.))
    _assert_field(actual, expected)
    repeated = fit.sample(current, coordinates, (.1, 20.))
    np.testing.assert_array_equal(actual, repeated)
    assert not np.shares_memory(actual, repeated) and not np.shares_memory(actual, current)
    np.testing.assert_array_equal(fit.sample(np.full(current.shape, 6.), coordinates, (1., 5.)),
                                  np.full(actual.shape, 5.))


@pytest.mark.parametrize('degree', (1, 2, 3))
@pytest.mark.parametrize('scale', (1e300, 1e308))
def test_xy_finite_extreme_controls_keep_old_derived_nonfinite_behavior(fields, degree, scale):
    x, y, _ = _data()
    values = scale * np.linspace(.25, 1., x.size * y.size).reshape(x.size, y.size)
    assert np.isfinite(values).all()
    coordinates = (np.linspace(0., x[-1], 13), np.linspace(0., y[-1], 11))
    expected = _old_xy(x, y, values, coordinates, degree, degree, (.1, 20.))
    fit = fields.XYFit(x, y, values, degree, degree)
    _assert_field(fit.sample(values, coordinates, (.1, 20.)), expected)


@pytest.mark.parametrize('degree', (1, 2, 3))
def test_xy_accepts_finite_extreme_axes_when_old_fit_propagates_overflow(fields, degree):
    # The saved old reference has an infinite internal degree-2 midpoint knot.
    x = np.array([0., 4e307, 8e307, 1.2e308, 1.6e308])
    values = np.arange(25., dtype=np.float64).reshape(5, 5) / 10. + 4.
    coordinates = (np.array([0., 8e307, 1.6e308]),) * 2
    expected = _old_xy(x, x, values, coordinates, degree, degree, (.1, 20.))
    fit = fields.XYFit(x, x, values, degree, degree)
    _assert_field(fit.sample(values, coordinates, (.1, 20.)), expected)
    if degree == 2:
        assert np.isnan(expected).any()


def test_tensor_retains_the_real_scipy_derived_finite_check(fields):
    x = np.array([0., 4e307, 8e307, 1.2e308, 1.6e308])
    nodes = (x, np.array([0., .042]), np.array([.015]))
    values = np.arange(10., dtype=np.float64).reshape(5, 2, 1) + 4.
    coordinates = (np.array([0., 8e307, 1.6e308]), np.array([0., .042]), np.array([0., .03]))
    with pytest.raises(ValueError):
        make_interp_spline(x, values, k=2, axis=0)(coordinates[0])
    with pytest.raises(ValueError):
        fields.tensor_sample(nodes, values, 2, coordinates, (.1, 20.))
