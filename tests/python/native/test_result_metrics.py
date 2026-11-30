"""Compare named native float64 metrics with the independent original expressions."""
import math
import warnings

import numpy as np
import pytest

from tests.python.native.result_reference import shared_math as original
from tests.python.native.result_reference import metrics as original_metrics
from tm1.postprocess import api
from tm1.postprocess import result_math
from tm1.cpp_interface import _native_result_metrics as native
from tm1.data_types.field_result import FieldResult
from tm1.data_types.metric_spec import MetricSpec


def observe(function, *args, **kwargs):
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter('always')
        try:
            output = ('value', function(*args, **kwargs))
        except Exception as error:
            output = ('error', type(error), error.args)
    return output, [(item.category, str(item.message)) for item in notices]


def assert_value(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for value, old in zip(actual, expected):
            assert_value(value, old)
    elif isinstance(expected, dict):
        assert list(actual) == list(expected)
        for key in expected:
            assert_value(actual[key], expected[key])
    elif isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        np.testing.assert_array_equal(actual, expected)
        if expected.dtype.kind == 'f':
            np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))
    elif isinstance(expected, (float, np.floating)):
        assert (math.isnan(actual) and math.isnan(expected)) or actual == expected
        if expected == 0:
            assert np.signbit(actual) == np.signbit(expected)
    else:
        assert actual == expected


def _normalize_notices(notices):
    return [(category, message.replace('encountered in scalar ', 'encountered in '))
            for category, message in notices]


def assert_observation(actual, expected):
    assert _normalize_notices(actual[1]) == _normalize_notices(expected[1])
    assert actual[0][0] == expected[0][0]
    if expected[0][0] == 'error':
        assert actual[0][1:] == expected[0][1:]
    else:
        assert_value(actual[0][1], expected[0][1])


@pytest.mark.parametrize('layout', ['C', 'F', 'reverse', 'step'])
def test_pressure_float64_and_layout(layout):
    pressure = np.arange(24, dtype=np.float64).reshape(3, 4, 2)
    widths = np.array([1., 2., 3., 4.], dtype=np.float64)
    if layout == 'F':
        pressure = np.asfortranarray(pressure)
    elif layout == 'reverse':
        pressure, widths = pressure[::-1, ::-1], widths[::-1]
    elif layout == 'step':
        storage = np.zeros((6, 8, 4), dtype=np.float64)
        storage[::2, ::2, ::2] = pressure
        pressure = storage[::2, ::2, ::2]
    assert_observation(observe(result_math.pressure_face_values, pressure, widths),
                       observe(original.pressure_face_values, pressure, widths))


def test_pressure_trailing_dimensions_keep_raw_contract():
    pressure = np.arange(48, dtype=np.float64).reshape(2, 3, 2, 4)
    widths = np.array([1., 2., 3.], dtype=np.float64)
    assert_observation(observe(result_math.pressure_face_values, pressure, widths),
                       observe(original.pressure_face_values, pressure, widths))


@pytest.mark.parametrize('case', ['overflow', 'ratio_zero', 'later_broadcast'])
def test_pressure_fp_order_and_terminal_error(case):
    pressure = np.array([[np.finfo(np.float64).max, -np.finfo(np.float64).max]], dtype=np.float64)
    widths = np.ones(2, dtype=np.float64)
    if case == 'ratio_zero':
        pressure = np.array([[1., 2., 3.]])
        widths = np.array([1., -1., 2.])
    elif case == 'later_broadcast':
        pressure = np.ones((2, 3, 4))
        widths = np.array([[0., 0.], [0., 0.], [1., 1.]])
    assert_observation(observe(result_math.pressure_face_values, pressure, widths),
                       observe(original.pressure_face_values, pressure, widths))


def test_singleton_keeps_view_and_non_real_pressure_raises_type_error(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('singleton pressure path reached a native numerical call')
    monkeypatch.setattr(result_math.native, 'pressure_ratio', forbidden)
    singleton = np.array([[1.], [2.]], dtype=np.float64)
    got = result_math.pressure_face_values(singleton, object())
    assert all(np.shares_memory(face, singleton) for face in got)
    monkeypatch.undo()
    for pressure, widths in (
        (np.array([[1., 2., 3.]], dtype=object), [1., 2., 3.]),
        (np.array([[1. + 1.j, 2., 3.]]), [1., 2., 3.]),
        (np.array([[True, False, True]]), [1., 2., 3.]),
    ):
        with pytest.raises(TypeError):
            result_math.pressure_face_values(pressure, widths)


def quick_result(**changes):
    values = dict(mass=1., cp=1., inlet=301., pin=100., pout=90., rho=1., speed=1., diameter=1., mu=1.)
    values.update(changes)
    return FieldResult(result_id='scalar-protocol', case_id='test', backend_id='fixture',
        fields={'Ta': np.full((1, 1, 1), 300.), 'Tb': np.full((1, 1, 1), 300.)},
        boundary_fluxes={'A': dict(mass_flow_kg_s=values['mass'], cp_J_kgK=values['cp'],
            inlet_temperature_K=values['inlet'], velocity_m_s=values['speed'])},
        pressure_evidence={'A': dict(inlet_absolute_Pa=values['pin'], outlet_absolute_Pa=values['pout'])},
        metadata=dict(mode='quick_design', dimension=3, model='plug_ltne_analytic_dp_v1',
            parameters=dict(arrangement='counter', D_h=values['diameter']),
            properties={'A': dict(rho=values['rho'], mu=values['mu'])}))


@pytest.mark.parametrize('layout', ['C', 'reverse', 'step', 'empty'])
def test_capture_area_matrix_and_sum_match_float64_outer_product(layout):
    dx = np.linspace(1., 4., 7)
    dy = np.linspace(.1, .9, 11)
    if layout == 'reverse':
        dx, dy = dx[::-1], dy[::-1]
    elif layout == 'step':
        dx, dy = dx[::2], dy[::2]
    elif layout == 'empty':
        dx = dx[:0]
    assert_observation(observe(native.capture_area_weights, dx, dy),
                       observe(lambda: dx[:, None] * dy[None, :]))
    assert_observation(observe(native.capture_area, dx, dy),
                       observe(lambda: float(np.sum(dx[:, None] * dy[None, :]))))


def solid_mass_result(layout, *, density=1., epsilon=.5):
    shapes = {'zero_dimensional': (), 'row': (1, 3), 'column': (2, 1),
              'full': (2, 3), 'mismatch': (3, 3)}
    values = epsilon if layout == 'scalar' else np.full(shapes[layout], epsilon, dtype=np.float64)
    return FieldResult(result_id='mass-broadcast', case_id='test', backend_id='fixture',
        grid=dict(dimension=2, dx=np.array([1., 2.]), dy=np.array([1., 2., 3.])),
        metadata=dict(dimension=2, solid_density_kg_m3=density, design_fields=dict(eps_arr=values)))


@pytest.mark.parametrize('layout', ['scalar', 'zero_dimensional', 'row', 'column', 'full', 'mismatch'])
def test_public_evaluate_keeps_broadcastable_mass_evidence_and_original_error(layout):
    result = solid_mass_result(layout)
    expected, notices = observe(original_metrics._evaluate_metric, result, 'mass',
                                dimension=2, duty=None, mass_flow=None)
    assert not notices
    metric = api.evaluate(result, MetricSpec('mass', 'kg/m')).metrics['mass']
    if expected[0] == 'value':
        assert metric.status == 'available'
        assert metric.value == expected[1]
    else:
        assert expected[1] is ValueError
        assert metric.status == 'invalid'
        assert metric.reason == expected[2][0]


def test_metric_buffers_keep_the_scalar_and_array_ownership_contracts():
    scalar = native.pressure_ratio(np.array(1.), np.array(2.))
    field = native.pressure_ratio(np.ones(3), np.full(3, 2.))
    assert type(scalar) is np.float64
    assert field.dtype == np.float64 and field.shape == (3,) and field.flags.owndata
