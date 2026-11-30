"""Compare native float64 signed balances with the frozen NumPy evidence reductions."""
from dataclasses import replace
import math
import warnings

import numpy as np
import pytest

from tests.python import result_balance_reference as reference
from tests.python.postprocess_tm1.test_physical_balance import sample_result
from tm1.postprocess import api as physical_balance
from tm1.data_types.field_result import FieldResult
from tm1.cpp_interface import _native_result as core
from tm1.data_types.portable_data import mutable_data


def observe(function):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            result = ('value', function())
        except Exception as error:
            result = ('error', type(error), error.args)
    return result, [(item.category, str(item.message)) for item in caught]


def assert_values(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(expected, dict):
        assert list(actual) == list(expected)
        for name in expected:
            assert_values(actual[name], expected[name])
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for value, old in zip(actual, expected):
            assert_values(value, old)
    elif isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, float):
        if math.isnan(expected):
            assert math.isnan(actual)
        else:
            assert actual == expected
            if expected == 0.:
                assert math.copysign(1., actual) == math.copysign(1., expected)
    else:
        assert actual == expected


def assert_observation(actual, expected):
    assert actual[1] == expected[1]
    assert actual[0][0] == expected[0][0]
    if expected[0][0] == 'error':
        assert actual[0][1:] == expected[0][1:]
    else:
        assert_values(actual[0][1], expected[0][1])


def _mass_inputs(dimension):
    shape = (7, 5, 3)[:dimension]
    faces = []
    for axis in range(dimension):
        extent = tuple(size + (i == axis) for i, size in enumerate(shape))
        values = np.random.default_rng(61024 + axis).uniform(.01, .13, extent).astype(np.float64)
        faces.append(values)
    grid = {'d' + axis: np.ones(size) for axis, size in zip('xyz', shape)}
    return faces, grid


@pytest.mark.parametrize('dimension', [2, 3])
def test_mass_summary_keeps_signed_faces_and_axis_order(dimension):
    faces, grid = _mass_inputs(dimension)
    original = [value.copy() for value in faces]
    args = (faces, grid, dimension, 'kg/(s m)' if dimension == 2 else 'kg/s', 'boundary_fluxes.mass_A')
    assert_observation(observe(lambda: physical_balance.evaluate_physical_balance(FieldResult('mass', 'case', 'fixture',
        grid=dict(grid, dimension=args[2]), metadata={'dimension': args[2]},
        boundary_fluxes={'mass_A': faces}))['mass']['A']),
                       observe(lambda: reference._mass_summary(*args)))
    for value, old in zip(faces, original):
        np.testing.assert_array_equal(value, old)


@pytest.mark.parametrize('dimension', [2, 3])
def test_complete_energy_summary_keeps_float64_source_evidence(dimension):
    result = sample_result(dimension)
    flux = mutable_data(result.boundary_fluxes)
    flux['mass_A'] = flux['mass_B'] = None
    energy = flux['energy']
    for phase in ('A', 'B', 'solid'):
        for key in ('advective_out', 'diffusive_out'):
            energy[key][phase] = {name: value.astype(np.float64) for name, value in energy[key][phase].items()}
        energy['residual'][phase] = energy['residual'][phase].astype(np.float64)
        energy['source_integral'][phase] = np.asarray(1. if phase == 'A' else 0., dtype=np.float64)
    current = replace(result, boundary_fluxes=flux)
    assert_observation(observe(lambda: physical_balance.evaluate_physical_balance(current)),
                       observe(lambda: reference.evaluate_physical_balance(current)))


@pytest.mark.parametrize('solved', [(), ('A',), ('A', 'solid'), ('A', 'B', 'solid')])
def test_energy_phase_selection_and_empty_zero(solved):
    result = sample_result(2)
    flux = mutable_data(result.boundary_fluxes)
    for phase in ('A', 'B', 'solid'):
        flux['energy']['solved'][phase] = phase in solved
        if phase not in solved:
            for key in ('residual', 'advective_out', 'diffusive_out', 'source_integral'):
                flux['energy'][key][phase] = None
    flux['energy']['prescribed_b_power'] = 6.
    current = replace(result, boundary_fluxes=flux)
    assert_observation(observe(lambda: physical_balance.evaluate_physical_balance(current)),
                       observe(lambda: reference.evaluate_physical_balance(current)))


def test_finite_check_precedes_residual_shape_error():
    result = sample_result(2)
    flux = mutable_data(result.boundary_fluxes)
    flux['energy']['residual']['A'] = np.array([np.nan])
    current = replace(result, boundary_fluxes=flux)
    assert_observation(observe(lambda: physical_balance.evaluate_physical_balance(current)),
                       observe(lambda: reference.evaluate_physical_balance(current)))


def test_missing_evidence_needs_no_result_call(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('missing evidence invoked native result math')
    monkeypatch.setattr(core, 'call', forbidden)
    current = replace(sample_result(2), boundary_fluxes={})
    assert_values(physical_balance.evaluate_physical_balance(current),
                  reference.evaluate_physical_balance(current))
