"""Check native zones against frozen NumPy bodies.

IDs are exact. No production zone body supplies an expected value.
tests/cpp/geometry_kernel_smoke.cpp compares the Gaussian filter with an independent body.

Keep the connected preparation checks in the existing suites:
test_zone_geometry, test_zone_input_errors, and solver_tm1 tests for
prepared_zoned_coordinates and prepared_zoned_thermal_2d. Include both
topologies, x/y stripes, 2D first/default and 3D last/default rectangles,
nonuniform widths, reverse streams, Case replay and the original physical gates.
Those checks must also cover scalar geometry before 2D scatter and the
distinct 3D float conversion. These kernel tests do not replace them.
"""

import os

import numpy as np
import pytest

from tests.python import zone_reference as frozen
from tm1.cpp_interface import _native_geometry, _native_zones


# The native boundary converts each bound to float64. A Python float, one
# narrow float, and one mixed pair cover that conversion.
_BOUND_TYPES = (
    pytest.param(float, float, id='python'),
    pytest.param(np.float16, np.float16, id='half'),
    pytest.param(np.float16, float, id='half-python'),
)


@pytest.fixture
def zones():
    try:
        _native_geometry._module()
    except (FileNotFoundError, RuntimeError) as error:
        if os.environ.get('TPMSHX_REQUIRE_NATIVE_DEPS_TESTS') == '1':
            pytest.fail(str(error))
        pytest.skip(str(error))
    return _native_zones


def _check(zones, kind, nx, ny, rows, **options):
    original_widths = {name: np.asarray(options[name]).copy()
                       for name in ('dx', 'dy') if options.get(name) is not None}
    ref_rows = [[float(value) for value in row] for row in rows]
    ref_options = dict(options)
    if 'domain' in ref_options:
        ref_options['domain'] = float(ref_options['domain'])
    expected = frozen.assign(kind, nx, ny, ref_rows, **ref_options)
    actual = zones.assign(kind, nx, ny, rows, **options)
    np.testing.assert_array_equal(actual, expected)
    assert actual.shape == (nx, ny) and actual.dtype == np.int32
    assert actual.flags.c_contiguous and actual.flags.writeable
    for name in ('dx', 'dy'):
        if options.get(name) is not None:
            assert not np.shares_memory(actual, np.asarray(options[name]))
    again = zones.assign(kind, nx, ny, rows, **options)
    assert not np.shares_memory(actual, again)
    actual.fill(-777)
    np.testing.assert_array_equal(again, expected)
    np.testing.assert_array_equal(zones.assign(kind, nx, ny, rows, **options), expected)
    for name, original in original_widths.items():
        np.testing.assert_array_equal(options[name], original)
    return expected


def _widths_at(q, axis):
    widths = np.array([2. * q, 1. - 2. * q], dtype=np.float64)
    assert np.all(widths > 0.)
    return (widths, np.ones(1)) if axis == 0 else (np.ones(1), widths)


@pytest.mark.parametrize('kind', (1, 2), ids=('first-2d', 'last-3d'))
@pytest.mark.parametrize('axis', (0, 1), ids=('x', 'y'))
@pytest.mark.parametrize('lower_type,upper_type', _BOUND_TYPES)
@pytest.mark.parametrize('edge', ('lower', 'upper'))
@pytest.mark.parametrize('side', (-1, 0, 1), ids=('below', 'exact', 'above'))
def test_rectangle_bounds_keep_each_scalar_kind(
        zones, kind, axis, lower_type, upper_type, edge, side):
    q = .25 if side == 0 else float(np.nextafter(.25, -np.inf if side < 0 else np.inf))
    dx, dy = _widths_at(q, axis)
    row = [0., 1., 0., 1.]
    offset = axis * 2
    row[offset] = lower_type(.25 if edge == 'lower' else 0.)
    row[offset + 1] = upper_type(.25 if edge == 'upper' else 1.)
    rows = [[.875, 1., .875, 1.], row]
    _check(zones, kind, len(dx), len(dy), rows, dx=dx, dy=dy)


@pytest.mark.parametrize('bound_type', (np.float16, np.float32), ids=('half', 'single'))
@pytest.mark.parametrize('axis', (0, 1), ids=('x', 'y'))
@pytest.mark.parametrize('edge', ('lower', 'upper'))
def test_2d_and_3d_points_compare_in_float64(zones, bound_type, axis, edge):
    q = .25 - float(np.spacing(bound_type(.25))) / 4.
    dx, dy = _widths_at(q, axis)
    row = [0., 1., 0., 1.]
    row[2 * axis + (0 if edge == 'lower' else 1)] = bound_type(.25)
    rows = [[.875, 1., .875, 1.], row]
    first = _check(zones, 1, len(dx), len(dy), rows, dx=dx, dy=dy)
    last = _check(zones, 2, len(dx), len(dy), rows, dx=dx, dy=dy)
    assert first[0, 0] == (0 if edge == 'lower' else 1)
    assert last[0, 0] == (-1 if edge == 'lower' else 1)
    stripe_rows = [[0., bound_type(.25), 0., 0.], [bound_type(.25), 1., 0., 0.]]
    stripe = _check(zones, 0, len(dx), len(dy), stripe_rows, axis=axis,
                    domain=1., dx=dx, dy=dy)
    assert stripe[0, 0] == 0


@pytest.mark.parametrize('domain_type,axis,nonuniform,domain_value', [
    *[pytest.param(domain_type, axis, nonuniform, .182,
                   id=f'{name}-{"xy"[axis]}-{"widths" if nonuniform else "uniform"}-0.182')
      for domain_type, name in ((float, 'python'), (np.float16, 'half'))
      for axis in (0, 1) for nonuniform in (False, True)],
    pytest.param(np.float16, 1, True, .042, id='half-y-widths-0.042'),
])
def test_stripes_keep_domain_dtype_and_strong_point_comparisons(
        zones, domain_type, axis, nonuniform, domain_value):
    nx, ny = 13, 7
    domain = domain_type(domain_value)
    options = dict(axis=axis, domain=domain)
    if nonuniform:
        dx, dy = np.arange(1., nx + 1), np.arange(1., ny + 1)
        options.update(dx=dx * float(domain) / dx.sum(),
                       dy=dy * float(domain) / dy.sum())
    # A cut near an actual point makes the retained point dtype observable in IDs.
    count = nx if axis == 0 else ny
    if nonuniform:
        widths = options['dx' if axis == 0 else 'dy']
        points = (np.cumsum(widths) - .5 * widths) / domain
    else:
        spacing = domain / count
        points = np.array([(k + .5) * spacing / domain for k in range(count)])
    cut = np.float16(points[count // 3])
    rows = [[0., cut, 0., 0.], [cut, np.float32(.75), 0., 0.],
            [np.float32(.75), np.float64(1.), 0., 0.]]
    _check(zones, 0, nx, ny, rows, **options)


@pytest.mark.parametrize('axis', (0, 1), ids=('x', 'y'))
def test_stripes_keep_first_hit_and_last_row_gap_value(zones, axis):
    # Configuration validation permits these sub-1e-9 gaps and overlaps.
    rows = [[0., .5 - 2e-10, 0., 0.], [.5 + 2e-10, .75, 0., 0.],
            [.75, 1., 0., 0.]]
    ids = _check(zones, 0, 3, 3, rows, axis=axis, domain=.06)
    assert np.all((ids[:, 1] if axis == 1 else ids[1, :]) == 2)
    overlap = [[0., .5 + 2e-10, 0., 0.], [.5 - 2e-10, 1., 0., 0.]]
    ids = _check(zones, 0, 3, 3, overlap, axis=axis, domain=.06)
    assert np.all((ids[:, 1] if axis == 1 else ids[1, :]) == 0)


def test_python_configuration_keeps_sort_and_weak_wall_limit(zones):
    from tm1.physical_models.zone_config import Zone, ZoneConfig

    config = ZoneConfig([Zone('last', .5, 1., 8., np.float16(.1)),
                         Zone('first', 0., .5, 4., np.float16(.1))], 'Diamond', 16.)
    config.validate()
    assert [zone.name for zone in config.zones] == ['first', 'last']
    assert all(type(zone.t_mm) is np.float16 for zone in config.zones)
    rows = [[zone.y_frac_start, zone.y_frac_end, 0., 0.] for zone in config.zones]
    _check(zones, 0, 3, 3, rows, axis=1, domain=.03)


@pytest.mark.parametrize('kind', (1, 2), ids=('first-2d', 'last-3d'))
def test_rectangles_keep_overlap_and_uncovered_values(zones, kind):
    rows = [[0., .5, 0., 1.], [0., 1., 0., .2]]
    ids = _check(zones, kind, 3, 3, rows, dx=np.array([.01, .02, .03]),
                 dy=np.array([.003, .007, .02]))
    expected = ([[0, 0, 0], [0, 0, 0], [1, 0, 0]] if kind == 1
                else [[1, 0, 0], [1, 0, 0], [1, -1, -1]])
    np.testing.assert_array_equal(ids, expected)


def test_3d_empty_rows_keep_default_ids(zones):
    ids = _check(zones, 2, 1, 2, [], dx=np.array([.06]), dy=np.array([.01, .02]))
    np.testing.assert_array_equal(ids, [[-1, -1]])


@pytest.mark.parametrize('kind', (1, 2), ids=('first-2d', 'last-3d'))
def test_assignment_does_not_change_strided_readonly_widths(zones, kind):
    dx = np.arange(1., 11., dtype=np.float64)[::2]
    dy = np.arange(1., 9., dtype=np.float64)[::2]
    dx.flags.writeable = False
    dy.flags.writeable = False
    _check(zones, kind, len(dx), len(dy), [[0., .4, 0., 1.], [.3, 1., .25, .9]],
           dx=dx, dy=dy)


@pytest.mark.parametrize('kind', (1, 2), ids=('first-2d', 'last-3d'))
@pytest.mark.parametrize('nan_index', range(4), ids=('x0', 'x1', 'y0', 'y1'))
def test_raw_comparison_with_nan_does_not_select_a_rectangle(zones, kind, nan_index):
    # Formal configuration rejects NaN. The low-level comparator still uses <=, not !<.
    row = [0., 1., 0., 1.]
    row[nan_index] = np.nan
    rows = [[.875, 1., .875, 1.], row]
    ids = _check(zones, kind, 2, 2, rows, dx=np.ones(2), dy=np.ones(2))
    np.testing.assert_array_equal(ids, np.full((2, 2), 0 if kind == 1 else -1, dtype=np.int32))


def test_3d_assignment_keeps_physical_width_rectangles(zones):
    dx, dy = np.array([.01, .02, .03]), np.array([.003, .007, .02])
    _check(zones, 2, 3, 3, [[0., .5, 0., 1.], [0., 1., 0., .2]], dx=dx, dy=dy)
