"""Compare the active cold sigmoid geometry LUT entry with raw voxel scans."""
import sys

import numpy as np
import pytest

from tm1.cpp_interface import _native_lut
from tests.python import geometry_reference
from tests.python.native_preparation_abi import _same


def _raw_tables(topology, cells, walls, resolution):
    """Scan the frozen voxel field; no production geometry supplies these values."""
    absolute = np.abs(geometry_reference._phi_grid(topology, resolution))
    epsilon, area = (np.empty((len(cells), len(walls))) for _ in range(2))
    for i, cell in enumerate(cells):
        for j, wall in enumerate(walls):
            threshold = geometry_reference._C_from_tL(topology, wall / cell)
            solid = absolute <= threshold
            epsilon[i, j] = 1. - solid.mean()
            area[i, j] = geometry_reference._area_from_solid(solid, cell / 1000., resolution)
    return epsilon, area


def _cold(topology, *, shape=(2, 2), resolution=16):
    _native_lut.table_value.cache_clear()
    axes = np.linspace(4., 8., shape[0]), np.linspace(.3, .6, shape[1])
    table = _native_lut.table_value(topology, resolution, axes)
    assert table is not None and table.fast_flags == (1, 1)
    return table, axes


def _check_cold(table, topology, axes, resolution):
    _same(table.axis(0, False), axes[0], 'cold cell axis')
    _same(table.axis(1, False), axes[1], 'cold wall axis')
    epsilon, area = _raw_tables(topology, axes[0], axes[1], resolution)
    actual_eps, actual_area = table.arrays()
    _same(actual_eps, epsilon, 'cold porosity')
    _same(actual_area, area, 'cold area')


@pytest.fixture(autouse=True)
def clear_reference_caches():
    yield
    geometry_reference._phi_grid.cache_clear()


@pytest.mark.parametrize('topology', ['Diamond', 'Gyroid'])
@pytest.mark.parametrize('shape,resolution', [((2, 2), 16), ((1, 1), 1), ((0, 3), 1), ((3, 1), 13)])
def test_sigmoid_cold_lut_matches_raw_voxel_nodes(topology, shape, resolution):
    table, axes = _cold(topology, shape=shape, resolution=resolution)
    try:
        if 0 in shape:
            _same(table.axis(0, False), axes[0], 'empty axis')
            porosity, area = table.arrays()
            assert porosity.size == area.size == 0
        else:
            _check_cold(table, topology, axes, resolution)
        if topology == 'Diamond' and resolution == 1 and shape == (1, 1):
            porosity, area = table.arrays()
            _same(porosity.ravel(), [0.], 'raw degenerate porosity')
            _same(area.ravel(), [0.], 'raw degenerate area')
    finally:
        table.close()
    table.close()
    with pytest.raises(ValueError, match='closed'):
        table.arrays()


@pytest.mark.parametrize('selection', ['zero-resolution', 'voxel-overflow', 'topology', 'non-monotonic'])
def test_sigmoid_cold_lut_rejects_invalid_requests(selection):
    axes = np.linspace(4., 8., 2), np.linspace(.3, .6, 2)
    topology, resolution = 'Gyroid', 16
    if selection == 'zero-resolution':
        resolution = 0
    elif selection == 'voxel-overflow':
        resolution = sys.maxsize * 2 + 2
    elif selection == 'topology':
        topology = 'Invalid'
    elif selection == 'non-monotonic':
        axes = np.array([4., 8., 6.]), np.linspace(.3, .6, 3)
    with pytest.raises(ValueError):
        _native_lut.table_value(topology, resolution, axes)


@pytest.mark.slow
@pytest.mark.parametrize('topology', ['Diamond', 'Gyroid'])
def test_sigmoid_production_cold_nodes(topology):
    """Check all 1,271 N=256 nodes; small transport fixtures cannot replace this check."""
    table, axes = _cold(topology, shape=(41, 31), resolution=256)
    try:
        _check_cold(table, topology, axes, 256)
    finally:
        table.close()


def test_read_only_float64_table_keeps_its_file_dtype():
    axes = np.array([4., 8.]), np.array([.3, .6])
    porosity = np.array([[.65, .7], [.75, .8]])
    area = np.array([[900., 1000.], [1100., 1200.]])
    porosity.flags.writeable = False
    held = _native_lut.table_value('Gyroid', 16, axes, tables=(porosity, area), private=True)
    try:
        assert held.fast_flags == (0, 1)
        for result, source in zip(held.file_arrays(()), (porosity, area)):
            np.testing.assert_array_equal(result, source, strict=True)
    finally:
        held.close()


def test_imported_lut_preserves_non_float64_file_fields():
    axes = np.array([4., 8.]), np.array([.3, .6])
    tables = np.full((2, 2), .7, dtype='f4'), np.full((2, 2), 1000, dtype='u8')
    held = _native_lut.table_value('Gyroid', 16, axes, tables=tables, private=True)
    try:
        assert held.fast_flags == (0, 1)
        for result, source in zip(held.file_arrays(()), tables):
            assert result.dtype == source.dtype
            np.testing.assert_array_equal(result, source, strict=True)
    finally:
        held.close()
