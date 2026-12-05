"""Native geometry binding contracts, separate from kernel accuracy studies."""
from dataclasses import replace
import math
import os
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np
import pytest

from tests.python import geometry_reference as reference
from tm1.cpp_interface import _native_continuous, _native_geometry as native, _native_grid
from tm1.physical_models import continuous_field, grid, sigmoid_field, tpms_geometry, tpms_props, zone_config


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def geometry():
    try:
        native._module()
    except (FileNotFoundError, RuntimeError) as error:
        if os.environ.get('TPMSHX_REQUIRE_NATIVE_DEPS_TESTS') == '1':
            pytest.fail(str(error))
        pytest.skip(str(error))
    return native


@pytest.mark.parametrize('topology', ['Diamond', 'Gyroid'])
def test_signed_wall_grid_samples_physical_faces_and_cell_centers(geometry, topology):
    from tm1.physical_models.tpms_geometry import signed_wall_grid

    cell = 8.
    box, shape = (10., 9., 7.5), (11, 19, 31)
    walls = np.linspace(.3, .7, np.prod(shape)).reshape(shape, order='F')
    delta = np.linspace(-.2, .15, np.prod(shape)).reshape(shape)[..., ::-1]
    samples, reason = signed_wall_grid(topology, np.full((3, 2), cell), box, shape, walls, delta)
    assert reason is None
    angles = [2. * np.pi * np.linspace(0., size, n) / cell for size, n in zip(box, shape)]
    expected_phi = reference._PHI_FUNCS[topology](*np.meshgrid(*angles, indexing='ij', sparse=True))
    np.testing.assert_allclose(samples['phi'], expected_phi, atol=5e-15, rtol=0.)
    # The one-period grid has centers at 1, 3, 5 and 7 mm on each axis.
    np.testing.assert_allclose(samples['phi'][1:8:2, 2:15:4, 4:29:8],
                               geometry.phi_grid(topology, 4), atol=5e-15, rtol=0.)
    C = reference._C_from_tL(topology, walls / cell)
    np.testing.assert_array_equal(samples['lower'], delta - C)
    np.testing.assert_array_equal(samples['upper'], delta + C)
    assert all(field.flags.owndata and field.flags.c_contiguous for field in samples.values())


def test_graded_cell_length_reports_the_missing_phase_rule(tmp_path, monkeypatch):
    from tm1.physical_models.tpms_geometry import lattice_cell_size, signed_wall_grid

    monkeypatch.setenv('TPMSHX_GEOMETRY_EXTENSION', str(tmp_path / 'missing-extension'))
    cells = np.array([[7., 7.], [7., 7.01]])
    cell, reason = lattice_cell_size(cells)
    assert cell is None and 'phase rule for graded L' in reason
    assert signed_wall_grid('Gyroid', cells, (8., 6., 4.), (5, 4, 3), .5) == (None, reason)


def test_signed_wall_grid_requires_sample_fields_on_the_same_axes(geometry):
    shape = (2, 3, 4)
    with pytest.raises(ValueError, match='sample shape'):
        geometry.signed_wall_grid('Gyroid', 7., (8., 6., 4.), shape, .5, np.zeros(shape[::-1]))
    with pytest.raises(ValueError, match='two samples per axis'):
        geometry.signed_wall_grid('Gyroid', 7., (8., 6., 4.), (1, 3, 4), .5, 0.)


def test_signed_wall_grid_half_cell_boundary_uses_native_owner(geometry):
    expected = 'Wall thickness must satisfy 2*t < L, with usable pore space'
    below = math.nextafter(3.5, 0.)
    above = math.nextafter(3.5, math.inf)
    samples = geometry.signed_wall_grid('Gyroid', 7., (8., 6., 4.), (2, 2, 2), below, 0.)
    assert all(np.all(np.isfinite(field)) for field in samples.values())
    for wall in (3.5, above):
        with pytest.raises(ValueError) as caught:
            geometry.signed_wall_grid('Gyroid', 7., (8., 6., 4.), (2, 2, 2), wall, 0.)
        assert str(caught.value) == expected
        assert caught.value.diagnostic['code'] == 'stage.invalid_input'
    for bad in (0., -0.5, math.nan, math.inf):
        with pytest.raises(ValueError, match='t_mm must be finite and positive'):
            geometry.signed_wall_grid('Gyroid', 7., (8., 6., 4.), (2, 2, 2), bad, 0.)


@pytest.fixture
def lattice_request(geometry):
    pytest.importorskip('pyvista')
    pytest.importorskip('PySide6')
    from tm1.applications.gui.ui.vis3d_lattice_worker import LatticeRequest

    widths = (np.array([.001, .003, .0064]), np.array([.002, .0051]), np.array([.0015, .0035, .005]))
    centers = [1000. * (np.cumsum(w) - w / 2) for w in widths]
    x, y, z = np.meshgrid(*centers, indexing='ij')
    return LatticeRequest(result_id='run1', field_name='Ta', topology='Gyroid', phase='A',
                          dx=widths[0], dy=widths[1], dz=widths[2], field=300. + 2*x - y + 3*z,
                          L_mm=7., t_mm=.32 + .04*x + .01*z, delta=-.3 + .05*x + .01*y)


@pytest.mark.parametrize('topology', ['Diamond', 'Gyroid'])
def test_lattice_domains_close_on_all_six_faces_and_sample_recorded_fields(lattice_request, topology):
    from tm1.applications.gui.ui.vis3d_lattice_worker import LatticeCache
    from tm1.physical_models.tpms_geometry import signed_wall_grid

    r = replace(lattice_request, topology=topology)
    widths = (r.dx, r.dy, r.dz)
    centers = [np.cumsum(w * 1000.) - w * 500. for w in widths]
    box = [sum(w * 1000.) for w in widths]
    x = np.linspace(0., box[0], round(box[0] * 8 / 7.) + 1)
    # On the x edge the two other coordinates take their first cell values.
    shape = (len(x), 2, 2)
    t, delta = [np.broadcast_to(np.interp(x, centers[0], f[:, 0, 0])[:, None, None], shape)
                for f in (r.t_mm, r.delta)]
    samples, _ = signed_wall_grid(topology, 7., box, shape, t, delta)
    volume = 0.
    cache = LatticeCache()
    for phase in ('A', 'B', 'S'):
        stages = []
        mesh, kept = cache.build(replace(r, phase=phase), threading.Event(),
                                 lambda number, label: stages.append(number))
        assert stages == [1, 2, 3, 4, 5] and kept
        assert mesh.is_all_triangles and mesh.n_open_edges == 0
        assert mesh.point_data['Normals'].shape == (mesh.n_points, 3)
        volume += mesh.volume
        triangles = mesh.points[mesh.regular_faces]
        for axis, span in enumerate(box):
            for face in (0., span):
                cap = triangles[np.isclose(triangles[:, :, axis], face).all(axis=1)]
                normals = np.cross(cap[:, 1] - cap[:, 0], cap[:, 2] - cap[:, 0])
                outward = normals[:, axis] * (-1 if face == 0. else 1)
                assert outward.size and np.any(outward > 0.) and np.all(outward >= 0.)
        edge_x = mesh.points[(mesh.points[:, 1] == 0.) & (mesh.points[:, 2] == 0.), 0]
        for limit in {'A': ('lower',), 'B': ('upper',), 'S': ('lower', 'upper')}[phase]:
            wall = (samples['phi'] - samples[limit])[:, 0, 0]
            i = np.flatnonzero(wall[:-1] * wall[1:] < 0.)
            crossings = x[i] - wall[i] * (x[i+1] - x[i]) / (wall[i+1] - wall[i])
            assert crossings.size
            for crossing in crossings:
                assert np.min(abs(edge_x - crossing)) < 2e-6
        px, py, pz = [np.clip(p, c[0], c[-1]) for p, c in zip(mesh.points.astype(float).T, centers)]
        np.testing.assert_allclose(mesh['Ta'], 300. + 2*px - py + 3*pz, rtol=0., atol=1e-10)
    assert volume == pytest.approx(np.prod(box), rel=2e-6)


def test_lattice_exact_wall_vertices_empty_domain_and_detail(lattice_request):
    from tm1.applications.gui.ui.vis3d_lattice_worker import LatticeCache
    from tm1.physical_models.tpms_geometry import _C_from_tL

    r = replace(lattice_request, dx=[.007], dy=[.007], dz=[.007], field=[[[310.]]], phase='S',
                t_mm=.4, delta=_C_from_tL('Gyroid', .4/7.))
    cache = LatticeCache()
    counts = []
    for detail in ('low', 'medium', 'high'):
        mesh, _ = cache.build(replace(r, detail=detail), threading.Event(), lambda *_: None)
        counts.append(mesh.n_cells)
        assert mesh.n_open_edges == 0 and mesh.is_all_triangles
    assert 0 < counts[0] < counts[1] < counts[2]
    empty, _ = cache.build(replace(r, delta=10.), threading.Event(), lambda *_: None)
    assert empty.n_cells == empty['Ta'].size == 0


def test_lattice_solid_normals_face_into_enclosed_fluid_pockets(lattice_request):
    from tm1.applications.gui.ui.vis3d_lattice_worker import LatticeCache

    cache = LatticeCache()
    volume = 0.
    for phase in ('A', 'B', 'S'):
        r = replace(lattice_request, topology='Diamond', phase=phase, detail='low',
                    dx=[.007], dy=[.007], dz=[.007], field=[[[300.]]], t_mm=.25, delta=0.)
        mesh, _ = cache.build(r, threading.Event(), lambda *_: None)
        assert mesh.n_open_edges == 0
        volume += mesh.volume
    assert volume == pytest.approx(7.**3, rel=2e-6)


def test_lattice_cache_reuses_geometry_and_evicts_the_oldest_color(lattice_request, monkeypatch):
    from tm1.applications.gui.ui import vis3d_lattice_worker as lattice
    from tm1.applications.gui.ui.vis3d_lattice_worker import LatticeCache

    for ram, limit in ((8 * 1024**3, 256_000_000), (16 * 1024**3, 512_000_000)):
        monkeypatch.setattr(lattice, '_physical_memory_bytes', lambda: ram)
        assert LatticeCache().limit_bytes == limit

    stop = threading.Event()
    def build(cache, request):
        return cache.build(request, stop, lambda *_: None)[0]

    first = lattice_request
    second = replace(first, result_id='run2', field=first.field + 7.)
    third = replace(first, field_name='pressure', field=first.field * 20.)
    sizing = LatticeCache()
    colors_size = build(sizing, first)['Ta'].nbytes
    cache = LatticeCache(limit_bytes=sizing.size_bytes + colors_size)
    a, b = build(cache, first), build(cache, second)
    assert np.shares_memory(a.points, b.points)
    np.testing.assert_allclose(b['Ta'], a['Ta'] + 7.)
    assert np.shares_memory(a['Ta'], build(cache, first)['Ta'])
    c = build(cache, third)
    assert np.shares_memory(a.points, c.points)
    assert cache.size_bytes == cache.limit_bytes
    assert np.shares_memory(a['Ta'], build(cache, first)['Ta'])
    assert not np.shares_memory(b['Ta'], build(cache, second)['Ta'])
    assert not np.shares_memory(a.points, build(cache, replace(first, t_mm=.33)).points)
    tiny = LatticeCache(limit_bytes=1)
    _, retained = tiny.build(first, stop, lambda *_: None)
    assert not retained and tiny.size_bytes == 0


def test_lattice_worker_cancels_superseded_requests_and_releases_cache(lattice_request, monkeypatch):
    from PySide6.QtCore import QCoreApplication
    from tm1.applications.gui.ui import vis3d_lattice_worker as lattice

    builder = lattice.LatticeBuilder()
    entered, proceed = threading.Event(), threading.Event()
    main_thread = threading.get_ident()
    sampler = lattice.signed_wall_grid
    def sample(*args):
        assert threading.get_ident() != main_thread
        entered.set()
        assert proceed.wait(5)
        return sampler(*args)

    monkeypatch.setattr(lattice, 'signed_wall_grid', sample)
    delivered, cancelled, failures = [], [], []
    builder.ready.connect(lambda generation, mesh, retained: delivered.append((generation, mesh)))
    builder.cancelled.connect(cancelled.append)
    builder.failed.connect(lambda generation, message: failures.append(message))
    try:
        old = builder.submit(lattice_request)
        assert entered.wait(5)
        current = builder.submit(replace(lattice_request, phase='B'))
        proceed.set()
        assert builder._pool.waitForDone(10000)
        QCoreApplication.processEvents()
        assert not failures and cancelled == [old]
        assert [generation for generation, mesh in delivered] == [current]
        assert delivered[0][1].n_open_edges == 0
    finally:
        proceed.set()
        builder.close()
    assert builder.cache.size_bytes == 0


@pytest.mark.parametrize('topology', ['Diamond', 'Gyroid'])
def test_standard_binding_matches_independent_scan_and_copies_columns(geometry, topology):
    cells = np.array([[4., 7.], [5., 8.]], order='F')
    walls = np.array([[.3, .6], [.4, .3]], order='F')
    actual = geometry.standard_fields(topology, cells, walls, 16., chi_s=.7, N=13)
    expected = {key: np.empty(cells.shape) for key in actual}
    phi = reference._phi_grid(topology, 13)
    for index in np.ndindex(cells.shape):
        length, wall = float(cells[index]), float(walls[index])
        C = reference._C_from_tL(topology, wall / length)
        epsilon = reference._eps_from_C(phi, C)
        area = reference._A0_from_C(phi, C, length / 1000., 13)
        values = dict(epsilon=epsilon, epsilon_A=.5 * epsilon, epsilon_B=.5 * epsilon,
                      A_0=area, D_h=4. * (.5 * epsilon) / area,
                      K_ss=.7 * (1. - epsilon) * 16.)
        for key in expected:
            expected[key][index] = values[key]
    for key, value in actual.items():
        np.testing.assert_array_equal(value, expected[key])
        assert value.dtype == np.float64 and value.flags.c_contiguous and value.flags.writeable
        assert not np.shares_memory(value, cells) and not np.shares_memory(value, walls)
        assert all(not np.shares_memory(value, other)
                   for other_key, other in actual.items() if other_key != key)
    actual['epsilon_A'].fill(-1.)
    np.testing.assert_array_equal(actual['epsilon_B'], expected['epsilon_B'])
    again = geometry.standard_fields(topology, cells, walls, 16., chi_s=.7, N=13)
    for key in expected:
        np.testing.assert_array_equal(again[key], expected[key])


def test_standard_binding_rejects_degenerate_nodes_and_keeps_empty_shapes(geometry):
    with pytest.raises(ValueError, match='Degenerate TPMS geometry'):
        geometry.standard_fields('Diamond', [7.], [.4], 16., N=1)
    empty = geometry.standard_fields('Diamond', np.empty((2, 0)), np.empty((2, 0)), 16., N=1)
    assert all(value.shape == (2, 0) and value.flags.writeable for value in empty.values())


def test_standard_binding_half_cell_boundary_and_error_order(geometry):
    expected = 'Wall thickness must satisfy 2*t < L, with usable pore space'
    below = math.nextafter(3.5, 0.)
    above = math.nextafter(3.5, math.inf)
    with pytest.raises(ValueError, match='Degenerate TPMS geometry'):
        geometry.standard_fields('Diamond', [7.], [below], 16.)
    for resolution in (0, 2**22):
        for wall in (3.5, above):
            with pytest.raises(ValueError) as caught:
                geometry.standard_fields('Diamond', [7.], [wall], 16., N=resolution)
            assert str(caught.value) == expected
            assert caught.value.diagnostic['code'] == 'stage.invalid_input'
            assert caught.value.diagnostic['details']['operation'] == 'tpmshx_geometry_standard_batch_v1'
        with pytest.raises(ValueError, match='L/t fields must be finite'):
            geometry.standard_fields('Diamond', [7., math.nan], [3.5, .4], 16., N=resolution)
    with pytest.raises(ValueError, match='positive integer'):
        geometry.standard_fields('Diamond', [7.], [.4], True, N=0)
    with pytest.raises(ValueError, match='same array shape'):
        geometry.standard_fields('unknown', [7., 8.], [.4], 16.)
    with pytest.raises(ValueError, match='positive representable dimensions'):
        geometry.standard_fields('Diamond', [7.], [.4], 16., N=2**22)


def test_lut_binding_keeps_its_distinct_denominator_and_material_order(geometry):
    epsilon, area = np.array([.8, .2]), np.array([0., 1e-30])
    actual = geometry.lut_fields('Gyroid', epsilon, area, 16., chi_s=.25)
    diameter = 2. * epsilon / (area + 1e-30)
    expected = dict(epsilon=epsilon, epsilon_A=epsilon / 2., epsilon_B=epsilon / 2.,
                    A_0=area, D_h=diameter, K_ss=.25 * (1. - epsilon) * 16., r_h=diameter / 2.)
    for key, value in expected.items():
        np.testing.assert_array_equal(actual[key], value)
        assert actual[key].flags.writeable and actual[key].flags.c_contiguous
        assert not np.shares_memory(actual[key], epsilon) and not np.shares_memory(actual[key], area)
    assert actual['D_h'][1] != 2. * epsilon[1] / area[1]
    material = geometry.material_fields('Gyroid', epsilon, 16., chi_s=.25)
    np.testing.assert_array_equal(material['K_ss'], expected['K_ss'])
    np.testing.assert_array_equal(material['chi_s'], [.25, .25])
    np.testing.assert_array_equal(geometry.chi_fields('Gyroid', epsilon, chi_s=.25), [.25, .25])


@pytest.mark.parametrize('diameter', [
    .003,
    np.float64(.007),
    np.array([[.002, np.nan], [.003, 0.]], order='F'),
    np.empty((2, 0)),
], ids=['scalar', 'numpy-scalar', 'array-nan', 'empty'])
def test_hydraulic_radius_preserves_values_and_owns_its_output(geometry, diameter):
    expected = np.asarray(diameter, dtype=np.float64) / 2.
    actual = geometry.hydraulic_radius(diameter)
    np.testing.assert_array_equal(actual, expected)
    assert actual.shape == expected.shape and actual.dtype == np.float64
    assert actual.flags.c_contiguous and actual.flags.writeable
    assert not np.shares_memory(actual, np.asarray(diameter))
    again = geometry.hydraulic_radius(diameter)
    assert not np.shares_memory(actual, again)
    actual.fill(-7.)
    np.testing.assert_array_equal(again, expected)
    np.testing.assert_array_equal(geometry.hydraulic_radius(diameter), expected)


def test_public_quick_design_replays_without_geometry_calls(geometry, tmp_path, monkeypatch):
    from tm1.applications.design.cases import DesignCase
    from tests.python.native.shared_library import library_path
    from tm1.postprocess.api import evaluate
    from tm1.preprocess.api import prepare_quick_design
    from tm1.run_control.module_ports import RunControl
    from tm1.file_io.case_io import load_case, save_case
    from tm1.solvers.api import run_case

    control = RunControl(native_library=str(library_path()), cpu_threads=1)
    condition = DesignCase(1, 'air', 688.23, 1088700., .2855,
                           'water', 320., 200000., .5, 30000., .075, .05)
    case = prepare_quick_design(condition, 'Diamond', 7., .5, .084, .025,
                                case_id='geometry-free-quick-design-replay')
    archive = tmp_path / 'case.yaml'
    save_case(case, archive)
    restored = load_case(archive)

    def forbidden(*args, **kwargs):
        pytest.fail('prepared Quick Design execution queried native geometry')

    monkeypatch.setattr(geometry, '_invoke', forbidden)
    result = run_case(restored, control)
    assert result.case_id == restored.case_id and result.backend_id == 'cpp'
    assert result.run_status['converged'] is True
    assert result.fields and all(np.isfinite(value).all() for value in result.fields.values())
    metric = evaluate(result).metrics['Q']
    assert metric.status == 'available' and metric.spec.unit == 'W'
    assert metric.value is not None and metric.value > 0.


@pytest.mark.parametrize('topology', ['Diamond', 'Gyroid'])
def test_co2_binding_normalizes_nodes_before_interpolation(geometry, topology):
    from tm1.model_configs.model_parameters import load_co2_coefficients

    nodes = load_co2_coefficients()['topologies'][topology]['geometry_nodes']
    lookup = {(node['L_mm'], node['t_mm']): node for node in nodes}
    def normalized(length, wall):
        node = lookup[length, wall]
        cell = length * 1e-3
        return np.array([node['epsilon_single'], node['Dh_m'] / cell,
                         node['A0_single_per_m'] * cell])
    length, wall = 5.25, .42
    wl, wt = (length - 5.) / (6. - 5.), (wall - .4) / (.5 - .4)
    values = ((1. - wt) * ((1. - wl) * normalized(5., .4) + wl * normalized(6., .4))
              + wt * ((1. - wl) * normalized(5., .5) + wl * normalized(6., .5)))
    cell = length * 1e-3
    epsilon = 2. * values[0]
    expected = dict(epsilon=epsilon, epsilon_A=values[0], epsilon_B=values[0],
                    A_0=values[2] / cell, D_h=values[1] * cell,
                    K_ss=.5 * (1. - epsilon) * 16.)
    actual = geometry.co2_fields(topology, [length], [wall], 16., chi_s=.5)
    for key, value in expected.items():
        np.testing.assert_array_equal(actual[key], [value])
    with pytest.raises(ValueError, match='no extrapolation'):
        geometry.co2_fields(topology, [8.01], [.4], 16.)


def _side_reference(phi, C, delta, length_m, n):
    from skimage import measure

    solid = (phi >= delta - C) & (phi <= delta + C)
    masks = (phi < delta - C, phi > delta + C)
    results = []
    for mask, level in zip(masks, (delta - C, delta + C)):
        epsilon = float(np.mean(mask))
        count = 0
        for axis in range(3):
            first, second = [slice(None)] * 3, [slice(None)] * 3
            first[axis], second[axis] = slice(None, -1), slice(1, None)
            first, second = tuple(first), tuple(second)
            count += int(np.count_nonzero(solid[first] & mask[second]))
            count += int(np.count_nonzero(mask[first] & solid[second]))
        area = count * (length_m / n)**2 / (length_m**3 * reference._AREA_CORRECTION)
        verts, faces, _, _ = measure.marching_cubes(phi, level=level, spacing=(length_m / n,) * 3)
        mc_area = float(measure.mesh_surface_area(verts, faces)) / length_m**3
        results.append((epsilon, area, 4. * epsilon / mc_area))
    return results


@pytest.mark.parametrize('delta', [.12, 0.])
def test_side_bindings_match_independent_voxel_and_marching_cube_surfaces(geometry, delta):
    phi = reference._phi_grid('Gyroid', 128)
    C = reference._C_from_tL('Gyroid', .6 / 7.)
    sides = _side_reference(phi, C, delta, .007, 128)
    epsilon = geometry.eps_sides(phi, C, delta)
    np.testing.assert_array_equal(epsilon, [sides[0][0], sides[1][0], sides[0][0] + sides[1][0]])
    np.testing.assert_array_equal(geometry.area_sides(phi, C, delta, .007, 128, reference._AREA_CORRECTION),
                                  [sides[0][1], sides[1][1]])
    np.testing.assert_array_equal(geometry.dh_sides(phi, C, delta, .007, 128, reference._AREA_CORRECTION, mc=True),
                                  [sides[0][2], sides[1][2]])


def test_phi_cache_is_read_only_and_does_not_build_an_index(geometry, monkeypatch, tmp_path):
    native._cached_phi.cache_clear()
    def forbidden(*args, **kwargs):
        pytest.fail('phi export created a sorted count index')
    monkeypatch.setattr(native, '_index', forbidden)
    try:
        phi = geometry.phi_grid('Diamond', 13)
        assert geometry.phi_grid('Diamond', 13) is phi
        with monkeypatch.context() as selection:
            selection.setenv('TPMSHX_GEOMETRY_EXTENSION', str(tmp_path / 'missing-extension'))
            with pytest.raises(FileNotFoundError):
                geometry.phi_grid('Diamond', 13)
        assert phi.flags.owndata and phi.flags.c_contiguous and not phi.flags.writeable
        np.testing.assert_array_equal(phi, reference._phi_grid('Diamond', 13))
        with pytest.raises(ValueError):
            phi[0, 0, 0] = 999.
        for n in (4, 8, 16, 17):
            geometry.phi_grid('Diamond', n)
        assert native._cached_phi.cache_info().currsize == 4
        rebuilt = geometry.phi_grid('Diamond', 13)
        assert rebuilt is not phi and not rebuilt.flags.writeable
        np.testing.assert_array_equal(rebuilt, phi)
    finally:
        native._cached_phi.cache_clear()


@pytest.mark.parametrize('topology', ['Diamond', 'Gyroid'])
def test_scalar_geometry_uses_preparation_image_and_actual_resolution(geometry, topology, monkeypatch, tmp_path):
    from tm1.physical_models.tpms_geometry import compute_geometry

    missing = str(tmp_path / 'missing-library')
    with monkeypatch.context() as isolated:
        for variable in ('PREPARATION_LIBRARY', 'SOLVER_EXTENSION', 'NATIVE_SOLVER_EXTENSION', 'RESULT_EXTENSION'):
            isolated.setenv(f'TPMSHX_{variable}', missing)
        expected = {}
        for resolution in (32, 128, 256):
            raw = geometry.standard_fields(topology, [7.], [.5], 1., N=resolution)
            expected[resolution] = tuple(raw[key].item() for key in ('epsilon', 'epsilon_A', 'epsilon_B', 'A_0', 'D_h'))
        geometry._cached_index.cache_clear()
    for variable in ('GEOMETRY_EXTENSION', 'SOLVER_EXTENSION', 'NATIVE_SOLVER_EXTENSION', 'RESULT_EXTENSION'):
        monkeypatch.setenv(f'TPMSHX_{variable}', missing)
    compute_geometry.cache_clear()
    for resolution in (32, 128, 256, 32):
        result = compute_geometry(topology, 7., .5, N=resolution)
        assert np.asarray(tuple(result.values())).tobytes() == np.asarray(expected[resolution]).tobytes()
    assert compute_geometry.cache_info() == (1, 3, 32768, 3)
    compute_geometry.cache_clear()
    assert tuple(result.values()) == expected[32]


def test_public_scalar_cache_does_not_cache_the_current_material_setting(geometry, monkeypatch):
    tpms_geometry.compute_geometry.cache_clear()
    monkeypatch.delenv('TPMSHX_CHI_S', raising=False)
    try:
        first = tpms_props.geometry('Gyroid', 7., .6, 16., N=32)
        assert type(first['epsilon']) is float and type(first['K_ss']) is float
        assert isinstance(first['A_0'], np.float64) and isinstance(first['D_h'], np.float64)
        original_diameter, epsilon = first['D_h'], first['epsilon']
        first['D_h'] = -1.
        monkeypatch.setenv('TPMSHX_CHI_S', '.5')
        second = tpms_props.geometry('Gyroid', 7., .6, 16., N=32)
        assert second['D_h'] == original_diameter and second['K_ss'] == .5 * (1. - epsilon) * 16.
        monkeypatch.setenv('TPMSHX_CHI_S', 'invalid')
        explicit = tpms_props.geometry('Gyroid', 7., .6, 16., chi_s=.25, N=32)
        assert explicit['K_ss'] == .25 * (1. - epsilon) * 16.
        with pytest.raises(ValueError):
            tpms_props.geometry('Gyroid', 7., .6, 16., N=32)
        assert tpms_geometry.compute_geometry.cache_info().misses == 1
        assert tpms_geometry.compute_geometry.cache_info().maxsize == 32768
    finally:
        tpms_geometry.compute_geometry.cache_clear()


@pytest.mark.parametrize('call,exception,code,operation', [
    (lambda: native.standard_fields('Diamond', [7.], [-1.], 16.), ValueError, 'stage.invalid_input',
     'tpmshx_geometry_standard_batch_v1'),
    (lambda: _native_grid.adaptive(1., 1., 0., .5), ZeroDivisionError, 'numeric.zero_division',
     'tpmshx_geometry_grid_adaptive_v1'),
    (lambda: _native_grid.suggest((1., 1., 1.), 1., 10, (2**63, 2**63, 4)), RuntimeError, 'internal.error',
     'tpmshx_geometry_grid_suggest_v1'),
    (lambda: _native_continuous.tensor_sample([[0., 1.], [0., 1.]], np.zeros(3), 1, [[.5], [.5]], (0., 1.)),
     ValueError, 'stage.invalid_input', 'tpmshx_field_tensor_sample_v1'),
    (lambda: native.area_sides(np.zeros((2, 2, 2)), .1, 0., 1e-3, 2, 1., mc=2), ValueError, 'stage.invalid_input',
     'tpmshx_geometry_area_sides_v1'),
    (lambda: _native_grid.overlap(np.zeros(33, np.uint8)[1:].view(np.float64), 0., 1.), ValueError,
     'stage.invalid_input', 'tpmshx_geometry_grid_overlap_v1'),
    (lambda: native.dh_sides(np.zeros((2, 2, 2)), .1, 0., 1e-3, 2, 1., mc=np.uint64(2**64 - 1)), ValueError,
     'stage.invalid_input', 'tpmshx_geometry_dh_sides_v1'),
], ids=['invalid', 'domain', 'runtime', 'field', 'area-method', 'unaligned', 'wide-area-method'])
def test_native_status_selects_the_catalog_exception(geometry, call, exception, code, operation):
    with pytest.raises(exception) as caught:
        call()
    assert type(caught.value) is exception and caught.value.diagnostic['code'] == code
    assert caught.value.diagnostic['details']['operation'] == operation


@pytest.mark.parametrize('call', [
    lambda: tpms_geometry.compute_geometry_fields('Diamond', [[True]], [[.5]]),
    lambda: continuous_field.decode_decision_vector(np.array([True])),
    lambda: continuous_field.encode_decision_vector([[True]], [[.5]]),
    lambda: continuous_field.ContinuousFieldConfig([0., .1], [0., .1], np.full((2, 2), 6.), np.full((2, 2), .5),
                                                   'Diamond', 16., True, .1),
    lambda: continuous_field._cell_centres(2, True, None),
    lambda: sigmoid_field.build_continuous_geometry([True], 6., .5, None, None, 2, 2, .1, .1, 'Diamond', 16., None),
    lambda: grid.suggest_grid_3d(True, .1, .1, 1e-3),
    lambda: zone_config.ZoneConfig([zone_config.Zone('a', 0., 1., np.bool_(True), .5)], 'Diamond', 16.).validate(),
    lambda: native.standard_fields('Diamond', [True], [.5], 16.),
    lambda: _native_grid.overlap([True], 0., 1.),
    lambda: _native_continuous.tensor_sample([[0., 1.], [0., 1.]], [True] * 4, 1, [[.5], [.5]], (0., 1.)),
    lambda: tpms_props.geometry('Diamond', 7., .5, 16., chi_s=np.bool_(True)),
    lambda: continuous_field.uniform_field(6., True, 'Diamond', 16., .1, .1),
    lambda: continuous_field.decision_bounds(L_bounds=(True, 8.)),
], ids=['geometry-fields', 'decode', 'encode', 'continuous-config', 'centres', 'sigmoid', 'grid',
        'zones', 'native-geometry', 'native-grid', 'native-field', 'chi-override', 'uniform-field', 'bounds'])
def test_geometry_inputs_reject_boolean_before_conversion(call):
    with pytest.raises(TypeError, match='native numeric input does not accept bool'):
        call()


def test_raw_adapters_keep_real_conversion_and_scalar_types(geometry):
    from fractions import Fraction

    sample = _native_continuous.tensor_sample([[0., 1.]] * 3, np.full(8, 2.), 1, [[.5]] * 3, (Fraction(1, 2), 3))
    assert sample.tolist() == [[[2.]]]
    phi = geometry.phi_grid('Diamond', 8)
    # The selector keeps its 32-bit conversion: 2**32 selects the voxel area.
    np.testing.assert_array_equal(geometry.area_sides(phi, .3, 0., 1e-3, 8, 1., mc=2**32),
                                  geometry.area_sides(phi, .3, 0., 1e-3, 8, 1., mc=0))
    assert type(geometry.wall_thickness(phi, .3, 0., 1e-3, 8, 1.)) is np.float64
    assert type(geometry.wall_from_sides(.7, 1000., 2000.)) is np.float64


def test_module_counts_accept_only_exact_integers(geometry):
    module, out = geometry._module(), np.empty(4)
    assert module.grid_aligned(4, [0., 1.], out)[0] == 0
    for value in (True, np.int64(4), 4.):
        with pytest.raises(TypeError):
            module.grid_aligned(value, [0., 1.], out)
    assert module.grid_suggest([1., 1., 1.], 1., 64, (1, 1, 1))[0] == 0
    for budget, minimum in ((True, (1, 1, 1)), (64, (True, 1, 1))):
        with pytest.raises(TypeError):
            module.grid_suggest([1., 1., 1.], 1., budget, minimum)
    window = (.5, .4, .5, .2)
    assert module.grid_port_edges([1., 1., 1.], [(1, True, (window, window))], 1)[0] == 0
    with pytest.raises(TypeError):
        module.grid_port_edges([1., 1., 1.], [(True, True, (window, window))], 1)


def test_lattice_request_rejects_boolean_fields(lattice_request):
    with pytest.raises(TypeError, match='native numeric input does not accept bool'):
        replace(lattice_request, delta=np.bool_(True))


def test_import_and_archived_result_read_need_no_geometry_library(tmp_path):
    from tm1.data_types.field_result import FieldResult
    from tm1.file_io.result_io import save_result

    grid = dict(dimension=2, length_unit='m', axis_order=('x', 'y'),
                dx=np.array([.1]), dy=np.array([.2]),
                x_edges=np.array([0., .1]), y_edges=np.array([0., .2]))
    result = FieldResult('archived-geometry', 'case', 'cpp', grid=grid,
        fields={'Ta': np.array([[310.]])},
        field_metadata={'Ta': dict(unit='K', axes=('x', 'y'), location='cell', state='raw last return')},
        run_status={'execution': 'completed', 'converged': False}, metadata={'dimension': 2})
    path = save_result(result, tmp_path / 'archived.h5')
    environment = dict(os.environ, TPMSHX_GEOMETRY_EXTENSION=str(tmp_path / 'missing-geometry'))
    child = subprocess.run([sys.executable, '-c', r'''
import ctypes
import sys
import h5py
import numpy

def forbidden(*args, **kwargs):
    raise AssertionError('an offline import or read attempted CDLL loading')
ctypes.CDLL = forbidden
from tm1.cpp_interface import _native_geometry as native
from tm1.file_io.result_io import load_result
from tm1.postprocess.api import evaluate
result = load_result(sys.argv[1])
assert result.result_id == 'archived-geometry' and result.fields['Ta'][0, 0] == 310.
assert result.run_status['converged'] is False
assert 'tm1.cpp_interface._tm1_geometry' not in sys.modules
assert native._cached_index.cache_info().currsize == 0
assert native._cached_phi.cache_info().currsize == 0
for prefix in ('tm1.solvers', 'tm1.preprocess', 'CoolProp', 'PySide6'):
    assert not any(name == prefix or name.startswith(prefix + '.') for name in sys.modules), prefix
try:
    native.phi_grid('Gyroid', 8)
except FileNotFoundError as error:
    assert 'missing-geometry' in str(error)
else:
    raise AssertionError('a geometry call ignored its missing selected library')
''', str(path)], cwd=ROOT, env=environment, capture_output=True, text=True, timeout=30)
    assert child.returncode == 0, child.stderr
