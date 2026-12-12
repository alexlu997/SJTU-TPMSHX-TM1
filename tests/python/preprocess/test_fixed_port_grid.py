"""Check the explicit 3D fixed port grid independently of a flow solve."""
from dataclasses import replace
import json

import numpy as np
import pytest

from tm1.cpp_interface._native_preparation_3d import pack_input
from tm1.data_types.compute_config import ComputeConfig, PartialBCConfig
from tm1.data_types.portable_data import mutable_data
from tm1.file_io.case_io import load_case, save_case
from tm1.preprocess import api, preflight
from tm1.solvers.full_3d import validate_saved_case
from tests.python.cases_3d import air_air_config


def _config(cells=(2, 12, 24, 12, 2), ny=24, nz=9, lengths=(.182, .042, .042)):
    cfg = air_air_config()
    cfg.flags.fixed_port_x_cells = cells
    cfg.extrap.allow = True
    cfg.solver.Nx, cfg.solver.Ny, cfg.solver.Nz = sum(cells), ny, nz
    cfg.geometry.L_dom_m, cfg.geometry.H_dom_m, cfg.geometry.Lz_m = lengths
    cfg.bc_A = PartialBCConfig(dir=0)
    length = lengths[0]
    cfg.bc_B = PartialBCConfig(dir=3, in_ctr=length * (154/182), out_ctr=length * (28/182),
                               in_w=length * .23, out_w=length * .23)
    return cfg


def test_only_explicit_input_selects_the_grid():
    cfg = air_air_config()

    def packed():
        source, errors = pack_input(cfg, None, lambda fluid: fluid.u_mps, 2000000)
        assert not errors
        return source.base

    for refine in (False, True):
        cfg.flags.port_wall_refine = refine
        assert cfg.to_dict()['flags'] == dict(port_wall_refine=refine, variable_rho_cp=True, temp_unit='K')
        assert len(packed()) == 13 and packed()[3] is refine
    cfg.flags.port_wall_refine = False
    cfg.flags.fixed_port_x_cells = (2, 3, 5, 3, 2)
    assert packed()[13] == cfg.flags.fixed_port_x_cells
    assert ComputeConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    cfg.flags.port_wall_refine = True
    with pytest.raises(ValueError, match='port_wall_refine'):
        api.prepare_inlet_mass_capacities(cfg)
    assert preflight.preflight_config(cfg).errors
    cfg.flags.port_wall_refine = False
    cfg.solver.Nz = 1
    with pytest.raises(ValueError, match='requires 3D'):
        cfg.validate()


@pytest.mark.parametrize('bad', [(), (2, 24, 24, 2), (2, 12, 24, 12, 3),
                                 (1, 13, 24, 12, 2), (True, 13, 24, 12, 2), (2., 12, 24, 12, 2)])
def test_invalid_segments_are_not_normalized(bad):
    doc = _config().to_dict()
    doc['flags']['fixed_port_x_cells'] = bad
    with pytest.raises(ValueError, match='fixed_port_x_cells'):
        ComputeConfig.from_dict(doc)


def _reference_wall(n, length, *, depth=False):
    layers = 56e-6 * 3.24**np.arange(4)
    count = max(n, 18) if depth else n
    bulk = np.full(count-8, (.042 - 2*layers.sum()) / (count-8))
    widths = np.r_[layers, bulk, layers[::-1]]
    if count != n:
        widths = np.diff(np.interp(np.linspace(0, count, n+1), np.arange(count+1), np.r_[0., widths.cumsum()]))
    return widths * (length/.042)


@pytest.mark.parametrize('cells, ny, nz, lengths', [
    ((2, 12, 24, 12, 2), 24, 9, (.182, .042, .042)),
    ((2, 11, 22, 11, 2), 22, 10, (1., .25, .25)),
    ((4, 22, 44, 22, 4), 40, 18, (1., .27, .23)),
    ((2, 2, 2, 2, 2), 10, 9, (.24, .036, .056)),
])
def test_port_edges_move_without_reallocation(monkeypatch, cells, ny, nz, lengths):
    cfg = _config(cells, ny, nz, lengths)
    length, height, depth = lengths
    observed = []
    build = preflight.build_fixed_port_grid

    def capture(*args):
        observed.append(build(*args))
        return observed[-1]

    monkeypatch.setattr(preflight, 'build_fixed_port_grid', capture)
    for fraction in (.18, 5/26 - 1e-7, 5/26 + 1e-7, .28):
        width = length*fraction
        cfg.bc_B.in_w = cfg.bc_B.out_w = width
        report = preflight.preflight_config(cfg)
        assert not report.errors
        case = api.prepare_case(cfg, case_id='moving')
        dx, dy, dz = (case.grid['d'+a] for a in 'xyz')
        for axis, widths, span in zip(observed[-1], (dx, dy, dz), lengths):
            np.testing.assert_array_equal(axis, widths)
            assert widths.min() > 0.
            assert widths.sum() == pytest.approx(span, rel=1e-12, abs=0.)
        edges = np.array([0., cfg.bc_B.out_ctr-width/2, cfg.bc_B.out_ctr+width/2,
                          cfg.bc_B.in_ctr-width/2, cfg.bc_B.in_ctr+width/2, length])
        np.testing.assert_allclose(np.cumsum(dx)[np.cumsum(cells)-1], edges[1:], rtol=1e-12, atol=0.)
        np.testing.assert_allclose(dx, np.repeat(np.diff(edges)/cells, cells), rtol=1e-12, atol=0.)
        np.testing.assert_allclose(dy, _reference_wall(ny, height), rtol=1e-12, atol=0.)
        np.testing.assert_allclose(dz, _reference_wall(nz, depth, depth=True), rtol=1e-12, atol=0.)
        for name, segment in [('inlet', 3), ('outlet', 1)]:
            opening = case.parameters['prepared']['openings']['B'][name]
            expected = np.zeros((sum(cells), nz))
            expected[sum(cells[:segment]):sum(cells[:segment+1])] = 1.
            np.testing.assert_allclose(opening, expected, rtol=0., atol=1e-12)
            assert dx @ opening @ dz == pytest.approx(width*depth, rel=1e-12, abs=0.)


@pytest.mark.parametrize('direction', range(6))
def test_fixed_flow_uses_the_actual_inlet(direction):
    cfg = _config(lengths=(.182, .052, .037))
    if direction < 2:
        cfg.bc_A.dir = direction
    else:
        cfg.bc_A.dir = 1
        cfg.bc_B.dir = direction
    caps = api.prepare_inlet_mass_capacities(cfg)
    case = api.prepare_fixed_mass_flow_case(
        cfg, mass_flow_A_kg_s=.01, mass_flow_B_kg_s=.017, case_id='directions')
    for side, target in (('A', .01), ('B', .017)):
        port = getattr(cfg, 'bc_'+side)
        axis = port.dir//2
        face = np.take(case.design_fields['eps_'+side], -1 if port.dir % 2 else 0, axis=axis)
        prepared = case.parameters['prepared']
        rho = prepared['properties'][side]['rho']
        opening = prepared['openings'][side]['inlet']
        d1, d2 = [case.grid['d'+a] for i, a in enumerate('xyz') if i != axis]
        area = np.outer(d1, d2)
        assert np.count_nonzero((opening > .5).any(axis=0)) >= 2
        assert np.count_nonzero((opening > .5).any(axis=1)) >= 2
        expected_area = .052*.037 if side == 'A' else port.in_w*(.037 if axis == 1 else .052)
        assert np.sum(opening*area) == pytest.approx(expected_area, rel=1e-12, abs=0.)
        capacity = rho*np.sum(face*opening*area)
        assert caps[side] == pytest.approx(capacity, rel=1e-12, abs=0.)
        assert capacity*case.parameters['u_'+side] == pytest.approx(target, rel=1e-12, abs=0.)


def test_saved_grid_and_reprepared_input_agree(tmp_path):
    cfg = _config(nz=10)
    cfg.fluid_A.mass_flow_kg_s, cfg.fluid_B.mass_flow_kg_s = .01, .017
    case = api.prepare_case(cfg, case_id='original')
    path = tmp_path / 'fixed.yaml'
    save_case(case, path)
    saved = load_case(path)
    # A saved volume already has the widths and masks. It needs no grid selection.
    shape, *_ = validate_saved_case(replace(saved, config_snapshot={}))
    assert shape == (52, 24, 10)
    snapshot = mutable_data(saved.config_snapshot)
    assert snapshot['flags']['fixed_port_x_cells'] == list(cfg.flags.fixed_port_x_cells)
    replay = api.prepare_case(ComputeConfig.from_dict(snapshot), case_id='replay')
    for other in (saved, replay):
        assert tuple(other.parameters['fixed_port_x_cells']) == cfg.flags.fixed_port_x_cells
        assert other.parameters['port_wall_refine'] is False
        for key in ('dx', 'dy', 'dz', 'x_edges', 'y_edges', 'z_edges'):
            np.testing.assert_array_equal(case.grid[key], other.grid[key])
        for side in 'AB':
            assert other.parameters['u_'+side] == case.parameters['u_'+side]
            for end in ('inlet', 'outlet'):
                np.testing.assert_array_equal(case.parameters['prepared']['openings'][side][end],
                                              other.parameters['prepared']['openings'][side][end])


@pytest.mark.parametrize('changes', [
    dict(in_ctr=.08, out_ctr=.08), dict(in_ctr=.08, out_ctr=.07),
    dict(in_ctr=.09, out_ctr=.05, in_w=.04, out_w=.04),
    dict(in_ctr=.09, out_ctr=.05, in_w=.04, out_w=.039999999),
    dict(out_ctr=.02, out_w=.04), dict(out_ctr=.02000001, out_w=.04),
    dict(in_w=0., out_w=0.), dict(in_z_ctr=.021, in_z_w=.04199999),
])
def test_invalid_windows_never_select_another_grid(changes):
    cfg = _config()
    cfg.bc_B = replace(cfg.bc_B, **changes)
    report = preflight.preflight_config(cfg)
    assert report.errors and not any('Effective grid' in line for line in report.info)
    with pytest.raises(ValueError, match='fixed'):
        api.prepare_inlet_mass_capacities(cfg)


@pytest.mark.parametrize('ny,nz,limit', [(9, 9, 1000000), (24, 8, 1000000), (24, 9, 52*24*9-1)])
def test_counts_and_cap_apply_in_preflight_and_preparation(monkeypatch, ny, nz, limit):
    cfg = _config(ny=ny, nz=nz)
    monkeypatch.setenv('TPMSHX_MAX_CELLS_3D', str(limit))
    assert preflight.preflight_config(cfg).errors
    with pytest.raises(ValueError, match='cells|cell cap'):
        api.prepare_case(cfg, case_id='invalid')


def test_parametric_screen_uses_prepared_widths_and_distinguishes_moving_edges():
    from tm1.applications.optimization.parametric_space import build_parametric_space

    cfg = _config(cells=(4, 8, 16, 8, 4), lengths=(.25, .042, .042))
    template = dict(kind='partial_template', side_B=dict(
        dir=3, in_ctr_frac=.75, out_ctr_frac=.25, in_w_frac=.125, out_w_frac=.125))
    space = build_parametric_space(
        [('C1', cfg, .01, .003)], variables=('L_dom_m', 'w_frac'),
        bounds=((.2, .3), (.125, .25)), port_template=template)
    assert space.to_dict()['fixed_port_x_cells'] == [4, 8, 16, 8, 4]
    observations = []
    masks = []
    for w in (.125, .25):
        point = [.25, w]
        check = space.check_analytic_feasibility(point, observed_port_masks=observations)
        assert check['feasible'], check['reasons']
        observations.append((check['port_fraction_state'], check['port_mask_signature']))
        name, config, ma, mb = space.build_condition_configs(point)[0]
        case = api.prepare_fixed_mass_flow_case(config, mass_flow_A_kg_s=ma, mass_flow_B_kg_s=mb, case_id=name)
        for side in 'AB':
            assert check['inlet_speeds_mps'][name][side] == case.parameters['u_'+side]
        opening = case.parameters['prepared']['openings']['B']
        masks.append(opening)
        for end in ('inlet', 'outlet'):
            span = np.count_nonzero(np.any(opening[end] > 0., axis=1))
            assert span == check['port_mask_spans']['B'][end+'_cells'] == 8
    for end in ('inlet', 'outlet'):
        np.testing.assert_array_equal(masks[0][end], masks[1][end])
    comparison = space.check_port_mask_degeneration([.25, .125], [.25, .25])
    assert comparison['same_support'] and comparison['ports_differ'] and not comparison['degenerate']
