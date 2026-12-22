from __future__ import annotations

import pytest

from tm1.applications.design.cases import DesignCase
from tm1.applications.design.multi_fidelity import (
    MULTI_FIDELITY_FORMAT,
    multi_fidelity_design,
    resize_candidate_coarse_3d,
)
from tm1.applications.design.sizing import Design


def _air_water_case() -> DesignCase:
    return DesignCase(
        case=1,
        hot_fluid='air',
        cold_fluid='water',
        mdot_h=0.015,
        mdot_c=0.15,
        T_in_h=380.0,
        T_in_c=300.0,
        P_in_h=101325.0,
        P_in_c=200000.0,
        Q=450.0,
        dT=None,
        dPlim_h=0.08,
        dPlim_c=0.05,
    )


def test_shanghai_grid_plan_keeps_counts_and_uniform_spacing():
    import numpy as np
    from tm1.applications.design.verify_3d import select_verification_grids
    from tm1.preprocess.api import prepare_case
    from tests.python.support.cases_3d import air_air_config

    config = air_air_config()
    lengths = (config.geometry.L_dom_m, config.geometry.H_dom_m, config.geometry.Lz_m)
    plan = select_verification_grids(*lengths, .0034, port_template_kind='shanghai_staggered')
    assert plan['coarse_grid'] == (92, 14, 10)
    assert plan['fine_grid'] == (156, 26, 18)
    for level in ('coarse_grid', 'fine_grid'):
        counts = plan[level]
        config.solver.Nx, config.solver.Ny, config.solver.Nz = counts
        case = prepare_case(config, case_id=level)
        for axis, n, length in zip('xyz', counts, lengths):
            np.testing.assert_array_equal(case.grid['d' + axis], np.full(n, length / n))


def test_multi_fidelity_custom_partial_port_l0_l1():
    case = _air_water_case()
    custom_ports = {
        'kind': 'partial_template',
        'side_A': {'dir': 0, 'in_ctr_frac': 0.5, 'in_w_frac': 1.0, 'out_ctr_frac': 0.5, 'out_w_frac': 1.0},
        'side_B': {'dir': 2, 'in_ctr_frac': 0.25, 'in_w_frac': 0.30, 'out_ctr_frac': 0.75, 'out_w_frac': 0.30},
    }
    report = multi_fidelity_design(
        [case],
        port_template=custom_ports,
        mode='fixed',
        arrangement='cross',
        cell=('Gyroid', 7.0, 0.6),
        coarse_grid=(12, 12, 8),
        resize_iterations=2,
        fine_check=False,
    )
    assert report['format'] == MULTI_FIDELITY_FORMAT
    assert report['port_template']['kind'] == 'partial_template'
    assert report['l0_feasible_shortlist'] == 1
    assert len(report['l1_candidates']) == 1
    cand = report['l1_candidates'][0]
    assert cand['coarse_conditions'][0]['status'] == 'completed'
    assert cand['coarse_conditions'][0]['metrics']['Q_hot_W'] > 0.0
    assert cand['trace']
    assert report['timings_s']['l1_coarse_3d_s'] < 30.0


def test_resize_candidate_coarse_3d_expands_undersized_design():
    base = _air_water_case()
    tight_case = DesignCase(
        case=base.case,
        hot_fluid=base.hot_fluid,
        cold_fluid=base.cold_fluid,
        mdot_h=base.mdot_h,
        mdot_c=base.mdot_c,
        T_in_h=base.T_in_h,
        T_in_c=base.T_in_c,
        P_in_h=base.P_in_h,
        P_in_c=base.P_in_c,
        Q=1050.0,
        dT=None,
        dPlim_h=0.015,
        dPlim_c=0.05,
    )
    undersized = Design(
        feasible=True,
        topo='Gyroid',
        l=7.0,
        t=0.6,
        s=0.05,
        Lx=0.04,
        height=0.05,
        arrangement='cross',
        V=0.05 * 0.05 * 0.04,
        weight=0.1,
    )
    custom_ports = {
        'kind': 'partial_template',
        'side_B': {'dir': 2, 'in_ctr_frac': 0.25, 'in_w_frac': 0.25, 'out_ctr_frac': 0.75, 'out_w_frac': 0.25},
    }
    res = resize_candidate_coarse_3d(
        undersized,
        [tight_case],
        port_template=custom_ports,
        coarse_grid=(10, 10, 8),
        resize_iterations=2,
    )
    assert res['resized'] is True
    assert res['resize_steps'] >= 1
    assert res['design'].Lx > undersized.Lx
    assert res['design'].s > undersized.s
    assert len(res['trace']) >= 2
    assert res['trace'][-1]['worst_margin_norm'] > res['trace'][0]['worst_margin_norm']


def test_multi_fidelity_rejects_invalid_port_template():
    case = _air_water_case()
    with pytest.raises(ValueError, match='unsupported port_template'):
        multi_fidelity_design([case], port_template='nonexistent_ports', mode='fixed', cell=('Gyroid', 7.0, 0.6))
