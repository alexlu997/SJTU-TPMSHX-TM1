"""Native offset geometry and retained research checks use frozen references."""
from unittest.mock import patch

import numpy as np
import pytest

from tm1.physical_models.asym_geometry import (
    eps_sides, a0_sides, a0_sides_mc, dh_from_sides, dh_sides,
    wall_thickness, wall_thickness_from_sides,
)
from tm1.development.runs.tools.asym_geometry_research import (
    a0_sides_richardson, percolates_z, find_delta_max,
)
from tm1.physical_models.tpms_geometry import _phi_grid, compute_geometry, _C_from_tL, signed_wall_grid

N = 64  # 测试用小网格（快）


@pytest.mark.parametrize('topology', ['Diamond', 'Gyroid'])
def test_signed_wall_limits_belong_to_the_solid(topology):
    cell, wall = 7., .6
    shape = (8, 7, 6)
    C = _C_from_tL(topology, wall / cell)
    for delta, limit in ((C, 'lower'), (-C, 'upper')):
        samples, reason = signed_wall_grid(topology, cell, (9., 7., 3.), shape, wall, delta)
        assert reason is None
        phi = samples['phi']
        assert phi[0, 0, 0] == samples[limit][0, 0, 0] == 0.
        fluid_a = phi < samples['lower']
        fluid_b = phi > samples['upper']
        assert not fluid_a[0, 0, 0] and not fluid_b[0, 0, 0]
        assert (fluid_a.mean(), fluid_b.mean()) == eps_sides(phi, C, delta)[:2]


@pytest.mark.parametrize('area_a, area_b, expected', [
    (0., 500., (0., .0016)),
    (800., 0., (.002, 0.)),
    (0., 0., (0., 0.)),
])
def test_diameter_without_an_interface_is_zero(area_a, area_b, expected):
    assert dh_from_sides(.4, .2, area_a, area_b) == pytest.approx(expected)


@pytest.mark.parametrize('mc, expected', [
    (False, (.0024753505291005297, .0014094884488448846)),
    (True, (.002645383823562101, .001475598019130115)),
])
def test_diameter_keeps_voxel_and_mc_results(mc, expected):
    # Values were recorded at 179a6a9b before area reuse.
    result = dh_sides(_phi_grid('Diamond', 32), .38, .3, .005, 32, mc=mc)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize('topology, targets, expected', [
    ('Diamond', (.7002, .2002), dict(C=.12158021965627117, delta=.6015525534669689,
        eps_A=.7001953125, eps_B=.2001953125, solid=.099609375,
        A0_A=653.2823146278699, A0_B=561.9654316139977,
        Dh_A=.004287244866861906, Dh_B=.001424965318062553)),
    ('Gyroid', (.6997, .2002), dict(C=.1428119741100078, delta=.7750127407390837,
        eps_A=.69970703125, eps_B=.2001953125, solid=.10009765625,
        A0_A=521.1467874159122, A0_B=442.33962367034786,
        Dh_A=.005370517851367538, Dh_B=.0018103312639176534)),
])
def test_target_scan_reuses_area_and_keeps_results(monkeypatch, topology, targets, expected):
    from tm1.development.runs.diagnostics import asym_target_scan

    # Values were recorded at 179a6a9b before area reuse.
    # Quantiles lie between distinct field values to avoid platform-dependent ties.
    monkeypatch.setattr(asym_target_scan, 'N', 32)
    with patch.object(asym_target_scan, 'a0_sides_mc', wraps=a0_sides_mc) as areas:
        result = asym_target_scan.solve_target(_phi_grid(topology, 32), *targets, .005)
    assert areas.call_count == 1
    assert set(result) == set(expected) | {'pA', 'pB'}
    assert result['pA'] is result['pB'] is True
    assert {key: result[key] for key in expected} == pytest.approx(expected)


@pytest.mark.parametrize('porosity, area_a, area_b, expected', [
    (.7, 1000., 2000., .0002),
    (.7, 1000., 0., .0006),
    (.7, 0., 0., 0.),
    (.7, -1000., 0., 0.),
    (1., 1000., 2000., 0.),
])
def test_mean_wall_thickness_from_sides(porosity, area_a, area_b, expected):
    assert wall_thickness_from_sides(porosity, area_a, area_b) == pytest.approx(expected)


@pytest.mark.parametrize('topology', ['Diamond', 'Gyroid'])
def test_offset_scan_samples_geometry_once(monkeypatch, topology):
    from tm1.physical_models import asym_geometry as geometry
    from tm1.development.runs.diagnostics import asym_geometry_scan as scan

    monkeypatch.setattr(scan, 'N', 16)
    with patch.object(geometry, 'eps_sides', wraps=eps_sides) as pores, \
            patch.object(geometry, 'a0_sides', wraps=a0_sides) as areas:
        monkeypatch.setattr(scan, 'eps_sides', pores)
        monkeypatch.setattr(scan, 'a0_sides', areas)
        rows, dmax = scan.scan_one(topology, 5., .4)
    assert len(rows) == 41
    assert pores.call_count == areas.call_count == len(rows)
    phi = _phi_grid(topology, scan.N)
    C = _C_from_tL(topology, .4 / 5.)
    assert dmax == find_delta_max(phi, C)
    for row in rows:
        args = (phi, C, row['delta'], .005, scan.N)
        expected = (*dh_sides(*args), wall_thickness(*args) * 1000.)
        assert (row['Dh_A'], row['Dh_B'], row['t_phys_mm']) == expected


def test_eps_sides_delta0_splits_evenly():
    phi = _phi_grid('Gyroid', N)
    C = 0.5
    eps_A, eps_B, eps = eps_sides(phi, C, delta=0.0)
    assert eps_A == pytest.approx(eps_B, rel=1e-9)      # 对称 → 均分
    assert eps == pytest.approx(eps_A + eps_B, rel=1e-12)


def test_eps_sides_positive_delta_grows_A():
    phi = _phi_grid('Gyroid', N)
    C = 0.5
    eps_A0, eps_B0, _ = eps_sides(phi, C, 0.0)
    eps_A1, eps_B1, eps1 = eps_sides(phi, C, 0.3)
    assert eps_A1 > eps_A0      # δ>0 → 得益侧 A 增大
    assert eps_B1 < eps_B0      # 挤压侧 B 减小


def test_eps_total_conserved_to_second_order():
    # ε(δ) 应在 δ=0 驻点：小 δ 漂移 << δ 本身
    phi = _phi_grid('Gyroid', N)
    C = 0.5
    _, _, e0 = eps_sides(phi, C, 0.0)
    _, _, e1 = eps_sides(phi, C, 0.1)
    assert abs(e1 - e0) / e0 < 0.02     # O(δ²) 微漂，<2%


def test_a0_sides_delta0_matches_compute_geometry():
    """δ=0 硬锚：per-side A0 必复现 compute_geometry 的单侧 A_0。"""
    L_mm, t_mm, Nf = 5.0, 0.4, 128
    phi = _phi_grid('Gyroid', Nf)
    C = _C_from_tL('Gyroid', t_mm / L_mm)
    L_m = L_mm / 1000.0
    A0_A, A0_B = a0_sides(phi, C, 0.0, L_m, Nf)
    ref = compute_geometry('Gyroid', L_mm, t_mm, Nf)['A_0']
    assert A0_A == pytest.approx(A0_B, rel=2e-2)        # 对称 → 两侧相等
    assert A0_A == pytest.approx(ref, rel=2e-2)         # 退化锚：== 单侧 A_0


def test_dh_sides_delta0_matches_compute_geometry():
    """δ=0 硬锚：per-side D_h 必复现 compute_geometry 的 D_h。"""
    L_mm, t_mm, Nf = 5.0, 0.4, 128
    phi = _phi_grid('Gyroid', Nf)
    C = _C_from_tL('Gyroid', t_mm / L_mm)
    L_m = L_mm / 1000.0
    Dh_A, Dh_B = dh_sides(phi, C, 0.0, L_m, Nf)
    ref = compute_geometry('Gyroid', L_mm, t_mm, Nf)['D_h']
    assert Dh_A == pytest.approx(ref, rel=3e-2)


def test_percolates_z_delta0_both_sides_open():
    """δ=0 两侧空腔都沿流向贯穿（双连通 sheet 拓扑）。"""
    phi = _phi_grid('Gyroid', N)
    C = 0.5
    assert percolates_z(phi < -C) is True
    assert percolates_z(phi > C) is True


def test_percolates_z_solid_block_is_false():
    """全固体 → 无通道 → 不贯穿。"""
    block = np.zeros((8, 8, 8), dtype=bool)
    assert percolates_z(block) is False


def test_wall_thickness_delta0_positive_subcell():
    """壁厚为正且薄于胞元。"""
    Nf = 128
    phi = _phi_grid('Gyroid', Nf)
    C = _C_from_tL('Gyroid', 0.4 / 5.0)
    L_m = 0.005
    t = wall_thickness(phi, C, 0.0, L_m, Nf)
    assert 0.0 < t < L_m


def test_find_delta_max_returns_positive_band():
    """δ=0 周围存在可行偏移带（壁=2C 常数，δ_max 纯连通极限）。"""
    phi = _phi_grid('Gyroid', N)
    C = 0.5
    dmax = find_delta_max(phi, C)
    assert dmax > 0.0


def test_a0_sides_mc_delta0_symmetric_and_near_voxel():
    """marching-cubes A0：δ=0 两侧相等，且与 voxel 版同量级（精确 vs 标定近似）。"""
    L_mm, t_mm, Nf = 5.0, 0.4, 128
    phi = _phi_grid('Gyroid', Nf)
    C = _C_from_tL('Gyroid', t_mm / L_mm)
    L_m = L_mm / 1000.0
    A0_A, A0_B = a0_sides_mc(phi, C, 0.0, L_m, Nf)
    assert A0_A == pytest.approx(A0_B, rel=0.05)        # 对称
    vox_A, _ = a0_sides(phi, C, 0.0, L_m, Nf)
    assert A0_A == pytest.approx(vox_A, rel=0.20)       # 与 voxel 同量级
    assert A0_A > 0


@pytest.mark.slow  # The area reference uses a 256³ grid.
def test_a0_richardson_thin_side_beats_coarse():
    """极端 δ：Richardson 3-网格外推消薄侧网格分辨率偏差。

    marching-cubes 薄通道面积从下方慢收敛；单网格 N=128 挤压侧 A0_B 低 ~3%。
    Richardson(96,144,216) 应 (1) 向上外推 > 最细网格，(2) 比 coarse mc 更接近
    高 N 参考，(3) 落在近收敛参考 <3%。
    """
    tp, L_mm, t_mm = 'Diamond', 5.0, 0.4
    L_m = L_mm / 1000.0
    C = _C_from_tL(tp, t_mm / L_mm)
    phi = _phi_grid(tp, 256)
    step = max(float(phi.max()), -float(phi.min())) / 200
    # Step 88 was the last connected step of the 256³ scan at 09a3daa3.
    # Add the steps in scan order to keep the same floating-point offset.
    dmax = 0.0
    for _ in range(88):
        dmax += step
    assert percolates_z(phi < dmax - C)
    assert percolates_z(phi > dmax + C)
    assert not percolates_z(phi > (dmax + step) + C)
    delta = 0.9 * dmax                                   # 近极限 → 薄侧最薄
    _, richB = a0_sides_richardson(tp, C, delta, L_m, Ns=(96, 144, 216))
    _, mc128B = a0_sides_mc(_phi_grid(tp, 128), C, delta, L_m, 128)
    _, mc216B = a0_sides_mc(_phi_grid(tp, 216), C, delta, L_m, 216)
    _, refB = a0_sides_mc(phi, C, delta, L_m, 256)
    assert richB > mc216B                                # 从下方外推 → 高于最细
    assert abs(richB - refB) < abs(mc128B - refB)        # 比 coarse mc 更接近参考
    assert abs(richB - refB) / refB < 0.03               # 与近收敛参考 <3%


def test_a0_richardson_delta0_near_mc():
    """对称 δ=0：曲面良分辨 → Richardson ≈ 单网格 mc（修正小）。"""
    tp, L_mm, t_mm = 'Diamond', 5.0, 0.4
    L_m = L_mm / 1000.0
    C = _C_from_tL(tp, t_mm / L_mm)
    richA, _ = a0_sides_richardson(tp, C, 0.0, L_m, Ns=(96, 144, 216))
    mcA, _ = a0_sides_mc(_phi_grid(tp, 144), C, 0.0, L_m, 144)
    assert richA == pytest.approx(mcA, rel=0.05)
