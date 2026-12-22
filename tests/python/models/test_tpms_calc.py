from __future__ import annotations

import warnings

import numpy as np
import pytest
from tests.python.support.water_nu_reference import nu_water_gyroid_yan6

from tm1.physical_models.tpms_calc import (
    air_density, air_viscosity, air_cp,
    water_density, water_viscosity, water_cp, water_conductivity,
    geometry, adaptive_grid, compute,
    validate_fluid_type,
)

def test_air_density_ideal_gas_exact_at_273K():
    rho = air_density(273.15)
    assert 1.28 <= rho <= 1.31, f"ρ_air(273K) = {rho} not in textbook band"

def test_air_density_inverse_T():
    assert air_density(300.0) > air_density(400.0)
    assert air_density(400.0) > air_density(500.0)

def test_air_density_pressure_scaling():
    r1 = air_density(300.0, P_Pa=101325.0)
    r2 = air_density(300.0, P_Pa=2 * 101325.0)
    assert abs(r2 / r1 - 2.0) < 1e-6

def test_air_density_array_input():
    Ts = np.array([300.0, 400.0, 500.0])
    rhos = air_density(Ts)
    assert rhos.shape == (3,)
    assert np.all(rhos > 0) and np.all(np.diff(rhos) < 0)

def test_air_viscosity_monotonic_increase_with_T():
    assert air_viscosity(250.0) < air_viscosity(300.0) < air_viscosity(400.0)

def test_air_viscosity_at_300K_band():
    mu = air_viscosity(300.0)
    assert 1.80e-5 <= mu <= 1.90e-5

def test_air_cp_at_300K_band():
    cp = air_cp(300.0)
    assert 1000.0 <= cp <= 1020.0

def test_water_density_at_293K_band():
    rho = water_density(293.15)
    assert 996.0 <= rho <= 1000.0

def test_water_viscosity_at_293K_band():
    mu = water_viscosity(293.15)
    assert 0.95e-3 <= mu <= 1.05e-3

def test_water_viscosity_decreases_with_T():
    assert water_viscosity(280.0) > water_viscosity(320.0) > water_viscosity(360.0)

def test_water_cp_constant():
    assert water_cp(290.0) == pytest.approx(4182.0)
    assert water_cp(350.0) == pytest.approx(4182.0)

def test_water_conductivity_increases_with_T():
    assert water_conductivity(300.0) < water_conductivity(340.0)

def test_nu_water_gyroid_yan6_form():
    Re, Pr = 1000.0, 7.0
    nu = nu_water_gyroid_yan6(Re, Pr)
    expected = 0.471 * Re ** 0.627 * Pr ** (1.0 / 3.0)
    assert nu == pytest.approx(expected, rel=1e-6)

def test_nu_water_gyroid_yan6_monotonic_in_Re():
    assert nu_water_gyroid_yan6(500.0, 7.0) < nu_water_gyroid_yan6(2000.0, 7.0)

def test_geometry_diamond_returns_expected_keys():
    g = geometry('Diamond', 6.0, 0.4, 16.0)
    expected = {'epsilon', 'epsilon_A', 'epsilon_B', 'A_0', 'D_h', 'K_ss'}
    assert expected.issubset(set(g.keys()))

def test_geometry_epsilon_A_B_split_evenly():
    g = geometry('Diamond', 6.0, 0.4, 16.0)
    assert g['epsilon_A'] == pytest.approx(g['epsilon'] / 2.0, rel=1e-6)
    assert g['epsilon_B'] == pytest.approx(g['epsilon'] / 2.0, rel=1e-6)

def test_geometry_thicker_walls_lower_epsilon():
    g_thin = geometry('Diamond', 6.0, 0.3, 16.0)
    g_thick = geometry('Diamond', 6.0, 0.5, 16.0)
    assert g_thick['epsilon'] < g_thin['epsilon']

def test_geometry_K_ss_scales_with_k_s():
    g1 = geometry('Diamond', 6.0, 0.4, 16.0)
    g2 = geometry('Diamond', 6.0, 0.4, 32.0)
    assert g2['K_ss'] == pytest.approx(2.0 * g1['K_ss'], rel=1e-6)

def test_adaptive_grid_returns_tuple_of_two_ints():
    Nx, Ny = adaptive_grid(0.1, 0.05, 0.001, alpha=0.4)
    assert isinstance(Nx, int) and isinstance(Ny, int)
    assert Nx > 0 and Ny > 0

def test_adaptive_grid_finer_alpha_more_cells():
    Nx_coarse, _ = adaptive_grid(0.1, 0.05, 0.001, alpha=0.8)
    Nx_fine, _ = adaptive_grid(0.1, 0.05, 0.001, alpha=0.2)
    assert Nx_fine > Nx_coarse

def test_compute_returns_geometry_keys_plus_more():
    res = compute('Diamond', 6.0, 0.4, 5.0, 350.0, 101325.0, 16.0)
    g_keys = set(geometry('Diamond', 6.0, 0.4, 16.0).keys())
    res_keys = set(res.keys())
    assert g_keys.issubset(res_keys)
    assert {'Re', 'Nu', 'H_sf', 'K_ff'} <= res_keys

def test_compute_caches_repeated_call():
    compute.cache_clear()
    a = compute('Diamond', 6.0, 0.4, 5.0, 350.0, 101325.0, 16.0)
    misses_after_first = compute.cache_info().misses
    b = compute('Diamond', 6.0, 0.4, 5.0, 350.0, 101325.0, 16.0)
    assert compute.cache_info().misses == misses_after_first  # cache HIT
    assert compute.cache_info().hits >= 1
    assert a is not b          # poison guard: copies, not the same object
    assert a == b              # same values
    c = compute('Diamond', 6.0, 0.4, 5.0, 350.0, 101325.0, 32.0)
    assert c == {**a, 'K_ss': 2.0 * a['K_ss']}
    assert compute.cache_info().misses == misses_after_first

def test_compute_water_in_range_no_air_window_warning():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        compute('Diamond', 6.0, 0.4, 5.0, 320.0, 300000.0, 16.0,
                fluid_type='water')
    assert not any('[400, 16000]' in str(x.message) for x in w), \
        'water case mis-warned against the AIR Re window'

def test_compute_air_out_of_range_still_warns():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        compute('Diamond', 6.0, 0.4, 0.5, 355.0, 101325.0, 16.0,
                fluid_type='air')
    assert any('outside the validated range' in str(x.message) for x in w)

def test_validate_fluid_type_unknown_raises():
    with pytest.raises((NotImplementedError, ValueError)):
        validate_fluid_type('helium', 'A')

def test_reynolds_notice_rejects_unknown_fluid():
    from tm1.physical_models.tpms_calc import _reynolds_notice

    with pytest.raises(ValueError, match='helium'):
        _reynolds_notice('Gyroid', 1000., 'helium')

@pytest.mark.parametrize('label,canonical', [('AIR', 'air'), (' Water ', 'water')])
@pytest.mark.parametrize('collect', [False, True])
def test_compute_accepts_registered_spelling_with_empty_cache(label, canonical, collect):
    from tm1.run_control.run_warnings import warning_scope

    def cold_call(fluid):
        compute.cache_clear()
        records = {} if collect else None
        with warning_scope(records), warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter('always')
            result = compute('Diamond', 6., .4, 5., 320., 300000., 16., fluid_type=fluid)
        assert not any('outside the validated range' in str(item.message) for item in notices)
        return result, records

    assert cold_call(label) == cold_call(canonical)

@pytest.mark.parametrize('collect', [False, True])
def test_compute_rejects_unknown_fluid_with_empty_cache(collect):
    from tm1.run_control.run_warnings import warning_scope

    compute.cache_clear()
    with warning_scope({} if collect else None), pytest.raises(ValueError, match='helium'):
        compute('Diamond', 6., .4, 5., 320., 300000., 16., fluid_type='helium')
