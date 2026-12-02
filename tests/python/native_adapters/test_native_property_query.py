"""Check public float64 scalar inlet-property queries and nanobind contracts."""
from contextlib import nullcontext
from dataclasses import replace
import warnings

import numpy as np
import pytest

from tests.python import df_reference, float64_oracle as oracle, property_reference as reference
from tm1.data_types.compute_config import Sco2NuConfig
from tm1.run_control.run_warnings import range_context, warning_scope
from tm1.physical_models import (
    co2_correlations, fluid_props, nu_correlations, tpms_calc, tpms_props,
)
from tm1.physical_models.tpms_geometry import compute_geometry


def _clear():
    tpms_calc.compute.cache_clear()
    compute_geometry.cache_clear()
    reference._range_warnings_emitted.clear()
    tpms_props._range_warnings_emitted.clear()
    for name in ('_EXTRAP_WARNED', '_WATER_NU_WARNED', '_SCO2_NU_WARNED'):
        getattr(nu_correlations, name).clear()


@pytest.fixture(autouse=True)
def isolated_cache_and_warning_state():
    _clear()
    yield
    _clear()


def _oracle_inlet(topology, cell_mm, wall_mm, speed, temperature, pressure, conductivity,
                  fluid='air', *, sco2_nu=None, co2_geometry=False):
    """Independent float64 combination built from pure formula oracles."""
    cell_f, wall_f = float(cell_mm), float(wall_mm)
    speed_f, temp_f, press_f = float(speed), float(temperature), float(pressure)
    if co2_geometry or fluid == 'co2':
        geom = co2_correlations.geometry(topology, cell_f, wall_f)
    else:
        geom = compute_geometry(topology, cell_f, wall_f)
    eps, eps_a, area, dh = float(geom['epsilon']), float(geom['epsilon_A']), float(geom['A_0']), float(geom['D_h'])
    dh_mm = dh * 1000.0
    selected = sco2_nu if fluid == 'sco2' and sco2_nu is not None and sco2_nu.mode == 'experimental' else None
    model = reference.fluid_model(fluid, sco2_nu=selected)
    rho = float(model.rho(temp_f, press_f))
    mu = float(model.mu(temp_f, press_f))
    k_f = float(model.k(temp_f, press_f))
    cp = float(model.cp(temp_f, press_f))
    pr = mu * cp / k_f
    re = rho * speed_f * dh / mu
    nu = float(oracle.call(model.nu, topology, re, eps_a, cell_f, dh_mm, pr))
    h_sf = nu * k_f / dh
    k_df, cf_df = df_reference.predict_K_cF(topology, cell_f, wall_f, eps_a)
    if fluid == 'co2':
        k_df, cf_df, _ = df_reference.apply_prepared_correction(
            k_df, cf_df, {'scale_K': 1. / 2.5, 'scale_F': 2.5})
    dp_per_l = float(df_reference.pressure_gradient(rho, mu, speed_f, k_df, cf_df))
    k_ff = eps_a * k_f
    return dict(
        epsilon=eps, epsilon_A=eps_a, epsilon_B=eps_a, A_0=area, D_h=dh,
        Re=re, Nu=nu, K_df=float(k_df), cF_df=float(cf_df), dP_per_L=dp_per_l,
        H_sf=h_sf, K_ff=k_ff, rho=rho, mu=mu, k_f=k_f, cp=cp, pr=pr,
    )


@pytest.mark.parametrize('topology', ['Diamond', 'Gyroid'])
@pytest.mark.parametrize('fluid', ['air', 'water', 'sco2', 'co2'])
@pytest.mark.parametrize('kind', [float, np.float32, np.float64])
@pytest.mark.parametrize('scoped', [False, True])
def test_complete_property_query_matches_float64_formulas(topology, fluid, kind, scoped):
    temperature, pressure = {'air': (380., 160000.), 'water': (320., 200000.),
                             'sco2': (480., 9000000.), 'co2': (300., 4500000.)}[fluid]
    args = (topology, kind(7.), kind(.5), kind(6.), kind(temperature), kind(pressure), kind(16.), fluid)
    with warnings.catch_warnings(), warning_scope({}) if scoped else nullcontext(None):
        warnings.simplefilter('ignore')
        actual = tpms_calc.compute(*args)
        expected = _oracle_inlet(*args)
    for key in ('epsilon', 'epsilon_A', 'epsilon_B', 'A_0', 'D_h', 'Re', 'Nu',
                'K_df', 'cF_df', 'dP_per_L', 'H_sf', 'K_ff', 'rho', 'mu', 'k_f'):
        assert actual[key] == pytest.approx(expected[key], rel=1e-13, abs=1e-15), key
    assert actual['K_ss'] > 0.


@pytest.mark.parametrize('fluid', ['air', 'water', 'sco2', 'co2'])
def test_cached_internal_cp_pr_and_source_records_match_formulas(fluid):
    temperature, pressure = (320., 200000.) if fluid == 'water' else (480., 9000000.)
    with warnings.catch_warnings(), warning_scope({}):
        warnings.simplefilter('ignore')
        cached = tpms_calc._compute_cached('Diamond', 7., .5, np.float32(6.), temperature, pressure, fluid)
        expected = _oracle_inlet('Diamond', 7., .5, 6., temperature, pressure, 16., fluid)
    values, records = cached
    assert isinstance(records, dict)
    assert cached.cp == pytest.approx(expected['cp'], rel=1e-13)
    assert cached.pr == pytest.approx(expected['pr'], rel=1e-13)
    assert values['Nu'] == pytest.approx(expected['Nu'], rel=1e-13)


@pytest.mark.parametrize('kind', [float, np.float32])
def test_cache_hits_keep_current_material_and_unpoisoned_copies(monkeypatch, kind):
    args = ('Gyroid', 7., .5, kind(6.), 380., 160000., kind(16.))
    with warning_scope({}):
        monkeypatch.delenv('TPMSHX_CHI_S', raising=False)
        first = tpms_calc.compute(*args)
        first_rho = first['rho']
        first['rho'] = -1.
        monkeypatch.setenv('TPMSHX_CHI_S', '.5')
        second = tpms_calc.compute(*args)
        monkeypatch.setenv('TPMSHX_CHI_S', '.7')
        third = tpms_calc.compute(*args)
    assert second['rho'] == first_rho
    assert third['K_ss'] > second['K_ss'] > 0.
    info = tpms_calc.compute.cache_info()
    assert (info.hits, info.misses, info.currsize) == (2, 1, 1)


def test_equal_scalar_keys_share_float64_cache_entry():
    with warning_scope({}):
        first = tpms_calc.compute('Diamond', 7., .5, np.float32(6.), 380., 160000., 16.)
        second = tpms_calc.compute('Diamond', 7., .5, 6., 380., 160000., 16.)
    assert first == second
    info = tpms_calc.compute.cache_info()
    assert (info.hits, info.misses, info.currsize) == (1, 1, 1)


@pytest.mark.parametrize('co2_geometry', [False, True])
def test_co2_geometry_and_drag_follow_the_registered_fluid(monkeypatch, co2_geometry):
    args = ('Gyroid', 7., .6, 2., 350., 800000., 16.)
    monkeypatch.setitem(fluid_props.FLUIDS, 'carbon dioxide', fluid_props.get('co2'))
    with warning_scope({}):
        expected = tpms_calc.compute(*args, fluid_type='co2', co2_geometry=co2_geometry)
        assert expected['dP_per_L'] == pytest.approx(26285.873924157153, rel=2e-12)
        for spelling in ('CO2', ' Co2 ', 'carbon dioxide'):
            tpms_calc.compute.cache_clear()
            assert tpms_calc.compute(*args, fluid_type=spelling, co2_geometry=co2_geometry) == expected
            assert tpms_calc.compute(*args, fluid_type='co2', co2_geometry=co2_geometry) == expected


def test_inlet_adapter_uses_registered_co2_drag_for_supplied_geometry():
    from tm1.physical_models.tpms_calc import inlet_query

    args = ('Gyroid', 7., .6, 2., 350., 800000.)
    geometry = compute_geometry('Gyroid', 7., .6)
    with warning_scope({}):
        expected = inlet_query(*args, 'co2', None, geometry, {}, lambda *_: None)
        assert inlet_query(*args, ' CO2 ', None, geometry, {}, lambda *_: None) == expected


@pytest.mark.parametrize('target', ['range', 'notice'])
def test_inlet_callback_failures_keep_their_original_exception(target):
    marker = StopIteration(target)

    def fail_range(*_args):
        if target == 'range':
            raise marker

    def fail_notice(*_args):
        if target == 'notice':
            raise marker

    with warning_scope({}), pytest.raises(StopIteration) as caught:
        if target == 'range':
            tpms_calc.inlet_query('Gyroid', 7., .6, 2., 350., 2e5, 'air', None,
                                  dict(D_h=.003, epsilon_A=.38), {}, fail_range)
        else:
            from tm1.cpp_interface import inlet_properties
            inlet_properties.query_values(
                'Gyroid', 7., .6, .01, 350., 2e5, 'air', None,
                dict(D_h=.003, epsilon_A=.38), None, fail_notice, None, ValueError, ValueError,
                records={}, exact_co2_drag=False)
    assert caught.value is marker and marker.__cause__ is None


@pytest.mark.parametrize('mode', ['ignore', 'warn', 'raise', 'print'])
def test_scalar_arithmetic_replays_at_each_query_call_site(mode, capsys):
    from pathlib import Path

    args = ('Gyroid', 7., .6, float(np.finfo(float).smallest_subnormal), 350., 2e5)
    geometry = dict(D_h=.003, epsilon_A=.38)

    def supplied():
        return tpms_calc.inlet_query(*args, 'air', None, geometry, {}, lambda *_: None)

    with warning_scope({}), warnings.catch_warnings(record=True) as captured, np.errstate(all=mode):
        warnings.simplefilter('default')
        for call in (lambda: tpms_calc.compute(*args, 16.), supplied) * 2:
            tpms_calc.compute.cache_clear()
            outcome = pytest.raises(FloatingPointError, match='underflow encountered in multiply') if mode == 'raise' else nullcontext()
            with outcome:
                call()
    messages = [(item.category, str(item.message), Path(item.filename)) for item in captured]
    expected = [(RuntimeWarning, 'underflow encountered in multiply', Path(name))
                for name in (tpms_calc.__file__, __file__)]
    assert messages == (expected if mode == 'warn' else [])
    printed = capsys.readouterr().err.splitlines()
    assert printed == (['Warning: underflow encountered in multiply'] * 20 if mode == 'print' else [])


def test_cache_warning_replay_binds_new_run_context():
    args = ('Diamond', 7., .5, .001, 1200., 160000., 16.)
    with warnings.catch_warnings(record=True) as standalone:
        warnings.simplefilter('always')
        tpms_calc.compute(*args)
    assert standalone
    scoped = {}
    for side in 'AB':
        with warning_scope({}) as records, range_context(side=side, stage='inlet', layout='scalar'):
            tpms_calc.compute(*args)
        scoped[side] = records
    assert any(key[-1][0] == 'A' for key in scoped['A'])
    assert any(key[-1][0] == 'B' for key in scoped['B'])
    assert tpms_calc.compute.cache_info().hits == 2


@pytest.mark.parametrize('args,error_type', [
    (('Gyroid', 7., .5, .2, 400., 101325., 16., 'water'), fluid_props.WaterStateError),
    (('Gyroid', 7., .5, .2, 270., 9000000., 16., 'sco2'), ValueError),
    (('Gyroid', 7., .5, .2, 180., 4500000., 16., 'co2'), ValueError),
    (('Gyroid', 3., .5, .2, 380., 101325., 16., 'air'), ValueError),
    (('Gyroid', 7., .5, .2, 380., 101325., 16., 'other'), ValueError),
])
def test_invalid_inputs_raise_without_caching(args, error_type):
    with pytest.raises(error_type):
        tpms_calc.compute(*args)
    assert tpms_calc.compute.cache_info().currsize == 0


def test_negative_speed_produces_real_float64_nan_without_complex():
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        values, _ = tpms_calc._compute_cached('Gyroid', 7., .5, -.2, 300., 101325., 'air')
    assert type(values['Nu']) is float and np.isnan(values['Nu'])
    assert type(values['H_sf']) is float and np.isnan(values['H_sf'])


@pytest.mark.parametrize('topology', ['Diamond', 'Gyroid'])
def test_selected_sco2_model_and_co2_geometry_remain_independent(topology):
    settings = replace(Sco2NuConfig(), mode='experimental', alpha_D=1.13, alpha_G=2.27,
                       parameter_version='query-reference', source='regression', applicability='test only')
    with warning_scope({}):
        actual = tpms_calc.compute(topology, 7., .5, 6., 480., 9000000., 16., 'sco2',
                                   sco2_nu=settings, co2_geometry=True)
        expected = _oracle_inlet(topology, 7., .5, 6., 480., 9000000., 16., 'sco2',
                                 sco2_nu=settings, co2_geometry=True)
    assert actual['Nu'] == pytest.approx(expected['Nu'], rel=1e-13)


@pytest.mark.parametrize('fluid', ['water', 'sco2'])
def test_nu_notice_uses_floored_re_but_records_raw_re(fluid):
    temperature, pressure = (320., 200000.) if fluid == 'water' else (480., 9000000.)
    args = ('Gyroid', 7., .5, 1.e-6, temperature, pressure, 16., fluid)
    with warnings.catch_warnings(record=True) as standalone:
        warnings.simplefilter('always')
        tpms_calc.compute(*args)
    assert any('Re=[1,1]' in str(item.message) for item in standalone)
    _clear()
    with warning_scope({}) as records:
        tpms_calc.compute(*args)
    nu_records = [value for key, value in records.items() if key[:2] == ('nu', fluid)]
    assert nu_records and nu_records[0].maximum[0] < 1.


@pytest.mark.parametrize('column,value', [
    (3, None), (3, '300'), (3, 1 + 2j), (3, np.complex128(300)),
    (4, None), (4, '300'), (4, 1 + 2j), (4, np.complex128(300)),
    (5, None), (5, '300'), (5, 1 + 2j), (5, np.complex128(300)),
])
def test_non_real_host_inputs_are_rejected_without_caching(column, value):
    args = ['Gyroid', 7., .5, 6., 380., 160000., 16., 'air']
    args[column] = value
    with pytest.raises((TypeError, ValueError)):
        tpms_calc.compute(*args)
    assert tpms_calc.compute.cache_info().currsize == 0


def test_raw_sco2_missing_pressure_keeps_existing_message():
    with pytest.raises(ValueError, match='sCO2 properties require pressure P'):
        tpms_calc._compute_cached('Gyroid', 7., .5, 6., 480., None, 'sco2')
    assert tpms_calc.compute.cache_info().currsize == 0


@pytest.mark.parametrize('temperature,pressure,message,cause', [
    (float('nan'), 4500000., 'CO2 requires finite positive temperature [K] and pressure [Pa(abs)]', None),
    (300., 0., 'CO2 requires finite positive temperature [K] and pressure [Pa(abs)]', None),
    (180., 4500000., 'CO2 at/below its triple-point temperature is outside this fluid model', None),
    (300., 6713078.06290996, 'CO2 requires a stable single-phase PT state; saturation, two-phase and '
     'critical-point states are unsupported. No outputs were able to be calculated',
     'No outputs were able to be calculated'),
])
def test_raw_co2_error_keeps_visible_cause_chain(temperature, pressure, message, cause):
    with pytest.raises(ValueError) as caught:
        tpms_calc._compute_cached('Gyroid', 7., .5, 6., temperature, pressure, 'co2')
    assert str(caught.value) == message and caught.value.__suppress_context__
    if cause is None:
        assert caught.value.__cause__ is None
    else:
        assert type(caught.value.__cause__) is ValueError
        assert str(caught.value.__cause__) == cause
        assert caught.value.__cause__.__cause__ is None
    assert tpms_calc.compute.cache_info().currsize == 0


@pytest.mark.parametrize('name', ['cached_co2', 'co2_pt'])
def test_co2_cause_text_preserves_nested_eos_cause(name):
    from tm1.cpp_interface import _native_properties as properties

    temperature, pressure = 300., 6713078.06290996
    module = properties._module()
    if name == 'cached_co2':
        out = np.empty(5, dtype=np.float64)
        status, message, failure, _ = module.cached_co2(temperature, pressure, out)
    else:
        t = np.array([temperature], dtype=np.float64)
        p = np.array([pressure], dtype=np.float64)
        keys = np.array([0], dtype=np.uint32)
        out = np.empty(1, dtype=np.float64)
        status, message, failure, _ = module.co2_pt(t, p, keys, out)
    assert status == 11
    cause = 'No outputs were able to be calculated'
    assert failure[10] == cause
    assert message.endswith(cause)


def _inlet_key(speed=6.):
    geometry = compute_geometry('Gyroid', 7., .5)
    key = (1, 7., .5, 0, float(speed), 380., 160000., None, False)
    return key, float(geometry['D_h']), float(geometry['epsilon_A'])


@pytest.mark.parametrize('speed', [6., np.float32(6.), np.int32(6)])
def test_raw_query_matches_float64_oracle(speed):
    from tm1.cpp_interface import extensions

    key, diameter, epsilon_a = _inlet_key(speed)
    expected = _oracle_inlet('Gyroid', 7., .5, float(speed), 380., 160000., 16., 'air')
    wanted = [expected[name] for name in (
        'rho', 'mu', 'k_f', 'cp', 'pr', 'Re', 'Nu', 'K_df', 'cF_df', 'dP_per_L', 'H_sf', 'K_ff')]
    status, message, failure, values = extensions.load('preparation').module.query_inlet_properties(
        key, diameter, epsilon_a, False, None)
    assert status == 0 and not message and failure is None
    for actual, target in zip(values, wanted):
        assert actual == pytest.approx(target, rel=1e-13, abs=1e-15)


@pytest.mark.parametrize('checkpoint', ['host', 'range'])
def test_raw_query_callback_cancellation_propagates_original_exception(checkpoint):
    from tm1.cpp_interface import extensions

    key, diameter, epsilon_a = _inlet_key()
    observed = []

    class StopQuery(RuntimeError):
        pass

    def validate(stage, step):
        observed.append((stage, step))
        if step == 2:
            raise StopQuery('stopped at host step 2')

    def observe(record, _bounds, _cached, _scalar):
        observed.append(record[4])
        raise StopQuery('stopped at range')

    callbacks = (None, validate if checkpoint == 'host' else None,
                 observe if checkpoint == 'range' else None, None)
    with pytest.raises(StopQuery):
        extensions.load('preparation').module.query_inlet_properties(
            key, diameter, epsilon_a, False, callbacks)
    assert observed == ([(4, 0), (4, 1), (4, 2)] if checkpoint == 'host' else ['air_viscosity'])
