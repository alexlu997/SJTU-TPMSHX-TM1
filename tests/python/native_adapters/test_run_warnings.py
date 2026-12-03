"""Real closure warnings: ownership, deduplication and numerical transparency."""
import threading
import warnings

import numpy as np
import pytest

from tm1.run_control.run_warnings import (
    current_warnings, warning_scope, range_context, range_diagnostics, warning_messages, merge_warnings,
)
from tm1.physical_models import fluid_props, nu_correlations as nu, tpms_props
from tm1.data_types.field_result import FieldResult
from tm1.compute import compute as run_workflow
from tm1.data_types.compute_config import ComputeConfig


@pytest.fixture
def standalone_registries(monkeypatch):
    """Isolate the public once-per-session state without changing its behavior."""
    registries = []
    for module, names in (
        (nu, ('_EXTRAP_WARNED', '_WATER_NU_WARNED', '_SCO2_NU_WARNED')),
        (tpms_props, ('_range_warnings_emitted',)),
    ):
        for name in names:
            registry = set()
            monkeypatch.setattr(module, name, registry)
            registries.append(registry)
    return registries


@pytest.mark.parametrize('fluid', ['air', 'water', 'sco2'])
def test_real_nu_standalone_then_repeated_runs(fluid, standalone_registries):
    model = fluid_props.get(fluid)

    def evaluate(re):
        return model.nu('Gyroid', re, 0.35, 7.0, 2.0, 3.0)

    re = np.array([1.0, 1e6])
    with pytest.warns(UserWarning):
        expected = evaluate(re)
    standalone_before = [s.copy() for s in standalone_registries]
    previous = None
    for _ in range(2):
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter('always')
            with warning_scope({}) as records:
                np.testing.assert_array_equal(evaluate(re), expected)
                evaluate(re + 1)
        assert not emitted
        assert list(records) == [('nu', fluid, 'Gyroid', (2,),
                                 ('unbound', 'unbound', 'source'))]
        record = next(iter(records.values()))
        assert record.minimum == (1.0, (0,))
        assert record.maximum == (1e6 + 1, (1,))
        if previous is not None:
            assert records == previous
        previous = records
        assert standalone_registries == standalone_before
        assert current_warnings() is None


def test_later_opposite_nu_and_property_bounds(standalone_registries):
    with warning_scope({}) as records:
        nu.nu_from_Re('Diamond', 100, 0.35, 7, 2)
        nu.nu_from_Re('Diamond', 101, 0.35, 7, 2)
        nu.nu_from_Re('Diamond', 20000, 0.35, 7, 2)
        tpms_props.air_cp(200)
        tpms_props.air_cp(201)
        tpms_props.air_cp(1100)
        tpms_props.water_density(380)
        tpms_props.water_density(381)
    assert len(records) == 3
    cp = records[('property', 'air_cp', (), ('unbound', 'unbound', 'source'))]
    assert cp.minimum == (200.0, ())
    assert cp.maximum == (1100.0, ())
    assert (cp.low, cp.high, cp.size) == (1, 0, 1)  # first equal-fraction snapshot
    assert any('water_density:' in message for message in warning_messages(records))
    assert all(not s for s in standalone_registries)
    # A run must not consume the next standalone call's first warning.
    with pytest.warns(UserWarning, match='Nu extrap'):
        nu.nu_from_Re('Diamond', 100, 0.35, 7, 2)


@pytest.mark.parametrize('name,temperature', [
    ('air_viscosity', 1200), ('air_conductivity', 1200), ('air_cp', 1100),
    ('water_density', 370), ('water_viscosity', 370),
    ('water_conductivity', 370), ('water_cp', 370),
])
def test_property_values_and_standalone_warning_location(name, temperature,
                                                        standalone_registries):
    function = getattr(tpms_props, name)
    with pytest.warns(UserWarning) as emitted:
        expected = function(temperature)
    assert emitted[0].filename == __file__  # preserve public stacklevel
    with warning_scope({}) as records:
        actual = function(temperature)
        function(temperature + 0.1)
    np.testing.assert_array_equal(actual, expected)
    assert list(records) == [('property', name, (), ('unbound', 'unbound', 'source'))]


def test_compute_uses_underlying_nu_notice_once(standalone_registries):
    from tm1.physical_models.tpms_calc import compute

    with warning_scope({}) as records:
        result = compute('Gyroid', 7, 0.6, 0.001, 300, 101325, 16,
                         fluid_type='water')
    assert result['Nu'] > 0
    assert len(list(warning_messages(records))) == 1
    assert ('nu', 'water', 'Gyroid', (), ('unbound', 'unbound', 'source')) in records


def test_compute_cache_hit_replays_warnings_without_recomputation(standalone_registries):
    from tm1.physical_models import tpms_calc
    compute = tpms_calc.compute

    args = ('Diamond', 6.9, 0.59, 0.00123, 370.12, 101325, 16)
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter('always')
        expected = compute(*args, fluid_type='water')
    notices = [w for w in emitted if 'outside the validated range' in str(w.message)]
    # Cold standalone warning still points at the public wrapper, not domain.
    if notices:  # an earlier invocation may already have warmed this cache
        assert notices[0].filename == tpms_calc.__file__
    misses = compute.cache_info().misses
    for _ in range(2):
        with warning_scope({}) as records:
            assert compute(*args, fluid_type='water') == expected
        assert ('nu', 'water', 'Diamond', (), ('unbound', 'unbound', 'source')) in records
        assert ('property', 'water_viscosity', (), ('unbound', 'unbound', 'source')) in records
        assert compute.cache_info().misses == misses


def test_failed_cache_miss_restores_recording_context():
    from tm1.run_control import run_warnings
    from tm1.physical_models import tpms_calc

    tpms_calc.compute.cache_clear()
    with warning_scope({}) as failed_records:
        with pytest.raises(ValueError, match='outside'):
            tpms_calc.compute('Diamond', 7., np.float32(.6), .00123, 370.12,
                              101325, 16, 'water')
    key = ('nu', 'water', 'Diamond', (), ('unbound', 'unbound', 'source'))
    assert key in failed_records
    assert tpms_calc.compute.cache_info().currsize == 0
    assert current_warnings() is None
    assert run_warnings._cache_records.get() is None
    with warning_scope({}) as records:
        tpms_calc.compute('Diamond', 6.91, .59, .00123, 370.12,
                          101325, 16, 'water')
    assert key in records


@pytest.mark.parametrize('policies', [(False, True), (True, False)])
def test_pressure_limit_warning_matches_each_return_policy(monkeypatch, policies):
    from tm1.physical_models.df_surrogate import predict

    monkeypatch.setattr(predict, '_CHOKE_WARNED', set())
    args = ('Gyroid', 7, 0.6, 0.35, 1e5, 400, 101325, 2e-5, 0.1)
    with warning_scope({}) as records:
        for strict in policies * 2:
            value = predict.predict_dP_compressible(*args, strict=strict)
            assert np.isnan(value) if strict else value == 101325
    assert len(records) == 2
    for key, message in records.items():
        assert message.startswith('[D-F approximation]')
        assert 'no positive outlet pressure solution' in message
        assert 'not a physical choking diagnosis' in message
        if key[-1]:
            assert 'returning NaN (strict=True)' in message
            assert 'returning P_in' not in message
        else:
            assert 'returning P_in as a fallback dP (strict=False)' in message
            assert 'returning NaN' not in message
    assert not predict._CHOKE_WARNED
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        for strict in policies * 2:
            predict.predict_dP_compressible(*args, strict=strict)
    assert [str(item.message) for item in captured] == list(records.values())


@pytest.mark.parametrize('error', [ValueError, InterruptedError])
def test_pipeline_exception_restores_scope_and_next_run(monkeypatch, error):
    native = FieldResult('warning-result', 'warning-case', 'test')

    def fail(config, *, case_id):
        nu.nu_water_topo('Gyroid', 1, 3)
        raise error('failure after real warning')

    with pytest.raises(error):
        run_workflow(ComputeConfig(), prepare=fail)
    assert current_warnings() is None

    def prepare(config, *, case_id):
        nu.nu_water_topo('Gyroid', 1, 3)
        return object()

    _, result, _ = run_workflow(ComputeConfig(), prepare=prepare,
        solve=lambda *a: native, evaluate=lambda *a: object())
    assert len(result.metadata['diagnostics']['warnings_list']) == 1




def test_nested_layout_inherits_side_and_stage():
    with warning_scope({}) as records:
        with range_context(side='B', stage='main', layout='cell'):
            with range_context(layout='mean'):
                tpms_props.air_cp(1200.)
            tpms_props.air_cp(1200.)
        tpms_props.air_cp(1200.)
    assert [key[-1] for key in records] == [
        ('B', 'main', 'mean'), ('B', 'main', 'cell'),
        ('unbound', 'unbound', 'source')]


@pytest.mark.parametrize('pressure', [9e6, 12e6, 16e6])
@pytest.mark.parametrize('zoned', [False, True])
def test_sco2_nu_evidence_retains_unknown_qualification_without_eos(monkeypatch, pressure, zoned):
    from tm1.cpp_interface import _native_properties

    def forbidden(*args, **kwargs):
        pytest.fail('evidence notice must not query EOS')
    monkeypatch.setattr(_native_properties, '_module', forbidden)
    previous = None
    for _ in range(2):
        with warning_scope({}) as records:
            for side in ('A', 'B'):
                for _ in range(2):
                    nu.warn_sco2_nu_evidence(side=side, stage='3D h_v property refresh',
                                            tpms_type='Gyroid',
                                            L_mm=np.array([5., 6.]) if zoned else 7.,
                                            t_mm=np.array([.3, .4]) if zoned else .6, P_in=pressure)
        messages = list(warning_messages(records))
        assert len(messages) == 2
        for side, message in zip(('A', 'B'), messages):
            geometry = 'zoned L=[5,6] mm, t=[0.3,0.4] mm' if zoned else 'L=7 mm, t=0.6 mm'
            assert f'side={side}, Gyroid, {geometry}' in message
            assert f'Nu uses scalar P_in={pressure:g} Pa' in message
            for text in ('Joint qualification remains unverified', 'Twall=Tref+50 K',
                         'period-2/3 bulk properties', 'P>=10 MPa AND Tb>=Tpc(P)-2 K',
                         'actual wall temperature', 'heating/cooling qualification',
                         'Pressure or Re-window membership alone is not a PASS'):
                assert text in message
            assert ('P_in<10 MPa' in message) == (pressure < 10e6)
            assert ('P_in>15 MPa' in message) == (pressure > 15e6)
        if previous is not None:
            assert records == previous
        previous = records
        assert current_warnings() is None


@pytest.mark.parametrize('fluid,count', [('air', 3), ('water', 4)])
def test_temperature_state_comparison_does_not_evaluate_properties(monkeypatch, fluid, count):
    def forbidden(*args, **kwargs):
        raise AssertionError('state observation must not evaluate properties')

    for name in ('density', 'viscosity', 'conductivity', 'cp'):
        monkeypatch.setattr(tpms_props, f'{fluid}_{name}', forbidden)
    temperatures = np.array([[[200., 1200.]]])
    with warning_scope({}) as records, range_context(side='A', stage='final', layout='cell'):
        for _ in range(2):
            tpms_props.record_temperature_ranges(fluid, temperatures)
        tpms_props.record_temperature_ranges(fluid, None)
        tpms_props.record_temperature_ranges('sco2', temperatures)
    assert len(records) == count
    assert all(key[0] == 'property_state' and key[-1] == ('A', 'final', 'cell')
               for key in records)
    assert all(record.size == 2 and record.minimum == (200., (0, 0, 0))
               and record.maximum == (1200., (0, 0, 1)) for record in records.values())


@pytest.mark.parametrize('bound_context', [False, True])
def test_sco2_local_raw_re_is_before_floor_without_extra_properties(monkeypatch, bound_context):
    from contextlib import nullcontext
    from tests.python.local_heat_transfer_reference import real_fluid_hv_local_field
    from tests.python import eos_reference, nu_reference

    calls = []
    def properties(keys, T, P):
        calls.append(keys)
        return np.array([np.full_like(T, value) for value in (2., .5, .25, 4.)])
    monkeypatch.setattr(eos_reference, 'sco2_prop', properties)
    temperature = np.full((1, 1, 2), 310.)
    velocity = np.array([[[0., 0.125]]])
    context = range_context(side='B', stage='main', layout='real-cell(x,y,z)') if bound_context else nullcontext()
    with warning_scope({}) as records, context:
        actual = real_fluid_hv_local_field(temperature, 8e6, velocity, 10., 1., 'Gyroid', 7.)
    assert calls == [('D', 'V', 'L', 'C')]
    labels = ('B', 'main', 'real-cell(x,y,z)') if bound_context else ('unbound', 'unbound', 'source')
    raw = records[('nu_raw', 'sco2', 'Gyroid', temperature.shape, labels)]
    source = records[('nu', 'sco2', 'Gyroid', temperature.shape, labels)]
    assert raw.minimum == (0., (0, 0, 0)) and raw.maximum == (0.5, (0, 0, 1))
    assert source.minimum[0] == source.maximum[0] == 1.
    with warning_scope({}):
        expected = 2.5 * np.maximum(nu_reference.nu_sco2_topo('Gyroid', np.ones_like(temperature), 8., 7., 1000.), nu.NU_LAM_FLOOR)
    np.testing.assert_array_equal(actual, expected)


def test_concurrent_pipeline_runs_do_not_share_records(monkeypatch):
    barrier = threading.Barrier(2, timeout=10)
    results, errors = {}, []

    def run(fluid):
        native = FieldResult('warning-result', 'warning-case', 'test')

        def prepare(config, *, case_id):
            barrier.wait()
            fluid_props.get(fluid).nu('Gyroid', 1, 0.35, 7, 2, 3)
            return object()

        try:
            _, results[fluid], _ = run_workflow(ComputeConfig(), prepare=prepare,
                solve=lambda *a: native, evaluate=lambda *a: object())
            assert current_warnings() is None
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(fluid,)) for fluid in ('water', 'sco2')]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(15)
    assert all(not thread.is_alive() for thread in threads)
    assert not errors
    for fluid, result in results.items():
        messages = result.metadata['diagnostics']['warnings_list']
        assert len(messages) == 1
        assert messages[0].startswith('[water' if fluid == 'water' else '[sCO2')


def test_range_snapshots_keep_extrema_separate_and_nonfinite_visible():
    with warning_scope({}) as records:
        for temperatures in ([200., 1100., 300.], [190., 300., 300.],
                             [300., 300., 1200.], [np.nan, np.inf, 300.]):
            tpms_props.air_cp(np.array(temperatures))
    value = next(iter(records.values()))
    assert (value.minimum, value.maximum) == ((190., (0,)), (1200., (2,)))
    assert (value.low, value.high, value.size, value.nonfinite) == (1, 1, 3, 2)
    message, = warning_messages(records)
    assert 'outside=2/3 (66.67%' in message
    assert 'peak nonfinite in one snapshot=2/3' in message
    with warning_scope({}) as invalid:
        tpms_props.air_cp(np.array([np.nan]))
    value = next(iter(invalid.values()))
    assert value.minimum is value.maximum is None
    assert value.nonfinite == 1
    assert len(list(warning_messages(invalid))) == 1


def test_side_stage_layout_and_shape_isolation_and_scope_restore():
    with warning_scope({}) as records:
        for side, stage, layout, values in (
            ('A', 'refresh', 'grid', np.array([200., 300.])),
            ('B', 'refresh', 'grid', np.array([200., 300.])),
            ('A', 'inlet', 'grid', np.array([200., 300.])),
            ('A', 'refresh', 'mean', 200.),
            ('A', 'refresh', 'grid', np.array([[200., 300.]])),
        ):
            with range_context(side=side, stage=stage, layout=layout):
                tpms_props.air_cp(values)
        with pytest.raises(ValueError), range_context(side='B', stage='inlet'):
            with range_context(side='A'):
                raise ValueError('restore nested context')
        tpms_props.air_cp(200.)
    assert len(records) == 6
    assert ('property', 'air_cp', (), ('unbound', 'unbound', 'source')) in records
    assert all(value.low == 1 for value in records.values())


@pytest.mark.parametrize('prewarm', [False, True])
def test_cache_facts_bind_to_each_run_context(prewarm, standalone_registries):
    from tm1.physical_models.tpms_calc import compute

    compute.cache_clear()
    args = ('Gyroid', 7., .6, .001, 300., 101325., 16., 'water')
    if prewarm:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with range_context(side='old', stage='old', layout='old'):
                compute(*args)
    with warning_scope({}) as records:
        for side in ('A', 'B'):
            with range_context(side=side, stage='inlet', layout='mean'):
                compute(*args)
    assert compute.cache_info().misses == 1
    a = {key[:-1]: value for key, value in records.items()
         if key[-1] == ('A', 'inlet', 'mean')}
    b = {key[:-1]: value for key, value in records.items()
         if key[-1] == ('B', 'inlet', 'mean')}
    assert a and a == b
    assert len(records) == len(a) + len(b)
    assert len(list(warning_messages(records))) == 2
    diagnostics = range_diagnostics(records, 'quick')
    warnings_only = [row for row in diagnostics if row['details']['severity'] == 'warning']
    assert [row['message'] for row in warnings_only] == warning_messages(records)
    assert [row['details']['side'] for row in warnings_only] == ['A', 'B']
    for key, row in zip(records, diagnostics, strict=True):
        details, sample = row['details'], records[key]
        assert details['source'] == key[:-2]
        assert (details['stage'], details['layout'], details['shape']) == ('inlet', 'mean', key[-2])
        suffix = '_K' if sample.quantity == 'T' else ''
        assert details['minimum' + suffix] == sample.minimum[0]
        assert details['maximum_index'] == sample.maximum[1]
        assert details['bounds' + suffix] == tuple(sample.bounds)
        assert details['unit'] == ('K' if suffix else '1')


def test_worker_merge_keeps_single_snapshot_counts_and_does_not_mutate_source():
    sources = []
    for temperatures in ([200., 300.], [190., 1200.]):
        with warning_scope({}) as worker, range_context(side='A', stage='refresh'):
            tpms_props.air_cp(np.array(temperatures))
        sources.append(worker)
    before = sources[0].copy()
    merged = {}
    merge_warnings(merged, sources)
    merge_warnings(merged, sources)
    value, = merged.values()
    assert (value.low, value.high, value.size) == (1, 1, 2)
    assert sources[0] == before


def test_native_water_failure_keeps_experimental_and_geometry_ranges():
    from tm1.preprocess.two_d.preparation import prepare_case
    from tests.python.test_experimental_df_v3 import _water_air_cfg

    cfg = _water_air_cfg()
    cfg.solver.Nz = 1
    with warning_scope({}) as records:
        prepare_case(cfg, case_id='geometry-and-inlet-ranges')
        cfg.fluid_A.T_in_K = 400.
        with pytest.raises(fluid_props.WaterStateError, match='inlet A') as caught:
            prepare_case(cfg, case_id='water-rejection')

    assert caught.value.diagnostic['code'] == 'fluid.water_state'
    observations = caught.value.diagnostic['details']['observations']
    quantities = {'cell length': ('geometry.fit_range', 'mm', '_mm'),
                  'wall thickness': ('geometry.fit_range', 'mm', '_mm'),
                  'inlet u': ('df.extrapolation', 'm/s', '_m_s')}
    actual = {row['details']['quantity']: row for row in observations}
    for quantity, (code, unit, suffix) in quantities.items():
        row = actual[quantity]
        details = row['details']
        key = (*details['source'], details['shape'], (details['side'], details['stage'], details['layout']))
        sample = records[key]
        assert (row['code'], details['unit']) == (code, unit)
        assert details['bounds' + suffix] == tuple(sample.bounds)
        for name in ('minimum', 'maximum'):
            assert details[name + suffix] == getattr(sample, name)[0]
            assert details['last'][name + suffix] == sample.last[name][0]


def test_sigmoid_nu_warning_origin_and_run_scope(standalone_registries):
    from inspect import getsourcelines
    from pathlib import Path
    from tm1.physical_models import sigmoid_field

    shape = (2, 2)
    geometry = dict(eps_arr=np.full(shape, .8), eps_f_arr=np.full(shape, .4),
                    A_0_arr=np.full(shape, 1000.),
                    L_field=np.full(shape, 7.), r_h_arr=np.full(shape, .00075))

    def evaluate():
        return sigmoid_field._fluid_arrays_from_geometry(
            geometry, 'Gyroid', 0., 1000., 300., 310.,
            P_in=1e5, P_inB=1e5, fluid_type='air')

    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter('always')
        expected = evaluate()
        evaluate()
    assert len(notices) == 2  # one low-Re and one high-Re notice, not per call
    lines, first = getsourcelines(sigmoid_field._fluid_arrays_from_geometry)
    for notice in notices:
        assert notice.category is UserWarning
        assert '[Nu extrap] Gyroid:' in str(notice.message)
        assert 'outside fit window [400,16000]' in str(notice.message)
        assert Path(notice.filename) == Path(sigmoid_field.__file__)
        assert first <= notice.lineno < first + len(lines)
    assert nu._EXTRAP_WARNED == {('Gyroid', 'lo'), ('Gyroid', 'hi')}

    previous = None
    for _ in range(2):
        with warning_scope({}) as records, range_context(side='A', stage='fluid-build', layout='cell'):
            with warnings.catch_warnings(record=True) as notices:
                warnings.simplefilter('always')
                actual = evaluate()
        assert not notices
        for key in ('h_vA_arr', 'h_vB_arr', 'K_ffA_arr', 'K_ffB_arr'):
            np.testing.assert_array_equal(actual[key], expected[key])
        key = ('nu', 'air', 'Gyroid', shape, ('A', 'fluid-build', 'cell'))
        value = records[key]
        assert all(record_key[-1] == key[-1] for record_key in records)
        assert value.minimum[0] == 10. and value.maximum[0] > 16000.
        if previous is not None:
            assert records == previous
        previous = records
