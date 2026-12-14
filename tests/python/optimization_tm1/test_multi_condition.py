"""Complete-condition aggregation must preserve physical scores and failures."""
from dataclasses import replace

import numpy as np
import pytest

from tm1.data_types.metric_spec import MetricSpec
from tm1.data_types.performance_result import MetricValue, PerformanceResult
from tm1.data_types.portable_data import mutable_data
from tm1.applications.optimization.multi_condition import aggregate_multi_condition
from tm1.postprocess.api import evaluate_qualification


def _row(condition_id, q=100.0, dp_a=20.0, dp_b=40.0, **run_status):
    from tests.python.postprocess_tm1.test_qualification import qualified_result, required_metrics
    field = replace(qualified_result(), result_id=f'field-{condition_id}',
        case_id=f'design-case-{condition_id}',
        run_status={'execution': 'completed', 'converged': True, **run_status})
    metrics = {
        **required_metrics(),
        'Q': MetricValue(999.0, MetricSpec('Q', 'W', 'native_boundary_v1')),
        'Q_B': MetricValue(-q, MetricSpec('Q_B', 'W', 'native_boundary_v1')),
        'dP_A': MetricValue(dp_a, MetricSpec('dP', 'Pa', 'pressure_face_v1')),
        'dP_B': MetricValue(dp_b, MetricSpec('dP', 'Pa', 'pressure_face_v1')),
    }
    return condition_id, field, PerformanceResult(f'metric-{condition_id}', field.result_id, metrics)


def test_equal_conditions_and_sides_preserve_both_objectives():
    baseline = [_row('low'), _row('high', q=200.0, dp_a=30.0, dp_b=60.0)]
    candidate = [_row('high', q=240.0, dp_a=15.0, dp_b=90.0),
                 _row('low', q=90.0, dp_a=10.0, dp_b=20.0)]
    result = aggregate_multi_condition(('low', 'high'), baseline, candidate)
    assert result == pytest.approx({'heat_gain_percent': 5.0, 'pressure_ratio': 0.75})


@pytest.mark.parametrize('pressure', [0.1, 1e7])
def test_negative_gain_and_pressure_are_not_clamped(pressure):
    result = aggregate_multi_condition(
        ['low'], [_row('low', dp_a=pressure, dp_b=2.0 * pressure)],
        [_row('low', q=75.0, dp_a=0.5 * pressure, dp_b=pressure)])
    assert result == pytest.approx({'heat_gain_percent': -25.0, 'pressure_ratio': 0.5})


def test_signed_water_heat_is_never_made_absolute():
    result = aggregate_multi_condition(['low'], [_row('low')], [_row('low', q=-50.0)])
    assert result['heat_gain_percent'] == pytest.approx(-150.0)


@pytest.mark.parametrize('sides', [('A',), ('B',), ('A', 'B')])
@pytest.mark.parametrize('member', ['baseline', 'candidate'])
def test_sco2_scope_notice_permits_objectives_without_design_approval(sides, member):
    condition, field, performance = _row('low')
    metadata = mutable_data(field.metadata)
    for side in sides:
        metadata['execution_record']['sides'][side]['fluid'] = 'sco2'
    field = replace(field, metadata=metadata)
    quality = evaluate_qualification(field, performance.metrics)
    performance = replace(performance, qualification=quality)
    assert quality['model_scope']['passed'] is quality['design']['eligible'] is None
    assert quality['optimization']['passed'] is True
    assert quality['optimization']['deferred'] == ['model_scope']
    rows = {'baseline': [_row('low')], 'candidate': [_row('low')]}
    rows[member] = [(condition, field, performance)]
    assert aggregate_multi_condition(['low'], **rows) == {
        'heat_gain_percent': 0., 'pressure_ratio': 1.}
    assert performance.qualification['design']['eligible'] is None


@pytest.mark.parametrize('damage,reason', [('range', 'applicability'),
    ('missing_range', 'applicability'), ('energy', 'physical'), ('side', 'model_scope')])
@pytest.mark.parametrize('member', ['baseline', 'candidate'])
def test_sco2_permission_does_not_hide_other_failures_or_missing_evidence(damage, reason, member):
    condition, field, performance = _row('low')
    metadata = mutable_data(field.metadata)
    metadata['execution_record']['sides']['A']['fluid'] = 'sco2'
    if damage == 'range':
        metadata['applicability_evidence']['final'][0]['minimum'][0] = 89.
    elif damage == 'missing_range':
        del metadata['applicability_evidence']
    elif damage == 'energy':
        metadata['diagnostics']['eps_A_strict_cellmax'] = .01001
    else:
        del metadata['execution_record']['sides']['B']['solved']
    field = replace(field, metadata=metadata)
    # The consumer must recompute evidence instead of trusting a stored permission.
    quality = evaluate_qualification(field, performance.metrics)
    quality['optimization']['passed'] = True
    performance = replace(performance, qualification=quality)
    rows = {'baseline': [_row('low')], 'candidate': [_row('low')]}
    rows[member] = [(condition, field, performance)]
    with pytest.raises(ValueError, match=reason):
        aggregate_multi_condition(['low'], **rows)


@pytest.mark.parametrize('bad_rows, message', [
    ([], 'membership mismatch'),
    ([_row('low'), _row('low')], 'duplicate condition'),
    ([_row('low'), _row('other')], 'membership mismatch'),
    ([_row('low', converged=False)], 'completed and converged'),
    ([_row('low', execution='failed')], 'completed and converged'),
])
@pytest.mark.parametrize('side', ['baseline', 'candidate'])
def test_failed_or_incomplete_conditions_never_change_denominator(bad_rows, message, side):
    rows = {'baseline': [_row('low')], 'candidate': [_row('low')]}
    rows[side] = bad_rows
    with pytest.raises(ValueError, match=message):
        aggregate_multi_condition(['low'], **rows)


@pytest.mark.parametrize('ids', [[], ['low', 'low'], [''], [None]])
def test_invalid_fixed_condition_list_is_rejected(ids):
    with pytest.raises(ValueError, match='condition_ids'):
        aggregate_multi_condition(ids, [_row('low')], [_row('low')])


@pytest.mark.parametrize('metric_name', ['Q_B', 'dP_A', 'dP_B'])
@pytest.mark.parametrize('value', [0.0, -1.0])
def test_nonpositive_baseline_denominators_are_rejected(metric_name, value):
    condition, field, performance = _row('low')
    metrics = dict(performance.metrics)
    metrics[metric_name] = replace(metrics[metric_name], value=-value if metric_name == 'Q_B' else value)
    baseline = [(condition, field, replace(performance, metrics=metrics))]
    with pytest.raises(ValueError, match=f'{metric_name} must be positive'):
        aggregate_multi_condition(['low'], baseline, [_row('low')])


@pytest.mark.parametrize('status', ['invalid', 'insufficient_data', 'unsupported', 'missing'])
def test_unavailable_metric_cannot_enter_the_average(status):
    condition, field, performance = _row('low')
    metrics = dict(performance.metrics)
    original = metrics.pop('Q_B')
    if status != 'missing':
        metrics['Q_B'] = replace(original, value=None, status=status, reason='nonfinite native evidence')
    candidate = [(condition, field, replace(performance, metrics=metrics))]
    with pytest.raises(ValueError, match='Q_B unavailable'):
        aggregate_multi_condition(['low'], [_row('low')], candidate)


@pytest.mark.parametrize('change', [{'unit': 'W/m'}, {'definition_version': 'screening_v1'}])
def test_mixed_metric_definitions_are_not_compared(change):
    condition, field, performance = _row('low')
    metrics = dict(performance.metrics)
    metrics['Q_B'] = replace(metrics['Q_B'], spec=replace(metrics['Q_B'].spec, **change))
    message = 'unit disagrees' if 'unit' in change else 'metric definitions differ'
    with pytest.raises(ValueError, match=message):
        aggregate_multi_condition(['low'], [_row('low')],
                                  [(condition, field, replace(performance, metrics=metrics))])


def test_mismatched_native_source_is_rejected():
    condition, field, performance = _row('low')
    with pytest.raises(ValueError, match='source does not match'):
        aggregate_multi_condition(['low'], [_row('low')],
                                  [(condition, field, replace(performance, source_result_id='other'))])


def test_ratio_overflow_is_not_reported_as_a_score():
    with pytest.raises(ValueError, match='ratio is not finite'):
        aggregate_multi_condition(['low'], [_row('low', q=1e-300)], [_row('low', q=1e300)])


def test_percent_overflow_is_not_reported_as_a_score():
    with pytest.raises(ValueError, match='objectives must be finite'):
        aggregate_multi_condition(['low'], [_row('low', q=1.0)], [_row('low', q=1e307)])


@pytest.mark.parametrize('damage', [None, 'property', 'hard', 'nonfinite', 'negative',
                                   'missing', 'energy', 'scope', 'mixed'])
def test_nu_re_acceptance_keeps_all_other_gates(damage):
    from tm1.applications.optimization.multi_condition import _condition_metrics
    name, field, performance = _row('low')
    metadata = mutable_data(field.metadata)
    sample = metadata['applicability_evidence']['final'][0]
    sample['minimum'][0] = .001
    if damage == 'property':
        sample['source'] = ['property', 'water', 'temperature']
    elif damage == 'hard':
        sample['constraint'] = 'hard_bounds'
    elif damage == 'nonfinite':
        sample['nonfinite'] = 1
    elif damage == 'negative':
        sample['minimum'][0] = -1.
    elif damage == 'missing':
        metadata['applicability_evidence']['inlet_recorded'] = False
    elif damage == 'energy':
        metadata['diagnostics']['eps_A_strict_cellmax'] = .01001
    elif damage == 'scope':
        metadata['execution_record']['sides']['A']['fluid'] = 'sco2'
    elif damage == 'mixed':
        extra = dict(sample, quantity='Pr')
        metadata['applicability_evidence']['final'].append(extra)
    field = replace(field, metadata=metadata)
    rows = [(name, field, performance)]
    with pytest.raises(ValueError, match='qualification failed'):
        _condition_metrics(rows, (name,), 'strict')
    if damage is not None:
        with pytest.raises(ValueError, match='qualification failed'):
            _condition_metrics(rows, (name,), 'study', allow_nu_re_extrapolation=True)
    else:
        accepted = {}
        assert _condition_metrics(rows, (name,), 'study', allow_nu_re_extrapolation=True,
                                  acceptances=accepted)[name] is performance
        assert accepted[name]['passed'] and not accepted[name]['strict_passed']
        assert accepted[name]['nu_re_extrapolated']
        observed, = accepted[name]['extrapolation_checks']
        assert observed['minimum'][0] == .001 and observed['bounds'] == [100., 200.]
        assert evaluate_qualification(field, performance.metrics)['optimization']['passed'] is False


def _corner_sample(monkeypatch, *, high_air=False, high_water=False, low_inlet=False, pair=('air', 'water'), spatial=False):
    """Three cells have unequal volumes and heat exchange in opposite directions."""
    from types import SimpleNamespace

    shape = (3, 1, 1)
    grid = dict(dimension=3, dx=np.array([1., 2., 3.]), dy=np.ones(1), dz=np.ones(1))
    diameter, area, length = 1., 1., 1.
    if spatial:
        diameter = np.array([.6, .9, 1.2]).reshape(shape)
        area = np.array([.8, 1.1, 1.4]).reshape(shape)
        length = np.array([.9, 1.6, 1.3]).reshape(shape)
    params = dict(tpms_type='Gyroid', fluid_type_A=pair[0], fluid_type_B=pair[1], continuous_field=spatial,
                  thermal_geometry={('fields' if spatial else 'uniform'): dict(D_h=diameter, A_0=area)},
                  prepared=dict(properties={s: dict(rho=1., mu=1., k=1., cp=1.) for s in 'AB'}))
    field = SimpleNamespace(grid=grid, fields={'Ts': np.zeros(shape)},
                            metadata=dict(parameters=params, design_fields=dict(L_field_m=length)))
    checks = dict(inlet=[], final=[])
    for side, fluid in zip('AB', pair):
        bounds, allowed = ([400., 16000.], [360., 17600.]) if fluid == 'air' else ([90., 51000.], [81., 56100.])
        re = np.array(([500., 18000. if high_air else 800., 1000.] if fluid == 'air' else
                       [12., 85., 56500. if high_water else 110.])).reshape(shape)
        # Use the specified Gyroid fits directly, independent of the production evaluator.
        nu = (1.28 * .126 * .72**(1/3) * re**.7898 * (diameter / length)**.2409
              if fluid == 'air' else .3941 * re**.6435)
        hv = np.maximum(nu, 4.36) * area / diameter
        for axis in 'uvw':
            field.fields[axis + 'c' + side] = re / diameter - 1e-12 if axis == 'u' else np.zeros(shape)
        field.fields['h_v' + side] = hv
        # The three unsigned cell heats are 1, 2 and 97. Only the first two are below Re 90.
        field.fields['T' + side.lower()] = np.array([-1., 1., -97./3]).reshape(shape) / hv
        inlet_re = 54. if low_inlet and fluid == 'water' else 500.
        sample = dict(side=side, quantity='Re', constraint='parameter', bounds=bounds,
                      allowed_bounds=allowed, nonfinite=0, captured=True)
        checks['inlet'].append(dict(sample, source=['nu', fluid, 'Gyroid'],
            minimum=[inlet_re, []], maximum=[inlet_re, []],
            status='outside_limit' if inlet_re < allowed[0] else 'within_original',
            within_limit=inlet_re >= allowed[0]))
        within = re.min() >= allowed[0] and re.max() <= allowed[1]
        checks['final'].append(dict(sample, source=['nu_raw', fluid, 'Gyroid'],
            size=3, shape=list(shape), low=int((re < bounds[0]).sum()), high=int((re > bounds[1]).sum()),
            minimum=[float(re.min()), []], maximum=[float(re.max()), []],
            status='within_original' if within else 'outside_limit', within_limit=bool(within)))
    monkeypatch.setattr('tm1.postprocess.api.evaluate_applicability', lambda f: dict(missing=[], checks=checks))
    qualification = dict(optimization=dict(passed=False, reasons=['applicability']),
                         model_scope=dict(passed=True), design=dict(eligible=False))
    return field, qualification, checks


def test_unsigned_heat_share_uses_each_side_volume_floor_and_original_lower_bound(monkeypatch):
    from tm1.applications.optimization.multi_condition import _optimization_acceptance
    field, qualification, _ = _corner_sample(monkeypatch)
    verdict = _optimization_acceptance(field, qualification, False, corner_limit=.05)
    assert verdict['passed'] and verdict['strict_passed'] is False
    corner = verdict['low_re_corners']
    assert corner['passed'] and corner['design_eligible'] is False
    assert corner['sides']['A']['heat_share'] == 0
    water = corner['sides']['B']
    assert water['cells_below'] == 2 and water['heat_share'] == pytest.approx(.03)
    exact = water['heat_share']
    assert _optimization_acceptance(field, qualification, False, corner_limit=exact)['passed']
    assert not _optimization_acceptance(field, qualification, False, corner_limit=np.nextafter(exact, 0.))['passed']
    assert not _optimization_acceptance(field, qualification, False)['passed']


def test_nonuniform_water_air_corner_share_and_warning_isolation(monkeypatch):
    import warnings
    from tm1.applications.optimization.multi_condition import _optimization_acceptance
    from tm1.physical_models import nu_correlations
    from tm1.run_control.run_warnings import cache_warning_records, warning_scope

    field, qualification, _ = _corner_sample(monkeypatch, pair=('water', 'air'), spatial=True)
    monkeypatch.setattr(nu_correlations, '_WATER_NU_WARNED', set())
    monkeypatch.setattr(nu_correlations, '_EXTRAP_WARNED', set())
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        corner = _optimization_acceptance(field, qualification, False, corner_limit=.05)['low_re_corners']
    assert corner['passed'] and corner['sides']['A']['heat_share'] == pytest.approx(.03)
    assert corner['sides']['B']['heat_share'] == 0.
    with warning_scope({}) as run_notices, cache_warning_records({}) as cache_notices:
        assert _optimization_acceptance(field, qualification, False, corner_limit=.05)['low_re_corners'] == corner
    assert not run_notices and not cache_notices
    assert not nu_correlations._WATER_NU_WARNED and not nu_correlations._EXTRAP_WARNED
    field.metadata['design_fields']['L_field_m'] *= 1.2
    assert not _optimization_acceptance(field, qualification, False, corner_limit=.05)['passed']


@pytest.mark.parametrize('damage', ['missing_field', 'changed_hv', 'changed_low_count', 'changed_max',
                                    'missing_inlet', 'other_fluid', '2d', 'zero_heat', 'other_gate',
                                    'asymmetric', 'zoned', 'drag_speed'])
def test_corner_admission_rejects_missing_or_inconsistent_evidence(monkeypatch, damage):
    from tm1.applications.optimization.multi_condition import _optimization_acceptance
    field, qualification, checks = _corner_sample(monkeypatch)
    if damage == 'missing_field':
        del field.fields['wcB']
    elif damage == 'changed_hv':
        field.fields['h_vB'][0, 0, 0] *= 1.01
    elif damage == 'changed_low_count':
        checks['final'][1]['low'] -= 1
    elif damage == 'changed_max':
        checks['final'][1]['maximum'][0] += 1
    elif damage == 'missing_inlet':
        checks['inlet'].pop()
    elif damage == 'other_fluid':
        field.metadata['parameters']['fluid_type_A'] = 'sco2'
    elif damage == '2d':
        field.grid['dimension'] = 2
    elif damage == 'zero_heat':
        field.fields['Tb'] = field.fields['Ts'].copy()
    elif damage == 'asymmetric':
        field.metadata['parameters']['delta_levelset'] = .1
    elif damage == 'zoned':
        field.metadata['parameters']['zone_grid_cells'] = [{'L': 7., 't': .6}]
    elif damage == 'drag_speed':
        checks['inlet'].append(dict(checks['inlet'][1], quantity='inlet u', source=['df-experimental', 'water', 'Gyroid'],
            minimum=[.08311, []], maximum=[.08311, []], allowed_bounds=[.090, .246],
            status='outside_limit', within_limit=False))
    else:
        qualification['optimization']['reasons'].append('convergence')
    verdict = _optimization_acceptance(field, qualification, False, corner_limit=.05)
    assert not verdict['passed'] and verdict['low_re_corners']['reasons']
    assert verdict['low_re_corners']['outside_checks']


@pytest.mark.parametrize('damage,group,extreme,value', [
    ('low_inlet', 'inlet', 'minimum', 54.), ('high_air', 'final', 'maximum', 18000.),
    ('high_water', 'final', 'maximum', 56500.)])
def test_expert_only_admission_keeps_independent_corner_verdict(monkeypatch, damage, group, extreme, value):
    from tm1.applications.optimization.multi_condition import _optimization_acceptance
    field, qualification, _ = _corner_sample(monkeypatch, **{damage: True})
    assert not _optimization_acceptance(field, qualification, False, corner_limit=.05)['passed']
    verdict = _optimization_acceptance(field, qualification, True, corner_limit=.05)
    assert verdict['passed'] and not verdict['strict_passed']
    corner = verdict['low_re_corners']
    assert not corner['passed'] and not corner['design_eligible']
    rejected = [r for r in corner['outside_checks'] if r['group'] == group]
    assert any(r[extreme][0] == value for r in rejected)

def test_corner_heat_share_clamps_pairwise_sum_1ulp_overshoot_and_keeps_guards():
    """corner_heat_share clamps IEEE-754 1-ULP pairwise overshoot to 1.0 while keeping Re/h_v/high-Re/inlet checks."""
    from types import SimpleNamespace
    import numpy as np
    from tm1.model_configs.model_parameters import load_model_parameters
    from tm1.physical_models.fluid_props import get
    from tm1.physical_models.tpms_calc import nu_re_window
    from tm1.postprocess import research_admission as ra

    assert ra.DEFAULT_MAX_LOW_RE_HEAT_SHARE == 0.05

    # Construct a deterministic 3D field where all non-zero-heat cells have Re < 90 and a few zero-heat cells
    # have Re >= 90 so raw float(np.sum(heat[below])) / float(np.sum(heat)) > 1.0 by 1 ULP in NumPy.
    shape = (50, 10, 10)
    n_cells = int(np.prod(shape))
    dx = np.full(shape[0], 0.002, dtype=np.float64)
    dy = np.full(shape[1], 0.002, dtype=np.float64)
    dz = np.full(shape[2], 0.002, dtype=np.float64)
    volume = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]

    rho, mu, k, cp = 996.0, 8.5e-4, 0.61, 4180.0
    d_h = 0.004
    a_0 = 800.0
    l_cell_m = 0.007
    lower_w, upper_w = nu_re_window('water')
    lower_a, upper_a = nu_re_window('air')

    # Find deterministic seed that reproduces raw ratio > 1.0.
    rng = np.random.default_rng(42)
    u_b = np.full(shape, 0.005, dtype=np.float64)  # Re ~ 23.4 < 90
    v_b = np.zeros(shape, dtype=np.float64)
    w_b = np.zeros(shape, dtype=np.float64)
    ts = np.full(shape, 320.0, dtype=np.float64)

    u_hi = 0.05  # Re ~ 234 >= 90
    re_low = rho * (0.005 + 1e-12) * d_h / mu
    re_hi = rho * (u_hi + 1e-12) * d_h / mu
    nu_low = float(get('water').nu('Gyroid', np.array([re_low]), None, l_cell_m * 1000.0, d_h * 1000.0, cp * mu / k)[0])
    hv_low = a_0 * max(nu_low, load_model_parameters()['nu']['laminar_floor']) * k / d_h
    nu_hi = float(get('water').nu('Gyroid', np.array([re_hi]), None, l_cell_m * 1000.0, d_h * 1000.0, cp * mu / k)[0])
    hv_hi = a_0 * max(nu_hi, load_model_parameters()['nu']['laminar_floor']) * k / d_h

    found = False
    for _ in range(200):
        raw_dt = rng.uniform(0.5, 12.0, size=n_cells)
        hi_idx = rng.integers(0, n_cells, size=10)
        below_flat = np.ones(n_cells, dtype=bool)
        below_flat[hi_idx] = False
        raw_dt[hi_idx] = 0.0
        # Evaluate overshoot on the stored Ts - Tb field (after IEEE-754 subtraction rounding).
        tb_flat = 320.0 - raw_dt
        stored_dt = 320.0 - tb_flat
        hv_flat = np.where(below_flat, hv_low, hv_hi)
        heat_flat = np.abs(hv_flat * stored_dt * volume.ravel())
        raw_ratio = float(np.sum(heat_flat[below_flat])) / float(np.sum(heat_flat))
        if raw_ratio > 1.0:
            found = True
            break
    assert found, 'test failed to reproduce NumPy pairwise-sum 1-ULP overshoot on stored Ts - Tb'

    below_3d = below_flat.reshape(shape)
    u_b = np.where(below_3d, 0.005, u_hi)
    hv_b = np.where(below_3d, hv_low, hv_hi)
    tb = tb_flat.reshape(shape)
    heat_stored = np.abs(hv_b * (ts - tb) * volume)
    assert float(np.sum(heat_stored[below_3d])) / float(np.sum(heat_stored)) > 1.0

    # Side A: air fully within [400, 17600] (no low-Re cells).
    rho_a, mu_a, k_a, cp_a = 1.1, 2.0e-5, 0.03, 1010.0
    u_a = np.full(shape, 10.0, dtype=np.float64)
    re_a_val = rho_a * (10.0 + 1e-12) * d_h / mu_a
    nu_a = float(get('air').nu('Gyroid', np.array([re_a_val]), None, l_cell_m * 1000.0, d_h * 1000.0, cp_a * mu_a / k_a)[0])
    hv_a = np.full(shape, a_0 * max(nu_a, load_model_parameters()['nu']['laminar_floor']) * k_a / d_h, dtype=np.float64)
    ta = np.full(shape, 360.0, dtype=np.float64)

    re_b_arr = rho * (np.sqrt(u_b * u_b) + 1e-12) * d_h / mu
    checks = {
        'inlet': [
            {'side': 'A', 'source': ['nu', 'air', 'Gyroid'], 'quantity': 'Re', 'captured': True},
            {'side': 'B', 'source': ['nu', 'water', 'Gyroid'], 'quantity': 'Re', 'captured': True},
        ],
        'final': [
            {
                'side': 'A', 'source': ['nu_raw', 'air', 'Gyroid'], 'quantity': 'Re', 'captured': True,
                'nonfinite': False, 'bounds': [lower_a, upper_a], 'shape': list(shape), 'size': n_cells,
                'low': 0, 'high': 0, 'minimum': [float(re_a_val)], 'maximum': [float(re_a_val)],
            },
            {
                'side': 'B', 'source': ['nu_raw', 'water', 'Gyroid'], 'quantity': 'Re', 'captured': True,
                'nonfinite': False, 'bounds': [lower_w, upper_w], 'shape': list(shape), 'size': n_cells,
                'low': int(np.count_nonzero(re_b_arr < lower_w)),
                'high': 0,
                'minimum': [float(re_b_arr.min())], 'maximum': [float(re_b_arr.max())],
            },
        ],
    }
    field = SimpleNamespace(
        grid={'dimension': 3, 'dx': dx, 'dy': dy, 'dz': dz},
        metadata={
            'parameters': {
                'fluid_type_A': 'air', 'fluid_type_B': 'water', 'tpms_type': 'Gyroid',
                'delta_levelset': 0.0, 'continuous_field': False,
                'thermal_geometry': {'uniform': {'D_h': d_h, 'A_0': a_0}},
                'prepared': {
                    'properties': {
                        'A': {'rho': rho_a, 'mu': mu_a, 'k': k_a, 'cp': cp_a},
                        'B': {'rho': rho, 'mu': mu, 'k': k, 'cp': cp},
                    },
                },
            },
            'design_fields': {'L_field_m': np.array(l_cell_m)},
        },
        fields={
            'ucA': u_a, 'vcA': v_b, 'wcA': w_b, 'h_vA': hv_a, 'Ta': ta,
            'ucB': u_b, 'vcB': v_b, 'wcB': w_b, 'h_vB': hv_b, 'Tb': tb,
            'Ts': ts,
        },
    )

    res_b = ra.corner_heat_share(field, 'B', checks, volume)
    assert res_b['heat_share'] == 1.0
    assert res_b['cells_below'] == int(np.count_nonzero(below_3d))

    # low_re_corner_admission passes at limit=1.0 even with raw 1-ULP overshoot.
    qual = {
        'design': {'eligible': False},
        'optimization': {'passed': False, 'reasons': ['applicability']},
        'model_scope': {'passed': True},
    }
    outside_low = [{
        'group': 'final', 'side': 'B', 'status': 'outside_limit', 'constraint': 'parameter',
        'quantity': 'Re', 'source': ['nu_raw', 'water', 'Gyroid'],
        'minimum': [float(re_b_arr.min())], 'maximum': [float(re_b_arr.max())],
        'allowed_bounds': [lower_w, upper_w],
    }]
    adm_ok = ra.low_re_corner_admission(field, qual, {'missing': False, 'checks': checks}, outside_low, 1.0)
    assert adm_ok['passed'] is True
    assert adm_ok['sides']['A']['heat_share'] == 0.0
    assert adm_ok['sides']['B']['heat_share'] == 1.0

    # High-Re and inlet-window violations stay rejected even at limit=1.0.
    outside_high = [{**outside_low[0], 'maximum': [upper_w + 10.0]}]
    adm_high = ra.low_re_corner_admission(field, qual, {'missing': False, 'checks': checks}, outside_high, 1.0)
    assert adm_high['passed'] is False
    outside_inlet = [{**outside_low[0], 'group': 'inlet'}]
    adm_inlet = ra.low_re_corner_admission(field, qual, {'missing': False, 'checks': checks}, outside_inlet, 1.0)
    assert adm_inlet['passed'] is False

    # Corrupted saved h_v still fails corner_heat_share evidence check.
    bad_hv_field = SimpleNamespace(grid=field.grid, metadata=field.metadata, fields={**field.fields, 'h_vB': hv_b * 1.05})
    with pytest.raises(ValueError, match='saved h_v differs'):
        ra.corner_heat_share(bad_hv_field, 'B', checks, volume)


def test_parametric_low_re_within_margin_tracking_and_guards():
    """Parametric low-Re checks cover the lower 10% margin band (exploration only) without loosening other guards."""
    from dataclasses import replace
    import math
    import numpy as np
    from tm1.applications.optimization import multi_condition as mc
    from tm1.applications.optimization.parametric_optimizer import _summarize_coarse_qualification
    from tm1.data_types.portable_data import mutable_data
    from tm1.model_configs.model_parameters import load_model_parameters
    from tm1.physical_models.fluid_props import get
    from tm1.physical_models.tpms_calc import nu_re_window
    from tm1.postprocess.api import evaluate_qualification
    from tests.python.optimization_tm1.test_multi_condition import _row

    props = {
        'air': {'rho': 1.1, 'mu': 2.0e-5, 'k': 0.03, 'cp': 1010.0},
        'water': {'rho': 996.0, 'mu': 8.5e-4, 'k': 0.61, 'cp': 4180.0},
    }
    d_h = 0.004
    a_0 = 800.0
    l_cell = 0.007
    laminar_floor = load_model_parameters()['nu']['laminar_floor']

    def _build_field(
        re_a0: float,
        re_b0: float,
        *,
        fluid_a: str = 'air',
        fluid_b: str = 'water',
        re_a_rest: float | None = None,
        re_b_rest: float | None = None,
        inlet_re_a: float | None = None,
        extra_final_rows: tuple[dict, ...] = (),
        corrupt_hv_side: str | None = None,
        drop_field: str | None = None,
    ):
        cid, field, perf = _row('C1')
        shape = (2, 2, 2)
        if re_a_rest is None:
            re_a_rest = 800.0 if fluid_a == 'air' else 110.0
        if re_b_rest is None:
            re_b_rest = 110.0 if fluid_b == 'water' else 800.0
        re_map = {'A': np.full(shape, re_a_rest, dtype=np.float64), 'B': np.full(shape, re_b_rest, dtype=np.float64)}
        re_map['A'][0, 0, 0] = re_a0
        re_map['B'][0, 0, 0] = re_b0
        fluids = {'A': fluid_a, 'B': fluid_b}

        fields = mutable_data(field.fields)
        fields['Ts'] = np.full(shape, 335.0, dtype=np.float64)
        for side in ('A', 'B'):
            fl = fluids[side]
            p = props[fl]
            re_arr = re_map[side]
            u_arr = re_arr * p['mu'] / (p['rho'] * d_h) - 1e-12
            # Align cell (0,0,0) velocity within +/-2 ULPs so reconstructed Re matches target bit-for-bit at ULP boundaries.
            target_re0 = float(re_arr[0, 0, 0])
            u0 = float(u_arr[0, 0, 0])
            candidates = [
                u0,
                math.nextafter(u0, math.inf),
                math.nextafter(u0, -math.inf),
                math.nextafter(math.nextafter(u0, math.inf), math.inf),
                math.nextafter(math.nextafter(u0, -math.inf), -math.inf),
            ]
            u_arr[0, 0, 0] = min(
                candidates,
                key=lambda uv: abs(p['rho'] * (abs(uv) + 1e-12) * d_h / p['mu'] - target_re0),
            )
            fields['uc' + side] = u_arr
            fields['vc' + side] = np.zeros(shape, dtype=np.float64)
            fields['wc' + side] = np.zeros(shape, dtype=np.float64)
            nu_arr = get(fl).nu('Gyroid', np.maximum(re_arr, 1.0), None, l_cell * 1000.0, d_h * 1000.0, p['cp'] * p['mu'] / p['k'])
            hv_arr = a_0 * np.maximum(nu_arr, laminar_floor) * p['k'] / d_h
            if corrupt_hv_side == side:
                hv_arr = hv_arr * 1.05
            fields['h_v' + side] = hv_arr
            t_arr = np.full(shape, 320.0 if fl == 'water' else 350.0, dtype=np.float64)
            if fl == 'water':
                t_arr[0, 0, 0] = 285.0
            fields['T' + side.lower()] = t_arr
        if drop_field is not None:
            del fields[drop_field]

        inlet_rows = []
        final_rows = []
        for side in ('A', 'B'):
            fl = fluids[side]
            lo, hi = nu_re_window(fl)
            re_in = (inlet_re_a if (side == 'A' and inlet_re_a is not None) else (1000.0 if fl == 'air' else 500.0))
            inlet_rows.append({
                'captured': True, 'side': side, 'stage': 'inlet', 'layout': 'scalar',
                'source': ['nu', fl, 'Gyroid'],
                'quantity': 'Re', 'unit': '-', 'shape': [1], 'bounds': [lo, hi],
                'minimum': [re_in, [0]], 'maximum': [re_in, [0]],
                'low': int(re_in < lo), 'high': int(re_in > hi), 'size': 1, 'nonfinite': 0,
            })
            re_arr = re_map[side]
            re_clamped = np.maximum(re_arr, 1.0)
            for tag, arr in (('nu_raw', re_arr), ('nu', re_clamped)):
                min_idx = list(np.unravel_index(int(np.argmin(arr)), shape))
                max_idx = list(np.unravel_index(int(np.argmax(arr)), shape))
                final_rows.append({
                    'captured': True, 'side': side, 'stage': 'main', 'layout': 'cell',
                    'source': [tag, fl, 'Gyroid'],
                    'quantity': 'Re', 'unit': '-', 'shape': list(shape), 'bounds': [lo, hi],
                    'minimum': [float(arr.min()), min_idx], 'maximum': [float(arr.max()), max_idx],
                    'low': int(np.count_nonzero(arr < lo)), 'high': int(np.count_nonzero(arr > hi)),
                    'size': int(arr.size), 'nonfinite': 0,
                })
        final_rows.extend(extra_final_rows)

        meta = mutable_data(field.metadata)
        meta['execution_record']['sides'] = {
            side: {'fluid': fluids[side], 'solved': True} for side in ('A', 'B')
        }
        meta['applicability_evidence'] = {
            'version': 'applicability_evidence_v1',
            'inlet_recorded': True,
            'inlet': inlet_rows,
            'final': final_rows,
            'scope_notes': ['range membership is not experimental validation'],
            'required': [
                {'group': 'final', 'side': side, 'source': ['nu_raw', fluids[side], 'Gyroid']}
                for side in ('A', 'B')
            ],
        }
        meta['parameters'] = {
            **meta.get('parameters', {}),
            'fluid_type_A': fluid_a,
            'fluid_type_B': fluid_b,
            'tpms_type': 'Gyroid',
            'delta_levelset': 0.0,
            'continuous_field': False,
            'df_mode': 'cfd_smooth',
            'thermal_geometry': {'uniform': {'D_h': d_h, 'A_0': a_0}},
            'prepared': {'properties': {side: dict(props[fluids[side]]) for side in ('A', 'B')}},
        }
        meta['design_fields'] = {'L_field_m': np.array(l_cell)}
        field = replace(field, fields=fields, metadata=meta)
        qual = evaluate_qualification(field, perf.metrics)
        perf = replace(perf, qualification=qual)
        return cid, field, perf

    def _run_pipeline(cid, field, perf, *, corner_limit=1.0, cap=1.0, include_margin=True):
        accs: dict = {}
        quals: dict = {}
        err = None
        try:
            mc._condition_metrics(
                [(cid, field, perf)], (cid,), 'candidate',
                acceptances=accs, qualifications=quals,
                corner_limit=corner_limit, include_low_re_margin=include_margin,
            )
        except ValueError as exc:
            err = exc
        ev = mc._field_evidence_before_release(
            field, quals[cid], accs.get(cid),
            low_re_eligibility_cap=cap, include_low_re_margin=include_margin,
        )
        coarse_formal, coarse_expl = _summarize_coarse_qualification({cid: ev['eligibility']}, (cid,))
        return err, accs.get(cid), ev['eligibility'], (coarse_formal, coarse_expl)

    # 1. All 5 matrix cases pass research admission, record both shares, and enter exploration track only.
    matrix_cases = [
        (500.0, 85.0, True, 0.0, 0.0979655553418237),
        (500.0, 70.0, False, 0.0, 0.087466),
        (380.0, 70.0, False, 0.020917, 0.087466),
        (350.0, 85.0, False, 0.019627, 0.0979655553418237),
        (350.0, 70.0, False, 0.019627, 0.087466),
    ]
    for re_a0, re_b0, expect_strict, exp_a, exp_b in matrix_cases:
        cid, field, perf = _build_field(re_a0, re_b0)
        err, acc, elig, summary = _run_pipeline(cid, field, perf)
        assert err is None, f'unexpected rejection for ({re_a0}, {re_b0}): {err}'
        assert acc is not None and acc['passed'] is True
        assert acc['strict_passed'] is expect_strict
        assert elig['design_eligible'] is expect_strict
        assert elig['formal_eligible'] is False
        assert elig['exploration_eligible'] is True
        assert elig['unapproved_rejects'] == []
        assert 'low_re_corners' in elig['exceptions_used']
        assert elig['low_re_heat_share']['A'] == pytest.approx(exp_a, abs=1e-4)
        assert elig['low_re_heat_share']['B'] == pytest.approx(exp_b, abs=1e-4)
        assert summary == (False, True)

    # 2. Swapped fluid sides (A=water at Re=85, B=air at Re=500).
    cid, field, perf = _build_field(85.0, 500.0, fluid_a='water', fluid_b='air')
    err, acc, elig, _ = _run_pipeline(cid, field, perf)
    assert err is None and acc is not None and acc['strict_passed'] is True
    assert elig['formal_eligible'] is False and elig['exploration_eligible'] is True
    assert elig['low_re_heat_share']['A'] == pytest.approx(0.0979655553418237, abs=1e-4)
    assert elig['low_re_heat_share']['B'] == 0.0

    # 3. Corrupted h_v or missing velocity field on lower-margin row (strict=True) must fail.
    for kw in ({'corrupt_hv_side': 'B'}, {'drop_field': 'ucB'}):
        cid, field, perf = _build_field(500.0, 85.0, **kw)
        err, acc, elig, _ = _run_pipeline(cid, field, perf)
        assert err is not None and 'optimization qualification failed' in str(err)
        assert acc is not None and acc['passed'] is False and acc['strict_passed'] is True
        assert elig['formal_eligible'] is False and elig['exploration_eligible'] is False

    # 4. Explicit lower cap (0.05) rejects B=85 (share ~0.098 > 0.05) even though strict=True.
    cid, field, perf = _build_field(500.0, 85.0)
    err, acc, elig, _ = _run_pipeline(cid, field, perf, corner_limit=0.05, cap=0.05)
    assert err is not None and 'exceeds the limit' in str(err)
    assert acc is not None and acc['passed'] is False and acc['strict_passed'] is True
    assert elig['formal_eligible'] is False and elig['exploration_eligible'] is False
    assert elig['low_re_heat_share']['B'] == pytest.approx(0.0979655553418237, abs=1e-4)

    # 5. High-Re within_margin (A=16500 in (16000, 17600]) must stay rejected, with or without B=85.
    for re_b0 in (110.0, 85.0):
        cid, field, perf = _build_field(16500.0, re_b0)
        _, _, elig, summary = _run_pipeline(cid, field, perf)
        assert elig['formal_eligible'] is False
        assert elig['exploration_eligible'] is False
        assert any('final:A:nu_raw/air/Gyroid:within_margin' in r for r in elig['unapproved_rejects'])
        assert summary == (False, False)

    # 6. Inlet within_margin (inlet A Re=380 in [360, 400)) must stay rejected even with B=85.
    cid, field, perf = _build_field(500.0, 85.0, inlet_re_a=380.0)
    _, _, elig, _ = _run_pipeline(cid, field, perf)
    assert elig['formal_eligible'] is False
    assert elig['exploration_eligible'] is False
    assert any('inlet:A:nu/air/Gyroid:within_margin' in r for r in elig['unapproved_rejects'])

    # 7. Non-Nu property within_margin row must stay rejected even with B=85.
    prop_margin_row = {
        'captured': True, 'side': 'A', 'stage': 'main', 'layout': 'cell',
        'source': ['property', 'air', 'table'],
        'quantity': 'T', 'unit': 'K', 'shape': [2, 2, 2], 'bounds': [300.0, 450.0],
        'minimum': [295.0, [0, 0, 0]], 'maximum': [365.0, [0, 0, 0]],
        'low': 1, 'high': 0, 'size': 8, 'nonfinite': 0,
    }
    cid, field, perf = _build_field(500.0, 85.0, extra_final_rows=(prop_margin_row,))
    _, _, elig, _ = _run_pipeline(cid, field, perf)
    assert elig['formal_eligible'] is False
    assert elig['exploration_eligible'] is False
    assert any('property/air/table:within_margin' in r for r in elig['unapproved_rejects'])

    # 8. Same-side mixed low-Re + upper-margin high-Re (H3 & H1-rest) must compute/check shares AND reject exploration.
    mixed_same_side_cases = [
        # (re_a0, re_a_rest, re_b0, re_b_rest, expect_strict, exp_a, exp_b)
        (350.0, 16500.0, 85.0, 110.0, False, 0.00183049, 0.09796556),
        (380.0, 800.0, 70.0, 52000.0, False, 0.02091697, 0.00181839),
        (380.0, 16500.0, 110.0, 110.0, True, 0.001953088, 0.0),
        (500.0, 800.0, 85.0, 52000.0, True, 0.0, None),
    ]
    for re_a0, re_a_rest, re_b0, re_b_rest, expect_strict, exp_a, exp_b in mixed_same_side_cases:
        cid, field, perf = _build_field(re_a0, re_b0, re_a_rest=re_a_rest, re_b_rest=re_b_rest)
        err, acc, elig, summary = _run_pipeline(cid, field, perf)
        assert err is not None and 'optimization qualification failed' in str(err)
        assert acc is not None and acc['passed'] is False and acc['strict_passed'] is expect_strict
        assert any('outside the permitted range' in r for r in acc['low_re_corners']['reasons'])
        assert elig['design_eligible'] is expect_strict
        assert elig['formal_eligible'] is False
        assert elig['exploration_eligible'] is False
        assert summary == (False, False)
        assert elig['low_re_heat_share']['A'] is not None
        assert elig['low_re_heat_share']['B'] is not None
        assert elig['low_re_heat_share']['A'] == pytest.approx(exp_a, abs=1e-4)
        if exp_b is not None:
            assert elig['low_re_heat_share']['B'] == pytest.approx(exp_b, abs=1e-4)
        else:
            assert 0.0 < elig['low_re_heat_share']['B'] < 0.05

    # Swapped fluid sides on same-side mixed low+high (water on A, air on B).
    for re_a0, re_a_rest, re_b0, re_b_rest, expect_strict in (
        (85.0, 52000.0, 500.0, 800.0, True),
        (70.0, 52000.0, 380.0, 800.0, False),
    ):
        cid, field, perf = _build_field(
            re_a0, re_b0, fluid_a='water', fluid_b='air', re_a_rest=re_a_rest, re_b_rest=re_b_rest,
        )
        err, acc, elig, summary = _run_pipeline(cid, field, perf)
        assert err is not None and acc is not None and acc['passed'] is False and acc['strict_passed'] is expect_strict
        assert elig['formal_eligible'] is False and elig['exploration_eligible'] is False
        assert summary == (False, False)
        assert elig['low_re_heat_share']['A'] is not None and elig['low_re_heat_share']['A'] > 0.0
        assert elig['low_re_heat_share']['B'] is not None

    # Same-side both-margin (380-16500) still runs field/h_v/explicit-0.0-limit checks.
    cid, field, perf = _build_field(380.0, 110.0, re_a_rest=16500.0)
    err, acc, elig, _ = _run_pipeline(cid, field, perf, corner_limit=0.0, cap=0.0)
    assert err is not None and acc is not None and acc['passed'] is False
    assert any('exceeds the limit' in r for r in acc['low_re_corners']['reasons'])
    assert elig['low_re_heat_share']['A'] == pytest.approx(0.001953088, abs=1e-6)
    assert elig['exploration_eligible'] is False

    for kw, expected_substr in (
        ({'corrupt_hv_side': 'A'}, 'saved h_v differs'),
        ({'drop_field': 'ucA'}, 'field evidence'),
    ):
        cid, field, perf = _build_field(380.0, 110.0, re_a_rest=16500.0, **kw)
        err, acc, elig, _ = _run_pipeline(cid, field, perf)
        assert err is not None and acc is not None and acc['passed'] is False
        assert any(expected_substr in r for r in acc['low_re_corners']['reasons'])
        assert elig['exploration_eligible'] is False

    # Defense-in-depth: tampered passed=True on mixed 350-16500 outside_limit stays rejected by verification_policy.
    cid, field, perf = _build_field(350.0, 85.0, re_a_rest=16500.0, re_b_rest=110.0)
    _, acc_mixed, _, _ = _run_pipeline(cid, field, perf)
    assert acc_mixed is not None and acc_mixed['passed'] is False
    tampered_acc = {
        **acc_mixed,
        'passed': True,
        'low_re_corners': {**acc_mixed['low_re_corners'], 'passed': True, 'reasons': []},
    }
    ev_tampered = mc._field_evidence_before_release(
        field, perf.qualification, tampered_acc,
        low_re_eligibility_cap=1.0, include_low_re_margin=True,
    )
    assert ev_tampered['eligibility']['formal_eligible'] is False
    assert ev_tampered['eligibility']['exploration_eligible'] is False

    # 9. Native one-ULP lower-margin boundary (nextafter(ab_lo, -inf)) for both air (360) and water (81).
    for fluid_side, ab_lo, exp_share, high_re in (
        ('A', 360.0, 0.02006011099244593, 16500.0),
        ('B', 81.0, 0.09525851729009278, 52000.0),
    ):
        last_margin = math.nextafter(ab_lo, -math.inf)
        first_outside = math.nextafter(last_margin, -math.inf)
        for re_val, expect_strict in ((ab_lo, True), (last_margin, True), (first_outside, False)):
            re_a0, re_b0 = (re_val, 110.0) if fluid_side == 'A' else (500.0, re_val)
            cid, field, perf = _build_field(re_a0, re_b0)
            err, acc, elig, summary = _run_pipeline(cid, field, perf)
            assert err is None, f'boundary ({fluid_side}={re_val!r}) failed: {err}'
            assert acc is not None and acc['passed'] is True and acc['strict_passed'] is expect_strict
            assert elig['formal_eligible'] is False
            assert elig['exploration_eligible'] is True
            assert summary == (False, True)
            assert elig['low_re_heat_share'][fluid_side] == pytest.approx(exp_share, abs=1e-4)
            other = 'B' if fluid_side == 'A' else 'A'
            assert elig['low_re_heat_share'][other] == 0.0

        # Explicit cap=0.0, missing speed, corrupted h_v, and same-side high-Re margin all fail at last_margin.
        re_a0, re_b0 = (last_margin, 110.0) if fluid_side == 'A' else (500.0, last_margin)
        cid, field, perf = _build_field(re_a0, re_b0)
        err, acc, elig, summary = _run_pipeline(cid, field, perf, corner_limit=0.0, cap=0.0)
        assert err is not None and acc is not None and acc['passed'] is False and acc['strict_passed'] is True
        assert any('exceeds the limit' in r for r in acc['low_re_corners']['reasons'])
        assert elig['low_re_heat_share'][fluid_side] == pytest.approx(exp_share, abs=1e-4)
        assert elig['exploration_eligible'] is False and summary == (False, False)

        for kw, reason_sub in (
            ({'drop_field': 'uc' + fluid_side}, 'field evidence'),
            ({'corrupt_hv_side': fluid_side}, 'saved h_v differs'),
        ):
            cid, field, perf = _build_field(re_a0, re_b0, **kw)
            err, acc, elig, summary = _run_pipeline(cid, field, perf)
            assert err is not None and acc is not None and acc['passed'] is False and acc['strict_passed'] is True
            assert any(reason_sub in r for r in acc['low_re_corners']['reasons'])
            assert elig['exploration_eligible'] is False and summary == (False, False)

        hi_kw = {'re_a_rest': high_re} if fluid_side == 'A' else {'re_b_rest': high_re}
        cid, field, perf = _build_field(re_a0, re_b0, **hi_kw)
        err, acc, elig, summary = _run_pipeline(cid, field, perf)
        assert err is not None and acc is not None and acc['passed'] is False and acc['strict_passed'] is True
        assert any('outside the permitted range' in r for r in acc['low_re_corners']['reasons'])
        assert elig['low_re_heat_share'][fluid_side] is not None and elig['low_re_heat_share'][fluid_side] > 0.0
        assert elig['formal_eligible'] is False and elig['exploration_eligible'] is False and summary == (False, False)

    # 10. Non-parametric path (include_low_re_margin=False) leaves lower-margin behavior unchanged.
    cid, field, perf = _build_field(500.0, 85.0)
    err, acc, elig, _ = _run_pipeline(cid, field, perf, corner_limit=0.05, cap=0.05, include_margin=False)
    assert err is None
    assert acc is not None and 'low_re_corners' not in acc
    assert elig['low_re_heat_share'] == {'A': None, 'B': None}
    assert elig['formal_eligible'] is False and elig['exploration_eligible'] is False
