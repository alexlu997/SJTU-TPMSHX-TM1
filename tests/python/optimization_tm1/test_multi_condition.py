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
    from types import SimpleNamespace
    from tm1.model_configs.model_parameters import load_model_parameters
    from tm1.physical_models.fluid_props import get

    shape = (3, 1, 1)
    grid = dict(dimension=3, dx=np.array([1., 2., 3.]), dy=np.ones(1), dz=np.ones(1))
    diameter, area, length = 1., 1., 1.
    if spatial:
        diameter = np.array([.6, .9, 1.2]).reshape(shape)
        area = np.array([.8, 1.1, 1.4]).reshape(shape)
        length = np.array([.9, 1.6, 1.3]).reshape(shape)
    model_params = load_model_parameters()
    r_air = float(model_params['envelope']['r_air_default'])
    pr_air = float(model_params['nu']['pr_air'])
    p_std = float(model_params['constants']['standard_pressure_pa'])
    params = dict(tpms_type='Gyroid', fluid_type_A=pair[0], fluid_type_B=pair[1], continuous_field=spatial,
                  P_inA=p_std, P_inB=p_std,
                  thermal_geometry={('fields' if spatial else 'uniform'): dict(D_h=diameter, A_0=area)},
                  prepared=dict(properties={s: dict(rho=1., mu=1., k=1., cp=1.) for s in 'AB'}))
    ts = np.full(shape, 320., dtype=float)
    field = SimpleNamespace(grid=grid, fields={'Ts': ts},
                            metadata=dict(parameters=params, design_fields=dict(L_field_m=length)))
    checks = dict(inlet=[], final=[])
    for side, fluid in zip('AB', pair):
        bounds, allowed = ([400., 16000.], [360., 17600.]) if fluid == 'air' else ([90., 51000.], [81., 56100.])
        re = np.array(([500., 18000. if high_air else 800., 1000.] if fluid == 'air' else
                       [12., 85., 56500. if high_water else 110.])).reshape(shape)
        t_local = np.array([310., 330., 300.] if fluid == 'water' else [340., 350., 360.]).reshape(shape)
        p_local = np.full(shape, 120000. if fluid == 'air' else p_std, dtype=float)
        if fluid == 'air':
            field.fields['P_thermal_' + side] = p_local
        fl_model = get(fluid)
        mu_loc = np.asarray(fl_model.mu(t_local, p_local), dtype=float)
        k_loc = np.asarray(fl_model.k(t_local, p_local), dtype=float)
        if fluid == 'air':
            rho_loc = p_local / (r_air * t_local)
            pr_loc = pr_air
            nu = 1.28 * .126 * pr_loc**(1/3) * re**.7898 * (diameter / length)**.2409
        else:
            rho_loc = np.asarray(fl_model.rho(t_local, p_local), dtype=float)
            cp_loc = float(fl_model.cp(t_local, p_local))
            pr_loc = cp_loc * mu_loc / k_loc
            nu = .3941 * re**.6435 * pr_loc**(1/3)
        hv = np.maximum(nu, 4.36) * k_loc * area / diameter
        for axis in 'uvw':
            field.fields[axis + 'c' + side] = re * mu_loc / (rho_loc * diameter) - 1e-12 if axis == 'u' else np.zeros(shape)
        field.fields['h_v' + side] = hv
        target_q_per_v = np.array([1., -1., 97. / 3.]).reshape(shape)
        for _ in range(15):
            mu_loc = np.asarray(fl_model.mu(t_local, p_local), dtype=float)
            k_loc = np.asarray(fl_model.k(t_local, p_local), dtype=float)
            if fluid == 'air':
                rho_loc = p_local / (r_air * t_local)
                nu = 1.28 * .126 * pr_air**(1/3) * re**.7898 * (diameter / length)**.2409
            else:
                rho_loc = np.asarray(fl_model.rho(t_local, p_local), dtype=float)
                cp_loc = float(fl_model.cp(t_local, p_local))
                nu = .3941 * re**.6435 * (cp_loc * mu_loc / k_loc)**(1/3)
            hv = np.maximum(nu, 4.36) * k_loc * area / diameter
            t_local = ts - (target_q_per_v * 1e-2) / hv
        mu_loc = np.asarray(fl_model.mu(t_local, p_local), dtype=float)
        k_loc = np.asarray(fl_model.k(t_local, p_local), dtype=float)
        if fluid == 'air':
            rho_loc = p_local / (r_air * t_local)
            nu = 1.28 * .126 * pr_air**(1/3) * re**.7898 * (diameter / length)**.2409
        else:
            rho_loc = np.asarray(fl_model.rho(t_local, p_local), dtype=float)
            cp_loc = float(fl_model.cp(t_local, p_local))
            nu = .3941 * re**.6435 * (cp_loc * mu_loc / k_loc)**(1/3)
        hv = np.maximum(nu, 4.36) * k_loc * area / diameter
        for axis in 'uvw':
            field.fields[axis + 'c' + side] = re * mu_loc / (rho_loc * diameter) - 1e-12 if axis == 'u' else np.zeros(shape)
        field.fields['h_v' + side] = hv
        field.fields['T' + side.lower()] = t_local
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





