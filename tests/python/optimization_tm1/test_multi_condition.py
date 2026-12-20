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
        # Pick positive local temperatures so local properties are well-defined and finite.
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
        # Solve local temperatures to keep exact relative cell heat weights [1, 2, 97].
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

    d_h = 0.004
    a_0 = 800.0
    l_cell_m = 0.007
    lower_w, upper_w = nu_re_window('water')
    lower_a, upper_a = nu_re_window('air')
    model_params = load_model_parameters()
    r_air = float(model_params['envelope']['r_air_default'])
    pr_air = float(model_params['nu']['pr_air'])
    laminar_floor = float(model_params['nu']['laminar_floor'])
    p_std = float(model_params['constants']['standard_pressure_pa'])

    # Find deterministic seed that reproduces raw ratio > 1.0 using local water properties at Tb.
    rng = np.random.default_rng(42)
    v_b = np.zeros(shape, dtype=np.float64)
    w_b = np.zeros(shape, dtype=np.float64)
    ts = np.full(shape, 320.0, dtype=np.float64)
    u_lo = 0.005  # Re ~ 23 < 90
    u_hi = 0.05   # Re ~ 234 >= 90
    water_model = get('water')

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
        u_flat = np.where(below_flat, u_lo, u_hi)
        rho_w = np.asarray(water_model.rho(tb_flat, p_std), dtype=float)
        mu_w = np.asarray(water_model.mu(tb_flat, p_std), dtype=float)
        k_w = np.asarray(water_model.k(tb_flat, p_std), dtype=float)
        cp_w = np.asarray(water_model.cp(tb_flat, p_std), dtype=float)
        re_w = rho_w * (u_flat + 1e-12) * d_h / mu_w
        nu_w = water_model.nu('Gyroid', np.maximum(re_w, 1.0), None, l_cell_m * 1000.0, d_h * 1000.0, cp_w * mu_w / k_w)
        hv_flat = a_0 * np.maximum(nu_w, laminar_floor) * k_w / d_h
        heat_flat = np.abs(hv_flat * stored_dt * volume.ravel())
        raw_ratio = float(np.sum(heat_flat[below_flat])) / float(np.sum(heat_flat))
        if raw_ratio > 1.0:
            found = True
            break
    assert found, 'test failed to reproduce NumPy pairwise-sum 1-ULP overshoot on stored Ts - Tb'

    below_3d = below_flat.reshape(shape)
    u_b = u_flat.reshape(shape)
    hv_b = hv_flat.reshape(shape)
    tb = tb_flat.reshape(shape)
    re_b_arr = re_w.reshape(shape)
    heat_stored = np.abs(hv_b * (ts - tb) * volume)
    assert float(np.sum(heat_stored[below_3d])) / float(np.sum(heat_stored)) > 1.0

    # Side A: air fully within [400, 17600] using local pressure and temperature.
    ta = np.full(shape, 360.0, dtype=np.float64)
    p_a = np.full(shape, 120000.0, dtype=np.float64)
    air_model = get('air')
    rho_a = p_a / (r_air * ta)
    mu_a = np.asarray(air_model.mu(ta, p_a), dtype=float)
    k_a = np.asarray(air_model.k(ta, p_a), dtype=float)
    u_a = np.full(shape, 10.0, dtype=np.float64)
    re_a_arr = rho_a * (u_a + 1e-12) * d_h / mu_a
    nu_a = air_model.nu('Gyroid', np.maximum(re_a_arr, 1.0), None, l_cell_m * 1000.0, d_h * 1000.0, pr_air)
    hv_a = a_0 * np.maximum(nu_a, laminar_floor) * k_a / d_h
    re_a_val = float(re_a_arr[0, 0, 0])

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
                'P_inA': 120000.0, 'P_inB': p_std,
                'thermal_geometry': {'uniform': {'D_h': d_h, 'A_0': a_0}},
                'prepared': {
                    'properties': {
                        'A': {'rho': float(rho_a[0, 0, 0]), 'mu': float(mu_a[0, 0, 0]), 'k': float(k_a[0, 0, 0]), 'cp': 1010.0},
                        'B': {'rho': float(rho_w[0]), 'mu': float(mu_w[0]), 'k': float(k_w[0]), 'cp': float(np.asarray(cp_w).reshape(-1)[0])},
                    },
                },
            },
            'design_fields': {'L_field_m': np.array(l_cell_m)},
        },
        fields={
            'ucA': u_a, 'vcA': v_b, 'wcA': w_b, 'h_vA': hv_a, 'Ta': ta, 'P_thermal_A': p_a,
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

    d_h = 0.004
    a_0 = 800.0
    l_cell = 0.007
    model_params = load_model_parameters()
    r_air = float(model_params['envelope']['r_air_default'])
    pr_air = float(model_params['nu']['pr_air'])
    laminar_floor = float(model_params['nu']['laminar_floor'])
    p_std = float(model_params['constants']['standard_pressure_pa'])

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
        props_inlet = {}
        for side in ('A', 'B'):
            fl = fluids[side]
            fl_model = get(fl)
            re_arr = re_map[side]
            t_arr = np.full(shape, 320.0 if fl == 'water' else 350.0, dtype=np.float64)
            if fl == 'water':
                t_arr[0, 0, 0] = 285.0
            fields['T' + side.lower()] = t_arr
            p_field = np.full(shape, 120000.0 if fl == 'air' else p_std, dtype=np.float64)
            if fl == 'air':
                fields['P_thermal_' + side] = p_field
            mu_loc = np.asarray(fl_model.mu(t_arr, p_field), dtype=float)
            k_loc = np.asarray(fl_model.k(t_arr, p_field), dtype=float)
            if fl == 'air':
                rho_loc = p_field / (r_air * t_arr)
                pr_loc = pr_air
                cp_in = 1010.0
            else:
                rho_loc = np.asarray(fl_model.rho(t_arr, p_field), dtype=float)
                cp_loc = np.asarray(fl_model.cp(t_arr, p_field), dtype=float)
                pr_loc = cp_loc * mu_loc / k_loc
                cp_in = float(cp_loc.reshape(-1)[0])
            props_inlet[side] = {
                'rho': float(rho_loc[0, 0, 0]), 'mu': float(mu_loc[0, 0, 0]),
                'k': float(k_loc[0, 0, 0]), 'cp': cp_in,
            }
            u_arr = re_arr * mu_loc / (rho_loc * d_h) - 1e-12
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
                key=lambda uv: abs(float(rho_loc[0, 0, 0]) * (abs(uv) + 1e-12) * d_h / float(mu_loc[0, 0, 0]) - target_re0),
            )
            fields['uc' + side] = u_arr
            fields['vc' + side] = np.zeros(shape, dtype=np.float64)
            fields['wc' + side] = np.zeros(shape, dtype=np.float64)
            re_actual = rho_loc * (np.abs(u_arr) + 1e-12) * d_h / mu_loc
            re_map[side] = re_actual
            nu_arr = fl_model.nu('Gyroid', np.maximum(re_actual, 1.0), None, l_cell * 1000.0, d_h * 1000.0, pr_loc)
            hv_arr = a_0 * np.maximum(nu_arr, laminar_floor) * k_loc / d_h
            if corrupt_hv_side == side:
                hv_arr = hv_arr * 1.05
            fields['h_v' + side] = hv_arr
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
            'prepared': {'properties': {side: dict(props_inlet[side]) for side in ('A', 'B')}},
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
    def _expected_share(field_obj, side_label: str) -> float:
        fl = field_obj.metadata['parameters']['fluid_type_' + side_label]
        lo, _ = nu_re_window(fl)
        fl_model = get(fl)
        tf_arr = np.asarray(field_obj.fields['T' + side_label.lower()], dtype=float)
        ts_arr = np.asarray(field_obj.fields['Ts'], dtype=float)
        hv_arr = np.asarray(field_obj.fields['h_v' + side_label], dtype=float)
        u_arr = np.asarray(field_obj.fields['uc' + side_label], dtype=float)
        p_arr = np.asarray(field_obj.fields['P_thermal_' + side_label], dtype=float) if fl == 'air' else p_std
        mu_arr = np.asarray(fl_model.mu(tf_arr, p_arr), dtype=float)
        rho_arr = p_arr / (r_air * tf_arr) if fl == 'air' else np.asarray(fl_model.rho(tf_arr, p_arr), dtype=float)
        re_arr = rho_arr * (np.abs(u_arr) + 1e-12) * d_h / mu_arr
        dx_g, dy_g, dz_g = (np.asarray(field_obj.grid['d' + ax], dtype=float) for ax in 'xyz')
        vol_g = dx_g[:, None, None] * dy_g[None, :, None] * dz_g[None, None, :]
        heat_arr = np.abs(hv_arr * (ts_arr - tf_arr) * vol_g)
        return float(np.sum(heat_arr[re_arr < lo])) / float(np.sum(heat_arr))

    matrix_cases = [
        (500.0, 85.0, True),
        (500.0, 70.0, False),
        (380.0, 70.0, False),
        (350.0, 85.0, False),
        (350.0, 70.0, False),
    ]
    for re_a0, re_b0, expect_strict in matrix_cases:
        cid, field, perf = _build_field(re_a0, re_b0)
        exp_a = _expected_share(field, 'A')
        exp_b = _expected_share(field, 'B')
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
    exp_swapped_a = _expected_share(field, 'A')
    err, acc, elig, _ = _run_pipeline(cid, field, perf)
    assert err is None and acc is not None and acc['strict_passed'] is True
    assert elig['formal_eligible'] is False and elig['exploration_eligible'] is True
    assert elig['low_re_heat_share']['A'] == pytest.approx(exp_swapped_a, abs=1e-4)
    assert elig['low_re_heat_share']['B'] == 0.0

    # 3. Corrupted h_v or missing velocity field on lower-margin row (strict=True) must fail.
    for kw in ({'corrupt_hv_side': 'B'}, {'drop_field': 'ucB'}):
        cid, field, perf = _build_field(500.0, 85.0, **kw)
        err, acc, elig, _ = _run_pipeline(cid, field, perf)
        assert err is not None and 'optimization qualification failed' in str(err)
        assert acc is not None and acc['passed'] is False and acc['strict_passed'] is True
        assert elig['formal_eligible'] is False and elig['exploration_eligible'] is False

    # 4. Explicit lower cap (0.05) rejects B=85 (share > 0.05) even though strict=True.
    cid, field, perf = _build_field(500.0, 85.0)
    exp_cap_b = _expected_share(field, 'B')
    err, acc, elig, _ = _run_pipeline(cid, field, perf, corner_limit=0.05, cap=0.05)
    assert err is not None and 'exceeds the limit' in str(err)
    assert acc is not None and acc['passed'] is False and acc['strict_passed'] is True
    assert elig['formal_eligible'] is False and elig['exploration_eligible'] is False
    assert elig['low_re_heat_share']['B'] == pytest.approx(exp_cap_b, abs=1e-4)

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
        # (re_a0, re_a_rest, re_b0, re_b_rest, expect_strict)
        (350.0, 16500.0, 85.0, 110.0, False),
        (380.0, 800.0, 70.0, 52000.0, False),
        (380.0, 16500.0, 110.0, 110.0, True),
        (500.0, 800.0, 85.0, 52000.0, True),
    ]
    for re_a0, re_a_rest, re_b0, re_b_rest, expect_strict in mixed_same_side_cases:
        cid, field, perf = _build_field(re_a0, re_b0, re_a_rest=re_a_rest, re_b_rest=re_b_rest)
        exp_a = _expected_share(field, 'A')
        exp_b = _expected_share(field, 'B')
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
        assert elig['low_re_heat_share']['B'] == pytest.approx(exp_b, abs=1e-4)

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
    for fluid_side, ab_lo, high_re in (
        ('A', 360.0, 16500.0),
        ('B', 81.0, 52000.0),
    ):
        last_margin = math.nextafter(ab_lo, -math.inf)
        first_outside = math.nextafter(last_margin, -math.inf)
        for re_val, expect_strict in ((ab_lo, True), (last_margin, True), (first_outside, False)):
            re_a0, re_b0 = (re_val, 110.0) if fluid_side == 'A' else (500.0, re_val)
            cid, field, perf = _build_field(re_a0, re_b0)
            exp_share = _expected_share(field, fluid_side)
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


def test_corner_admission_uses_outer_tol_K_and_rejects_out_of_bounds_lag(monkeypatch):
    from tm1.applications.optimization.multi_condition import _optimization_acceptance
    from tm1.model_configs.model_parameters import load_model_parameters
    from tm1.physical_models.fluid_props import get

    mp = load_model_parameters()
    r_air = float(mp['envelope']['r_air_default'])
    pr_air = float(mp['nu']['pr_air'])
    floor = float(mp['nu']['laminar_floor'])
    air = get('air')

    def _make_lag_case(*, outer_tol_k, last_dt, actual_lag):
        field, qualification, checks = _corner_sample(monkeypatch, pair=('air', 'water'))
        if outer_tol_k is not None:
            field.metadata['parameters']['outer_tol_K'] = outer_tol_k
        else:
            field.metadata['parameters'].pop('outer_tol_K', None)
        field.metadata['diagnostics'] = {'convergence_detail': {'outer_dT': [{'Ta': last_dt, 'Tb': 0.0}]}}

        # Re-evaluate side A h_v and nu_raw at T_prev = Ta + actual_lag for the fixed saved velocity.
        tf_a = np.asarray(field.fields['Ta'], dtype=float)
        t_prev = tf_a + actual_lag
        p_a = np.asarray(field.fields['P_thermal_A'], dtype=float)
        u_a = np.asarray(field.fields['ucA'], dtype=float)
        geom = field.metadata['parameters']['thermal_geometry']['uniform']
        dh, area = float(geom['D_h']), float(geom['A_0'])
        length = float(field.metadata['design_fields']['L_field_m'])
        mu_p = np.asarray(air.mu(t_prev, p_a), dtype=float)
        k_p = np.asarray(air.k(t_prev, p_a), dtype=float)
        rho_p = p_a / (r_air * t_prev)
        re_p = rho_p * (np.abs(u_a) + 1e-12) * dh / mu_p
        nu_p = np.maximum(
            air.nu('Gyroid', np.maximum(re_p, 1.0), None, length * 1000.0, dh * 1000.0, pr_air),
            floor,
        )
        field.fields['h_vA'] = area * (nu_p * k_p / dh)
        row_a = next(r for r in checks['final'] if r['side'] == 'A')
        row_a['minimum'] = [float(re_p.min()), []]
        row_a['maximum'] = [float(re_p.max()), []]
        row_a['low'] = int((re_p < row_a['bounds'][0]).sum())
        row_a['high'] = int((re_p > row_a['bounds'][1]).sum())
        return field, qualification

    # Configured 0.1 K tolerance with 0.05 K final outer step admits a 0.05 K lagged sample.
    field, qual = _make_lag_case(outer_tol_k=0.1, last_dt=0.05, actual_lag=0.05)
    verdict = _optimization_acceptance(field, qual, False, corner_limit=0.05)
    assert verdict['passed'] is True
    assert verdict['low_re_corners']['passed'] is True

    # A sample lagged by 0.08 K exceeds the recorded 0.05 K outer step and is rejected.
    field, qual = _make_lag_case(outer_tol_k=0.1, last_dt=0.05, actual_lag=0.08)
    verdict = _optimization_acceptance(field, qual, False, corner_limit=0.05)
    assert verdict['passed'] is False
    assert any('differs' in r for r in verdict['low_re_corners']['reasons'])

    # A final outer step exceeding configured outer_tol_K (0.15 > 0.1) is rejected.
    field, qual = _make_lag_case(outer_tol_k=0.1, last_dt=0.15, actual_lag=0.05)
    verdict = _optimization_acceptance(field, qual, False, corner_limit=0.05)
    assert verdict['passed'] is False
    assert any('outer_tol_K' in r for r in verdict['low_re_corners']['reasons'])

    # Default outer_tol_K (0.01 K) rejects an unconfigured 0.05 K final outer step.
    field, qual = _make_lag_case(outer_tol_k=None, last_dt=0.05, actual_lag=0.05)
    verdict = _optimization_acceptance(field, qual, False, corner_limit=0.05)
    assert verdict['passed'] is False
    assert any('outer_tol_K' in r for r in verdict['low_re_corners']['reasons'])


def test_corner_admission_encloses_nu_laminar_floor_kink_counterexample(monkeypatch):
    from tm1.applications.optimization.multi_condition import _optimization_acceptance
    from tm1.model_configs.model_parameters import load_model_parameters
    from tm1.physical_models.fluid_props import get

    mp = load_model_parameters()
    r_air = float(mp['envelope']['r_air_default'])
    pr_air = float(mp['nu']['pr_air'])
    floor = float(mp['nu']['laminar_floor'])
    air = get('air')

    field, qualification, checks = _corner_sample(monkeypatch, pair=('air', 'water'))
    # Set Gyroid air geometry with D_h / L = 0.5 and T_final = 320 K, outer_dT = 0.008 K.
    length = 0.007
    dh = 0.5 * length
    area = 1.0
    field.metadata['design_fields']['L_field_m'] = np.array(length)
    field.metadata['parameters']['thermal_geometry']['uniform'] = {'D_h': dh, 'A_0': area}
    field.metadata['parameters']['outer_tol_K'] = 0.01
    field.metadata['diagnostics'] = {'convergence_detail': {'outer_dT': [{'Ta': 0.008, 'Tb': 0.0}]}}

    t_final = np.full((3, 1, 1), 320.0, dtype=float)
    t_prev = np.full((3, 1, 1), 320.002, dtype=float)
    p_a = np.full((3, 1, 1), 101325.0, dtype=float)
    re_target = np.array([92.26331166864556, 500.0, 500.0]).reshape(3, 1, 1)
    rho_prev = p_a / (r_air * t_prev)
    mu_prev = np.asarray(air.mu(t_prev, p_a), dtype=float)
    k_prev = np.asarray(air.k(t_prev, p_a), dtype=float)
    u_a = re_target * mu_prev / (rho_prev * dh) - 1e-12
    nu_prev = np.maximum(
        air.nu('Gyroid', np.maximum(re_target, 1.0), None, length * 1000.0, dh * 1000.0, pr_air),
        floor,
    )
    hv_prev = area * (nu_prev * k_prev / dh)

    # Keep cell 0 heat share small (below 5% cap) while Ts != Ta.
    field.fields['Ta'] = t_final
    field.fields['Ts'] = np.array([320.01, 325.0, 325.0]).reshape(3, 1, 1)
    field.fields['P_thermal_A'] = p_a
    field.fields['ucA'] = u_a
    field.fields['vcA'] = np.zeros_like(u_a)
    field.fields['wcA'] = np.zeros_like(u_a)
    field.fields['h_vA'] = hv_prev

    # Recompute side B (water) consistently for the updated shared D_h and A_0.
    water = get('water')
    tb = np.full((3, 1, 1), 310.0, dtype=float)
    p_b = float(field.metadata['parameters']['P_inB'])
    re_b = np.full((3, 1, 1), 110.0, dtype=float)
    rho_b = np.asarray(water.rho(tb, p_b), dtype=float)
    mu_b = np.asarray(water.mu(tb, p_b), dtype=float)
    k_b = np.asarray(water.k(tb, p_b), dtype=float)
    pr_b = np.asarray(water.cp(tb, p_b), dtype=float) * mu_b / k_b
    nu_b = np.maximum(
        water.nu('Gyroid', re_b, None, length * 1000.0, dh * 1000.0, pr_b),
        floor,
    )
    field.fields['Tb'] = tb
    field.fields['ucB'] = re_b * mu_b / (rho_b * dh) - 1e-12
    field.fields['vcB'] = np.zeros_like(tb)
    field.fields['wcB'] = np.zeros_like(tb)
    field.fields['h_vB'] = area * (nu_b * k_b / dh)
    row_b = next(r for r in checks['final'] if r['side'] == 'B')
    row_b['minimum'] = [110.0, []]
    row_b['maximum'] = [110.0, []]
    row_b['low'] = 0
    row_b['high'] = 0
    row_b['status'] = 'within_original'
    row_b['within_limit'] = True

    row_a = next(r for r in checks['final'] if r['side'] == 'A')
    row_a['minimum'] = [float(re_target.min()), []]
    row_a['maximum'] = [float(re_target.max()), []]
    row_a['low'] = int((re_target < row_a['bounds'][0]).sum())
    row_a['high'] = int((re_target > row_a['bounds'][1]).sum())
    row_a['status'] = 'outside_limit'
    row_a['within_limit'] = False

    # Verify the cell sits strictly below a 3-point sample minimum at the Nu floor kink.
    hv_kink_scaled = float(hv_prev[0, 0, 0] * dh / area)
    assert hv_kink_scaled == pytest.approx(0.11964092217, rel=1e-9)

    verdict = _optimization_acceptance(field, qualification, False, corner_limit=0.05)
    assert verdict['passed'] is True
    assert verdict['low_re_corners']['passed'] is True

    # Perturbing h_v outside the sound interval must still be rejected.
    field.fields['h_vA'] = hv_prev * 0.999
    rejected = _optimization_acceptance(field, qualification, False, corner_limit=0.05)
    assert rejected['passed'] is False
    assert any('saved h_v differs' in r for r in rejected['low_re_corners']['reasons'])


def test_corner_admission_excludes_non_low_straddling_cells_and_disambiguates_via_hv(monkeypatch):
    from tm1.applications.optimization.multi_condition import _optimization_acceptance
    from tm1.model_configs.model_parameters import load_model_parameters
    from tm1.physical_models.fluid_props import get

    mp = load_model_parameters()
    r_air = float(mp['envelope']['r_air_default'])
    pr_air = float(mp['nu']['pr_air'])
    floor = float(mp['nu']['laminar_floor'])

    def _configure_side(field, checks, side, fluid, re_vals, heat_weights, *, dt_step=0.008, t_prev_delta=None):
        fl_model = get(fluid)
        shape = (3, 1, 1)
        vol = np.array([1.0, 2.0, 3.0]).reshape(shape)
        t_final = np.full(shape, 320.0, dtype=float)
        t_prev = t_final if t_prev_delta is None else (t_final + np.asarray(t_prev_delta, dtype=float).reshape(shape))
        p_val = float(field.metadata['parameters']['P_in' + side])
        p_arr = np.full(shape, p_val, dtype=float)
        geom = field.metadata['parameters']['thermal_geometry']['uniform']
        dh, area = float(geom['D_h']), float(geom['A_0'])
        length = float(field.metadata['design_fields']['L_field_m'])

        mu_p = np.asarray(fl_model.mu(t_prev, p_arr), dtype=float)
        k_p = np.asarray(fl_model.k(t_prev, p_arr), dtype=float)
        if fluid == 'air':
            rho_p = p_arr / (r_air * t_prev)
            pr_p = pr_air
        else:
            rho_p = np.asarray(fl_model.rho(t_prev, p_arr), dtype=float)
            pr_p = np.asarray(fl_model.cp(t_prev, p_arr), dtype=float) * mu_p / k_p

        re_arr = np.asarray(re_vals, dtype=float).reshape(shape)
        u_arr = re_arr * mu_p / (rho_p * dh) - 1e-12
        nu_p = np.maximum(
            fl_model.nu('Gyroid', np.maximum(re_arr, 1.0), None, length * 1000.0, dh * 1000.0, pr_p),
            floor,
        )
        hv_p = area * (nu_p * k_p / dh)

        # Pick Ts so |hv_p * (Ts - T_final) * vol| matches exact relative heat_weights.
        w_arr = np.asarray(heat_weights, dtype=float).reshape(shape)
        dt_ts = (w_arr / (hv_p * vol)) * 1e-2
        field.fields['T' + side.lower()] = t_final
        field.fields['P_thermal_' + side] = p_arr
        field.fields['uc' + side] = u_arr
        field.fields['vc' + side] = np.zeros(shape, dtype=float)
        field.fields['wc' + side] = np.zeros(shape, dtype=float)
        field.fields['h_v' + side] = hv_p
        field.fields['Ts'] = t_final + dt_ts

        row = next(r for r in checks['final'] if r['side'] == side)
        row['minimum'] = [float(re_arr.min()), []]
        row['maximum'] = [float(re_arr.max()), []]
        row['low'] = int((re_arr < row['bounds'][0]).sum())
        row['high'] = int((re_arr > row['bounds'][1]).sum())
        in_orig = re_arr.min() >= row['bounds'][0] and re_arr.max() <= row['bounds'][1]
        in_allowed = re_arr.min() >= row['allowed_bounds'][0] and re_arr.max() <= row['allowed_bounds'][1]
        row['status'] = 'within_original' if in_orig else ('within_margin' if in_allowed else 'outside_limit')
        row['within_limit'] = bool(in_allowed)

        diag = field.metadata.setdefault('diagnostics', {})
        cd = diag.setdefault('convergence_detail', {})
        outer_dt = cd.setdefault('outer_dT', [{'Ta': 0.0, 'Tb': 0.0}])
        outer_dt[-1]['T' + side.lower()] = dt_step
        return hv_p

    # 1. R63-B1 exact counterexample: water triggers dual-side check (cell 0 low, <5% heat);
    #    air has raw['low'] == 0, cell 1 has Re=400.01 at T=320 K (so re_min_c < 400 under
    #    outer_dT=0.008 K) with 20% of side A heat.
    field, qual, checks = _corner_sample(monkeypatch, pair=('air', 'water'))
    _configure_side(field, checks, 'A', 'air', [500.0, 400.01, 500.0], [2.0, 20.0, 78.0], dt_step=0.008)
    ts_shared = field.fields['Ts'].copy()
    _configure_side(field, checks, 'B', 'water', [60.0, 110.0, 110.0], [2.0, 20.0, 78.0], dt_step=0.0)
    field.fields['Ts'] = ts_shared
    verdict = _optimization_acceptance(field, qual, False, corner_limit=0.05)
    assert verdict['passed'] is True
    assert verdict['low_re_corners']['sides']['A']['cells_below'] == 0
    assert verdict['low_re_corners']['sides']['A']['heat_share'] == 0.0
    assert verdict['low_re_corners']['sides']['B']['cells_below'] == 1
    assert 0.0 < verdict['low_re_corners']['sides']['B']['heat_share'] <= 0.05

    # 2. Confirmed low-Re cell (Re=350, 2% heat) + high-heat straddling cell (Re=400.01, 20% heat),
    #    raw['low'] == 1 == low_min: must exclude the straddling cell and report ~2% share.
    field, qual, checks = _corner_sample(monkeypatch, pair=('air', 'water'))
    _configure_side(field, checks, 'A', 'air', [350.0, 400.01, 600.0], [2.0, 20.0, 78.0], dt_step=0.008)
    ts_a = field.fields['Ts'].copy()
    _configure_side(field, checks, 'B', 'water', [110.0, 110.0, 110.0], [10.0, 45.0, 45.0], dt_step=0.0)
    field.fields['Ts'] = ts_a
    verdict = _optimization_acceptance(field, qual, False, corner_limit=0.05)
    assert verdict['passed'] is True
    assert verdict['low_re_corners']['sides']['A']['cells_below'] == 1
    assert verdict['low_re_corners']['sides']['A']['heat_share'] == pytest.approx(0.02, abs=1e-4)

    # 3. Genuine ambiguity (low_min=0 < raw['low']=1 < low_max=2) on BOTH air and water:
    #    cell 0 is truly low (2% heat), cell 1 is truly above lower (20% heat), both straddle under dt=0.008 K.
    for side, fluid, other_side, other_fluid, re_pair in (
        ('A', 'air', 'B', 'water', [399.995, 400.005, 600.0]),
        ('B', 'water', 'A', 'air', [89.995, 90.005, 150.0]),
    ):
        field, qual, checks = _corner_sample(monkeypatch, pair=('air', 'water'))
        qual['optimization'] = {'passed': True, 'reasons': []}
        hv_orig = _configure_side(field, checks, side, fluid, re_pair, [2.0, 20.0, 78.0], dt_step=0.008)
        ts_target = field.fields['Ts'].copy()
        other_re = [110.0, 110.0, 110.0] if other_fluid == 'water' else [600.0, 600.0, 600.0]
        _configure_side(field, checks, other_side, other_fluid, other_re, [10.0, 45.0, 45.0], dt_step=0.0)
        field.fields['Ts'] = ts_target

        verdict = _optimization_acceptance(
            field, qual, False, corner_limit=0.05, include_low_re_margin=True)
        assert verdict['passed'] is True
        assert verdict['low_re_corners']['sides'][side]['cells_below'] == 1
        assert verdict['low_re_corners']['sides'][side]['heat_share'] == pytest.approx(0.02, abs=1e-4)

        # Tamper cell 0's h_v to correspond to T_prev shifted onto the non-low side while keeping raw['low']=1:
        # still inside [hv_min_c, hv_max_c] yet inconsistent with raw['low']=1 -> rejected.
        dt_flip = -0.005 if fluid == 'air' else 0.005
        fl_model = get(fluid)
        t_flip = np.full((3, 1, 1), 320.0 + dt_flip, dtype=float)
        p_arr = field.fields['P_thermal_' + side]
        geom = field.metadata['parameters']['thermal_geometry']['uniform']
        dh, area = float(geom['D_h']), float(geom['A_0'])
        length = float(field.metadata['design_fields']['L_field_m'])
        mu_f = np.asarray(fl_model.mu(t_flip, p_arr), dtype=float)
        k_f = np.asarray(fl_model.k(t_flip, p_arr), dtype=float)
        if fluid == 'air':
            rho_f = p_arr / (r_air * t_flip)
            pr_f = pr_air
        else:
            rho_f = np.asarray(fl_model.rho(t_flip, p_arr), dtype=float)
            pr_f = np.asarray(fl_model.cp(t_flip, p_arr), dtype=float) * mu_f / k_f
        re_f = rho_f * (np.abs(field.fields['uc' + side]) + 1e-12) * dh / mu_f
        nu_f = np.maximum(
            fl_model.nu('Gyroid', np.maximum(re_f, 1.0), None, length * 1000.0, dh * 1000.0, pr_f),
            floor,
        )
        hv_tampered = hv_orig.copy()
        hv_tampered[0, 0, 0] = float((area * (nu_f * k_f / dh))[0, 0, 0])
        field.fields['h_v' + side] = hv_tampered
        rejected = _optimization_acceptance(
            field, qual, False, corner_limit=0.05, include_low_re_margin=True)
        assert rejected['passed'] is False
        assert any('inconsistent with final nu_raw low count' in r for r in rejected['low_re_corners']['reasons'])
