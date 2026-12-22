from dataclasses import replace
import csv, json
import numpy as np
import pytest

from tm1.applications.optimization import mass_design as mass, multi_condition_optimizer as search
from tm1.data_types.portable_data import mutable_data
from tests.python.support.gui_worker_support import _synthetic_results
from tests.python.support.optimization_support import _conditions, _fake_batches

def requirements(ids=('flow-0', 'flow-1')):
    return dict(solid_density_kg_m3=8000., conditions={n: dict(Q_min_W=100., dP_A_max_Pa=10., dP_B_max_Pa=20.) for n in ids})

def _run_opt(tmp_path, name='source', conditions=None, **kw):
    return search.run_multi_condition_optimization(_conditions() if conditions is None else conditions, output_dir=tmp_path / name, workers=1, **kw)

def _resume_opt(tmp_path, src='source/optimization.json', out='resumed'):
    return search.resume_multi_condition_optimization(tmp_path / src, output_dir=tmp_path / out, workers=1)

def _synth_field(dimension, eps, monkeypatch):
    field, performance = _synthetic_results(dimension)
    metadata = mutable_data(field.metadata)
    metadata['quantity_basis'] = 'per_unit_depth' if dimension == 2 else 'total'
    metadata['design_fields']['eps_arr'] = eps
    field = replace(field, metadata=metadata)
    monkeypatch.setattr(mass, 'load_result', lambda _: field)
    return field, performance

def _fake_mass_batches(monkeypatch):
    calls = _fake_batches(monkeypatch, fail_indices=(2,))
    evaluate = search.evaluate_compact_condition_batch
    def batch(*args, **kwargs):
        result = evaluate(*args, **kwargs)
        if kwargs.get('baseline') is not None:
            result['summaries'] = dict(index=int(kwargs['output_dir'].name.removeprefix('design_')))
        return result
    def observation(summaries, fixed):
        idx = summaries['index']
        obj = dict(core_mass_kg=10. - idx, heat_shortfall=.1 if idx == 1 else -.1, pressure_excess_A=-.2, pressure_excess_B=-.3)
        return obj, {n: dict(residuals=[obj[k] for k in mass.CONSTRAINT_KEYS], feasible=idx != 1) for n in fixed['conditions']}
    monkeypatch.setattr(search, 'evaluate_compact_condition_batch', batch)
    monkeypatch.setattr(search, 'mass_observation', observation)
    return calls

def _patch_bo_propose(monkeypatch, *, check_qlognei=False):
    monkeypatch.setattr(search, '_bo_versions', lambda: {})
    observed = []
    def propose(X, Y, lower, upper, reference, **kwargs):
        observed.append(Y.copy())
        if check_qlognei:
            assert kwargs['method'] == 'qlognei' and reference is None
        return np.asarray([lower + .4 * (upper - lower)])
    monkeypatch.setattr(search, '_propose_bo', propose)
    return observed

def _assert_export_counts(report, output, *, budget, evaluated, usable):
    from openpyxl import load_workbook
    from tm1.applications.optimization.export_ntop_csv import export_study_design
    from tm1.applications.optimization.pareto_io import export_pareto_data
    export_pareto_data(report, output / 'data.csv')
    with (output / 'data.csv').open(encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == usable and all(int(r['design_budget']) == budget and int(r['n_evaluated']) == evaluated for r in rows)
    export_pareto_data(report, output / 'data.xlsx')
    book = load_workbook(output / 'data.xlsx', read_only=True)
    try:
        metadata = dict(book['metadata'].values)
        assert metadata['design_budget'] == budget and metadata['n_evaluated'] == evaluated
    finally:
        book.close()
    export_study_design(report, report['pareto_indices'][0], output / 'geometry', (3,) * report['dimension'])
    source = json.loads((output / 'geometry/provenance.json').read_text())['source']
    assert source['design_budget'] == budget and source['n_evaluated'] == evaluated

@pytest.mark.parametrize('dimension', [2, 3])
def test_mass_and_heat_use_physical_depth_and_nonuniform_cells(tmp_path, monkeypatch, dimension):
    shape = (2, 3) if dimension == 2 else (2, 3, 4)
    eps = np.linspace(.6, .9, np.prod(shape)).reshape(shape)
    field, performance = _synth_field(dimension, eps, monkeypatch)
    config = _conditions(dimension)[0][1].to_dict()
    config['geometry']['Lz_m'] = .05
    limit = requirements(('one',))
    limit['conditions']['one']['Q_min_W'] = 5. if dimension == 2 else 100.
    values, checks = mass.mass_observation(
        {'one': dict(config_snapshot=config, performance=performance, result_file=tmp_path / 'synthetic-result.h5')}, limit)
    expected = sum((1 - eps[idx]) * np.prod([field.grid['d' + ax][i] for ax, i in zip('xyz', idx)]) * 8000. * (.05 if dimension == 2 else 1.)
                   for idx in np.ndindex(shape))
    assert values['core_mass_kg'] == pytest.approx(expected) and checks['one']['Q_W'] == limit['conditions']['one']['Q_min_W']
    assert checks['one']['feasible'] and [values[k] for k in mass.CONSTRAINT_KEYS] == [0., 0., 0.]

def test_one_condition_or_side_cannot_hide_behind_an_average(tmp_path, monkeypatch):
    _, performance = _synth_field(3, np.full((2, 3, 4), .8), monkeypatch)
    path = tmp_path / 'synthetic-result.h5'
    summaries = {n: dict(config_snapshot=cfg.to_dict(), performance=performance, result_file=path) for n, cfg, *_ in _conditions(3)}
    metrics = {**performance.metrics, **{k: replace(performance.metrics[k], value=v) for k, v in (('Q_B', -200.), ('dP_A', 15.), ('dP_B', 5.))}}
    summaries['flow-1']['performance'] = replace(performance, metrics=metrics)
    values, checks = mass.mass_observation(summaries, requirements())
    assert values['pressure_excess_A'] == .5 and values['pressure_excess_B'] == values['heat_shortfall'] == 0.
    assert checks['flow-0']['feasible'] and not checks['flow-1']['feasible']
    summaries['flow-1']['performance'] = replace(performance, metrics={**metrics, 'Q_B': replace(metrics['Q_B'], value=100.)})
    assert mass.mass_observation(summaries, requirements())[0]['heat_shortfall'] == 2.

@pytest.mark.parametrize('mutate', [
    lambda r: r.update(solid_density_kg_m3=float('nan')), lambda r: r.update(solid_density_kg_m3=True),
    lambda r: r.update(allow_nu_re_extrapolation=1), lambda r: r.update(allow_nu_re_extrapolation='yes'),
    lambda r: r['conditions'].pop('flow-1'), lambda r: r['conditions']['flow-0'].update(Q_min_W=0.),
    lambda r: r['conditions']['flow-0'].update(dP_B_max_Pa=float('inf')), lambda r: r['conditions']['flow-0'].update(T_out_A_min_K=0.),
    lambda r: r['conditions']['flow-0'].update(T_out_B_min_K=320., T_out_B_max_K=310.),
    lambda r: r['conditions']['flow-0'].update(P_out_A_min_Pa=2e5, P_out_A_max_Pa=1e5),
    lambda r: r['conditions']['flow-0'].update(P_out_B_max_Pa=True), lambda r: r['conditions']['flow-0'].update(T_out_A_min_C=20.),
])
def test_invalid_limits_fail_before_native_evaluation(tmp_path, monkeypatch, mutate):
    fixed = requirements()
    mutate(fixed)
    monkeypatch.setattr(search, 'evaluate_compact_condition_batch', lambda *a, **k: pytest.fail('invalid limits ran'))
    with pytest.raises(ValueError):
        search.run_multi_condition_optimization(_conditions(), output_dir=tmp_path / 'unused', method='sobol', n_init=1, n_iter=0, mass_requirements=fixed)
    assert not (tmp_path / 'unused').exists()

@pytest.mark.parametrize('dimension', [2, 3])
def test_optional_outlet_limits_keep_side_units_and_condition_identity(tmp_path, monkeypatch, dimension):
    from tm1.data_types.metric_spec import MetricSpec
    from tm1.data_types.performance_result import MetricValue
    _, performance = _synth_field(dimension, np.full((2, 3) if dimension == 2 else (2, 3, 4), .8), monkeypatch)
    metrics = {**performance.metrics, 'P_out_A': MetricValue(2e5, MetricSpec('P_out_A', 'Pa', 'pressure_face_v1')),
               'P_out_B': MetricValue(1e6, MetricSpec('P_out_B', 'Pa', 'pressure_face_v1'))}
    performance = replace(performance, metrics=metrics)
    config = _conditions(dimension)[0][1].to_dict()
    config['geometry']['Lz_m'] = .05
    fixed = requirements()
    for row in fixed['conditions'].values(): row['Q_min_W'] = 5. if dimension == 2 else 100.
    fixed['conditions']['flow-0'].update(T_out_A_min_K=329., T_out_A_max_K=331., P_out_B_min_Pa=9e5, P_out_B_max_Pa=1.1e6)
    fixed['conditions']['flow-1'].update(T_out_B_min_K=311., P_out_A_max_Pa=199999.)
    summaries = {n: dict(config_snapshot=config, performance=performance, result_file=tmp_path / n) for n in fixed['conditions']}
    values, checks = mass.mass_observation(summaries, mass.validate_mass_requirements(fixed, summaries))
    assert checks['flow-0']['feasible'] and not checks['flow-1']['feasible'] and checks['flow-0']['P_out_B_Pa'] == 1e6 and checks['flow-1']['T_out_B_K'] == 310.
    assert values['outlet_temperature_shortfall_A'] == pytest.approx(1. - 330. / 329.) and values['outlet_pressure_shortfall_B'] == pytest.approx(1. - 1e6 / 9e5)
    assert values['outlet_temperature_shortfall_B'] > 0. and values['outlet_pressure_excess_A'] > 0.
    assert len(checks['flow-0']['constraint_keys']) == 7 and len(checks['flow-1']['constraint_keys']) == 5
    metrics['P_out_A'] = replace(metrics['P_out_A'], status='insufficient_data', value=None, reason='test pressure evidence missing')
    summaries['flow-1']['performance'] = replace(performance, metrics=metrics)
    with pytest.raises(ValueError, match='P_out_A needs a current available native metric'):
        mass.mass_observation(summaries, fixed)

def test_outlet_violation_trains_model_but_blocks_selection_and_survives_resume(tmp_path, monkeypatch):
    from tm1.applications.optimization.pareto_io import export_pareto_data
    _fake_mass_batches(monkeypatch)
    observed, original = _patch_bo_propose(monkeypatch), search.mass_observation
    def observation(summaries, fixed):
        values, checks = original(summaries, fixed)
        idx = summaries['index']
        values['heat_shortfall'], values['outlet_temperature_shortfall_B'] = -.1, (.1 if idx == 1 else -.2)
        for row in checks.values(): row.update(residuals=[-.1, -.2, -.3, values['outlet_temperature_shortfall_B']], feasible=idx != 1)
        return values, checks
    monkeypatch.setattr(search, 'mass_observation', observation)
    fixed = requirements()
    fixed['conditions']['flow-1']['T_out_B_min_K'] = 310.
    result = _run_opt(tmp_path, method='qlognei', n_init=3, n_iter=1, mass_requirements=fixed)
    assert observed[0].shape == (2, 5) and observed[0][1, -1] == .1 and result['history'][1]['feasible'] is False
    assert result['pareto_indices'] == [3] and result['model_objectives'][-1] == 'outlet_temperature_shortfall_B'
    resumed = _resume_opt(tmp_path)
    assert resumed['history'] == result['history']
    _assert_export_counts(resumed, tmp_path / 'exports', budget=4, evaluated=4, usable=3)
    resumed['history'][1]['feasible'] = True
    with pytest.raises(ValueError, match='every constraint'):
        export_pareto_data(resumed, tmp_path / 'invalid.csv')

def test_infeasible_designs_train_model_but_cannot_be_selected_and_resume(tmp_path, monkeypatch):
    calls, observed = _fake_mass_batches(monkeypatch), _patch_bo_propose(monkeypatch, check_qlognei=True)
    result = _run_opt(tmp_path, method='qlognei', n_init=3, n_iter=1, mass_requirements=requirements())
    assert (result['status'], result['n_usable'], result['n_feasible'], result['pareto_indices']) == ('completed', 3, 2, [3])
    np.testing.assert_array_equal(observed[0], [[-10., -.1, -.2, -.3], [-9., .1, -.2, -.3]])
    resumed = _resume_opt(tmp_path)
    assert len(calls) == 5 and resumed['history'] == result['history'] and resumed['mass_requirements'] == result['mass_requirements'] and resumed['pareto_indices'] == [3]
    _assert_export_counts(resumed, tmp_path / 'exports', budget=4, evaluated=4, usable=3)
    saved = tmp_path / 'source/optimization.json'
    changed = json.loads(saved.read_text())
    changed['mass_requirements']['conditions']['flow-0']['Q_min_W'] = 99.
    saved.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='mass_requirements'):
        _resume_opt(tmp_path, out='changed')

def test_no_feasible_result_is_explicit(tmp_path, monkeypatch):
    _fake_mass_batches(monkeypatch)
    observe = search.mass_observation
    monkeypatch.setattr(search, 'mass_observation', lambda *a: (lambda o, c: ({**o, 'heat_shortfall': .2}, c))(*observe(*a)))
    result = _run_opt(tmp_path, 'none', method='sobol', n_init=2, n_iter=0, mass_requirements=requirements())
    assert (result['status'], result['n_usable'], result['n_feasible'], result['pareto_indices']) == ('completed', 2, 0, [])

@pytest.mark.parametrize('fixed_cell', [False, True])
def test_real_constrained_acquisition_selects_a_complete_design(tmp_path, monkeypatch, fixed_cell):
    pytest.importorskip('botorch', reason='requires the locked BO environment')
    calls = _fake_mass_batches(monkeypatch)
    result = _run_opt(tmp_path, 'bo', method='qlognei', n_init=4, n_iter=1, seed=7,
                      mass_requirements=requirements(), field_spec={'L_bounds': [7., 7.]} if fixed_cell else None)
    assert (result['status'], result['n_evaluated'], result['n_usable'], len(calls)) == ('completed', 5, 4, 6)
    chosen = result['history'][-1]['x_decision']
    assert result['proposals'][0]['x_decisions'] == [chosen] and calls[-1][0][0][1].zones.config['x_decision'] == chosen
    assert np.isfinite(result['history'][-1]['model_y']).all()
    if fixed_cell:
        assert chosen[:len(chosen) // 2] == [7.] * (len(chosen) // 2) and result['field_spec']['L_bounds'] == [7., 7.]

def test_search_rejects_two_fixed_fields_before_evaluation(tmp_path, monkeypatch):
    monkeypatch.setattr(search, 'evaluate_compact_condition_batch', lambda *a, **k: pytest.fail('fixed design ran'))
    with pytest.raises(ValueError, match='at least one variable field'):
        search.run_multi_condition_optimization(_conditions(), output_dir=tmp_path / 'fixed', method='sobol', field_spec={'L_bounds': [7., 7.], 't_bounds': [.6, .6]})
    assert not (tmp_path / 'fixed').exists()

def test_mass_search_carries_nu_re_policy_through_batches_and_recovery(tmp_path, monkeypatch):
    _fake_mass_batches(monkeypatch)
    original, policies = search.evaluate_compact_condition_batch, []
    monkeypatch.setattr(search, 'evaluate_compact_condition_batch', lambda *a, **kw: (policies.append(kw['allow_nu_re_extrapolation']), original(*a, **kw))[1])
    fixed = dict(requirements(), allow_nu_re_extrapolation=True)
    result = _run_opt(tmp_path, method='sobol', n_init=2, n_iter=0, mass_requirements=fixed)
    assert policies == [True, True, True]
    resumed = _resume_opt(tmp_path)
    assert resumed['mass_requirements'] == result['mass_requirements'] == fixed and policies == [True] * 6

@pytest.mark.parametrize('topology', ['Gyroid', 'Diamond'])
@pytest.mark.parametrize('model_name', ['tpms_geometry', 'co2_correlations'])
def test_geometry_bound_covers_clipped_interior_and_edge_points(topology, model_name):
    from importlib import import_module
    model = import_module('tm1.physical_models.' + model_name)
    lengths, walls = [5.3, 7.4], [.33, .57]
    bound = model.minimum_solid_geometry(topology, lengths, walls)
    geometry = model.geometry if model_name == 'co2_correlations' else model.compute_geometry
    for length in np.linspace(*lengths, 7):
        for wall in np.linspace(*walls, 7):
            assert geometry(topology, length, wall)['epsilon'] <= bound['epsilon'] + 1e-14
    assert lengths[0] <= bound['L_mm'] <= lengths[1] and walls[0] <= bound['t_mm'] <= walls[1]

@pytest.mark.parametrize('fluid,model_name', [('air', 'tpms_geometry'), ('sco2', 'tpms_geometry'), ('co2', 'co2_correlations')])
def test_mass_bound_uses_the_fluid_geometry_model(monkeypatch, fluid, model_name):
    from tm1.physical_models import co2_correlations, tpms_geometry
    config = replace(_conditions()[0][1], fluid_A=replace(_conditions()[0][1].fluid_A, type=fluid))
    for model in (co2_correlations, tpms_geometry):
        selected = model.__name__.rsplit('.', 1)[-1] == model_name
        def minimum(*args, sel=selected):
            assert sel, 'The bound used another fluid geometry model'
            return dict(L_mm=7.1, t_mm=.58, epsilon=.8)
        monkeypatch.setattr(model, 'minimum_solid_geometry', minimum)
    bound = mass.mass_lower_bound(config, dict(L_bounds=[6.9, 7.1], t_bounds=[.58, .6]), 8000., 9)
    assert bound['geometry_model'] == model_name and bound['x_decision'] == [7.1] * 9 + [.58] * 9
    assert bound['mass_kg'] == pytest.approx(8000. * config.geometry.L_dom_m * config.geometry.H_dom_m * config.geometry.Lz_m * .2)

@pytest.mark.parametrize('dimension', [2, 3])
@pytest.mark.parametrize('method', ['qlognei', 'sobol'])
@pytest.mark.parametrize('heat_margin', [-.1, 0., 1e-15])
def test_mass_bound_stop_requires_every_hard_limit_and_survives_resume(tmp_path, monkeypatch, dimension, method, heat_margin):
    calls, snapshots = _fake_mass_batches(monkeypatch), []
    monkeypatch.setattr(search, '_bo_versions', lambda: {})
    conditions, spec = _conditions(dimension), dict(L_bounds=[7., 7.], t_bounds=[.3, .6])
    bound = mass.mass_lower_bound(conditions[0][1], spec, 8000., 9 if dimension == 2 else 27)
    def observe(summaries, fixed):
        idx = summaries['index']
        res = [heat_margin if idx == 1 else -.1, -.2, -.3]
        return (dict(core_mass_kg=bound['mass_kg'] * (1. if idx == 1 else 1.5), **dict(zip(mass.CONSTRAINT_KEYS, res))),
                {n: dict(residuals=res, feasible=all(v <= 0 for v in res)) for n in fixed['conditions']})
    monkeypatch.setattr(search, 'mass_observation', observe)
    result = _run_opt(tmp_path, conditions=conditions, method=method, n_init=4, n_iter=0,
                      field_spec=spec, mass_requirements=requirements(), on_update=snapshots.append)
    attained = heat_margin <= 0
    assert result['status'] == 'completed' and result['design_budget'] == 4 and result['n_evaluated'] == (2 if attained else 4)
    assert (result.get('stop_reason') == 'mass_lower_bound') == attained and result['initial_designs'][1] == bound['x_decision']
    assert result['mass_lower_bound'] == bound and snapshots[-1]['eta_s'] == 0.
    before = len(calls)
    resumed = _resume_opt(tmp_path)
    assert len(calls) == before and resumed['history'] == result['history'] and resumed.get('stop_reason') == result.get('stop_reason')
    if attained:
        _assert_export_counts(resumed, tmp_path / 'exports', budget=4, evaluated=2, usable=2)

def test_minimum_mass_uniform_seed_needs_no_duplicate_candidate(tmp_path, monkeypatch):
    calls = _fake_mass_batches(monkeypatch)
    conditions = [(n, replace(cfg, geometry=replace(cfg.geometry, t_wall_mm=.3)), a, b) for n, cfg, a, b in _conditions()]
    spec = dict(L_bounds=[7., 7.], t_bounds=[.3, .6])
    bound = mass.mass_lower_bound(conditions[0][1], spec, 8000., 9)
    monkeypatch.setattr(search, 'mass_observation', lambda s, fixed: (
        dict(core_mass_kg=bound['mass_kg'], **dict.fromkeys(mass.CONSTRAINT_KEYS, 0.)),
        {n: dict(residuals=[0., 0., 0.], feasible=True) for n in fixed['conditions']}))
    result = _run_opt(tmp_path, conditions=conditions, method='sobol', n_init=4, n_iter=0, field_spec=spec, mass_requirements=requirements())
    assert result['n_evaluated'] == 1 and len(calls) == 2 and result['stop_reason'] == 'mass_lower_bound'

def test_old_mass_checkpoint_keeps_its_frozen_sobol_sequence(tmp_path, monkeypatch):
    from scipy.stats import qmc
    calls = _fake_mass_batches(monkeypatch)
    result = _run_opt(tmp_path, method='sobol', n_init=2, n_iter=0, seed=19, mass_requirements=requirements())
    source = tmp_path / 'source'
    frozen = json.loads((source / 'optimization-input.json').read_text())
    for record in (result, frozen):
        record.pop('initial_design_policy'); record.pop('mass_lower_bound')
    lower, upper = np.asarray([4.] * 9 + [.3] * 9), np.asarray([8.] * 9 + [.6] * 9)
    result['initial_designs'][1] = result['history'][1]['x_decision'] = (
        lower + qmc.Sobol(d=18, scramble=True, seed=19).random_base2(0)[0] * (upper - lower)).tolist()
    (source / 'optimization.json').write_text(json.dumps(result))
    (source / 'optimization-input.json').write_text(json.dumps(frozen))
    resumed = _resume_opt(tmp_path)
    assert len(calls) == 3 and resumed['history'] == result['history'] and 'mass_lower_bound' not in resumed and 'initial_design_policy' not in resumed
