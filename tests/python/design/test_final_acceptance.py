"""Final sizing evidence, not the search's candidate, controls recommendation."""
from dataclasses import replace
import math
import pickle
from types import SimpleNamespace

import pytest

from tm1.applications.design import sizing
from tm1.applications.design.cases import DesignCase
from tm1.applications.design.forward import ForwardResult
from tm1.applications.design.report import detail_rows, summary_rows
from tm1.applications.design.select import pareto_tags
from tm1.data_types.metric_spec import MetricSpec
from tm1.data_types.performance_result import MetricValue
from tm1.run_control.diagnostics import diagnostic_record


def _budget(stop=1, iterations=7):
    """Return the native budget notice of an unconverged final pass."""
    return (diagnostic_record('quick.thermal_budget', 'Quick-design thermal solve did not converge.', dict(
        severity='warning', route='quick_design', stage='final_thermal', source=('thermal_pass',),
        iterations=iterations, residual=.1, stop=stop, **{'pass': 'mean'})),)


_CANDIDATE = dict(phase='final', stage='final_forward', topology='Diamond', L_cell_mm=6., t_wall_mm=.4,
                  condition_id=1)


@pytest.mark.parametrize('change,reason,code,evidence', [
    ({}, '', None, None),
    ({'T_out_hot': 370.}, 'T_out>target', 'quick.outlet_above_target', dict(T_out_hot_K=370., T_target_K=350.)),
    ({'run_status': {'converged': False}, 'diagnostic_records': _budget()}, 'not-converged',
     'quick.not_converged_final', dict(stop=1, iterations=7)),
    ({'run_status': {}, 'diagnostic_records': _budget(2, 9)}, 'not-converged',
     'quick.not_converged_final', dict(stop=2, iterations=9)),
    ({'dP_hot_frac': .06}, 'dP>lim', 'quick.pressure_final',
     dict(limiting_sides=('A',), dP_hot_frac=.06, dP_cold_frac=.01, dP_hot_limit_frac=.05, dP_cold_limit_frac=.05)),
    ({'dP_cold_frac': .06}, 'dP>lim', 'quick.pressure_final', dict(limiting_sides=('B',))),
    ({'dP_hot_frac': .06, 'dP_cold_frac': .07}, 'dP>lim', 'quick.pressure_final',
     dict(limiting_sides=('A', 'B'), dP_hot_frac=.06, dP_cold_frac=.07)),
    ({'Re_hot': float('nan')}, 'nonfinite', 'quick.nonfinite_final', dict(metric_names=('Re_hot',))),
])
def test_final_case_controls_feasibility_and_report(monkeypatch, change, reason, code, evidence):
    condition = DesignCase(1, 'air', 400., 101325., .01, 'air', 300., 101325., .01,
                           None, .05, .05, dT=50.)
    good = ForwardResult(340., 330., 600., 600., .01, .01, 1000., 1000.,
                         run_status={'converged': True},
                         energy_imbalance=MetricValue(0., MetricSpec('energy_imbalance_rel', '1')))
    def forward(*args, tol=sizing.LTNE_TOL, **kwargs):
        return replace(good, **change) if tol == sizing.LTNE_TOL else good
    monkeypatch.setattr(sizing, 'forward', forward)
    monkeypatch.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7, 'epsilon_A': .35, 'D_h': .003})
    monkeypatch.setattr(sizing, 'dP_fracs', lambda *a, **kw: (.01, .01))
    d = sizing.size_fixed_cell([condition], 'Diamond', 6., .4)
    assert d.feasible is (not reason)
    records = d.percase[0]['acceptance_records']
    assert d.code == code and d.details == records
    assert [record['message'] for record in records] == d.percase[0]['acceptance_reasons']
    if code is not None:
        facts = records[0]['details']
        assert {key: facts[key] for key in (*_CANDIDATE, *evidence)} == dict(_CANDIDATE, **evidence)
        assert (facts['span_m'], facts['Lx_m']) == (d.s, d.Lx)
    if d.feasible:
        light = sizing.size_fixed_cell([condition], 'Diamond', 6., .4, rho_s=2700.)
        assert light.feasible and light.V == d.V
        assert d.weight == pytest.approx(.3 * d.V * 7900.)
        assert light.weight == pytest.approx(.3 * d.V * 2700.)
    assert reason in d.reason
    tags = pareto_tags([d])
    assert bool(tags) is (not reason)
    assert summary_rows([d], tags)[0]['可行'] == ('否' if reason else '是')
    assert summary_rows([d], tags)[0]['失败代码'] == (code or '')
    details = detail_rows([d])
    assert len(details) == 1  # Failed final evidence is still exported.
    assert reason in details[0]['终验']
    assert details[0]['终验代码'] == (code or '')
    assert details[0]['冷侧换热量_W'] == 600.
    assert details[0]['能量不平衡_rel'] == 0.
    assert details[0]['能量诊断状态'] == 'available'
    if reason == 'nonfinite':
        assert math.isnan(details[0]['Re热'])


def test_nonfinite_final_keeps_ordered_reasons_and_independent_warnings(monkeypatch):
    condition = DesignCase(1, 'air', 400., 101325., .01, 'air', 300., 101325., .01, 100., .05, .05)
    good = ForwardResult(340., 330., 150., 150., .01, .01, 1000., 1000., run_status={'converged': True})
    hot_low, cold_high = sizing.nu_re_window('air')
    final = replace(good, Q_hot=90., Q_cold=math.nan, dP_hot_frac=.5,
                    Re_hot=math.nextafter(hot_low, -math.inf), Re_cold=math.nextafter(cold_high, math.inf),
                    run_status={'converged': False}, diagnostic_records=_budget())
    monkeypatch.setattr(sizing, 'solve_Lx', lambda *a, **kw: (.1, good))
    monkeypatch.setattr(sizing, 'forward', lambda *a, **kw: final)
    monkeypatch.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7, 'epsilon_A': .35, 'D_h': .003})
    monkeypatch.setattr(sizing, 'dP_fracs', lambda *a, **kw: (.01, .01))
    design = sizing.size_fixed_cell([condition], 'Diamond', 6., .4)
    assert design.percase[0]['acceptance_reasons'] == ['not-converged@final', 'nonfinite@final']
    records = design.percase[0]['acceptance_records']
    assert [r['code'] for r in records] == ['quick.not_converged_final', 'quick.nonfinite_final']
    assert records[1]['details']['metric_names'] == ('Q_cold_W',)
    assert design.code == 'quick.not_converged_final' and design.details == records
    assert set(design.validity.split(';')) == {'热Re↓外推', '冷Re↑外推', '热dP退化'}


def test_duty_target_is_checked_against_final_duty(monkeypatch):
    condition = DesignCase(1, 'air', 400., 101325., .01, 'air', 300., 101325., .01,
                           100., .05, .05)
    result = ForwardResult(300., 330., 90., 90., .01, .01, 1000., 1000.,
                           run_status={'converged': True})
    monkeypatch.setattr(sizing, 'solve_Lx', lambda *a, **kw: (.1, result))
    monkeypatch.setattr(sizing, 'forward', lambda *a, **kw: result)
    monkeypatch.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7, 'epsilon_A': .35, 'D_h': .003})
    monkeypatch.setattr(sizing, 'dP_fracs', lambda *a, **kw: (.01, .01))
    d = sizing.size_fixed_cell([condition], 'Diamond', 6., .4)
    assert not d.feasible and 'Q<target@final' in d.reason
    record, = d.details
    assert d.code == record['code'] == 'quick.duty_below_target'
    assert d.percase[0]['acceptance_records'] == d.details
    facts = record['details']
    assert (facts['Q_W'], facts['Q_target_W'], facts['condition_id']) == (90., 100., 1)


@pytest.mark.parametrize('diagnostic_state', ['available', 'unsupported', 'missing'])
def test_energy_diagnostic_is_reported_without_a_new_feasibility_gate(
        monkeypatch, tmp_path, diagnostic_state):
    from openpyxl import load_workbook
    from tm1.applications.design.report import write_xlsx

    condition = DesignCase(1, 'air', 400., 101325., .01, 'air', 300., 101325., .01,
                           None, .05, .05, dT=50.)
    hot, cold = 600.123456, 60.234567
    imbalance = abs(hot - cold) / max(abs(hot), abs(cold))
    metric = MetricValue(imbalance, MetricSpec('energy_imbalance_rel', '1'))
    if diagnostic_state == 'unsupported':
        metric = replace(metric, value=None, status='unsupported', reason='diagnostic unavailable')
    elif diagnostic_state == 'missing':
        metric = None
    result = ForwardResult(340., 330., hot, cold, .01, .01, 1000., 1000.,
                           run_status={'converged': True}, energy_imbalance=metric)
    calls = []
    def final(*args, **kwargs):
        calls.append(args[0].case)
        return result
    monkeypatch.setattr(sizing, 'solve_Lx', lambda *a, **kw: (.1, result))
    monkeypatch.setattr(sizing, 'forward', final)
    monkeypatch.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7, 'epsilon_A': .35, 'D_h': .003})
    monkeypatch.setattr(sizing, 'dP_fracs', lambda *a, **kw: (.01, .01))
    design = sizing.size_fixed_cell([condition], 'Diamond', 6., .4)
    assert design.feasible and design.reason == '' and calls == [1]
    case, = design.percase
    expected_value = metric.value if metric is not None else None
    expected_status = metric.status if metric is not None else 'insufficient_data'
    expected_reason = metric.reason if metric is not None else '未提供能量不平衡诊断'
    assert case['Q_W'] == hot and case['Q_cold_W'] == cold
    assert case['energy_imbalance_rel'] == expected_value
    assert case['energy_imbalance_status'] == expected_status
    assert case['energy_imbalance_reason'] == expected_reason
    assert case['run_status']['converged'] and case['acceptance_reasons'] == []
    assert imbalance > .8  # Deliberately imbalanced, still governed by the existing gates.

    path = tmp_path / 'energy.xlsx'
    assert write_xlsx(path, [design]) == (1, 1, 1)
    workbook = load_workbook(path)
    try:
        cells = list(workbook['算例明细'].values)
        row = dict(zip(cells[0], cells[1]))
        assert row['热侧换热量_W'] == hot and row['冷侧换热量_W'] == cold
        assert row['换热量_kW'] == round(hot / 1e3, 3)
        if expected_value is None:
            assert row['能量不平衡_rel'] is None
        else:
            assert row['能量不平衡_rel'] == pytest.approx(expected_value, rel=0., abs=1e-15)
        assert row['能量诊断状态'] == expected_status
        assert row['能量诊断原因'] == (expected_reason or None)
        assert row['数值收敛'] is True and row['终验'] is None
    finally:
        workbook.close()


def _water_error(message='design-inlet-pass thermal return B: water index=(0, 0, 0), T=500 K'):
    """Return the binding's typed water-field error for a failed inlet pass."""
    from tm1.cpp_interface.quick_design import _quick_error
    failure = SimpleNamespace(phase=1, side=1, index=(0, 0, 0), temperature_K=500., pressure_Pa=2e5,
                              eos_failure=False, evaluation_K=((0., 0.),), reynolds=((0., 0.),),
                              cause=b'liquid water is required')
    return _quick_error(3, message, failure, (4, 3, 1))


def test_final_water_failure_retains_failed_case_and_continues_cases(monkeypatch):
    from tm1.run_control.run_warnings import RangeRecord, record_sample, warning_messages
    cases = [DesignCase(i, 'air', 400., 2e5, .01, 'water', 300., 2e5, .01,
                        100., .05, .05) for i in (1, 2)]
    # An earlier range observation in the final scope stays with the failed condition.
    key = ('property', 'water_cp', (), ('B', 'design-inlet-pass', 'scalar'))
    sample = RangeRecord('water_cp', 'T', 'K', (273.15, 363.15), (380., ()), (380., ()), 0, 1, 1, 0)
    notice, = warning_messages({key: sample})
    good = ForwardResult(340., 330., 600., 600., .01, .01, 1000., 1000.,
                         run_status={'converged': True})
    calls = []
    def final(case, topo, l, t, s, length, *args, **kwargs):
        if length >= .09:
            calls.append(case.case)
        if case.case == 1:
            record_sample(key, sample)
            raise _water_error()
        return good
    monkeypatch.setattr(sizing, 'solve_Lx', lambda *a, **kw: (.1, good))
    monkeypatch.setattr(sizing, 'forward', final)
    monkeypatch.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7, 'epsilon_A': .35, 'D_h': .003})
    monkeypatch.setattr(sizing, 'dP_fracs', lambda *a, **kw: (.01, .01))
    design = sizing.size_fixed_cell(cases, 'Diamond', 6., .4)
    # The workbook summary reads the warnings before the details sheet reads them again.
    assert summary_rows([design], {})[0]['警告'] == f'[算例 1] {notice}'
    assert detail_rows([design])[0]['警告'] == notice
    # A parallel search returns each design from a loky worker process.
    design = pickle.loads(pickle.dumps(design))
    assert not design.feasible and calls == [1, 2]
    assert 'case 1: water-state-invalid@final' in design.reason
    failed, good_row = detail_rows([design])
    assert math.isnan(failed['热侧换热量_W'])
    assert failed['数值收敛'] is False
    assert 'index=(0, 0, 0)' in failed['终验'] and failed['警告'] == notice
    assert good_row['热侧换热量_W'] == 600.
    assert math.isnan(design.dP_hot_max)
    assert not pareto_tags([design])
    record, = failed_records = design.percase[0]['acceptance_records']
    assert design.code == 'quick.water_invalid_final' and design.details == failed_records
    assert record['message'] == design.percase[0]['acceptance_reasons'][0]
    facts = record['details']
    assert (facts['pass'], facts['side'], facts['cell_index'], facts['T_K'], facts['P_abs_Pa']) == (
        'inlet', 'B', (0, 0, 0), 500., 2e5)
    assert facts['causes'][0]['code'] == 'quick.water_field' and facts['condition_id'] == 1
    assert [(r['code'], r['message'], r['details']['condition_id'])
            for r in design.percase[0]['warning_records']] == [('property.temperature_range', notice, 1)]
    assert design.percase[1]['acceptance_records'] == design.percase[1]['warning_records'] == ()


def _two_failed_conditions(cases, topo, l, t, arrangement='cross', **kwargs):
    """Size two conditions: one with two final reasons, then one water failure. Loky can import it."""
    from unittest.mock import patch
    good = ForwardResult(340., 330., 150., 150., .01, .01, 1000., 1000., run_status={'converged': True})
    final = replace(good, Q_cold=math.nan, run_status={'converged': False}, diagnostic_records=_budget())

    def forward(case, *args, **kw):
        if case.case == 2:
            raise _water_error()
        return final
    with patch.object(sizing, 'solve_Lx', lambda *a, **kw: (.1, good)), \
         patch.object(sizing, 'forward', forward), \
         patch.object(sizing, 'tpms_geometry', return_value={'epsilon': .7, 'epsilon_A': .35, 'D_h': .003}), \
         patch.object(sizing, 'dP_fracs', return_value=(.01, .01)):
        return sizing.size_fixed_cell(cases, topo, l, t, arrangement, **kwargs)


def test_ordered_causes_survive_pickle_loky_and_strict_json(monkeypatch):
    import json
    from tm1.applications.design import select
    cases = [DesignCase(i, 'air', 400., 2e5, .01, 'water', 300., 2e5, .01, 100., .05, .05) for i in (1, 2)]
    monkeypatch.setattr(select, 'size_fixed_cell', _two_failed_conditions)
    nodes = dict(topo=['Diamond'], l=[5., 6.], t=[.4])
    serial, best = select.enumerate_select(cases, 'counter', nodes=nodes)
    parallel, parallel_best = select.enumerate_select(cases, 'counter', nodes=nodes, n_jobs=2)
    assert best is parallel_best is None and len(serial) == len(parallel) == 2
    assert [design.arrangement for design in parallel] == ['counter', 'counter']
    direct = pickle.loads(pickle.dumps(_two_failed_conditions(cases, 'Diamond', 5., .4, 'counter')))
    for design in (serial[0], parallel[0], direct):
        assert design.code == 'quick.not_converged_final'
        assert [(r['code'], r['details']['condition_id']) for r in design.details] == [
            ('quick.not_converged_final', 1), ('quick.nonfinite_final', 1), ('quick.water_invalid_final', 2)]
        assert design.details == (*design.percase[0]['acceptance_records'],
                                  *design.percase[1]['acceptance_records'])
    assert [d.details for d in parallel] == [d.details for d in serial]
    restored = json.loads(json.dumps(serial[0].details, allow_nan=False))
    assert [r['code'] for r in restored] == [r['code'] for r in serial[0].details]
    assert restored[1]['details']['metric_names'] == ['Q_cold_W']
    assert restored[2]['details']['causes'][0]['code'] == 'quick.water_field'


@pytest.mark.parametrize('phase,stage,failed', [
    ('span_search', 'governing_condition', 1), ('all_condition', 'all_condition_bracket', 2)])
def test_unresolved_water_candidate_keeps_identity_without_aborting_selection(monkeypatch, phase, stage, failed):
    from tm1.physical_models.fluid_props import QuickDesignWaterFieldError
    # Condition 1 has the larger hot flow, so it governs the width search.
    cases = [DesignCase(i, 'air', 400., 2e5, .01 / i, 'water', 300., 2e5, .01, 100., .05, .05)
             for i in ((1,) if failed == 1 else (1, 2))]
    good = ForwardResult(340., 330., 600., 600., .01, .01, 1000., 1000., run_status={'converged': True})
    widths = []
    def unresolved(case, *args, **kwargs):
        if case.case != failed:
            return .1, good
        widths.append(args[3])
        # solve_Lx gives the searched condition with the bounded search facts.
        problem = QuickDesignWaterFieldError('water-state-search-exhausted: controlled field failure')
        problem.details = dict(condition_id=case.case, cold_evaluations=64, Lx_bounds_m=(.012, .45))
        raise problem from _water_error()
    def unresolved_forward(case, *args, **kwargs):
        if case.case == failed:
            raise _water_error()
        return good
    monkeypatch.setattr(sizing, 'solve_Lx', unresolved)
    monkeypatch.setattr(sizing, 'forward', unresolved_forward)
    monkeypatch.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7, 'epsilon_A': .35, 'D_h': .003})
    monkeypatch.setattr(sizing, 'dP_fracs', lambda *a, **kw: (.01, .01))
    design = sizing.size_fixed_cell(cases, 'Diamond', 6., .4)
    assert not design.feasible and len(widths) > 1
    assert design.topo == 'Diamond' and design.l == 6. and design.t == .4
    assert 'water-state-search-exhausted' in design.reason
    assert 'cooling-unreachable' not in design.reason
    record, = design.details
    assert design.code == record['code'] == 'quick.water_search_exhausted'
    assert record['message'] == design.reason
    facts = record['details']
    assert (facts['phase'], facts['stage'], facts['span_m'], facts['condition_id']) == (
        phase, stage, widths[-1], failed)
    assert (facts['cold_evaluations'], facts['Lx_bounds_m']) == (64, (.012, .45))
    assert facts['causes'][0]['code'] == 'quick.water_field'
