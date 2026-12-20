from dataclasses import replace
import importlib
import numpy as np
import pytest

from tm1.applications.design import sizing
from tm1.applications.design.cases import DesignCase
from tm1.applications.design.forward import ForwardResult, forward
from tm1.applications.design.sizing import LX_MAX, LTNE_TOL, SIZING_TOL, TOL, _pressure_length, solve_Lx, t_target
from tm1.physical_models.fluid_props import QuickDesignWaterFieldError, WaterStateError
from tm1.run_control.cancellation import CancelledError
from tm1.run_control.module_ports import RunControl

def _case():
    return DesignCase(1, "air", 688.23, 1_088_700.0, 0.2855, "water", 320.0, 200_000.0, 0.5, 30_000.0, 0.075, 0.05)

def _water_result(length, duty=None):
    q = 1000. * length if duty is None else duty
    return ForwardResult(400. - length, 330., q, q, .001, .001, 1000., 1000.,
                         fields=tuple(np.full((2, 2, 1), 330.) for _ in range(3)), run_status={'converged': True})

def test_t_target_from_Q():
    c = _case()
    assert c.T_in_c < t_target(c) < c.T_in_h

def test_t_target_from_dT():
    c = _case()
    c.dT = 40.0
    assert abs(t_target(c) - (c.T_in_h - 40.0)) < 1e-9

def test_solve_Lx_hits_target():
    Lx, r = solve_Lx(_case(), "Diamond", 7.0, 0.5, s=0.084, arrangement="cross")
    assert Lx is None or (0.001 < Lx <= 0.450 and r is not None)

@pytest.mark.parametrize('prop_model', ['const', 'mean'])
def test_duty_search_meets_actual_heat_duty_after_cold_start(prop_model):
    case = replace(_case(), Q=70000.)
    with pytest.raises(QuickDesignWaterFieldError):
        forward(case, 'Diamond', 7., .5, .15, LX_MAX, 'cross', prop_model=prop_model)
    length, result = solve_Lx(case, 'Diamond', 7., .5, .15, 'cross', prop_model=prop_model)
    assert length is not None and result.Q_hot >= case.Q
    cold = forward(case, 'Diamond', 7., .5, .15, length, 'cross', prop_model=prop_model)
    assert cold.run_status['converged'] and cold.Q_hot >= case.Q and cold.dP_hot_frac <= case.dPlim_h and cold.dP_cold_frac <= case.dPlim_c

@pytest.mark.parametrize('dT,target,expected', [(None, None, .15), (10., None, .10), (10., 380., .20)])
def test_length_search_respects_duty_temperature_and_explicit_target(monkeypatch, dT, target, expected):
    case = DesignCase(1, 'air', 400., 2e5, .01, 'air', 300., 2e5, .01, 150., .05, .05, dT=dT)
    monkeypatch.setattr(sizing, 'forward', lambda c, topo, l, t, s, lx, arr, **kw: ForwardResult(
        400. - 100. * lx, 310., 1000. * lx, 1000. * lx, .001, .001, 1000., 1000., run_status={'converged': True}))
    length, result = solve_Lx(case, 'Diamond', 7., .5, .15, 'cross', target=target, prop_model='mean')
    assert length == pytest.approx(expected + TOL, abs=1e-12)
    assert (result.Q_hot >= case.Q) if (dT is None and target is None) else (result.T_out_hot <= (target if target is not None else 400. - dT))

@pytest.mark.parametrize('arrangement,floor,cold_boundary,expected,sample,hot_scale', [
    ('cross', .014, .015, .015, None, 1.), ('cross', .0155, .015, .0155, None, 1.),
    ('cross', .015 * (1. - 5e-7), .015, .015, None, 1.), ('cross', .017, .015, None, (.017, ('A',)), 1.),
    ('cross', .451, .015, None, None, 1.), ('cross', .014, .451, None, (.45, ('A', 'B')), 1.),
    ('counter', .014, .015, .014, None, 1.), ('counter', .016, .015, None, (.016, ('B',)), 1.),
    ('counter', .017, .015, None, (.017, ('A', 'B')), 1.), ('counter', .016, .015, None, (.016, ('B',)), 0.),
])
def test_pressure_search_intersects_all_case_limits(
        monkeypatch, arrangement, floor, cold_boundary, expected, sample, hot_scale):
    cases = [_case(), replace(_case(), case=2)]
    def pressure(case, topo, l, t, s, length, arrangement, height=None):
        assert height == .06
        hot = hot_scale * (length / .016 if case.case == 1 else .5)
        cold = (cold_boundary / length if arrangement == 'cross' else length / cold_boundary) if case.case == 2 else .5
        return hot * case.dPlim_h, cold * case.dPlim_c
    monkeypatch.setattr(sizing, 'dP_fracs', pressure)
    length, evidence = _pressure_length(cases, 'Diamond', 7., .5, .084, arrangement, floor, height=.06)
    if sample is None:
        assert evidence == {}
    else:
        assert (evidence['Lx_m'], evidence['limiting_sides']) == sample
        assert (evidence['hot_condition_id'], evidence['cold_condition_id']) == (1, 2)
        assert evidence['dP_cold_limit_frac'] == cases[1].dPlim_c and evidence['dP_hot_limit_frac'] == cases[0].dPlim_h
        if hot_scale == 0.:
            assert evidence['dP_hot_frac'] == 0.
    if expected is None:
        assert length is None
    else:
        assert length == pytest.approx(expected, abs=1e-12, rel=0.) and length >= floor
        for case in cases:
            hot, cold = pressure(case, 'Diamond', 7., .5, .084, length, arrangement, height=.06)
            assert hot <= case.dPlim_h and cold <= case.dPlim_c

@pytest.mark.parametrize('height', [None, .06])
def test_pressure_search_finds_real_df_narrow_interval(height):
    from tm1.preprocess.quick_design import pressure_fractions as dP_fracs
    case = _case()
    case = replace(case, dPlim_h=float(dP_fracs(case, 'Diamond', 7., .5, .084, .016, height=height)[0]),
                   dPlim_c=float(dP_fracs(case, 'Diamond', 7., .5, .084, .015, height=height)[1]))
    length, evidence = _pressure_length([case], 'Diamond', 7., .5, .084, 'cross', .014, height=height)
    assert evidence == {} and length is not None and .014 <= length <= .016 and length == pytest.approx(.015, abs=1e-12, rel=0.)
    hot, cold = dP_fracs(case, 'Diamond', 7., .5, .084, length, height=height)
    assert hot <= case.dPlim_h and cold <= case.dPlim_c

def _controlled_forward(monkeypatch, mode):
    from tm1.physical_models.design_fluids import Props
    from tm1.solvers.quick_design import field_result
    execution = importlib.import_module('tm1.solvers.quick_design')
    events, property_error = [], ValueError('injected actual forward property failure')
    def thermal(case, control):
        if mode == 'property' and len(events) == 2:
            raise property_error
        p = case.parameters
        length = p['Lx']
        hot = 520. if mode == 'drift' and len(events) in (2, 3) else 600. - 400. * length
        shape = tuple(len(case.grid['d' + axis]) for axis in 'xyz')
        fields = tuple(np.full(shape, t) for t in (hot, 350., 450.))
        seed = p['initial_fields']
        if events:
            for actual, previous in zip(seed, events[-1][2]):
                np.testing.assert_array_equal(actual, previous)
                assert not np.shares_memory(actual, previous)
        else:
            assert seed is None
        events.append((length, p['tol'], fields))
        if mode == 'thermal' and len(events) == 3:
            raise ValueError('design thermal return contains a non-finite field')
        props = Props(10., 1e-5, .1, 1000., .1)
        pressure = {side: dict(
            inlet_absolute_Pa=p['operating_point']['P_in_' + sfx],
            outlet_absolute_Pa=p['operating_point']['P_in_' + sfx] * (1. - p['inlet_pressure_fractions'][side]),
            model='inlet_state_analytic_df', choked=bool(p['inlet_pressure_fractions'][side] >= 1.),
        ) for side, sfx in (('A', 'h'), ('B', 'c'))}
        fmeta = {k: dict(unit='K', axes=('x', 'y', 'z'), location='cell', state='last quick-design thermal pass') for k in ('Ta', 'Tb', 'Ts')}
        return field_result(case, dict(zip(('Ta', 'Tb', 'Ts'), fields)), props, props, 1., 1., [{'converged': True}],
                            pressure=pressure, backend_id='cpp', result_id='sizing-test', diagnostic_records=[], field_metadata=fmeta)
    monkeypatch.setattr(execution, 'run_case', thermal)
    return DesignCase(1, 'air', 600., 4e5, .05, 'air', 300., 4e5, .05, None, .08, .08, dT=100.), events, property_error

@pytest.mark.parametrize('mode', ['thermal', 'property'])
def test_brentq_propagates_forward_value_error(monkeypatch, mode):
    case, events, property_error = _controlled_forward(monkeypatch, mode)
    with pytest.raises(ValueError) as caught:
        solve_Lx(case, 'Diamond', 7., .5, .084, 'cross', target=500.)
    assert (caught.value is property_error and len(events) == 2) if mode == 'property' else ('design thermal return' in str(caught.value) and len(events) == 3)

@pytest.mark.parametrize('mode', ['normal', 'drift'])
def test_brentq_finite_response_preserves_seed_chain_and_fallback(monkeypatch, mode):
    case, events, _ = _controlled_forward(monkeypatch, mode)
    length, result = solve_Lx(case, 'Diamond', 7., .5, .084, 'cross', target=500.)
    assert length == pytest.approx(.25 + TOL, abs=1e-8)
    assert result.T_out_hot == pytest.approx(500. - 400. * TOL, abs=4e-6) and result.T_out_hot <= 500.
    assert [e[0] for e in events[:4]] == [LX_MAX, .014, .014, LX_MAX]
    assert events[4][0] == ((.014 + LX_MAX) / 2 if mode == 'drift' else pytest.approx(.25))
    assert all(e[1] == SIZING_TOL for e in events[:-1]) and events[-1][1] == LTNE_TOL
    for actual, last in zip(result.fields, events[-1][2]):
        np.testing.assert_array_equal(actual, last)

@pytest.mark.parametrize('failure,lower', [('upper', .15), ('both-ends', .15), ('hole', .17), ('tight', .18), ('warm', .15)])
def test_water_failure_search_keeps_valid_interior(monkeypatch, failure, lower):
    case, calls, failures = replace(_case(), Q=150.), [], []
    def thermal(c, topo, l, t, s, length, arr, **kw):
        calls.append((length, kw['tol'], kw['init']))
        if ((failure == 'upper' and length > .3) or (failure == 'both-ends' and not .1 <= length <= .3)
                or (failure == 'hole' and .145 < length < .17)
                or (failure == 'tight' and kw['tol'] == LTNE_TOL and .15 <= length < .18)
                or (failure == 'warm' and kw['init'] is not None)):
            failures.append(len(calls))
            raise QuickDesignWaterFieldError('controlled water hotspot')
        return _water_result(length)
    monkeypatch.setattr(sizing, 'forward', thermal)
    length, result = solve_Lx(case, 'Diamond', 7., .5, .084, 'cross')
    assert failures and lower <= length <= lower + TOL and result.Q_hot >= case.Q
    assert len(calls) - failures[0] <= sizing.WATER_SEARCH_EVALS and all(init is None for _, _, init in calls[failures[0]:])
    assert any(lx == length and tol == LTNE_TOL for lx, tol, _ in calls)

def test_water_search_exhaustion_is_bounded_and_not_cooling_unreachable(monkeypatch):
    calls = []
    monkeypatch.setattr(sizing, 'forward', lambda *a, **kw: (
        calls.append(a[5]), (_ for _ in ()).throw(QuickDesignWaterFieldError('water index=(0, 1, 0), T=500 K'))))
    with pytest.raises(QuickDesignWaterFieldError, match='water-state-search-exhausted') as caught:
        solve_Lx(_case(), 'Diamond', 7., .5, .084, 'cross')
    assert len(calls) == sizing.WATER_SEARCH_EVALS + 1 and 'cooling-unreachable' not in str(caught.value) and 'index=(0, 1, 0)' in str(caught.value)

def test_water_input_property_error_is_not_a_search_point(monkeypatch):
    calls, error = [], WaterStateError('invalid inlet water state')
    monkeypatch.setattr(sizing, 'forward', lambda *a, **kw: (calls.append(a[5]), (_ for _ in ()).throw(error)))
    with pytest.raises(WaterStateError) as caught:
        solve_Lx(_case(), 'Diamond', 7., .5, .084, 'cross')
    assert caught.value is error and len(calls) == 1

def test_water_interval_search_still_cancels(monkeypatch):
    calls = []
    monkeypatch.setattr(sizing, 'forward', lambda *a, **kw: (
        calls.append(a[5]), (_ for _ in ()).throw(QuickDesignWaterFieldError('controlled water hotspot'))))
    with pytest.raises(CancelledError):
        solve_Lx(_case(), 'Diamond', 7., .5, .084, 'cross', control=RunControl(cancel_check=lambda: len(calls) >= 3))
    assert len(calls) == 3

@pytest.mark.parametrize('arrangement,expect_single', [('cross', True), ('counter', False)])
def test_water_interval_search_avoids_duplicate_cold_solve_when_qtol_fixed(monkeypatch, arrangement, expect_single):
    case, calls = replace(_case(), Q=150.), []
    def thermal(c, topo, l, t, s, length, arr, **kw):
        calls.append((length, kw['tol'], kw['init']))
        if length > .3:
            raise QuickDesignWaterFieldError('controlled water hotspot')
        return _water_result(length)
    monkeypatch.setattr(sizing, 'forward', thermal)
    length, result = solve_Lx(case, 'Diamond', 7., .5, .084, arrangement)
    assert .15 <= length <= .15 + TOL and result.Q_hot >= case.Q and all(init is None for _, _, init in calls[1:])
    by_length = {}
    for lx, tol, _ in calls[1:]:
        by_length.setdefault(lx, []).append(tol)
    if expect_single:
        assert all(tols == [LTNE_TOL] for tols in by_length.values())
    else:
        assert any(tols == [SIZING_TOL, LTNE_TOL] for tols in by_length.values()) and by_length[length] == [SIZING_TOL, LTNE_TOL]

def test_water_interval_search_preserves_budget_boundary(monkeypatch):
    case = replace(_case(), Q=150.)
    def run_window(lo_win, hi_win):
        calls = []
        def thermal(c, topo, l, t, s, length, arr, **kw):
            calls.append((length, kw['tol'], kw['init']))
            if not (lo_win <= length <= hi_win):
                raise QuickDesignWaterFieldError('controlled water hotspot')
            return _water_result(length, duty=150. + 1000. * (length - lo_win))
        monkeypatch.setattr(sizing, 'forward', thermal)
        return calls, solve_Lx(case, 'Diamond', 7., .5, .084, 'cross')
    with pytest.raises(QuickDesignWaterFieldError, match='water-state-search-exhausted') as caught:
        run_window(.4294625, .4296625)
    assert caught.value.details['cold_evaluations'] == sizing.WATER_SEARCH_EVALS
    calls, (length, result) = run_window(.178, .185)
    assert length == pytest.approx(.17813867187500002, abs=0., rel=0.) and result.Q_hot >= case.Q and len(calls) - 1 == 59

@pytest.mark.parametrize('callback_kind', ['cancel', 'progress'])
def test_water_interval_search_keeps_two_step_path_with_callbacks(monkeypatch, callback_kind):
    case, calls, polls, progress_events = replace(_case(), Q=10.), [], [0], []
    def thermal(c, topo, l, t, s, length, arr, **kw):
        calls.append((length, kw['tol'], kw['init']))
        if length > .3:
            raise QuickDesignWaterFieldError('controlled water hotspot')
        if (ctrl := kw.get('control')) is not None:
            ctrl.report_progress(100)
        return _water_result(length)
    monkeypatch.setattr(sizing, 'forward', thermal)
    if callback_kind == 'cancel':
        with pytest.raises(CancelledError):
            solve_Lx(case, 'Diamond', 7., .5, .084, 'cross',
                     control=RunControl(cancel_check=lambda: (polls.__setitem__(0, polls[0] + 1), polls[0] >= 4)[1]))
        assert polls[0] == 4 and [(lx, tol) for lx, tol, _ in calls[1:]] == [(.014, SIZING_TOL), (.014, LTNE_TOL)]
    else:
        length, _ = solve_Lx(case, 'Diamond', 7., .5, .084, 'cross', control=RunControl(progress=progress_events.append))
        assert length == pytest.approx(.014) and len(progress_events) == 2
        assert [(lx, tol) for lx, tol, _ in calls[1:3]] == [(.014, SIZING_TOL), (.014, LTNE_TOL)]
