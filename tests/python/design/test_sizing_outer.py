import os
from pathlib import Path
import subprocess
import sys

from tm1.applications.design.cases import DesignCase
from tm1.applications.design.sizing import size_fixed_cell
import pytest


ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize('arrangement', ['cross', 'counter'])
@pytest.mark.parametrize('n_cases,boundary', [
    (1, .4498), (1, .45), (1, .46),
    (2, .3), (2, .45), (2, .46),
])
def test_width_endpoint_feasibility(monkeypatch, arrangement, n_cases, boundary):
    """Controlled thermal response, real length and width search; no PDE claim."""
    from tm1.applications.design import sizing
    from tm1.applications.design.forward import ForwardResult
    cases = [DesignCase(i, 'air', 400., 2e5, .01, 'air', 300., 2e5, .01,
                        None, .05, .05, dT=50. if i == 1 else 10.)
             for i in range(1, n_cases + 1)]
    calls = []

    def thermal(case, topo, l, t, s, length, arrangement, **kwargs):
        calls.append((case.case, s, length, kwargs.get('init')))
        drop = (50. * length / .03 if n_cases == 2 and case.case == 1
                else case.dT * (s / boundary) * (length / sizing.LX_MAX))
        return ForwardResult(400. - drop, 310., 100., 100., .001, .001,
                             1000., 1000., run_status={'converged': True})

    monkeypatch.setattr(sizing, 'forward', thermal)
    monkeypatch.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .8})
    monkeypatch.setattr(sizing, 'dP_fracs', lambda *a, **kw: (.001, .001))
    design = sizing.size_fixed_cell(cases, 'Diamond', 7., .5,
                                    arrangement=arrangement)
    if boundary > sizing.S_MAX:
        assert not design.feasible and design.reason == 'cooling-unreachable'
        record, = design.details
        assert design.code == record['code'] == 'quick.cooling_unreachable'
        facts = record['details']
        # Two conditions: the governing condition cools, and the all-condition check finds condition 2.
        expected = (('span_search', 'governing_condition', 1) if n_cases == 1 else
                    ('all_condition', 'all_condition_bracket', 2))
        assert (facts['phase'], facts['stage'], facts['condition_id'], facts['target_kind']) == (
            *expected, 'outlet_temperature')
        assert facts['span_bounds_m'][1] == sizing.S_MAX and facts['Lx_bounds_m'][1] == sizing.LX_MAX
    else:
        assert design.feasible, design.reason
        assert boundary <= design.s <= sizing.S_MAX
        assert 0. < design.Lx <= sizing.LX_MAX
        assert len(design.percase) == n_cases
        for case, row, final_call in zip(cases, design.percase, calls[-n_cases:]):
            assert row['T_air_out'] <= case.T_in_h - case.dT
            assert row['dP_hot_frac'] <= case.dPlim_h
            assert row['dP_cold_frac'] <= case.dPlim_c
            assert row['run_status']['converged']
            assert final_call == (case.case, design.s, design.Lx, None)


@pytest.mark.parametrize('lengths,scale,cool_limit,code,stage,sample', [
    # The hot screen at the shortest length rejects every width.
    ((.02,), 100., 1., 'quick.pressure_at_max_span', 'hot_pressure_screen', (.012, ('A',))),
    # Counterflow: both sides are above their limits at the cooling length of the governing condition.
    ((.1,), 1., 1., 'quick.pressure_at_max_span', 'pressure_length', (.1, ('A', 'B'))),
    # The cooling search rejects the span limit; the record keeps the pressure sample of a narrower width.
    ((.1,), 1., .3, 'quick.pressure_at_max_span', 'pressure_length', (.1, ('A', 'B'))),
    # The governing condition fits; condition 2 needs a length where both sides are above their limits.
    ((.02, .1), 1., 1., 'quick.pressure_final', 'all_condition_bracket', (.1, ('A', 'B'))),
])
def test_search_pressure_records_keep_every_side_above_its_limit(
        monkeypatch, lengths, scale, cool_limit, code, stage, sample):
    from tm1.applications.design import sizing
    cases = [DesignCase(i, 'air', 400., 2e5, .01 / i, 'air', 300., 2e5, .01, None, .05, .05, dT=50.)
             for i in range(1, len(lengths) + 1)]

    def pressure(case, topo, l, t, s, length, arrangement, height=None):
        # Condition 2 has the larger pressure ratio at each length.
        ratio = scale * length / .05 * (1. if case.case == 1 else 1.1)
        return ratio * case.dPlim_h, ratio * case.dPlim_c
    def length(case, topo, l, t, s, *args, **kwargs):
        return (lengths[case.case - 1] if s < cool_limit else None), None
    def thermal(case, topo, l, t, s, length_m, *args, **kwargs):
        # Keep forward consistent with solve_Lx: shorter lengths do not meet the target.
        from tm1.applications.design.forward import ForwardResult
        met = s < cool_limit and length_m >= lengths[case.case - 1]
        dph, dpc = pressure(case, topo, l, t, s, length_m, 'counter')
        return ForwardResult(340. if met else 390., 310., 100., 100., dph, dpc,
                             1000., 1000., run_status={'converged': True})
    monkeypatch.setattr(sizing, 'solve_Lx', length)
    monkeypatch.setattr(sizing, 'forward', thermal)
    monkeypatch.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7})
    monkeypatch.setattr(sizing, 'dP_fracs', pressure)
    design = sizing.size_fixed_cell(cases, 'Diamond', 6., .4, arrangement='counter')
    record, = design.details
    facts = record['details']
    assert (design.code, record['code'], facts['stage']) == (code, code, stage)
    assert (facts['Lx_m'], facts['limiting_sides']) == sample
    if code == 'quick.pressure_at_max_span':
        # The span limit shows if a pressure sample rejected it; the sample width shows the rejected width.
        assert facts['span_m'] == sizing.S_MAX
        assert (facts['sample_span_m'] == sizing.S_MAX) == (cool_limit > sizing.S_MAX)
        assert facts['sample_span_m'] < cool_limit
        if stage == 'pressure_length':
            assert facts['span_limit_pressure'] == ('rejected' if cool_limit > sizing.S_MAX else 'not_checked')
    if stage == 'hot_pressure_screen':
        assert facts['pressure_limit_ratio'] == pytest.approx(100. * .012 / .05)
        assert facts['hot_condition_id'] == 1 and facts['dP_hot_limit_frac'] == .05
        assert facts['dP_hot_frac'] == pytest.approx(100. * .012)
    else:
        governing = len(lengths)
        assert (facts['hot_condition_id'], facts['cold_condition_id']) == (governing, governing)
        assert facts['dP_hot_frac'] == pytest.approx(cases[-1].dPlim_h * (.1 / .05) * (1.1 if governing == 2 else 1.))
        assert facts['dP_cold_limit_frac'] == .05


def test_all_case_water_failure_can_recover_at_another_width(monkeypatch):
    from tm1.applications.design import sizing
    from tm1.applications.design.forward import ForwardResult
    from tm1.physical_models.fluid_props import QuickDesignWaterFieldError
    cases = [DesignCase(i, 'air', 400., 2e5, .01, 'water', 300., 2e5, .01,
                        100., .05, .05) for i in (1, 2)]
    result = ForwardResult(340., 330., 600., 600., .01, .01, 1000., 1000.,
                           run_status={'converged': True})
    failures = []
    def length(case, topo, l, t, s, *args, **kwargs):
        if case.case == 2 and s < .2:
            failures.append(s)
            raise QuickDesignWaterFieldError('water-state-search-exhausted: case 2')
        return .1, result
    def thermal(case, topo, l, t, s, length_m, *args, **kwargs):
        if case.case == 2 and (s < .2 or length_m < .1):
            return ForwardResult(395., 330., 50., 50., .01, .01, 1000., 1000.,
                                 run_status={'converged': True})
        return result
    monkeypatch.setattr(sizing, 'solve_Lx', length)
    monkeypatch.setattr(sizing, 'forward', thermal)
    monkeypatch.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7})
    monkeypatch.setattr(sizing, 'dP_fracs', lambda *a, **kw: (.01, .01))
    design = sizing.size_fixed_cell(cases, 'Diamond', 7., .5)
    assert failures
    assert design.feasible and .2 <= design.s <= .2015
    assert len(design.percase) == 2

def _cases():
    return [DesignCase(1,"air",688.23,1_088_700.0,0.2855,
                       "water",320.0,200_000.0,0.5,30_000.0,0.075,0.05)]

def test_allK_boundary_correction_counter():
    # 回归: governing 代理可行边界可能 < 全-K 边界 → golden 精准落缝, 误判 dP>lim@final。
    # 修后须向上二分到全-K 可行边界。3 工况 air-air counter (template 同形) 该构型本可行,
    # 细扫全-K 在 s≈108mm 起可行 (V≈0.37L); 修前 golden 选 s≈107 全-K 失败误判不可行。
    cs = [DesignCase(1, "air", 688.0, 1_089_000.0, 0.2855, "air", 320.0, 300_000.0, 0.3, 30_000.0, 0.075, 0.05),
          DesignCase(2, "air", 700.0, 1_000_000.0, 0.25,   "air", 320.0, 300_000.0, 0.3, None, 0.07, 0.05, dT=100.0),
          DesignCase(3, "air", 650.0,   900_000.0, 0.3,    "air", 315.0, 250_000.0, 0.35, 28_000.0, 0.08, 0.05)]
    d = size_fixed_cell(cs, "Gyroid", 8.0, 0.5, arrangement="counter")
    assert d.feasible                                  # 不再误判
    assert d.dP_hot_max <= 0.08 + 1e-6 and d.dP_cold_max <= 0.05 + 1e-6  # 全-K dP 真达标
    assert 0 < d.s <= 0.450 and 0 < d.Lx <= 0.450


def test_infeasible_carries_identity():
    # 不可行件须带 topo/l/t/arrangement (否则汇总表全塌成 _l0_t0/cross, 看不出哪个构型为何失败)。
    # 物理不可能: dT=400 → 目标出口 288K < 冷侧入口 320K (违反二定律) → 任何几何冷却不可达。
    c = [DesignCase(1, "air", 688.0, 1_089_000.0, 0.2855,
                    "air", 320.0, 300_000.0, 0.3, None, 0.075, 0.05, dT=400.0)]
    d = size_fixed_cell(c, "Gyroid", 8.0, 0.6, arrangement="counter")
    assert not d.feasible                      # 冷却不可达 → 不可行
    assert d.topo == "Gyroid" and d.l == 8.0 and d.t == 0.6   # 身份保留
    assert d.arrangement == "counter"          # 布置非默认 cross
    assert d.reason                            # 有失败原因
    assert d.code == d.details[0]['code'] and d.details[0]['message'] == d.reason


def test_golden_finds_feasible_min_v():
    # 黄金分割 s-搜索 (C) 应找到可行 min-V, 且优于旧 20 点网格 (步长 22mm 漏真min)。
    # 空气-空气 ΔT=300 工况: golden 解 ~0.193L (旧网格 0.222L)。锚定改进 + 可行性。
    c = [DesignCase(1, "air", 900., 4e5, 0.05, "air", 300., 4e5, 0.05,
                    None, 0.08, 0.08, dT=300.)]
    d = size_fixed_cell(c, "Diamond", 7.0, 0.5, arrangement="cross")
    assert d.feasible
    assert d.dP_hot_max <= 0.08 + 1e-6 and d.dP_cold_max <= 0.08 + 1e-6
    assert d.T_out_hot_max <= 600.0 + 0.5            # 冷到目标
    assert d.V * 1e3 < 0.210                         # 优于旧网格 0.222L (golden ≈0.193)


def test_size_two_cases_governing():
    # 多工况: governing 0-D 预选 + 全 K 终验; 返回的单 (s,Lx) 须满足两工况
    cases = [
        DesignCase(1,"air",688.23,1_088_700.0,0.2855,
                   "water",320.0,200_000.0,0.5,30_000.0,0.075,0.05),
        DesignCase(2,"air",700.0,1_050_000.0,0.30,
                   "water",325.0,200_000.0,0.55,34_000.0,0.075,0.05),
    ]
    d = size_fixed_cell(cases, "Diamond", 7.0, 0.5, arrangement="cross")
    if d.feasible:
        assert 0 < d.s <= 0.450 and 0 < d.Lx <= 0.450
        assert d.dP_hot_max <= 0.075 + 1e-6          # 全K 热侧 max ≤ lim
        assert d.dP_cold_max <= 0.05 + 1e-6          # 全K 冷侧 max ≤ lim
        assert d.T_out_hot_max < 700.0               # 两工况都被冷却
        assert d.weight > 0
    else:
        assert d.reason in ("dP>lim@s_max", "dP>lim@final",
                            "cooling-unreachable", "Lx>envelope")


# Sizing build-envelope caps come from the environment at import, so
# loky-spawned sizing workers use a relaxed cap that the parent set first.
def _caps_in_subprocess(env_extra):
    env = dict(os.environ, PYTHONPATH=str(ROOT), **env_extra)
    out = subprocess.check_output(
        [sys.executable, '-c',
         'import tm1.applications.design.sizing as S; print(S.S_MAX, S.LX_MAX)'],
        env=env, text=True, stderr=subprocess.STDOUT)
    return out.strip().split()


def test_sizing_caps_default_without_env():
    env = {k: v for k, v in os.environ.items()
           if k not in ('TPMSHX_BUILD_S_MAX', 'TPMSHX_BUILD_LX_MAX')}
    out = subprocess.check_output(
        [sys.executable, '-c', 'import tm1.applications.design.sizing as S; print(S.S_MAX, S.LX_MAX)'],
        env=dict(env, PYTHONPATH=str(ROOT)), text=True)
    assert out.strip().split() == ['0.45', '0.45']


def test_sizing_caps_relaxed_via_env():
    out = _caps_in_subprocess({'TPMSHX_BUILD_S_MAX': '2.0',
                               'TPMSHX_BUILD_LX_MAX': '2.0'})
    assert out == ['2.0', '2.0']


@pytest.mark.parametrize('with_cancel_check', [False, True])
def test_pressure_certificate_fast_path_and_cancellation(monkeypatch, with_cancel_check):
    from tm1.applications.design import sizing
    from tm1.applications.design.forward import ForwardResult
    from tm1.run_control.cancellation import CancelledError
    from tm1.run_control.module_ports import RunControl

    case = DesignCase(1, 'air', 400., 2e5, .01, 'water', 300., 2e5, .01, 100., .05, .05)
    fwd_calls = []

    def pressure(c, topo, l, t, s, length, arrangement, height=None):
        # Cross-flow: hot dP grows with length/s^2, cold dP falls with length*s.
        return (.04 * (length / .05) * (.1 / s) ** 2,
                .05 * (.05 / length) * (.1 / s))

    def thermal(c, topo, l, t, s, length, arrangement, **kwargs):
        fwd_calls.append((s, length))
        dph, dpc = pressure(c, topo, l, t, s, length, arrangement)
        return ForwardResult(340., 320., 150., 150., dph, dpc, 1000., 1000.,
                             run_status={'converged': True})

    monkeypatch.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7})
    monkeypatch.setattr(sizing, 'dP_fracs', pressure)
    monkeypatch.setattr(sizing, 'forward', thermal)
    control = RunControl(cancel_check=lambda: False) if with_cancel_check else None
    design = sizing.size_fixed_cell([case], 'Diamond', 7., .5, 'cross', control=control)
    assert design.feasible
    # Phase 1 certifies the pressure-bound optimum in one forward solve, also with GUI/worker cancel_check.
    assert len(fwd_calls) == 1
    assert fwd_calls[0] == (design.s, design.Lx)

    if with_cancel_check:
        polls = 0

        def cancel_in_phase1():
            nonlocal polls
            polls += 1
            return polls >= 3

        with pytest.raises(CancelledError):
            sizing.size_fixed_cell([case], 'Diamond', 7., .5, 'cross',
                                   control=RunControl(cancel_check=cancel_in_phase1))
        assert len(fwd_calls) == 1


def test_pressure_certificate_falls_into_phase2_when_thermal_governed(monkeypatch):
    from tm1.applications.design import sizing
    from tm1.applications.design.forward import ForwardResult

    case = DesignCase(1, 'air', 400., 2e5, .01, 'air', 300., 2e5, .01,
                      None, .05, .05, dT=50.)
    lo_lx = max(2. * 7. / 1000., 1e-3)
    fwd_calls = []

    def thermal(c, topo, l, t, s, length, arrangement, **kwargs):
        fwd_calls.append((s, length, kwargs.get('tol', sizing.LTNE_TOL)))
        # Cooling needs length >= 0.002 / s^2, so the thermal optimum is wider than s_dp.
        needed = .002 / (s * s)
        drop = 50. * (length / needed)
        return ForwardResult(400. - drop, 320., 150., 150., .01, .01, 1000., 1000.,
                             run_status={'converged': True})

    monkeypatch.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7})
    monkeypatch.setattr(sizing, 'dP_fracs', lambda *a, **kw: (.01, .01))
    monkeypatch.setattr(sizing, 'forward', thermal)
    design = sizing.size_fixed_cell([case], 'Diamond', 7., .5, 'counter')
    assert design.feasible and design.code is None
    # First call must be the Phase 1 cold finalization at the pressure-bound candidate (s_dp, lo_lx).
    # Removing the certificate path starts thermal search at LX_MAX and fails this assertion.
    assert fwd_calls[0][0] < .035
    assert fwd_calls[0][1] == pytest.approx(lo_lx)
    assert fwd_calls[0][2] == sizing.LTNE_TOL
    # Phase 2 then runs thermal search and finalizes at the wider thermal-governed geometry.
    assert design.Lx > lo_lx
    assert design.s > fwd_calls[0][0]
    assert len(fwd_calls) > 2
    assert fwd_calls[-1][:2] == (design.s, design.Lx)


def test_pressure_certificate_keeps_main_error_priority_on_phase1_error(monkeypatch):
    import numpy as np
    from tm1.applications.design import sizing
    from tm1.applications.design.forward import ForwardResult
    from tm1.run_control.module_ports import RunControl

    cases = [
        DesignCase(1, 'air', 400., 2e5, .02, 'air', 300., 2e5, .02, 500., .05, .05),
        DesignCase(2, 'air', 400., 2e5, .01, 'air', 300., 2e5, .01, 100., .05, .05),
    ]

    def thermal(case, *args, **kwargs):
        if case.case == 2:
            raise ValueError('quick-design Q: unavailable: controlled second-case error')
        return ForwardResult(395., 305., 10., 10., .01, .01, 1000., 1000.,
                             run_status={'converged': True})

    with monkeypatch.context() as mp:
        mp.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7})
        mp.setattr(sizing, 'dP_fracs', lambda *a, **kw: (.01, .01))
        mp.setattr(sizing, 'forward', thermal)
        design = sizing.size_fixed_cell(cases, 'Diamond', 6., .4)
    assert not design.feasible
    assert design.code == 'quick.cooling_unreachable'

    # Analytical probe computation errors (ZeroDivisionError at dPlim=0 or underflow='raise')
    # must fall back to Phase 2 under either condition order, preserving cooling_unreachable.
    undercooled = ForwardResult(680., 325., 10., 10., .01, .01, 1000., 1000.,
                                run_status={'converged': True})
    c_gov = DesignCase(1, 'air', 688., 1_089_000., .2855, 'air', 320., 300_000., .3, 500_000., .08, .06)
    c_zero_lim = DesignCase(2, 'air', 688., 1_089_000., .2855, 'air', 320., 300_000., .3, 1., .08, 0.0)
    c_tiny_flow = DesignCase(2, 'air', 688., 1_089_000., .2855, 'air', 320., 300_000., 1e-156, 1., .08, .06)
    with monkeypatch.context() as mp:
        mp.setattr(sizing, 'forward', lambda *a, **kw: undercooled)
        for ordered in ([c_gov, c_zero_lim], [c_zero_lim, c_gov]):
            d = sizing.size_fixed_cell(ordered, 'Gyroid', 8., .3, arrangement='cross', height=.08)
            assert not d.feasible and d.code == 'quick.cooling_unreachable'
        with np.errstate(under='raise'):
            for ordered in ([c_gov, c_tiny_flow], [c_tiny_flow, c_gov]):
                d = sizing.size_fixed_cell(ordered, 'Gyroid', 8., .3, arrangement='cross', height=.08)
                assert not d.feasible and d.code == 'quick.cooling_unreachable'

    # Caller RunControl callback exceptions must propagate as the original object with __cause__
    # intact (no wrapper in __context__, no water-state diagnosis, no Phase 2 retry).
    from functools import partial
    from types import SimpleNamespace
    from tm1.applications.design import workflow
    from tm1.cpp_interface.quick_design import _quick_error
    from tm1.physical_models.fluid_props import QuickDesignWaterFieldError
    from tm1.run_control.cancellation import CancelledError

    progress_calls = []
    root_cause = ValueError('underlying progress sink error')
    progress_err = OSError('first progress delivery failed')

    def failing_progress(percent):
        progress_calls.append(percent)
        if len(progress_calls) == 1:
            raise progress_err from root_cause

    def thermal_with_progress(*args, control=None, **kwargs):
        if control is not None:
            control.report_progress(100)
        return ForwardResult(340., 330., 150., 150., .01, .01, 1000., 1000.,
                             run_status={'converged': True})

    c_ok = DesignCase(1, 'air', 400., 2e5, .01, 'air', 300., 2e5, .01, 100., .05, .05)
    with monkeypatch.context() as mp:
        mp.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7})
        mp.setattr(sizing, 'dP_fracs', lambda *a, **kw: (.01, .01))
        mp.setattr(sizing, 'forward', thermal_with_progress)
        with pytest.raises(OSError) as caught:
            sizing.size_fixed_cell([c_ok], 'Diamond', 6., .4, control=RunControl(progress=failing_progress))
    assert caught.value is progress_err
    assert caught.value.__cause__ is root_cause
    assert caught.value.__context__ is None
    assert progress_calls == [100]

    # One-time cancel_check OSError after progress must propagate at forward 1 without Phase 2 retry.
    cancel_err = OSError('cancel check io error')
    cancel_armed = [False]
    cancel_fired = [False]
    fwd_seen = [0]

    def one_time_cancel():
        if cancel_armed[0] and not cancel_fired[0]:
            cancel_fired[0] = True
            raise cancel_err
        return False

    def thermal_then_poll(*args, control=None, **kwargs):
        fwd_seen[0] += 1
        if control is not None:
            control.report_progress(100)
            cancel_armed[0] = True
            control.check_cancelled()
        return ForwardResult(340., 330., 150., 150., .01, .01, 1000., 1000.,
                             run_status={'converged': True})

    with monkeypatch.context() as mp:
        mp.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7})
        mp.setattr(sizing, 'dP_fracs', lambda *a, **kw: (.01, .01))
        mp.setattr(sizing, 'forward', thermal_then_poll)
        with pytest.raises(OSError) as caught_cancel:
            sizing.size_fixed_cell([c_ok], 'Diamond', 6., .4,
                                   control=RunControl(cancel_check=one_time_cancel, progress=lambda _p: None))
    assert caught_cancel.value is cancel_err
    assert fwd_seen[0] == 1

    # functools.partial cancel_check raising ValueError with explicit KeyError cause inside forward
    # must propagate at forward 1 and leave fixed completed empty (not fall back to Phase 2).
    partial_cause = KeyError('partial cancel root')
    partial_err = ValueError('partial cancel failure')
    partial_state = {'armed': False, 'fired': False}
    partial_fwds = [0]

    def bound_cancel(state):
        if state['armed'] and not state['fired']:
            state['fired'] = True
            raise partial_err from partial_cause
        return False

    def thermal_real_poll(*args, control=None, **kwargs):
        partial_fwds[0] += 1
        partial_state['armed'] = True
        if control is not None:
            control.check_cancelled()
        return ForwardResult(340., 330., 150., 150., .01, .01, 1000., 1000.,
                             run_status={'converged': True})

    partial_completed = []
    with monkeypatch.context() as mp:
        mp.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7})
        mp.setattr(sizing, 'dP_fracs', lambda *a, **kw: (.01, .01))
        mp.setattr(sizing, 'forward', thermal_real_poll)
        with pytest.raises(ValueError) as caught_partial:
            workflow.run_design(
                [c_ok], mode='fixed', cell=('Diamond', 6., .4),
                control=RunControl(cancel_check=partial(bound_cancel, partial_state)),
                completed=partial_completed,
            )
    assert caught_partial.value is partial_err
    assert caught_partial.value.__cause__ is partial_cause
    assert caught_partial.value.__context__ is None
    assert partial_fwds == [1] and partial_completed == []

    # A progress callback raising a QuickDesignWaterFieldError built by _quick_error(3, ...)
    # with its cause must propagate as-is before water-state diagnosis, leaving completed empty.
    water_failure = SimpleNamespace(
        cause=b'water state outside liquid table', side=1, eos_failure=True,
        phase=1, index=(0, 0, 0), temperature_K=500.0, pressure_Pa=1e5,
        evaluation_K=((400.0, 320.0), (400.0, 320.0)),
        reynolds=((1000.0, 1000.0), (1000.0, 1000.0)),
    )
    water_err = _quick_error(3, 'water state invalid in callback', water_failure, (60, 40, 1))
    assert isinstance(water_err, QuickDesignWaterFieldError)
    water_cause = water_err.__cause__
    assert water_cause is not None
    water_prog_fired = [False]
    water_completed = []

    def water_raising_progress(_percent):
        if not water_prog_fired[0]:
            water_prog_fired[0] = True
            raise water_err

    with monkeypatch.context() as mp:
        mp.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7})
        mp.setattr(sizing, 'dP_fracs', lambda *a, **kw: (.01, .01))
        mp.setattr(sizing, 'forward', thermal_with_progress)
        with pytest.raises(QuickDesignWaterFieldError) as caught_water:
            workflow.run_design(
                [c_ok], mode='fixed', cell=('Diamond', 6., .4),
                control=RunControl(progress=water_raising_progress),
                completed=water_completed,
            )
    assert caught_water.value is water_err
    assert caught_water.value.__cause__ is water_cause
    assert water_completed == []

    # Shared decorator on both cancel_check (returning False) and thermal calculation:
    # a second-case ValueError from thermal calculation must still fall back to cooling_unreachable.
    def shared_logger(fn):
        def logged(*args, **kwargs):
            return fn(*args, **kwargs)
        return logged

    shared_cancel = shared_logger(lambda: False)
    shared_thermal = shared_logger(thermal)
    with monkeypatch.context() as mp:
        mp.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7})
        mp.setattr(sizing, 'dP_fracs', lambda *a, **kw: (.01, .01))
        mp.setattr(sizing, 'forward', shared_thermal)
        d_shared = sizing.size_fixed_cell(cases, 'Diamond', 6., .4,
                                          control=RunControl(cancel_check=shared_cancel))
    assert not d_shared.feasible and d_shared.code == 'quick.cooling_unreachable'

    # A project CancelledError raised inside the first _pressure_length call (called by _eval_s_dp)
    # must propagate with its explicit cause at 0 forward calls, never fall back to Phase 2.
    probe_cause = RuntimeError('probe cancel cause')
    probe_cancel = CancelledError('injected probe cancel')
    orig_pressure_length = sizing._pressure_length
    injected = [False]
    probe_fwds = [0]

    def cancelling_pressure_length(*args, **kwargs):
        if not injected[0]:
            injected[0] = True
            raise probe_cancel from probe_cause
        return orig_pressure_length(*args, **kwargs)

    def counted_thermal(*args, **kwargs):
        probe_fwds[0] += 1
        return thermal_with_progress(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7})
        mp.setattr(sizing, '_pressure_length', cancelling_pressure_length)
        mp.setattr(sizing, 'forward', counted_thermal)
        with pytest.raises(CancelledError) as caught_probe:
            sizing.size_fixed_cell([c_ok], 'Diamond', 6., .4)
    assert caught_probe.value is probe_cancel
    assert caught_probe.value.__cause__ is probe_cause
    assert probe_fwds == [0]


def test_pressure_certificate_preserves_cancel_check_identity_at_solver_entry(monkeypatch):
    """Phase 1 must pass the caller's original cancel_check object to QuickSolver.run and propagate adapter errors."""
    from functools import partial
    import threading
    from types import SimpleNamespace
    from tm1.applications.design import sizing, workflow
    from tm1.cpp_interface.quick_design import QuickSolver
    from tm1.run_control.cancellation import CancelledError
    from tm1.run_control.module_ports import RunControl

    class _CallableCancel:
        def __call__(self):
            return False

    c_ok = DesignCase(1, 'air', 400., 2e5, .01, 'air', 300., 2e5, .01, 100., .05, .05)
    stop = CancelledError('stop at QuickSolver.run entry')
    callables = [
        lambda: False,
        threading.Event().is_set,
        _CallableCancel(),
        partial(lambda _flag: False, 1),
    ]

    for original in callables:
        seen = []

        def fake_run(self, *args, cancel=None, **kwargs):
            seen.append(cancel)
            raise stop

        with monkeypatch.context() as mp:
            mp.setattr(QuickSolver, '__init__', lambda self, path: None)
            mp.setattr(QuickSolver, 'run', fake_run)
            with pytest.raises(CancelledError) as caught:
                sizing.size_fixed_cell([c_ok], 'Diamond', 6., .4, prop_model='mean',
                                       control=RunControl(cancel_check=original))
        assert caught.value is stop
        assert len(seen) == 1 and seen[0] is original

    # An exception raised by a functools.partial cancel_check inside QuickSolver.run's native poll
    # must be marked at the adapter call site and propagate without Phase 2 fallback.
    adapter_cause = KeyError('native adapter cancel root')
    adapter_err = ValueError('native adapter cancel failure')
    adapter_state = {'armed': False, 'fired': False}
    adapter_calls = [0]
    adapter_completed = []

    def bound_adapter_cancel(state):
        if state['armed'] and not state['fired']:
            state['fired'] = True
            raise adapter_err from adapter_cause
        return False

    def fake_run_quick(*args):
        adapter_calls[0] += 1
        cancel_cb = args[-2]
        adapter_state['armed'] = True
        cancel_cb()
        raise AssertionError('cancel_cb should have raised adapter_err')

    with monkeypatch.context() as mp:
        mp.setattr(QuickSolver, '__init__', lambda self, path: setattr(
            self, 'module', SimpleNamespace(INTERFACE_VERSION=1, run_quick=fake_run_quick)))
        with pytest.raises(ValueError) as caught_adapter:
            workflow.run_design(
                [c_ok], mode='fixed', cell=('Diamond', 6., .4), prop_model='mean',
                control=RunControl(cancel_check=partial(bound_adapter_cancel, adapter_state)),
                completed=adapter_completed,
            )
    assert caught_adapter.value is adapter_err
    assert caught_adapter.value.__cause__ is adapter_cause
    assert caught_adapter.value.__context__ is None
    assert adapter_calls == [1] and adapter_completed == []

    # Binding the active observer when QuickSolver.run registers native callbacks keeps
    # the same propagation if a native worker thread invokes the callback and rethrows it.
    thread_cause = KeyError('worker thread cancel root')
    thread_err = ValueError('worker thread cancel failure')
    thread_state = {'armed': False, 'fired': False}
    thread_calls = [0]
    thread_completed = []

    def thread_cancel():
        if thread_state['armed'] and not thread_state['fired']:
            thread_state['fired'] = True
            raise thread_err from thread_cause
        return False

    def fake_run_quick_other_thread(*args):
        thread_calls[0] += 1
        cancel_cb = args[-2]
        thread_state['armed'] = True
        caught_on_worker: list[BaseException] = []

        def worker():
            try:
                cancel_cb()
            except BaseException as exc:
                caught_on_worker.append(exc)

        t = threading.Thread(target=worker)
        t.start()
        t.join(timeout=5.0)
        assert not t.is_alive() and len(caught_on_worker) == 1
        raise caught_on_worker[0]

    with monkeypatch.context() as mp:
        mp.setattr(QuickSolver, '__init__', lambda self, path: setattr(
            self, 'module', SimpleNamespace(INTERFACE_VERSION=1, run_quick=fake_run_quick_other_thread)))
        with pytest.raises(ValueError) as caught_thread:
            workflow.run_design(
                [c_ok], mode='fixed', cell=('Diamond', 6., .4), prop_model='mean',
                control=RunControl(cancel_check=thread_cancel),
                completed=thread_completed,
            )
    assert caught_thread.value is thread_err
    assert caught_thread.value.__cause__ is thread_cause
    assert thread_calls == [1] and thread_completed == []

    # Non-empty-thread dispatch (direct and forwarded to another RunControl):
    # Design A's callback invoked on Design B's thread while Design B's observer is active
    # must notify only A's observer (once) and never overwrite B's recorded exception.
    for cb_kind, forwarded in (('progress', False), ('progress', True), ('cancel', True)):
        a_cause, b_cause = KeyError(f'A {cb_kind} root'), KeyError(f'B {cb_kind} root')
        a_err, b_err = ValueError(f'A {cb_kind}'), ValueError(f'B {cb_kind}')
        a_registered = threading.Event()
        a_done = threading.Event()
        a_cb_box: list = []
        a_caught_on_b: list[BaseException] = []
        entry_counts = {'design-A': 0, 'design-B': 0}
        armed = {'design-A': False, 'design-B': False}
        outcomes: dict[str, BaseException] = {}
        completed_by_design: dict[str, list] = {'design-A': [], 'design-B': []}

        def _make_ctrl(name, err_obj, cause_obj, use_forward):
            if cb_kind == 'progress':
                def _leaf(_percent, _e=err_obj, _c=cause_obj):
                    raise _e from _c
                prog = RunControl(progress=_leaf).report_progress if use_forward else _leaf
                return RunControl(progress=prog)

            def _cancel_leaf(_n=name, _e=err_obj, _c=cause_obj):
                if armed[_n]:
                    armed[_n] = False
                    raise _e from _c
                return False

            if use_forward:
                inner_ctrl = RunControl(cancel_check=_cancel_leaf)
                def _fwd_cancel(_inner=inner_ctrl):
                    _inner.check_cancelled()
                    return False
                return RunControl(cancel_check=_fwd_cancel)
            return RunControl(cancel_check=_cancel_leaf)

        def fake_run_quick_two_designs(*args):
            name = threading.current_thread().name
            entry_counts[name] += 1
            if entry_counts[name] > 1:
                raise CancelledError(f'{name} fell back to stage 2')
            cb = args[-1] if cb_kind == 'progress' else args[-2]
            if name == 'design-A':
                armed['design-A'] = True
                a_cb_box.append(cb)
                a_registered.set()
                assert a_done.wait(timeout=5.0)
                raise a_caught_on_b[0]
            assert a_registered.wait(timeout=5.0)
            armed['design-B'] = True
            b_exc = None
            try:
                cb(0) if cb_kind == 'progress' else cb()
            except BaseException as exc:
                b_exc = exc
            assert b_exc is not None
            try:
                a_cb_box[0](0) if cb_kind == 'progress' else a_cb_box[0]()
            except BaseException as exc:
                a_caught_on_b.append(exc)
            finally:
                a_done.set()
            raise b_exc

        def run_named(name, ctrl):
            try:
                workflow.run_design(
                    [c_ok], mode='fixed', cell=('Diamond', 6., .4), prop_model='mean',
                    control=ctrl, completed=completed_by_design[name],
                )
            except BaseException as exc:
                outcomes[name] = exc

        with monkeypatch.context() as mp:
            mp.setattr(QuickSolver, '__init__', lambda self, path: setattr(
                self, 'module', SimpleNamespace(INTERFACE_VERSION=1, run_quick=fake_run_quick_two_designs)))
            ctrl_a = _make_ctrl('design-A', a_err, a_cause, forwarded)
            ctrl_b = _make_ctrl('design-B', b_err, b_cause, False)
            ta = threading.Thread(target=run_named, args=('design-A', ctrl_a), name='design-A')
            tb = threading.Thread(target=run_named, args=('design-B', ctrl_b), name='design-B')
            ta.start()
            tb.start()
            ta.join(timeout=5.0)
            tb.join(timeout=5.0)
            assert not ta.is_alive() and not tb.is_alive()
        assert entry_counts == {'design-A': 1, 'design-B': 1}
        assert outcomes['design-A'] is a_err and outcomes['design-A'].__cause__ is a_cause
        assert outcomes['design-B'] is b_err and outcomes['design-B'].__cause__ is b_cause
        assert completed_by_design == {'design-A': [], 'design-B': []}


def test_run_control_preserves_warning_attribution_and_filters_without_observer(monkeypatch):
    """Without an active observer, RunControl calls callbacks directly with main warning attribution."""
    from pathlib import Path
    from types import SimpleNamespace
    import warnings
    from tm1.compute import compute
    from tm1.cpp_interface.quick_design import QuickSolver
    from tm1.data_types.compute_config import ComputeConfig
    from tm1.preprocess.api import prepare_quick_design
    from tm1.run_control.cancellation import CancelledError
    from tm1.run_control.module_ports import RunControl, observe_callback_errors
    from tm1.solvers.api import run_case

    c_ok = DesignCase(1, 'air', 400., 2e5, .01, 'air', 300., 2e5, .01, 100., .05, .05)
    prepared = prepare_quick_design(
        c_ok, 'Diamond', 6., .4, .08, .08, 'counter', case_id='r7-warn-check', prop_model='const',
    )

    progress_seen: list[int] = []

    def warn_cancel():
        warnings.warn('callback source', UserWarning, stacklevel=2)
        return bool(progress_seen)

    def warn_progress(percent):
        warnings.warn('callback source', UserWarning, stacklevel=2)
        progress_seen.append(percent)

    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter('default')
        with pytest.raises(CancelledError):
            run_case(prepared, control=RunControl(cancel_check=warn_cancel, progress=warn_progress))
    assert len(progress_seen) == 1
    source_warnings = [w for w in emitted if str(w.message) == 'callback source']
    locations = [(Path(w.filename).name, w.lineno) for w in source_warnings]
    assert len(source_warnings) == 3
    assert len(set(locations)) == 3
    assert sorted(name for name, _ in locations) == ['module_ports.py', 'module_ports.py', 'quick_design.py']

    # Without an active observer, QuickSolver.run passes the original progress handler to native run_quick.
    received_progress = []
    stop_probe = CancelledError('stop after registration')

    def inspect_run_quick(*args):
        received_progress.append(args[-1])
        raise stop_probe

    with monkeypatch.context() as mp:
        mp.setattr(QuickSolver, '__init__', lambda self, path: setattr(
            self, 'module', SimpleNamespace(INTERFACE_VERSION=1, run_quick=inspect_run_quick)))
        control = RunControl(progress=lambda _p: None)
        with pytest.raises(CancelledError) as caught_stop:
            run_case(prepared, control=control)
    assert caught_stop.value is stop_probe
    assert len(received_progress) == 1
    assert getattr(received_progress[0], '__func__', None) is RunControl.report_progress

    # Cancel return-value conversion errors outside cancel() must not be notified as callback errors,
    # and a single bound progress exception notifies an active observer exactly once.
    recorded: list[BaseException] = []
    conv_calls = [0]

    def bad_int_cancel():
        conv_calls[0] += 1
        return False if conv_calls[0] == 1 else 'not-an-int'

    def invoke_cancel_run_quick(*args):
        args[-2]()
        raise AssertionError('cancel_cb should fail int() conversion')

    with monkeypatch.context() as mp:
        mp.setattr(QuickSolver, '__init__', lambda self, path: setattr(
            self, 'module', SimpleNamespace(INTERFACE_VERSION=1, run_quick=invoke_cancel_run_quick)))
        with observe_callback_errors(recorded.append):
            with pytest.raises(ValueError):
                run_case(prepared, control=RunControl(cancel_check=bad_int_cancel))
    assert recorded == []

    def invoke_progress_run_quick(*args):
        args[-1](0)
        raise AssertionError('progress_cb should have raised single_err')

    for use_forward in (False, True):
        single_err = ValueError(f'single progress error fwd={use_forward}')
        prog_recorded: list[BaseException] = []

        def _raise_single(_p, _e=single_err):
            raise _e

        prog_cb = RunControl(progress=_raise_single).report_progress if use_forward else _raise_single
        with monkeypatch.context() as mp:
            mp.setattr(QuickSolver, '__init__', lambda self, path: setattr(
                self, 'module', SimpleNamespace(INTERFACE_VERSION=1, run_quick=invoke_progress_run_quick)))
            with observe_callback_errors(prog_recorded.append):
                with pytest.raises(ValueError) as caught_single:
                    run_case(prepared, control=RunControl(progress=prog_cb))
        assert caught_single.value is single_err
        assert prog_recorded == [single_err]

    # Active-observer module filter and default deduplication across standalone + fixed design
    # must match main (no extra Python frame on Quick progress, also for RunControl subclass overrides).
    import threading
    from tm1.applications.design import workflow

    subclass_logged: list[int] = []

    class _LoggingControl(RunControl):
        def report_progress(self, percent):
            subclass_logged.append(percent)
            return super().report_progress(percent)

    for use_subclass, warn_stacklevel in ((False, 4), (True, 5)):
        for module_pattern, expected_exc, expected_event_set in (
            (r'^tm1\.solvers\.quick_design$', UserWarning, False),
            (r'^tm1\.cpp_interface\.quick_design$', CancelledError, True),
        ):
            inner_cancel_event = threading.Event()
            outer_seen: list[int] = []
            inner_seen: list[int] = []
            subclass_logged.clear()

            def inner_progress(percent, _ev=inner_cancel_event, _seen=inner_seen, _sl=warn_stacklevel):
                _seen.append(percent)
                warnings.warn('inner progress', UserWarning, stacklevel=_sl)
                _ev.set()

            def outer_progress(
                percent,
                _ev=inner_cancel_event,
                _oseen=outer_seen,
                _iprog=inner_progress,
                _sub=use_subclass,
            ):
                if not _oseen:
                    _oseen.append(percent)
                    ctrl_cls = _LoggingControl if _sub else RunControl
                    run_case(prepared, control=ctrl_cls(cancel_check=_ev.is_set, progress=_iprog))
                raise CancelledError('stop outer')

            with warnings.catch_warnings(record=True):
                warnings.filterwarnings('error', message='inner progress', module=module_pattern)
                with pytest.raises(expected_exc):
                    workflow.run_design(
                        [c_ok], mode='fixed', cell=('Diamond', 6., .4), prop_model='mean',
                        control=RunControl(progress=outer_progress),
                    )
            assert outer_seen == [0] and len(inner_seen) == 1
            assert inner_cancel_event.is_set() is expected_event_set
            if use_subclass:
                assert subclass_logged == inner_seen

    from tm1.run_control.provenance import study_source

    dedup_seen: list[int] = []
    study_snapshot: dict = {}

    def dedup_cancel():
        warnings.warn('dedup callback', UserWarning, stacklevel=2)
        return bool(dedup_seen)

    def dedup_progress(percent):
        warnings.warn('dedup callback', UserWarning, stacklevel=3)
        dedup_seen.append(percent)

    with warnings.catch_warnings(record=True) as dedup_emitted:
        warnings.simplefilter('default')
        # Run workflow.run_design first so study_source() finishes its Git lookup
        # before warnings are recorded. On POSIX, subprocess.Popen calls
        # os.get_exec_path(), which mutates warnings.filters and clears registries.
        with pytest.raises(CancelledError):
            workflow.run_design(
                [c_ok], mode='fixed', cell=('Diamond', 6., .4), prop_model='mean',
                control=RunControl(cancel_check=dedup_cancel, progress=dedup_progress),
                provenance=study_snapshot,
            )
        count_design = sum(1 for w in dedup_emitted if str(w.message) == 'dedup callback')
        dedup_seen.clear()
        with study_source(study_snapshot):
            with pytest.raises(CancelledError):
                run_case(prepared, control=RunControl(cancel_check=dedup_cancel, progress=dedup_progress))
        count_after_standalone = sum(1 for w in dedup_emitted if str(w.message) == 'dedup callback')
    assert (count_design, count_after_standalone - count_design) == (3, 0)

    # compute() cancel_check with stacklevel=3 must attribute warnings to tm1.compute.
    polls = [0]

    def compute_poll():
        polls[0] += 1
        warnings.warn('compute poll notice', UserWarning, stacklevel=3)
        return polls[0] >= 2

    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='compute poll notice', module=r'^tm1\.compute$')
        with pytest.raises(UserWarning, match='compute poll notice'):
            compute(ComputeConfig(), control=RunControl(cancel_check=compute_poll))
    assert polls == [1]

    polls[0] = 0
    with warnings.catch_warnings(record=True) as compute_emitted:
        warnings.simplefilter('default')
        with pytest.raises(CancelledError):
            compute(ComputeConfig(), control=RunControl(cancel_check=compute_poll))
    assert polls == [2]
    poll_warnings = [w for w in compute_emitted if str(w.message) == 'compute poll notice']
    assert len(poll_warnings) == 2
    assert {Path(w.filename).name for w in poll_warnings} == {'compute.py'}
    assert len({w.lineno for w in poll_warnings}) == 2


@pytest.mark.parametrize('form', [
    'plain_function',
    'lambda',
    'bound_method',
    'partial',
    'callable_instance',
    'subclass_super',
    'forward_same_thread',
    'forward_other_thread',
    'compute_forwarding',
    'nested_designs',
])
@pytest.mark.parametrize('kind', ['progress', 'cancel'])
def test_quick_callback_forms_preserve_main_parity(monkeypatch, form, kind):
    """All progress and cancel callback forms keep main framing, dedup, propagation, and single notification."""
    from functools import partial
    import threading
    from types import SimpleNamespace
    import warnings
    from tm1.applications.design import workflow
    from tm1.compute import compute
    from tm1.cpp_interface.quick_design import QuickSolver
    from tm1.data_types.compute_config import ComputeConfig
    from tm1.preprocess.api import prepare_quick_design
    from tm1.run_control.cancellation import CancelledError
    from tm1.run_control.module_ports import RunControl, observe_callback_errors
    from tm1.run_control.provenance import study_source
    from tm1.solvers.api import run_case

    c_ok = DesignCase(1, 'air', 400., 2e5, .01, 'air', 300., 2e5, .01, 100., .05, .05)
    prepared = prepare_quick_design(
        c_ok, 'Diamond', 6., .4, .08, .08, 'counter', case_id=f'r9-{form}-{kind}', prop_model='const',
    )

    class _Holder:
        def __init__(self, leaf):
            self._leaf = leaf

        def progress(self, percent):
            return self._leaf(percent)

        def cancel(self):
            return self._leaf()

    class _Callable:
        __hash__ = None

        def __init__(self, leaf):
            self._leaf = leaf

        def __call__(self, *args):
            return self._leaf(*args)

    class _SubControl(RunControl):
        def report_progress(self, percent):
            return super().report_progress(percent)

        def check_cancelled(self):
            return super().check_cancelled()

    def _partial_call(leaf, _tag, *args):
        return leaf(*args)

    def _build_control(cb_kind, leaf, other_cancel=None, other_progress=None):
        if cb_kind == 'progress':
            if form == 'plain_function':
                return RunControl(cancel_check=other_cancel, progress=leaf), 0
            if form == 'lambda':
                return RunControl(cancel_check=other_cancel, progress=lambda p: leaf(p)), 1
            if form == 'bound_method':
                return RunControl(cancel_check=other_cancel, progress=_Holder(leaf).progress), 1
            if form == 'partial':
                return RunControl(cancel_check=other_cancel, progress=partial(_partial_call, leaf, 'p')), 1
            if form == 'callable_instance':
                return RunControl(cancel_check=other_cancel, progress=_Callable(leaf)), 1
            if form == 'subclass_super':
                return _SubControl(cancel_check=other_cancel, progress=leaf), 1
            return RunControl(cancel_check=other_cancel, progress=RunControl(progress=leaf).report_progress), 1
        if form == 'plain_function':
            return RunControl(cancel_check=leaf, progress=other_progress), 0
        if form == 'lambda':
            return RunControl(cancel_check=lambda: leaf(), progress=other_progress), 1
        if form == 'bound_method':
            return RunControl(cancel_check=_Holder(leaf).cancel, progress=other_progress), 1
        if form == 'partial':
            return RunControl(cancel_check=partial(_partial_call, leaf, 'c'), progress=other_progress), 1
        if form == 'callable_instance':
            return RunControl(cancel_check=_Callable(leaf), progress=other_progress), 1
        if form == 'subclass_super':
            return _SubControl(cancel_check=leaf, progress=other_progress), 0
        inner_ctrl = RunControl(cancel_check=leaf)

        def _fwd_cancel():
            inner_ctrl.check_cancelled()
            return False

        return RunControl(cancel_check=_fwd_cancel, progress=other_progress), 2

    # 1. Module-filter attribution on the real native Quick solve.
    for pat, expected_exc, expected_event in (
        (r'^tm1\.solvers\.quick_design$', UserWarning, False),
        (r'^tm1\.cpp_interface\.quick_design$', CancelledError, True),
    ):
        ev = threading.Event()
        outer_seen: list[int] = []
        calls = [0]
        if form == 'compute_forwarding':
            if kind == 'progress':
                def _leaf_p(_p, _ev=ev):
                    warnings.warn('parity warn', UserWarning, stacklevel=6)
                    _ev.set()

                def _outer_p(p, _os=outer_seen, _ev=ev, _lp=_leaf_p):
                    if not _os:
                        _os.append(p)
                        compute(
                            ComputeConfig(),
                            control=RunControl(cancel_check=_ev.is_set, progress=_lp),
                            progress_cb=lambda _x: None,
                            prepare=lambda _cfg, case_id=None: prepared,
                            solve=run_case,
                            evaluate=lambda r: r,
                        )
                    raise CancelledError('stop outer')
            else:
                def _leaf_c(_ev=ev, _calls=calls):
                    _calls[0] += 1
                    if _calls[0] == 6:
                        warnings.warn('parity warn', UserWarning, stacklevel=4)
                        _ev.set()
                        return True
                    return False

                def _outer_p(p, _os=outer_seen, _lc=_leaf_c):
                    if not _os:
                        _os.append(p)
                        compute(
                            ComputeConfig(),
                            control=RunControl(cancel_check=_lc),
                            progress_cb=lambda _x: None,
                            prepare=lambda _cfg, case_id=None: prepared,
                            solve=run_case,
                            evaluate=lambda r: r,
                        )
                    raise CancelledError('stop outer')
        elif form == 'nested_designs':
            inner_seen: list[int] = []
            if kind == 'progress':
                def _inner_p(p, _ev=ev, _is=inner_seen):
                    _is.append(p)
                    warnings.warn('parity warn', UserWarning, stacklevel=4)
                    _ev.set()

                def _outer_p(p, _os=outer_seen, _ev=ev, _ip=_inner_p):
                    if not _os:
                        _os.append(p)
                        workflow.run_design(
                            [c_ok], mode='fixed', cell=('Diamond', 6., .4), prop_model='mean',
                            control=RunControl(cancel_check=_ev.is_set, progress=_ip),
                        )
                    raise CancelledError('stop outer')
            else:
                def _inner_c(_ev=ev, _is=inner_seen):
                    if _is:
                        warnings.warn('parity warn', UserWarning, stacklevel=4)
                        _ev.set()
                        return True
                    return False

                def _outer_p(p, _os=outer_seen, _ic=_inner_c, _is=inner_seen):
                    if not _os:
                        _os.append(p)
                        workflow.run_design(
                            [c_ok], mode='fixed', cell=('Diamond', 6., .4), prop_model='mean',
                            control=RunControl(cancel_check=_ic, progress=_is.append),
                        )
                    raise CancelledError('stop outer')
        else:
            if kind == 'progress':
                _, extra = _build_control('progress', lambda _p: None)

                def _leaf_p(_p, _ev=ev, _sl=4 + extra):
                    warnings.warn('parity warn', UserWarning, stacklevel=_sl)
                    _ev.set()

                inner_ctrl, _ = _build_control('progress', _leaf_p, other_cancel=ev.is_set)
            else:
                _, extra = _build_control('cancel', lambda: False)

                def _leaf_c(_ev=ev, _calls=calls, _sl=4 + extra):
                    _calls[0] += 1
                    if _calls[0] == 2:
                        warnings.warn('parity warn', UserWarning, stacklevel=_sl)
                        _ev.set()
                        return True
                    return False

                inner_ctrl, _ = _build_control('cancel', _leaf_c)

            def _outer_p(p, _os=outer_seen, _ic=inner_ctrl):
                if not _os:
                    _os.append(p)
                    run_case(prepared, control=_ic)
                raise CancelledError('stop outer')

        with warnings.catch_warnings(record=True):
            warnings.filterwarnings('error', message='parity warn', module=pat)
            with pytest.raises(expected_exc):
                workflow.run_design(
                    [c_ok], mode='fixed', cell=('Diamond', 6., .4), prop_model='mean',
                    control=RunControl(progress=_outer_p),
                )
        assert ev.is_set() is expected_event

    # 2. Default deduplication across active-observer vs standalone calls (POSIX-safe study_source).
    dedup_seen: list[int] = []
    snap: dict = {}
    with warnings.catch_warnings(record=True) as dedup_rec:
        warnings.simplefilter('default')
        if form == 'compute_forwarding':
            def _dc():
                warnings.warn('parity dedup', UserWarning, stacklevel=2)
                return bool(dedup_seen)

            def _dp(p):
                warnings.warn('parity dedup', UserWarning, stacklevel=5)
                dedup_seen.append(p)

            with study_source():
                with observe_callback_errors(lambda _e: None):
                    with pytest.raises(CancelledError):
                        compute(
                            ComputeConfig(),
                            control=RunControl(cancel_check=_dc, progress=_dp),
                            progress_cb=lambda _x: None,
                            prepare=lambda _cfg, case_id=None: prepared,
                            solve=run_case,
                            evaluate=lambda r: r,
                        )
                c1 = sum(1 for w in dedup_rec if str(w.message) == 'parity dedup')
                dedup_seen.clear()
                with pytest.raises(CancelledError):
                    compute(
                        ComputeConfig(),
                        control=RunControl(cancel_check=_dc, progress=_dp),
                        progress_cb=lambda _x: None,
                        prepare=lambda _cfg, case_id=None: prepared,
                        solve=run_case,
                        evaluate=lambda r: r,
                    )
                c2 = sum(1 for w in dedup_rec if str(w.message) == 'parity dedup') - c1
        elif form == 'nested_designs':
            def _dc():
                warnings.warn('parity dedup', UserWarning, stacklevel=2)
                return bool(dedup_seen)

            def _dp(p):
                warnings.warn('parity dedup', UserWarning, stacklevel=3)
                dedup_seen.append(p)

            called_once = [False]

            def _outer_dedup(_p):
                if not called_once[0]:
                    called_once[0] = True
                    workflow.run_design(
                        [c_ok], mode='fixed', cell=('Diamond', 6., .4), prop_model='mean',
                        control=RunControl(cancel_check=_dc, progress=_dp), provenance=snap,
                    )
                raise CancelledError('stop outer')

            with pytest.raises(CancelledError):
                workflow.run_design(
                    [c_ok], mode='fixed', cell=('Diamond', 6., .4), prop_model='mean',
                    control=RunControl(progress=_outer_dedup),
                )
            c1 = sum(1 for w in dedup_rec if str(w.message) == 'parity dedup')
            dedup_seen.clear()
            with study_source(snap):
                with pytest.raises(CancelledError):
                    run_case(prepared, control=RunControl(cancel_check=_dc, progress=_dp))
            c2 = sum(1 for w in dedup_rec if str(w.message) == 'parity dedup') - c1
        else:
            if kind == 'progress':
                _, extra = _build_control('progress', lambda _p: None)

                def _dp(p, _sl=3 + extra):
                    warnings.warn('parity dedup', UserWarning, stacklevel=_sl)
                    dedup_seen.append(p)

                def _dc():
                    warnings.warn('parity dedup', UserWarning, stacklevel=2)
                    return bool(dedup_seen)

                ctrl, _ = _build_control('progress', _dp, other_cancel=_dc)
            else:
                _, extra = _build_control('cancel', lambda: False)

                def _dc(_sl=2 + extra):
                    warnings.warn('parity dedup', UserWarning, stacklevel=_sl)
                    return bool(dedup_seen)

                def _dp(p):
                    warnings.warn('parity dedup', UserWarning, stacklevel=3)
                    dedup_seen.append(p)

                ctrl, _ = _build_control('cancel', _dc, other_progress=_dp)

            with pytest.raises(CancelledError):
                workflow.run_design(
                    [c_ok], mode='fixed', cell=('Diamond', 6., .4), prop_model='mean',
                    control=ctrl, provenance=snap,
                )
            c1 = sum(1 for w in dedup_rec if str(w.message) == 'parity dedup')
            dedup_seen.clear()
            with study_source(snap):
                with pytest.raises(CancelledError):
                    run_case(prepared, control=ctrl)
            c2 = sum(1 for w in dedup_rec if str(w.message) == 'parity dedup') - c1
    assert (c1, c2) == (3, 0)

    # 3. Native entry count, exception identity and __cause__, and exact single notification.
    cause = KeyError(f'{form}-{kind}-cause')
    err = ValueError(f'{form}-{kind}-err')
    entries = [0]
    armed = [False]
    recorded: list[BaseException] = []
    inner_recorded: list[BaseException] = []
    other_thread_recorded: list[BaseException] = []
    orig_init = QuickSolver.__init__

    if form == 'forward_other_thread':
        def _fake_other(*args):
            entries[0] += 1
            if entries[0] > 1:
                raise CancelledError('fell back to stage 2')
            armed[0] = True
            cb = args[-1] if kind == 'progress' else args[-2]
            box: list[BaseException] = []

            def _worker():
                with observe_callback_errors(other_thread_recorded.append):
                    try:
                        cb(0) if kind == 'progress' else cb()
                    except BaseException as exc:
                        box.append(exc)

            t = threading.Thread(target=_worker)
            t.start()
            t.join(timeout=5.0)
            assert not t.is_alive() and len(box) == 1
            raise box[0]

        def patch_init(self, path):
            setattr(self, 'module', SimpleNamespace(INTERFACE_VERSION=1, run_quick=_fake_other))
    else:
        def patch_init(self, path):
            orig_init(self, path)
            real_rq = self.module.run_quick

            def _wrapped(*args):
                entries[0] += 1
                if form != 'nested_designs' or entries[0] == 2:
                    armed[0] = True
                return real_rq(*args)

            self.module = SimpleNamespace(INTERFACE_VERSION=self.module.INTERFACE_VERSION, run_quick=_wrapped)

    with monkeypatch.context() as mp:
        mp.setattr(QuickSolver, '__init__', patch_init)
        with observe_callback_errors(recorded.append):
            with pytest.raises(ValueError) as caught:
                if form == 'compute_forwarding':
                    if kind == 'progress':
                        def _fail_p(_p):
                            raise err from cause
                        c_ctrl = RunControl(progress=_fail_p)
                    else:
                        def _fail_c():
                            if armed[0]:
                                armed[0] = False
                                raise err from cause
                            return False
                        c_ctrl = RunControl(cancel_check=_fail_c)
                    compute(
                        ComputeConfig(),
                        control=c_ctrl,
                        progress_cb=lambda _x: None,
                        prepare=lambda _cfg, case_id=None: prepared,
                        solve=run_case,
                        evaluate=lambda r: r,
                    )
                elif form == 'nested_designs':
                    if kind == 'progress':
                        def _inner_fail(_p):
                            raise err from cause
                        in_ctrl = RunControl(progress=_inner_fail)
                    else:
                        def _inner_fail_c():
                            if armed[0]:
                                armed[0] = False
                                raise err from cause
                            return False
                        in_ctrl = RunControl(cancel_check=_inner_fail_c)

                    def _outer_fail(_p):
                        with observe_callback_errors(inner_recorded.append):
                            workflow.run_design(
                                [c_ok], mode='fixed', cell=('Diamond', 6., .4), prop_model='mean',
                                control=in_ctrl,
                            )

                    workflow.run_design(
                        [c_ok], mode='fixed', cell=('Diamond', 6., .4), prop_model='mean',
                        control=RunControl(progress=_outer_fail),
                    )
                else:
                    if kind == 'progress':
                        def _leaf(_p):
                            raise err from cause
                        ctrl, _ = _build_control('progress', _leaf)
                    else:
                        def _leaf():
                            if armed[0]:
                                armed[0] = False
                                raise err from cause
                            return False
                        ctrl, _ = _build_control('cancel', _leaf)
                    workflow.run_design(
                        [c_ok], mode='fixed', cell=('Diamond', 6., .4), prop_model='mean',
                        control=ctrl,
                    )

    assert caught.value is err and caught.value.__cause__ is cause
    assert entries == ([2] if form == 'nested_designs' else [1])
    assert recorded == [err]
    if form == 'nested_designs':
        assert inner_recorded == [err]
    if form == 'forward_other_thread':
        assert other_thread_recorded == []


def test_observe_callback_errors_releases_recorder_on_exit_for_inherited_contexts():
    """Exited observation scopes release recorders for inherited tasks and keep valid outer scopes."""
    import asyncio
    import contextvars
    import gc
    import weakref
    from tm1.applications.design import workflow
    from tm1.run_control.cancellation import CancelledError
    from tm1.run_control.module_ports import RunControl, observe_callback_errors

    class _ProbeError(ValueError):
        pass

    c_ok = DesignCase(1, 'air', 400., 2e5, .01, 'air', 300., 2e5, .01, 100., .05, .05)

    async def run_suspended_task_check():
        handled = asyncio.Event()
        release = asyncio.Event()
        probe_refs: list[weakref.ReferenceType] = []
        child_tasks: list[asyncio.Task] = []

        async def child():
            def raise_probe():
                raise _ProbeError('post-design child error')

            try:
                RunControl(cancel_check=raise_probe).check_cancelled()
            except _ProbeError as exc:
                probe_refs.append(weakref.ref(exc))
            handled.set()
            await release.wait()

        def on_progress(_percent):
            if not child_tasks:
                child_tasks.append(asyncio.create_task(child()))
            raise CancelledError('stop design after spawning task')

        completed = []
        with pytest.raises(CancelledError):
            workflow.run_design(
                [c_ok], mode='fixed', cell=('Diamond', 6., .4), prop_model='const',
                control=RunControl(progress=on_progress), completed=completed,
            )
        assert completed == [] and len(child_tasks) == 1
        await handled.wait()
        gc.collect()
        assert len(probe_refs) == 1 and probe_refs[0]() is None
        release.set()
        await child_tasks[0]

    asyncio.run(run_suspended_task_check())

    # Nested scopes: exiting the inner scope invalidates and releases its recorder while
    # keeping a still-valid outer observer active for copied contexts; exiting outer invalidates both.
    outer_seen: list[BaseException] = []
    inner_seen: list[BaseException] = []

    def make_recorder(target):
        def record(exc):
            target.append(exc)
        return record

    outer_rec = make_recorder(outer_seen)
    inner_rec = make_recorder(inner_seen)
    outer_ref = weakref.ref(outer_rec)
    inner_ref = weakref.ref(inner_rec)

    with observe_callback_errors(outer_rec):
        del outer_rec
        with observe_callback_errors(inner_rec):
            del inner_rec
            copied = contextvars.copy_context()
        gc.collect()
        assert inner_ref() is None
        err1 = _ProbeError('after inner exit')
        with pytest.raises(_ProbeError):
            copied.run(RunControl(cancel_check=lambda: (_ for _ in ()).throw(err1)).check_cancelled)
        assert inner_seen == [] and outer_seen == [err1]

    gc.collect()
    assert outer_ref() is None
    err2_ref_holder: list[weakref.ReferenceType] = []

    def raise_and_catch_err2():
        def fail():
            raise _ProbeError('after outer exit')
        try:
            RunControl(cancel_check=fail).check_cancelled()
        except _ProbeError as exc:
            err2_ref_holder.append(weakref.ref(exc))

    copied.run(raise_and_catch_err2)
    gc.collect()
    assert len(err2_ref_holder) == 1 and err2_ref_holder[0]() is None
    assert inner_seen == [] and outer_seen == [err1]


def test_pressure_certificate_isolates_probe_warnings_and_fp_policy(monkeypatch):
    import warnings
    import numpy as np
    from tm1.applications.design import sizing
    from tm1.applications.design.forward import ForwardResult
    from tm1.physical_models.df_surrogate import predict
    from tm1.run_control.run_warnings import warning_scope

    # Certified case where Phase 1 analytical probes see choke at narrow widths, but the
    # certified optimum does not: no probe-only df_choke warning or registry mutation may leak.
    c_h2 = DesignCase(1, 'air', 400., 2e5, .025, 'air', 300., 2e5, .01, 100., .1, .0044)
    l0 = 0.04980665303308937
    orig_dp = sizing.dP_fracs

    def thermal_h2(case, topo, l, t, s, length, arrangement, **kwargs):
        dph, dpc = orig_dp(case, topo, l, t, s, length, arrangement)
        q = 100.0 * (length / l0)
        return ForwardResult(340., 330., q, q, dph, dpc, 1000., 1000., run_status={'converged': True})

    saved_choke = set(predict._CHOKE_WARNED)
    try:
        with monkeypatch.context() as mp:
            mp.setattr(sizing, 'solve_Lx', lambda *a, **kw: (l0, None))
            mp.setattr(sizing, 'forward', thermal_h2)
            predict._CHOKE_WARNED.clear()
            with warning_scope({}) as outer:
                d1 = sizing.size_fixed_cell([c_h2], 'Diamond', 7., .5, arrangement='cross')
            assert d1.feasible and not any(k[0] == 'df_choke' for k in outer)
            assert not predict._CHOKE_WARNED

            with warnings.catch_warnings(record=True) as emitted:
                warnings.simplefilter('always')
                d2 = sizing.size_fixed_cell([c_h2], 'Diamond', 7., .5, arrangement='cross')
            assert d2.feasible and emitted == [] and not predict._CHOKE_WARNED

            with warnings.catch_warnings():
                warnings.simplefilter('error')
                d3 = sizing.size_fixed_cell([c_h2], 'Diamond', 7., .5, arrangement='cross')
            assert d3.feasible and not predict._CHOKE_WARNED

            # Caller same-line UserWarning before and after sizing must still deduplicate once
            # under the default filter (Phase 1 probes must not bump warnings filter version).
            def emit_caller_notice():
                warnings.warn('caller same-line notice', UserWarning, stacklevel=1)

            with warnings.catch_warnings(record=True) as caller_emitted:
                warnings.simplefilter('default')
                emit_caller_notice()
                d4 = sizing.size_fixed_cell([c_h2], 'Diamond', 7., .5, arrangement='cross')
                emit_caller_notice()
            assert d4.feasible
            assert [str(w.message) for w in caller_emitted] == ['caller same-line notice']
    finally:
        predict._CHOKE_WARNED.clear()
        predict._CHOKE_WARNED.update(saved_choke)

    # Uncertified Phase 1 probes must keep under='warn' counts equal to main across all filters.
    undercooled = ForwardResult(395., 305., 1., 1., .01, .01, 1000., 1000.,
                                run_status={'converged': True})
    c_uf = DesignCase(1, 'air', 400., 2e5, 1e-160, 'air', 300., 2e5, .01, 500., .05, .05)
    with monkeypatch.context() as mp:
        mp.setattr(sizing, 'forward', lambda *a, **kw: undercooled)
        for action, expected in (('always', 15), ('default', 1), ('once', 1), ('module', 1)):
            with np.errstate(under='warn'), warning_scope({}), warnings.catch_warnings(record=True) as emitted:
                warnings.simplefilter(action)
                d_uf = sizing.size_fixed_cell([c_uf], 'Diamond', 6., .4, arrangement='counter')
            assert not d_uf.feasible and d_uf.code == 'quick.cooling_unreachable'
            msgs = [str(w.message) for w in emitted]
            assert msgs.count('underflow encountered in power') == expected
            assert msgs.count('underflow encountered in multiply') == expected


def test_pressure_certificate_does_not_capture_other_thread_warnings(monkeypatch):
    """A warning emitted by another thread during Phase 1's _pressure_length probe must reach the caller."""
    import threading
    import warnings
    from tm1.applications.design import sizing
    from tm1.applications.design.forward import ForwardResult
    from tm1.physical_models.df_surrogate import predict

    c_h2 = DesignCase(1, 'air', 400., 2e5, .025, 'air', 300., 2e5, .01, 100., .1, .0044)
    l0 = 0.04980665303308937
    orig_dp = sizing.dP_fracs
    orig_pressure_length = sizing._pressure_length

    def thermal_h2(case, topo, l, t, s, length, arrangement, **kwargs):
        dph, dpc = orig_dp(case, topo, l, t, s, length, arrangement)
        q = 100.0 * (length / l0)
        return ForwardResult(340., 330., q, q, dph, dpc, 1000., 1000., run_status={'converged': True})

    ready = threading.Condition()
    state = {'in_probe': False, 'stop': False}
    thread_emitted = threading.Event()
    first_seen = [False]

    def syncing_pressure_length(*args, **kwargs):
        if not first_seen[0]:
            first_seen[0] = True
            with ready:
                state['in_probe'] = True
                ready.notify_all()
            assert thread_emitted.wait(timeout=5.0)
        return orig_pressure_length(*args, **kwargs)

    def bg_warn():
        with ready:
            ready.wait_for(lambda: state['in_probe'] or state['stop'], timeout=5.0)
            if not state['in_probe']:
                return
        warnings.warn('concurrent thread notice', UserWarning, stacklevel=1)
        thread_emitted.set()

    saved_choke = set(predict._CHOKE_WARNED)
    try:
        with monkeypatch.context() as mp:
            mp.setattr(sizing, 'solve_Lx', lambda *a, **kw: (l0, None))
            mp.setattr(sizing, 'forward', thermal_h2)
            mp.setattr(sizing, '_pressure_length', syncing_pressure_length)
            predict._CHOKE_WARNED.clear()
            with warnings.catch_warnings(record=True) as concurrent_emitted:
                warnings.simplefilter('default')
                worker = threading.Thread(target=bg_warn)
                worker.start()
                try:
                    design = sizing.size_fixed_cell([c_h2], 'Diamond', 7., .5, arrangement='cross')
                finally:
                    with ready:
                        state['stop'] = True
                        ready.notify_all()
                    worker.join(timeout=5.0)
                    assert not worker.is_alive()
        assert first_seen[0]
        assert design.feasible
        assert thread_emitted.is_set()
        assert [str(w.message) for w in concurrent_emitted] == ['concurrent thread notice']
    finally:
        predict._CHOKE_WARNED.clear()
        predict._CHOKE_WARNED.update(saved_choke)


def test_pressure_certificate_cross_air_68_6kw_baseline_contract(monkeypatch):
    """Lock the 68.6 kW cross-flow air rectangular Design under the approved Phase 1 contract."""
    from tm1.applications.design import sizing, workflow
    from tm1.run_control.module_ports import RunControl

    case = DesignCase(1, 'air', 688.0, 1_089_000.0, 0.2855,
                      'air', 320.0, 300_000.0, 0.3, 68587.06818505522, 0.08, 0.06)
    orig_fwd = sizing.forward
    calls = []

    def counted_fwd(*args, **kwargs):
        calls.append((args[4], args[5]))
        return orig_fwd(*args, **kwargs)

    monkeypatch.setattr(sizing, 'forward', counted_fwd)
    control = RunControl(cpu_threads=1, cancel_check=lambda: False)
    designs, best = workflow.run_design(
        [case], mode='fixed', cell=('Gyroid', 6.0, 0.4),
        arrangement='cross', prop_model='const', height=0.08, control=control,
    )
    assert len(designs) == 1
    d = designs[0]
    assert best is d and d.feasible and d.code is None and d.details == ()
    assert calls == [(d.s, d.Lx)]
    assert d.s == pytest.approx(0.0909392000940485, rel=1e-12, abs=0.0)
    assert d.Lx == pytest.approx(0.18784056538411686, rel=1e-12, abs=0.0)
    assert d.V == pytest.approx(0.0013665656608996325, rel=1e-12, abs=0.0)
    assert d.weight == pytest.approx(2.2291518483584785, rel=1e-12, abs=0.0)
    assert d.dP_hot_max == pytest.approx(0.07855173940103287, rel=1e-12, abs=0.0)
    assert d.dP_cold_max == pytest.approx(0.06, rel=1e-12, abs=0.0)
    pc = d.percase[0]
    assert pc['Q_W'] >= 68587.06818505522
    assert pc['Q_W'] == pytest.approx(68587.06818654423, rel=1e-9, abs=0.0)
    assert pc['run_status']['converged'] is True
    assert pc['acceptance_reasons'] == [] and pc['warnings'] == []
