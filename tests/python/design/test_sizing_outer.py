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
    monkeypatch.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .8, 'epsilon_A': .4, 'D_h': .003})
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
    monkeypatch.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7, 'epsilon_A': .35, 'D_h': .003})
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
    monkeypatch.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7, 'epsilon_A': .35, 'D_h': .003})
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

    monkeypatch.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7, 'epsilon_A': .35, 'D_h': .003})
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

    monkeypatch.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7, 'epsilon_A': .35, 'D_h': .003})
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


def _count_native_quick_entries(monkeypatch):
    """Wrap QuickSolver.run_quick in the current monkeypatch context and return the entry counter."""
    from types import SimpleNamespace
    from tm1.cpp_interface.quick_design import QuickSolver

    orig_init = QuickSolver.__init__
    entries = [0]

    def counting_init(self, path):
        orig_init(self, path)
        real_rq = self.module.run_quick

        def wrapped_rq(*args):
            entries[0] += 1
            return real_rq(*args)

        self.module = SimpleNamespace(INTERFACE_VERSION=self.module.INTERFACE_VERSION, run_quick=wrapped_rq)

    monkeypatch.setattr(QuickSolver, '__init__', counting_init)
    return entries


def test_pressure_certificate_keeps_main_error_priority_on_phase1_error(monkeypatch):
    from dataclasses import replace
    import numpy as np
    from tm1.applications.design import sizing, workflow
    from tm1.applications.design.forward import ForwardResult
    from tm1.run_control.cancellation import CancelledError
    from tm1.run_control.module_ports import RunControl

    # r1 M1 (both condition orders): dominant cool_gov fails acceptance at (s_dp, lx_dp)
    # first and aborts Phase 1 before any secondary condition runs.
    c_gov_unreach = DesignCase(1, 'air', 400., 2e5, .02, 'air', 300., 2e5, .02, 500., .05, .05)
    c_other_err = DesignCase(2, 'air', 400., 2e5, .01, 'air', 300., 2e5, .01, 100., .05, .05)

    for ordered in ([c_gov_unreach, c_other_err], [c_other_err, c_gov_unreach]):
        seen_ids = []

        def thermal(case, *args, _seen=seen_ids, **kwargs):
            _seen.append(case.case)
            if case.case == 2:
                raise ValueError('quick-design Q: unavailable: controlled second-case error')
            return ForwardResult(395., 305., 10., 10., .01, .01, 1000., 1000.,
                                 run_status={'converged': True})

        with monkeypatch.context() as mp:
            mp.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7, 'epsilon_A': .35, 'D_h': .003})
            mp.setattr(sizing, 'dP_fracs', lambda *a, **kw: (.01, .01))
            mp.setattr(sizing, 'forward', thermal)
            design = sizing.size_fixed_cell(ordered, 'Diamond', 6., .4)
        assert not design.feasible and design.code == 'quick.cooling_unreachable'
        facts = design.details[0]['details']
        assert (facts['phase'], facts['stage'], facts['condition_id']) == ('span_search', 'governing_condition', 1)
        assert 2 not in seen_ids

    # 3-case chain: cool_gov passes at (s_dp, lx_dp), middle condition fails acceptance and
    # aborts Phase 1 before the third condition raises ValueError; Phase 2 rejects middle.
    c_gov_ok = DesignCase(1, 'air', 400., 2e5, .03, 'air', 300., 2e5, .03, 500., .05, .05)
    c_mid_unreach = DesignCase(2, 'air', 400., 2e5, .02, 'air', 300., 2e5, .02, 200., .05, .05)
    c_bad_err = DesignCase(3, 'air', 400., 2e5, .01, 'air', 300., 2e5, .01, 100., .05, .05)
    chain_seen = []

    def thermal_chain(case, *args, **kwargs):
        chain_seen.append(case.case)
        if case.case == 3:
            raise ValueError('quick-design Q: unavailable: controlled third-case error')
        if case.case == 2:
            return ForwardResult(395., 305., 10., 10., .01, .01, 1000., 1000.,
                                 run_status={'converged': True})
        return ForwardResult(340., 330., 600., 600., .01, .01, 1000., 1000.,
                             run_status={'converged': True})

    with monkeypatch.context() as mp:
        mp.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7, 'epsilon_A': .35, 'D_h': .003})
        mp.setattr(sizing, 'dP_fracs', lambda *a, **kw: (.01, .01))
        mp.setattr(sizing, 'forward', thermal_chain)
        d_chain = sizing.size_fixed_cell([c_gov_ok, c_mid_unreach, c_bad_err], 'Diamond', 6., .4)
    assert not d_chain.feasible and d_chain.code == 'quick.cooling_unreachable'
    chain_facts = d_chain.details[0]['details']
    assert (chain_facts['phase'], chain_facts['stage'], chain_facts['condition_id']) == (
        'all_condition', 'all_condition_bracket', 2,
    )
    assert 3 not in chain_seen

    # Certified multi-case Design preserves original percase order even when cool_gov is not index 0.
    c_minor_ok = DesignCase(2, 'air', 400., 2e5, .01, 'air', 300., 2e5, .01, 100., .05, .05)
    eval_order = []

    def thermal_cert(case, *args, **kwargs):
        eval_order.append(case.case)
        return ForwardResult(340., 330., 600., 600., .01, .01, 1000., 1000.,
                             run_status={'converged': True})

    with monkeypatch.context() as mp:
        mp.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7, 'epsilon_A': .35, 'D_h': .003})
        mp.setattr(sizing, 'dP_fracs', lambda *a, **kw: (.01, .01))
        mp.setattr(sizing, 'forward', thermal_cert)
        d_cert = sizing.size_fixed_cell([c_minor_ok, c_gov_ok], 'Diamond', 6., .4)
    assert d_cert.feasible and eval_order == [1, 2]
    assert [row['case'] for row in d_cert.percase] == [2, 1]

    # Analytical probe computation errors (ZeroDivisionError at dPlim=0 or underflow='raise')
    # fall back to Phase 2 under either condition order, preserving cooling_unreachable.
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

    # A project CancelledError raised inside _pressure_length propagates at 0 forward calls.
    c_ok = DesignCase(1, 'air', 400., 2e5, .01, 'air', 300., 2e5, .01, 100., .05, .05)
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
        return ForwardResult(340., 330., 150., 150., .01, .01, 1000., 1000.,
                             run_status={'converged': True})

    with monkeypatch.context() as mp:
        mp.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7, 'epsilon_A': .35, 'D_h': .003})
        mp.setattr(sizing, '_pressure_length', cancelling_pressure_length)
        mp.setattr(sizing, 'forward', counted_thermal)
        with pytest.raises(CancelledError) as caught_probe:
            sizing.size_fixed_cell([c_ok], 'Diamond', 6., .4)
    assert caught_probe.value is probe_cancel
    assert caught_probe.value.__cause__ is probe_cause
    assert probe_fwds == [0]

    # R10-1: prop_model='mean' with any sCO2 side skips Phase 1 and matches main on both
    # public run_design examples (two-case fixed height 80 mm -> rejected row, 143 case-1 solves;
    # single sCO2 case at 670 K -> first-sample native ValueError, status 1, 0 published rows).
    g_sco2 = DesignCase(1, 'air', 500., 800000., .1, 'air', 320., 800000., .05, 7370., .0001082, .0754)
    b_sco2 = DesignCase(2, 'air', 800., 800000., .004, ' sCO2 ', 699.95, 9000000., .004, 1., .05, .05)
    sco2_opts = dict(
        mode='fixed', cell=('Diamond', 6., .4), arrangement='cross',
        prop_model='mean', control=RunControl(cpu_threads=1),
    )
    orig_fwd = sizing.forward
    fwd_case_ids = []

    def tracking_fwd(case, *args, **kwargs):
        fwd_case_ids.append(case.case)
        return orig_fwd(case, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(sizing, 'forward', tracking_fwd)
        rows, best = workflow.run_design([g_sco2, b_sco2], height=.08, **sco2_opts)
    assert best is None and len(rows) == 1 and not rows[0].feasible
    assert rows[0].code == 'quick.pressure_at_max_span'
    sco2_facts = rows[0].details[0]['details']
    assert (sco2_facts['phase'], sco2_facts['stage']) == ('span_search', 'pressure_length')
    assert fwd_case_ids == [1] * 143

    sco2_single_completed = []
    with monkeypatch.context() as mp:
        entries = _count_native_quick_entries(mp)
        with pytest.raises(ValueError) as caught_sco2:
            workflow.run_design(
                [replace(b_sco2, case=1, cold_fluid='sco2', T_in_c=670.)],
                completed=sco2_single_completed, **sco2_opts,
            )
    assert sco2_single_completed == [] and entries == [1]
    diag = caught_sco2.value.diagnostic
    assert diag['code'] == 'stage.invalid_input' and diag['details']['stage'] == 'quick'
    assert diag['details']['status'] == 1


def test_pressure_certificate_propagates_callback_errors_and_handles_water_search(monkeypatch):
    """Caller callback errors propagate on native entry 1, and water-search errors fall back cleanly."""
    from tm1.applications.design import sizing, workflow
    from tm1.applications.design.forward import ForwardResult
    from tm1.physical_models.fluid_props import QuickDesignWaterFieldError
    from tm1.run_control.cancellation import CancelledError
    from tm1.run_control.module_ports import RunControl

    c_ok = DesignCase(1, 'air', 400., 2e5, .01, 'air', 300., 2e5, .01, 100., .05, .05)

    # Direct propagation of caller RunControl callback errors on the real native Quick solve.
    for exc_cls in (ValueError, OSError, CancelledError):
        completed = []
        root_cause = KeyError(f'{exc_cls.__name__} root')
        cb_err = exc_cls(f'{exc_cls.__name__} from progress')
        seen_prog = []

        def failing_progress(percent, _seen=seen_prog, _err=cb_err, _cause=root_cause):
            _seen.append(percent)
            if len(_seen) == 1:
                raise _err from _cause

        with monkeypatch.context() as mp:
            entries = _count_native_quick_entries(mp)
            with pytest.raises(exc_cls) as caught:
                workflow.run_design(
                    [c_ok], mode='fixed', cell=('Diamond', 6., .4), prop_model='mean',
                    control=RunControl(progress=failing_progress), completed=completed,
                )
        assert caught.value is cb_err and caught.value.__cause__ is root_cause
        assert caught.value.__context__ is None
        assert entries == [1] and seen_prog == [0] and completed == []

    # RunControl subclass override raising after super().report_progress() propagates on entry 1.
    sub_completed = []
    sub_seen = []
    sub_cause = KeyError('override root')
    sub_err = ValueError('override failed after super')

    class _PostSuperFailControl(RunControl):
        def report_progress(self, percent):
            super().report_progress(percent)
            if len(sub_seen) == 1:
                raise sub_err from sub_cause
            raise CancelledError('unexpected second delivery')

    with monkeypatch.context() as mp:
        sub_entries = _count_native_quick_entries(mp)
        with pytest.raises(ValueError) as caught_sub:
            workflow.run_design(
                [c_ok], mode='fixed', cell=('Diamond', 6., .4), prop_model='mean',
                control=_PostSuperFailControl(progress=sub_seen.append), completed=sub_completed,
            )
    assert caught_sub.value is sub_err and caught_sub.value.__cause__ is sub_cause
    assert sub_entries == [1] and sub_seen == [0] and sub_completed == []

    # Stateful RunControl subclass where cancel_check=self.should_cancel reads state updated
    # by report_progress shares one receiver instance and cancels on the first poll after progress 0.
    stateful_completed = []
    observed_reads = []

    class _StatefulCancelControl(RunControl):
        def __post_init__(self):
            super().__post_init__()
            object.__setattr__(self, 'latest', None)
            object.__setattr__(self, 'cancel_check', self.should_cancel)

        def should_cancel(self):
            observed_reads.append(self.latest)
            return self.latest is not None

        def report_progress(self, percent):
            assert self.latest is None
            object.__setattr__(self, 'latest', percent)
            return super().report_progress(percent)

    with monkeypatch.context() as mp:
        stateful_entries = _count_native_quick_entries(mp)
        with pytest.raises(CancelledError):
            workflow.run_design(
                [c_ok], mode='fixed', cell=('Diamond', 6., .4), prop_model='mean',
                control=_StatefulCancelControl(progress=lambda _p: None), completed=stateful_completed,
            )
    assert stateful_entries == [1] and stateful_completed == []
    assert 0 in observed_reads

    # R10-2: QuickDesignWaterFieldError without native grid fields must fall back
    # cleanly to Phase 2 instead of raising KeyError('pass') or AttributeError.
    no_detail_fired = [False]

    def fail_once_no_details(*args, **kwargs):
        if not no_detail_fired[0]:
            no_detail_fired[0] = True
            raise QuickDesignWaterFieldError('water error without details')
        return ForwardResult(340., 330., 150., 150., .01, .01, 1000., 1000.,
                             run_status={'converged': True})

    with monkeypatch.context() as mp:
        mp.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7, 'epsilon_A': .35, 'D_h': .003})
        mp.setattr(sizing, 'dP_fracs', lambda *a, **kw: (.01, .01))
        mp.setattr(sizing, 'forward', fail_once_no_details)
        d_nodetail = sizing.size_fixed_cell([c_ok], 'Diamond', 6., .4)
    assert d_nodetail.feasible and no_detail_fired[0]


@pytest.mark.parametrize('trigger', ('progress', 'cancel'))
def test_pressure_certificate_callback_water_exhaustion_falls_back(monkeypatch, trigger):
    """Inner solve_Lx water-search exhaustion raised inside a callback falls back cleanly."""
    from tm1.applications.design import sizing, workflow
    from tm1.physical_models.fluid_props import QuickDesignWaterFieldError
    from tm1.run_control.module_ports import RunControl

    outer = DesignCase(1, 'air', 400., 200000., .01, 'air', 300., 200000., .01, 10., .05, .05)
    inner = DesignCase(1, 'air', 500., 200000., .01, 'water', 290., 2300., .01, 1., .05, .25)
    monkeypatch.setattr(sizing, 'LX_MAX', 0.01205)

    inner_water_errors = [0]

    def trigger_water_exhaustion():
        try:
            sizing.solve_Lx(inner, 'Diamond', 6., .4, 0.18671752079254478, 'cross', prop_model='mean')
        except QuickDesignWaterFieldError:
            inner_water_errors[0] += 1
            raise

    fired = [False]
    if trigger == 'progress':
        def on_progress(percent):
            if percent == 0 and not fired[0]:
                fired[0] = True
                trigger_water_exhaustion()

        control = RunControl(cpu_threads=1, progress=on_progress)
    else:
        seen_p0 = [False]

        def mark_p0(percent):
            if percent == 0:
                seen_p0[0] = True

        def on_cancel():
            if seen_p0[0] and not fired[0]:
                fired[0] = True
                trigger_water_exhaustion()
            return False

        control = RunControl(cpu_threads=1, progress=mark_p0, cancel_check=on_cancel)

    rows, best = workflow.run_design(
        [outer], mode='fixed', cell=('Diamond', 6., .4), arrangement='cross',
        prop_model='mean', control=control,
    )
    assert inner_water_errors == [1]
    assert len(rows) == 1 and best is rows[0] and best.feasible is True
    assert best.s == pytest.approx(0.05680810298379903, rel=1e-12, abs=0.0)
    assert best.Lx == pytest.approx(0.012, rel=1e-12, abs=0.0)


def test_pressure_certificate_input_gates_and_benchmark_coverage(monkeypatch):
    """Input-only gates restore main on R11-1/R11-2 while allowing all 40 P3/D1 geometries."""
    import json
    from tm1.applications.design import select, sizing, workflow
    from tm1.run_control.module_ports import RunControl

    # R11-1 row 1: low-Re air/air in const and mean returns main's 13 solves and rejection.
    air_low_re = DesignCase(1, 'air', 350., 800000., 5e-7, 'air', 290., 800000., 5e-7, 1., .05, .05)
    orig_fwd = sizing.forward
    for prop_model in ('const', 'mean'):
        fwd_calls = []

        def counted_fwd(*args, _calls=fwd_calls, **kwargs):
            _calls.append(1)
            return orig_fwd(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(sizing, 'forward', counted_fwd)
            rows, best = workflow.run_design(
                [air_low_re], mode='fixed', cell=('Diamond', 6., .4), arrangement='cross',
                height=.08, k_s=sizing.K_STEEL, prop_model=prop_model,
                control=RunControl(cpu_threads=1),
            )
        assert len(fwd_calls) == 13
        assert best is None and len(rows) == 1 and not rows[0].feasible
        assert rows[0].code == 'quick.cooling_unreachable'
        facts = rows[0].details[0]['details']
        assert (facts['phase'], facts['stage']) == ('span_search', 'governing_condition')

    # R11-1 rows 2 and 3: low-Re sCO2/sCO2 (const) and non-default k_s water/water (const, mean)
    # return main's first-entry native FloatingPointError (status 4) with 0 published rows.
    for fluid, pressure, mdot, duty, k_s, prop_model in (
        ('sco2', 9e6, 1e-6, 0.01, sizing.K_STEEL, 'const'),
        ('water', 8e5, 0.001, 1.0, 2000.0, 'const'),
        ('water', 8e5, 0.001, 1.0, 2000.0, 'mean'),
    ):
        case = DesignCase(1, fluid, 350., pressure, mdot, fluid, 290., pressure, mdot, duty, .05, .05)
        completed = []
        with monkeypatch.context() as mp:
            entries = _count_native_quick_entries(mp)
            with pytest.raises(FloatingPointError) as caught:
                workflow.run_design(
                    [case], mode='fixed', cell=('Diamond', 6., .4), arrangement='cross',
                    height=.08, k_s=k_s, prop_model=prop_model,
                    control=RunControl(cpu_threads=1), completed=completed,
                )
        assert entries == [1] and completed == []
        diag = caught.value.diagnostic
        assert diag['code'] == 'numeric.floating_point'
        assert diag['details']['stage'] == 'quick' and diag['details']['status'] == 4

    # R11-2: second-case air outside cp fit range [250, 1000] K or non-Quick fluid ('co2')
    # skips Phase 1 and restores main's 143 case-1 solves and pressure rejection row.
    g_case = DesignCase(1, 'air', 500., 800000., .1, 'air', 320., 800000., .05, 7370., .0001082, .0754)
    for second in (
        DesignCase(2, 'air', 6500., 800000., .004, 'air', 300., 800000., .004, .001, .05, .05, dT=.1),
        DesignCase(2, 'air', 450., 800000., .004, 'co2', 350., 8000000., .004, 1., .05, .05),
    ):
        fwd_case_ids = []

        def track_case_id(case, *args, _ids=fwd_case_ids, **kwargs):
            _ids.append(case.case)
            return orig_fwd(case, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(sizing, 'forward', track_case_id)
            rows, best = workflow.run_design(
                [g_case, second], mode='fixed', cell=('Diamond', 6., .4), arrangement='cross',
                height=.08, k_s=sizing.K_STEEL, prop_model='mean',
                control=RunControl(cpu_threads=1),
            )
        assert fwd_case_ids == [1] * 143
        assert best is None and len(rows) == 1 and not rows[0].feasible
        assert rows[0].code == 'quick.pressure_at_max_span'
        facts = rows[0].details[0]['details']
        assert (facts['phase'], facts['stage']) == ('span_search', 'pressure_length')

    # R12-3: water at 0.1 kg/s stays above the Nu Re floor so k_s=16 allows and k_s=2000 skips.
    water_hi_re = DesignCase(1, 'water', 350., 800000., 0.1, 'water', 290., 800000., 0.1, 100., .05, .05)
    geo_d64 = sizing.tpms_geometry('Diamond', 6., .4, sizing.K_STEEL, N=sizing.GEOM_N)
    s_lo_d64 = max(0.010, sizing.N_MIN * 6. / 1000.0)
    lo_lx_d64 = max(2.0 * 6. / 1000.0, 1e-3)
    for prop_model in ('const', 'mean'):
        assert sizing._certificate_inputs_allowed(
            [water_hi_re], geo_d64, s_lo_d64, lo_lx_d64, 'cross', sizing.K_STEEL, prop_model, .08
        ) is True
        assert sizing._certificate_inputs_allowed(
            [water_hi_re], geo_d64, s_lo_d64, lo_lx_d64, 'cross', 2000.0, prop_model, .08
        ) is False

    # R13-1: a case-folding str subclass with uppercase 'AIR' content compares equal to 'air'
    # via __eq__, but the gate must inspect base str.__str__ text and skip Phase 1.
    class _FoldedStr(str):
        def __eq__(self, other):
            return str.__str__(self).lower() == str(other).lower()

        def __hash__(self):
            return hash(str.__str__(self).lower())

    folded_upper = _FoldedStr('AIR')
    assert folded_upper == 'air'
    case_folded = DesignCase(1, folded_upper, 688.0, 1_089_000.0, 0.2855,
                             folded_upper, 320.0, 300_000.0, 0.3, 68587.06818505522, 0.08, 0.06)
    assert sizing._certificate_inputs_allowed(
        [case_folded], geo_d64, s_lo_d64, lo_lx_d64, 'cross', sizing.K_STEEL, 'const', .08
    ) is False

    # Benchmark coverage: none of the 40 P3/D1 geometries triggers an input gate.
    from itertools import product
    spec = json.loads((ROOT / 'engineering' / 'scripts' / 'restructure_cases.json').read_text(encoding='utf-8'))
    p3_case = DesignCase(**spec['quick_design'])
    geometries = list(product(select.NODES['topo'], select.NODES['l'], select.NODES['t']))
    assert len(geometries) == 40
    for topo, l_mm, t_mm in geometries:
        geo = sizing.tpms_geometry(topo, l_mm, t_mm, sizing.K_STEEL, N=sizing.GEOM_N)
        s_lo = max(0.010, sizing.N_MIN * l_mm / 1000.0)
        lo_lx = max(2.0 * l_mm / 1000.0, 1e-3)
        for prop_model in ('const', 'mean'):
            assert sizing._certificate_inputs_allowed(
                [p3_case], geo, s_lo, lo_lx, 'cross', sizing.K_STEEL, prop_model, None
            ) is True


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


@pytest.mark.parametrize('label_type', ('str', 'numpy_str'))
def test_pressure_certificate_cross_air_68_6kw_baseline_contract(monkeypatch, label_type):
    """Lock the 68.6 kW cross-flow air rectangular Design under the approved Phase 1 contract."""
    import numpy as np
    from tm1.applications.design import sizing, workflow
    from tm1.run_control.module_ports import RunControl

    make_label = np.str_ if label_type == 'numpy_str' else str
    case = DesignCase(1, make_label('air'), 688.0, 1_089_000.0, 0.2855,
                      make_label('air'), 320.0, 300_000.0, 0.3, 68587.06818505522, 0.08, 0.06)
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
