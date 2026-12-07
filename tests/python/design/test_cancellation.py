"""Quick design cancellation does not kill an active native solve or loky wave."""
from types import SimpleNamespace
import importlib

import pytest

from tm1.applications.design import sizing, select
from tm1.applications.design.cases import DesignCase
from tm1.run_control.cancellation import CancelledError
from tm1.run_control.module_ports import RunControl


def test_sizing_stops_between_forward_solves(monkeypatch):
    calls = []
    def forward(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(fields=None, T_out_hot=300.)
    monkeypatch.setattr(sizing, 'forward', forward)
    control = RunControl(cancel_check=lambda: bool(calls))
    with pytest.raises(CancelledError):
        sizing.solve_Lx(None, 'Diamond', 6., .4, .1, 'counter',
                        target=350., control=control)
    assert len(calls) == 1


@pytest.mark.parametrize('stage', ['search', 'final'])
def test_sizing_cancels_inside_forward(monkeypatch, stage):
    execution = importlib.import_module(
        'tm1.solvers.quick_design')
    calls = []
    cancellation = CancelledError('cancelled inside the active thermal solve')
    control = RunControl(cancel_check=lambda: bool(calls))

    def thermal(_case, actual_control):
        calls.append(actual_control.cancel_check)
        assert actual_control.cancel_check()
        raise cancellation

    if stage == 'final':
        monkeypatch.setattr(sizing, 'solve_Lx', lambda *a, **kw: (.1, None))
    monkeypatch.setattr(execution, 'run_case', thermal)
    case = DesignCase(1, 'air', 600., 4e5, .01, 'air', 300., 4e5, .01,
                      None, .08, .08, dT=100.)
    with pytest.raises(CancelledError) as caught:
        sizing.size_fixed_cell([case], 'Diamond', 7., .5, prop_model='mean', control=control)
    assert caught.value is cancellation
    assert len(calls) == 1 and calls[0] is control.cancel_check


@pytest.mark.parametrize('n_jobs', [1, 2])
def test_enumeration_retains_completed_candidates_before_cancel(monkeypatch, tmp_path, n_jobs):
    def candidate(cases, topo, l, t, *args, **kwargs):
        (tmp_path / f'{l}.txt').write_text('finished')
        return sizing.Design(False, l=l)
    monkeypatch.setattr(select, 'size_fixed_cell', candidate)
    control = RunControl(cancel_check=lambda: len(list(tmp_path.glob('*.txt'))) >= 2)
    with pytest.raises(select.SelectionCancelled) as exc:
        select.enumerate_select([], nodes=dict(topo=['Diamond'], l=[4, 5, 6, 7], t=[.4]),
                                n_jobs=n_jobs, control=control)
    assert sorted(path.name for path in tmp_path.glob('*.txt')) == ['4.txt', '5.txt']
    assert [d.l for d in exc.value.results] == [4, 5]


def test_partial_export_marks_scope_without_changing_feasibility(tmp_path):
    from openpyxl import load_workbook
    from tm1.applications.design.report import write_xlsx
    design = sizing.Design(True, topo='Gyroid', l=5., t=.4, V=.01)
    path = tmp_path / 'partial.xlsx'
    assert write_xlsx(path, [design], partial=True) == (1, 1, 0)
    workbook = load_workbook(path)
    for sheet in workbook:
        rows = list(sheet.values)
        status = rows[0].index('任务状态')
        assert '已取消：部分候选' in rows[1][status]
    summary = list(workbook['构型汇总'].values)
    assert summary[1][summary[0].index('可行')] == '是'
    assert summary[1][summary[0].index('标记')].startswith('已完成候选内')


@pytest.mark.parametrize('mode', ['fixed', 'serial_auto'])
def test_cancel_before_final_keeps_zero_completed_rows_after_phase1_miss(monkeypatch, mode):
    from threading import Event
    from tm1.applications.design import workflow
    from tm1.applications.design.forward import ForwardResult

    bad_final = ForwardResult(340., 330., 150., 150., .06, .01, 1000., 1000.,
                              run_status={'converged': True})
    good_search = ForwardResult(340., 330., 150., 150., .01, .01, 1000., 1000.,
                                run_status={'converged': True})
    monkeypatch.setattr(sizing, 'tpms_geometry', lambda *a, **kw: {'epsilon': .7, 'epsilon_A': .35, 'D_h': .003})
    monkeypatch.setattr(sizing, 'dP_fracs', lambda *a, **kw: (.01, .01))
    monkeypatch.setattr(
        sizing, 'forward',
        lambda *a, tol=sizing.LTNE_TOL, **kw: bad_final if tol == sizing.LTNE_TOL else good_search,
    )
    cancel_event = Event()
    orig_lx_all = sizing._Lx_all

    def cancel_after_all_k(*args, **kwargs):
        result = orig_lx_all(*args, **kwargs)
        cancel_event.set()
        return result

    monkeypatch.setattr(sizing, '_Lx_all', cancel_after_all_k)
    cond = DesignCase(1, 'air', 400., 101325., .01, 'air', 300., 101325., .01, 100., .05, .05)
    completed = []
    control = RunControl(cancel_check=cancel_event.is_set)
    if mode == 'fixed':
        with pytest.raises(CancelledError):
            workflow.run_design([cond], mode='fixed', cell=('Diamond', 6., .4),
                                control=control, completed=completed)
    else:
        with pytest.raises(select.SelectionCancelled):
            workflow.run_design([cond], mode='auto', nodes=dict(topo=['Diamond'], l=[6.], t=[.4]),
                                n_jobs=1, control=control, completed=completed)
    assert completed == []


@pytest.mark.parametrize('trigger', ['first_thermal', 'final_thermal', 'after_design_built'])
@pytest.mark.parametrize('mode,cells,expected_l', [
    ('fixed', [6.], []),
    ('serial_auto', [6.], []),
    ('serial_auto', [5., 6.], [5.]),
])
def test_cancel_before_publishing_certified_candidate_keeps_completed_prefix(
        monkeypatch, trigger, mode, cells, expected_l):
    """Lock the user-approved 2026-12-06 H3 cancel contract for certified candidates.

    On fixed and serial paths, when cancellation is observed during the single thermal solve
    of a certified candidate (first_thermal / final_thermal) or after its feasible Design is
    built but before publication (after_design_built), the in-flight candidate is discarded
    while candidates completed before it remain intact.
    """
    from threading import Event
    from tm1.applications.design import workflow
    from tm1.applications.design.forward import ForwardResult
    from tm1.run_control import run_warnings

    cancel_event = Event()
    cond = DesignCase(1, 'air', 400., 2e5, .002, 'air', 300., 2e5, .002, 100., .05, .05)
    orig_design = sizing.Design

    def thermal(case, topo, l, t, s, length, arrangement, **kwargs):
        if l == 6.:
            if trigger == 'first_thermal':
                cancel_event.set()
            elif trigger == 'final_thermal' and run_warnings._current.get() is not None:
                cancel_event.set()
        return ForwardResult(340., 330., 150., 150., .01, .01, 1000., 1000.,
                             run_status={'converged': True})

    def wrapped_design(*args, **kwargs):
        design = orig_design(*args, **kwargs)
        if trigger == 'after_design_built' and design.feasible and design.l == 6.:
            cancel_event.set()
        return design

    monkeypatch.setattr(sizing, 'forward', thermal)
    monkeypatch.setattr(sizing, 'Design', wrapped_design)
    completed = []
    control = RunControl(cancel_check=cancel_event.is_set)
    if mode == 'fixed':
        with pytest.raises(CancelledError):
            workflow.run_design([cond], mode='fixed', cell=('Diamond', cells[0], .4),
                                arrangement='counter', control=control, completed=completed)
    else:
        with pytest.raises(select.SelectionCancelled) as exc:
            workflow.run_design([cond], mode='auto', nodes=dict(topo=['Diamond'], l=cells, t=[.4]),
                                arrangement='counter', n_jobs=1, control=control, completed=completed)
        assert [d.l for d in exc.value.results] == expected_l
    assert [d.l for d in completed] == expected_l
