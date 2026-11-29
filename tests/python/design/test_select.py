from tm1.applications.design.select import enumerate_select
from tm1.applications.design import select, sizing
from tm1.run_control.module_ports import RunControl
import pytest


def test_enumerate_returns_pareto_and_best(monkeypatch):
    candidates = {
        6.: sizing.Design(True, l=6., V=.002),
        7.: sizing.Design(True, l=7., V=.001),
        8.: sizing.Design(False, l=8.),
    }
    monkeypatch.setattr(select, 'size_fixed_cell', lambda cases, topo, l, *a, **kw: candidates[l])
    designs, best = enumerate_select([], nodes=dict(topo=['Diamond'], l=[6., 7., 8.], t=[.5]))
    assert designs == list(candidates.values()) and best is candidates[7.]
    assert 'min-V' in select.pareto_tags(designs)[id(best)]


@pytest.mark.parametrize('n_jobs', [1, 2])
def test_failed_selection_preserves_completed_candidates(monkeypatch, tmp_path, n_jobs):
    failure = ValueError('candidate failed')

    def candidate(cases, topo, l, t, *args, **kwargs):
        # The two pool processes share the budget of 3 threads: 3 // 2 each.
        assert kwargs['control'].cpu_threads == (3 if n_jobs == 1 else 1)
        (tmp_path / str(l)).write_text('started')
        if l == 6:
            raise failure
        return sizing.Design(False, topo=topo, l=l, t=t, reason='not feasible')

    monkeypatch.setattr(select, 'size_fixed_cell', candidate)
    completed = []
    with pytest.raises(ValueError, match='candidate failed') as caught:
        enumerate_select([], nodes=dict(topo=['Diamond'], l=[4, 5, 6, 7, 8, 9], t=[.4]),
                         n_jobs=n_jobs, completed=completed, control=RunControl(cpu_threads=3))
    assert [d.l for d in completed] == [4, 5]
    assert not any((tmp_path / str(l)).exists() for l in (8, 9))
    if n_jobs == 1:
        assert caught.value is failure
        assert not (tmp_path / '7').exists()
        assert any(frame.name == 'candidate' for frame in caught.traceback)
    else:
        assert caught.value.__cause__ is not None  # Original loky remote traceback.


def test_selection_completed_buffer_belongs_to_one_run(monkeypatch):
    design = sizing.Design(True, topo='Diamond', l=5., t=.4, V=.01)
    monkeypatch.setattr(select, 'size_fixed_cell', lambda *a, **kw: design)
    completed = []
    nodes = dict(topo=['Diamond'], l=[5], t=[.4])
    results, best = enumerate_select([], nodes=nodes, completed=completed)
    assert results is completed and results == [design] and best is design
    with pytest.raises(ValueError, match='empty'):
        enumerate_select([], nodes=nodes, completed=completed)
    assert completed == [design]  # A rejected reuse must not clear old results.


@pytest.mark.parametrize('jobs,cpu_threads', [(None, None), (1, None), (1, 4), (8, 2), (-2, None)])
def test_pool_width_and_threads_stay_within_the_cpu_budget(monkeypatch, jobs, cpu_threads):
    """W = min(R, B, candidates) processes with B // W native threads each; jobs=1 is serial with B."""
    import os
    import joblib

    widths, seen = [], []

    class Pool:
        def __init__(self, n_jobs, backend):
            assert backend == 'loky'
            widths.append(n_jobs)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def __call__(self, tasks):
            return [function(*args, **kwargs) for function, args, kwargs in tasks]

    def candidate(cases, topo, l, t, *args, control, **kwargs):
        seen.append(control.native_cpu_threads())
        return sizing.Design(True, topo=topo, l=l, t=t, V=l)

    monkeypatch.setattr(joblib, 'Parallel', Pool)
    monkeypatch.setattr(select, 'size_fixed_cell', candidate)
    nodes = dict(topo=['Diamond', 'Gyroid'], l=[float(l) for l in range(4, 14)], t=[.3, .4])
    control = RunControl(cpu_threads=cpu_threads)
    designs, _ = enumerate_select([], nodes=nodes, n_jobs=jobs, control=control)
    assert [(d.topo, d.l, d.t) for d in designs] == [
        (topo, l, t) for topo in nodes['topo'] for l in nodes['l'] for t in nodes['t']]
    budget = min(cpu_threads or 8, os.cpu_count() or 1)
    requested = budget if jobs is None else joblib.effective_n_jobs(jobs)
    width = 1 if jobs == 1 else min(requested, budget, len(designs))
    print(f'jobs={jobs} cpu_threads={cpu_threads}: W={width}, threads={seen[0]}, budget={budget}')
    assert widths == ([] if width == 1 else [width])
    assert set(seen) == {budget if width == 1 else budget // width}
    assert width * seen[0] <= budget


def test_empty_candidate_list_gives_no_rows_and_no_pool(monkeypatch):
    import joblib
    monkeypatch.setattr(joblib, 'Parallel', lambda *a, **kw: pytest.fail('a pool started without candidates'))
    monkeypatch.setattr(select, 'size_fixed_cell', lambda *a, **kw: pytest.fail('sizing ran without candidates'))
    for nodes in (dict(topo=['Diamond'], l=[], t=[.4]), dict(topo=['Diamond'], l=[5.], t=[])):
        assert enumerate_select([], nodes=nodes, n_jobs=-1) == ([], None)
