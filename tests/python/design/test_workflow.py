"""Test the shared Quick Design workflow and its candidate-keeping rules."""
from __future__ import annotations

import pytest

from tm1.applications.cli import design as cli
from tm1.applications.design import optimize, select, sizing
from tm1.applications.design.workflow import run_design
from tm1.run_control.cancellation import CancelledError
from tm1.run_control.module_ports import RunControl


def _sized_with_source(cases, topo, l, t, *args, **kwargs):
    # Each loky worker imports this module. The patches of the test apply only to the parent process.
    from tm1.run_control.provenance import source_context
    return sizing.Design(True, topo=topo, l=l, t=t, V=l, percase=[source_context()])


@pytest.mark.parametrize('n_jobs', [1, 2])
def test_run_design_keeps_the_source_revision_of_its_entry(monkeypatch, tmp_path, n_jobs):
    from tm1.run_control import provenance
    pin = tmp_path / 'data-revision.txt'
    pin.write_text('A')
    monkeypatch.setattr(provenance, 'SOURCE_ROOT', tmp_path)
    monkeypatch.setattr(select, 'size_fixed_cell', _sized_with_source)

    def cancel_check():
        pin.write_text('B')  # The live revision changes after the study entry.
        return False

    results, _ = run_design(['case1'], nodes=dict(topo=['Diamond'], l=[5., 6.], t=[.4]),
                            n_jobs=n_jobs, control=RunControl(cancel_check=cancel_check))
    assert [design.percase[0]['data']['declared_revision'] for design in results] == ['A', 'A']
    assert provenance.source_context()['data']['declared_revision'] == 'B'


@pytest.mark.parametrize('feasible', [True, False])
def test_run_design_fixed_forwards_controls_and_skips_refinement(monkeypatch, feasible):
    seen = {}
    design = sizing.Design(feasible, topo='Diamond', l=7., t=.5, V=.002)

    def fixed(cases, topo, l, t, arrangement, *, rho_s, k_s, prop_model, height, control):
        seen.update(cases=cases, cell=(topo, l, t), arrangement=arrangement,
                    rho_s=rho_s, k_s=k_s, prop_model=prop_model,
                    height=height, control=control)
        return design

    monkeypatch.setattr(sizing, 'size_fixed_cell', fixed)
    monkeypatch.setattr(optimize, 'warm_start_joint',
                        lambda *a, **kw: pytest.fail('refinement ran in fixed mode'))
    cases = ['case1']
    control = RunControl(cpu_threads=2)
    completed = []
    results, best = run_design(
        cases,
        mode='fixed',
        arrangement='counter',
        cell=('Diamond', 7., .5),
        refine=True,
        rho_s=2700.,
        k_s=150.,
        prop_model='mean',
        height=.75,
        control=control,
        completed=completed,
    )
    assert results is completed and results == [design]
    assert best is (design if feasible else None)
    assert seen == dict(
        cases=cases, cell=('Diamond', 7., .5), arrangement='counter',
        rho_s=2700., k_s=150., prop_model='mean', height=.75, control=control,
    )


@pytest.mark.parametrize('outcome,appended', [
    ('improved', True),
    ('fallback', False),
    ('infeasible', False),
    ('not_smaller', False),
    ('nan_volume', False),
])
def test_run_design_auto_and_refinement_acceptance(monkeypatch, outcome, appended):
    candidates = {
        5.: sizing.Design(False, topo='Diamond', l=5., t=.4, V=.0005, reason='dP>lim@final'),
        6.: sizing.Design(True, topo='Diamond', l=6., t=.4, V=.003),
        7.: sizing.Design(True, topo='Diamond', l=7., t=.4, V=.002),
    }
    refine_seen = {}

    def candidate(cases, topo, l, t, arrangement, **kwargs):
        return candidates[l]

    def refine(cases, baseline, arrangement, *, rho_s, k_s, prop_model, height, control):
        refine_seen.update(baseline=baseline, arrangement=arrangement, rho_s=rho_s,
                           k_s=k_s, prop_model=prop_model, height=height, control=control)
        if outcome == 'improved':
            return sizing.Design(True, topo='Diamond', l=6.8, t=.42, V=.0015)
        if outcome == 'fallback':
            return baseline
        if outcome == 'infeasible':
            return sizing.Design(False, topo='Diamond', l=6.8, t=.42, V=.001)
        if outcome == 'not_smaller':
            return sizing.Design(True, topo='Diamond', l=6.8, t=.42, V=baseline.V)
        return sizing.Design(True, topo='Diamond', l=6.8, t=.42, V=float('nan'))

    monkeypatch.setattr(select, 'size_fixed_cell', candidate)
    monkeypatch.setattr(optimize, 'warm_start_joint', refine)
    control = RunControl(cpu_threads=1)
    completed = []
    results, best = run_design(
        ['case1'],
        mode='auto',
        arrangement='counter',
        nodes=dict(topo=['Diamond'], l=[5., 6., 7.], t=[.4]),
        refine=True,
        rho_s=2700.,
        k_s=150.,
        prop_model='mean',
        height=.5,
        n_jobs=1,
        control=control,
        completed=completed,
    )
    expected_base = [candidates[5.], candidates[6.], candidates[7.]]
    assert results is completed
    assert refine_seen == dict(
        baseline=candidates[7.], arrangement='counter', rho_s=2700.,
        k_s=150., prop_model='mean', height=.5, control=control,
    )
    if appended:
        assert results[:3] == expected_base and len(results) == 4
        assert best is results[3] and best.V == .0015
    else:
        assert results == expected_base
        assert best is candidates[7.]


def test_run_design_skips_refinement_when_no_feasible_candidate(monkeypatch):
    infeasible = sizing.Design(False, topo='Diamond', l=5., t=.4, reason='cooling-unreachable')
    monkeypatch.setattr(select, 'size_fixed_cell', lambda *a, **kw: infeasible)
    monkeypatch.setattr(optimize, 'warm_start_joint',
                        lambda *a, **kw: pytest.fail('refinement ran without feasible baseline'))
    results, best = run_design(
        ['case1'],
        mode='auto',
        nodes=dict(topo=['Diamond'], l=[5.], t=[.4]),
        refine=True,
        n_jobs=1,
    )
    assert results == [infeasible] and best is None


@pytest.mark.parametrize('stage', ['enumeration', 'refinement'])
def test_run_design_retains_completed_candidates_on_failure(monkeypatch, stage):
    failure = RuntimeError(f'failed during {stage}')
    designs = {
        5.: sizing.Design(True, topo='Diamond', l=5., t=.4, V=.003),
        6.: sizing.Design(True, topo='Diamond', l=6., t=.4, V=.002),
    }

    def candidate(cases, topo, l, t, *args, **kwargs):
        if stage == 'enumeration' and l == 6.:
            raise failure
        return designs[l]

    def refine(*args, **kwargs):
        raise failure

    monkeypatch.setattr(select, 'size_fixed_cell', candidate)
    monkeypatch.setattr(optimize, 'warm_start_joint', refine)
    completed = []
    with pytest.raises(RuntimeError) as caught:
        run_design(
            ['case1'],
            mode='auto',
            nodes=dict(topo=['Diamond'], l=[5., 6.], t=[.4]),
            refine=(stage == 'refinement'),
            n_jobs=1,
            completed=completed,
        )
    assert caught.value is failure
    expected = [designs[5.]] if stage == 'enumeration' else [designs[5.], designs[6.]]
    assert completed == expected


@pytest.mark.parametrize('stage', ['enumeration', 'refinement'])
def test_run_design_retains_completed_candidates_on_cancellation(monkeypatch, stage):
    designs = {
        5.: sizing.Design(True, topo='Diamond', l=5., t=.4, V=.003),
        6.: sizing.Design(True, topo='Diamond', l=6., t=.4, V=.002),
    }
    cancelled = False

    def candidate(cases, topo, l, t, *args, **kwargs):
        nonlocal cancelled
        if stage == 'enumeration' and l == 5.:
            cancelled = True
        return designs[l]

    def refine(*args, **kwargs):
        raise CancelledError('cancelled during refinement')

    monkeypatch.setattr(select, 'size_fixed_cell', candidate)
    monkeypatch.setattr(optimize, 'warm_start_joint', refine)
    completed = []
    with pytest.raises(select.SelectionCancelled) as caught:
        run_design(
            ['case1'],
            mode='auto',
            nodes=dict(topo=['Diamond'], l=[5., 6.], t=[.4]),
            refine=(stage == 'refinement'),
            n_jobs=1,
            control=RunControl(cancel_check=lambda: cancelled),
            completed=completed,
        )
    expected = [designs[5.]] if stage == 'enumeration' else [designs[5.], designs[6.]]
    assert completed == expected
    assert caught.value.results == expected


def test_run_design_validates_mode_cell_completed_height_and_precancel(monkeypatch):
    monkeypatch.setattr(sizing, 'size_fixed_cell',
                        lambda *a, **kw: pytest.fail('sizing reached on invalid input'))
    monkeypatch.setattr(select, 'enumerate_select',
                        lambda *a, **kw: pytest.fail('selection reached on invalid input'))
    with pytest.raises(ValueError, match='mode'):
        run_design(['case1'], mode='unknown')
    with pytest.raises(ValueError, match='cell'):
        run_design(['case1'], mode='fixed', cell=None)
    for bad_height in (0., -0.5, float('nan'), float('inf'), -float('inf'), True, '0.5'):
        with pytest.raises(ValueError, match='height'):
            run_design(['case1'], mode='fixed', cell=('Diamond', 7., .5), height=bad_height)
    existing = sizing.Design(True, topo='Diamond', l=5., t=.4, V=.002)
    retained = [existing]
    with pytest.raises(ValueError, match='empty'):
        run_design(['case1'], mode='auto', completed=retained)
    assert retained == [existing]

    cancelled = RunControl(cancel_check=lambda: True)
    with pytest.raises(CancelledError):
        run_design(['case1'], mode='fixed', cell=('Diamond', 7., .5), control=cancelled)
    with pytest.raises(select.SelectionCancelled) as caught:
        run_design(['case1'], mode='auto', control=cancelled)
    assert caught.value.results == []


def test_workflow_and_cli_defaults_use_mean_cross_square_and_support_overrides(
        monkeypatch, tmp_path, capsys):
    import openpyxl

    seen = []

    def fixed(cases, topo, l, t, arrangement, **kwargs):
        seen.append(dict(arrangement=arrangement, **kwargs))
        return sizing.Design(
            True, topo=topo, l=l, t=t, s=.12, Lx=.08, arrangement=arrangement,
            V=.002, weight=1.0, height=(kwargs['height'] or 0.0),
        )

    monkeypatch.setattr(sizing, 'RHO_S', 2700.)
    monkeypatch.setattr(sizing, 'K_STEEL', 150.)
    monkeypatch.setattr('tm1.applications.design.cases.load_cases', lambda path: ['case1'])
    monkeypatch.setattr(sizing, 'size_fixed_cell', fixed)

    # Shared workflow direct defaults.
    run_design(['case1'], mode='fixed', cell=('Diamond', 7., .5))
    assert seen[-1]['arrangement'] == 'cross'
    assert seen[-1]['prop_model'] == 'mean'
    assert seen[-1]['height'] is None

    # CLI defaults: cross, mean, square face, sizing.RHO_S, sizing.K_STEEL.
    out_default = tmp_path / 'default.xlsx'
    assert cli.main(['--xlsx', str(tmp_path / 'in.xlsx'), '--mode', 'fixed',
                    '--cell', 'Diamond,7,0.5', '--out', str(out_default)]) == 0
    assert seen[-1]['rho_s'] == 2700.
    assert seen[-1]['k_s'] == 150.
    assert seen[-1]['prop_model'] == 'mean'
    assert seen[-1]['arrangement'] == 'cross'
    assert seen[-1]['height'] is None
    assert '120.0×120.0×80.0mm' in capsys.readouterr().out

    # CLI overrides restore earlier const/counter behavior and set rectangular height in mm.
    out_override = tmp_path / 'override.xlsx'
    assert cli.main(['--xlsx', str(tmp_path / 'in.xlsx'), '--mode', 'fixed',
                    '--cell', 'Diamond,7,0.5', '--prop-model', 'const',
                    '--arrangement', 'counter', '--height', '750',
                    '--out', str(out_override)]) == 0
    assert seen[-1]['prop_model'] == 'const'
    assert seen[-1]['arrangement'] == 'counter'
    assert seen[-1]['height'] == pytest.approx(.75)
    assert '120.0×750.0×80.0mm' in capsys.readouterr().out
    wb = openpyxl.load_workbook(out_override, read_only=True, data_only=True)
    try:
        rows = list(wb['构型汇总'].values)
        assert rows[1][rows[0].index('H_mm')] == 750.0
    finally:
        wb.close()


@pytest.mark.parametrize('bad_height', ['0', '-10', 'nan', 'inf', '-inf', 'abc', '1e-322'])
def test_cli_rejects_invalid_height_before_loading_or_writing(
        monkeypatch, tmp_path, capsys, bad_height):
    source = tmp_path / 'in.xlsx'
    output = tmp_path / 'existing.xlsx'
    output.write_bytes(b'previous report')
    monkeypatch.setattr('tm1.applications.design.cases.load_cases',
                        lambda *a, **kw: pytest.fail('input loaded before height check'))
    with pytest.raises(SystemExit) as caught:
        cli.main(['--xlsx', str(source), '--mode', 'fixed', '--cell', 'Diamond,7,0.5',
                 '--height', bad_height, '--out', str(output)])
    assert caught.value.code == 2
    assert '--height' in capsys.readouterr().err
    assert output.read_bytes() == b'previous report'


def test_cli_fixed_without_cell_raises_value_error(monkeypatch, tmp_path):
    output = tmp_path / 'out.xlsx'
    output.write_bytes(b'previous report')
    monkeypatch.setattr('tm1.applications.design.cases.load_cases', lambda path: ['case1'])
    with pytest.raises(ValueError, match='cell is required'):
        cli.main(['--xlsx', str(tmp_path / 'in.xlsx'), '--mode', 'fixed',
                 '--out', str(output)])
    assert output.read_bytes() == b'previous report'


def test_cli_help_documents_unified_defaults_and_height(capsys):
    with pytest.raises(SystemExit) as caught:
        cli.main(['--help'])
    assert caught.value.code == 0
    help_text = capsys.readouterr().out
    assert '--height' in help_text and '[mm]' in help_text
    assert 'cross=交叉流(默认)' in help_text
    assert 'mean=再按入口/出口均温更新物性求解一次(默认)' in help_text


def _route(tmp_path, **values):
    """Return worker-form quick_design.search arguments with a real one-case input file."""
    source = tmp_path / 'cases.csv'
    source.write_text(
        'case,hot_fluid,T_in_h_K,P_in_h_kPa,mdot_h,cold_fluid,T_in_c_K,P_in_c_kPa,mdot_c,Q_kW,dPlim_h,dPlim_c\n'
        '1,air,500,200,0.1,water,300,200,0.1,10,0.1,0.05\n', encoding='utf-8')
    args = dict(cases_file=str(source), mode='auto', arrangement='cross', cell=None,
                nodes=dict(topologies=['Diamond'], L_cell_mm=[5., 6.], t_wall_mm=[.4]), refine=False,
                rho_s_kg_m3=7900., k_s_W_mK=16., prop_model='mean', height_m=None, jobs=1,
                output_dir=str(tmp_path / 'search'))
    args.update(values)
    return args


def _search(args, control=None, cli=False):
    from contextlib import ExitStack
    from tm1.applications.protocol.catalog import Catalog
    from tm1.applications.worker.job_child import RouteContext
    catalog = Catalog()
    catalog.validate('quick_design.search', 'args', args)
    with ExitStack() as stack:
        context = RouteContext(control or RunControl(), None, None, stack, cli=cli)
        outcome = catalog.handler('quick_design.search')(args, context)
    catalog.validate('quick_design.search', 'outputs', outcome['outputs'])
    record = None
    if 'record' in outcome['outputs']:
        from tm1.file_io.text_file import read_json
        record = read_json(outcome['outputs']['record'])
        catalog.validate('quick_design.search', 'record', record)
    return outcome, record, context


def _designs(record):
    from tm1.applications.design.record import design
    return [design(row) for row in record['rows']]


@pytest.mark.parametrize('result', ['completed', 'cancelled', 'failed'])
def test_search_outcome_rows_keep_the_finished_candidates(monkeypatch, tmp_path, result):
    stop = {'cancel': False}

    def candidate(cases, topo, l, t, *args, **kwargs):
        if l == 6. and result == 'failed':
            raise ValueError('second candidate failed')
        if l == 5. and result == 'cancelled':
            stop['cancel'] = True
        return sizing.Design(True, topo=topo, l=l, t=t, V=l / 1000.)

    monkeypatch.setattr(select, 'size_fixed_cell', candidate)
    outcome, record, context = _search(_route(tmp_path), RunControl(cancel_check=lambda: stop['cancel']))
    assert outcome['state'] == result and outcome['summary'] == {}
    assert record['termination_reason'] == result and record['partial'] == (result != 'completed')
    assert record['physical_validation'] == 'not_established' and record['screening'] is True
    assert record['provenance']['code']['package_version']
    assert record['inputs']['cases'][0]['dP_cold_limit_frac'] == .05
    assert [design.l for design in _designs(record)] == ([5., 6.] if result == 'completed' else [5.])
    if result == 'failed':
        assert outcome['error'] == dict(code='internal.error', message='second candidate failed',
                                        details=dict(type='ValueError', notes=[]))
        assert isinstance(context.cause, ValueError)
    else:
        assert outcome['error'] is None


@pytest.mark.parametrize('point', ['fixed-before-row', 'fixed-after-row', 'auto-between-waves'])
def test_cancelled_search_publishes_a_partial_record(monkeypatch, tmp_path, point):
    """The three cancel cases of the record: zero rows, the one fixed row, the rows of the first wave."""
    import joblib
    calls = []

    class Pool:
        def __init__(self, n_jobs, backend):
            self.width = n_jobs

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def __call__(self, tasks):
            return [function(*args, **kwargs) for function, args, kwargs in tasks]

    def candidate(cases, topo, l, t, *args, **kwargs):
        calls.append(l)
        return sizing.Design(False, topo=topo, l=l, t=t, reason='not feasible')

    monkeypatch.setattr(joblib, 'Parallel', Pool)
    monkeypatch.setattr(select, 'size_fixed_cell', candidate)
    monkeypatch.setattr(sizing, 'size_fixed_cell', candidate)
    if point == 'auto-between-waves':
        args = _route(tmp_path, jobs=2, nodes=dict(topologies=['Diamond'], L_cell_mm=[4., 5., 6., 7.],
                                                     t_wall_mm=[.4]))
        cancel_check = lambda: len(calls) >= 2
        expected = [4., 5.]
    else:
        args = _route(tmp_path, mode='fixed', nodes=None,
                      cell=dict(topology='Diamond', L_cell_mm=7., t_wall_mm=.4))
        if point == 'fixed-before-row':
            checks = []
            # The handler checks before and after it reads the cases; run_design checks next.
            cancel_check = lambda: checks.append(1) or len(checks) >= 3
            expected = []
        else:
            cancel_check = lambda: bool(calls)
            expected = [7.]
    outcome, record, _ = _search(args, RunControl(cpu_threads=2, cancel_check=cancel_check))
    assert outcome['state'] == 'cancelled' and outcome['error'] is None
    assert record['termination_reason'] == 'cancelled' and record['partial']
    assert record['provenance']['code']['package_version']
    assert [design.l for design in _designs(record)] == expected == calls


@pytest.mark.parametrize('stop', ['unreadable', 'cancel-before-cases', 'cancel-after-cases'])
def test_search_stop_points_before_the_first_candidate(monkeypatch, tmp_path, stop):
    monkeypatch.setattr(select, 'size_fixed_cell', lambda *a, **kw: pytest.fail('a candidate ran'))
    args = _route(tmp_path)
    checks = []
    control = RunControl(cancel_check=lambda: checks.append(1) or (
        stop == 'cancel-before-cases' or stop == 'cancel-after-cases' and len(checks) >= 2))
    if stop == 'unreadable':
        (tmp_path / 'cases.csv').write_text('not,a,case,table\n', encoding='utf-8')
    outcome, record, _ = _search(args, control)
    directory = tmp_path / 'search'
    if stop == 'cancel-after-cases':
        assert outcome['state'] == 'cancelled' and record['rows'] == []
        assert record['provenance']['status'] == 'not_recorded' and record['partial']
        assert record['inputs']['cases'][0]['case'] == 1
        assert [path.name for path in directory.iterdir()] == ['quick_design.json']
        return
    assert record is None and outcome['outputs'] == {}
    assert directory.is_dir() and list(directory.iterdir()) == []
    if stop == 'unreadable':
        assert outcome['state'] == 'failed'
        assert outcome['error']['details']['type'] == 'ValueError'
        assert outcome['error']['message'].startswith('缺列')
    else:
        assert outcome['state'] == 'cancelled' and outcome['error'] is None


def test_search_creates_its_new_output_directory_only(monkeypatch, tmp_path):
    monkeypatch.setattr(select, 'size_fixed_cell',
                        lambda cases, topo, l, t, *a, **kw: sizing.Design(True, topo=topo, l=l, t=t, V=l))
    args = _route(tmp_path, output_dir=str(tmp_path / 'new' / 'search'))
    first, record, _ = _search(args)
    assert first['state'] == 'completed' and len(record['rows']) == 2
    path = tmp_path / 'new' / 'search' / 'quick_design.json'
    assert first['outputs'] == dict(record=str(path))
    before = path.read_bytes()
    again, record, _ = _search(args)
    assert again['state'] == 'failed' and again['error']['code'] == 'job.output_exists'
    assert record is None and again['outputs'] == {} and path.read_bytes() == before
    assert sorted(p.name for p in path.parent.iterdir()) == ['quick_design.json']

    # Only the CLI gives workbook_file, and the CLI always gives it.
    workbook = tmp_path / 'existing.xlsx'
    workbook.write_bytes(b'previous workbook')
    form = dict(_route(tmp_path), workbook_file=str(workbook))
    del form['output_dir']
    for values, from_cli in ((form, False), (_route(tmp_path, output_dir=str(tmp_path / "cli-dir")), True)):
        wrong, record, context = _search(values, cli=from_cli)
        assert wrong['state'] == 'failed' and wrong['error']['code'] == 'input.invalid'
        assert isinstance(context.cause, ValueError) and record is None and wrong['outputs'] == {}
    assert workbook.read_bytes() == b'previous workbook' and not (tmp_path / 'cli-dir').exists()


def test_empty_list_search_gives_zero_rows_and_no_pool(monkeypatch, tmp_path):
    import joblib
    monkeypatch.setattr(joblib, 'Parallel', lambda *a, **kw: pytest.fail('a pool started without candidates'))
    args = _route(tmp_path, jobs=-1, nodes=dict(topologies=['Diamond', 'Gyroid'], L_cell_mm=[], t_wall_mm=[.4]))
    outcome, record, _ = _search(args)
    assert outcome['state'] == 'completed' and record['rows'] == [] and not record['partial']
