"""Schedule the CLI and job writers at their actual checks, with no numerical solve."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from tm1.applications.cli import stages
from tm1.applications.execution import recovery
from tm1.applications.worker.job_child import RouteContext
from tm1.file_io.result_io import load_result
from tm1.file_io.text_file import write_json
from tm1.run_control.module_ports import RunControl
from tests.python.execution_tm1 import test_workflow_recovery
from tests.python.io_tm1.io_support import sample_case
from tests.python.postprocess_tm1.test_physical_balance import sample_result
from tests.python.test_module_result_mapping import _synthetic_results
from .test_jobs import run_args


saved_stages = test_workflow_recovery.stages


@pytest.fixture
def writers(tmp_path, monkeypatch):
    directory = tmp_path / 'out'
    args = run_args(directory)
    source = tmp_path / 'config.json'
    write_json(source, args['config'])
    library = tmp_path / 'solver-image'
    library.touch()
    publications = []
    field = sample_result(2)
    _, metrics = _synthetic_results(2)
    metrics = replace(metrics, source_result_id=field.result_id)
    case = replace(sample_case(), config_snapshot=args['config'])
    def compute(cfg, *, case_id, **kwargs):
        publications.append(case_id)
        return replace(case, case_id=case_id), replace(field, case_id=case_id), metrics
    monkeypatch.setattr('tm1.compute.compute', compute)
    def saved(cfg, directory, interval, case_id, *rest):
        publications.append(case_id)
        write_json(directory / 'run.json', dict(case_id=case_id))
        return case, field, metrics
    monkeypatch.setattr(recovery, '_execute_locked', saved)
    monkeypatch.setattr(recovery, 'read_run_checkpoint', lambda _:
                        (SimpleNamespace(native_state={}), case, dict(checkpoint_interval_s=30, gui_provenance=None)))
    def cli(name, stage='plain'):
        command = ['resume' if stage == 'resume' else 'run',
                   str(tmp_path / 'checkpoint.h5' if stage == 'resume' else source), str(directory),
                   '--native-library', str(library)]
        if stage != 'resume':
            command.extend(('--case-id', name))
        if stage in ('checkpoint', 'resume'):
            command.extend(('--checkpoint-interval', '30'))
        return stages.main(command)
    with ExitStack() as stack:
        ctx = RouteContext(RunControl(native_library=str(library)), None, None, stack)
        def worker(interval=False):
            return recovery.full(dict(args, case_id='A', **({'checkpoint_interval_s': 30} if interval else {})), ctx)
        yield SimpleNamespace(directory=directory, worker=worker, cli=cli, holders=stack, publications=publications)


@pytest.mark.parametrize('schedule', [1, 2, 4])
def test_worker_publishes_cli_checks_before_and_after_the_lock(writers, monkeypatch, schedule, capsys):
    w = writers
    def start_worker():
        result = w.worker(interval=schedule == 4)
        assert result['state'] == 'completed', result
        if schedule == 4:
            w.holders.close()
    if schedule == 1:
        start_worker()
    else:
        check = stages._check_input_outputs
        def checked(parser, args):
            check(parser, args)
            start_worker()
        monkeypatch.setattr(stages, '_check_input_outputs', checked)
    with pytest.raises(SystemExit) as refused:
        w.cli('B')
    assert refused.value.code == 2 and w.publications == ['A']
    text = capsys.readouterr().err
    assert ('belongs to a saved run' if schedule == 4 else 'output directory is in use') in text


@pytest.mark.parametrize('writer', ['worker', 'checkpoint', 'resume'])
def test_cli_publishes_before_new_directory_writer_acquires_lock(writers, monkeypatch, writer):
    w = writers
    files = ('case.yaml', 'case.h5', 'results.h5', 'metrics.json')
    committed = {}
    lock = RouteContext.lock_output
    def let_cli_publish(ctx, directory, *, new):
        if new:
            assert Path(directory).is_dir()
            assert w.cli('B') in (0, 2)
            committed.update({name: (w.directory / name).read_bytes() for name in files})
        return lock(ctx, directory, new=new)
    monkeypatch.setattr(RouteContext, 'lock_output', let_cli_publish)
    if writer == 'worker':
        outcome = w.worker()
        assert outcome['state'] == 'failed' and outcome['error']['code'] == 'job.output_exists'
        assert outcome['outputs'] == {}
    else:
        with pytest.raises(SystemExit) as refused:
            w.cli('A', writer)
        assert refused.value.code == 2
    assert w.publications == ['B'] and {name: (w.directory / name).read_bytes() for name in files} == committed


def test_cli_holds_lock_when_worker_attempts_first_write(writers, monkeypatch):
    from tm1 import compute as compute_module
    w = writers
    entered, release = Event(), Event()
    compute = compute_module.compute
    def hold(*args, **kwargs):
        assert kwargs['case_id'] == 'B'
        entered.set()
        assert release.wait(10)
        return compute(*args, **kwargs)
    monkeypatch.setattr(compute_module, 'compute', hold)
    lock = RouteContext.lock_output
    with ThreadPoolExecutor(1) as pool:
        completed = []
        def let_cli_lock(ctx, directory, *, new):
            if new:
                completed.append(pool.submit(w.cli, 'B'))
                assert entered.wait(10)
            return lock(ctx, directory, new=new)
        monkeypatch.setattr(RouteContext, 'lock_output', let_cli_lock)
        try:
            outcome = w.worker()
            assert outcome['error']['code'] == 'job.output_exists' and outcome['outputs'] == {}
        finally:
            release.set()
        assert completed[0].result(timeout=10) in (0, 2)
    assert w.publications == ['B']


@pytest.mark.parametrize('outcome', ['missing_metric', 'postprocess_error'])
def test_saved_run_outcome_reaches_worker_and_cli(saved_stages, tmp_path, monkeypatch, capsys, outcome):
    config, case, field, metrics, control, _ = saved_stages
    error = ValueError('postprocess failed')
    def evaluate(result):
        assert result is field
        if outcome == 'postprocess_error':
            raise error
        missing = replace(metrics.metrics['Q'], value=None, status='insufficient_data', reason='no heat duty')
        return replace(metrics, metrics=dict(metrics.metrics, Q=missing))
    monkeypatch.setattr('tm1.postprocess.api.evaluate', evaluate)
    directory = tmp_path / 'worker'
    args = dict(config=config.to_dict(), output_dir=str(directory), case_id=case.case_id, checkpoint_interval_s=30)
    with ExitStack() as locks:
        handled = recovery.full(args, RouteContext(control, None, None, locks))
    source = tmp_path / 'config.json'
    config.to_json(source)
    command = ['run', str(source), str(tmp_path / 'cli'), '--case-id', case.case_id,
               '--checkpoint-interval', '30', '--native-library', control.native_library]
    if outcome == 'postprocess_error':
        assert handled['state'] == 'failed' and handled['error']['message'] == str(error)
        assert handled['outputs'] == {'run': str(directory / 'run.json'),
                                      'failed_result': str(directory / 'failed-result.h5')}
        assert (directory / 'run.json').is_file()
        assert load_result(handled['outputs']['failed_result']).result_id == field.result_id
        with pytest.raises(ValueError) as caught:
            stages.main(command)
        assert caught.value is error
    else:
        assert handled['state'] == 'completed' and handled['summary']['converged'], handled
        assert handled['summary']['missing_metrics'] == ['Q']
        assert stages.main(command) == 2
        assert 'design = ' in capsys.readouterr().out
