from contextlib import contextmanager
import os
import signal
import subprocess
import sys
from time import monotonic, sleep
import pytest

from tm1.applications.protocol.catalog import Catalog
from tm1.applications.worker.job_store import TERMINAL
from tm1.file_io.text_file import read_json, write_json
from tm1.run_control.module_ports import RunControl, resolve_control
from tests.python.support.gui_worker_support import win as win
from .client import Client, worker
from .job_probe import wait_file
from .test_jobs import run_args

_GATES = ('release-child', 'confirm-exit', 'continue-progress', 'release-pool', 'spawn-returned')

@contextmanager
def probe(store, mode, *extra):
    command = [sys.executable, '-m', 'tests.python.worker.job_probe', 'serve', mode, str(store), *map(str, extra)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        try:
            yield Client(process, Catalog())
        finally:
            for directory in store.glob('*/job.json'):
                for gate in _GATES:
                    (directory.parent / gate).touch()
            process.stdin.close()
            process.wait(timeout=60)

def submit_params(tmp_path, *, interval=True):
    args = run_args(tmp_path / 'output')
    if interval:
        args['checkpoint_interval_s'] = 30
    return dict(route='run.full', idempotency_key='run-one', cpu_limit=2, args=args)

@contextmanager
def _probed(tmp_path, mode, *extra):
    store = tmp_path / 'jobs'
    with probe(store, mode, *extra) as client:
        job = client.call('job.submit', submit_params(tmp_path))
        yield store, client, job, store / job['job_id']

def _events(client, job_id, until_seq):
    return client.call('job.events', dict(job_id=job_id, after_seq=0, until_seq=until_seq, limit=100))['events']

def _event_states(client, job_id, until_seq):
    return [e['data'].get('state', e['data'].get('action')) for e in _events(client, job_id, until_seq)]

def _status(client, job_id): return client.call('job.status', dict(job_id=job_id))
def _cancel(client, job_id): return client.call('job.cancel', dict(job_id=job_id))

def _wait_exited(pids, timeout, msg_fn):
    deadline = monotonic() + timeout
    while any(_running(pid) for pid in pids):
        assert monotonic() < deadline, msg_fn()
        sleep(.05)

def _assert_not_started(client, job_id, directory, expected_states):
    result = client.wait_state(job_id, TERMINAL)
    assert (result['state'], result['error']['code']) == ('interrupted', 'worker.child_not_started')
    assert result['started_utc'] is None and not (directory / 'route-ran.json').exists()
    assert _event_states(client, job_id, result['last_seq']) == expected_states
    return result

@pytest.mark.parametrize('cut', ['cut-record', 'cut-submitted', 'cut-spawned'])
def test_worker_dies_during_submit_before_the_reply(tmp_path, cut):
    store, params = tmp_path / 'jobs', submit_params(tmp_path)
    with probe(store, cut) as original:
        original.send('job.submit', params)
        assert original.process.wait(timeout=60) == 71
    job_file, = store.glob('*/job.json')
    with worker(store) as replacement:
        again = replacement.call('job.submit', params)
        assert again['job_id'] == job_file.parent.name
        state = replacement.wait_state(again['job_id'], TERMINAL)
        assert (state['state'], state['error']['code']) == ('interrupted', 'worker.child_not_started')
        assert sum(e['data'].get('state') in TERMINAL for e in _events(replacement, again['job_id'], state['last_seq'])) == 1
    assert not (job_file.parent / 'route-ran.json').exists()

def test_worker_exit_right_after_the_child_start_leaves_no_child(tmp_path):
    store = tmp_path / 'jobs'
    with probe(store, 'cut-created') as original:
        original.send('job.submit', submit_params(tmp_path))
        assert original.process.wait(timeout=60) == 71
    pid = int((store / 'created-pid').read_text())
    _wait_exited([pid], 30, lambda: f'the child {pid} of the ended worker still runs')

def test_child_starts_when_born_before_parent_finishes_spawn(tmp_path):
    with _probed(tmp_path, 'spawn-after-child-born') as (_, client, job, directory):
        state = client.wait_state(job['job_id'], {'running', *TERMINAL})
        assert state['state'] == 'running', (state, (directory / 'child.log').read_text(encoding='utf-8', errors='replace'))
        wait_file(directory / 'route-ran.json')
        _cancel(client, job['job_id'])
        assert client.wait_state(job['job_id'], TERMINAL)['state'] == 'cancelled'

def test_handle_inheritance_reset_error_fails_start_reclaims_child_and_keeps_idempotent_state(tmp_path):
    store, params = tmp_path / 'jobs', submit_params(tmp_path)
    with probe(store, 'clear-inheritable-error') as client:
        first = client.call('job.submit', params)
        assert (first['state'], first['error']['code'], first['child_pid'], first['last_seq']) == ('failed', 'worker.child_start_failed', None, 2)
        assert client.call('job.submit', params) == first
        wait_file(store / 'job-closed')
        assert not _running(int((store / 'created-pid').read_text())) and client.call('job.submit', params) == first
        assert _event_states(client, first['job_id'], first['last_seq']) == ['submitted', 'failed']
        assert not (store / first['job_id'] / 'route-ran.json').exists()

if sys.platform != 'win32':
    del test_handle_inheritance_reset_error_fails_start_reclaims_child_and_keeps_idempotent_state

@pytest.mark.parametrize('point', ['before-lock', 'after-lock'])
def test_original_worker_stops_revoked_child_and_confirms_its_exit(tmp_path, point):
    with _probed(tmp_path, point) as (store, client, job, directory):
        wait_file(directory / 'stall')
        (store / 'revoke').touch()
        result = client.wait_state(job['job_id'], TERMINAL)
        assert result['error']['code'] == 'worker.child_start_timeout' and result['reclaim'] is None
        wait_file(directory / 'wait-returned')
        assert _status(client, job['job_id'])['reclaim'] is None
        (directory / 'confirm-exit').touch()
        wait_file(store / 'exit-seen')
        reclaim = _status(client, job['job_id'])['reclaim']
        assert reclaim['state'] == 'confirmed' and reclaim['exit_code'] != 0 and not (directory / 'route-ran.json').exists()
        client.process.kill()
        client.process.wait(timeout=60)
    with worker(store) as replacement:
        assert _status(replacement, job['job_id'])['reclaim'] == reclaim

@pytest.mark.parametrize('deadline', [False, True])
def test_child_ready_after_the_observed_exit_starts_nothing(tmp_path, deadline):
    with _probed(tmp_path, 'ready-exit') as (store, client, job, directory):
        wait_file(store / 'ready-held')
        wait_file(store / 'exit-seen')
        if deadline:
            (store / 'revoke').touch()
            sleep(.5)
        (store / 'release-ready').touch()
        result = _assert_not_started(client, job['job_id'], directory, ['submitted', 'spawned', 'interrupted'])
        assert result['reclaim'] is None and not (directory / 'reclaim.json').exists()

@pytest.mark.parametrize('notice', ['ready', 'exit'])
def test_notice_queued_before_the_start_deadline_decides_the_start(tmp_path, notice):
    with _probed(tmp_path, 'late-' + notice) as (_, client, job, directory):
        if notice == 'ready':
            assert client.wait_state(job['job_id'], {'running', *TERMINAL})['state'] == 'running'
            wait_file(directory / 'route-ran.json')
            _cancel(client, job['job_id'])
            expected = ['submitted', 'spawned', 'running', 'cancel_requested', 'cancelled']
        else:
            expected = ['submitted', 'spawned', 'interrupted']
        result = client.wait_state(job['job_id'], TERMINAL)
        assert _event_states(client, job['job_id'], result['last_seq']) == expected and result['reclaim'] is None
        if notice == 'exit':
            assert result['error']['code'] == 'worker.child_not_started'

def test_first_exit_at_the_start_deadline_after_the_last_check_revokes_the_start(tmp_path):
    with _probed(tmp_path, 'deadline-exit') as (store, client, job, _):
        wait_file(store / 'exit-seen')
        result = client.wait_state(job['job_id'], TERMINAL)
        assert (result['state'], result['error']['code']) == ('failed', 'worker.child_start_timeout')
        assert result['reclaim'] == dict(state='confirmed', exit_code=9)
        assert _event_states(client, job['job_id'], result['last_seq']) == ['submitted', 'spawned', 'start_revoked', 'failed']

def test_child_ready_after_a_failed_cancel_write_starts_nothing(tmp_path):
    with _probed(tmp_path, 'ready-cancel') as (store, client, job, directory):
        wait_file(store / 'ready-held')
        wait_file(directory / 'wait-returned')
        assert _cancel(client, job['job_id'])['cancel_requested']
        (store / 'release-ready').touch()
        wait_file(store / 'ready-queued')
        (directory / 'confirm-exit').touch()
        _assert_not_started(client, job['job_id'], directory, ['submitted', 'spawned', 'cancel_requested', 'interrupted'])

@pytest.mark.parametrize('cut', ['crash-revoke-control', 'crash-revoke-terminal'])
def test_replacement_leaves_revoked_child_for_manual_reclaim(tmp_path, cut):
    with _probed(tmp_path, cut) as (store, original, job, directory):
        wait_file(directory / 'stall')
        (store / 'revoke').touch()
        assert original.process.wait(timeout=60) == 71
        with worker(store) as replacement:
            result = _status(replacement, job['job_id'])
            assert result['error']['code'] == 'worker.child_start_timeout'
            assert result['reclaim']['state'] == 'not_confirmed' and result['reclaim']['child_pid'] == job['child_pid']
            assert sum(e['data'].get('state') in TERMINAL for e in _events(replacement, job['job_id'], result['last_seq'])) == 1
            assert not (directory / 'probe-exit').exists()
            (directory / 'release-child').touch()
            wait_file(directory / 'probe-exit')
        assert not (directory / 'route-ran.json').exists()

@pytest.mark.parametrize('tables', [False, True])
def test_child_uses_resolved_host_and_job_cpu_without_inline_arguments(tmp_path, tables):
    library, folder = tmp_path / 'library', (tmp_path / 'tables' if tables else None)
    extra = ['--native-library', library, *(['--native-table-directory', folder] if folder else [])]
    expected = resolve_control(RunControl(native_library=str(library), native_table_directory=str(folder) if folder else None))
    with _probed(tmp_path, 'control', *extra) as (_, client, job, directory):
        wait_file(directory / 'route-ran.json')
        seen = read_json(directory / 'route-ran.json')
        assert (seen['library'], seen['tables'], seen['cpu']) == (expected.native_library, expected.native_table_directory, 2)
        _cancel(client, job['job_id'])
        terminal = client.wait_state(job['job_id'], TERMINAL)
        log = _events(client, job['job_id'], terminal['last_seq'])
        assert terminal['state'] == 'cancelled' and [e['type'] for e in log][-2:] == ['warning', 'state'] and log[-1]['data']['state'] == 'cancelled'
        assert [e['type'] for e in client.events if e['job_id'] == job['job_id']].count('warning') == 1

@pytest.mark.parametrize('stop', ['worker', 'gui'])
def test_parent_loss_during_progress_pauses_without_a_pipe_failure(tmp_path, stop):
    with _probed(tmp_path, 'progress') as (store, original, job, directory):
        wait_file(directory / 'progress-sent')
        if stop == 'worker':
            original.process.kill()
            original.process.wait(timeout=60)
        else:
            original.process.stdin.close()
        (directory / 'continue-progress').touch()
        wait_file(directory / 'probe-exit')
        if stop == 'gui':
            assert original.process.wait(timeout=60) == 0
        assert read_json(directory / 'terminal.json')['state'] == 'paused'
        assert 'BrokenPipeError' not in (directory / 'child.log').read_text(encoding='utf-8')
    with worker(store) as replacement:
        assert replacement.wait_state(job['job_id'], TERMINAL)['state'] == 'paused'

def test_file_submit_is_cancelled_at_first_route_boundary(tmp_path):
    store, params = tmp_path / 'jobs', submit_params(tmp_path)
    (store / 'inputs').mkdir(parents=True)
    params['args_file'] = 'inputs/run-one.json'
    write_json(store / params['args_file'], params.pop('args'))
    with probe(store, 'first-boundary') as client:
        job = client.call('job.submit', params)
        directory = store / job['job_id']
        wait_file(directory / 'stall')
        client.call('job.pause', dict(job_id=job['job_id']))
        requested = _cancel(client, job['job_id'])
        assert requested['pause_requested'] and requested['cancel_requested']
        (directory / 'release-child').touch()
        assert client.wait_state(job['job_id'], TERMINAL)['state'] == 'cancelled'
        start = read_json(directory / 'start-frame.json')
        assert set(start) == {'host', 'pause_requested', 'cancel_requested'} and start['cancel_requested'] and start['pause_requested']
        assert not (tmp_path / 'output').exists()

def test_killed_worker_and_child_recover_through_the_lock(tmp_path):
    with _probed(tmp_path, 'progress') as (store, original, job, directory):
        wait_file(directory / 'progress-sent')
        original.process.kill()
        original.process.wait(timeout=60)
        os.kill(job['child_pid'], signal.SIGTERM)
    with worker(store) as replacement:
        state = replacement.wait_state(job['job_id'], TERMINAL)
        assert state['state'] == 'failed' and state['error']['code'] == 'worker.child_crashed'

def test_real_window_remains_open_after_its_job_child_crashes(win, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from shiboken6 import isValid
    from tests.python.support.gui_worker_support import _configure, _wait_for
    _configure(win, monkeypatch, '2d')
    errors, children, running = [], [], []
    monkeypatch.setattr(QMessageBox, 'critical', lambda *args: errors.append(args[-1]))
    win.worker_link.job_snapshot.connect(lambda _, v: children.append(v['child_pid']) if v['child_pid'] else None)
    win.worker_link.job_event.connect(lambda _, e: running.append(True) if e['type'] == 'state' and e['data']['state'] == 'running' else None)
    win.show()
    win.single_run.submit()
    _wait_for(lambda: children and running, timeout=60)
    os.kill(children[0], signal.SIGTERM)
    _wait_for(win.single_run.is_idle, timeout=60)
    assert isValid(win) and win.isVisible() and win.worker_link.ready and win.btn_compute.isEnabled()
    assert errors and 'terminal record' in errors[0] and win._run_status_card.state == 'error' and not win.cache.has_any_results()

def _running(pid):
    if os.name != 'nt':
        try: os.kill(pid, 0); return True
        except ProcessLookupError: return False
    import ctypes
    from ctypes import wintypes
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.OpenProcess.argtypes, api.OpenProcess.restype = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD), wintypes.HANDLE
    api.WaitForSingleObject.argtypes, api.WaitForSingleObject.restype = (wintypes.HANDLE, wintypes.DWORD), wintypes.DWORD
    api.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = api.OpenProcess(0x00100000, False, pid)
    if not handle:
        return False
    try:
        return api.WaitForSingleObject(handle, 0) != 0
    finally:
        api.CloseHandle(handle)

def test_worker_rejects_the_cli_workbook_form_before_it_registers_a_job(tmp_path):
    from tests.python.design.test_workflow import _route
    store, workbook = tmp_path / 'jobs', tmp_path / 'existing.xlsx'
    workbook.write_bytes(b'previous workbook')
    args = {**{k: v for k, v in _route(tmp_path).items() if k != 'output_dir'}, 'workbook_file': str(workbook)}
    params = dict(route='quick_design.search', idempotency_key='workbook', cpu_limit=1)
    with worker(store) as client:
        (store / 'inputs').mkdir(parents=True)
        write_json(store / 'inputs' / 'workbook.json', args)
        for carrier in (dict(args=args), dict(args_file='inputs/workbook.json')):
            error = client.response(client.send('job.submit', dict(params, **carrier)))['error']['data']
            assert error['code'] == 'protocol.invalid_arguments' and error['details']['path'] == 'params.args.output_dir'
    assert not list(store.glob('*/job.json')) and workbook.read_bytes() == b'previous workbook'

def test_killed_quick_design_child_leaves_no_pool_process_and_other_jobs_answer(tmp_path, capsys):
    from tests.python.design.test_workflow import _route
    store, stage, seen, started = tmp_path / 'jobs', 'submit', {}, monotonic()
    def candidates(job, count):
        deadline = monotonic() + 20
        while len(found := sorted((store / job['job_id']).glob('candidate-*'))) < count:
            assert monotonic() < deadline, found
            sleep(.05)
        return {int(p.name.split('-')[1]) for p in found}
    interpreter = lambda job: int(next((store / job['job_id']).glob('interpreter-*')).name.split('-')[1])
    pool_args = _route(tmp_path, jobs=2, output_dir=str(tmp_path / 'pool'), nodes=dict(topologies=['Diamond'], L_cell_mm=[4., 5., 6., 7.], t_wall_mm=[.4]))
    other_args = dict(pool_args, jobs=1, output_dir=str(tmp_path / 'other'))
    def note(text):
        with capsys.disabled(): print(f'\n[pool-kill {monotonic() - started:6.2f} s] {text}', flush=True)
    def evidence():
        facts = dict(stage=stage, **seen, running={pid: _running(pid) for pid in (*seen.get('workers', ()), *seen.get('interpreters', ()), *seen.get('launchers', ()))})
        facts.update({p.parent.name: p.read_text(encoding='utf-8').splitlines() for p in store.glob('*/events.jsonl')})
        facts.update({p.parent.name + '/child.log': p.read_text(encoding='utf-8', errors='replace')[-2000:] for p in store.glob('*/child.log')})
        return facts
    with probe(store, 'qd-pool') as client:
        try:
            pool = client.call('job.submit', dict(route='quick_design.search', idempotency_key='pool', cpu_limit=2, args=pool_args))
            other = client.call('job.submit', dict(route='quick_design.search', idempotency_key='other', cpu_limit=1, args=other_args))
            stage = 'pool and serial candidates'; note(stage)
            workers, serial = candidates(pool, 2), candidates(other, 1)
            seen.update(launchers=(pool['child_pid'], other['child_pid']), workers=sorted(workers), interpreters=(interpreter(pool), interpreter(other)))
            assert len(workers) == 2 and interpreter(pool) not in workers and serial == {interpreter(other)}
            stage = 'kill of the pool interpreter'; note(stage)
            os.kill(interpreter(pool), signal.SIGKILL if os.name != 'nt' else signal.SIGTERM)
            state = client.wait_state(pool['job_id'], TERMINAL, timeout=20)
            assert state['state'] == 'failed' and state['error']['code'] == 'worker.child_crashed'
            stage = 'exit of the pool processes'; note(stage)
            _wait_exited(workers, 20, lambda: [pid for pid in workers if _running(pid)])
            stage = 'query and cancel of the other job'; note(stage)
            assert _status(client, other['job_id'])['state'] == 'running'
            _cancel(client, other['job_id'])
            state = client.wait_state(other['job_id'], TERMINAL, timeout=20)
            assert state['state'] == 'cancelled' and read_json(state['outputs']['record'])['rows'] == [] and not (tmp_path / 'pool' / 'quick_design.json').exists()
            note('passed')
        except Exception as error:
            facts = evidence(); note(f'failed: {error!r}: {facts!r}')
            raise AssertionError(facts) from error
