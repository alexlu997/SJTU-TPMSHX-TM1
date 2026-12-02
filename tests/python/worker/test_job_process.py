"""Verify ownership, recovery and cancellation with real OS processes and private pipes."""
from contextlib import contextmanager
import subprocess
import sys

import pytest

from tm1.applications.protocol.catalog import Catalog
from tm1.applications.worker.job_store import TERMINAL
from tm1.file_io.text_file import read_json
from tm1.run_control.module_ports import RunControl, resolve_control
from tests.python.gui_worker_support import win as win
from .client import Client, worker
from .job_probe import wait_file
from .test_jobs import run_args


@contextmanager
def probe(store, mode, *extra):
    command = [sys.executable, '-m', 'tests.python.worker.job_probe', 'serve', mode, str(store), *map(str, extra)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        try:
            yield Client(process, Catalog())
        finally:
            for directory in store.glob('*/job.json'):
                for gate in ('release-child', 'confirm-exit', 'continue-progress', 'release-pool', 'spawn-returned'):
                    (directory.parent / gate).touch()
            process.stdin.close()
            process.wait(timeout=60)


def submit_params(tmp_path, *, interval=True):
    args = run_args(tmp_path / 'output')
    if interval:
        args['checkpoint_interval_s'] = 30
    return dict(route='run.full', idempotency_key='run-one', cpu_limit=2, args=args)


@pytest.mark.parametrize('cut', ['cut-record', 'cut-submitted', 'cut-spawned'])
def test_worker_dies_during_submit_before_the_reply(tmp_path, cut):
    store = tmp_path / 'jobs'
    params = submit_params(tmp_path)
    with probe(store, cut) as original:
        # The native query handler is independent of job-control processing.
        original.send('job.submit', params)
        assert original.process.wait(timeout=60) == 71
    job_file, = store.glob('*/job.json')
    with worker(store) as replacement:
        again = replacement.call('job.submit', params)
        assert again['job_id'] == job_file.parent.name
        state = replacement.wait_state(again['job_id'], TERMINAL)
        assert state['state'] == 'interrupted'
        assert state['error']['code'] == 'worker.child_not_started'
        log = replacement.call('job.events', dict(job_id=again['job_id'], after_seq=0, until_seq=state['last_seq'], limit=100))
        assert sum(e['data'].get('state') in TERMINAL for e in log['events']) == 1
    assert not (job_file.parent / 'route-ran.json').exists()


def test_worker_exit_right_after_the_child_start_leaves_no_child(tmp_path):
    """A worker that ends before it records its new child leaves a running child that stops."""
    from time import monotonic, sleep
    store = tmp_path / 'jobs'
    with probe(store, 'cut-created') as original:
        original.send('job.submit', submit_params(tmp_path))
        assert original.process.wait(timeout=60) == 71
    pid = int((store / 'created-pid').read_text())
    deadline = monotonic() + 30
    while _running(pid):
        assert monotonic() < deadline, f'the child {pid} of the ended worker still runs'
        sleep(.05)


def test_child_starts_when_born_before_parent_finishes_spawn(tmp_path):
    """A child interpreter created before spawn finishes still joins its Job Object and runs."""
    store = tmp_path / 'jobs'
    with probe(store, 'spawn-after-child-born') as client:
        job = client.call('job.submit', submit_params(tmp_path))
        directory = store / job['job_id']
        state = client.wait_state(job['job_id'], {'running', *TERMINAL})
        assert state['state'] == 'running', (state, (directory / 'child.log').read_text(encoding='utf-8', errors='replace'))
        wait_file(directory / 'route-ran.json')
        client.call('job.cancel', dict(job_id=job['job_id']))
        assert client.wait_state(job['job_id'], TERMINAL)['state'] == 'cancelled'


def test_handle_inheritance_reset_error_fails_start_reclaims_child_and_keeps_idempotent_state(tmp_path):
    """An OSError when clearing Job Object handle inheritance records one start failure and reclaims the child."""
    store = tmp_path / 'jobs'
    params = submit_params(tmp_path)
    with probe(store, 'clear-inheritable-error') as client:
        first = client.call('job.submit', params)
        assert first['state'] == 'failed' and first['error']['code'] == 'worker.child_start_failed'
        assert first['child_pid'] is None and first['last_seq'] == 2
        assert client.call('job.submit', params) == first
        wait_file(store / 'job-closed')
        pid = int((store / 'created-pid').read_text())
        assert not _running(pid)
        assert client.call('job.submit', params) == first
        page = client.call('job.events', dict(job_id=first['job_id'], after_seq=0, until_seq=first['last_seq'],
                                              limit=100))
        assert [event['data'].get('state', event['data'].get('action')) for event in page['events']] == [
            'submitted', 'failed']
        assert not (store / first['job_id'] / 'route-ran.json').exists()


if sys.platform != 'win32':
    del test_handle_inheritance_reset_error_fails_start_reclaims_child_and_keeps_idempotent_state


@pytest.mark.parametrize('point', ['before-lock', 'after-lock'])
def test_original_worker_stops_revoked_child_and_confirms_its_exit(tmp_path, point):
    store = tmp_path / 'jobs'
    with probe(store, point) as client:
        job = client.call('job.submit', submit_params(tmp_path))
        directory = store / job['job_id']
        wait_file(directory / 'stall')
        (store / 'revoke').touch()
        result = client.wait_state(job['job_id'], TERMINAL)
        assert result['error']['code'] == 'worker.child_start_timeout' and result['reclaim'] is None
        wait_file(directory / 'wait-returned')
        assert client.call('job.status', dict(job_id=job['job_id']))['reclaim'] is None
        (directory / 'confirm-exit').touch()
        # The worker confirms the exit when it handles it, while its reader has not drained the pipe yet.
        wait_file(store / 'exit-seen')
        reclaim = client.call('job.status', dict(job_id=job['job_id']))['reclaim']
        assert reclaim['state'] == 'confirmed' and reclaim['exit_code'] != 0
        assert not (directory / 'route-ran.json').exists()
        client.process.kill()
        client.process.wait(timeout=60)
    with worker(store) as replacement:
        assert replacement.call('job.status', dict(job_id=job['job_id']))['reclaim'] == reclaim


@pytest.mark.parametrize('deadline', [False, True])
def test_child_ready_after_the_observed_exit_starts_nothing(tmp_path, deadline):
    """A child.ready that the worker reads after the child exit, also after a start deadline, is no start."""
    from time import sleep
    store = tmp_path / 'jobs'
    with probe(store, 'ready-exit') as client:
        job = client.call('job.submit', submit_params(tmp_path))
        directory = store / job['job_id']
        wait_file(store / 'ready-held')
        wait_file(store / 'exit-seen')
        if deadline:
            (store / 'revoke').touch()  # The probe tick sets each remaining start deadline to now.
            sleep(.5)
        (store / 'release-ready').touch()
        result = client.wait_state(job['job_id'], TERMINAL)
        assert (result['state'], result['error']['code']) == ('interrupted', 'worker.child_not_started')
        assert result['started_utc'] is None and result['reclaim'] is None
        page = client.call('job.events', dict(job_id=job['job_id'], after_seq=0, until_seq=result['last_seq'],
                                              limit=100))
        assert [event['data'].get('state', event['data'].get('action')) for event in page['events']] == [
            'submitted', 'spawned', 'interrupted']
        assert not (directory / 'reclaim.json').exists() and not (directory / 'route-ran.json').exists()


@pytest.mark.parametrize('notice', ['ready', 'exit'])
def test_notice_queued_before_the_start_deadline_decides_the_start(tmp_path, notice):
    """The main thread takes the notice after the deadline. The queue arrival time before it decides."""
    store = tmp_path / 'jobs'
    with probe(store, 'late-' + notice) as client:
        job = client.call('job.submit', submit_params(tmp_path))
        directory = store / job['job_id']
        if notice == 'ready':
            assert client.wait_state(job['job_id'], {'running', *TERMINAL})['state'] == 'running'
            wait_file(directory / 'route-ran.json')
            client.call('job.cancel', dict(job_id=job['job_id']))
            expected = ['submitted', 'spawned', 'running', 'cancel_requested', 'cancelled']
        else:
            expected = ['submitted', 'spawned', 'interrupted']
        result = client.wait_state(job['job_id'], TERMINAL)
        page = client.call('job.events', dict(job_id=job['job_id'], after_seq=0, until_seq=result['last_seq'],
                                              limit=100))
        assert [event['data'].get('state', event['data'].get('action')) for event in page['events']] == expected
        assert result['reclaim'] is None
        if notice == 'exit':
            assert result['error']['code'] == 'worker.child_not_started'


def test_first_exit_at_the_start_deadline_after_the_last_check_revokes_the_start(tmp_path):
    """The worker checks the deadline before it handles an exit that arrived at the deadline."""
    store = tmp_path / 'jobs'
    with probe(store, 'deadline-exit') as client:
        job = client.call('job.submit', submit_params(tmp_path))
        wait_file(store / 'exit-seen')  # No request comes before the exit in the queue.
        result = client.wait_state(job['job_id'], TERMINAL)
        assert (result['state'], result['error']['code']) == ('failed', 'worker.child_start_timeout')
        assert result['reclaim'] == dict(state='confirmed', exit_code=9)
        page = client.call('job.events', dict(job_id=job['job_id'], after_seq=0, until_seq=result['last_seq'],
                                              limit=100))
        assert [event['data'].get('state', event['data'].get('action')) for event in page['events']] == [
            'submitted', 'spawned', 'start_revoked', 'failed']


def test_child_ready_after_a_failed_cancel_write_starts_nothing(tmp_path):
    """A failed job.cancel write closes the private input. A child.ready that the worker takes later is no start."""
    store = tmp_path / 'jobs'
    with probe(store, 'ready-cancel') as client:
        job = client.call('job.submit', submit_params(tmp_path))
        directory = store / job['job_id']
        wait_file(store / 'ready-held')
        wait_file(directory / 'wait-returned')  # The child has exited. The worker has not taken the exit.
        assert client.call('job.cancel', dict(job_id=job['job_id']))['cancel_requested']
        (store / 'release-ready').touch()
        wait_file(store / 'ready-queued')
        (directory / 'confirm-exit').touch()  # The exit comes after child.ready in the queue.
        result = client.wait_state(job['job_id'], TERMINAL)
        assert (result['state'], result['error']['code']) == ('interrupted', 'worker.child_not_started')
        assert result['started_utc'] is None
        page = client.call('job.events', dict(job_id=job['job_id'], after_seq=0, until_seq=result['last_seq'],
                                              limit=100))
        assert [event['data'].get('state', event['data'].get('action')) for event in page['events']] == [
            'submitted', 'spawned', 'cancel_requested', 'interrupted']
        assert not (directory / 'route-ran.json').exists()


@pytest.mark.parametrize('cut', ['crash-revoke-control', 'crash-revoke-terminal'])
def test_replacement_leaves_revoked_child_for_manual_reclaim(tmp_path, cut):
    store = tmp_path / 'jobs'
    with probe(store, cut) as original:
        job = original.call('job.submit', submit_params(tmp_path))
        directory = store / job['job_id']
        wait_file(directory / 'stall')
        (store / 'revoke').touch()
        assert original.process.wait(timeout=60) == 71
        with worker(store) as replacement:
            result = replacement.call('job.status', dict(job_id=job['job_id']))
            assert result['error']['code'] == 'worker.child_start_timeout'
            assert result['reclaim']['state'] == 'not_confirmed' and result['reclaim']['child_pid'] == job['child_pid']
            page = replacement.call('job.events', dict(job_id=job['job_id'], after_seq=0, until_seq=result['last_seq'], limit=100))
            assert sum(e['data'].get('state') in TERMINAL for e in page['events']) == 1
            assert not (directory / 'probe-exit').exists()
            # Release this test's child after the replacement worker has made its decision.
            (directory / 'release-child').touch()
            wait_file(directory / 'probe-exit')
        assert not (directory / 'route-ran.json').exists()


@pytest.mark.parametrize('tables', [False, True])
def test_child_uses_resolved_host_and_job_cpu_without_inline_arguments(tmp_path, tables):
    store, library = tmp_path / 'jobs', tmp_path / 'library'
    folder = tmp_path / 'tables' if tables else None
    extra = ['--native-library', library]
    if folder:
        extra.extend(['--native-table-directory', folder])
    expected = resolve_control(RunControl(native_library=str(library), native_table_directory=str(folder) if folder else None))
    with probe(store, 'control', *extra) as client:
        params = submit_params(tmp_path)
        job = client.call('job.submit', params)
        directory = store / job['job_id']
        wait_file(directory / 'route-ran.json')
        seen = read_json(directory / 'route-ran.json')
        assert (seen['library'], seen['tables'], seen['cpu']) == (expected.native_library, expected.native_table_directory, 2)
        client.call('job.cancel', dict(job_id=job['job_id']))
        terminal = client.wait_state(job['job_id'], TERMINAL)
        assert terminal['state'] == 'cancelled'
        # The worker commits the terminal state after the last frame, also when its reader stalls.
        log = client.call('job.events', dict(job_id=job['job_id'], after_seq=0, until_seq=terminal['last_seq'],
                                             limit=100))['events']
        assert [event['type'] for event in log][-2:] == ['warning', 'state']
        assert log[-1]['data']['state'] == 'cancelled'
        assert [event['type'] for event in client.events if event['job_id'] == job['job_id']].count('warning') == 1


@pytest.mark.parametrize('stop', ['worker', 'gui'])
def test_parent_loss_during_progress_pauses_without_a_pipe_failure(tmp_path, stop):
    store = tmp_path / 'jobs'
    with probe(store, 'progress') as original:
        job = original.call('job.submit', submit_params(tmp_path))
        directory = store / job['job_id']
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
    from tm1.file_io.text_file import write_json
    store = tmp_path / 'jobs'
    (store / 'inputs').mkdir(parents=True)
    params = submit_params(tmp_path)
    job_args = params.pop('args')
    params['args_file'] = 'inputs/run-one.json'
    write_json(store / params['args_file'], job_args)
    with probe(store, 'first-boundary') as client:
        job = client.call('job.submit', params)
        directory = store / job['job_id']
        wait_file(directory / 'stall')
        client.call('job.pause', dict(job_id=job['job_id']))
        requested = client.call('job.cancel', dict(job_id=job['job_id']))
        assert requested['pause_requested'] and requested['cancel_requested']
        (directory / 'release-child').touch()
        assert client.wait_state(job['job_id'], TERMINAL)['state'] == 'cancelled'
        start = read_json(directory / 'start-frame.json')
        assert set(start) == {'host', 'pause_requested', 'cancel_requested'}
        assert start['cancel_requested'] and start['pause_requested']
        assert not (tmp_path / 'output').exists()


def test_killed_worker_and_child_recover_through_the_lock(tmp_path):
    import os
    import signal
    store = tmp_path / 'jobs'
    with probe(store, 'progress') as original:
        job = original.call('job.submit', submit_params(tmp_path))
        directory = store / job['job_id']
        wait_file(directory / 'progress-sent')
        original.process.kill()
        original.process.wait(timeout=60)
        # Stop the child of this test before it can publish the cooperative outcome.
        # The gate in progress mode lets this test choose the two process ends.
        os.kill(job['child_pid'], signal.SIGTERM)
    with worker(store) as replacement:
        state = replacement.wait_state(job['job_id'], TERMINAL)
        assert state['state'] == 'failed' and state['error']['code'] == 'worker.child_crashed'


def test_real_window_remains_open_after_its_job_child_crashes(win, monkeypatch):
    import os
    import signal
    from PySide6.QtWidgets import QMessageBox
    from shiboken6 import isValid
    from tests.python.gui_worker_support import _configure, _wait_for

    _configure(win, monkeypatch, '2d')
    errors, children, running = [], [], []
    monkeypatch.setattr(QMessageBox, 'critical', lambda *args: errors.append(args[-1]))
    def snapshot(key, value):
        if value['child_pid']:
            children.append(value['child_pid'])
    win.worker_link.job_snapshot.connect(snapshot)
    win.worker_link.job_event.connect(lambda _, event: running.append(True)
                                      if event['type'] == 'state' and event['data']['state'] == 'running' else None)
    win.show()
    win.single_run.submit()
    _wait_for(lambda: children and running, timeout=60)
    os.kill(children[0], signal.SIGTERM)
    _wait_for(win.single_run.is_idle, timeout=60)
    assert isValid(win) and win.isVisible() and win.worker_link.ready and win.btn_compute.isEnabled()
    assert errors and 'terminal record' in errors[0] and win._run_status_card.state == 'error'
    assert not win.cache.has_any_results()


def _running(pid):
    """Return True while the process exists and has not exited."""
    import os
    if os.name != 'nt':
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True
    import ctypes
    from ctypes import wintypes
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    api.OpenProcess.restype = wintypes.HANDLE
    api.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    api.WaitForSingleObject.restype = wintypes.DWORD
    api.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = api.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        return False
    try:
        return api.WaitForSingleObject(handle, 0) != 0  # WAIT_OBJECT_0 means that the process ended.
    finally:
        api.CloseHandle(handle)


def test_worker_rejects_the_cli_workbook_form_before_it_registers_a_job(tmp_path):
    """Only the CLI writes the workbook. A worker job needs a new output_dir, also from an args file."""
    from tests.python.design.test_workflow import _route
    from tm1.file_io.text_file import write_json
    store = tmp_path / 'jobs'
    workbook = tmp_path / 'existing.xlsx'
    workbook.write_bytes(b'previous workbook')
    args = {key: value for key, value in _route(tmp_path).items() if key != 'output_dir'}
    args['workbook_file'] = str(workbook)
    params = dict(route='quick_design.search', idempotency_key='workbook', cpu_limit=1)
    with worker(store) as client:
        (store / 'inputs').mkdir(parents=True)
        write_json(store / 'inputs' / 'workbook.json', args)
        for carrier in (dict(args=args), dict(args_file='inputs/workbook.json')):
            error = client.response(client.send('job.submit', dict(params, **carrier)))['error']['data']
            assert error['code'] == 'protocol.invalid_arguments'
            assert error['details']['path'] == 'params.args.output_dir'
    assert not list(store.glob('*/job.json')) and workbook.read_bytes() == b'previous workbook'


def test_killed_quick_design_child_leaves_no_pool_process_and_other_jobs_answer(tmp_path, capsys):
    """A loky pool runs in the job child. A kill of that child stops the pool; another job stays usable."""
    import os
    import signal
    from time import monotonic, sleep
    from tests.python.design.test_workflow import _route
    store = tmp_path / 'jobs'

    def candidates(job, count):
        deadline = monotonic() + 20
        while len(found := sorted((store / job['job_id']).glob('candidate-*'))) < count:
            assert monotonic() < deadline, found
            sleep(.05)
        return {int(path.name.split('-')[1]) for path in found}

    def interpreter(job):
        path, = (store / job['job_id']).glob('interpreter-*')
        return int(path.name.split('-')[1])

    pool_args = _route(tmp_path, jobs=2, output_dir=str(tmp_path / 'pool'),
                       nodes=dict(topologies=['Diamond'], L_cell_mm=[4., 5., 6., 7.], t_wall_mm=[.4]))
    other_args = dict(pool_args, jobs=1, output_dir=str(tmp_path / 'other'))
    stage, seen = 'submit', {}
    started = monotonic()

    def note(text):
        # The pytest timeout can end the run during the probe cleanup. The terminal keeps the evidence.
        with capsys.disabled():
            print(f'\n[pool-kill {monotonic() - started:6.2f} s] {text}', flush=True)

    def evidence():
        """Keep the failure stage, the PIDs and the durable job events before the probe cleanup."""
        facts = dict(stage=stage, **seen)
        facts['running'] = {pid: _running(pid) for pid in (*seen.get('workers', ()), *seen.get('interpreters', ()),
                                                           *seen.get('launchers', ()))}
        for path in store.glob('*/events.jsonl'):
            facts[path.parent.name] = [line for line in path.read_text(encoding='utf-8').splitlines()]
        for path in store.glob('*/child.log'):
            facts[path.parent.name + '/child.log'] = path.read_text(encoding='utf-8', errors='replace')[-2000:]
        return facts

    with probe(store, 'qd-pool') as client:
        try:
            pool = client.call('job.submit', dict(route='quick_design.search', idempotency_key='pool', cpu_limit=2,
                                                  args=pool_args))
            other = client.call('job.submit', dict(route='quick_design.search', idempotency_key='other',
                                                   cpu_limit=1, args=other_args))
            stage = 'pool and serial candidates'
            note(stage)
            workers = candidates(pool, 2)
            serial = candidates(other, 1)  # The serial candidate runs after its interpreter wrote its PID.
            seen.update(launchers=(pool['child_pid'], other['child_pid']), workers=sorted(workers))
            seen.update(interpreters=(interpreter(pool), interpreter(other)))
            assert len(workers) == 2 and interpreter(pool) not in workers
            assert serial == {interpreter(other)}
            stage = 'kill of the pool interpreter'
            note(stage)
            os.kill(interpreter(pool), signal.SIGKILL if os.name != 'nt' else signal.SIGTERM)
            state = client.wait_state(pool['job_id'], TERMINAL, timeout=20)
            assert state['state'] == 'failed' and state['error']['code'] == 'worker.child_crashed'
            stage = 'exit of the pool processes'
            note(stage)
            deadline = monotonic() + 20
            while any(_running(pid) for pid in workers):
                assert monotonic() < deadline, [pid for pid in workers if _running(pid)]
                sleep(.05)
            stage = 'query and cancel of the other job'
            note(stage)
            assert client.call('job.status', dict(job_id=other['job_id']))['state'] == 'running'
            client.call('job.cancel', dict(job_id=other['job_id']))
            state = client.wait_state(other['job_id'], TERMINAL, timeout=20)
            assert state['state'] == 'cancelled'
            assert read_json(state['outputs']['record'])['rows'] == []
            assert not (tmp_path / 'pool' / 'quick_design.json').exists()
            note('passed')
        except Exception as error:
            facts = evidence()
            note(f'failed: {error!r}: {facts!r}')
            raise AssertionError(facts) from error
