"""Check durable recovery cuts, control decisions and bounded replay."""
from types import SimpleNamespace

import pytest

from tm1.applications.protocol.framing import ProtocolError
from tm1.applications.worker.control import Service
from tm1.applications.worker.job_store import JobStore, TERMINAL, events, publish, supported_actions
from tm1.file_io.output_lock import hold_lock


@pytest.mark.parametrize('cut', ['job.json', 'submitted', 'spawned'])
def test_retry_after_each_submit_cut_has_one_terminal(tmp_path, cut):
    store = JobStore(tmp_path)
    job, _ = store.accept('same', 'run.full', {'output_dir': 'out'}, 3)
    if cut == 'job.json':
        (job.directory / 'events.jsonl').write_bytes(b'')
    elif cut == 'spawned':
        job.event('control', dict(action='spawned', child_pid=123))
    with (job.directory / 'events.jsonl').open('ab') as stream:
        stream.write(b'{"seq":')
    recovered = JobStore(tmp_path)
    original, created = recovered.accept('same', 'run.full', {'output_dir': 'out'}, 3)
    assert not created and original.job_id == job.job_id
    terminal, = recovered.recover()
    assert terminal['data']['state'] == 'interrupted'
    assert terminal['data']['error']['code'] == 'worker.child_not_started'
    assert not list(JobStore(tmp_path).recover())
    assert sum(e['data'].get('state') in TERMINAL for e in original.log) == 1
    with pytest.raises(ProtocolError) as error:
        recovered.accept('same', 'run.full', {'output_dir': 'other'}, 3)
    assert error.value.data['code'] == 'job.idempotency_conflict'


@pytest.mark.parametrize('published', [False, True])
def test_restart_observes_the_live_child_lock_then_its_terminal_record(tmp_path, published):
    store = JobStore(tmp_path)
    job, _ = store.accept('a', 'run.resume', {}, None)
    job.event('state', dict(state='running', started_utc='now'))
    with hold_lock(job.directory / 'child.lock'):
        fresh = JobStore(tmp_path)
        assert fresh.get(job.job_id).state == 'lost'
        assert list(fresh.recover()) == []
        if published:
            publish(job.directory / 'terminal.json', dict(state='paused', outputs={}, summary={}, error=None))
    event, = fresh.recover()
    assert event['data']['state'] == ('paused' if published else 'failed')
    if not published:
        assert event['data']['error']['code'] == 'worker.child_crashed'


@pytest.mark.parametrize(('route', 'args', 'actions'), [
    ('run.full', {}, ['cancel']), ('run.full', {'checkpoint_interval_s': 2}, ['cancel', 'pause']),
    ('run.resume', {}, ['cancel', 'pause']), ('quick_design.search', {}, ['cancel']),
    *[(route, {}, ['cancel', 'pause']) for route in ('optimization.study', 'optimization.resume', 'optimization.repeat')],
    ('optimization.fine_check', {}, ['cancel']),
    ('optimization.export_ntop', {}, []),
])
def test_control_matrix(tmp_path, route, args, actions):
    assert supported_actions(route, args) == actions
    store = JobStore(tmp_path)
    job, _ = store.accept('matrix', route, args, None)
    sent = []
    child = SimpleNamespace(send=lambda method, params: sent.append(method))
    service = SimpleNamespace(store=store, children={job.job_id: child}, notify=lambda event: None)
    for state in ('submitted', 'running', 'lost', 'completed'):
        if state != 'submitted':
            job.event('state', dict(state=state))
        for action in ('pause', 'cancel'):
            if action not in actions or (action == 'pause' and state in ('lost', 'completed')):
                with pytest.raises(ProtocolError) as error:
                    Service.action(service, job.job_id, action)
                expected = 'job.action_unsupported' if action not in actions else 'job.state_conflict'
                assert error.value.data['code'] == expected
            else:
                before = len(job.log)
                snapshot = Service.action(service, job.job_id, action)
                assert Service.action(service, job.job_id, action) == snapshot
                assert len(job.log) == before + int(state == 'submitted')
    assert sorted(sent) == sorted('child.' + action for action in actions)


def test_replay_bound_stays_fixed_when_terminal_arrives_between_pages(tmp_path):
    store = JobStore(tmp_path)
    job, _ = store.accept('replay', 'run.resume', {}, 1)
    job.event('state', dict(state='running', started_utc='now'))
    job.event('warning', dict(code=None, message='range', details={}))
    job.event('progress', dict(percent=22))
    service = SimpleNamespace(store=store)
    bound = job.snapshot()['last_seq']
    first = events(service, job.job_id, 0, bound, 1)
    assert first['has_more']
    job.event('state', dict(state='cancelled', outputs={}, summary={}, error=None))
    rest = events(service, job.job_id, first['events'][-1]['seq'], bound, 100)
    latest = events(service, job.job_id, bound, job.snapshot()['last_seq'], 100)
    assert not rest['has_more'] and not latest['has_more']
    assert [e['seq'] for e in first['events'] + rest['events'] + latest['events']] == list(range(1, bound + 2))
    assert [e['data']['state'] for e in latest['events']] == ['cancelled']


def test_broken_child_pipe_and_late_ready_do_not_affect_other_jobs(tmp_path):
    from io import BytesIO
    import os
    from tm1.applications.worker.control import Child

    store = JobStore(tmp_path)
    broken, _ = store.accept('broken', 'run.full', {}, None)
    other, _ = store.accept('other', 'run.full', {}, None)
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    with os.fdopen(write_fd, 'wb', buffering=0) as write_end:
        child = Child(SimpleNamespace(stdin=write_end), None, None)
        service = SimpleNamespace(store=store, children={broken.job_id: child}, notify=lambda event: None)
        assert Service.action(service, broken.job_id, 'cancel')['cancel_requested']
        assert write_end.closed and store.get(other.job_id).snapshot()['state'] == 'submitted'
    late = BytesIO()
    service.children[broken.job_id] = Child(SimpleNamespace(stdin=late), None, None)
    broken.event('control', dict(action='start_revoked'))
    broken.settle()
    Service.child_message(service, broken.job_id, 'child.ready', {})
    assert late.getvalue() == b'' and broken.state == 'failed' and not broken.values['started_utc']


def test_gui_recovers_unacknowledged_submit_then_replays_pages_in_order(tmp_path, monkeypatch):
    from tm1.applications.gui.controllers.worker_link import WorkerLink
    from tm1.applications.protocol import VERSION
    from tm1.run_control.module_ports import RunControl

    link = WorkerLink(tmp_path, RunControl())
    sent, applied, snapshots = [], [], []
    monkeypatch.setattr(link, 'start', lambda: None)
    monkeypatch.setattr(link, '_send', lambda *args: sent.append(args))
    link.job_event.connect(lambda _, event: applied.append(event))
    link.job_snapshot.connect(lambda _, snapshot: snapshots.append(snapshot))
    link.ready = True
    link.submit_job('same', 'run.full', {'config': {}}, 2)
    _, params, _, _ = sent.pop()
    store = JobStore(tmp_path)
    job, _ = store.accept('same', params['route'], params['args'], params['cpu_limit'])
    link._finished()
    link._connected({'protocol': VERSION})
    method, replay, acknowledge, _ = sent.pop()
    assert method == 'job.submit' and replay == params
    same, created = store.accept(replay['idempotency_key'], replay['route'], replay['args'], replay['cpu_limit'])
    assert not created and same is job
    acknowledge(same.snapshot())
    link._finished()
    link._connected({'protocol': VERSION})
    method, _, status, _ = sent.pop()
    assert method == 'job.status'
    job.event('state', dict(state='running', started_utc='now'))
    job.event('warning', dict(code=None, message='range', details={}))
    bound = job.snapshot()
    status(bound)
    method, params, page1, _ = sent.pop()
    assert method == 'job.events' and params['until_seq'] == bound['last_seq']
    page1(dict(events=[job.log[1]], has_more=True))
    stage = job.event('stage', dict(stage='writing'))
    terminal = job.event('state', dict(state='completed', outputs={}, summary={}, error=None))
    def receive_stage(_, event):
        if event['type'] == 'stage':
            link._live(terminal)
            link._live(terminal)
    link.job_event.connect(receive_stage)
    link._live(stage)
    link._live(stage)
    _, params, page2, _ = sent.pop()
    assert params['after_seq'] == 2 and params['until_seq'] == 3
    page2(dict(events=[job.log[2]], has_more=False))
    assert [e['seq'] for e in applied] == [2, 3, 4, 5]
    assert [s['state'] for s in snapshots] == ['submitted', 'running']
    assert applied[-1]['data']['state'] == 'completed' and not link.jobs
    link.submit_job('failed', 'run.full', {}, 1)
    _, _, accept_failure, _ = sent.pop()
    watched = link.jobs['failed']
    inside_callback = []
    def receive_failure(key, snapshot):
        inside_callback.append((watched.terminal, key in link.jobs, snapshot['state']))
        link._finished()
    link.job_snapshot.connect(receive_failure)
    accept_failure(dict(job.snapshot(), state='failed',
                        error=dict(code='worker.child_start_failed', message='could not start', details={})))
    assert inside_callback == [(True, False, 'failed')]
    link.shutdown()


def test_watched_job_fails_when_the_replacement_exits_before_hello(tmp_path, monkeypatch):
    from PySide6.QtCore import QCoreApplication
    from tm1.applications.gui.controllers.worker_link import WatchedJob, WorkerLink
    from tm1.run_control.module_ports import RunControl

    link = WorkerLink(tmp_path, RunControl())
    starts, errors, stopped = [], [], []
    monkeypatch.setattr(link, 'start', lambda: starts.append(True))
    link.job_error.connect(lambda key, error: errors.append((key, error['code'])))
    link.stopped.connect(lambda: stopped.append(True))
    link.jobs['key'] = WatchedJob({}, job_id='running')
    link.job_keys['running'] = 'key'
    link.ready = True
    link._finished()
    QCoreApplication.processEvents()
    assert starts == [True] and not errors
    link._finished()
    QCoreApplication.processEvents()
    assert starts == [True] and errors == [('key', 'worker.disconnected')]
    assert not link.jobs and not link.job_keys
    link.shutdown()
    assert stopped == [True]


def test_long_child_warning_and_terminal_error_fit_the_event_schema(tmp_path):
    from io import BytesIO
    from tm1.applications.protocol.catalog import Catalog
    from tm1.applications.protocol.envelope import FROM_CHILD, private_notifications
    from tm1.applications.worker.job_child import ChildChannel

    catalog = Catalog()
    job, _ = JobStore(tmp_path).accept('long', 'run.full', {}, None)
    text = '水' * 5000
    finding = dict(code='input.invalid', message=text, details={'notes': [text]})
    stream = BytesIO()
    ChildChannel(stream).emit('warning', finding)
    stream.seek(0)
    (_, params), = private_notifications(stream, FROM_CHILD, catalog)
    warning = job.event(params['type'], params['data'])
    terminal = job.event('state', dict(state='failed', outputs={}, summary={}, error=finding))
    for event in (warning, terminal):
        catalog.validate('job.event', 'params', event)
    assert warning['data'] == terminal['data']['error'] == job.snapshot()['error']
    assert warning['data']['message'] == warning['data']['details']['notes'][0] == text[:4096]
