"""Keep the durable submit record and ordered lifecycle events for each job."""
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from uuid import uuid4

from tm1.applications.protocol import VERSION
from tm1.applications.protocol.framing import ProtocolError
from tm1.file_io.output_lock import hold_lock, LockBusy
from tm1.file_io.text_file import read_json, write_text


TERMINAL = {'completed', 'failed', 'paused', 'cancelled', 'interrupted'}
SAMPLES = {'progress', 'iteration', 'outer_iteration', 'update'}


def bounded_event_data(value):
    """Limit each text value to the event schema's 4096 characters."""
    if isinstance(value, str):
        return value[:4096]
    if isinstance(value, dict):
        return {key: bounded_event_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [bounded_event_data(item) for item in value]
    return value


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def compact(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'), sort_keys=True)


def publish(path, value):
    write_text(path, compact(value) + '\n')


def failed(state, code, message, **details):
    return dict(state=state, outputs={}, summary={}, error=dict(code=code, message=message, details=details))


def supported_actions(route, args):
    if route == 'optimization.export_ntop':
        return []
    actions = ['cancel']
    if (route in ('run.resume', 'optimization.study', 'optimization.resume', 'optimization.repeat')
            or route == 'run.full' and args.get('checkpoint_interval_s') is not None):
        actions.append('pause')
    return actions


class Job:
    def __init__(self, directory, record):
        self.directory = directory
        self.record = record
        self.job_id = record['job_id']
        self.log = []
        self.latest = {}
        self.revoked = False
        self.values = {key: record[key] for key in ('job_id', 'route', 'cpu_limit', 'created_utc')}
        self.values.update(state=None, started_utc=None, ended_utc=None, child_pid=None, exit_code=None,
                           supported_actions=supported_actions(record['route'], record['args']),
                           pause_requested=False, cancel_requested=False, outputs={}, summary={}, error=None)
        path = directory / 'events.jsonl'
        if path.exists():
            with path.open('r+b') as stream:
                while True:
                    position = stream.tell()
                    line = stream.readline()
                    if not line:
                        break
                    if not line.endswith(b'\n'):
                        stream.truncate(position)
                        stream.flush()
                        os.fsync(stream.fileno())
                        break
                    self.fold(json.loads(line))

    @property
    def state(self):
        return self.values['state']

    def fold(self, event):
        if event['seq'] != len(self.log) + 1 or event['job_id'] != self.job_id:
            raise ValueError('Invalid sequence or job ID in the lifecycle log')
        data = event['data']
        if event['type'] == 'state':
            self.values.update(data)
        elif event['type'] == 'control':
            action = data['action']
            if action == 'spawned':
                self.values['child_pid'] = data['child_pid']
            elif action == 'start_revoked':
                self.revoked = True
            elif action in ('pause_requested', 'cancel_requested'):
                self.values[action] = True
        self.log.append(event)

    def event(self, kind, data):
        if self.state in TERMINAL:
            return None
        event = dict(job_id=self.job_id, time_utc=utc_now(), type=kind, data=bounded_event_data(data))
        if kind in SAMPLES:
            event['after_seq'] = len(self.log)
            self.latest[kind] = event
        else:
            event['seq'] = len(self.log) + 1
            with (self.directory / 'events.jsonl').open('ab') as stream:
                stream.write((compact(event) + '\n').encode('utf-8'))
                stream.flush()
                os.fsync(stream.fileno())
            self.fold(event)
        return event

    def snapshot(self):
        reclaim = self.directory / 'reclaim.json'
        return dict(self.values, last_seq=len(self.log), latest=dict(self.latest),
                    reclaim=read_json(reclaim) if reclaim.exists() else None)

    def settle(self, exit_code=None):
        """Decide a terminal event after exit or while holding the child's lock."""
        if self.state in TERMINAL:
            return None
        path = self.directory / 'terminal.json'
        if self.revoked:
            outcome = failed('failed', 'worker.child_start_timeout', 'The job child did not start in 30 s')
        elif path.is_file():
            outcome = read_json(path)
            missing = next((role for role, value in outcome['outputs'].items() if not Path(value).exists()), None)
            if missing is not None:
                outcome = failed('failed', 'worker.output_missing', 'A published output is missing', role=missing)
        elif self.values['started_utc'] is not None:
            outcome = failed('failed', 'worker.child_crashed', 'The job child ended without a terminal record')
        else:
            outcome = failed('interrupted', 'worker.child_not_started', 'The job child did not start its route')
        return self.event('state', dict(outcome, exit_code=exit_code, ended_utc=utc_now()))


class JobStore:
    def __init__(self, root):
        self.root = Path(root)
        self.jobs = {}
        self.keys = {}
        self.recovering = set()
        for path in self.root.glob('*/job.json'):
            job = Job(path.parent, read_json(path))
            self.register(job)
            if job.state is None:
                job.event('state', dict(state='submitted'))
            if job.revoked:
                job.settle()
                reclaim = job.directory / 'reclaim.json'
                if not reclaim.exists():
                    pid = job.values['child_pid']
                    reason = 'the worker that started the child ended before the child exit was confirmed'
                    publish(reclaim, dict(state='not_confirmed', child_pid=pid, reason=reason))
                    print(f'{job.job_id}: child {pid}: {reason}', flush=True)
            elif job.state not in TERMINAL:
                if job.state != 'lost':
                    job.event('state', dict(state='lost'))
                self.recovering.add(job.job_id)

    def register(self, job):
        self.jobs[job.job_id] = job
        self.keys[job.record['idempotency_key']] = job

    def accept(self, key, route, args, cpu_limit):
        spec = dict(route=route, args=args, cpu_limit=cpu_limit)
        if key in self.keys:
            job = self.keys[key]
            original = {k: job.record[k] for k in spec}
            if compact(spec) != compact(original):
                raise ProtocolError(-32000, 'job.idempotency_conflict', 'The submit key has different arguments')
            return job, False
        job_id = str(uuid4())
        directory = self.root / job_id
        directory.mkdir()
        record = dict(format='tm1_job_v1', protocol=VERSION, job_id=job_id, idempotency_key=key,
                      created_utc=utc_now(), **spec)
        publish(directory / 'job.json', record)
        job = Job(directory, record)
        self.register(job)
        job.event('state', dict(state='submitted'))
        return job, True

    def get(self, job_id):
        try:
            return self.jobs[job_id]
        except KeyError:
            raise ProtocolError(-32000, 'job.not_found', 'Job not found', job_id=job_id) from None

    def recover(self):
        for job_id in tuple(self.recovering):
            job = self.jobs[job_id]
            with ExitStack() as stack:
                try:
                    stack.enter_context(hold_lock(job.directory / 'child.lock'))
                except LockBusy:
                    continue
                event = job.settle()
            self.recovering.remove(job_id)
            if event is not None:
                yield event


def status(service, job_id):
    return service.store.get(job_id).snapshot()


def events(service, job_id, after_seq, until_seq, limit):
    job = service.store.get(job_id)
    stop = min(until_seq, len(job.log))
    page, size = [], 2
    for index in range(after_seq, min(after_seq + limit, stop)):
        event = job.log[index]
        cost = len(compact(event).encode('utf-8')) + bool(page)
        if size + cost > 8 * 1024 * 1024:
            break
        size += cost
        page.append(event)
    return dict(events=page, has_more=after_seq + len(page) < stop)
