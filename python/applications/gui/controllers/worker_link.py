"""Exchange framed requests with the window's worker process."""
from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from uuid import uuid4

from PySide6.QtCore import QCoreApplication, QIODevice, QObject, QProcess, QTimer, Signal

from tm1.applications.protocol import VERSION
from tm1.applications.protocol.envelope import reply
from tm1.applications.protocol.framing import FrameDecoder, ProtocolError, encode


@dataclass
class WatchedJob:
    submit: dict
    job_id: str | None = None
    seq: int = 0
    catching_up: bool = False
    buffer: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    sent_actions: set = field(default_factory=set)
    terminal: bool = False
    reclaim_poll: bool = False


class WorkerLink(QObject):
    lost = Signal(str)
    stopped = Signal()
    job_snapshot = Signal(str, object)
    job_event = Signal(str, object)
    job_error = Signal(str, object)
    action_error = Signal(str, object)
    reclaim_notice = Signal(object)

    def __init__(self, base_dir, control):
        # The link finishes shutdown even after the window is deleted.
        super().__init__(QCoreApplication.instance())
        self.store = Path(base_dir) / 'jobs' / uuid4().hex
        self.control = control
        self.process = QProcess(self)
        self.process.started.connect(self._hello)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.errorOccurred.connect(self._process_error)
        self.process.finished.connect(self._finished)
        self.inbox = deque()
        self.dispatch_timer = QTimer(self, singleShot=True, interval=0)
        self.dispatch_timer.timeout.connect(self._dispatch)
        self.kill_timer = QTimer(self, singleShot=True, interval=10000)
        self.kill_timer.timeout.connect(self.process.kill)
        self.jobs = {}
        self.job_keys = {}
        self.pending = {}
        self.waiting = []
        self.active = False
        self.ready = False
        self.closing = False
        self.decoder = FrameDecoder()
        self.last_error = ''

    def start(self):
        if self.closing or self.active:
            return
        self.store.mkdir(parents=True, exist_ok=True)
        self.last_error = ''
        self.decoder = FrameDecoder()
        self.process.setStandardErrorFile(str(self.store / 'worker.log'), QIODevice.OpenModeFlag.Append)
        args = ['worker', '--job-store', str(self.store)]
        if not getattr(sys, 'frozen', False):
            args.insert(0, str(Path(__file__).resolve().parents[4] / 'main.py'))
        for option in ('native_library', 'native_table_directory'):
            if value := getattr(self.control, option):
                args.extend(('--' + option.replace('_', '-'), str(value)))
        self.active = True
        self.process.start(sys.executable, args)

    def _hello(self):
        if self.closing:
            self._send_shutdown()
            return
        self._send('protocol.hello', dict(client='gui', protocols=[VERSION]), self._connected,
                   self._hello_error)

    def _hello_error(self, error):
        if error['code'] != 'worker.disconnected':
            self._fail(error['message'])

    def _connected(self, result):
        if self.closing:
            return
        if result['protocol'] != VERSION:
            self._fail('计算服务协议版本不匹配')
            return
        self.ready = True
        waiting, self.waiting = self.waiting, []
        for args in waiting:
            self._send(*args)
        for key, job in list(self.jobs.items()):
            if job.job_id is None:
                self._submit(key, job)
            else:
                job.catching_up = True
                self._job_call(key, 'job.status', dict(job_id=job.job_id),
                               lambda value, k=key: self._catch_up(k, value))

    def call(self, method, params, on_reply, on_error):
        if self.closing:
            return
        if self.ready:
            self._send(method, params, on_reply, on_error)
        else:
            self.waiting.append((method, params, on_reply, on_error))
            self.start()

    def _send(self, method, params, on_reply, on_error):
        identifier = uuid4().hex
        try:
            frame = encode(dict(jsonrpc='2.0', id=identifier, method=method, params=params))
        except ValueError as error:
            on_error(dict(code='protocol.invalid_arguments', message=str(error), details={}))
            return
        self.pending[identifier] = on_reply, on_error
        if self.process.write(frame) < 0:
            self._fail(self.process.errorString())

    def _read(self):
        try:
            frames = self.decoder.feed(bytes(self.process.readAllStandardOutput()))
            for message in frames:
                if (isinstance(message, dict) and set(message) == {'jsonrpc', 'method', 'params'}
                        and message['jsonrpc'] == '2.0' and message['method'] == 'job.event'
                        and isinstance(message['params'], dict)):
                    self.inbox.append((None, False, message['params']))
                else:
                    self.inbox.append(reply(message))
        except ProtocolError as exc:
            self._fail(str(exc))
            return
        if self.inbox and not self.dispatch_timer.isActive():
            self._dispatch()

    def _dispatch(self):
        identifier, failed, value = self.inbox.popleft()
        # A modal dialog can run the next callback before this one returns.
        if self.inbox:
            self.dispatch_timer.start()
        if identifier is None:
            self._live(value)
            return
        callbacks = self.pending.pop(identifier, None)
        if callbacks and not self.closing:
            callbacks[failed](value)

    def _fail(self, message):
        self.last_error = message
        self.process.kill()

    def _process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.last_error = self.process.errorString()
            self._finished()

    def _finished(self, *_):
        self.kill_timer.stop()
        self.dispatch_timer.stop()
        self.inbox.clear()
        was_ready = self.ready
        self.ready = False
        self.active = False
        try:
            self.decoder.finish()
        except ProtocolError as exc:
            self.last_error = str(exc)
        callbacks = [value[1] for value in self.pending.values()] + [args[3] for args in self.waiting]
        self.pending.clear()
        self.waiting.clear()
        if self.closing:
            self.stopped.emit()
            self.deleteLater()
            return
        message = self.last_error or '计算服务已退出'
        self.lost.emit(message)
        for job in self.jobs.values():
            job.buffer.clear()
            job.sent_actions.clear()
            job.catching_up = job.job_id is not None
        for callback in callbacks:
            callback(dict(code='worker.disconnected', message=message, details={}))
        if self.jobs:
            if was_ready:
                QTimer.singleShot(0, self, self.start)
            else:
                for key in list(self.jobs):
                    self._job_failed(key, dict(code='worker.disconnected', message=message, details={}))

    def submit_job(self, key, route, args, cpu_limit):
        """Keep this submit until the worker confirms its durable job ID."""
        from tm1.file_io.text_file import write_text
        params = dict(route=route, idempotency_key=key, cpu_limit=cpu_limit, args=None)
        message = dict(jsonrpc='2.0', id='0' * 32, method='job.submit', params=params)
        args_bytes = json.dumps(args, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode(
            'utf-8', 'backslashreplace')
        frame_size = len(encode(message)) - len(b'null') + len(args_bytes)
        if frame_size > 8 * 1024 * 1024:
            path = self.store / 'inputs' / (key + '.json')
            path.parent.mkdir(parents=True, exist_ok=True)
            write_text(path, args_bytes.decode('utf-8'))
            del params['args']
            params['args_file'] = path.relative_to(self.store).as_posix()
        else:
            params['args'] = args
        job = WatchedJob(params)
        self.jobs[key] = job
        if self.ready:
            self._submit(key, job)
            return
        try:
            self.start()
        except OSError:
            # The submit did not reach a worker. A later handshake must not send it.
            del self.jobs[key]
            raise

    def _job_call(self, key, method, params, receive):
        def failed(error):
            if error['code'] != 'worker.disconnected':
                self._job_failed(key, error)
        self._send(method, params, receive, failed)

    def _job_failed(self, key, error):
        job = self.jobs.pop(key, None)
        if job is not None:
            self.job_keys.pop(job.job_id, None)
            self.job_error.emit(key, error)

    def _submit(self, key, job):
        def accepted(snapshot):
            job.job_id = snapshot['job_id']
            self.job_keys[job.job_id] = key
            job.seq = snapshot['last_seq']
            self._snapshot(key, job, snapshot)
            self._send_actions(key, job)
        self._job_call(key, 'job.submit', job.submit, accepted)

    def job_action(self, key, action):
        job = self.jobs.get(key)
        if job is not None and not job.terminal:
            if action not in job.actions:
                job.actions.append(action)
            self._send_actions(key, job)

    def _send_actions(self, key, job):
        if not self.ready or job.job_id is None or job.catching_up or job.terminal:
            return
        for action in list(job.actions):
            if action in job.sent_actions:
                continue
            job.sent_actions.add(action)
            def confirmed(snapshot, a=action):
                job.actions.remove(a)
                job.sent_actions.discard(a)
            def rejected(error, a=action):
                if error['code'] != 'worker.disconnected':
                    job.actions.remove(a)
                    job.sent_actions.discard(a)
                    self.action_error.emit(key, error)
            self._send('job.' + action, dict(job_id=job.job_id), confirmed, rejected)

    def _snapshot(self, key, job, snapshot):
        was_terminal = job.terminal
        self._terminal(key, job, snapshot)
        if snapshot['reclaim'] and snapshot['reclaim']['state'] == 'not_confirmed':
            self.reclaim_notice.emit(snapshot['reclaim'])
        if not was_terminal:
            self.job_snapshot.emit(key, snapshot)

    def _terminal(self, key, job, data):
        if data.get('state') not in ('completed', 'paused', 'cancelled', 'failed', 'interrupted'):
            return
        job.terminal = True
        error = data.get('error')
        if error and error['code'] == 'worker.child_start_timeout' and not data.get('reclaim'):
            if not job.reclaim_poll:
                job.reclaim_poll = True
                def refresh():
                    job.reclaim_poll = False
                    if self.ready and not job.catching_up and self.jobs.get(key) is job:
                        self._job_call(key, 'job.status', dict(job_id=job.job_id),
                                       lambda snapshot: self._snapshot(key, job, snapshot))
                QTimer.singleShot(1000, self, refresh)
            return
        self.jobs.pop(key, None)
        self.job_keys.pop(job.job_id, None)

    def _apply(self, key, job, event):
        if job.terminal:
            return
        if 'seq' in event:
            if event['seq'] <= job.seq:
                return
            job.seq = event['seq']
        elif event['after_seq'] < job.seq:
            return
        if event['type'] == 'state':
            self._terminal(key, job, event['data'])
        self.job_event.emit(key, event)

    def _live(self, event):
        key = self.job_keys.get(event['job_id'])
        if key is None:
            return
        job = self.jobs[key]
        if job.catching_up:
            job.buffer.append(event)
        elif 'seq' in event and event['seq'] > job.seq + 1:
            job.buffer.append(event)
            job.catching_up = True
            self._job_call(key, 'job.status', dict(job_id=job.job_id),
                           lambda snapshot: self._catch_up(key, snapshot))
        else:
            self._apply(key, job, event)

    def _catch_up(self, key, snapshot):
        job = self.jobs[key]
        bound = snapshot['last_seq']

        def next_page():
            params = dict(job_id=job.job_id, after_seq=job.seq, until_seq=bound, limit=1000)
            self._job_call(key, 'job.events', params, receive)

        def receive(page):
            for event in page['events']:
                self._apply(key, job, event)
            if page['has_more']:
                next_page()
            else:
                finish()

        def finish():
            self._snapshot(key, job, snapshot)
            while job.buffer:
                pending, job.buffer = job.buffer, []
                for event in pending:
                    self._apply(key, job, event)
            job.catching_up = False
            self._send_actions(key, job)

        if job.seq < bound:
            next_page()
        else:
            finish()

    def _send_shutdown(self):
        self._send('sys.shutdown', {}, lambda _: None, lambda _: None)
        self.process.closeWriteChannel()

    def shutdown(self):
        if self.closing:
            return
        self.closing = True
        self.ready = False
        if self.process.state() == QProcess.ProcessState.NotRunning:
            self._finished()
        else:
            self.kill_timer.start()
            if self.process.state() == QProcess.ProcessState.Running:
                self._send_shutdown()
