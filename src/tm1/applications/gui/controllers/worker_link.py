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

_TERMINAL_STATES = frozenset(('completed', 'paused', 'cancelled', 'failed', 'interrupted'))
def _err(code: str, message: str) -> dict: return {'code': code, 'message': message, 'details': {}}

@dataclass
class WatchedJob:
    submit: dict; job_id: str | None = None; seq: int = 0; catching_up: bool = False
    buffer: list = field(default_factory=list); actions: list = field(default_factory=list)
    sent_actions: set = field(default_factory=set); terminal: bool = False; reclaim_poll: bool = False

class WorkerLink(QObject):
    lost = Signal(str); stopped = Signal(); job_snapshot = Signal(str, object)
    job_event = Signal(str, object); job_error = Signal(str, object)
    action_error = Signal(str, object); reclaim_notice = Signal(object)

    def __init__(self, base_dir, control):
        super().__init__(QCoreApplication.instance())
        self.store, self.control = Path(base_dir) / 'jobs' / uuid4().hex, control
        self.process = QProcess(self)
        self.process.started.connect(self._hello); self.process.readyReadStandardOutput.connect(self._read)
        self.process.errorOccurred.connect(self._process_error); self.process.finished.connect(self._finished)
        self.inbox = deque()
        self.dispatch_timer = QTimer(self, singleShot=True, interval=0); self.dispatch_timer.timeout.connect(self._dispatch)
        self.kill_timer = QTimer(self, singleShot=True, interval=10000); self.kill_timer.timeout.connect(self.process.kill)
        self.jobs, self.job_keys, self.pending, self.waiting = {}, {}, {}, []
        self.active = self.ready = self.closing = False
        self.decoder, self.last_error = FrameDecoder(), ''

    def start(self):
        if self.closing or self.active: return
        self.store.mkdir(parents=True, exist_ok=True)
        self.last_error, self.decoder = '', FrameDecoder()
        self.process.setStandardErrorFile(str(self.store / 'worker.log'), QIODevice.OpenModeFlag.Append)
        args = ['worker', '--job-store', str(self.store)]
        if not getattr(sys, 'frozen', False): args.insert(0, str(Path(__file__).resolve().parents[5] / 'main.py'))
        for opt in ('native_library', 'native_table_directory'):
            if value := getattr(self.control, opt): args.extend(('--' + opt.replace('_', '-'), str(value)))
        self.active = True
        self.process.start(sys.executable, args)

    def _hello(self):
        if self.closing: self._send_shutdown(); return
        self._send('protocol.hello', {'client': 'gui', 'protocols': [VERSION]}, self._connected, self._hello_error)

    def _hello_error(self, error):
        if error['code'] != 'worker.disconnected': self._fail(error['message'])

    def _connected(self, result):
        if self.closing: return
        if result['protocol'] != VERSION: self._fail('计算服务协议版本不匹配'); return
        self.ready = True
        waiting, self.waiting = self.waiting, []
        for args in waiting: self._send(*args)
        for key, job in list(self.jobs.items()):
            if job.job_id is None: self._submit(key, job)
            else:
                job.catching_up = True
                self._job_call(key, 'job.status', {'job_id': job.job_id}, lambda v, k=key: self._catch_up(k, v))

    def call(self, method, params, on_reply, on_error):
        if self.closing: return
        if self.ready: self._send(method, params, on_reply, on_error)
        else: self.waiting.append((method, params, on_reply, on_error)); self.start()

    def _send(self, method, params, on_reply, on_error):
        identifier = uuid4().hex
        try: frame = encode({'jsonrpc': '2.0', 'id': identifier, 'method': method, 'params': params})
        except ValueError as err: on_error(_err('protocol.invalid_arguments', str(err))); return
        self.pending[identifier] = (on_reply, on_error)
        if self.process.write(frame) < 0: self._fail(self.process.errorString())

    def _read(self):
        try:
            for msg in self.decoder.feed(bytes(self.process.readAllStandardOutput())):
                if (isinstance(msg, dict) and set(msg) == {'jsonrpc', 'method', 'params'}
                        and msg['jsonrpc'] == '2.0' and msg['method'] == 'job.event' and isinstance(msg['params'], dict)):
                    self.inbox.append((None, False, msg['params']))
                else:
                    self.inbox.append(reply(msg))
        except ProtocolError as exc: self._fail(str(exc)); return
        if self.inbox and not self.dispatch_timer.isActive(): self._dispatch()

    def _dispatch(self):
        identifier, failed, value = self.inbox.popleft()
        if self.inbox: self.dispatch_timer.start()
        if identifier is None: self._live(value)
        elif (cbs := self.pending.pop(identifier, None)) and not self.closing: cbs[failed](value)

    def _fail(self, message):
        self.last_error = message; self.process.kill()

    def _process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.last_error = self.process.errorString(); self._finished()

    def _finished(self, *_):
        self.kill_timer.stop(); self.dispatch_timer.stop(); self.inbox.clear()
        was_ready, self.ready, self.active = self.ready, False, False
        try: self.decoder.finish()
        except ProtocolError as exc: self.last_error = str(exc)
        callbacks = [v[1] for v in self.pending.values()] + [a[3] for a in self.waiting]
        self.pending.clear(); self.waiting.clear()
        if self.closing: self.stopped.emit(); self.deleteLater(); return
        message = self.last_error or '计算服务已退出'
        self.lost.emit(message)
        for job in self.jobs.values():
            job.buffer.clear(); job.sent_actions.clear(); job.catching_up = job.job_id is not None
        err = _err('worker.disconnected', message)
        for cb in callbacks: cb(err)
        if self.jobs:
            if was_ready: QTimer.singleShot(0, self, self.start)
            else:
                for key in list(self.jobs): self._job_failed(key, _err('worker.disconnected', message))

    def submit_job(self, key, route, args, cpu_limit):
        from tm1.file_io.text_file import write_text
        params = {'route': route, 'idempotency_key': key, 'cpu_limit': cpu_limit, 'args': None}
        args_bytes = json.dumps(args, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8', 'backslashreplace')
        if len(encode({'jsonrpc': '2.0', 'id': '0' * 32, 'method': 'job.submit', 'params': params})) - 4 + len(args_bytes) > 8 * 1024 * 1024:
            path = self.store / 'inputs' / f'{key}.json'
            path.parent.mkdir(parents=True, exist_ok=True); write_text(path, args_bytes.decode('utf-8'))
            del params['args']; params['args_file'] = path.relative_to(self.store).as_posix()
        else:
            params['args'] = args
        job = self.jobs[key] = WatchedJob(params)
        if self.ready: self._submit(key, job); return
        try: self.start()
        except OSError: del self.jobs[key]; raise

    def _job_call(self, key, method, params, receive):
        self._send(method, params, receive, lambda err: err['code'] != 'worker.disconnected' and self._job_failed(key, err))

    def _job_failed(self, key, error):
        if (job := self.jobs.pop(key, None)) is not None:
            self.job_keys.pop(job.job_id, None); self.job_error.emit(key, error)

    def _submit(self, key, job):
        def accepted(snapshot):
            job.job_id, job.seq = snapshot['job_id'], snapshot['last_seq']
            self.job_keys[job.job_id] = key
            self._snapshot(key, job, snapshot); self._send_actions(key, job)
        self._job_call(key, 'job.submit', job.submit, accepted)

    def job_action(self, key, action):
        if (job := self.jobs.get(key)) is not None and not job.terminal:
            if action not in job.actions: job.actions.append(action)
            self._send_actions(key, job)

    def _send_actions(self, key, job):
        if not self.ready or job.job_id is None or job.catching_up or job.terminal: return
        for action in list(job.actions):
            if action in job.sent_actions: continue
            job.sent_actions.add(action)
            def confirmed(_s, a=action): job.actions.remove(a); job.sent_actions.discard(a)
            def rejected(error, a=action):
                if error['code'] != 'worker.disconnected':
                    job.actions.remove(a); job.sent_actions.discard(a); self.action_error.emit(key, error)
            self._send('job.' + action, {'job_id': job.job_id}, confirmed, rejected)

    def _snapshot(self, key, job, snapshot):
        was_terminal = job.terminal
        self._terminal(key, job, snapshot)
        if snapshot['reclaim'] and snapshot['reclaim']['state'] == 'not_confirmed':
            self.reclaim_notice.emit(snapshot['reclaim'])
        if not was_terminal: self.job_snapshot.emit(key, snapshot)

    def _terminal(self, key, job, data):
        if data.get('state') not in _TERMINAL_STATES: return
        job.terminal = True
        if (err := data.get('error')) and err['code'] == 'worker.child_start_timeout' and not data.get('reclaim'):
            if not job.reclaim_poll:
                job.reclaim_poll = True
                def refresh():
                    job.reclaim_poll = False
                    if self.ready and not job.catching_up and self.jobs.get(key) is job:
                        self._job_call(key, 'job.status', {'job_id': job.job_id}, lambda s: self._snapshot(key, job, s))
                QTimer.singleShot(1000, self, refresh)
            return
        self.jobs.pop(key, None); self.job_keys.pop(job.job_id, None)

    def _apply(self, key, job, event):
        if job.terminal: return
        if 'seq' in event:
            if event['seq'] <= job.seq: return
            job.seq = event['seq']
        elif event['after_seq'] < job.seq: return
        if event['type'] == 'state': self._terminal(key, job, event['data'])
        self.job_event.emit(key, event)

    def _live(self, event):
        if (key := self.job_keys.get(event['job_id'])) is None: return
        job = self.jobs[key]
        if job.catching_up: job.buffer.append(event)
        elif 'seq' in event and event['seq'] > job.seq + 1:
            job.buffer.append(event); job.catching_up = True
            self._job_call(key, 'job.status', {'job_id': job.job_id}, lambda s: self._catch_up(key, s))
        else: self._apply(key, job, event)

    def _catch_up(self, key, snapshot):
        job, bound = self.jobs[key], snapshot['last_seq']
        def next_page(): self._job_call(key, 'job.events', {'job_id': job.job_id, 'after_seq': job.seq, 'until_seq': bound, 'limit': 1000}, receive)
        def receive(page):
            for ev in page['events']: self._apply(key, job, ev)
            next_page() if page['has_more'] else finish()
        def finish():
            self._snapshot(key, job, snapshot)
            while job.buffer:
                pending, job.buffer = job.buffer, []
                for ev in pending: self._apply(key, job, ev)
            job.catching_up = False; self._send_actions(key, job)
        next_page() if job.seq < bound else finish()

    def _send_shutdown(self):
        self._send('sys.shutdown', {}, lambda _: None, lambda _: None); self.process.closeWriteChannel()

    def shutdown(self):
        if self.closing: return
        self.closing, self.ready = True, False
        if self.process.state() == QProcess.ProcessState.NotRunning: self._finished()
        else:
            self.kill_timer.start()
            if self.process.state() == QProcess.ProcessState.Running: self._send_shutdown()
