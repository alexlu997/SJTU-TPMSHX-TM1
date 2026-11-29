"""Exchange framed requests with the window's worker process."""
from collections import deque
from pathlib import Path
import sys
from uuid import uuid4

from PySide6.QtCore import QCoreApplication, QIODevice, QObject, QProcess, QTimer, Signal

from tm1.applications.protocol import VERSION
from tm1.applications.protocol.envelope import reply
from tm1.applications.protocol.framing import FrameDecoder, ProtocolError, encode


class WorkerLink(QObject):
    lost = Signal(str)
    stopped = Signal()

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
        args = [str(Path(__file__).resolve().parents[4] / 'main.py'), 'worker', '--job-store', str(self.store)]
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
            self.inbox.extend(reply(message) for message in frames)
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
        callbacks = self.pending.pop(identifier, None)
        if callbacks and not self.closing:
            callbacks[failed](value)

    def _fail(self, message):
        self.last_error = message
        self.ready = False
        self.process.kill()

    def _process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.last_error = self.process.errorString()
            self._finished()

    def _finished(self, *_):
        self.kill_timer.stop()
        self.dispatch_timer.stop()
        self.inbox.clear()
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
        for callback in callbacks:
            callback(dict(code='worker.disconnected', message=message, details={}))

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
