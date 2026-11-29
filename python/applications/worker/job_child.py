"""Run one validated route and publish its terminal outcome before exit."""
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Event, Lock, Thread, Timer
from time import monotonic
import traceback

from tm1.applications.protocol.catalog import Catalog
from tm1.applications.protocol.envelope import private_notifications, TO_CHILD
from tm1.applications.protocol.framing import encode, ProtocolError
from tm1.file_io.output_lock import hold_lock, hold_output_dir, LockBusy
from tm1.file_io.text_file import read_json
from tm1.run_control.module_ports import RunControl
from .job_store import SAMPLES, bounded_event_data, failed, publish, supported_actions


@dataclass
class RouteContext:
    control: RunControl
    pause_check: Callable[[], bool] | None
    emit: Callable[[str, dict], None] | None
    locks: ExitStack
    cli: bool = False
    job_directory: Path | None = None
    output_directory: Path | None = field(default=None, init=False)
    cause: Exception | None = field(default=None, init=False)

    def lock_output(self, directory, *, new):
        self.locks.enter_context(hold_output_dir(directory, new=new, cli=self.cli))
        self.output_directory = Path(directory)


class ChildChannel:
    def __init__(self, stream):
        self.stream = stream
        self.lock = Lock()
        self.parent_lost = Event()
        self.last = {}
        self.samples = {}
        self.timers = {}

    def send(self, method, params):
        with self.lock:
            self._send(method, params)

    def _send(self, method, params):
        if self.parent_lost.is_set():
            return
        data = memoryview(encode(dict(jsonrpc='2.0', method=method, params=params)))
        try:
            while data:
                data = data[self.stream.write(data):]
        except OSError:
            self.parent_lost.set()

    def _sample(self, kind):
        with self.lock:
            self.timers.pop(kind, None)
            if kind in self.samples:
                self._send('child.event', dict(type=kind, data=self.samples.pop(kind)))
                self.last[kind] = monotonic()

    def emit(self, kind, data):
        data = bounded_event_data(data)
        if kind not in SAMPLES:
            self.send('child.event', dict(type=kind, data=data))
            return
        with self.lock:
            self.samples[kind] = data
            if kind in self.timers:
                return
            now = monotonic()
            delay = self.last.get(kind, now - 1) + 0.1 - now
            if delay <= 0:
                self._send('child.event', dict(type=kind, data=self.samples.pop(kind)))
                self.last[kind] = now
            else:
                timer = Timer(delay, self._sample, args=(kind,))
                timer.daemon = True
                self.timers[kind] = timer
                timer.start()

    def terminal(self):
        with self.lock:
            for timer in self.timers.values():
                timer.cancel()
            self.samples.clear()
            self._send('child.terminal', {})


def run(reader, writer, directory):
    """Keep the liveness lock through the complete route and output commit."""
    catalog = Catalog()
    channel = ChildChannel(writer)
    start, pause, cancel = Event(), Event(), Event()
    host = {}

    def receive():
        try:
            for method, params in private_notifications(reader, TO_CHILD, catalog):
                if method == 'child.start':
                    if start.is_set():
                        break
                    host.update(params['host'])
                    if params['pause_requested']:
                        pause.set()
                    if params['cancel_requested']:
                        cancel.set()
                    start.set()
                elif method == 'child.pause':
                    pause.set()
                else:
                    cancel.set()
        except (OSError, ProtocolError):
            pass
        finally:
            channel.parent_lost.set()
            start.set()

    with ExitStack() as lifecycle:
        try:
            lifecycle.enter_context(hold_lock(directory / 'child.lock'))
        except LockBusy:
            reader.close()
            return 0
        Thread(target=receive, name='job-control-reader', daemon=True).start()
        channel.send('child.ready', {})
        if channel.parent_lost.is_set():
            start.set()
        start.wait()
        if not host:
            publish(directory / 'terminal.json',
                    failed('interrupted', 'worker.child_not_started', 'The parent ended before child.start'))
            return 0
        job = read_json(directory / 'job.json')
        actions = supported_actions(job['route'], job['args'])

        def cancelled():
            return cancel.is_set() or channel.parent_lost.is_set() and 'pause' not in actions and 'cancel' in actions

        def paused():
            return not cancelled() and (pause.is_set() or channel.parent_lost.is_set() and 'pause' in actions)

        control = RunControl(**host, cpu_threads=job['cpu_limit'], cancel_check=cancelled)
        control = replace(control, iteration=lambda label: channel.emit('iteration', dict(label=label)),
                          outer_iteration=lambda i, n: channel.emit('outer_iteration', dict(iteration=i, total=n)))
        context = RouteContext(control, paused, channel.emit, lifecycle, job_directory=directory)
        try:
            outcome = catalog.handler(job['route'])(job['args'], context)
            if outcome['state'] == 'failed' and context.cause is not None:
                traceback.print_exception(context.cause)
        except Exception as error:
            traceback.print_exception(error)
            outcome = failed('failed', 'internal.error', str(error), type=type(error).__name__)
        publish(directory / 'terminal.json', outcome)
        channel.terminal()
    return 0
