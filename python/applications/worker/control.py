"""Own the client channel. Run native queries in arrival order on one thread."""
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from queue import Empty, Queue
import signal
import subprocess
import sys
from threading import Lock, Thread
from time import monotonic
import traceback

from tm1._version import __version__
from tm1.applications.protocol import VERSION
from tm1.applications.protocol.catalog import Catalog
from tm1.applications.protocol.envelope import FROM_CHILD, private_notifications, request
from tm1.applications.protocol.framing import ProtocolError, decode_json, encode, error_reply, read_frames


def hello(catalog, args, client, protocols):
    from tm1.cpp_interface import _native_geometry, extensions
    from tm1.cpp_interface.quick_design import QuickSolver
    from tm1.cpp_interface.stage_libraries import preparation_library
    from tm1.run_control.module_ports import RunControl, resolve_control

    geometry = _native_geometry._library()
    solver_path = resolve_control(RunControl(native_library=args.native_library,
                                             native_table_directory=args.native_table_directory)).native_library
    images = [('geometry', geometry.path, geometry.library.tpmshx_geometry_abi_version_v1()),
              ('solver', solver_path, QuickSolver(solver_path).abi)]
    preparation = preparation_library.get()
    images.append((preparation_library.name, preparation.path, preparation_library.version))
    libraries = []
    for name, path, abi in images:
        record = Path(path).with_name('build.json' if name == 'solver' else name + '-build.json')
        revision = None
        if record.is_file():
            published = json.loads(record.read_text(encoding='utf-8'))
            if Path(published['target_library']).resolve() == Path(path).resolve():
                revision = published['source_commit']
        libraries.append(dict(name=name, abi_version=abi, source_commit=revision))
    result = extensions.load('result')
    libraries.append(dict(name='result', abi_version=result.module.INTERFACE_VERSION,
                          source_commit=(result.published or {}).get('source_commit')))
    return dict(protocol=VERSION, package_version=__version__, operations=catalog.operations,
                routes=catalog.routes, native_libraries=libraries)


def _read(reader, catalog, events):
    # The reader owns its descriptor. A Windows CRT close waits for a blocked read.
    status, final_frame = 1, None
    try:
        with reader:
            for message in read_frames(reader):
                identifier, method, params = request(message)
                try:
                    if method not in catalog.operations and method != 'sys.shutdown':
                        raise ProtocolError(-32601, 'protocol.invalid_arguments', 'Unknown method', path='method')
                    catalog.validate(method, 'params', params)
                except ProtocolError as exc:
                    events.put(('reply', encode(exc.reply(identifier))))
                    continue
                if method == 'sys.shutdown':
                    final_frame = encode(dict(jsonrpc='2.0', id=identifier, result={}))
                    break
                if method == 'protocol.hello' and VERSION not in params['protocols']:
                    error = ProtocolError(-32000, 'protocol.version_unsupported', 'No common protocol version')
                    status, final_frame = 2, encode(error.reply(identifier))
                    return
                events.put(('request', (identifier, method, params)))
        status = 0
    except ProtocolError as exc:
        status, final_frame = 2, encode(exc.reply(None))
    except OSError:
        status = 0
    finally:
        events.put(('eof', (status, final_frame)))


def _exception_reply(identifier, exc):
    if isinstance(exc, ProtocolError):
        return exc.reply(identifier)
    diagnostic = getattr(exc, 'diagnostic', None)
    if diagnostic is not None:
        return error_reply(identifier, -32000, diagnostic)
    traceback.print_exception(exc)
    return ProtocolError(-32603, 'internal.error', str(exc), exception=type(exc).__name__,
                         notes=getattr(exc, '__notes__', [])).reply(identifier)


def _reply_frame(identifier, message):
    try:
        return encode(message)
    except (TypeError, ValueError) as exc:
        return encode(ProtocolError(-32603, 'internal.error', str(exc),
                                    exception=type(exc).__name__, notes=[]).reply(identifier))


def _queries(catalog, args, queries, events):
    from .query import warm_geometry
    while item := queries.get():
        identifier, method, params = item
        try:
            handler = catalog.handler(method)
            result = handler(catalog, args, **params) if method == 'protocol.hello' else handler(**params)
            message = dict(jsonrpc='2.0', id=identifier, result=result)
        except Exception as exc:
            message = _exception_reply(identifier, exc)
        events.put(('reply', _reply_frame(identifier, message)))
        if method == 'protocol.hello':
            try:
                warm_geometry()
            except Exception:
                traceback.print_exc()


def _write(writer, data):
    remaining = memoryview(data)
    while remaining:
        remaining = remaining[writer.write(remaining):]


JOB_OBJECT_VARIABLE = 'TM1_JOB_OBJECT'


class WindowsJob:
    """Hold an unnamed Job Object with an inheritable handle. The job survives a worker crash.

    The worker gives the handle to the job child in JOB_OBJECT_VARIABLE and assigns the child after Popen.
    On Windows the venv python.exe is a launcher that starts the real interpreter. The interpreter assigns
    itself to the job as its first step (stdio.join_job_object), so the processes that it starts belong to
    the job. Nothing waits suspended for the worker, so a worker exit at any time leaves a running child.
    """
    def __init__(self):
        import ctypes
        from ctypes import wintypes
        self.api = ctypes.WinDLL('kernel32', use_last_error=True)
        for name, argtypes, restype in (
                ('CreateJobObjectW', (wintypes.LPVOID, wintypes.LPCWSTR), wintypes.HANDLE),
                ('AssignProcessToJobObject', (wintypes.HANDLE, wintypes.HANDLE), wintypes.BOOL),
                ('TerminateJobObject', (wintypes.HANDLE, wintypes.UINT), wintypes.BOOL),
                ('CloseHandle', (wintypes.HANDLE,), wintypes.BOOL)):
            fn = getattr(self.api, name)
            fn.argtypes, fn.restype = argtypes, restype
        self.handle = self.api.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())

    def popen_options(self):
        """Give only this handle, and the standard handles, to the child."""
        os.set_handle_inheritable(self.handle, True)
        return dict(startupinfo=subprocess.STARTUPINFO(lpAttributeList=dict(handle_list=[self.handle])),
                    env=dict(os.environ, **{JOB_OBJECT_VARIABLE: str(self.handle)}))

    def assign(self, process):
        import ctypes
        os.set_handle_inheritable(self.handle, False)
        if not self.api.AssignProcessToJobObject(self.handle, int(process._handle)):
            raise ctypes.WinError(ctypes.get_last_error())

    def terminate(self, job_id):
        import ctypes
        if not self.api.TerminateJobObject(self.handle, 1):
            error = ctypes.WinError(ctypes.get_last_error())
            print(f'{job_id}: could not stop the Windows Job Object: {error}', file=sys.stderr, flush=True)

    def close(self):
        self.api.CloseHandle(self.handle)


@dataclass
class Child:
    process: subprocess.Popen
    group: WindowsJob | None
    deadline: float | None
    exit_code: int | None = None
    drained: bool = False
    arrival: float | None = None
    lock: Lock = field(default_factory=Lock)

    def arrive(self, incoming, item):
        """Queue a child.ready or exit notice. Record the queue arrival time of the first one.

        Service.tick reads this time under the same lock. Thus a notice that its deadline check does not see
        arrives in the queue after the deadline.
        """
        with self.lock:
            if self.arrival is None:
                self.arrival = monotonic()
            incoming.put(item)

    def close_input(self):
        if not self.process.stdin.closed:
            self.process.stdin.close()

    def send(self, method, params):
        if self.process.stdin.closed:
            return
        try:
            _write(self.process.stdin, encode(dict(jsonrpc='2.0', method=method, params=params)))
        except OSError:
            self.close_input()


def _read_child(job_id, child, catalog, incoming):
    try:
        for method, params in private_notifications(child.process.stdout, FROM_CHILD, catalog):
            item = ('child', (job_id, method, params))
            if method == 'child.ready':
                child.arrive(incoming, item)
            else:
                incoming.put(item)
    except (OSError, ProtocolError):
        incoming.put(('child', (job_id, 'closed', {})))
    finally:
        incoming.put(('drained', (job_id,)))


def _wait_child(job_id, child, incoming):
    """Report the exit of the child process, also while a descendant keeps its pipe open.

    On Windows the venv launcher leaves an inheritable copy of the pipe in the real interpreter, and loky
    processes inherit it. The pipe then has no EOF until the worker stops the rest of the child's group.
    """
    code = child.process.wait()
    child.arrive(incoming, ('exited', (job_id, code)))


class Service:
    """Own all child commands, lifecycle writes and client frames."""
    def __init__(self, args, catalog, incoming, writer):
        from tm1.run_control.module_ports import RunControl, resolve_control
        from .job_store import JobStore
        self.store = JobStore(args.job_store)
        self.catalog = catalog
        self.incoming = incoming
        self.writer = writer
        self.children = {}
        self.closing = False
        self.final_status = 0
        self.next_recovery = 0.
        control = resolve_control(RunControl(native_library=args.native_library,
                                             native_table_directory=args.native_table_directory))
        self.host = dict(native_library=control.native_library, native_table_directory=control.native_table_directory)

    def client(self, frame):
        if not self.closing:
            try:
                _write(self.writer, frame)
            except OSError:
                self.close()

    def notify(self, event):
        if event is not None and not self.closing:
            self.client(encode(dict(jsonrpc='2.0', method='job.event', params=event)))

    def close(self):
        self.closing = True
        for child in self.children.values():
            child.close_input()

    def spawn(self, job):
        from .job_store import failed, utc_now
        path = Path(__file__).resolve().parents[3] / 'main.py'
        command = [sys.executable, str(path), 'worker', '--job-child', str(job.directory)]
        group = None
        try:
            if os.name == 'nt':
                group = WindowsJob()
                options = dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP, **group.popen_options())
            else:
                options = dict(start_new_session=True)
            with (job.directory / 'child.log').open('ab') as log:
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                           bufsize=0, close_fds=True, **options)
        except OSError as error:
            if group is not None:
                group.close()
            outcome = failed('failed', 'worker.child_start_failed', str(error))
            job.event('state', dict(outcome, ended_utc=utc_now(), exit_code=None))
            return
        child = Child(process, group, monotonic() + 30.)
        self.children[job.job_id] = child
        try:
            if group is not None:
                group.assign(process)
        except OSError as error:
            outcome = failed('failed', 'worker.child_start_failed', str(error))
            job.event('state', dict(outcome, ended_utc=utc_now(), exit_code=None))
            process.kill()
            child.close_input()
            child.deadline = None
        else:
            job.event('control', dict(action='spawned', child_pid=process.pid))
        Thread(target=_read_child, args=(job.job_id, child, self.catalog, self.incoming),
               name='job-reader-' + job.job_id, daemon=True).start()
        Thread(target=_wait_child, args=(job.job_id, child, self.incoming),
               name='job-exit-' + job.job_id, daemon=True).start()

    def child_message(self, job_id, method, params):
        from .job_store import TERMINAL, utc_now
        job, child = self.store.get(job_id), self.children[job_id]
        if method == 'closed':
            child.close_input()
        elif job.revoked or job.state in TERMINAL:
            return
        elif method == 'child.ready':
            # Start only a child whose private input is open. The worker close, an observed exit, a pipe error
            # and a failed control write each close it, and a closed input can receive no child.start.
            if job.state != 'submitted' or child.process.stdin.closed:
                child.close_input()
                return
            child.deadline = None
            self.notify(job.event('state', dict(state='running', started_utc=utc_now())))
            child.send('child.start', dict(pause_requested=job.values['pause_requested'],
                                           cancel_requested=job.values['cancel_requested'], host=self.host))
        elif method == 'child.event':
            if job.state != 'running' or params['type'] in ('state', 'control'):
                child.close_input()
                return
            self.notify(job.event(params['type'], params['data']))
        # child.terminal is a notice. Only an observed exit commits the outcome.

    def child_exited(self, job_id, code):
        """Stop the rest of the child's group, so each copy of its pipe closes, then wait for the last frames.

        A revoked start has its terminal state already. Its exit is confirmed now (section 3.3), so a restart
        while the pipe is still read keeps the confirmation.
        """
        from .job_store import publish
        child = self.children[job_id]
        child.exit_code = code
        child.deadline = None  # An exited child cannot reach a revoked start.
        child.close_input()
        if child.group:
            child.group.terminate(job_id)
        elif os.name != 'nt':
            try:
                os.killpg(child.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        job = self.store.get(job_id)
        if job.revoked:
            publish(job.directory / 'reclaim.json', dict(state='confirmed', exit_code=code))
        if child.drained:
            self.child_exit(job_id)

    def child_drained(self, job_id):
        child = self.children[job_id]
        child.drained = True
        if child.exit_code is not None:
            self.child_exit(job_id)

    def child_exit(self, job_id):
        """Commit the terminal state after the exit and after each frame of the pipe."""
        child = self.children.pop(job_id)
        if child.group:
            child.group.close()
        self.notify(self.store.get(job_id).settle(child.exit_code))

    def tick(self):
        now = monotonic()
        for job_id, child in self.children.items():
            with child.lock:
                # A child.ready or an exit that arrived in the queue before the deadline decides the start.
                if (child.deadline is None or now < child.deadline
                        or child.arrival is not None and child.arrival < child.deadline):
                    continue
                child.deadline = None
            job = self.store.get(job_id)
            self.notify(job.event('control', dict(action='start_revoked')))
            self.notify(job.settle())
            child.process.kill()
            if child.group:
                child.group.terminate(job_id)
            child.close_input()
        if self.store.recovering and now >= self.next_recovery:
            for event in self.store.recover():
                self.notify(event)
            self.next_recovery = now + 1.

    def action(self, job_id, action):
        from .job_store import TERMINAL
        job = self.store.get(job_id)
        if action not in job.values['supported_actions']:
            raise ProtocolError(-32000, 'job.action_unsupported', 'The route does not support this action', action=action)
        if job.state == 'lost' or job.state in TERMINAL:
            if action == 'pause':
                raise ProtocolError(-32000, 'job.state_conflict', 'The job cannot pause in this state', state=job.state)
        elif not job.values[action + '_requested']:
            self.notify(job.event('control', dict(action=action + '_requested')))
            self.children[job_id].send('child.' + action, {})
        return job.snapshot()


def check_worker_args(route, args):
    """Reject the CLI-only output form: a worker job of quick_design.search writes in a new output_dir."""
    if route == 'quick_design.search' and 'output_dir' not in args:
        raise ProtocolError(-32602, 'protocol.invalid_arguments', 'A worker job needs a new output_dir',
                            path='params.args.output_dir')


def submit(service, route, idempotency_key, cpu_limit, args=None, args_file=None):
    if route not in service.catalog.routes:
        raise ProtocolError(-32602, 'protocol.invalid_arguments', 'Unknown job route', path='params.route')
    if args_file is not None:
        expected = Path('inputs', idempotency_key + '.json')
        if (Path(args_file) != expected or len(expected.parts) != 2
                or Path(idempotency_key).name != idempotency_key or expected.is_absolute()):
            raise ProtocolError(-32602, 'protocol.invalid_arguments', 'Invalid submit input path', path='params.args_file')
    try:
        if args_file is not None:
            args = decode_json((service.store.root / expected).read_bytes())
        service.catalog.validate(route, 'args', args)
    except (OSError, ValueError, RecursionError) as error:
        if args_file is None:
            raise
        raise ProtocolError(-32602, 'protocol.invalid_arguments', str(error), path='params.args_file') from error
    check_worker_args(route, args)
    job, created = service.store.accept(idempotency_key, route, args, cpu_limit)
    if created:
        service.spawn(job)
    return job.snapshot()


def pause(service, job_id):
    return service.action(job_id, 'pause')


def cancel(service, job_id):
    return service.action(job_id, 'cancel')


def serve(reader, writer, args):
    catalog = Catalog()
    events, queries = Queue(), Queue()
    service = Service(args, catalog, events, writer)
    Thread(target=_read, args=(reader, catalog, events), name='client-reader', daemon=True).start()
    Thread(target=_queries, args=(catalog, args, queries, events), name='query', daemon=True).start()
    try:
        while not service.closing or service.children or service.store.recovering:
            service.tick()
            if service.closing and not service.children and not service.store.recovering:
                break
            try:
                kind, value = events.get(timeout=0.1 if service.children or service.store.recovering else None)
            except Empty:
                continue
            # The previous check can come before the deadline, and the notice at or after it (section 3.3).
            service.tick()
            if kind == 'eof':
                service.final_status, frame = value
                if frame is not None:
                    service.client(frame)
                service.close()
            elif kind == 'exited':
                service.child_exited(*value)
            elif kind == 'drained':
                service.child_drained(*value)
            elif kind == 'child':
                service.child_message(*value)
            elif kind == 'reply':
                service.client(value)
            elif not service.closing:
                identifier, method, params = value
                if not method.startswith('job.'):
                    queries.put(value)
                    continue
                try:
                    result = catalog.handler(method)(service, **params)
                    message = dict(jsonrpc='2.0', id=identifier, result=result)
                except Exception as error:
                    message = _exception_reply(identifier, error)
                service.client(_reply_frame(identifier, message))
        return service.final_status
    finally:
        queries.put(None)
