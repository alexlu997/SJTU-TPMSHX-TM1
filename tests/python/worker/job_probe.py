"""Stop test processes at the actual store, pipe and liveness-lock boundaries."""
from contextlib import contextmanager
from pathlib import Path
import os
import sys
from time import monotonic, sleep

from tm1.applications.worker import stdio


def wait_file(path, timeout=60):
    deadline = monotonic() + timeout
    while not path.exists():
        if monotonic() >= deadline:
            raise TimeoutError(str(path))
        sleep(.01)


def stall_candidate(cases, topo, l, t, *args, control, **kwargs):
    """Mark the process of one Quick Design candidate, then wait for the release file or a cancel."""
    from tm1.applications.design.sizing import Design
    directory = Path(os.environ['TM1_PROBE_JOB'])
    (directory / f'candidate-{os.getpid()}-{l:g}').touch()
    while not (directory / 'release-pool').exists():
        control.check_cancelled()
        sleep(.02)
    return Design(False, topo=topo, l=l, t=t, reason='probe candidate')


def child(mode, directory):
    from tm1.applications.execution import recovery
    if mode in ('late-exit', 'deadline-exit'):
        os._exit(9)  # The child ends before child.ready.
    if mode == 'spawn-after-child-born':
        (directory / 'child-born').touch()
        wait_file(directory / 'spawn-returned')
    if mode == 'qd-pool':
        # Loky processes inherit this variable and import this module for stall_candidate.
        from tm1.applications.design import select
        from tests.python.worker import job_probe
        os.environ['TM1_PROBE_JOB'] = str(directory)
        select.size_fixed_cell = job_probe.stall_candidate
        # On Windows the spawned venv launcher can start the real interpreter as a second process.
        (directory / f'interpreter-{os.getpid()}').touch()
        return stdio.main(['--job-child', str(directory)])
    from tm1.applications.worker import job_child
    from tm1.file_io.text_file import write_json
    original = job_child.hold_lock
    if mode in ('ready-exit', 'ready-cancel'):
        send = job_child.ChildChannel.send

        def send_then_exit(channel, method, params):
            send(channel, method, params)
            if method == 'child.ready':
                os._exit(9)  # The child ends after child.ready and before child.start.

        job_child.ChildChannel.send = send_then_exit

    @contextmanager
    def hold(path):
        if mode == 'before-lock':
            (directory / 'stall').touch()
            wait_file(directory / 'release-child')
        with original(path):
            if mode in ('after-lock', 'first-boundary'):
                (directory / 'stall').touch()
                wait_file(directory / 'release-child')
            yield

    def observe(args, context):
        control = context.control
        write_json(directory / 'route-ran.json', dict(library=control.native_library,
                   tables=control.native_table_directory, cpu=control.cpu_threads,
                   checkpoint_interval_s=args.get('checkpoint_interval_s')))
        if mode == 'progress':
            context.emit('progress', {'percent': 20})
            (directory / 'progress-sent').touch()
            wait_file(directory / 'continue-progress')
            context.emit('iteration', {'label': 'after parent exit'})
        deadline = monotonic() + 60
        while not control.cancel_check() and not context.pause_check():
            if monotonic() > deadline:
                raise TimeoutError('The requested control did not arrive')
            sleep(.01)
        if mode == 'control':
            # The last frame before the exit. The worker reader stalls on it (see serve).
            context.emit('warning', dict(code=None, message='probe warning before the exit', details={}))
        return dict(state='cancelled' if control.cancel_check() else 'paused',
                    outputs={}, summary={}, error=None)

    job_child.hold_lock = hold
    if mode != 'first-boundary':
        recovery.full = observe
    try:
        return stdio.main(['--job-child', str(directory)])
    finally:
        (directory / 'probe-exit').touch()


def serve(mode, store, extra):
    from tm1.applications.worker import control, job_store
    original_spawn = control.subprocess.Popen
    original_tick = control.Service.tick
    original_event = job_store.Job.event
    original_publish = job_store.publish
    original_send = control.Child.send

    def send(child, method, params):
        if method == 'child.start':
            directory = Path(child.process.args[-1])
            job_store.publish(directory / 'start-frame.json', params)
        return original_send(child, method, params)

    def spawn(command, **options):
        directory = Path(command[-1])
        child_mode = 'after-lock' if mode.startswith('crash-revoke') else mode
        process = original_spawn([sys.executable, '-m', __spec__.name, 'child', child_mode, str(directory)], **options)
        if mode == 'cut-created':
            # End the worker before it records the new child.
            (store / 'created-pid').write_text(str(process.pid))
            os._exit(71)
        if mode == 'clear-inheritable-error':
            (store / 'created-pid').write_text(str(process.pid))
        if mode == 'spawn-after-child-born':
            wait_file(directory / 'child-born')
        wait = process.wait
        def observed_wait():
            code = wait()
            if mode in ('before-lock', 'after-lock', 'ready-cancel'):
                (directory / 'wait-returned').touch()
                wait_file(directory / 'confirm-exit')
            if mode == 'deadline-exit':
                wait_file(store / 'deadline-reached')
            return code
        process.wait = observed_wait
        return process

    held = []
    clock = [100.]
    if mode == 'deadline-exit':
        control.monotonic = lambda: clock[0]  # The worker clock stays still until the test moves it.

    def tick(service):
        if (store / 'revoke').exists():
            for item in service.children.values():
                if item.deadline is not None:
                    item.deadline = 0.
        if mode in ('late-ready', 'late-exit') and not held and service.children:
            # Hold the main thread until the start notice is in the queue. Then the deadline expires before
            # the main thread takes the notice.
            wait_file(store / ('ready-queued' if mode == 'late-ready' else 'exit-queued'))
            queued = monotonic()
            while monotonic() == queued:  # On Windows the clock step is approximately 16 ms.
                sleep(.001)
            item, = service.children.values()
            item.deadline = monotonic()
            held.append(item)
        if mode == 'deadline-exit' and not held and service.children:
            result = original_tick(service)  # The last check before the deadline.
            item, = service.children.values()
            held.append(item)
            clock[0] = item.deadline
            (store / 'deadline-reached').touch()
            wait_file(store / 'exit-queued')  # The first exit arrives at the deadline, after the last check.
            return result
        return original_tick(service)

    class NoticeQueue(control.Queue):
        def put(self, item, *args, **kwargs):
            super().put(item, *args, **kwargs)
            match item:
                case ('exited', _):
                    (store / 'exit-queued').touch()
                case ('child', (_, 'child.ready', _)):
                    (store / 'ready-queued').touch()

    def event(job, kind, data):
        result = original_event(job, kind, data)
        if mode == 'spawn-after-child-born' and data.get('action') == 'spawned':
            (job.directory / 'spawn-returned').touch()
        cut = (mode == 'cut-submitted' and data.get('state') == 'submitted'
               or mode == 'cut-spawned' and data.get('action') == 'spawned'
               or mode == 'crash-revoke-control' and data.get('action') == 'start_revoked'
               or mode == 'crash-revoke-terminal' and data.get('state') == 'failed')
        if cut:
            os._exit(71)
        return result

    def publish(path, data):
        original_publish(path, data)
        if mode == 'cut-record' and path.name == 'job.json':
            os._exit(71)

    original_notifications = control.private_notifications

    def notifications(stream, methods, catalog):
        for method, params in original_notifications(stream, methods, catalog):
            if mode == 'control' and method == 'child.event' and params['type'] == 'warning':
                sleep(2.8)  # The reader stalls after it checked the frame, while the child exits.
            if mode in ('ready-exit', 'ready-cancel') and method == 'child.ready':
                # The reader holds child.ready until the worker has handled the exit and a deadline.
                (store / 'ready-held').touch()
                wait_file(store / 'release-ready')
            yield method, params
        if mode in ('before-lock', 'after-lock'):
            # The reader stays before its drained notice until the test releases it.
            wait_file(store / 'release-reader')
        if mode == 'deadline-exit':
            wait_file(store / 'exit-queued')  # The exit is the first item after the last check.

    original_exited = control.Service.child_exited

    def exited(service, job_id, code):
        original_exited(service, job_id, code)
        (store / 'exit-seen').touch()

    if mode == 'clear-inheritable-error':
        original_close = control.WindowsJob.close

        def fail_clear(self):
            raise OSError('injected handle inheritance reset failure')

        def observed_close(self):
            original_close(self)
            (store / 'job-closed').touch()

        control.WindowsJob.clear_inheritable = fail_clear
        control.WindowsJob.close = observed_close

    control.private_notifications = notifications
    control.Queue = NoticeQueue
    control.Service.child_exited = exited
    control.subprocess.Popen = spawn
    control.Child.send = send
    control.Service.tick = tick
    job_store.Job.event = event
    job_store.publish = publish
    return stdio.main(['--job-store', str(store), *extra])


if __name__ == '__main__':
    command, mode, path, *extra = sys.argv[1:]
    code = child(mode, Path(path)) if command == 'child' else serve(mode, Path(path), extra)
    raise SystemExit(code)
