"""Run a saved study through the same route as a worker job."""
from contextlib import ExitStack
import signal
import threading

from tm1.applications.cli.cli_options import run_control_from_args
from tm1.applications.optimization.cli import parse_args
from tm1.applications.protocol.catalog import Catalog
from tm1.applications.worker.job_child import RouteContext


def run(argv=None) -> int:
    args = parse_args(argv)
    control = run_control_from_args(args)
    if args.input.name == 'optimization.json':
        route, key = 'optimization.resume', 'checkpoint_file'
    else:
        route, key = 'optimization.repeat', 'input_file'
    values = {key: str(args.input), 'output_dir': str(args.output)}
    if args.workers is not None:
        values['workers'] = args.workers
    catalog = Catalog()
    catalog.validate(route, 'args', values)
    pause = threading.Event()

    def request_pause(signum, frame):
        pause.set()
        print('Pause requested; waiting for a saved search boundary.', flush=True)

    previous = signal.signal(signal.SIGINT, request_pause)
    try:
        with ExitStack() as stack:
            context = RouteContext(control, pause.is_set, None, stack, cli=True)
            outcome = catalog.handler(route)(values, context)
            if context.cause is not None:
                raise context.cause
    finally:
        signal.signal(signal.SIGINT, previous)
    state = outcome['state']
    if state == 'cancelled':
        return 130
    if state == 'paused':
        print(f"paused = {outcome['outputs']['report']}")
        return 3
    print(f"status = {state}")
    if state == 'failed':
        print(f"reason = {outcome['error']['details']['reason']}")
        return 2
    return 0
