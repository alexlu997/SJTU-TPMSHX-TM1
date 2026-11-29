"""Independent prepare/solve/postprocess file stages and their composition."""
import argparse
from contextlib import contextmanager, ExitStack
from pathlib import Path
import signal
import threading

from tm1.file_io.output_lock import check_saved_run, OutputDirectoryBusy, SavedRunDirectory
from tm1.run_control.cancellation import CancelledError
from tm1.run_control.paused_run import PausedRun
from tm1.applications.cli.cli_options import add_run_control_arguments, run_control_from_args


def _check_input_outputs(parser, args):
    inputs, outputs = [args.input], [args.output]
    if args.stage == 'prepare' and args.output.suffix in ('.yaml', '.yml'):
        outputs.append(args.output.with_suffix('.h5'))
    elif args.stage == 'solve' and args.input.suffix != '.h5':
        from tm1.file_io.case_io import _read_case_manifest
        inputs.append(args.input.parent / _read_case_manifest(args.input)['hdf5'])
    elif args.stage in ('run', 'resume'):
        outputs = [args.output / name for name in
                   ('case.h5', 'case.yaml', 'results.h5', 'metrics.json', 'checkpoint.h5', 'run.json')]
        if args.stage == 'resume':
            inputs += [args.input.parent / name for name in ('case.h5', 'run.json')]
    source_paths = {path.resolve() for path in inputs}
    for output in outputs:
        if output.resolve() in source_paths:
            parser.error(f'output overlaps input: {output}')
    try:
        for parent in {path.parent.resolve() for path in outputs}:
            check_saved_run(parent)
    except SavedRunDirectory as error:
        parser.error(str(error))


@contextmanager
def _pause_on_interrupt():
    pause = threading.Event()

    def request_pause(signum, frame):
        pause.set()
        print('Pause requested; waiting for a saved solver boundary.', flush=True)

    previous = signal.signal(signal.SIGINT, request_pause)
    try:
        yield pause.is_set
    finally:
        signal.signal(signal.SIGINT, previous)


def _run(args, control, parser):
    from tm1.applications.protocol.catalog import Catalog
    from tm1.applications.worker.job_child import RouteContext
    from tm1.file_io.config_io import load_config
    route = 'run.resume' if args.stage == 'resume' else 'run.full'
    values = dict(output_dir=str(args.output))
    if args.stage == 'resume':
        values['checkpoint_file'] = str(args.input)
    else:
        values.update(config=load_config(args.input).to_dict(), case_id=args.case_id)
    if args.checkpoint_interval is not None:
        values['checkpoint_interval_s'] = args.checkpoint_interval
    catalog = Catalog()
    catalog.validate(route, 'args', values)
    with ExitStack() as stack:
        recoverable = args.stage == 'resume' or args.checkpoint_interval is not None
        pause = stack.enter_context(_pause_on_interrupt()) if recoverable else None
        context = RouteContext(control, pause, None, stack, cli=True)
        outcome = catalog.handler(route)(values, context)
        if outcome['state'] == 'failed':
            if isinstance(context.cause, (OutputDirectoryBusy, SavedRunDirectory)):
                parser.error(str(context.cause))
            raise context.cause
        if outcome['state'] == 'paused':
            print(f'paused = {context.cause.checkpoint_file}')
            return 3
        if outcome['state'] == 'cancelled':
            return 130
        summary = outcome['summary']
        print('design = ' + summary['design'])
        return 0 if summary['converged'] and not summary['missing_metrics'] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(prog='main.py')
    commands = parser.add_subparsers(dest='stage', required=True)
    for stage in ('prepare', 'solve', 'postprocess', 'run', 'resume'):
        command = commands.add_parser(stage)
        command.add_argument('input', type=Path)
        command.add_argument('output', type=Path)
        if stage in ('prepare', 'run'):
            command.add_argument('--case-id', required=True)
        if stage in ('solve', 'run', 'resume'):
            add_run_control_arguments(command)
        if stage in ('run', 'resume'):
            command.add_argument('--checkpoint-interval', type=float, required=stage == 'resume',
                metavar='SECONDS', help='save native solver state at safe boundaries; Ctrl+C pauses the run')
        if stage == 'resume':
            command.set_defaults(backend='cpp')
    args = parser.parse_args(argv)
    _check_input_outputs(parser, args)
    control = run_control_from_args(args) if args.stage in ('solve', 'run', 'resume') else None
    try:
        if args.stage == 'prepare':
            from tm1.file_io.config_io import load_config
            from tm1.file_io.case_io import save_case
            from tm1.preprocess.api import prepare_case
            save_case(prepare_case(load_config(args.input), case_id=args.case_id), args.output)
            return 0
        if args.stage == 'solve':
            from tm1.file_io.case_io import load_case
            from tm1.file_io.result_io import save_result
            from tm1.solvers.api import run_case
            result = run_case(load_case(args.input), control=control)
            save_result(result, args.output)
            return 0 if result.run_status['converged'] else 2
        if args.stage == 'postprocess':
            from tm1.file_io.result_io import load_result
            from tm1.file_io.metrics_io import save_metrics
            from tm1.postprocess.api import evaluate
            result = load_result(args.input)
            performance = evaluate(result)
            save_metrics(performance, args.output)
            print('design = ' + performance.qualification.get('design', {}).get('status', 'unverified'))
            required = ('Q', 'dP_A', 'dP_B', 'T_out_A', 'T_out_B')
            return 0 if all(performance.metrics[key].status == 'available' for key in required) else 2
        return _run(args, control, parser)
    except PausedRun as paused:
        print(f'paused = {paused.checkpoint_file}')
        return 3
    except CancelledError:
        return 130
