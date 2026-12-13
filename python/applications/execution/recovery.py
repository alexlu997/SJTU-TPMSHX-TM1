"""Associate a native run with its input, checkpoints, runtime and results."""
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from tm1.run_control.cancellation import CancelledError
from tm1.run_control.diagnostics import diagnostic_record, record_value
from tm1.data_types.compute_config import ComputeConfig
from tm1.run_control.module_ports import RunControl
from tm1.run_control.paused_run import PausedRun
from tm1.data_types.portable_data import mutable_data
from tm1.data_types.solver_checkpoint import SolverCheckpoint
from tm1.file_io.case_io import save_case
from tm1.file_io.file_set import staged_files
from tm1.file_io.file_snapshot import retain_runtime
from tm1.file_io.metrics_io import save_metrics
from tm1.file_io.output_lock import hold_output_dir, OutputDirectoryBusy, SavedRunDirectory
from tm1.file_io.result_io import save_result
from tm1.file_io.solver_checkpoint_io import (
    load_checkpoint_case, load_solver_checkpoint, save_solver_checkpoint,
)
from tm1.file_io.text_file import read_json, write_text
from tm1.preprocess.api import prepare_case
from tm1.solvers.api import run_case
from tm1.compute import compute


def read_run_header(path):
    """Read the run identity and state before opening any companion file."""
    record = read_json(path)
    if path.name != 'run.json' or not isinstance(record, dict) or record.get('format') != 'native_run_v1':
        raise ValueError('unsupported saved run format')
    return record


def check_run_case(record, case_id):
    if record.get('case_id') != case_id:
        raise ValueError('saved run and prepared-case identity differ')


def read_run_checkpoint(path):
    """Read a project checkpoint and its local prepared input after relocation."""
    path = Path(path).resolve(strict=True)
    if path.name != 'checkpoint.h5':
        raise ValueError('select checkpoint.h5 from a saved run directory')
    record = read_run_header(path.parent / 'run.json')
    saved = load_solver_checkpoint(path)
    case = load_checkpoint_case(saved, case_file=path.parent / 'case.h5')
    check_run_case(record, case.case_id)
    expected = f"full_{case.grid['dimension']}d_continuation_v1"
    if saved.state_format != expected:
        raise ValueError('saved run and checkpoint dimensions differ')
    return saved, case, record


def compute_run(config, directory, *, checkpoint_interval_s, case_id=None,
                control=RunControl(), progress_cb=None, pause_check=None, gui_provenance=None, context=None):
    """Start a native calculation in a new directory and save safe boundaries."""
    control.check_cancelled()
    return _execute(config, directory, checkpoint_interval_s=checkpoint_interval_s,
        case_id=case_id or str(uuid4()), control=control, progress_cb=progress_cb,
        pause_check=pause_check, gui_provenance=gui_provenance, context=context)


def compute_prepared_run(case, directory, *, checkpoint_interval_s,
                         control=RunControl(), progress_cb=None, pause_check=None, evaluate=None,
                         mid_solve_checkpoint=True):
    """Save and solve the supplied prepared input without preparing it again."""
    control.check_cancelled()
    config = ComputeConfig.from_dict(mutable_data(case.config_snapshot), prepared_grid=True)
    return _execute(config, directory, checkpoint_interval_s=checkpoint_interval_s,
        case_id=case.case_id, control=control, progress_cb=progress_cb,
        pause_check=pause_check, gui_provenance=None, saved_case=case, evaluate=evaluate,
        mid_solve_checkpoint=mid_solve_checkpoint)


def resume_run(checkpoint_file, directory, *, checkpoint_interval_s=None, resumed_from=None,
               control=RunControl(), progress_cb=None, pause_check=None, evaluate=None, context=None):
    """Continue the saved input in a new directory; retain the source run."""
    control.check_cancelled()
    saved, case, record = read_run_checkpoint(checkpoint_file)
    config = ComputeConfig.from_dict(mutable_data(case.config_snapshot), prepared_grid=True)
    return resume_loaded_run(checkpoint_file, saved, case, config, directory,
        checkpoint_interval_s=record['checkpoint_interval_s'] if checkpoint_interval_s is None else checkpoint_interval_s,
        gui_provenance=record.get('gui_provenance'), resumed_from=resumed_from, context=context,
        control=control, progress_cb=progress_cb, pause_check=pause_check, evaluate=evaluate)


def resume_loaded_run(checkpoint_file, saved, case, config, directory, *, checkpoint_interval_s,
                      gui_provenance, control, progress_cb, pause_check, evaluate=None,
                      resumed_from=None, context=None):
    """Use the checkpoint and configuration already read from the selected run."""
    control.check_cancelled()
    return _execute(config, directory, checkpoint_interval_s=checkpoint_interval_s,
        case_id=case.case_id, control=control, progress_cb=progress_cb,
        pause_check=pause_check, gui_provenance=gui_provenance,
        saved_case=case, saved_state=saved.native_state,
        resumed_from=str(Path(resumed_from or checkpoint_file).resolve()), evaluate=evaluate, context=context)


def _execute(config, directory, *, checkpoint_interval_s, case_id, control, progress_cb,
             pause_check, gui_provenance, saved_case=None, saved_state=None, resumed_from=None, evaluate=None,
             context=None, mid_solve_checkpoint=True):
    if type(mid_solve_checkpoint) is not bool:
        raise ValueError('mid_solve_checkpoint must be a boolean')
    if not mid_solve_checkpoint and saved_state is not None:
        raise ValueError('resumed runs require mid_solve_checkpoint=True')
    if (isinstance(checkpoint_interval_s, bool) or not math.isfinite(checkpoint_interval_s)
            or checkpoint_interval_s <= 0.):
        raise ValueError('checkpoint interval must be finite and positive')
    from tm1.run_control.module_ports import resolve_control
    control = resolve_control(control)
    library = Path(control.native_library)
    if not library.is_absolute():
        raise ValueError('saved runs require an absolute native library path')
    library = library.resolve(strict=True)
    config.validate()
    directory = Path(directory).resolve()
    _make_output(directory, new=True)
    with ExitStack() as direct:
        if context is None:
            direct.enter_context(hold_output_dir(directory, new=True))
        else:
            context.lock_output(directory, new=True)
        extra = {} if mid_solve_checkpoint else {'mid_solve_checkpoint': False}
        return _execute_locked(config, directory, checkpoint_interval_s, case_id, control, progress_cb,
                               pause_check, gui_provenance, saved_case, saved_state, resumed_from, evaluate, library,
                               **extra)


def _make_output(directory, *, new):
    try:
        directory.mkdir(parents=True, exist_ok=not new)
    except FileExistsError as error:
        raise OutputDirectoryBusy(f'output directory is in use: {directory}') from error


def _execute_locked(config, directory, checkpoint_interval_s, case_id, control, progress_cb,
                    pause_check, gui_provenance, saved_case, saved_state, resumed_from, evaluate, library,
                    *, mid_solve_checkpoint=True):
    checkpoint_file = directory / 'checkpoint.h5'
    recorded_interval = checkpoint_interval_s if mid_solve_checkpoint else None
    record = dict(format='native_run_v1', run_id=str(uuid4()), case_id=case_id,
        created_utc=datetime.now(timezone.utc).isoformat(), state='running',
        checkpoint_interval_s=recorded_interval, checkpoint_count=0,
        checkpoint_seconds=0., checkpoint_build=None, resumed_from=resumed_from,
        native_source=str(library), native_file='runtime/' + library.name,
        gui_provenance=gui_provenance, requested_cpu_threads=control.cpu_threads)

    def publish_status(state, **changes):
        record.update(state=state, updated_utc=datetime.now(timezone.utc).isoformat(), **changes)
        write_text(directory / 'run.json', json.dumps(record_value(record), ensure_ascii=False, allow_nan=False, indent=2) + '\n')

    next_save = 0.
    completed_result = None

    def prepare(config, *, case_id):
        case = saved_case if saved_case is not None else prepare_case(config, case_id=case_id)
        if case.metadata.get('mode', 'full') != 'full':
            raise ValueError('saved runs require the full solver')
        save_case(case, directory / 'case.yaml')
        return case

    def due():
        return (pause_check is not None and pause_check()) or perf_counter() >= next_save

    def solve(case, solver_control):
        nonlocal completed_result
        def checkpoint(state):
            nonlocal next_save
            solver_control.check_cancelled()
            started = perf_counter()
            saved = SolverCheckpoint(str(directory / 'case.h5'), case.case_id, case.model_refs,
                state, f"full_{case.grid['dimension']}d_continuation_v1")
            # The checkpoint stores numerical controls resolved by the native owner.
            controls = {name.removeprefix('control.'): value if isinstance(value, str) else value.item()
                        for name, value in state.items() if name.startswith('control.') and
                        (isinstance(value, str) or value.size == 1)}
            save_solver_checkpoint(saved, checkpoint_file)
            if controls:
                record['effective_settings'] = dict(version='effective_settings_v1',
                    route=f"full_{case.grid['dimension']}d", status='partial', checkpoint_controls=controls,
                    main_thermal=None, reason='completed_thermal_report_unavailable')
            record.update(checkpoint_count=record['checkpoint_count'] + 1,
                checkpoint_seconds=record['checkpoint_seconds'] + perf_counter() - started,
                checkpoint_build=state['build'], checkpoint_phase=int(state['state.phase'][0]))
            next_save = perf_counter() + checkpoint_interval_s
            publish_status('running')
            solver_control.check_cancelled()
            if pause_check is not None and pause_check():
                raise PausedRun(checkpoint_file)
        if mid_solve_checkpoint:
            completed_result = run_case(case, solver_control, resume_state=saved_state,
                                        checkpoint=checkpoint, checkpoint_due=due)
        else:
            solver_control.check_cancelled()
            if pause_check is not None and pause_check():
                raise PausedRun(directory / 'case.h5')
            completed_result = run_case(case, solver_control, resume_state=None,
                                        checkpoint=None, checkpoint_due=None)
        settings = completed_result.metadata.get('effective_settings')
        if settings is not None:
            record['effective_settings'] = settings
        return completed_result

    try:
        publish_status('running')
        runtime = directory / 'runtime'
        runtime.mkdir()
        retained = runtime / library.name
        runtime_file = retain_runtime(library, retained)
        record['execution_library'] = str(runtime_file)
        runtime_control = replace(control, native_library=str(runtime_file))
        case, result, performance = compute(config, case_id=case_id, control=runtime_control,
            progress_cb=progress_cb, prepare=prepare, solve=solve, evaluate=evaluate)
        recovery = dict(directory=str(directory),
            checkpoint_file=str(checkpoint_file) if mid_solve_checkpoint else None,
            native_library=str(retained), resumed_from=resumed_from,
            checkpoint_interval_s=recorded_interval,
            checkpoint_count=record['checkpoint_count'], checkpoint_seconds=record['checkpoint_seconds'])
        result = replace(result, metadata={**result.metadata, 'recovery': recovery})
        with staged_files([directory / 'results.h5', directory / 'metrics.json']) as stage:
            save_result(result, stage / 'results.h5')
            save_metrics(performance, stage / 'metrics.json')
        publish_status('completed', result_id=result.result_id,
                       converged=bool(result.run_status['converged']))
        return case, result, performance
    except BaseException as error:
        if completed_result is not None and not (directory / 'results.h5').exists():
            try:
                save_result(completed_result, directory / 'failed-result.h5')
                record['failed_result_file'] = 'failed-result.h5'
            except Exception as save_error:
                error.add_note(f'Could not save the completed solver fields: {save_error}')
        state = ('paused' if isinstance(error, PausedRun) else
                 'cancelled' if isinstance(error, CancelledError) else 'failed')
        try:
            description = dict(type=type(error).__name__, message=str(error), notes=getattr(error, '__notes__', []))
            diagnostic = getattr(error, 'diagnostic', None)
            if diagnostic is None:
                code = {'paused': 'run.paused', 'cancelled': 'run.cancelled', 'failed': 'internal.error'}[state]
                diagnostic = diagnostic_record(code, str(error), dict(type=description['type'], notes=description['notes']))
            if 'effective_settings' not in record:
                record['effective_settings'] = getattr(error, 'effective_settings', None)
                if record['effective_settings'] is None:
                    record['effective_settings_status'] = 'no_completed_thermal_settings'
            publish_status(state, error=description, diagnostic=diagnostic)
        except Exception as save_error:
            error.add_note(f'Could not record run status: {save_error}')
        raise


RUN_FILES = {'case_manifest': 'case.yaml', 'case': 'case.h5', 'result': 'results.h5', 'metrics': 'metrics.json',
             'run': 'run.json', 'checkpoint': 'checkpoint.h5', 'failed_result': 'failed-result.h5'}
CORE_METRICS = ('Q', 'dP_A', 'dP_B', 'T_out_A', 'T_out_B')


def _run_outputs(context, roles):
    directory = context.output_directory
    if directory is None:
        return {}
    return {role: str(directory / RUN_FILES[role]) for role in roles if (directory / RUN_FILES[role]).is_file()}


def full(args, context):
    return _run_route(args, context, resume=False)


def resume(args, context):
    return _run_route(args, context, resume=True)


def _run_route(args, context, *, resume):
    directory = Path(args['output_dir']).resolve()
    emit = context.emit
    progress = (lambda percent: emit('progress', dict(percent=percent))) if emit else None
    options = dict(control=context.control, progress_cb=progress, pause_check=context.pause_check,
                   checkpoint_interval_s=args.get('checkpoint_interval_s'), context=context)
    try:
        context.control.check_cancelled()
        if resume:
            _, result, performance = resume_run(Path(args['checkpoint_file']), directory,
                                               resumed_from=args.get('resumed_from'), **options)
        else:
            try:
                config = ComputeConfig.from_dict(args['config'])
            except ValueError as error:
                if not hasattr(error, 'diagnostic'):
                    error.diagnostic = diagnostic_record('input.invalid', str(error), {})
                raise
            case_id = args.get('case_id')
            if options['checkpoint_interval_s'] is not None:
                _, result, performance = compute_run(config, directory, case_id=case_id,
                    gui_provenance=args.get('gui_provenance'), **options)
            else:
                from tm1.compute import compute as plain_compute
                _make_output(directory, new=not context.cli)
                context.lock_output(directory, new=not context.cli)
                case, result, performance = plain_compute(config, case_id=case_id, control=context.control,
                                                         progress_cb=progress)
                names = ('case.h5', 'case.yaml', 'results.h5', 'metrics.json')
                with staged_files([directory / name for name in names]) as stage:
                    save_case(case, stage / 'case.yaml')
                    save_result(result, stage / 'results.h5')
                    save_metrics(performance, stage / 'metrics.json')
        context.control.check_cancelled()
        summary = dict(converged=bool(result.run_status['converged']),
                       missing_metrics=[name for name in CORE_METRICS if performance.metrics[name].status != 'available'],
                       design=performance.qualification.get('design', {}).get('status', 'unverified'))
        if emit:
            for message in result.metadata['diagnostics']['warnings_list']:
                emit('warning', dict(code=None, message=message, details={}))
        return dict(state='completed', outputs=_run_outputs(context, RUN_FILES), summary=summary, error=None)
    except (PausedRun, CancelledError) as error:
        context.cause = error
        return dict(state='paused' if isinstance(error, PausedRun) else 'cancelled',
                    outputs=_run_outputs(context, RUN_FILES), summary={}, error=None)
    except Exception as error:
        context.cause = error
        if isinstance(error, (OutputDirectoryBusy, SavedRunDirectory)):
            diagnostic = dict(code='job.output_exists', message=str(error), details={})
        elif hasattr(error, 'diagnostic'):
            diagnostic = error.diagnostic
        else:
            diagnostic = dict(code='internal.error', message=str(error),
                              details=dict(type=type(error).__name__, notes=getattr(error, '__notes__', [])))
        return dict(state='failed', outputs=_run_outputs(context, ('run', 'failed_result')), summary={}, error=diagnostic)


def read_run_record(path):
    """Read the owner files. Take checkpoint identity and phase from its saved bytes."""
    from tm1.file_io.case_io import load_case
    path = Path(path)
    if path.name == 'checkpoint.h5':
        saved, case, record = read_run_checkpoint(path)
        changing = dict(status='not_recorded', reason='changes after each save; not in the checkpoint')
        fields = {key: changing for key in ('checkpoint_count', 'checkpoint_seconds', 'state', 'result_id', 'converged')}
        refs = [dict(name=ref.name, version=ref.version, applicability=ref.applicability,
                     parameters=mutable_data(ref.parameters)) for ref in saved.model_refs]
        fields.update(checkpoint_build=saved.native_state['build'], checkpoint_phase=int(saved.native_state['state.phase'][0]),
                      state_format=saved.state_format, model_refs=refs)
    else:
        record = read_run_header(path)
        manifest = path.parent / 'case.yaml'
        case = load_case(manifest) if manifest.is_file() else None
        if case is not None:
            check_run_case(record, case.case_id)
        fields = {key: record[key] for key in ('checkpoint_count', 'checkpoint_seconds', 'checkpoint_build',
                  'checkpoint_phase', 'state', 'result_id', 'converged') if key in record}
    for key in ('format', 'run_id', 'created_utc', 'checkpoint_interval_s', 'resumed_from', 'native_source',
                'native_file', 'gui_provenance', 'requested_cpu_threads', 'case_id'):
        if key in record:
            fields[key] = record[key]
    if case is not None:
        fields.update(dimension=case.grid['dimension'], config_snapshot=mutable_data(case.config_snapshot))
    return record, fields
