"""Inputs, recovery, and archived designs for a continuous-field study."""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic

import numpy as np

from tm1.data_types.compute_config import ComputeConfig, ZoneInputConfig, validate_air_inlet_pressure
from tm1.file_io.text_file import read_json, write_text
from tm1.run_control.cancellation import CancelledError
from tm1.run_control.paused_run import PausedRun


_INLET_TEMPERATURE_ERROR = '工况 {} 的 A 侧入口温度必须高于 B 侧，且两侧温度均须为有限值'


def positive_number(value, label):
    try:
        result = float(value)
    except (ValueError, TypeError):
        raise ValueError(f'{label}: enter a finite positive number') from None
    if not np.isfinite(result) or result <= 0:
        raise ValueError(f'{label}: enter a finite positive number')
    return result


def validate_condition_table(payload):
    from .multi_condition import validate_inlet_temperatures

    keys = {'condition_id'} | {f'{name}_{side}_{unit}' for side in 'AB'
        for name, unit in (('T_in', 'K'), ('P_in', 'Pa'), ('mass_flow', 'kg_s'))}
    if not isinstance(payload, dict) or set(payload) not in ({'conditions'}, {'conditions', 'mass_requirements'}):
        raise ValueError('Condition JSON needs conditions and optional mass_requirements')
    rows = payload['conditions']
    if not isinstance(rows, list) or not rows:
        raise ValueError('Condition JSON requires a nonempty conditions list')
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != keys:
            raise ValueError('Each condition requires condition_id and A/B T_in_K, P_in_Pa, mass_flow_kg_s')
        name = row['condition_id']
        if not isinstance(name, str) or not name.strip() or name in ids:
            raise ValueError('Condition IDs must be unique nonempty strings')
        ids.add(name)
        for key in keys - {'condition_id'}:
            if type(row[key]) not in (int, float):
                raise ValueError(f'{name}: {key} must be a positive number')
            positive_number(row[key], f'{name}: {key}')
        validate_inlet_temperatures(name, row['T_in_A_K'], row['T_in_B_K'], error_text=_INLET_TEMPERATURE_ERROR)
    if 'mass_requirements' in payload:
        from tm1.applications.optimization.mass_design import validate_mass_requirements
        validate_mass_requirements(payload['mass_requirements'], ids)
    return deepcopy(rows)


def validate_condition_air_pressures(rows, fluid_a, fluid_b, *, error_text=None):
    """Reject BO condition rows whose ideal-gas air inlet pressure is at or above the limit."""
    kwargs = {} if error_text is None else {'error_text': error_text}
    fluids = {'A': fluid_a, 'B': fluid_b}
    for row in rows:
        for side in 'AB':
            if fluids[side] == 'air':
                validate_air_inlet_pressure(
                    row[f'P_in_{side}_Pa'], side=side, field=f'fluid_{side}.P_in_Pa', **kwargs)


def _validate_condition_air_pressures(config, rows):
    validate_condition_air_pressures(rows, config.fluid_A.type, config.fluid_B.type)


def condition_inputs(cfg, rows):
    """Build the condition inputs from the case and its mass flow rates."""
    if rows:
        _validate_condition_air_pressures(cfg, rows)
        return [(row['condition_id'], replace(cfg, **{
            f'fluid_{side}': replace(getattr(cfg, f'fluid_{side}'),
                T_in_K=row[f'T_in_{side}_K'], P_in_Pa=row[f'P_in_{side}_Pa'], mass_flow_kg_s=None)
            for side in 'AB'}), row['mass_flow_A_kg_s'], row['mass_flow_B_kg_s']) for row in rows]
    from tm1.preprocess.api import prepare_case
    from tm1.preprocess.inlet_flow import total_inlet_mass_capacity
    case = prepare_case(cfg, case_id='gui-current-condition')
    from tm1.data_types.portable_data import mutable_data
    cfg = ComputeConfig.from_dict(mutable_data(case.config_snapshot))
    flows = [total_inlet_mass_capacity(case.design_fields, case.parameters, case.grid, side)
             * getattr(cfg, f'fluid_{side}').u_mps for side in 'AB']
    return [('current', cfg, *flows)]


def study_arguments(config, rows, field_spec, method, n_init, n_iter, q_batch, seed, mass_requirements,
                    **corner_policy):
    """Make a portable submission from the settings on the study page."""
    from .multi_condition import low_re_corner_settings, validate_inlet_temperatures

    if rows is None:
        config.validate()
        validate_inlet_temperatures('当前', config.fluid_A.T_in_K, config.fluid_B.T_in_K,
                                    error_text=_INLET_TEMPERATURE_ERROR)
    else:
        rows = validate_condition_table({'conditions': rows})
        _validate_condition_air_pressures(config, rows)
    if mass_requirements is not None:
        from .mass_design import validate_mass_requirements
        ids = [row['condition_id'] for row in rows] if rows else ['current']
        mass_requirements = validate_mass_requirements(mass_requirements, ids)
        if method not in ('qlognei', 'sobol'):
            raise ValueError('芯体减重请选择 qLogNEI 或 Sobol；导入的性能要求始终有效')
    elif method == 'qlognei':
        raise ValueError('请先导入含 mass_requirements 的工况 JSON，给出密度和每个工况的性能限值')
    policy = low_re_corner_settings(**corner_policy)
    return dict(config=config.to_dict(), conditions=rows, field_spec=deepcopy(field_spec), method=method, **policy,
                n_init=n_init, n_iter=n_iter, q_batch=q_batch, seed=seed, mass_requirements=mass_requirements)


def parametric_study_arguments(
    config,
    rows,
    parametric_space,
    parametric_requirements,
    method,
    n_init,
    n_iter,
    q_batch,
    seed,
    **policy_and_options,
):
    """Make a portable optimization_parametric_v1 submission from validated study settings."""
    from tm1.postprocess.verification_policy import (
        PARAMETRIC_MAX_LOW_RE_HEAT_SHARE,
        validate_parametric_research_policy,
    )
    from .multi_condition import validate_inlet_temperatures
    from .parametric_objectives import validate_parametric_requirements
    from .parametric_space import PARAMETRIC_SPACE_FORMAT

    if config.zones.enabled:
        raise ValueError('parametric_v1 requires uniform cell geometry (zones disabled)')
    if rows is None:
        config.validate()
        validate_inlet_temperatures('当前', config.fluid_A.T_in_K, config.fluid_B.T_in_K,
                                    error_text=_INLET_TEMPERATURE_ERROR)
        ids = ['current']
    else:
        rows = validate_condition_table({'conditions': rows})
        if len(rows) > 4:
            raise ValueError('parametric_v1 requires 1 to 4 operating conditions')
        _validate_condition_air_pressures(config, rows)
        ids = [row['condition_id'] for row in rows]

    req = validate_parametric_requirements(parametric_requirements, ids)
    mode = req['objective_mode']
    if mode == 'pareto_q_dp' and method not in ('qlognehvi', 'sobol'):
        raise ValueError('pareto_q_dp requires method="qlognehvi" or "sobol"')
    if mode in ('min_mass', 'min_volume') and method not in ('qlognei', 'sobol'):
        raise ValueError(f'{mode} requires method="qlognei" or "sobol"')

    options = dict(policy_and_options)
    allow_low_re_corners = options.pop('allow_low_re_corners', False)
    max_low_re_heat_share = options.pop('max_low_re_heat_share', PARAMETRIC_MAX_LOW_RE_HEAT_SHARE)
    allow_df_speed_admission = options.pop('allow_df_speed_admission', False)
    allow_calibration_transfer = options.pop('allow_calibration_transfer', None)
    allow_nu_re_extrapolation = options.pop('allow_nu_re_extrapolation', False)
    raw_fine_check = options.pop('fine_check', None)
    eff_transfer = (config.df_mode == 'experimental') if allow_calibration_transfer is None else allow_calibration_transfer
    policy = validate_parametric_research_policy(
        allow_low_re_corners,
        max_low_re_heat_share,
        allow_nu_re_extrapolation=allow_nu_re_extrapolation,
        allow_df_speed_admission=allow_df_speed_admission,
        allow_calibration_transfer=eff_transfer,
    )
    space_copy = deepcopy(dict(parametric_space))
    if space_copy.get('format') not in (None, PARAMETRIC_SPACE_FORMAT):
        raise ValueError(f'unsupported parametric_space format: {space_copy.get("format")!r}')
    space_copy.pop('format', None)

    args = dict(
        format='optimization_parametric_v1',
        config=config.to_dict(),
        conditions=rows,
        parametric_space=space_copy,
        parametric_requirements=req,
        method=method,
        n_init=n_init,
        n_iter=n_iter,
        q_batch=q_batch,
        seed=seed,
        **policy,
    )
    if raw_fine_check is not None:
        from .parametric_fine_check import normalize_fine_check_config
        args['fine_check'] = normalize_fine_check_config(raw_fine_check)
    if options:
        raise ValueError(f'unsupported parametric study options: {sorted(options)}')
    return args


class LiveReports:
    """Publish immutable reports and the samples that refer to them."""

    def __init__(self, job_directory, emit):
        self.directory = job_directory / 'live'
        self.directory.mkdir()
        self.emit = emit
        self.revision = 0
        self.written = 0.
        self.stage = None
        self.summary = {}
        self._lock = Lock()
        self._timer_stop = None
        self._pending = None
        self._error = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        with self._lock:
            self._cancel_pending()
            if self._error is not None and exc is not self._error:
                if exc is None:
                    raise self._error
                exc.add_note(f'Could not publish the live report: {self._error!r}')

    def _cancel_pending(self):
        if self._timer_stop is not None:
            self._timer_stop.set()
            self._timer_stop = None
            self._pending = None

    def __call__(self, update):
        with self._lock:
            if self._error is not None:
                raise self._error
            deadline = self.written + 1
            if update['report']['stage'] != self.stage or monotonic() >= deadline:
                self._cancel_pending()
                self._write_report(update)
            else:
                # The optimizer gives each callback its own report and condition rows.
                self._pending = update
                if self._timer_stop is None:
                    self._timer_stop = Event()
                    Thread(target=self._publish_pending, args=(self._timer_stop, deadline)).start()
            self._send_update(update)

    def _publish_pending(self, stop, deadline):
        # A timed wait can end before the monotonic deadline on Windows.
        while (remaining := deadline - monotonic()) > 0:
            if stop.wait(remaining):
                return
        with self._lock:
            if self._timer_stop is not stop:
                return
            update = self._pending
            self._timer_stop = self._pending = None
            try:
                self._write_report(update)
                self._send_update(update)
            except Exception as error:
                # Report a timed write failure through the route on its next callback or exit.
                self._error = error

    def _write_report(self, update):
        report, conditions = update['report'], update['conditions']
        revision = self.revision + 1
        name = f'report-{revision}.json'
        write_text(self.directory / name, json.dumps(report, ensure_ascii=False, allow_nan=False,
                                                    separators=(',', ':')))
        self.revision = revision
        self.stage, self.written = report['stage'], monotonic()
        failed_rows = [row for row in report['history'] if row['status'] == 'failed']
        reasons = [row['reason'] for row in (*failed_rows, *conditions) if row.get('reason')]
        baseline = report.get('baseline')
        for row in ((baseline,) if isinstance(baseline, dict) else ()) + (report,):
            if row.get('reason'):
                reasons.append(row['reason'])
        self.summary = dict(n_evaluated=report['n_evaluated'], design_budget=report['design_budget'],
                            n_usable=report['n_usable'], n_failed=len(failed_rows),
                            n_pareto=len(report['pareto_indices']),
                            reasons=[reason[:240] for reason in list(dict.fromkeys(reasons))[-20:]],
                            report_rev=revision, report_file='live/' + name)
        for path in self.directory.glob('report-*.json'):
            if int(path.stem.removeprefix('report-')) < revision - 2:
                try:
                    path.unlink()
                except OSError:
                    # A reader on Windows can still hold an older report open.
                    pass

    def _send_update(self, update):
        conditions = update['conditions']
        priority = {'running': 0, 'computed': 0, 'failed': 1, 'cancelled': 1, 'paused': 1,
                    'not_run': 2, 'completed': 3}
        visible = sorted(conditions, key=lambda row: priority[row['status']])[:4]
        self.emit('update', dict(self.summary, stage=self.stage, elapsed_s=update['elapsed_s'], eta_s=update['eta_s'],
                                 conditions_total=len(conditions), conditions_visible=[
                                     dict(condition_id=row['condition_id'][:120], status=row['status'], stage=row['stage'])
                                     for row in visible]))


def _form_config(settings):
    from tm1.data_types.compute_config import _decode_canonical_settings
    return ComputeConfig(**_decode_canonical_settings(ComputeConfig, settings, prepared_grid=False))


def _study(config, conditions, *, control, **settings):
    fmt = settings.pop('format', None)
    has_continuous = 'field_spec' in settings or 'mass_requirements' in settings
    has_parametric = 'parametric_space' in settings or 'parametric_requirements' in settings
    if has_continuous and has_parametric:
        raise ValueError('optimization.study formats are mutually exclusive; do not mix field_spec and parametric_space')
    if fmt == 'optimization_parametric_v1':
        if has_continuous or not ('parametric_space' in settings and 'parametric_requirements' in settings):
            raise ValueError('optimization_parametric_v1 requires parametric_space and parametric_requirements only')
        from .parametric_optimizer import run_parametric_optimization

        space_spec = dict(settings.pop('parametric_space'))
        requirements = settings.pop('parametric_requirements')
        cfg_obj = _form_config(config)
        if cfg_obj.zones.enabled:
            raise ValueError('parametric_v1 requires uniform cell geometry (zones disabled)')
        inputs = condition_inputs(cfg_obj, conditions)
        control.check_cancelled()
        allowed_space = {
            'variables', 'bounds', 'port_template', 'arrangement',
            'min_cells_per_axis', 'min_port_width_m', 'initial_candidates',
        }
        extra_space = set(space_spec) - allowed_space
        if extra_space:
            raise ValueError(f'unsupported parametric_space keys: {sorted(extra_space)}')
        return run_parametric_optimization(
            inputs,
            parametric_requirements=requirements,
            control=control,
            **space_spec,
            **settings,
        )
    if fmt not in (None, 'optimization_v1') or has_parametric:
        raise ValueError(f'unsupported optimization study format: {fmt!r}')
    from .multi_condition_optimizer import run_multi_condition_optimization
    # The condition table supplies the inlet flows for each design.
    inputs = condition_inputs(_form_config(config), conditions)
    control.check_cancelled()
    return run_multi_condition_optimization(inputs, control=control, **settings)


def failed_outcome(code, error, **details):
    return dict(state='failed', outputs={}, summary={}, error=dict(code=code, message=str(error), details=details))


def _search(run, args, context):
    directory = Path(args['output_dir']).resolve()
    if directory.exists() and not context.cli:
        error = FileExistsError(f'The study output directory exists: {directory}')
        context.cause = error
        return failed_outcome('job.output_exists', error)

    def output_created(path):
        context.output_directory = path

    control = context.control
    updates = nullcontext()
    if context.job_directory is not None:
        updates = LiveReports(context.job_directory, context.emit)

        def progress(percent):
            context.emit('progress', dict(percent=percent))
            context.control.report_progress(percent)

        control = replace(control, progress=progress)
    try:
        try:
            with updates as update:
                control.check_cancelled()
                report = run(**args, control=control, pause_check=context.pause_check, on_update=update,
                             on_output_created=output_created)
        except (CancelledError, PausedRun) as stop:
            report = stopped_search(context.output_directory, stop)
        state = 'cancelled' if report is None else report['status']
        outcome = dict(state=state, outputs={}, summary={}, error=None)
        if state == 'failed':
            outcome = failed_outcome('optimization.failed', report['reason'], reason=report['reason'])
    except Exception as error:
        context.cause = error
        if isinstance(error, FileExistsError) and error.filename and Path(error.filename).resolve() == directory:
            return failed_outcome('job.output_exists', error)
        diagnostic = getattr(error, 'diagnostic', None)
        if diagnostic is not None:
            outcome = dict(state='failed', outputs={}, summary={}, error=diagnostic)
        else:
            outcome = failed_outcome('internal.error', error, type=type(error).__name__, notes=getattr(error, '__notes__', []))
    if context.output_directory is not None:
        outcome['outputs'] = {role: str(directory / name) for role, name in
                              [('input', 'optimization-input.json'), ('report', 'optimization.json')]
                              if (directory / name).is_file()}
    return outcome


def study(args, context):
    return _search(_study, args, context)


def _saved_study_format(path: Path) -> str:
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or not isinstance(data.get('format'), str):
        raise ValueError(f'saved optimization file lacks a valid format: {path.name}')
    return data['format']


def _resume(checkpoint_file, **kwargs):
    source = Path(checkpoint_file).resolve(strict=True)
    if source.name != 'optimization.json':
        raise ValueError('select optimization.json to continue a search')
    report_format = _saved_study_format(source)
    input_path = source.with_name('optimization-input.json')
    if input_path.is_file():
        input_format = _saved_study_format(input_path)
        if input_format != report_format:
            raise ValueError(
                f'saved search format mismatch: optimization.json={report_format!r} '
                f'vs optimization-input.json={input_format!r}'
            )
    if report_format == 'optimization_v1':
        from .multi_condition_optimizer import resume_multi_condition_optimization
        return resume_multi_condition_optimization(checkpoint_file=checkpoint_file, **kwargs)
    if report_format == 'optimization_parametric_v1':
        from .parametric_optimizer import resume_parametric_optimization
        return resume_parametric_optimization(checkpoint_file=checkpoint_file, **kwargs)
    raise ValueError(f'unsupported optimization study format: {report_format!r}')


def _repeat(input_file, **kwargs):
    source = Path(input_file).resolve(strict=True)
    if source.name != 'optimization-input.json':
        raise ValueError('select optimization-input.json to repeat a search')
    input_format = _saved_study_format(source)
    if input_format == 'optimization_v1':
        from .multi_condition_optimizer import repeat_multi_condition_optimization
        return repeat_multi_condition_optimization(input_file=input_file, **kwargs)
    if input_format == 'optimization_parametric_v1':
        from .parametric_optimizer import repeat_parametric_optimization
        return repeat_parametric_optimization(input_file=input_file, **kwargs)
    raise ValueError(f'unsupported optimization study format: {input_format!r}')


def resume(args, context):
    return _search(_resume, args, context)


def repeat(args, context):
    return _search(_repeat, args, context)


def fine_check(args, context):
    """Run an automatic or on-demand parametric fine-grid check as a cancelable worker job."""
    from .parametric_fine_check import (
        DEFAULT_K_FINE,
        DEFAULT_MAX_EXTRA_AFTER_FLIPS,
        FineCheckEvidenceError,
        StaleRecommendationError,
        run_automatic_fine_checks,
        verify_parametric_design,
    )
    from tm1.postprocess.verification_policy import FINE_METRIC_TOL

    study_dir = Path(args['study_dir']).resolve()
    out_raw = args.get('output_dir')
    target_dir = Path(out_raw).resolve() if out_raw is not None else study_dir
    if out_raw is not None and target_dir.exists() and not context.cli:
        error = FileExistsError(f'The fine-check output directory exists: {target_dir}')
        context.cause = error
        return failed_outcome('job.output_exists', error)

    mode = args.get('mode')
    design_index = args.get('design_index')
    if mode is None:
        mode = 'single' if design_index is not None else 'auto'
    if mode == 'single' and design_index is None:
        error = ValueError('optimization.fine_check mode="single" requires design_index')
        context.cause = error
        return failed_outcome('input.invalid', error)
    if mode == 'auto' and design_index is not None:
        error = ValueError('optimization.fine_check mode="auto" does not accept design_index')
        context.cause = error
        return failed_outcome('input.invalid', error)

    control = context.control
    if context.job_directory is not None and context.emit is not None:
        def progress(percent):
            context.emit('progress', dict(percent=percent))
            context.control.report_progress(percent)

        control = replace(control, progress=progress)

    try:
        control.check_cancelled()
        if mode == 'auto':
            fc_cfg = {
                'enabled': True,
                'k_fine': args.get('k_fine', DEFAULT_K_FINE),
                'max_extra_after_flips': args.get('max_extra_after_flips', DEFAULT_MAX_EXTRA_AFTER_FLIPS),
                'fine_grid': args.get('fine_grid'),
                'fine_fixed_port_x_cells': args.get('fine_fixed_port_x_cells'),
                'fine_metric_tol': args.get('fine_metric_tol', FINE_METRIC_TOL),
            }
            report = run_automatic_fine_checks(
                study_dir,
                output_dir=out_raw,
                fine_check=fc_cfg,
                control=control,
                workers=args.get('workers'),
            )
            outputs = {'report': str(target_dir / 'optimization.json')}
            summary = {
                'mode': 'auto',
                'verification_coverage': report.get('verification_coverage'),
                'recommendation_track': report.get('recommendation_track'),
                'recommendation_revision': report.get('recommendation_revision'),
                'recommended_indices': list(report.get('recommended_indices') or ()),
                'verified_pareto_indices': list(report.get('verified_pareto_indices') or ()),
            }
        else:
            report = verify_parametric_design(
                study_dir,
                design_index,
                output_dir=out_raw,
                fine_grid=args.get('fine_grid'),
                fine_fixed_port_x_cells=args.get('fine_fixed_port_x_cells'),
                fine_metric_tol=args.get('fine_metric_tol', FINE_METRIC_TOL),
                expected_revision=args.get('expected_revision'),
                control=control,
                workers=args.get('workers'),
            )
            fc_entry = (report.get('fine_checks') or {}).get(str(design_index), {})
            outputs = {'report': str(target_dir / 'optimization.json')}
            rec_rel = fc_entry.get('record_file')
            if isinstance(rec_rel, str) and (target_dir / rec_rel).is_file():
                outputs['fine_check'] = str(target_dir / rec_rel)
            summary = {
                'mode': 'single',
                'design_index': design_index,
                'point_verification_status': fc_entry.get('point_verification_status'),
                'verification_coverage': report.get('verification_coverage'),
                'recommendation_track': report.get('recommendation_track'),
                'recommendation_revision': report.get('recommendation_revision'),
                'recommended_indices': list(report.get('recommended_indices') or ()),
                'verified_pareto_indices': list(report.get('verified_pareto_indices') or ()),
            }
        return dict(state='completed', outputs=outputs, summary=summary, error=None)
    except CancelledError:
        return dict(state='cancelled', outputs={}, summary={}, error=None)
    except StaleRecommendationError as error:
        context.cause = error
        return failed_outcome('optimization.stale_recommendation', error)
    except FineCheckEvidenceError as error:
        context.cause = error
        return failed_outcome('optimization.corrupt_fine_evidence', error)
    except FileExistsError as error:
        context.cause = error
        return failed_outcome('job.output_exists', error)
    except Exception as error:
        context.cause = error
        diagnostic = getattr(error, 'diagnostic', None)
        if diagnostic is not None:
            return dict(state='failed', outputs={}, summary={}, error=diagnostic)
        return failed_outcome('internal.error', error, type=type(error).__name__, notes=getattr(error, '__notes__', []))


def stopped_search(output_dir, exc):
    """Return the saved record of a paused or cancelled search.

    A cancellation before the first save returns None. Raise ``exc`` again if the
    search could not save its record (the error is in a note). Raise ValueError if
    the record is missing for a pause or does not record the stop.
    """
    if getattr(exc, '__notes__', None):
        raise exc
    checkpoint = output_dir / 'optimization.json' if output_dir is not None else None
    if checkpoint is None or not checkpoint.exists():
        if isinstance(exc, CancelledError):
            return None
        raise ValueError('Paused search has no saved checkpoint') from exc
    with checkpoint.open(encoding='utf-8') as source:
        report = json.load(source)
    expected = 'paused' if isinstance(exc, PausedRun) else 'cancelled'
    if not isinstance(report, dict) or report.get('status') != expected:
        raise ValueError(f'Search checkpoint does not record {expected} status') from exc
    return report


def _load_parametric_design(
    directory: Path,
    report: dict,
    design_index: int,
    current_config,
    *,
    condition_id: str | None,
    grid: str | None,
):
    """Load one parametric design on an explicit condition and grid, clearing old form fields."""
    from tm1.data_types.numeric_inputs import reject_boolean
    from tm1.data_types.portable_data import mutable_data
    from tm1.file_io.case_io import load_case
    from tm1.preprocess.inlet_flow import total_inlet_mass_capacity
    from .parametric_fine_check import (
        audit_fine_check_evidence,
        build_fine_condition_configs,
        compute_parametric_recommendations,
        _reconstruct_space_and_policy,
    )

    # Validate current_config input, then build the returned config strictly from the archive.
    _form_config(current_config)
    reject_boolean(design_index)
    if type(design_index) is not int or design_index < 0:
        raise ValueError(f'design_index must be an integer >= 0, got {design_index!r}')
    if not isinstance(condition_id, str) or not condition_id.strip():
        raise ValueError('load_design for optimization_parametric_v1 requires an explicit condition_id')
    if grid not in ('coarse', 'fine'):
        raise ValueError("load_design for optimization_parametric_v1 requires explicit grid='coarse' or 'fine'")

    input_path = directory / 'optimization-input.json'
    if not input_path.is_file():
        raise ValueError('parametric study directory is missing optimization-input.json')
    frozen = read_json(input_path)
    space, _requirements, _policy, expected_cids = _reconstruct_space_and_policy(frozen)
    if condition_id not in expected_cids:
        raise ValueError(f'condition_id {condition_id!r} is not in study conditions {expected_cids!r}')

    history = report.get('history')
    if not isinstance(history, list) or design_index >= len(history):
        raise ValueError(f'design_index {design_index} is out of range for parametric study history')
    candidate = history[design_index]
    if not isinstance(candidate, dict) or candidate.get('status') != 'completed':
        raise ValueError(f'parametric design {design_index} is not a completed design')

    fine_checks = report.get('fine_checks') if isinstance(report.get('fine_checks'), dict) else {}
    fc_entry = fine_checks.get(str(design_index)) if isinstance(fine_checks, dict) else None
    rounding_info = fc_entry.get('rounding') if isinstance(fc_entry, dict) and isinstance(fc_entry.get('rounding'), dict) else None

    if grid == 'fine':
        if not isinstance(fc_entry, dict):
            raise ValueError(f'parametric design {design_index} has no fine-grid check record')
        audit_fine_check_evidence(directory, report, frozen=frozen, strict=True)
        if not isinstance(rounding_info, dict) or not rounding_info.get('analytic_feasible'):
            raise ValueError(
                f'parametric design {design_index} has no fine-grid solve (rejected during manufacturable rounding)'
            )
        rounded_x = rounding_info.get('rounded_x_decision')
        if rounded_x is None:
            raise ValueError(f'parametric design {design_index} fine check is missing rounded_x_decision')
        batch_dir = directory / fc_entry['directory']
        if not (batch_dir / 'batch.json').is_file():
            raise ValueError(
                f'parametric design {design_index} has no completed fine-grid batch '
                f'(status={fc_entry.get("point_verification_status")!r})'
            )
        fine_grid_tuple = tuple(int(v) for v in fc_entry['fine_grid'])
        fine_fixed_raw = fc_entry.get('fine_fixed_port_x_cells')
        fine_fixed = tuple(int(v) for v in fine_fixed_raw) if fine_fixed_raw is not None else None
        expected_conds = build_fine_condition_configs(space, rounded_x, fine_grid_tuple, fine_fixed)
        design_variant = 'rounded'
    else:
        if fine_checks:
            audit_fine_check_evidence(directory, report, frozen=frozen, strict=True)
        use_rounded_coarse = False
        if (
            isinstance(rounding_info, dict)
            and rounding_info.get('analytic_feasible')
            and rounding_info.get('rounded_x_decision') is not None
            and isinstance(rounding_info.get('coarse_rounded_directory'), str)
        ):
            rc_dir = directory / rounding_info['coarse_rounded_directory']
            rc_batch_path = rc_dir / 'batch.json'
            if rc_batch_path.is_file():
                rc_batch = read_json(rc_batch_path)
                rc_conds = [c for c in rc_batch.get('conditions', ()) if c.get('condition_id') == condition_id]
                if len(rc_conds) == 1 and rc_conds[0].get('status') == 'completed':
                    use_rounded_coarse = True
                    batch_dir = rc_dir
                    expected_conds = space.build_condition_configs(rounding_info['rounded_x_decision'])
                    design_variant = 'rounded'
        if not use_rounded_coarse:
            batch_dir = directory / candidate['directory']
            expected_conds = space.build_condition_configs(candidate['x_decision'])
            design_variant = 'raw'

    exp_match = [item for item in expected_conds if item[0] == condition_id]
    if len(exp_match) != 1:
        raise ValueError(f'could not resolve condition {condition_id!r} for design {design_index}')
    _, exp_cfg, exp_flow_a, exp_flow_b = exp_match[0]

    batch_path = batch_dir / 'batch.json'
    if not batch_path.is_file():
        raise ValueError(f'missing archived batch.json for design {design_index} ({grid} grid)')
    batch = read_json(batch_path)
    cond_matches = [c for c in batch.get('conditions', ()) if c.get('condition_id') == condition_id]
    if len(cond_matches) != 1:
        raise ValueError(f'archived {grid} batch does not contain unique condition {condition_id!r}')
    archived = cond_matches[0]
    if archived.get('status') != 'completed':
        raise ValueError(
            f'archived {grid} condition {condition_id!r} for design {design_index} is not completed '
            f'(status={archived.get("status")!r})'
        )
    if (
        float(archived['mass_flow_A_kg_s']) != float(exp_flow_a)
        or float(archived['mass_flow_B_kg_s']) != float(exp_flow_b)
    ):
        raise ValueError(f'archived mass flows for {condition_id!r} disagree with frozen study inputs')

    case_rel = archived.get('case_file')
    if not isinstance(case_rel, str) or not case_rel:
        raise ValueError(f'archived {grid} condition {condition_id!r} has no case_file')
    case = load_case(batch_dir / case_rel)
    if case.case_id != archived.get('case_id'):
        raise ValueError('archived prepared-case identity differs from batch.json')
    loaded = ComputeConfig.from_dict(mutable_data(case.config_snapshot)).validate()

    # Clear all old fields: zones must be disabled default ZoneInputConfig(), mass_flow_kg_s cleared,
    # and geometry, ports, solver grid, flags (including fixed_port_x_cells) must match exact archive.
    expected = replace(
        exp_cfg,
        zones=ZoneInputConfig(),
        fluid_A=replace(exp_cfg.fluid_A, u_mps=loaded.fluid_A.u_mps, mass_flow_kg_s=None),
        fluid_B=replace(exp_cfg.fluid_B, u_mps=loaded.fluid_B.u_mps, mass_flow_kg_s=None),
    )
    if loaded != expected:
        raise ValueError('archived parametric case configuration disagrees with frozen design and grid')

    for side, target_flow in (('A', exp_flow_a), ('B', exp_flow_b)):
        prescribed = getattr(loaded, f'fluid_{side}').u_mps * total_inlet_mass_capacity(
            case.design_fields, case.parameters, case.grid, side,
        )
        if not np.isclose(prescribed, target_flow, rtol=1e-12, atol=0.0):
            raise ValueError(
                f'archived inlet velocity does not preserve side {side} mass flow '
                f'({prescribed} vs {target_flow}, rtol=1e-12, atol=0)'
            )

    fc_cfg = report.get('fine_check_config')
    rec = compute_parametric_recommendations(
        report,
        fine_check_enabled=(bool(fc_cfg['enabled']) if isinstance(fc_cfg, dict) and 'enabled' in fc_cfg else None),
    )
    if 'verification_coverage' in report and report['verification_coverage'] != rec['verification_coverage']:
        raise ValueError('saved verification_coverage disagrees with study evidence')
    if 'recommendation_track' in report and report['recommendation_track'] != rec['recommendation_track']:
        if not (not report.get('fine_checks') and fc_cfg is None and report['recommendation_track'] == 'not_final_checked'):
            raise ValueError('saved recommendation_track disagrees with study evidence')
    for idx_key in ('verified_pareto_indices', 'recommended_indices'):
        if idx_key in report and report[idx_key] != rec[idx_key]:
            raise ValueError(f'saved {idx_key} disagrees with study evidence')
    point_status = rec['point_statuses'].get(design_index, 'pending_fine_check')
    arch_elig = archived.get('eligibility') if isinstance(archived.get('eligibility'), dict) else {}
    low_re_shares = arch_elig.get('low_re_heat_share') if isinstance(arch_elig.get('low_re_heat_share'), dict) else {'A': None, 'B': None}
    return {
        'config': loaded.to_dict(),
        'condition_id': condition_id,
        'grid': grid,
        'design_variant': design_variant,
        'rounding_applied': bool(rounding_info.get('applied')) if isinstance(rounding_info, dict) else False,
        'raw_x_decision': [float(v) for v in candidate['x_decision']],
        'rounded_x_decision': (
            [float(v) for v in rounding_info['rounded_x_decision']]
            if isinstance(rounding_info, dict) and rounding_info.get('rounded_x_decision') is not None
            else None
        ),
        'low_re_heat_share': {
            'A': float(low_re_shares['A']) if low_re_shares.get('A') is not None else None,
            'B': float(low_re_shares['B']) if low_re_shares.get('B') is not None else None,
        },
        'point_verification_status': point_status,
        'recommendation_track': rec['recommendation_track'],
        'verification_coverage': rec['verification_coverage'],
        'is_recommended': design_index in rec['recommended_indices'],
        'is_verified_pareto': design_index in rec['verified_pareto_indices'],
        'is_coarse_pareto': design_index in rec['coarse_pareto_indices'],
        'is_formal_coarse_pareto': design_index in rec['formal_coarse_pareto_indices'],
    }


def load_design(study_dir, design_index, current_config, *, condition_id=None, grid=None):
    """Read the selected input and verify its geometry, field, and mass flows."""
    from tm1.data_types.portable_data import mutable_data
    from tm1.file_io.case_io import load_case
    from tm1.preprocess.inlet_flow import total_inlet_mass_capacity

    directory = Path(study_dir)
    report = read_json(directory / 'optimization.json')
    if report.get('format') == 'optimization_parametric_v1':
        return _load_parametric_design(
            directory, report, design_index, current_config,
            condition_id=condition_id, grid=grid,
        )
    if grid is not None or condition_id is not None:
        raise ValueError('condition_id and grid selectors apply only to optimization_parametric_v1')
    index = design_index
    # The saved case supplies the inlet speeds and continuous field on load.
    current = _form_config(current_config)
    row = report['conditions'][0]
    source = ComputeConfig.from_dict(row['config'])
    geometry = current.geometry
    if not source.is_3d and not current.is_3d:
        # Only the study uses this depth to convert a total mass flow rate.
        geometry = replace(geometry, Lz_m=source.geometry.Lz_m)
    fixed = ('solver', 'bc_A', 'bc_B', 'flags', 'df_mode', 'sco2_nu', 'extrap', 'envelope_mode')
    if source.geometry != geometry or any(getattr(source, key) != getattr(current, key) for key in fixed):
        raise ValueError('当前算例与优化来源不同，请先恢复原几何、端口和求解设置')
    if (source.fluid_A.type, source.fluid_B.type) != (current.fluid_A.type, current.fluid_B.type):
        raise ValueError('当前流体类型与优化来源不同')
    if index not in report['pareto_indices'] or report['history'][index]['status'] != 'completed':
        raise ValueError('所选连续场不属于已完成的 Pareto 方案')
    candidate = report['history'][index]
    spec = dict(deepcopy(report['field_spec']), x_decision=deepcopy(candidate['x_decision']))
    zones = ZoneInputConfig(enabled=True, axis='continuous', config=spec).validate()
    directory = directory / candidate['directory']
    with (directory / 'batch.json').open(encoding='utf-8') as saved:
        batch = json.load(saved)
    archived = batch['conditions'][0]
    if (batch['status'] != 'completed' or archived['status'] != 'completed'
            or archived['condition_id'] != row['condition_id']
            or any(archived[f'mass_flow_{side}_kg_s'] != row[f'mass_flow_{side}_kg_s']
                   for side in 'AB')):
        raise ValueError('归档工况或总质量流量与优化 study 不一致')
    case = load_case(directory / archived['case_file'])
    config = ComputeConfig.from_dict(mutable_data(case.config_snapshot)).validate()
    expected = replace(source, zones=zones, **{
        f'fluid_{side}': replace(getattr(source, f'fluid_{side}'),
                                u_mps=getattr(config, f'fluid_{side}').u_mps, mass_flow_kg_s=None)
        for side in 'AB'})
    if case.case_id != archived['case_id'] or config != expected:
        raise ValueError('归档算例的完整连续场或固定设置与优化 study 不一致')
    for side in 'AB':
        prescribed = getattr(config, f'fluid_{side}').u_mps * total_inlet_mass_capacity(
            case.design_fields, case.parameters, case.grid, side)
        if not np.isclose(prescribed, row[f'mass_flow_{side}_kg_s'], rtol=1e-12, atol=0.):
            raise ValueError(f'归档入口速度未保持工况 {side} 总质量流量')
    return {'config': config.to_dict()}


def baseline_failure_details(baseline, output_dir):
    """Return structured recorded failure details for the failed-baseline card in one read."""
    stage_names = {
        'input': '输入准备',
        'prepare': '前处理',
        'save_case': '保存算例',
        'open_run': '打开计算归档',
        'read_baseline': '读取基准结果',
        'read_case': '读取算例',
        'read_result': '读取结果',
        'solve': '原生求解',
        'validate_result': '结果核查',
        'postprocess': '后处理',
        'save_result': '保存结果',
        'qualification': '资格检查',
        'comparison': '基准对比',
        'reuse': '复用归档',
    }
    gate_names = {
        'execution': '运行状态',
        'convergence': '收敛检查',
        'physical': '物理守恒',
        'applicability': '适用范围',
        'metrics': '性能指标',
        'model_scope': '模型适用域',
        'full_solve': '完整求解',
        'calibration_transfer': '标定迁移',
        'speed_extrapolation': '标定速度外推',
    }
    fluid_names = {'water': '水', 'air': '空气', 'sco2': 'sCO₂', 'co2': 'CO₂'}

    condition_label = '—'
    stage_entries: list[str] = []
    detail_entries: list[str] = []
    raw_reasons: list[str] = []
    checks_out: list[str] = []

    if output_dir is not None and baseline.get('directory'):
        path = Path(output_dir) / baseline['directory'] / 'batch.json'
        if path.is_file():
            with path.open(encoding='utf-8') as source:
                batch = json.load(source)
            failed_rows = [
                row for row in batch.get('conditions', [])
                if row.get('status') == 'failed' or row.get('reason')
            ]
            if failed_rows:
                multi = len(failed_rows) > 1
                cond_ids = [
                    '当前工况' if row.get('condition_id') == 'current' else str(row.get('condition_id', '—'))
                    for row in failed_rows
                ]
                condition_label = '、'.join(dict.fromkeys(cond_ids))
                for row, cid in zip(failed_rows, cond_ids):
                    row_stage_parts: list[str] = []
                    stage_key = row.get('stage')
                    if stage_key:
                        row_stage_parts.append(stage_names.get(stage_key, str(stage_key)))
                    qual = row.get('qualification') if isinstance(row.get('qualification'), dict) else {}
                    opt_gate = qual.get('optimization') if isinstance(qual.get('optimization'), dict) else {}
                    for gate in opt_gate.get('reasons') or []:
                        mapped = gate_names.get(gate, str(gate))
                        if mapped not in row_stage_parts:
                            row_stage_parts.append(mapped)
                    if row_stage_parts:
                        stage_text = ' · '.join(row_stage_parts)
                        stage_entries.append(f'{cid}：{stage_text}' if multi else stage_text)

                    row_checks: list[str] = []
                    app = qual.get('applicability') if isinstance(qual.get('applicability'), dict) else {}
                    for check in app.get('checks') or []:
                        if check.get('passed') is False:
                            side = check.get('side', '')
                            qty = check.get('quantity', '')
                            src = check.get('source') or []
                            if len(src) >= 3 and str(src[0]).startswith('nu'):
                                fl = fluid_names.get(str(src[1]).lower(), str(src[1]))
                                row_checks.append(f'{side} 侧 {qty} 超出 Nu 关联式（{fl} · {src[2]}）范围')
                            elif side and qty:
                                row_checks.append(f'{side} 侧 {qty} 超出适用范围')
                    unique_row_checks = list(dict.fromkeys(row_checks))
                    checks_out.extend(unique_row_checks)

                    raw_reason = str(row['reason']) if row.get('reason') else ''
                    if raw_reason:
                        raw_cid = row.get('condition_id', '')
                        raw_reasons.append(f'{raw_cid}：{raw_reason}' if raw_cid else raw_reason)

                    if unique_row_checks:
                        text = '；'.join(unique_row_checks)
                        detail_entries.append(f'{cid}：{text}' if multi else text)
                    elif raw_reason:
                        detail_entries.append(f'{cid}：{raw_reason}' if multi else raw_reason)

    unique_stages = list(dict.fromkeys(stage_entries))
    stage_summary = (
        f"均匀基准 · {'；'.join(unique_stages)}" if unique_stages else '均匀基准'
    )
    unique_details = list(dict.fromkeys(detail_entries))
    unique_checks = list(dict.fromkeys(checks_out))
    unique_raw = list(dict.fromkeys(raw_reasons))
    if not unique_raw and baseline.get('reason'):
        unique_raw.append(str(baseline['reason']))
    if not unique_details and baseline.get('reason'):
        unique_details.append(str(baseline['reason']))

    return {
        'condition': condition_label,
        'stage': stage_summary,
        'checks': unique_checks,
        'details': unique_details,
        'reasons': unique_raw,
    }
