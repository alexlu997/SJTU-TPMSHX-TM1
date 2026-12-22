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
    keys = {'condition_id'} | {f'{n}_{s}_{u}' for s in 'AB' for n, u in (('T_in', 'K'), ('P_in', 'Pa'), ('mass_flow', 'kg_s'))}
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
    kw = {} if error_text is None else {'error_text': error_text}
    for row in rows:
        for side, fl in (('A', fluid_a), ('B', fluid_b)):
            if fl == 'air':
                validate_air_inlet_pressure(row[f'P_in_{side}_Pa'], side=side, field=f'fluid_{side}.P_in_Pa', **kw)


def condition_inputs(cfg, rows):
    if rows:
        validate_condition_air_pressures(rows, cfg.fluid_A.type, cfg.fluid_B.type)
        return [(r['condition_id'], replace(cfg, **{
            f'fluid_{s}': replace(getattr(cfg, f'fluid_{s}'), T_in_K=r[f'T_in_{s}_K'], P_in_Pa=r[f'P_in_{s}_Pa'], mass_flow_kg_s=None)
            for s in 'AB'}), r['mass_flow_A_kg_s'], r['mass_flow_B_kg_s']) for r in rows]
    from tm1.data_types.portable_data import mutable_data
    from tm1.preprocess.api import prepare_case
    from tm1.preprocess.inlet_flow import total_inlet_mass_capacity
    case = prepare_case(cfg, case_id='gui-current-condition')
    cfg = ComputeConfig.from_dict(mutable_data(case.config_snapshot))
    flows = [total_inlet_mass_capacity(case.design_fields, case.parameters, case.grid, s) * getattr(cfg, f'fluid_{s}').u_mps for s in 'AB']
    return [('current', cfg, *flows)]


def study_arguments(config, rows, field_spec, method, n_init, n_iter, q_batch, seed, mass_requirements, **corner_policy):
    from .multi_condition import low_re_corner_settings, validate_inlet_temperatures
    if rows is None:
        config.validate()
        validate_inlet_temperatures('当前', config.fluid_A.T_in_K, config.fluid_B.T_in_K, error_text=_INLET_TEMPERATURE_ERROR)
    else:
        rows = validate_condition_table({'conditions': rows})
        validate_condition_air_pressures(rows, config.fluid_A.type, config.fluid_B.type)
    if mass_requirements is not None:
        from .mass_design import validate_mass_requirements
        mass_requirements = validate_mass_requirements(mass_requirements, [r['condition_id'] for r in rows] if rows else ['current'])
        if method not in ('qlognei', 'sobol'):
            raise ValueError('芯体减重请选择 qLogNEI 或 Sobol；导入的性能要求始终有效')
    elif method == 'qlognei':
        raise ValueError('请先导入含 mass_requirements 的工况 JSON，给出密度和每个工况的性能限值')
    return dict(config=config.to_dict(), conditions=rows, field_spec=deepcopy(field_spec), method=method,
                **low_re_corner_settings(**corner_policy), n_init=n_init, n_iter=n_iter, q_batch=q_batch, seed=seed,
                mass_requirements=mass_requirements)


def parametric_study_arguments(config, rows, parametric_space, parametric_requirements, method, n_init, n_iter, q_batch, seed, **opts):
    from tm1.postprocess.verification_policy import PARAMETRIC_MAX_LOW_RE_HEAT_SHARE, validate_parametric_research_policy
    from .multi_condition import validate_inlet_temperatures
    from .parametric_objectives import validate_parametric_requirements
    from .parametric_space import PARAMETRIC_SPACE_FORMAT
    if config.zones.enabled:
        raise ValueError('parametric_v1 requires uniform cell geometry (zones disabled)')
    if rows is None:
        config.validate()
        validate_inlet_temperatures('当前', config.fluid_A.T_in_K, config.fluid_B.T_in_K, error_text=_INLET_TEMPERATURE_ERROR)
        ids = ['current']
    else:
        rows = validate_condition_table({'conditions': rows})
        if len(rows) > 4:
            raise ValueError('parametric_v1 requires 1 to 4 operating conditions')
        validate_condition_air_pressures(rows, config.fluid_A.type, config.fluid_B.type)
        ids = [r['condition_id'] for r in rows]
    req = validate_parametric_requirements(parametric_requirements, ids)
    mode = req['objective_mode']
    if (mode == 'pareto_q_dp' and method not in ('qlognehvi', 'sobol')) or (mode in ('min_mass', 'min_volume') and method not in ('qlognei', 'sobol')):
        raise ValueError(f'{mode} does not support method={method!r}')
    options = dict(opts)
    allow_ct = options.pop('allow_calibration_transfer', None)
    raw_fc = options.pop('fine_check', None)
    policy = validate_parametric_research_policy(
        options.pop('allow_low_re_corners', False),
        options.pop('max_low_re_heat_share', PARAMETRIC_MAX_LOW_RE_HEAT_SHARE),
        allow_nu_re_extrapolation=options.pop('allow_nu_re_extrapolation', False),
        allow_df_speed_admission=options.pop('allow_df_speed_admission', False),
        allow_calibration_transfer=(config.df_mode == 'experimental') if allow_ct is None else allow_ct,
    )
    space_copy = deepcopy(dict(parametric_space))
    if space_copy.get('format') not in (None, PARAMETRIC_SPACE_FORMAT):
        raise ValueError(f'unsupported parametric_space format: {space_copy.get("format")!r}')
    space_copy.pop('format', None)
    args = dict(format='optimization_parametric_v1', config=config.to_dict(), conditions=rows, parametric_space=space_copy,
                parametric_requirements=req, method=method, n_init=n_init, n_iter=n_iter, q_batch=q_batch, seed=seed, **policy)
    if raw_fc is not None:
        from .parametric_fine_check import normalize_fine_check_config
        args['fine_check'] = normalize_fine_check_config(raw_fc)
    if options:
        raise ValueError(f'unsupported parametric study options: {sorted(options)}')
    return args


class LiveReports:
    def __init__(self, job_directory, emit):
        self.directory = job_directory / 'live'
        self.directory.mkdir()
        self.emit = emit
        self.revision, self.written, self.stage, self.summary = 0, 0., None, {}
        self._lock, self._timer_stop, self._pending, self._error = Lock(), None, None, None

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
            self._timer_stop = self._pending = None

    def __call__(self, update):
        with self._lock:
            if self._error is not None:
                raise self._error
            deadline = self.written + 1
            if update['report']['stage'] != self.stage or monotonic() >= deadline:
                self._cancel_pending()
                self._write_report(update)
            else:
                self._pending = update
                if self._timer_stop is None:
                    self._timer_stop = Event()
                    Thread(target=self._publish_pending, args=(self._timer_stop, deadline)).start()
            self._send_update(update)

    def _publish_pending(self, stop, deadline):
        while (remaining := deadline - monotonic()) > 0:
            if stop.wait(remaining):
                return
        with self._lock:
            if self._timer_stop is not stop:
                return
            update, self._timer_stop, self._pending = self._pending, None, None
            try:
                self._write_report(update)
                self._send_update(update)
            except Exception as error:
                self._error = error

    def _write_report(self, update):
        report, conditions = update['report'], update['conditions']
        rev = self.revision + 1
        name = f'report-{rev}.json'
        write_text(self.directory / name, json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(',', ':')))
        self.revision, self.stage, self.written = rev, report['stage'], monotonic()
        failed_rows = [r for r in report['history'] if r['status'] == 'failed']
        base = report.get('baseline')
        reasons = [r['reason'] for r in (*failed_rows, *conditions, *((base,) if isinstance(base, dict) else ()), report) if r.get('reason')]
        self.summary = dict(
            n_evaluated=report['n_evaluated'], design_budget=report['design_budget'],
            n_usable=report['n_usable'], n_failed=len(failed_rows), n_pareto=len(report['pareto_indices']),
            reasons=[r[:240] for r in list(dict.fromkeys(reasons))[-20:]], report_rev=rev, report_file='live/' + name,
        )
        for p in self.directory.glob('report-*.json'):
            if int(p.stem.removeprefix('report-')) < rev - 2:
                try:
                    p.unlink()
                except OSError:
                    pass

    def _send_update(self, update):
        conditions = update['conditions']
        prio = {'running': 0, 'computed': 0, 'failed': 1, 'cancelled': 1, 'paused': 1, 'not_run': 2, 'completed': 3}
        visible = sorted(conditions, key=lambda r: prio[r['status']])[:4]
        self.emit('update', dict(self.summary, stage=self.stage, elapsed_s=update['elapsed_s'], eta_s=update['eta_s'],
                                 conditions_total=len(conditions),
                                 conditions_visible=[dict(condition_id=r['condition_id'][:120], status=r['status'], stage=r['stage']) for r in visible]))


def _form_config(settings):
    from tm1.data_types.compute_config import _decode_canonical_settings
    return ComputeConfig(**_decode_canonical_settings(ComputeConfig, settings, prepared_grid=False))


def _study(config, conditions, *, control, **settings):
    fmt = settings.pop('format', None)
    has_c = 'field_spec' in settings or 'mass_requirements' in settings
    has_p = 'parametric_space' in settings or 'parametric_requirements' in settings
    if has_c and has_p:
        raise ValueError('optimization.study formats are mutually exclusive')
    if fmt == 'optimization_parametric_v1':
        if has_c or not ('parametric_space' in settings and 'parametric_requirements' in settings):
            raise ValueError('optimization_parametric_v1 requires parametric_space and parametric_requirements only')
        from .parametric_optimizer import run_parametric_optimization
        space_spec, req = dict(settings.pop('parametric_space')), settings.pop('parametric_requirements')
        cfg_obj = _form_config(config)
        if cfg_obj.zones.enabled:
            raise ValueError('parametric_v1 requires uniform cell geometry (zones disabled)')
        extra = set(space_spec) - {'variables', 'bounds', 'port_template', 'arrangement', 'min_cells_per_axis', 'min_port_width_m', 'initial_candidates'}
        if extra:
            raise ValueError(f'unsupported parametric_space keys: {sorted(extra)}')
        inputs = condition_inputs(cfg_obj, conditions)
        control.check_cancelled()
        return run_parametric_optimization(inputs, parametric_requirements=req, control=control, **space_spec, **settings)
    if fmt not in (None, 'optimization_v1') or has_p:
        raise ValueError(f'unsupported optimization study format: {fmt!r}')
    from .multi_condition_optimizer import run_multi_condition_optimization
    inputs = condition_inputs(_form_config(config), conditions)
    control.check_cancelled()
    return run_multi_condition_optimization(inputs, control=control, **settings)


def failed_outcome(code, error, **details):
    return dict(state='failed', outputs={}, summary={}, error=dict(code=code, message=str(error), details=details))


def _search(run, args, context):
    directory = Path(args['output_dir']).resolve()
    if directory.exists() and not context.cli:
        err = FileExistsError(f'The study output directory exists: {directory}')
        context.cause = err
        return failed_outcome('job.output_exists', err)
    control = context.control
    updates = nullcontext()
    if context.job_directory is not None:
        updates = LiveReports(context.job_directory, context.emit)
        control = replace(control, progress=lambda pct: (context.emit('progress', dict(percent=pct)), context.control.report_progress(pct)))
    try:
        try:
            with updates as update:
                control.check_cancelled()
                report = run(**args, control=control, pause_check=context.pause_check, on_update=update,
                             on_output_created=lambda p: setattr(context, 'output_directory', p))
        except (CancelledError, PausedRun) as stop:
            report = stopped_search(context.output_directory, stop)
        state = 'cancelled' if report is None else report['status']
        outcome = failed_outcome('optimization.failed', report['reason'], reason=report['reason']) if state == 'failed' else dict(state=state, outputs={}, summary={}, error=None)
    except Exception as error:
        context.cause = error
        if isinstance(error, FileExistsError) and error.filename and Path(error.filename).resolve() == directory:
            return failed_outcome('job.output_exists', error)
        diag = getattr(error, 'diagnostic', None)
        outcome = dict(state='failed', outputs={}, summary={}, error=diag) if diag is not None else failed_outcome('internal.error', error, type=type(error).__name__, notes=getattr(error, '__notes__', []))
    if context.output_directory is not None:
        outcome['outputs'] = {role: str(directory / name) for role, name in (('input', 'optimization-input.json'), ('report', 'optimization.json')) if (directory / name).is_file()}
    return outcome


def study(args, context):
    return _search(_study, args, context)


def _saved_study_format(path: Path) -> str:
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or not isinstance(data.get('format'), str):
        raise ValueError(f'saved optimization file lacks a valid format: {path.name}')
    return data['format']


def _resume(checkpoint_file, **kwargs):
    src = Path(checkpoint_file).resolve(strict=True)
    if src.name != 'optimization.json':
        raise ValueError('select optimization.json to continue a search')
    fmt = _saved_study_format(src)
    ip = src.with_name('optimization-input.json')
    if ip.is_file() and _saved_study_format(ip) != fmt:
        raise ValueError('saved search format mismatch between optimization.json and optimization-input.json')
    if fmt == 'optimization_v1':
        from .multi_condition_optimizer import resume_multi_condition_optimization
        return resume_multi_condition_optimization(checkpoint_file=checkpoint_file, **kwargs)
    if fmt == 'optimization_parametric_v1':
        from .parametric_optimizer import resume_parametric_optimization
        return resume_parametric_optimization(checkpoint_file=checkpoint_file, **kwargs)
    raise ValueError(f'unsupported optimization study format: {fmt!r}')


def _repeat(input_file, **kwargs):
    src = Path(input_file).resolve(strict=True)
    if src.name != 'optimization-input.json':
        raise ValueError('select optimization-input.json to repeat a search')
    fmt = _saved_study_format(src)
    if fmt == 'optimization_v1':
        from .multi_condition_optimizer import repeat_multi_condition_optimization
        return repeat_multi_condition_optimization(input_file=input_file, **kwargs)
    if fmt == 'optimization_parametric_v1':
        from .parametric_optimizer import repeat_parametric_optimization
        return repeat_parametric_optimization(input_file=input_file, **kwargs)
    raise ValueError(f'unsupported optimization study format: {fmt!r}')


def resume(args, context):
    return _search(_resume, args, context)


def repeat(args, context):
    return _search(_repeat, args, context)


def fine_check(args, context):
    from tm1.postprocess.verification_policy import FINE_DP_METRIC_TOL, FINE_METRIC_TOL
    from .parametric_fine_check import (
        DEFAULT_K_FINE, DEFAULT_MAX_EXTRA_AFTER_FLIPS, FineCheckBudgetConflictError,
        FineCheckEvidenceError, StaleRecommendationError, run_automatic_fine_checks, verify_parametric_design,
    )
    study_dir = Path(args['study_dir']).resolve()
    out_raw = args.get('output_dir')
    target_dir = Path(out_raw).resolve() if out_raw is not None else study_dir
    if out_raw is not None and target_dir.exists() and not context.cli:
        err = FileExistsError(f'The fine-check output directory exists: {target_dir}')
        context.cause = err
        return failed_outcome('job.output_exists', err)
    design_index = args.get('design_index')
    mode = args.get('mode') or ('single' if design_index is not None else 'auto')
    if (mode == 'single') != (design_index is not None):
        err = ValueError('mode="single" requires design_index; mode="auto" forbids it')
        context.cause = err
        return failed_outcome('input.invalid', err)
    control = context.control
    if context.job_directory is not None and context.emit is not None:
        control = replace(control, progress=lambda pct: (context.emit('progress', dict(percent=pct)), context.control.report_progress(pct)))
    err_map = (
        (StaleRecommendationError, 'optimization.stale_recommendation'),
        (FineCheckBudgetConflictError, 'job.state_conflict'),
        (FineCheckEvidenceError, 'optimization.corrupt_fine_evidence'),
        (FileExistsError, 'job.output_exists'),
    )
    try:
        control.check_cancelled()
        outputs = {'report': str(target_dir / 'optimization.json')}
        if mode == 'auto':
            fc_cfg = {
                'enabled': True, 'k_fine': args.get('k_fine', DEFAULT_K_FINE),
                'max_extra_after_flips': args.get('max_extra_after_flips', DEFAULT_MAX_EXTRA_AFTER_FLIPS),
                'fine_grid': args.get('fine_grid'), 'fine_fixed_port_x_cells': args.get('fine_fixed_port_x_cells'),
                'fine_metric_tol': args.get('fine_metric_tol', FINE_METRIC_TOL),
                'fine_dp_metric_tol': args.get('fine_dp_metric_tol', FINE_DP_METRIC_TOL),
            }
            run_automatic_fine_checks(study_dir, output_dir=out_raw, fine_check=fc_cfg,
                                      expected_revision=args.get('expected_revision'), control=control, workers=args.get('workers'))
        else:
            report = verify_parametric_design(
                study_dir, design_index, output_dir=out_raw, fine_grid=args.get('fine_grid'),
                fine_fixed_port_x_cells=args.get('fine_fixed_port_x_cells'),
                fine_metric_tol=args.get('fine_metric_tol', FINE_METRIC_TOL),
                fine_dp_metric_tol=args.get('fine_dp_metric_tol', FINE_DP_METRIC_TOL),
                expected_revision=args.get('expected_revision'), control=control, workers=args.get('workers'),
            )
            rec_rel = (report.get('fine_checks') or {}).get(str(design_index), {}).get('record_file')
            if isinstance(rec_rel, str) and (target_dir / rec_rel).is_file():
                outputs['fine_check'] = str(target_dir / rec_rel)
        return dict(state='completed', outputs=outputs, summary={}, error=None)
    except CancelledError:
        return dict(state='cancelled', outputs={}, summary={}, error=None)
    except Exception as error:
        context.cause = error
        for exc_cls, code in err_map:
            if isinstance(error, exc_cls):
                return failed_outcome(code, error)
        diag = getattr(error, 'diagnostic', None)
        return dict(state='failed', outputs={}, summary={}, error=diag) if diag is not None else failed_outcome('internal.error', error, type=type(error).__name__, notes=getattr(error, '__notes__', []))


def stopped_search(output_dir, exc):
    if getattr(exc, '__notes__', None):
        raise exc
    ckpt = output_dir / 'optimization.json' if output_dir is not None else None
    if ckpt is None or not ckpt.exists():
        if isinstance(exc, CancelledError):
            return None
        raise ValueError('Paused search has no saved checkpoint') from exc
    report = json.loads(ckpt.read_text(encoding='utf-8'))
    expected = 'paused' if isinstance(exc, PausedRun) else 'cancelled'
    if not isinstance(report, dict) or report.get('status') != expected:
        raise ValueError(f'Search checkpoint does not record {expected} status') from exc
    return report


def _load_parametric_design(directory: Path, report: dict, design_index: int, current_config, *, condition_id: str | None, grid: str | None):
    from tm1.data_types.numeric_inputs import reject_boolean
    from .parametric_fine_check import (
        _reconstruct_space_and_policy, _space_with_rounded_ports, audit_fine_check_evidence,
        build_fine_condition_configs, expected_study_recommendation_summary, verify_saved_condition_case,
    )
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
    space, _, _, expected_cids = _reconstruct_space_and_policy(frozen)
    if condition_id not in expected_cids:
        raise ValueError(f'condition_id {condition_id!r} is not in study conditions {expected_cids!r}')
    audit = audit_fine_check_evidence(directory, report, frozen=frozen, strict=True, allow_incomplete_study=(report.get('status') != 'completed'))
    history = report.get('history')
    if not isinstance(history, list) or design_index >= len(history) or history[design_index].get('status') != 'completed':
        raise ValueError(f'parametric design {design_index} is not a completed design')
    candidate = history[design_index]
    fc_doc = audit['audited_fine_checks'].get(design_index)
    rnd = fc_doc.get('rounding') if isinstance(fc_doc, dict) and isinstance(fc_doc.get('rounding'), dict) else None
    rounded_space = _space_with_rounded_ports(space, rnd)
    use_rounded_coarse = False
    if grid == 'fine':
        if not isinstance(fc_doc, dict) or not rnd or not rnd.get('analytic_feasible') or rnd.get('rounded_x_decision') is None:
            raise ValueError(f'parametric design {design_index} has no completed fine-grid check')
        batch_dir = directory / fc_doc['directory']
        fg = tuple(int(v) for v in fc_doc['fine_grid'])
        ff = tuple(int(v) for v in fc_doc['fine_fixed_port_x_cells']) if fc_doc.get('fine_fixed_port_x_cells') is not None else None
        expected_conds, variant = build_fine_condition_configs(rounded_space, rnd['rounded_x_decision'], fg, ff), 'rounded'
    else:
        if rnd and rnd.get('analytic_feasible') and rnd.get('rounded_x_decision') is not None and isinstance(rnd.get('coarse_rounded_directory'), str):
            rc_dir = directory / rnd['coarse_rounded_directory']
            if (rc_dir / 'batch.json').is_file():
                rc_conds = [c for c in read_json(rc_dir / 'batch.json').get('conditions', ()) if c.get('condition_id') == condition_id]
                if len(rc_conds) == 1 and rc_conds[0].get('status') == 'completed':
                    use_rounded_coarse, batch_dir, expected_conds, variant = True, rc_dir, rounded_space.build_condition_configs(rnd['rounded_x_decision']), 'rounded'
        if not use_rounded_coarse:
            batch_dir, expected_conds, variant = directory / candidate['directory'], space.build_condition_configs(candidate['x_decision']), 'raw'
    exp_match = [item for item in expected_conds if item[0] == condition_id]
    if len(exp_match) != 1:
        raise ValueError(f'could not resolve condition {condition_id!r} for design {design_index}')
    _, exp_cfg, fa, fb = exp_match[0]
    batch = read_json(batch_dir / 'batch.json')
    archived = next((c for c in batch.get('conditions', ()) if c.get('condition_id') == condition_id), None)
    if not archived or archived.get('status') != 'completed' or not archived.get('case_file'):
        raise ValueError(f'archived {grid} condition {condition_id!r} is incomplete or missing case_file')
    _, resolved = verify_saved_condition_case(batch_dir / archived['case_file'], replace(exp_cfg, zones=ZoneInputConfig()), float(fa), float(fb), archived.get('case_id'), label=f'load_design {design_index}[{condition_id}]({grid})')
    loaded = ComputeConfig.from_dict(resolved, prepared_grid=True).validate()
    rec = audit['recommendation_summary'] or expected_study_recommendation_summary(report)
    lr = None
    if isinstance(fc_doc, dict) and isinstance(fc_doc.get('low_re_heat_share'), dict):
        key = 'fine_by_condition' if grid == 'fine' else ('coarse_by_condition' if use_rounded_coarse else '')
        if key:
            lr = (fc_doc['low_re_heat_share'].get(key) or {}).get(condition_id)
    if lr is None:
        cev = (audit.get('audited_coarse_evidence') or {}).get(design_index) or {}
        lr = next(((r.get('eligibility') or {}).get('low_re_heat_share') for r in cev.get('policy_rows') or () if isinstance(r, dict) and r.get('condition_id') == condition_id), None)
    lr = lr if isinstance(lr, dict) else {'A': None, 'B': None}
    return {
        'config': loaded.to_dict(), 'condition_id': condition_id, 'grid': grid, 'design_variant': variant,
        'rounding_applied': bool(rnd.get('applied')) if rnd else False,
        'raw_x_decision': [float(v) for v in candidate['x_decision']],
        'rounded_x_decision': [float(v) for v in rnd['rounded_x_decision']] if rnd and rnd.get('rounded_x_decision') is not None else None,
        'low_re_heat_share': {s: float(lr[s]) if lr.get(s) is not None else None for s in 'AB'},
        'point_verification_status': rec['point_statuses'].get(design_index, 'pending_fine_check'),
        'recommendation_track': rec['recommendation_track'], 'verification_coverage': rec['verification_coverage'],
        'is_recommended': design_index in rec['recommended_indices'],
        'is_verified_pareto': design_index in rec['verified_pareto_indices'],
        'is_coarse_pareto': design_index in rec['coarse_pareto_indices'],
        'is_formal_coarse_pareto': design_index in rec['formal_coarse_pareto_indices'],
    }


def load_design(study_dir, design_index, current_config, *, condition_id=None, grid=None):
    from tm1.data_types.portable_data import mutable_data
    from tm1.file_io.case_io import load_case
    from tm1.preprocess.inlet_flow import total_inlet_mass_capacity
    directory = Path(study_dir)
    report = read_json(directory / 'optimization.json')
    if report.get('format') == 'optimization_parametric_v1':
        return _load_parametric_design(directory, report, design_index, current_config, condition_id=condition_id, grid=grid)
    if grid is not None or condition_id is not None:
        raise ValueError('condition_id and grid selectors apply only to optimization_parametric_v1')
    current, row = _form_config(current_config), report['conditions'][0]
    source = ComputeConfig.from_dict(row['config'])
    geom = replace(current.geometry, Lz_m=source.geometry.Lz_m) if not source.is_3d and not current.is_3d else current.geometry
    if source.geometry != geom or any(getattr(source, k) != getattr(current, k) for k in ('solver', 'bc_A', 'bc_B', 'flags', 'df_mode', 'sco2_nu', 'extrap', 'envelope_mode')):
        raise ValueError('当前算例与优化来源不同，请先恢复原几何、端口和求解设置')
    if (source.fluid_A.type, source.fluid_B.type) != (current.fluid_A.type, current.fluid_B.type):
        raise ValueError('当前流体类型与优化来源不同')
    if design_index not in report['pareto_indices'] or report['history'][design_index]['status'] != 'completed':
        raise ValueError('所选连续场不属于已完成的 Pareto 方案')
    cand = report['history'][design_index]
    zones = ZoneInputConfig(enabled=True, axis='continuous', config=dict(deepcopy(report['field_spec']), x_decision=deepcopy(cand['x_decision']))).validate()
    cdir = directory / cand['directory']
    batch = json.loads((cdir / 'batch.json').read_text(encoding='utf-8'))
    archived = batch['conditions'][0]
    if batch['status'] != 'completed' or archived['status'] != 'completed' or archived['condition_id'] != row['condition_id'] or any(archived[f'mass_flow_{s}_kg_s'] != row[f'mass_flow_{s}_kg_s'] for s in 'AB'):
        raise ValueError('归档工况或总质量流量与优化 study 不一致')
    case = load_case(cdir / archived['case_file'])
    config = ComputeConfig.from_dict(mutable_data(case.config_snapshot)).validate()
    expected = replace(source, zones=zones, **{f'fluid_{s}': replace(getattr(source, f'fluid_{s}'), u_mps=getattr(config, f'fluid_{s}').u_mps, mass_flow_kg_s=None) for s in 'AB'})
    if case.case_id != archived['case_id'] or config != expected:
        raise ValueError('归档算例的完整连续场或固定设置与优化 study 不一致')
    for s in 'AB':
        if not np.isclose(getattr(config, f'fluid_{s}').u_mps * total_inlet_mass_capacity(case.design_fields, case.parameters, case.grid, s), row[f'mass_flow_{s}_kg_s'], rtol=1e-12, atol=0.):
            raise ValueError(f'归档入口速度未保持工况 {s} 总质量流量')
    return {'config': config.to_dict()}


def baseline_failure_details(baseline, output_dir):
    stage_names = {'input': '输入准备', 'prepare': '前处理', 'save_case': '保存算例', 'open_run': '打开计算归档',
                   'read_baseline': '读取基准结果', 'read_case': '读取算例', 'read_result': '读取结果', 'solve': '原生求解',
                   'validate_result': '结果核查', 'postprocess': '后处理', 'save_result': '保存结果', 'qualification': '资格检查',
                   'comparison': '基准对比', 'reuse': '复用归档'}
    gate_names = {'execution': '运行状态', 'convergence': '收敛检查', 'physical': '物理守恒', 'applicability': '适用范围',
                  'metrics': '性能指标', 'model_scope': '模型适用域', 'full_solve': '完整求解', 'calibration_transfer': '标定迁移',
                  'speed_extrapolation': '标定速度外推'}
    fluid_names = {'water': '水', 'air': '空气', 'sco2': 'sCO₂', 'co2': 'CO₂'}
    cond_label, stages, details, raw_reasons, checks_out = '—', [], [], [], []
    if output_dir is not None and baseline.get('directory'):
        path = Path(output_dir) / baseline['directory'] / 'batch.json'
        if path.is_file():
            failed = [r for r in json.loads(path.read_text(encoding='utf-8')).get('conditions', []) if r.get('status') == 'failed' or r.get('reason')]
            if failed:
                multi = len(failed) > 1
                cids = ['当前工况' if r.get('condition_id') == 'current' else str(r.get('condition_id', '—')) for r in failed]
                cond_label = '、'.join(dict.fromkeys(cids))
                for r, cid in zip(failed, cids):
                    sp = [stage_names.get(r['stage'], str(r['stage']))] if r.get('stage') else []
                    qual = r.get('qualification') if isinstance(r.get('qualification'), dict) else {}
                    for g in (qual.get('optimization') or {}).get('reasons') or []:
                        m = gate_names.get(g, str(g))
                        if m not in sp:
                            sp.append(m)
                    if sp:
                        stages.append(f'{cid}：{" · ".join(sp)}' if multi else ' · '.join(sp))
                    rc = []
                    for chk in (qual.get('applicability') or {}).get('checks') or []:
                        if chk.get('passed') is False:
                            s, q, src = chk.get('side', ''), chk.get('quantity', ''), chk.get('source') or []
                            if len(src) >= 3 and str(src[0]).startswith('nu'):
                                rc.append(f'{s} 侧 {q} 超出 Nu 关联式（{fluid_names.get(str(src[1]).lower(), str(src[1]))} · {src[2]}）范围')
                            elif s and q:
                                rc.append(f'{s} 侧 {q} 超出适用范围')
                    rc = list(dict.fromkeys(rc))
                    checks_out.extend(rc)
                    rr = str(r['reason']) if r.get('reason') else ''
                    if rr:
                        raw_reasons.append(f'{r.get("condition_id", "")}：{rr}' if r.get('condition_id') else rr)
                    if rc or rr:
                        txt = '；'.join(rc) if rc else rr
                        details.append(f'{cid}：{txt}' if multi else txt)
    ustages, udetails, uchecks, uraw = (list(dict.fromkeys(x)) for x in (stages, details, checks_out, raw_reasons))
    if not uraw and baseline.get('reason'):
        uraw.append(str(baseline['reason']))
    if not udetails and baseline.get('reason'):
        udetails.append(str(baseline['reason']))
    return {'condition': cond_label, 'stage': f"均匀基准 · {'；'.join(ustages)}" if ustages else '均匀基准',
            'checks': uchecks, 'details': udetails, 'reasons': uraw}
