"""Read the recorded identity, evidence and outputs of each supported application record."""
from pathlib import Path
import re
from typing import TypedDict

from tm1.data_types.portable_data import mutable_data
from tm1.file_io.text_file import read_json
from tm1.postprocess.claims import claim_fields


class RecordView(TypedDict):
    kind: str
    format: str
    record_id: object
    state: object
    created_utc: object
    updated_utc: object
    inputs: object
    outputs: dict
    identity: object
    provenance: object
    error: object
    claims: object
    body: dict


def _missing(reason='the file does not record this value'):
    return dict(status='not_recorded', reason=reason)


def _view(kind, fmt, body, **values):
    result = {key: _missing() for key in RecordView.__annotations__}
    result.update(kind=kind, format=fmt, body=body, outputs={}, **values)
    return result


def _field(path, metrics_file, *, include_model_parameters=True):
    from tm1.applications.result_adapter import validate_result_metrics
    from tm1.file_io.metrics_io import load_metrics
    from tm1.file_io.result_io import load_result_header
    record = load_result_header(path, include_model_parameters=include_model_parameters)
    metrics = _missing('no metrics file was specified')
    qualification = None
    outputs = {'result': str(path)}
    if metrics_file is not None:
        performance = load_metrics(metrics_file)
        try:
            validate_result_metrics(record, performance)
        except ValueError as error:
            metrics = _missing(str(error))
        else:
            metrics = {name: dict(value=item.value, unit=item.spec.unit, status=item.status, reason=item.reason)
                       for name, item in performance.metrics.items()}
            qualification = performance.qualification
            outputs['metrics'] = str(metrics_file)
    body = dict(case_id=record.case_id, result_id=record.result_id, metrics=metrics,
                dimension=record.grid['dimension'], converged=record.run_status['converged'],
                fields=list(record.available_fields))
    view = _view('field_result', record.schema_version, body, record_id=record.result_id,
                 state=record.run_status['execution'], identity=dict(case_id=record.case_id, result_id=record.result_id),
                 provenance=mutable_data(record.metadata.get('provenance', _missing())),
                 claims=claim_fields('run', qualification, applicability_evidence=record.metadata.get('applicability_evidence')))
    view['outputs'] = outputs
    return view


def _run(path):
    from tm1.applications.execution.recovery import RUN_FILES, read_run_record
    record, body = read_run_record(path)
    checkpoint = path.name == 'checkpoint.h5'
    last_field = path.parent / ('failed-result.h5' if record.get('failed_result_file') else 'results.h5')
    metrics = path.parent / 'metrics.json'
    field = None
    if not checkpoint and last_field.is_file():
        field = _field(last_field, metrics if metrics.exists() else None)
        body['metrics'] = field['body']['metrics']
        if (body['case_id'] != field['identity']['case_id']
                or body.get('result_id') and body['result_id'] != field['identity']['result_id']):
            body['metrics'] = _missing('the field belongs to another run result')
            field = None
        else:
            body['result_id'] = field['identity']['result_id']
    for key in ('config_snapshot', 'dimension', 'gui_provenance', 'checkpoint_interval_s', 'checkpoint_count',
                'checkpoint_seconds', 'checkpoint_phase', 'checkpoint_build', 'converged', 'result_id', 'metrics'):
        body.setdefault(key, _missing())
    view = _view('run', record['format'], body, state=body['state'], record_id=record['run_id'],
                 identity=dict(case_id=body['case_id'], result_id=body['result_id']),
                 created_utc=record['created_utc'], updated_utc=_missing() if checkpoint else record.get('updated_utc', _missing()),
                 inputs=body['config_snapshot'], provenance=body['gui_provenance'],
                 error=_missing() if checkpoint else record.get('error', _missing()),
                 claims=field['claims'] if field else _missing())
    view['outputs'] = {role: str(path.parent / name) for role, name in RUN_FILES.items()
                       if (path.parent / name).is_file()}
    return view


def _condition(directory, row):
    from tm1.file_io.result_io import load_result_header
    evidence = None
    filename = row.get('result_file')
    if filename and (directory / filename).is_file():
        header = load_result_header(directory / filename)
        if header.result_id == (row.get('qualification') or {}).get('source_result_id'):
            evidence = header.metadata.get('applicability_evidence')
    claims = claim_fields('bo_condition', row.get('qualification'), study_acceptance=row.get('acceptance'),
                          applicability_evidence=evidence)
    return dict(row, claims=claims)


_OPTIMIZATION_FORMATS = ('optimization_v1', 'optimization_parametric_v1')


def _optimization(path, kind):
    data = read_json(path)
    report = kind != 'optimization_input'
    fmt = data.get('format')
    if (fmt not in _OPTIMIZATION_FORMATS or ('history' in data) != report
            or report and 'status' not in data):
        raise ValueError('invalid optimization record for this entry file')
    body = dict(data)
    body['condition_count'] = len(data['conditions']) if 'conditions' in data else _missing()
    if kind == 'optimization_live':
        body['history'] = [dict(row, batch={'status': 'not_read_live'}) for row in data['history']]
    elif report:
        if fmt == 'optimization_parametric_v1':
            from tm1.applications.optimization.parametric_fine_check import audit_fine_check_evidence

            audit_fine_check_evidence(
                path.parent,
                data,
                strict=True,
                allow_incomplete_study=(data.get('status') != 'completed'),
            )
        fine_checks = data.get('fine_checks') if isinstance(data.get('fine_checks'), dict) else {}
        designs = []
        for row in data['history']:
            directory = path.parent / row['directory']
            batch_file = directory / 'batch.json'
            if batch_file.exists():
                batch = read_json(batch_file)
                batch = dict(batch, conditions=[_condition(directory, item) for item in batch['conditions']])
            else:
                batch = dict(status='in_progress' if data['status'] == 'running' else 'not_recorded')
            entry = dict(row, batch=batch)
            if fmt == 'optimization_parametric_v1':
                fc = fine_checks.get(str(row.get('index')))
                if isinstance(fc, dict) and isinstance(fc.get('directory'), str):
                    fine_dir = path.parent / fc['directory']
                    fine_batch_file = fine_dir / 'batch.json'
                    if fine_batch_file.is_file():
                        fine_batch = read_json(fine_batch_file)
                        fine_batch = dict(
                            fine_batch,
                            conditions=[_condition(fine_dir, item) for item in fine_batch['conditions']],
                        )
                    elif fc.get('fine_summary') is None and (fine_dir / 'fine_check.json').is_file():
                        fine_batch = dict(status='not_run')
                    else:
                        fine_batch = dict(status='missing')
                    entry['fine_batch'] = fine_batch
                    rounding = fc.get('rounding') if isinstance(fc.get('rounding'), dict) else None
                    rc_rel = rounding.get('coarse_rounded_directory') if isinstance(rounding, dict) else None
                    if isinstance(rc_rel, str) and rc_rel != row.get('directory'):
                        rc_dir = path.parent / rc_rel
                        rc_batch_file = rc_dir / 'batch.json'
                        if rc_batch_file.is_file():
                            rc_batch = read_json(rc_batch_file)
                            rc_batch = dict(
                                rc_batch,
                                conditions=[_condition(rc_dir, item) for item in rc_batch['conditions']],
                            )
                        else:
                            rc_batch = dict(status='missing')
                        entry['coarse_rounded_batch'] = rc_batch
            designs.append(entry)
        body['history'] = designs
    view = _view(kind, fmt, body,
                 state=data.get('status', _missing()), record_id=data.get('study_id', _missing()),
                 created_utc=data.get('created_utc', _missing()), updated_utc=data.get('updated_utc', _missing()),
                 inputs=data.get('conditions', _missing()), provenance=data.get('software_versions', _missing()),
                 error=data.get('reason', _missing()))
    view['outputs'] = {'report' if report else 'input': str(path)}
    return view


def _quick_design(path):
    from tm1.applications.design import record
    data = record.read(path)
    rows = [dict(row, claims=claim_fields('quick_design_row', screening=row)) for row in data['rows']]
    view = _view('quick_design', data['format'], dict(data, rows=rows), state=data['termination_reason'],
                 inputs=data['inputs'], provenance=data['provenance'],
                 claims=_missing('each candidate row has its own claims'))
    view['outputs'] = {'record': str(path)}
    return view


def _selected_field(path, metrics_path):
    field = _field(path, metrics_path, include_model_parameters=False)
    data = field['body']
    metrics = data['metrics']
    if metrics.get('status') == 'not_recorded':
        metrics = _missing('no_matching_metrics')
    else:
        metrics = [dict(name=key, **value) for key, value in metrics.items()]
    return dict(format=field['format'], state=field['state'], identity=field['identity'],
                dimension=data['dimension'], converged=data['converged'], fields=data['fields'],
                metrics=metrics, claims=field['claims'])


def _selected_run_or_field(entry):
    from tm1.file_io.case_io import load_case_header

    if entry.kind == 'field_result':
        case = load_case_header(entry.member('case_manifest'), entry.member('case_payload'))
        selected = _selected_field(entry.member('file'),
                                   entry.member('metrics_file') if 'metrics_file' in entry.files else None)
    else:
        from tm1.applications.execution.recovery import RUN_FILES, check_run_case, read_run_header

        run = read_run_header(entry.member('file'))
        case = load_case_header(entry.companion('case_manifest', 'file', RUN_FILES['case_manifest']),
                                entry.member('case_payload'))
        check_run_case(run, case.case_id)
        if run['state'] not in ('completed', 'failed', 'cancelled'):
            raise ValueError('public records require a final run')
        selected = dict(identity={'case_id': case.case_id, 'result_id': run.get('result_id') or _missing('not_recorded')},
                        dimension=case.dimension or _missing('not_recorded'), fields=[], claims=_missing('no_field_evidence'),
                        metrics=_missing('no_matching_metrics'), converged=run.get('converged', _missing('not_recorded')))
        if 'result_file' in entry.files:
            path = entry.companion('result_file', 'file', run.get('failed_result_file', RUN_FILES['result']))
            metrics = (entry.companion('metrics_file', 'file', RUN_FILES['metrics'])
                       if 'metrics_file' in entry.files else None)
            selected = _selected_field(path, metrics)
            if run.get('result_id') and run['result_id'] != selected['identity']['result_id']:
                raise ValueError('run and selected field result IDs disagree')
            if 'converged' in run:
                selected['converged'] = run['converged']
        selected.update(format=run['format'], state=run['state'])
        selected['identity']['run_id'] = run.get('run_id') or _missing('not_recorded')
    if (case.case_id != selected['identity']['case_id']
            or case.dimension is not None and selected['dimension'] != case.dimension):
        raise ValueError('selected field and prepared case disagree')
    return selected


def _selected_quick(entry):
    from tm1.applications.design import record

    saved = record.read(entry.member('file'))
    row = saved['rows'][entry.row]
    metrics = []
    for name, unit in record.SCREENING_METRIC_UNITS.items():
        value = row[name]
        nonfinite = value in ('NaN', 'Infinity', '-Infinity')
        metrics.append(dict(name=name, unit=unit, value=None if nonfinite else value,
                            status='unavailable' if nonfinite else 'available',
                            reason='nonfinite' if nonfinite else ''))
    return dict(format=saved['format'], state=saved['termination_reason'],
                identity=dict(row=entry.row, feasible=row['feasible']),
                dimension=_missing('not_recorded'), converged=_missing('not_recorded'), fields=[], metrics=metrics,
                claims=claim_fields('quick_design_row', screening=row))


def _selected_condition(entry):
    from tm1.file_io.result_io import load_result_header

    report = read_json(entry.member('file'))
    if report.get('format') not in _OPTIMIZATION_FORMATS or report.get('status') not in ('completed', 'cancelled', 'failed'):
        raise ValueError('public records require a final optimization report')
    design = report['history'][entry.history_index]
    batch = read_json(entry.companion('batch_file', 'file', design['directory'], 'batch.json'))
    if batch.get('format') != 'condition_batch_v1':
        raise ValueError('invalid condition batch format')
    matches = [row for row in batch['conditions'] if row['condition_id'] == entry.condition_id]
    if len(matches) != 1:
        raise ValueError('expected one enrolled condition')
    row = matches[0]
    qualification = row.get('qualification')
    source = (qualification or {}).get('source_result_id')
    if source and row.get('result_id') and source != row['result_id']:
        raise ValueError('condition and qualification result IDs disagree')
    result_id = row.get('result_id') or source
    case_id = row.get('case_id')
    evidence = None
    fields = []
    dimension = report.get('dimension') or _missing('not_recorded')
    converged = _missing('not_recorded')
    if 'result_file' in entry.files:
        header = load_result_header(entry.companion('result_file', 'batch_file', row['result_file']),
                                    include_model_parameters=False)
        if header.result_id == result_id and (case_id is None or case_id == header.case_id):
            evidence = header.metadata.get('applicability_evidence')
            fields = list(header.available_fields)
            dimension = header.grid['dimension']
            converged = header.run_status['converged']
            case_id = header.case_id
    return dict(format=report['format'], state=row.get('status', _missing('not_recorded')),
                identity=dict(history_index=entry.history_index, condition_id=entry.condition_id,
                              study_id=report.get('study_id') or _missing('not_recorded'), case_id=case_id or _missing('not_recorded'),
                              result_id=result_id or _missing('not_recorded')),
                dimension=dimension, converged=converged, fields=fields, metrics=_missing('not_recorded'),
                claims=claim_fields('bo_condition', qualification, applicability_evidence=evidence,
                                    study_acceptance=row.get('acceptance')))


def read_selected_record(entry):
    """Read only the files and row selected by this enrollment."""
    if entry.kind == 'quick_design':
        result = _selected_quick(entry)
    elif entry.kind == 'bo_condition':
        result = _selected_condition(entry)
    else:
        result = _selected_run_or_field(entry)
    return dict(kind=entry.kind, **result)


def read_record(path, *, metrics_file=None) -> RecordView:
    path = Path(path)
    if path.name == 'quick_design.json':
        return _quick_design(path)
    if path.name in ('run.json', 'checkpoint.h5'):
        return _run(path)
    if path.name == 'optimization.json':
        return _optimization(path, 'optimization')
    if path.name == 'optimization-input.json':
        return _optimization(path, 'optimization_input')
    if path.parent.name == 'live' and re.fullmatch(r'report-[1-9][0-9]*\.json', path.name):
        return _optimization(path, 'optimization_live')
    if path.suffix == '.h5':
        return _field(path, metrics_file)
    raise ValueError(f'unsupported application record: {path.name}')
