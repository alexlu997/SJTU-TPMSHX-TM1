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


def _field(path, metrics_file):
    from tm1.applications.result_adapter import validate_result_metrics
    from tm1.file_io.metrics_io import load_metrics
    from tm1.file_io.result_io import load_result_header
    record = load_result_header(path)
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


def _optimization(path, kind):
    data = read_json(path)
    report = kind != 'optimization_input'
    if (data.get('format') != 'optimization_v1' or ('history' in data) != report
            or report and 'status' not in data):
        raise ValueError('invalid optimization record for this entry file')
    body = dict(data)
    body['condition_count'] = len(data['conditions']) if 'conditions' in data else _missing()
    if kind == 'optimization_live':
        body['history'] = [dict(row, batch={'status': 'not_read_live'}) for row in data['history']]
    elif report:
        designs = []
        for row in data['history']:
            directory = path.parent / row['directory']
            batch_file = directory / 'batch.json'
            if batch_file.exists():
                batch = read_json(batch_file)
                batch = dict(batch, conditions=[_condition(directory, item) for item in batch['conditions']])
            else:
                batch = dict(status='in_progress' if data['status'] == 'running' else 'not_recorded')
            designs.append(dict(row, batch=batch))
        body['history'] = designs
    view = _view(kind, data['format'], body,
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
