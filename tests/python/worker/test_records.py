"""Read the saved records without requiring a successful result or an optimization solve."""
from dataclasses import replace

import pytest

from tm1.applications.records import read_record
from tm1.file_io.result_io import save_result
from tm1.file_io.text_file import write_json
from tm1.postprocess.api import evaluate_qualification
from tm1.postprocess.claims import claim_fields
from tests.python.postprocess_tm1.test_qualification import qualified_result, required_metrics


def test_failed_run_and_role_checked_optimization_records(tmp_path):
    field = qualified_result(2)
    save_result(field, tmp_path / 'failed-result.h5')
    run = tmp_path / 'run.json'
    error = {'type': 'ValueError', 'message': 'metrics failed'}
    write_json(run, dict(format='native_run_v1', run_id='run', created_utc='then', case_id=field.case_id,
                         state='failed', error=error, failed_result_file='failed-result.h5'))
    view = read_record(run)
    assert view['state'] == 'failed' and view['error'] == error
    assert view['outputs']['failed_result'] == str(tmp_path / 'failed-result.h5')
    assert view['body']['metrics']['status'] == 'not_recorded'
    inputs = dict(format='optimization_v1', method='sobol', conditions=[{'condition_id': 'a'}], dimension=2)
    input_path = tmp_path / 'optimization-input.json'
    write_json(input_path, inputs)
    assert read_record(input_path)['kind'] == 'optimization_input'
    assert read_record(input_path)['body']['condition_count'] == 1
    report_path = tmp_path / 'optimization.json'
    write_json(report_path, inputs)
    with pytest.raises(ValueError):
        read_record(report_path)
    directory = tmp_path / 'design_0001'
    report = dict(inputs, status='running', history=[dict(directory=directory.name)])
    write_json(report_path, report)
    view = read_record(report_path)
    assert view['kind'] == 'optimization' and view['body']['history'][0]['batch']['status'] == 'in_progress'
    write_json(input_path, report)
    with pytest.raises(ValueError):
        read_record(input_path)
    directory.mkdir()
    save_result(replace(field, result_id='replaced-field'), directory / 'results.h5')
    qualification = evaluate_qualification(field, required_metrics(2))
    write_json(directory / 'batch.json', dict(conditions=[dict(condition_id='a', result_file='results.h5',
                qualification=qualification, acceptance=None)]))
    row, = read_record(report_path)['body']['history'][0]['batch']['conditions']
    assert row['condition_id'] == 'a' and row['claims'] == claim_fields('bo_condition', qualification)
    save_result(field, directory / 'results.h5')
    row, = read_record(report_path)['body']['history'][0]['batch']['conditions']
    assert row['claims'] == claim_fields('bo_condition', qualification,
                                         applicability_evidence=field.metadata['applicability_evidence'])
