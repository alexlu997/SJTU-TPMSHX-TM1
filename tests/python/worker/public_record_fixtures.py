"""Reviewed synthetic records for the finite publication and worker/MCP tests."""
from dataclasses import replace

import numpy as np

from tm1.applications.design.record import FORMAT as QUICK_FORMAT, candidate_row
from tm1.data_types.metric_spec import full_metric_version
from tm1.data_types.performance_result import PerformanceResult
from tm1.data_types.portable_data import mutable_data
from tm1.file_io.case_io import save_case
from tm1.file_io.metrics_io import save_metrics
from tm1.file_io.public_records import FORMAT
from tm1.file_io.result_io import save_result
from tm1.file_io.text_file import write_json
from tm1.postprocess.api import evaluate_applicability, evaluate_qualification
from tests.python.io_tm1.io_support import sample_case
from tests.python.postprocess_tm1.test_applicability import sample
from tests.python.postprocess_tm1.test_claims import _qualified_2d_true_h
from tests.python.postprocess_tm1.test_qualification import required_metrics
from tests.python.worker.test_records import _quick_rows


def manifest(root, entries):
    write_json(root / 'manifest.json', dict(format=FORMAT, entries=entries))


def public_examples(root):
    root.mkdir(exist_ok=True)
    air = root / 'air'
    air.mkdir()
    base = _qualified_2d_true_h()
    metadata = mutable_data(base.metadata)
    evidence = sample(89.0, 220.0)
    metadata['applicability_evidence'].update(inlet=[sample(95., 210.)], final=[evidence])
    # The application must never release saved prose or arbitrary diagnostic details.
    metadata['private_note'] = 'SYNTHETIC-FREE-TEXT-DO-NOT-RELEASE'
    saved = sample_case()
    model_ref = replace(saved.model_refs[0], parameters={'public_array': np.arange(3.)})
    field = replace(base, metadata=metadata, model_refs=(model_ref,))
    case = replace(saved, case_id=field.case_id, model_refs=(model_ref,))
    save_case(case, air / 'case.yaml')
    save_result(field, air / 'results.h5')
    metrics = {name: replace(item, spec=replace(item.spec, definition_version=full_metric_version(name)))
               for name, item in required_metrics(2).items()}
    qualification = evaluate_qualification(field, metrics)
    performance = PerformanceResult('metrics', field.result_id, metrics, qualification)
    save_metrics(performance, air / 'metrics.json')

    field_entry = dict(kind='field_result', origin='synthetic', file='air/results.h5',
                       case_manifest='air/case.yaml', case_payload='air/case.h5', metrics_file='air/metrics.json')
    write_json(air / 'run.json', dict(format='native_run_v1', case_id=case.case_id, run_id='run',
                                     state='failed', error={'message': metadata['private_note']}))
    run_entry = dict(kind='run', origin='synthetic', file='air/run.json',
                     case_manifest='air/case.yaml', case_payload='air/case.h5')

    rows = [candidate_row(design) for design in _quick_rows()]
    rows[0].update(weight_kg='NaN', dP_hot_max_frac='Infinity', Re_cold_max='-Infinity')
    write_json(root / 'quick_design.json', dict(format=QUICK_FORMAT, rows=rows, termination_reason='cancelled',
                                               inputs={}, provenance={'text': metadata['private_note']}))
    quick_entry = dict(kind='quick_design', origin='synthetic', file='quick_design.json', row=0)

    check = evaluate_applicability(field)['checks']['final'][0]
    acceptance = dict(passed=True, strict_passed=False, nu_re_extrapolated=True,
                      extrapolation_checks=[dict(group='final', **mutable_data(check))])
    condition = dict(condition_id='public', case_id=case.case_id, result_id=field.result_id,
                     status='completed', qualification=qualification, acceptance=acceptance, result_file='results.h5')
    write_json(air / 'batch.json', dict(format='condition_batch_v1', conditions=[
        dict(condition, condition_id='private-sibling', result_file='../private/results.h5'), condition]))
    write_json(root / 'optimization.json', dict(format='optimization_v1', status='completed', study_id='study',
                                                dimension=2, history=[{'directory': 'private'}, {'directory': 'air'}]))
    bo_entry = dict(kind='bo_condition', origin='synthetic', file='optimization.json', history_index=1,
                    batch_file='air/batch.json', condition_id='public', result_file='air/results.h5')
    entries = [field_entry, run_entry, quick_entry, bo_entry]
    manifest(root, entries)
    return entries, field, performance, rows, acceptance
