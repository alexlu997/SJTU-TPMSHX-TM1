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


def _quick_rows():
    """Return one feasible candidate and one water-state failure with nonfinite values (synthetic)."""
    import math
    from tm1.applications.design.sizing import Design
    H = float.fromhex
    from tm1.run_control.diagnostics import diagnostic_record
    # A stage notice record as the solver gives it: a nonfinite value is text and each sequence is a tuple.
    warning = {'code': 'quick.thermal_budget', 'message': 'Quick-design thermal solve did not converge.',
               'details': {'severity': 'warning', 'route': 'quick_design', 'stage': 'design-mean-pass',
                           'source': ('quick.thermal_budget',), 'iterations': 200, 'residual': 'Infinity',
                           'stop': 'budget', 'pass': 1, 'condition_id': 1}}
    feasible = Design(True, 'Diamond', 8., .3, H('0x1.486e0aef34580p-5'), H('0x1.45942ed6c6701p-6'), 'cross',
                      H('0x1.0befaf1c2731fp-15'), H('0x1.2f6d3b68794d5p-5'), H('0x1.0bdec4470c067p-4'), H('0x1.999999999999ap-5'),
                      H('0x1.1f9f3be60c636p+9'), '', [dict(
                          case=1, hot_fluid='air', cold_fluid='water', T_air_out=H('0x1.1f9f3be60c636p+9'),
                          T_cold_out=H('0x1.504c5d3718980p+8'), Q_W=H('0x1.0a3f6811fd242p+15'), Q_cold_W=H('0x1.0a3f7ac20bc31p+15'),
                          energy_imbalance_rel=H('0x1.1f7ead22bf431p-20'), energy_imbalance_status='available',
                          energy_imbalance_reason='', dP_hot_frac=.1, dP_hot_pa=7e4, dP_cold_frac=.05,
                          dP_cold_pa=1e4, Re_hot=H('0x1.7635ef59116fdp+15'), Re_cold=H('0x1.497915eadda5dp+13'),
                          warnings=['second', 'first'], run_status=dict(
                              execution='completed', converged=True, screening=True,
                              physical_validation='not_established', passes=[dict(
                                  converged=True, iterations=200, residual=H('0x1.2d18a00000000p-24'),
                                  delegated_to_2d=True)]),
                          acceptance_reasons=[], acceptance_records=(), warning_records=(warning,))],
                      0., H('0x1.7635ef59116fdp+15'), H('0x1.497915eadda5dp+13'), '热Re↑外推')
    reason = 'water-state-invalid@final: liquid water only'
    rejected = diagnostic_record('quick.water_invalid_final', reason, dict(
        phase='final', stage='final_forward', topology='Diamond', L_cell_mm=4., t_wall_mm=.3, condition_id=1,
        span_m=.07, Lx_m=.03, side='B', cell_index=(0, 29, 0), T_K=math.nan, P_abs_Pa=2e5, layout='scalar',
        causes=({'code': 'quick.water_field', 'message': 'field', 'details': {'T_K': math.inf}},),
        **{'pass': 'design-inlet-pass'}))
    values = ('T_air_out', 'T_cold_out', 'Q_W', 'Q_cold_W', 'dP_hot_frac', 'dP_hot_pa', 'dP_cold_frac',
              'dP_cold_pa', 'Re_hot', 'Re_cold')
    failed = Design(False, 'Diamond', 4., .3, .07, .03, 'cross', 1e-4, .3, math.nan, math.nan, math.nan,
                    'case 1: ' + reason, [dict(
                        case=1, hot_fluid='air', cold_fluid='water', **{key: math.nan for key in values},
                        energy_imbalance_rel=None, energy_imbalance_status='insufficient_data',
                        energy_imbalance_reason='liquid water only', warnings=[],
                        run_status={'execution': 'failed', 'converged': False},
                        acceptance_reasons=[reason], acceptance_records=(rejected,), warning_records=())],
                    0., math.nan, -math.inf, '', 'quick.water_invalid_final', (rejected,))
    return [failed, feasible]


def _same(left, right):
    """Compare two candidate lists by the float bits and the exact types of their values."""
    def key(value):
        if isinstance(value, float):
            return ('float', value.hex())
        if isinstance(value, dict):
            return ('dict', tuple((name, key(item)) for name, item in value.items()))
        if isinstance(value, (list, tuple)):
            return (type(value).__name__, tuple(key(item) for item in value))
        return (type(value).__name__, value)
    from dataclasses import fields
    return [[key(getattr(d, f.name)) for f in fields(d)] for d in left] == [
        [key(getattr(d, f.name)) for f in fields(d)] for d in right]


def test_quick_design_record_codec_view_and_workbook(tmp_path):
    from openpyxl import load_workbook
    from tm1.applications.design import record
    from tm1.applications.design.cases import DesignCase
    from tm1.applications.design.report import write_xlsx
    from tm1.applications.protocol.catalog import Catalog
    from tm1.file_io.text_file import read_json
    from tm1.run_control.provenance import source_context

    designs = _quick_rows()
    case = DesignCase(1, 'air', 688.23, 1088700., .2855, 'water', 320., 200000., .5, 30000., .075, .05)
    path = tmp_path / 'quick_design.json'
    options = dict(mode='auto', arrangement='cross', cell=None, nodes=None, refine=False, rho_s_kg_m3=7900.,
                   k_s_W_mK=16., prop_model='mean', height_m=None, jobs=None)
    record.write(path, cases_file='cases.csv', cases=[case], options=options, designs=designs,
                 termination_reason='cancelled', elapsed_s=1.5, provenance=source_context())
    saved = read_json(path)
    catalog = Catalog()
    catalog.validate('quick_design.search', 'record', saved)
    # The schema rejects what the reader, the claims and the workbook exporter cannot consume.
    from copy import deepcopy
    from tm1.applications.protocol.framing import ProtocolError

    def changed(edit):
        value = deepcopy(saved)
        edit(value)
        return value

    for wrong in (changed(lambda r: r['rows'][1]['percase'][0].pop('Q_W')),
                  changed(lambda r: r['rows'][0]['details'][0].update(code=None)),
                  changed(lambda r: r.update(partial=False)),
                  changed(lambda r: r.update(provenance={})),
                  changed(lambda r: r.update(provenance=dict(code=None, data=None))),
                  # Only a zero-row partial record, stopped before the snapshot, has no source snapshot.
                  changed(lambda r: r.update(provenance=dict(status='not_recorded', reason='before snapshot')))):
        with pytest.raises(ProtocolError):
            catalog.validate('quick_design.search', 'record', wrong)
    failed_row = saved['rows'][0]
    assert failed_row['dP_hot_max_frac'] == 'NaN' and failed_row['Re_cold_max'] == '-Infinity'
    assert failed_row['percase'][0]['T_out_hot_K'] == 'NaN'
    assert saved['rows'][1]['percase'][0]['run_status']['passes'][0]['residual'] == float.fromhex('0x1.2d18a00000000p-24')

    view = read_record(path)
    assert (view['kind'], view['format'], view['state']) == ('quick_design', 'quick_design_record_v1', 'cancelled')
    assert view['outputs'] == {'record': str(path)} and view['body']['partial']
    assert view['inputs']['cases'][0]['P_in_hot_Pa'] == 1088700.
    rebuilt = [record.design(row) for row in view['body']['rows']]
    assert _same(rebuilt, designs)
    assert [row['claims'] for row in view['body']['rows']] == [
        claim_fields('quick_design_row', screening=row) for row in saved['rows']]
    assert view['body']['rows'][0]['claims']['design']['status'] == 'unverified'
    assert record.case_limits(view['body']) == [dict(case=1, dPlim_h=.075, dPlim_c=.05)]

    # The GUI export writes the workbook from the rebuilt candidates. It equals the direct workbook.
    sheets = []
    for name, items in (('direct.xlsx', designs), ('rebuilt.xlsx', rebuilt)):
        write_xlsx(tmp_path / name, items, partial=True, termination_reason='cancelled')
        workbook = load_workbook(tmp_path / name)
        sheets.append({sheet.title: [[repr(cell) for cell in row] for row in sheet.values] for sheet in workbook})
        workbook.close()
    assert sheets[0] == sheets[1]
