"""Public record enrollment, selected I/O and qualification contracts."""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess

import h5py
import pytest

from tm1.applications.protocol.catalog import Catalog
from tm1.applications.protocol.framing import encode
from tm1.applications.protocol.tool_projection import ToolScope, project_tools
from tm1.applications.worker.record_scope import RecordScope, list_records, read_record
from tm1.file_io.case_io import load_case, load_case_header, save_case
from tm1.file_io.metrics_io import save_metrics
from tm1.file_io.public_records import read_publication
from tm1.file_io.result_io import load_result, load_result_header, save_result
from tm1.file_io.text_file import read_json, write_json
from tm1.postprocess.claims import claim_fields
from tests.python.postprocess_tm1.test_applicability import sample
from tests.python.postprocess_tm1.test_qualification import qualified_result
from .client import worker
from .public_record_fixtures import manifest, public_examples


def test_selected_worker_evidence_matches_independent_verdicts(tmp_path, monkeypatch):
    root = tmp_path / 'published'
    entries, field, performance, rows, acceptance = public_examples(root)
    with h5py.File(root / 'air/results.h5') as source:
        descriptor = json.loads(source['descriptor'].asstr()[()])['mapping']
    field_arrays = {'/' + item['array'] for item in descriptor['fields']['mapping'].values()}
    grid_arrays = {'/' + item['array'] for item in descriptor['grid']['mapping'].values()
                   if isinstance(item, dict) and 'array' in item}
    assert field_arrays and grid_arrays
    reads = []
    original = h5py.Dataset.__getitem__

    def observe(dataset, key, *args, **kwargs):
        reads.append((Path(dataset.file.filename).name, dataset.name))
        return original(dataset, key, *args, **kwargs)

    monkeypatch.setattr(h5py.Dataset, '__getitem__', observe)
    full = load_result(root / 'air/results.h5')
    regular_header = load_result_header(root / 'air/results.h5')
    assert regular_header.model_refs[0].parameters['public_array'].tolist() == [0., 1., 2.]
    assert (regular_header.case_id, regular_header.result_id) == (full.case_id, full.result_id)
    assert field_arrays <= {name for _, name in reads}
    reads.clear()
    catalog = Catalog()
    scope = RecordScope(root, catalog)
    assert [name for file, name in reads if file == 'case.h5'] == ['/descriptor', '/descriptor']
    assert {name for file, name in reads if file == 'results.h5'} == {'/descriptor', *grid_arrays}
    page = list_records(scope, 'page')
    assert len(page['items']) == 4 and page['next_cursor'] is None
    calls = len(reads)
    field_item, run, quick, bo = (read_record(scope, 'read', item['ref']) for item in page['items'])
    assert len(reads) == calls
    assert field_item['claims'] == claim_fields('run', performance.qualification,
                                                applicability_evidence=field.metadata['applicability_evidence'])
    assert field_item['identity'] == {'case_id': field.case_id, 'result_id': field.result_id}
    assert field_item['state'] == 'completed' and field_item['converged'] is True
    heat = next(row for row in field_item['metrics'] if row['name'] == 'Q')
    assert (heat['value'], heat['unit']) == (performance.metrics['Q'].value, 'W/m')
    assert run['state'] == 'failed' and run['claims'] == {'status': 'not_recorded', 'reason': 'no_field_evidence'}
    assert page['items'][1]['claims'] == run['claims']
    assert quick['identity'] == {'row': 0, 'feasible': False}
    assert quick['claims'] == claim_fields('quick_design_row', screening=rows[0])
    assert quick['claims']['screening'] and quick['claims']['design']['gates']['applicability'] is None
    for name in ('weight_kg', 'dP_hot_max_frac', 'Re_cold_max'):
        metric = next(row for row in quick['metrics'] if row['name'] == name)
        assert metric['value'] is None and metric['reason'] == 'nonfinite'
    assert bo['claims'] == claim_fields('bo_condition', performance.qualification, study_acceptance=acceptance,
                                        applicability_evidence=field.metadata['applicability_evidence'])
    assert bo['claims']['study']['accepted'] and bo['claims']['study']['strict_passed'] is False
    assert page['items'][3]['claims']['study'] == {'accepted': True, 'strict_passed': False}
    assert any(row['status'] == 'within_margin' for row in bo['claims']['ranges'])
    assert bo['claims']['extrapolated'] and bo['claims']['experimental_validation'] == 'not_established'
    for summary in page['items']:
        catalog.validate('record.read', 'result', read_record(scope, 'read', summary['ref']))
    assert 'SYNTHETIC-FREE-TEXT' not in json.dumps(scope.records, allow_nan=False)

    # The old snapshot stays valid. A new snapshot sees the explicitly selected second candidate.
    manifest(root, [dict(entries[2], row=1)])
    assert len(list_records(scope, 'old')['items']) == 4
    assert list_records(RecordScope(root, catalog), 'new')['items'][0]['identity']['feasible']


def test_co2_prandtl_and_experimental_drag_ranges_survive_publication(tmp_path):
    entries, field, _, _, _ = public_examples(tmp_path)
    prandtl = dict(sample(.8, 1.3, (.7, 1.5)), source=('nu_pr', 'co2', 'Gyroid'), quantity='Pr')
    velocity = dict(sample(1.5, 3., (1., 4.)), source=('df-experimental', 'air', 'Diamond'), quantity='inlet u', unit='m/s')
    evidence = dict(field.metadata['applicability_evidence'], inlet=[velocity], final=[prandtl])
    save_result(replace(field, metadata=dict(field.metadata, applicability_evidence=evidence)), tmp_path / 'air/results.h5')
    manifest(tmp_path, [{key: value for key, value in entries[0].items() if key != 'metrics_file'}])
    detail, = RecordScope(tmp_path, Catalog()).records.values()
    ranges = detail['claims']['ranges']
    assert ranges == claim_fields('run', applicability_evidence=evidence)['ranges']
    assert {(row['source'][0], row['quantity'], row['unit'], row['observed_min'], row['observed_max'])
            for row in ranges} == {('nu_pr', 'Pr', '-', .8, 1.3), ('df-experimental', 'inlet u', 'm/s', 1.5, 3.)}


def test_metrics_identity_missing_evidence_and_selected_field_mismatch(tmp_path):
    entries, field, performance, _, _ = public_examples(tmp_path)
    catalog = Catalog()
    save_metrics(replace(performance, source_result_id='other', qualification={}), tmp_path / 'air/metrics.json')
    for declared in (True, False):
        entry = dict(entries[0])
        if not declared:
            del entry['metrics_file']
        manifest(tmp_path, [entry])
        scope = RecordScope(tmp_path, catalog)
        detail, = scope.records.values()
        assert detail['metrics'] == {'status': 'not_recorded', 'reason': 'no_matching_metrics'}
        assert detail['claims']['design']['status'] == 'unverified'
        assert detail['claims']['design']['gates']['execution'] is None
    save_result(replace(field, result_id='other'), tmp_path / 'air/results.h5')
    manifest(tmp_path, [entries[3]])
    bo, = RecordScope(tmp_path, catalog).records.values()
    assert not bo['fields']
    assert all(row['bounds_status'] == 'not_recorded' and row['observed_min'] is None for row in bo['claims']['ranges'])
    manifest(tmp_path, [entries[0]])
    save_result(replace(field, case_id='different'), tmp_path / 'air/results.h5')
    with pytest.raises(ValueError, match='prepared case disagree'):
        RecordScope(tmp_path, catalog)


def test_3d_run_preserves_heat_unit_and_matches_only_its_saved_result(tmp_path):
    entries, _, performance, _, _ = public_examples(tmp_path)
    air = tmp_path / 'air'
    field = qualified_result(3)
    case = load_case(air / 'case.yaml')
    save_case(replace(case, case_id=field.case_id, grid=field.grid, design_fields={}), air / 'case.yaml')
    save_result(field, air / 'failed-result.h5')
    metrics = {name: replace(item, spec=replace(item.spec, unit='W')) if name in ('Q', 'Q_B') else item
               for name, item in performance.metrics.items()}
    save_metrics(replace(performance, source_result_id=field.result_id, metrics=metrics, qualification={}),
                 air / 'metrics.json')
    run = read_json(air / 'run.json')
    run.update(failed_result_file='failed-result.h5', result_id=field.result_id, converged=False)
    write_json(air / 'run.json', run)
    manifest(tmp_path, [dict(entries[1], result_file='air/failed-result.h5', metrics_file='air/metrics.json')])
    catalog = Catalog()
    detail, = RecordScope(tmp_path, catalog).records.values()
    assert detail['state'] == 'failed' and detail['converged'] is False and detail['dimension'] == 3
    heat = next(row for row in detail['metrics'] if row['name'] == 'Q')
    assert (heat['value'], heat['unit']) == (metrics['Q'].value, 'W')
    write_json(air / 'run.json', dict(run, failed_result_file=''))
    with pytest.raises(ValueError, match='invalid public member name'):
        RecordScope(tmp_path, catalog)
    write_json(air / 'run.json', dict(run, result_id='other'))
    with pytest.raises(ValueError, match='result IDs disagree'):
        RecordScope(tmp_path, catalog)
    write_json(air / 'run.json', dict(run, state='running'))
    with pytest.raises(ValueError, match='final run'):
        RecordScope(tmp_path, catalog)


def test_selected_paths_and_invalid_publications(tmp_path):
    root = tmp_path / 'public'
    assert read_publication(root) == []
    root.mkdir()
    write_json(root / 'unenrolled.json', {'format': 'tm1_public_records_v1', 'entries': []})
    assert read_publication(root) == []
    entries, _, _, _, _ = public_examples(root)
    quick = entries[2]
    enrolled = read_publication(root)[2]
    path = root / 'quick_design.json'
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='publication changed'):
        enrolled.member('file')
    for invalid in ([quick, quick], [dict(quick, unexpected='file')], [dict(quick, row=True)],
                    [dict(quick, origin='private')], [dict(quick, file='missing/quick_design.json')],
                    [dict(entries[1], metrics_file='air/metrics.json')]):
        manifest(root, invalid)
        with pytest.raises((ValueError, FileNotFoundError)):
            read_publication(root)
    for path in ('../private/quick_design.json', '/private/quick_design.json', 'X:quick_design.json',
                 r'\\host\share\quick_design.json', r'\\?\X:\private\quick_design.json', 'NUL/quick_design.json'):
        manifest(root, [dict(quick, file=path)])
        with pytest.raises(ValueError):
            read_publication(root)

    # Read only the enrolled BO history and condition, even when their siblings name other existing files.
    private = root / 'private'
    private.mkdir()
    write_json(private / 'batch.json', {'conditions': 'PRIVATE-CONTROL'})
    manifest(root, [entries[3]])
    assert len(RecordScope(root, Catalog()).records) == 1
    batch_path = root / 'air/batch.json'
    batch = read_json(batch_path)
    public = batch['conditions'][1]
    write_json(batch_path, dict(batch, conditions=[public, public]))
    with pytest.raises(ValueError, match='one enrolled condition'):
        RecordScope(root, Catalog())
    write_json(batch_path, dict(batch, conditions=[dict(public, result_id='other')]))
    with pytest.raises(ValueError, match='qualification result IDs disagree'):
        RecordScope(root, Catalog())
    batch['conditions'][1]['result_file'] = '../private/results.h5'
    write_json(batch_path, batch)
    with pytest.raises(ValueError, match='relative file name'):
        RecordScope(root, Catalog())
    report_path = root / 'optimization.json'
    report = read_json(report_path)
    report['history'][1]['directory'] = '../private'
    write_json(report_path, report)
    with pytest.raises(ValueError, match='relative file name'):
        RecordScope(root, Catalog())


def test_publication_withholds_unapproved_identity_before_paging_and_limits_diagnostics(tmp_path):
    entries, _, performance, _, _ = public_examples(tmp_path)
    air = tmp_path / 'air'
    # A metric diagnostic is saved text. Its value, unit and status have separate release fields.
    item = performance.metrics['dP_A']
    updated = dict(performance.metrics, dP_A=replace(item, value=None, status='insufficient_data',
                                                     reason='SYNTHETIC-FREE-TEXT-DO-NOT-RELEASE'))
    save_metrics(replace(performance, metrics=updated), air / 'metrics.json')
    catalog = Catalog()
    scope = RecordScope(tmp_path, catalog)
    detail = read_record(scope, 'read', list_records(scope, 'page', limit=1)['items'][0]['ref'])
    pressure = next(row for row in detail['metrics'] if row['name'] == 'dP_A')
    assert pressure == dict(name='dP_A', value=None, unit='Pa', status='insufficient_data',
                            reason='diagnostic_withheld')
    run = read_json(air / 'run.json')
    write_json(air / 'run.json', dict(run, run_id='SYNTHETIC-FREE-TEXT-DO-NOT-RELEASE'))
    manifest(tmp_path, [entries[1], entries[0]])
    scope = RecordScope(tmp_path, catalog)
    page = list_records(scope, 'page', limit=1)
    assert [item['kind'] for item in page['items']] == ['field_result'] and page['next_cursor'] is None
    assert 'SYNTHETIC-FREE-TEXT' not in json.dumps(scope.records)
    field = load_result(air / 'results.h5')
    name = 'synthetic_extra_field'
    save_result(replace(field, fields={**field.fields, name: field.fields['Ta']},
                        field_metadata={**field.field_metadata, name: field.field_metadata['Ta']}), air / 'results.h5')
    assert list_records(RecordScope(tmp_path, catalog), 'page')['items'] == []
    # A YAML companion must name the enrolled sibling even when another valid HDF5 is nearby.
    yaml = air / 'case.yaml'
    yaml.write_text(yaml.read_text(encoding='utf-8').replace('case.h5', 'unselected.h5'), encoding='utf-8')
    with pytest.raises(ValueError, match='admitted file'):
        RecordScope(tmp_path, catalog)


def test_public_members_require_their_canonical_spelling(tmp_path):
    directory = tmp_path / 'Public records'
    directory.mkdir()
    entry = dict(kind='field_result', origin='synthetic', file='Public records/result snapshot.h5',
                 case_manifest='Public records/case.yaml', case_payload='Public records/case.h5')
    for role in ('file', 'case_manifest', 'case_payload'):
        (tmp_path / entry[role]).touch()
    manifest(tmp_path, [entry])
    member, = read_publication(tmp_path)
    assert member.companion('case_payload', 'case_manifest', 'case.h5').samefile(directory / 'case.h5')
    with pytest.raises(ValueError, match='enrolled member'):
        member.companion('case_payload', 'case_manifest', 'CASE.h5')
    with pytest.raises(ValueError, match='admitted file'):
        load_case_header(directory / 'case.yaml', tmp_path / 'PUBLIC RECORDS/case.h5')
    manifest(tmp_path, [dict(entry, file='PUBLIC RECORDS/result snapshot.h5')])
    with pytest.raises((FileNotFoundError, ValueError)):
        read_publication(tmp_path)


if os.name == 'nt':
    def test_public_member_requires_the_long_name_on_windows(tmp_path):
        import ctypes
        from ctypes import wintypes

        directory = tmp_path / 'Published records'
        directory.mkdir()
        record = directory / 'quick_design.json'
        record.touch()
        get_short = ctypes.WinDLL('kernel32', use_last_error=True).GetShortPathNameW
        get_short.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD)
        get_short.restype = wintypes.DWORD
        size = get_short(str(directory), None, 0)
        assert size, ctypes.get_last_error()
        buffer = ctypes.create_unicode_buffer(size)
        assert get_short(str(directory), buffer, size), ctypes.get_last_error()
        alias = Path(buffer.value).name
        if alias == directory.name:
            pytest.skip('The test volume does not assign 8.3 names')
        assert (tmp_path / alias / record.name).samefile(record)
        manifest(tmp_path, [dict(kind='quick_design', origin='synthetic', file=f'{alias}/{record.name}', row=0)])
        with pytest.raises(ValueError, match='canonical'):
            read_publication(tmp_path)


def test_manifest_rejects_directory_links_before_member_access(tmp_path):
    published = tmp_path / 'public'
    outside = tmp_path / 'outside'
    published.mkdir()
    outside.mkdir()
    write_json(outside / 'quick_design.json', {'private': 'TEST-ONLY'})
    link = published / 'linked'
    if os.name == 'nt':
        subprocess.run(['cmd.exe', '/d', '/c', 'mklink', '/J', str(link), str(outside)],
                       check=True, capture_output=True)
    else:
        link.symlink_to(outside, target_is_directory=True)
    manifest(published, [dict(kind='quick_design', origin='synthetic', file='linked/quick_design.json', row=0)])
    with pytest.raises(ValueError, match='links'):
        read_publication(published)


def test_worker_catalog_empty_scope_and_reference_lifetime(tmp_path):
    records = tmp_path / 'records'
    public_examples(records)
    with worker(tmp_path / 'empty') as client:
        assert client.call('record.list', {}) == {'items': [], 'next_cursor': None}
    with worker(tmp_path / 'first', example_records=records) as client:
        first = client.call('record.list', {'limit': 1})
        item, = first['items']
        assert client.call('record.read', {'ref': item['ref']})['identity'] == item['identity']
        assert len(client.call('record.list', {'cursor': first['next_cursor']})['items']) == 3
        for limit in (True, 2.0, 0, 21):
            error = client.response(client.send('record.list', {'limit': limit}))['error']['data']
            assert error['code'] == 'protocol.invalid_arguments'
    with worker(tmp_path / 'next', example_records=records) as client:
        for method, args in [('record.read', {'ref': item['ref']}),
                             ('record.read', {'ref': str(records / 'air/results.h5')}),
                             ('record.list', {'cursor': first['next_cursor']})]:
            error = client.response(client.send(method, args))['error']['data']
            assert error == {'code': 'protocol.invalid_arguments',
                             'message': 'The reference or cursor is unavailable in this session.',
                             'details': {'reason': 'unknown_reference'}}


def test_worker_pages_end_at_a_complete_item_and_oversized_items_give_a_typed_error(tmp_path):
    entries, _, _, _, _ = public_examples(tmp_path)
    batch_path = tmp_path / 'air/batch.json'
    batch = read_json(batch_path)
    condition = batch['conditions'][1]
    # The reviewed labels contain multi-byte UTF-8 and characters escaped by JSON.
    labels = [prefix + ('风' + chr(34) + chr(92)) * count for prefix, count in [('A', 5400), ('B', 5400), ('C', 10000)]]
    write_json(batch_path, dict(batch, conditions=[dict(condition, condition_id=label) for label in labels]))
    manifest(tmp_path, [dict(entries[3], condition_id=label) for label in labels])
    with worker(tmp_path / 'store', example_records=tmp_path) as client:
        cursor = None
        for label in labels[:2]:
            args = {'cursor': cursor} if cursor else {}
            message = client.response(client.send('record.list', args))
            assert len(encode(message)) <= 64 * 1024
            item, = message['result']['items']
            assert item['identity']['condition_id'] == label
            detail = client.response(client.send('record.read', {'ref': item['ref']}))
            assert detail['result']['identity'] == item['identity']
            assert len(encode(detail)) <= 64 * 1024
            cursor = message['result']['next_cursor']
            assert cursor
        too_large = client.response(client.send('record.list', {'cursor': cursor}))
        assert too_large['error']['data']['code'] == 'protocol.frame_too_large'
        assert len(encode(too_large)) < 1024

    # A compact summary can fit when the complete set of owner-supplied study checks exceeds the cap.
    acceptance = dict(condition['acceptance'])
    acceptance['extrapolation_checks'] *= 700
    write_json(batch_path, dict(batch, conditions=[dict(condition, acceptance=acceptance)]))
    manifest(tmp_path, [entries[3]])
    with worker(tmp_path / 'large-detail', example_records=tmp_path) as client:
        item, = client.call('record.list', {})['items']
        too_large = client.response(client.send('record.read', {'ref': item['ref']}))
        assert too_large['error']['data']['code'] == 'protocol.frame_too_large'
        assert len(encode(too_large)) < 1024


def test_adjacent_unit_descriptions_in_record_schema():
    def _props(node):
        if 'properties' in node:
            return node['properties']
        for part in node.get('allOf', ()):
            found = _props(part)
            if found:
                return found
        return {}

    catalog = Catalog()
    scope = {'record.read': ToolScope(('ref',), {})}
    schema = project_tools(catalog, catalog.operations, scope)['tm1_record_read'].output_schema
    rendered = json.dumps(schema)
    assert 'x-unit-from' not in rendered
    # One metric value and four observed/allowed numbers in range, study check, and study exception check rows.
    assert rendered.count('Use the unit field in this row.') == 13
    claims_schema = next(
        opt for opt in schema['properties']['claims']['anyOf'] if 'study' in opt.get('properties', {})
    )
    study_props = _props(claims_schema['properties']['study'])
    exc_entry_props = _props(study_props['exceptions']['items'])
    exception_checks = _props(exc_entry_props['checks']['items'])
    assert 'unit' in exception_checks
    for field in ('observed_min', 'observed_max', 'allowed_min', 'allowed_max'):
        assert 'Use the unit field in this row.' in exception_checks[field]['description']


def test_enrolled_parametric_bo_condition_survives_public_record_schema(tmp_path):
    """M3: optimization_parametric_v1 bo_condition entries appear in list_records and pass Catalog validation."""
    entries, _, _, _, _ = public_examples(tmp_path)
    report_path = tmp_path / 'optimization.json'
    report = read_json(report_path)
    report['format'] = 'optimization_parametric_v1'
    write_json(report_path, report)
    manifest(tmp_path, [entries[3]])

    catalog = Catalog()
    scope = RecordScope(tmp_path, catalog)
    page = list_records(scope, 'param_bo_page')
    assert len(page['items']) == 1
    item = page['items'][0]
    assert item['kind'] == 'bo_condition'
    detail = read_record(scope, 'param_bo_read', item['ref'])
    assert detail['format'] == 'optimization_parametric_v1'
    assert detail['identity']['condition_id'] == entries[3]['condition_id']
    catalog.validate('record.list', 'result', page)
    catalog.validate('record.read', 'result', detail)
