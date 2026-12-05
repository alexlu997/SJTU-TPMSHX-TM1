"""Read the four CLI output files from the tracked 2D air example."""
import json
from pathlib import Path
import subprocess
import sys

import h5py
import pytest

from tm1.applications.protocol.catalog import Catalog
from tm1.applications.records import read_record
from tm1.applications.worker.record_scope import RecordScope
from tm1.file_io.case_io import load_case
from tm1.file_io.text_file import write_json


@pytest.mark.slow
def test_tracked_air_cli_publication_matches_local_evidence(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[3]
    name = 'examples/three_module/air_2d.json'
    example = tmp_path / 'air_2d.json'
    example.write_bytes(subprocess.check_output(['git', 'show', 'HEAD:' + name], cwd=root))
    output = tmp_path / 'air-2d'
    subprocess.run([sys.executable, '-X', 'utf8', str(root / 'main.py'), 'run', str(example), str(output),
                    '--case-id', 'air-2d'], cwd=root, check=True)
    write_json(tmp_path / 'manifest.json', dict(format='tm1_public_records_v1', entries=[
        dict(kind='field_result', origin='air_2d', file='air-2d/results.h5', case_manifest='air-2d/case.yaml',
             case_payload='air-2d/case.h5', metrics_file='air-2d/metrics.json')]))
    case = load_case(output / 'case.yaml')
    local = read_record(output / 'results.h5', metrics_file=output / 'metrics.json')
    with h5py.File(output / 'results.h5') as saved:
        grid = json.loads(saved['descriptor'].asstr()[()])['mapping']['grid']['mapping']
    grid_arrays = {'/' + item['array'] for item in grid.values() if isinstance(item, dict) and 'array' in item}
    read = []
    original = h5py.Dataset.__getitem__

    def observe(dataset, key, *args, **kwargs):
        read.append((Path(dataset.file.filename).name, dataset.name))
        return original(dataset, key, *args, **kwargs)

    monkeypatch.setattr(h5py.Dataset, '__getitem__', observe)
    detail, = RecordScope(tmp_path, Catalog()).records.values()
    assert detail['identity'] == local['identity']
    assert detail['identity']['case_id'] == case.case_id == 'air-2d'
    assert detail['state'] == local['state'] and detail['dimension'] == 2
    assert detail['converged'] == local['body']['converged']
    assert detail['claims'] == local['claims'] and detail['fields'] == local['body']['fields']
    metric = next(item for item in detail['metrics'] if item['name'] == 'Q')
    assert (metric['value'], metric['unit']) == (local['body']['metrics']['Q']['value'], 'W/m')
    assert {dataset for file, dataset in read if file == 'case.h5'} == {'/descriptor'}
    assert {dataset for file, dataset in read if file == 'results.h5'} == {'/descriptor', *grid_arrays}
