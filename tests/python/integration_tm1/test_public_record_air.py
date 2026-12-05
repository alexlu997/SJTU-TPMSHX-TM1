"""Read the four CLI output files from the tracked 2D and 3D air examples."""
import json
from pathlib import Path
import subprocess
import sys

import h5py
import pytest

from tm1.applications.protocol.catalog import Catalog
from tm1.applications.records import read_record
from tm1.applications.worker.record_scope import RecordScope
from tm1.data_types.solver_fields import FULL_SOLVER_FIELDS
from tm1.file_io.case_io import load_case
from tm1.file_io.text_file import write_json


@pytest.mark.slow
@pytest.mark.parametrize('dimension,case_id,origin,heat_unit', [
    (2, 'air-2d', 'air_2d', 'W/m'), (3, 'synthetic', 'synthetic', 'W'),
])
def test_tracked_air_cli_publication_matches_local_evidence(tmp_path, monkeypatch, dimension, case_id, origin, heat_unit):
    root = Path(__file__).resolve().parents[3]
    example = tmp_path / f'air_{dimension}d.json'
    source = f'HEAD:examples/three_module/{example.name}'
    example.write_bytes(subprocess.check_output(['git', 'show', source], cwd=root))
    output = tmp_path / case_id
    subprocess.run([sys.executable, '-X', 'utf8', str(root / 'main.py'), 'run', str(example), str(output),
                    '--case-id', case_id], cwd=root, check=True)
    write_json(tmp_path / 'manifest.json', dict(format='tm1_public_records_v1', entries=[
        dict(kind='field_result', origin=origin, file=f'{case_id}/results.h5', case_manifest=f'{case_id}/case.yaml',
             case_payload=f'{case_id}/case.h5', metrics_file=f'{case_id}/metrics.json')]))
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
    assert detail['identity']['case_id'] == case.case_id == case_id
    assert detail['state'] == local['state'] and detail['dimension'] == dimension
    assert detail['converged'] == local['body']['converged']
    assert detail['claims'] == local['claims'] and detail['fields'] == local['body']['fields']
    if dimension == 3:
        assert {'P_gauge_A', 'P_gauge_B', 'vmag_A', 'vmag_B'} <= set(detail['fields'])
        assert set(local['body']['fields']) == set(FULL_SOLVER_FIELDS)
    metric = next(item for item in detail['metrics'] if item['name'] == 'Q')
    assert (metric['value'], metric['unit']) == (local['body']['metrics']['Q']['value'], heat_unit)
    assert {dataset for file, dataset in read if file == 'case.h5'} == {'/descriptor'}
    assert {dataset for file, dataset in read if file == 'results.h5'} == {'/descriptor', *grid_arrays}
