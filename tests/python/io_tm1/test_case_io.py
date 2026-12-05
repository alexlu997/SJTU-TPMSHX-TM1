"""Real YAML/HDF5 files with synthetic, explicitly non-physical test data."""
from dataclasses import replace
import json
import subprocess
import sys

import h5py
import numpy as np
import pytest

from tm1.file_io.case_io import load_case, load_case_header, save_case
from tests.python.io_tm1.io_support import sample_case


def test_case_hdf5_yaml_and_new_process(tmp_path):
    path = tmp_path / 'case.yaml'
    case = sample_case()
    save_case(case, path)
    assert h5py.is_hdf5(path.with_suffix('.h5'))
    restored = load_case(path)
    np.testing.assert_array_equal(restored.design_fields['eps_arr'], case.design_fields['eps_arr'])
    assert restored.model_refs == case.model_refs
    assert np.isnan(restored.metadata['diagnostic'])
    assert restored.metadata['bytes'] == b'abc'
    assert restored.metadata['collision']['array'] == 'ordinary user mapping'
    with pytest.raises(ValueError):
        restored.design_fields['eps_arr'].setflags(write=True)
    child = subprocess.run([sys.executable, '-c', '''
import sys
from tm1.file_io.case_io import load_case
case = load_case(sys.argv[1])
if case.case_id != 'synthetic' or case.design_fields['eps_arr'].shape != (2, 2):
    raise SystemExit('Unexpected case ID or field shape')
for prefix in ('tm1.solvers', 'tm1.preprocess', 'tm1.physical_models', 'numba', 'PySide6'):
    if any(n == prefix or n.startswith(prefix + '.') for n in sys.modules):
        raise SystemExit(f'Loading the case imported {prefix}')
''', str(path)], capture_output=True, text=True, timeout=30)
    assert child.returncode == 0, child.stderr


def test_reject_corrupt_version_shape_and_external_manifest(tmp_path):
    path = tmp_path / 'case.h5'
    save_case(sample_case(), path)
    with h5py.File(path, 'r+') as data:
        data.attrs['schema_version'] = 'unknown'
    with pytest.raises(ValueError, match='schema'):
        load_case(path)
    save_case(sample_case(), path)
    with h5py.File(path, 'r+') as data:
        descriptor = json.loads(data['descriptor'].asstr()[()])
        descriptor['mapping']['grid']['mapping']['dx']['shape'] = [3]
        data['descriptor'][()] = json.dumps(descriptor)
    with pytest.raises(ValueError, match='shape'):
        load_case(path)
    manifest = tmp_path / 'case.yaml'
    manifest.write_text('schema_version: three_module_v1\nrecord_kind: CaseData\ncase_id: synthetic\nhdf5: ../outside.h5\n')
    with pytest.raises(ValueError, match='sibling'):
        load_case(manifest)
    manifest.write_text('!!python/object/apply:os.system [echo unsafe]')
    import yaml
    with pytest.raises(yaml.constructor.ConstructorError):
        load_case(manifest)


def test_yaml_failure_preserves_previous_case_and_allows_retry(tmp_path, monkeypatch):
    from dataclasses import replace
    from tm1.file_io import case_io
    target = tmp_path / 'case.yaml'
    old = sample_case()
    new = replace(old, case_id='next-run')
    save_case(old, target)
    original = case_io.write_text

    def fail(*args):
        raise OSError('simulated full disk at YAML write')

    monkeypatch.setattr(case_io, 'write_text', fail)
    with pytest.raises(OSError, match='full disk'):
        save_case(new, target)
    assert load_case(target).case_id == old.case_id
    assert sorted(p.name for p in tmp_path.iterdir()) == ['case.h5', 'case.yaml']
    monkeypatch.setattr(case_io, 'write_text', original)
    save_case(new, target)
    assert load_case(target).case_id == new.case_id


def test_case_header_reads_only_the_descriptor_with_an_array_in_a_model_reference(tmp_path, monkeypatch):
    case = sample_case()
    ref = replace(case.model_refs[0], parameters={'field': np.arange(3.)})
    manifest = tmp_path / 'case.yaml'
    payload = manifest.with_suffix('.h5')
    save_case(replace(case, model_refs=(ref,)), manifest)
    reads = []
    original = h5py.Dataset.__getitem__

    def observe(dataset, key, *args, **kwargs):
        reads.append(dataset.name)
        return original(dataset, key, *args, **kwargs)

    monkeypatch.setattr(h5py.Dataset, '__getitem__', observe)
    restored = load_case(manifest)
    np.testing.assert_array_equal(restored.model_refs[0].parameters['field'], np.arange(3.))
    assert any(name.startswith('/arrays/') for name in reads)
    reads.clear()
    header = load_case_header(manifest, payload)
    assert (header.case_id, header.dimension) == (restored.case_id, restored.grid['dimension'])
    assert reads == ['/descriptor']
    with pytest.raises(ValueError, match='admitted file'):
        load_case_header(manifest, tmp_path / 'unenrolled.h5')
    with h5py.File(payload, 'r+') as data:
        descriptor = json.loads(data['descriptor'].asstr()[()])
        descriptor['mapping']['case_id'] = ''
        data['descriptor'][()] = json.dumps(descriptor)
    with pytest.raises(ValueError, match='same nonempty case ID'):
        load_case_header(manifest, payload)
