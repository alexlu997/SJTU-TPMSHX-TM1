"""Case YAML manifest and actual HDF5 prepared-data transport."""
from dataclasses import dataclass
from pathlib import Path

from tm1.data_types.case_data import CaseData, SCHEMA_VERSION
from .hdf5_data import _open_descriptor, read_record, write_record
from .text_file import write_text
from .file_set import staged_files
from tm1.data_types.persistence_validation import validate_case as validate_physical_case


def validate_case(case):
    from tm1.model_configs.model_parameters import MODEL_VERSIONS
    validate_physical_case(case)
    for ref in case.model_refs:
        if MODEL_VERSIONS.get(ref.name) != ref.version:
            raise ValueError(f'unknown model resource {ref.name}@{ref.version}')
    return case


def save_case(case, path):
    path = Path(path)
    validate_case(case)
    if path.suffix == '.h5':
        return write_record(path, case, 'CaseData')
    if path.suffix not in ('.yaml', '.yml'):
        raise ValueError('prepared Case path must end in .yaml, .yml or .h5')
    import yaml
    payload = path.with_suffix('.h5')
    with staged_files([payload, path]) as stage:
        write_record(stage / payload.name, case, 'CaseData')
        write_text(stage / path.name, yaml.safe_dump(dict(
            schema_version=SCHEMA_VERSION, record_kind='CaseData',
            case_id=case.case_id, hdf5=payload.name), sort_keys=False))
    return path


def _read_case_manifest(path):
    """Read the validated manifest used by loading and CLI input protection."""
    import yaml
    manifest = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(manifest, dict) or set(manifest) != {'schema_version', 'record_kind', 'case_id', 'hdf5'}:
        raise ValueError('invalid Case YAML manifest')
    if manifest['schema_version'] != SCHEMA_VERSION or manifest['record_kind'] != 'CaseData':
        raise ValueError('unsupported Case YAML schema')
    name = manifest['hdf5']
    if not isinstance(name, str) or Path(name).name != name or not name.endswith('.h5'):
        raise ValueError('Case payload must be a sibling HDF5 file')
    return manifest


@dataclass(frozen=True)
class CaseHeader:
    """Saved case identity and the recorded scalar grid dimension."""

    case_id: str
    dimension: int | None


def load_case_header(path: Path, payload: Path) -> CaseHeader:
    """Match an admitted YAML and HDF5 pair without loading prepared arrays."""
    import h5py

    if path.parent.parts != payload.parent.parts:
        raise ValueError('Case payload differs from the admitted file')
    manifest = _read_case_manifest(path)
    if manifest['hdf5'] != payload.name:
        raise ValueError('Case payload differs from the admitted file')
    with h5py.File(payload, 'r') as source:
        descriptor = _open_descriptor(source, 'CaseData')
    data = descriptor.get('mapping') if isinstance(descriptor, dict) else None
    case_id = data.get('case_id') if isinstance(data, dict) else None
    if not isinstance(case_id, str) or not case_id.strip() or case_id != manifest['case_id']:
        raise ValueError('Case YAML and HDF5 must contain the same nonempty case ID')
    grid = data.get('grid', {})
    if not isinstance(grid, dict) or not isinstance(grid.get('mapping'), dict):
        raise ValueError('invalid saved case grid descriptor')
    dimension = grid['mapping'].get('dimension')
    if dimension is not None and (type(dimension) is not int or dimension not in (2, 3)):
        raise ValueError('invalid saved case dimension')
    return CaseHeader(case_id, dimension)


def load_case(path):
    path = Path(path)
    if path.suffix == '.h5':
        return validate_case(read_record(path, CaseData, 'CaseData'))
    manifest = _read_case_manifest(path)
    case = read_record(path.parent / manifest['hdf5'], CaseData, 'CaseData')
    if case.case_id != manifest['case_id']:
        raise ValueError('Case YAML and HDF5 identifiers disagree')
    return validate_case(case)
