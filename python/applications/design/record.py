"""Write and read the Quick Design candidate record quick_design.json (format quick_design_record_v1).

The record keeps the search inputs, the termination reason and the evaluated candidates in their search
order, also the infeasible and failed candidates. Each stored name has the unit suffix of its value.
A float field holds a JSON number or one of the strings "NaN", "Infinity" and "-Infinity".
A finite float is written with repr, so the reader gives the same float64 value.
"""
import json
import math

from tm1.file_io.text_file import read_json, write_text
from .sizing import Design

FORMAT = 'quick_design_record_v1'
FILE_NAME = 'quick_design.json'

# Design attribute -> record name. The record keeps all Design fields.
_CANDIDATE = {
    'topo': 'topology', 'l': 'L_cell_mm', 't': 't_wall_mm', 'arrangement': 'arrangement',
    'feasible': 'feasible', 's': 's_m', 'Lx': 'Lx_m', 'height': 'height_m', 'V': 'V_m3',
    'weight': 'weight_kg', 'dP_hot_max': 'dP_hot_max_frac', 'dP_cold_max': 'dP_cold_max_frac',
    'T_out_hot_max': 'T_out_hot_max_K', 'Re_hot_max': 'Re_hot_max', 'Re_cold_max': 'Re_cold_max',
    'reason': 'reason', 'code': 'code', 'details': 'details', 'validity': 'validity', 'percase': 'percase'}
_CANDIDATE_FLOATS = {'l', 't', 's', 'Lx', 'height', 'V', 'weight', 'dP_hot_max', 'dP_cold_max',
                     'T_out_hot_max', 'Re_hot_max', 'Re_cold_max'}

# Units for the recorded screening metrics.
SCREENING_METRIC_UNITS = {
    'weight_kg': 'kg', 'dP_hot_max_frac': '1', 'dP_cold_max_frac': '1',
    'T_out_hot_max_K': 'K', 'Re_hot_max': '1', 'Re_cold_max': '1',
}

# Final condition key of sizing -> record name.
_CONDITION = {
    'case': 'case', 'hot_fluid': 'hot_fluid', 'cold_fluid': 'cold_fluid',
    'T_air_out': 'T_out_hot_K', 'T_cold_out': 'T_out_cold_K', 'Q_W': 'Q_W', 'Q_cold_W': 'Q_cold_W',
    'dP_hot_frac': 'dP_hot_frac', 'dP_hot_pa': 'dP_hot_Pa', 'dP_cold_frac': 'dP_cold_frac',
    'dP_cold_pa': 'dP_cold_Pa', 'Re_hot': 'Re_hot', 'Re_cold': 'Re_cold',
    'energy_imbalance_rel': 'energy_imbalance_rel', 'energy_imbalance_status': 'energy_imbalance_status',
    'energy_imbalance_reason': 'energy_imbalance_reason', 'warnings': 'warnings', 'run_status': 'run_status',
    'acceptance_reasons': 'acceptance_reasons', 'acceptance_records': 'acceptance_records',
    'warning_records': 'warning_records'}
_CONDITION_FLOATS = {'T_air_out', 'T_cold_out', 'Q_W', 'Q_cold_W', 'dP_hot_frac', 'dP_hot_pa',
                     'dP_cold_frac', 'dP_cold_pa', 'Re_hot', 'Re_cold', 'energy_imbalance_rel'}
_RECORDS = {'details', 'acceptance_records', 'warning_records'}

# DesignCase attribute -> record name.
_CASE = {
    'case': 'case', 'hot_fluid': 'hot_fluid', 'T_in_h': 'T_in_hot_K', 'P_in_h': 'P_in_hot_Pa',
    'mdot_h': 'mdot_hot_kg_s', 'cold_fluid': 'cold_fluid', 'T_in_c': 'T_in_cold_K', 'P_in_c': 'P_in_cold_Pa',
    'mdot_c': 'mdot_cold_kg_s', 'Q': 'Q_W', 'dT': 'dT_hot_K', 'dPlim_h': 'dP_hot_limit_frac',
    'dPlim_c': 'dP_cold_limit_frac'}
_NONFINITE = {'NaN': math.nan, 'Infinity': math.inf, '-Infinity': -math.inf}


def _float(value):
    if isinstance(value, float) and not math.isfinite(value):
        return 'NaN' if math.isnan(value) else 'Infinity' if value > 0 else '-Infinity'
    return value


def _read_float(value):
    return _NONFINITE[value] if isinstance(value, str) else value


def _tuples(value):
    """Restore the tuple sequences of a diagnostic record (see run_control.diagnostics.record_value)."""
    if isinstance(value, dict):
        return {key: _tuples(item) for key, item in value.items()}
    if isinstance(value, list):
        return tuple(_tuples(item) for item in value)
    return value


def _run_status(status, convert):
    passes = status.get('passes')
    if passes is None:
        return dict(status)
    return dict(status, passes=[dict(item, residual=convert(item['residual'])) for item in passes])


def _condition(row):
    values = {}
    for key, value in row.items():
        if key in _CONDITION_FLOATS:
            value = _float(value)
        elif key == 'run_status':
            value = _run_status(value, _float)
        values[_CONDITION[key]] = value
    return values


def _read_condition(row):
    names = {name: key for key, name in _CONDITION.items()}
    values = {}
    for name, value in row.items():
        key = names[name]
        if key in _CONDITION_FLOATS:
            value = _read_float(value)
        elif key == 'run_status':
            value = _run_status(value, _read_float)
        elif key in _RECORDS:
            value = _tuples(value)
        values[key] = value
    return values


def candidate_row(design):
    """Return the record row of one evaluated candidate."""
    row = {}
    for key, name in _CANDIDATE.items():
        value = getattr(design, key)
        if key in _CANDIDATE_FLOATS:
            value = _float(value)
        elif key == 'percase':
            value = [_condition(item) for item in value]
        row[name] = value
    if getattr(design, 'drag_basis', None) is not None:
        row['drag_basis'] = design.drag_basis
    return row


def design(row):
    """Rebuild the Design of one record row. Other row keys, for example claims, are not read."""
    values = {}
    for key, name in _CANDIDATE.items():
        value = row[name]
        if key in _CANDIDATE_FLOATS:
            value = _read_float(value)
        elif key == 'percase':
            value = [_read_condition(item) for item in value]
        elif key == 'details':
            value = _tuples(value)
        values[key] = value
    out = Design(**values)
    if 'drag_basis' in row:
        out.drag_basis = row['drag_basis']
    return out


def case_row(case):
    return {name: _float(getattr(case, key)) for key, name in _CASE.items()}


def design_case(row):
    """Restore one operating condition from a Quick Design record."""
    from .cases import DesignCase
    return DesignCase(**{key: _read_float(row[name]) if key not in ('hot_fluid', 'cold_fluid') else row[name]
                         for key, name in _CASE.items()})


def write(path, *, cases_file, cases, options, designs, termination_reason, elapsed_s, provenance,
          verification_3d=None):
    """Publish the record of one search. provenance is the study source snapshot or a not_recorded value."""
    value = dict(
        format=FORMAT,
        inputs=dict(cases_file=cases_file, cases=[case_row(case) for case in cases], options=options),
        termination_reason=termination_reason, partial=termination_reason != 'completed',
        elapsed_s=elapsed_s, provenance=provenance, physical_validation='not_established', screening=True,
        rows=[candidate_row(item) for item in designs])
    if verification_3d is not None:
        value['verification_3d'] = verification_3d
    write_text(path, json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


def read(path):
    """Read a record file and check its format tag."""
    value = read_json(path)
    if value.get('format') != FORMAT:
        raise ValueError(f'unsupported Quick Design record format: {value.get("format")!r}')
    if 'verification_3d' in value:
        v = value['verification_3d']
        if not isinstance(v, dict) or v.get('format') != 'quick_design_verify_3d_v1':
            raise ValueError(
                f'unsupported Quick Design 3D verification format: '
                f'{None if not isinstance(v, dict) else v.get("format")!r}'
            )
    return value


def case_limits(record):
    """Return the pressure-drop limit of each case, in the keys of the GUI result."""
    return [dict(case=row['case'], dPlim_h=_read_float(row['dP_hot_limit_frac']),
                 dPlim_c=_read_float(row['dP_cold_limit_frac'])) for row in record['inputs']['cases']]
