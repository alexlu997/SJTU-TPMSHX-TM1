"""Borrow saved result evidence and arrays from the solver C interface."""
import ctypes as ct

import numpy as np

from .. import _native_result as core
from .._native_values import PackedArray, PackedLabels, _Array, _Diagnostics, _Labels, _OPERATIONS

P = ct.POINTER
S, I, Z, D = ct.c_char_p, ct.c_int, ct.c_size_t, ct.c_double
AP, LP, DP = P(_Array), P(_Labels), P(D)


def record(name, fields):
    return type(name, (ct.Structure,), {'_fields_': fields})


Named = record('Named', [('name', S), ('value', _Array)])


Gate = record('Gate', [('name', S), ('value', I), ('recorded_number', DP), ('recorded_integer', P(ct.c_int64)), ('recorded_text', S)])
Grid = record('Grid', [('widths', AP * 3)])
Declaration = record('Declaration', [('name', S), ('unit', S), ('state', S)])
Pressure = record('Pressure', [('pressure', AP), ('grid', Grid), ('inlet_fraction', AP),
    ('outlet_fraction', AP), ('outlet_geom_fraction', AP), ('reference', DP),
    ('inlet_absolute', DP), ('outlet_absolute', DP), ('unit', S)])
Phase = record('Phase', [('name', S), ('solved', I), ('residual', AP),
    ('advective_out', P(Named)), ('diffusive_out', P(Named)),
    ('advective_count', Z), ('diffusive_count', Z), ('source_integral', AP)])
Energy = record('Energy', [('definition', S), ('power_units', S), ('physical_dimension', I),
    ('physical_boundary_complete', I), ('phases', P(Phase)), ('phase_count', Z), ('prescribed_b_power', AP)])
ModelSide = record('ModelSide', [('physical_boundary_complete', I), ('staggered_power', AP),
    ('staggered_count', Z), ('boundary_power', P(Named)), ('boundary_count', Z)])
Model = record('Model', [('passed', I), ('physical_boundary_complete', I), ('sides', ModelSide * 2)])
TrueH = record('TrueH', [('energy_algorithm', S), ('boundary_power_units', S),
    ('energy_algorithm_version', P(I)), ('physical_boundary_complete', I),
    ('enthalpy', AP * 2), ('inlet_enthalpy', DP * 2), ('mass', AP * 2), ('mass_count', Z * 2),
    ('boundary_power', P(Named) * 2), ('boundary_count', Z * 2), ('invalid_version_type', I)])
Thermal = record('Thermal', [('mass', AP * 2), ('mass_count', Z * 2), ('energy', P(Energy)),
    ('temperature', P(Energy)), ('true_h', P(TrueH)), ('model_h', P(Model)), ('report_direction', P(I) * 2)])
Fine = record('Fine', [('grid', Grid), ('fields', P(Named)), ('field_count', Z), ('thermal', Thermal),
    ('rho_cp', AP * 2), ('inlet_fraction', AP * 2), ('outlet_fraction', AP * 2), ('epsilon', AP), ('empty_record', I)])
TrueCertificate = record('TrueCertificate', [('converged', I), ('clip_counts', AP),
    ('ratios', DP * 2), ('tolerances', DP * 2)])
ModelLevel = record('ModelLevel', [('level', S), ('value', Model)])
ExecutionSide = record('ExecutionSide', [('side', S), ('fluid', S), ('solved', I)])
Range = record('Range', [('captured', I), ('side', S), ('quantity', S), ('constraint', S),
    ('stage', S), ('layout', S), ('unit', S), ('reason', S), ('source', P(S)), ('source_count', Z),
    ('bounds', D * 2), ('shape', P(Z)), ('rank', Z), ('size', Z), ('low', Z), ('high', Z), ('nonfinite', Z),
    ('minimum', P(D)), ('maximum', P(D)), ('minimum_index', P(Z)), ('maximum_index', P(Z))])
Required = record('Required', [('group', S), ('side', S), ('source', P(S)), ('source_count', Z)])
Applicability = record('Applicability', [('version', S), ('inlet', P(Range)), ('final_state', P(Range)),
    ('inlet_count', Z), ('final_count', Z), ('required', P(Required)), ('required_count', Z),
    ('inlet_recorded', I), ('scope_notes', P(S)), ('scope_note_count', Z)])
Quick = record('Quick', [(name, DP) for name in ('inlet_temperature', 'mass_flow', 'cp', 'rho', 'velocity', 'viscosity')])
Evidence = record('Evidence', [('abi_version', ct.c_uint32), ('struct_size', Z), ('result_id', S), ('dimension', I),
    ('metadata_dimension', P(I)), ('quantity_basis', S), ('mass_unit', S), ('mode', S), ('thermal_mode', S),
    ('temperature_transport', S), ('grid', Grid), ('fields', P(Named)), ('field_count', Z),
    ('field_metadata', P(Declaration)), ('field_metadata_count', Z), ('pressure', P(Pressure) * 2),
    ('thermal', Thermal), ('fine', P(Fine)), ('thermal_state', S), ('execution', S), ('converged', I),
    ('outer_index', P(I)), ('convergence_gates', P(Gate)), ('convergence_gate_count', Z),
    ('true_h_certificate', P(TrueCertificate)), ('model_certificates', P(ModelLevel)), ('model_certificate_count', Z),
    ('strict_ratios', P(D) * 4), ('source_power', P(D) * 2), ('model_active_b', I), ('richardson_extrapolated', I),
    ('execution_version', S), ('executed_sides', P(ExecutionSide)), ('executed_side_count', Z),
    ('applicability', P(Applicability)), ('active_fluids', I * 2), ('direction', P(I) * 2),
    ('inlet_temperature', DP * 2), ('inlet_geom_fraction', AP * 2), ('outlet_geom_fraction', AP * 2),
    ('rho_cp', AP * 2), ('parameter_epsilon', AP), ('design_epsilon', AP), ('split_a', DP), ('solid_density', DP),
    ('quick_model', S), ('arrangement', S), ('quick', Quick * 2), ('hydraulic_diameter', DP),
    ('absent_records', P(S)), ('absent_record_count', Z), ('model_certificate_error', S)])
InputError = record('InputError', [('value', ct.c_void_p), ('cause', ct.c_uint32),
    ('message', S), ('token', ct.c_uint64)])
HostError = record('HostError', [('cause', ct.c_uint32), ('error_number', ct.c_int32),
    ('token', ct.c_uint64), ('message', S)])
Events = ct.CFUNCTYPE(I, ct.c_void_p, P(_Diagnostics), P(HostError))
QuickAccess = record('QuickAccess', [('boundary_access', P(I)), ('properties_access', P(I)), ('pressure_access', P(I))])
Input = record('Input', [('abi_version', ct.c_uint32), ('struct_size', Z), ('evidence', P(Evidence)),
    ('errors', P(InputError)), ('error_count', Z), ('none_values', P(ct.c_void_p)), ('none_count', Z),
    ('solid_density', AP), ('split_a', AP), ('inlet_temperature', AP * 2), ('invalid_mode_repr', S),
    ('physical_dimension_index', P(I)), ('physical_dimension_slice', P(I)), ('qualification_error', P(I)),
    ('quick_access_recorded', I), ('quick_access', QuickAccess * 2),
    ('context', ct.c_void_p), ('events', Events)])


def _call(library, name, types, *arguments, stacklevel=4):
    function = library[name]
    function.argtypes = [*types, P(_Diagnostics), P(ct.c_char), Z]
    function.restype = I
    diagnostics, error = _Diagnostics(), ct.create_string_buffer(4096)
    status = function(*arguments, ct.byref(diagnostics), error, len(error))
    if diagnostics.reserved or diagnostics.event_count > 64:
        raise RuntimeError('native result returned invalid diagnostics')
    events = []
    for event in diagnostics.events[:diagnostics.event_count]:
        if event.reserved or event.flags > 15 or event.scalar > 1 or event.operation not in _OPERATIONS:
            raise RuntimeError('native result returned an invalid floating-point event')
        events.append((event.flags, event.operation, event.scalar))
    core.notify(events, stacklevel=stacklevel)
    core.check(status, diagnostics.python_cause, diagnostics.error_number, error.value.decode('utf-8', errors='replace'))


def ports_complete(mass, direction, inlet, outlet, *, solver_library):
    """Read port completeness from the selected solver."""
    faces = [PackedArray(value) for value in mass]
    masks = [PackedArray(np.asarray(value, dtype=np.float64)) for value in (inlet, outlet)]
    complete = ct.c_uint32()
    _call(solver_library, 'tpmshx_stage_ports_complete_v1', [ct.POINTER(_Array), Z, ct.c_uint32, ct.POINTER(_Array), ct.POINTER(ct.c_uint32)],
                (_Array * len(faces))(*(face.raw for face in faces)), len(faces), direction,
                (_Array * 2)(*(mask.raw for mask in masks)), ct.byref(complete))
    return bool(complete.value)


_ZoneTemperatures = record('ZoneTemperatures', [('cells', Z), ('mean', D * 3),
    ('deviation', D * 3), ('minimum', D * 2), ('maximum', D * 2)])


def zone_temperatures(widths, temperatures, zone_id, zones, lengths, fractions, *,
                      library, stacklevel):
    """Read the native area-weighted summary for each saved zone."""
    widths = [PackedArray(value) for value in widths]
    fields = [PackedArray(value) for value in temperatures]
    labels = PackedLabels(zone_id)
    output = (_ZoneTemperatures * len(zones))()
    boundaries = [(D * len(axis))(*axis) for axis in fractions]
    positions = [(D * len(axis))() for axis in fractions]
    _call(library, 'tpmshx_stage_run_2d_zone_temperatures_v1', [AP, LP, AP, Z, P(_ZoneTemperatures), D, D, P(D), Z, P(D), P(D), Z, P(D)],
              (_Array * 2)(*[value.raw for value in widths]), ct.byref(labels.raw),
              (_Array * 3)(*[value.raw for value in fields]), len(zones), output, *lengths,
              boundaries[0], len(boundaries[0]), positions[0], boundaries[1], len(boundaries[1]), positions[1],
              stacklevel=stacklevel)
    rows = ((row.cells, row.mean, row.deviation, row.minimum, row.maximum) for row in output)
    return core.zone_report(zones, rows, *positions)
