"""Read stored FieldResult values for the independent result module."""
from collections.abc import Mapping
import math
import operator
from typing import Any

import numpy as np

from tm1.data_types.numeric_inputs import reject_boolean
from tm1.model_configs.model_parameters import df_transfer_flag_name

from . import _native_result as core
from ._native_diagnostics import result_host_causes

_ERRORS = (TypeError, ValueError, OverflowError, KeyError, IndexError, AttributeError)
_MISSING = object()
_REQUIRED = object()


class _Fault:
    cause: int
    message: str
    token: int
    shape: tuple[int, ...]

    def __init__(self, error):
        self.error = error


def _read(values, key, default=_REQUIRED):
    if isinstance(values, _Fault):
        return values
    try:
        return values[key] if default is _REQUIRED else values.get(key, default)
    except (KeyError, TypeError, IndexError, AttributeError) as error:
        return _Fault(error)


def _cause(error):
    for exception, cause in result_host_causes():
        if isinstance(error, exception):
            return cause
    return 8


def _text(value):
    return value.encode('utf-8').partition(b'\0')[0].decode('utf-8')


def _equality_flag(value):
    try:
        if isinstance(value, _Fault):
            raise value.error
        if value is None or value is _MISSING:
            return -1, None
        if type(value) is bool:
            return int(value), None
        return (-3 if False == value else -2), None
    except (TypeError, ValueError, KeyError, IndexError, AttributeError) as error:
        return -2, error


def _truth(value):
    if value is None or value is _MISSING:
        return -1
    if type(value) is bool:
        return int(value)
    if value == False:
        return -3
    return -2 if value else -5


class _Evidence:
    def __init__(self):
        self.exceptions = {}
        self.borrowed_gates = {}

    def token(self, error):
        token = len(self.exceptions) + 1
        # Contexts and group members can also retain borrowed fields through frames.
        pending, visited = [error], set()
        while pending:
            current = pending.pop()
            if id(current) in visited:
                continue
            visited.add(id(current))
            BaseException.with_traceback(current, None)
            # Read stored relations without calling an exception subclass accessor.
            relations = (BaseException.__dict__['__cause__'].__get__(current),
                         BaseException.__dict__['__context__'].__get__(current))
            pending.extend(value for value in relations if value is not None)
            if isinstance(current, BaseExceptionGroup):
                pending.extend(BaseExceptionGroup.__dict__['exceptions'].__get__(current))
        self.exceptions[token] = error
        return token

    def fault(self, error, shape=()):
        marker = _Fault(None)
        marker.cause, marker.message, marker.token = _cause(error), str(error), self.token(error)
        marker.shape = shape
        return marker

    def convert(self, value, convert, *, allow_none=True):
        if value is _MISSING or (value is None and allow_none):
            return None
        try:
            if isinstance(value, _Fault):
                raise value.error
            return convert(value)
        except _ERRORS as error:
            return self.fault(error)

    def scalar(self, value):
        return self.convert(value, core.scalar, allow_none=False)

    def number(self, value):
        return self.convert(value, _double)

    def integer(self, value):
        return self.convert(value, _int32)

    def text(self, value):
        return self.convert(value, _text)

    def label_text(self, value):
        if value is _MISSING or isinstance(value, _Fault):
            return self.text(value)
        if type(value) is str and '\0' not in value:
            try:
                return _text(value)
            except UnicodeEncodeError:
                pass
        return ''

    def flag(self, value):
        if isinstance(value, _Fault):
            return self.fault(value.error)
        return int(value) if type(value) is bool else -1 if value is None else -2

    def array(self, value, *, finite_protocol=False):
        if value is _MISSING:
            return None
        try:
            if isinstance(value, _Fault):
                raise value.error
            return core.array(value)
        except _ERRORS as error:
            failure = error
            if finite_protocol and not isinstance(value, _Fault):
                try:
                    np.isfinite(np.asarray(value))
                except (TypeError, ValueError) as finite_error:
                    failure = finite_error
            try:
                shape = np.shape(value) if not isinstance(value, _Fault) else ()
            except (TypeError, ValueError):
                shape = ()
            return self.fault(failure, shape)

    def arrays(self, values):
        return self.convert(values, lambda items: [self.array(value) for value in items], allow_none=False)

    def named(self, values, *, finite_keys=()):
        return self.convert(values, lambda items: {
            _text(name): self.array(value, finite_protocol=name in finite_keys)
            for name, value in items.items()}, allow_none=False)

    def grid(self, value):
        return [self.array(_read(value, 'd' + axis, _MISSING)) for axis in 'xyz']

    def pressure(self, value):
        output = dict(grid=self.grid(value), pressure=self.array(_read(value, 'P', _MISSING)))
        for member, names in (('inlet_fraction', ('inlet_frac', 'inlet_fraction')),
                              ('outlet_fraction', ('outlet_frac', 'outlet_fraction')),
                              ('outlet_geom_fraction', ('outlet_geom_frac',))):
            fraction = _read(value, names[0], _MISSING)
            if fraction is _MISSING and len(names) == 2:
                fraction = _read(value, names[1], _MISSING)
            output[member] = self.array(fraction)
        reference = _read(value, 'P_ref_abs', _read(value, 'reference_abs_Pa', _MISSING))
        output.update(reference=self.scalar(reference), inlet_absolute=self.scalar(_read(value, 'inlet_absolute_Pa', _MISSING)),
                      outlet_absolute=self.scalar(_read(value, 'outlet_absolute_Pa', _MISSING)),
                      unit=self.text(_read(value, 'unit', None)))
        return output

    def energy(self, value):
        output = dict(definition=self.text(_read(value, 'definition')), power_units=self.text(_read(value, 'power_units')),
                      physical_dimension=_int32(value['physical_dimension']),
                      physical_boundary_complete=_truth(value['physical_boundary_complete']), phases={})
        for name, solved in value['solved'].items():
            residual = _read(_read(value, 'residual'), name)
            source = _read(_read(value, 'source_integral'), name)
            phase = dict(solved=_truth(solved), residual=self.array(_MISSING if residual is None else residual),
                         source_integral=self.array(_MISSING if source is None else source))
            for member in ('advective_out', 'diffusive_out'):
                powers = _read(_read(value, member), name)
                phase[member] = self.named({} if powers is None else powers)
            output['phases'][_text(name)] = phase
        output['prescribed_b_power'] = self.array(_read(value, 'prescribed_b_power'))
        return output

    def model(self, value, certificate=None, *, required=False):
        certificate = value if certificate is None else certificate
        output = dict(passed=self.flag(_read(certificate, 'passed', _REQUIRED if required else None)),
                      physical_boundary_complete=self.flag(_read(certificate, 'physical_boundary_complete', None)),
                      sides=[])
        for side in 'AB':
            row = _read(value, side, _REQUIRED if required else {})
            recorded = _read(_read(certificate, 'sides', {}), side, row)
            info = dict(physical_boundary_complete=self.flag(
                _read(recorded, 'physical_boundary_complete', _REQUIRED if required else None)))
            if not required:
                info['staggered_power'] = self.arrays(_read(row, 'h_faces_W_per_m', ()))
                info['boundary_power'] = self.named({name: item for name, item in row.items()
                    if name not in ('physical_boundary_complete', 'h_faces_W_per_m', 'passed')})
            output['sides'].append(info)
        return output

    def true_h(self, value):
        version = _read(value, 'energy_algorithm_version', _MISSING)
        version_value = (version if version is _MISSING or isinstance(version, _Fault) or
                         (type(version) is int and -(1 << 31) <= version < (1 << 31)) else 0)
        output = dict(energy_algorithm=self.text(_read(value, 'energy_algorithm', None)),
                      boundary_power_units=self.text(_read(value, 'boundary_power_units', None)),
                      energy_algorithm_version=self.integer(version_value),
                      version_is_int=version is _MISSING or type(version) is int,
                      physical_boundary_complete=_truth(value['physical_boundary_complete'])
                      if 'physical_boundary_complete' in value else -4, sides=[])
        for side in 'AB':
            output['sides'].append(dict(enthalpy=self.array(_read(value, 'h_' + side, _MISSING)),
                inlet_enthalpy=self.scalar(_read(value, 'h_in_' + side, _MISSING)),
                mass=self.arrays(_read(value, 'mass_flux_' + side, ())),
                boundary_power=self.named(_read(_read(value, 'boundary_power', {}), side, {}))))
        return output

    def thermal(self, value, model_certificate=None):
        output: dict[str, Any] = dict(sides=[])
        for side in 'AB':
            mass = _read(value, 'mass_' + side, _MISSING)
            report = _read(_read(value, 'report', {}), side, {})
            output['sides'].append(dict(mass=self.arrays(()) if mass is _MISSING or mass is None else self.arrays(mass),
                mass_recorded=mass is not _MISSING, mass_none=mass is None,
                direction=self.integer(_read(report, 'direction', _MISSING))))
        for key in ('energy', 'temperature'):
            output[key] = self.convert(_read(value, key, None), self.energy)
        output['true_h'] = self.convert(_read(value, 'true_h', None), self.true_h)
        model = _read(value, 'model_h', _read(value, 'model_h_balance', None))
        output['model_h'] = self.convert(model, lambda row: self.model(row, model_certificate))
        return output

    def fine(self, value):
        fields = {name: value[name] for name in ('Ta', 'Tb', 'Ts', 'ucA', 'vcA', 'ucB', 'vcB')
                  if _read(value, name, None) is not None}
        return dict(grid=self.grid(value), thermal=self.thermal(value), empty_record=not value,
            fields=self.named(fields, finite_keys=('Ta', 'Tb', 'Ts')), epsilon=self.array(_read(value, 'eps', _MISSING)),
            sides=[dict(rho_cp=self.array(_read(value, 'rho_cp_' + side, _MISSING)),
                        inlet_fraction=self.array(_read(value, 'inlet_' + side, _MISSING)),
                        outlet_fraction=self.array(_read(value, 'outlet_' + side, _MISSING))) for side in 'AB'])

    def true_certificate(self, value):
        clips = _read(_read(value, 'enthalpy_clip_counts'), 'total')
        if isinstance(clips, _Fault):
            raise clips.error
        record = dict(clip_counts=self.array(clips), converged=self.flag(_read(value, 'converged')), sides=[])
        settings = _read(value, 'effective_settings')
        for name in ('coupled', 'equation'):
            row = _read(value, name + '_energy_balance')
            record['sides'].append((self.scalar(_read(row, 'ratio', _MISSING)),
                                    self.scalar(_read(settings, name + '_energy_tol', _MISSING))))
        return record

    def ranges(self, values):
        rows = []
        for value in values:
            row = dict(captured=_truth(value['captured']), side=self.text(value['side']),
                       quantity=self.text(value['quantity']), source=[self.text(item) for item in value['source']])
            for key in ('constraint', 'stage', 'layout', 'unit', 'reason'):
                row[key] = self.text(value.get(key))
            if value['captured'] is True:
                row['bounds'] = tuple(_double(item) for item in value['bounds'])
                row['shape'] = tuple(map(operator.index, value['shape']))
                for key in ('size', 'low', 'high', 'nonfinite'):
                    row[key] = operator.index(value[key])
                for key in ('minimum', 'maximum'):
                    item = value[key]
                    row[key] = None if item is None else (self.number(item[0]), tuple(map(operator.index, item[1])))
            rows.append(row)
        return rows

    def applicability(self, value):
        return dict(version=self.text(value['version']), inlet_recorded=_truth(value['inlet_recorded']),
                    inlet=self.ranges(value['inlet']), final=self.ranges(value['final']),
                    required=[(self.text(row['group']), self.text(row['side']), [self.text(key) for key in row['source']])
                              for row in value['required']], scope_notes=[self.text(item) for item in value['scope_notes']])

    def pack(self, result, query, declaration_dimension, raw_field_names, gate_names):
        metadata, flux = result.metadata, result.boundary_fluxes
        output = dict(result_id=_text(result.result_id),
                      applicability=self.convert(metadata.get('applicability_evidence'), self.applicability))
        if query == 1:
            return output
        try:
            dimension = declaration_dimension(result, query)
            try:
                ()[:dimension]
            except TypeError as error:
                output['physical_dimension_slice'] = self.fault(error)
            try:
                range(dimension)
            except TypeError as error:
                output['physical_dimension_index'] = self.fault(error)
            dimension = (2 if dimension == 2 else 3) if dimension in (2, 3) else 0
        except (KeyError, TypeError, ValueError, IndexError, AttributeError) as error:
            dimension = 0
            output['declaration_error'] = self.fault(error)
        output['dimension'] = dimension
        if 'dimension' in metadata:
            declared = metadata['dimension']
            output['metadata_dimension'] = declared if type(declared) is int and declared in (2, 3) else dimension
        mode = metadata.get('mode', 'full')
        if not isinstance(mode, str):
            output['invalid_mode_repr'] = _text(repr(mode))
        state, index = flux.get('state'), result.run_status.get('outer_index')
        parameters, diagnostics = metadata.get('parameters', {}), metadata.get('diagnostics', {})
        output.update(quantity_basis=self.text(metadata.get('quantity_basis')), mass_unit=self.text(flux.get('mass_unit')),
            mode=self.text(mode if isinstance(mode, str) else repr(mode)), thermal_mode=self.text(metadata.get('thermal_mode')),
            temperature_transport=self.text(metadata.get('temperature_transport')), grid=self.grid(result.grid),
            thermal_state=self.text(state) if isinstance(state, str) else None,
            outer_index=index if type(index) is int and -(1 << 31) <= index < (1 << 31) else None,
            thermal=self.thermal(flux, _read(diagnostics, 'model_h_balance', None) if dimension == 3 else None),
            fine=self.convert(flux.get('fine'), self.fine), sides=[])
        for side in 'AB':
            value = result.pressure_evidence.get(side)
            pressure = self.convert(value, self.pressure) if mode != 'quick_design' or isinstance(value, Mapping) else None
            output['sides'].append(dict(pressure=pressure))
        output['field_metadata'] = {_text(name): (self.text(_read(row, 'unit', '')),
            self.text(row.get('state')) if isinstance(row, Mapping) and isinstance(row.get('state'), str) else None)
            for name, row in result.field_metadata.items()}
        output['absent_records'] = _absent_records(metadata, flux)
        if query == 2:
            return output
        output['fields'] = self.named(result.fields, finite_keys=raw_field_names(result.fields))
        self._qualification(output, result, diagnostics, parameters, dimension, gate_names)
        if query == 3:
            return output
        if mode == 'quick_design':
            self._quick(output, metadata, flux, result.pressure_evidence)
            return output
        for side, row in zip('AB', output['sides']):
            row['active'] = side in metadata.get('active_fluids', ('A', 'B'))
            row['direction'] = self.integer(_read(parameters, 'dir_' + side, _MISSING))
            temperature = _read(parameters, 'T_in' + side, _MISSING)
            row['inlet_temperature'], row['temperature_none'] = self.array(temperature), temperature is None
            openings = _read(_read(parameters, 'boundary_openings', {}), side, {})
            row['inlet_geom_fraction'] = self.array(_read(openings, 'in_geom_frac', _MISSING))
            row['outlet_geom_fraction'] = self.array(_read(openings, 'out_geom_frac', _MISSING))
            row['rho_cp'] = self.array(metadata.get('rho_cp_' + side, _MISSING))
        output['parameter_epsilon'] = self.array(_read(parameters, 'eps', _MISSING))
        output['design_epsilon'] = self.array(_read(metadata.get('design_fields', {}), 'eps_arr', _MISSING))
        output['split_a'] = self.array(metadata.get('split_A', _MISSING))
        output['solid_density'] = self.array(metadata.get('solid_density_kg_m3', _MISSING))
        return output

    def _quick(self, output, metadata, flux, pressures):
        parameters, properties = _read(metadata, 'parameters'), _read(metadata, 'properties')
        output['quick_model'] = self.label_text(_read(metadata, 'model'))
        output['arrangement'] = self.label_text(_read(parameters, 'arrangement'))
        output['hydraulic_diameter'] = self.scalar(_read(parameters, 'D_h'))
        for side, row in zip('AB', output['sides']):
            boundary, props, pressure = _read(flux, side), _read(properties, side), _read(pressures, side)
            row['access'] = [self.fault(item.error) if isinstance(item, _Fault) else 1 for item in (boundary, props, pressure)]
            row['quick'] = [self.scalar(_read(source, key)) for source, key in (
                (boundary, 'inlet_temperature_K'), (boundary, 'mass_flow_kg_s'), (boundary, 'cp_J_kgK'),
                (props, 'rho'), (boundary, 'velocity_m_s'), (props, 'mu'))]
            if row['pressure'] is None and not isinstance(pressure, _Fault):
                row['pressure'] = dict(inlet_absolute=self.scalar(_read(pressure, 'inlet_absolute_Pa')),
                                       outlet_absolute=self.scalar(_read(pressure, 'outlet_absolute_Pa')))

    def _qualification(self, output, result, diagnostics, parameters, dimension, gate_names):
        detail = _read(diagnostics, 'convergence_detail', {})
        if isinstance(detail, _Fault):
            output['qualification_error'] = self.fault(detail.error)
            return
        state = result.run_status.get('execution')
        output['execution'] = self.text(state if state is None or isinstance(state, str) else repr(state))
        flag, error = _equality_flag(result.run_status.get('converged'))
        output['converged'] = (flag, self.fault(error) if error is not None else None)
        gates = output['gates'] = {}
        for name in gate_names:
            if name not in detail:
                continue
            value = detail[name]
            flag, error = _equality_flag(value)
            recorded: int | float | str | None = None
            if type(value) is int and -(1 << 63) <= value < (1 << 63):
                recorded = value
            elif type(value) is float and not math.isnan(value):
                recorded = value
            elif type(value) is str and '\0' not in value:
                try:
                    recorded = _text(value)
                    if value == '':
                        flag = -5
                except UnicodeEncodeError:
                    self.borrowed_gates[name] = value
            elif value is not None and type(value) is not bool:
                self.borrowed_gates[name] = value
            gates[name] = (flag, self.fault(error) if error is not None else None, recorded)
        output['true_h_certificate'] = self.convert(_read(diagnostics, 'true_h_balance', None), self.true_certificate)
        model = _read(diagnostics, 'model_h_balance', _MISSING)
        levels = output['model_certificates'] = {}
        try:
            if isinstance(model, _Fault):
                raise model.error
            if dimension == 2 and model is not _MISSING:
                for level, row in model.items():
                    levels[_text(level)] = self.model(row, required=True)
            elif dimension == 3 and model is not _MISSING and model is not None:
                levels['main'] = self.model({}, model)
        except _ERRORS as error:
            output['model_certificate_error'] = self.fault(error)
        output['strict_ratios'] = [self.number(_read(diagnostics, name, None)) for name in (
            'eps_A_strict', 'eps_A_strict_cellmax', 'eps_B_strict', 'eps_B_strict_cellmax')]
        output['source_power'] = [self.number(_read(diagnostics, 'Q_s' + side, None)) for side in 'AB']
        active = _read(parameters, 'fluid_B_cfg')
        output['model_active_b'] = self.fault(active.error) if isinstance(active, _Fault) else int(active is not None)
        output['richardson'] = _truth(_read(_read(diagnostics, 'richardson_info', {}), 'extrapolated', None))
        execution = result.metadata.get('execution_record', {})
        output['execution_version'] = self.label_text(_read(execution, 'version', None))
        sides = _read(execution, 'sides', {})
        access = _read(sides, 'A', {})
        if isinstance(access, _Fault):
            output['execution_sides_access_error'] = self.fault(access.error)
        try:
            if isinstance(sides, _Fault):
                raise sides.error
            if not isinstance(sides, Mapping):
                set(sides)
                sides.values()
            records = list(sides.items())
        except (TypeError, ValueError, KeyError, IndexError, AttributeError) as error:
            output['execution_sides_error'] = self.fault(error)
            return
        executed = output['executed_sides'] = {}
        for name, row in records:
            value = _read(row, 'solved', None)
            flag = self.flag(value)
            if value is not None and type(value) is not bool and not isinstance(value, _Fault):
                try:
                    flag = -2 if bool(value) else -5
                except (TypeError, ValueError) as error:
                    flag = self.fault(error)
            executed[_text(name)] = self.text(_read(row, 'fluid', None)), flag
        transfer_flags, speed_extrapolation_flags = _collect_c1_flags(result.metadata, parameters, result.grid)
        output['transfer_flags'] = transfer_flags
        output['speed_extrapolation_flags'] = speed_extrapolation_flags


def _collect_c1_flags(metadata, parameters, grid=None):
    """Split recorded D-F transfer flags from speed-extrapolation flags for strict C1 blocking."""
    from tm1.data_types.persistence_validation import audit_study_rule_c
    transfer_flags: list[str] = []
    speed_flags: list[str] = []
    if not isinstance(metadata, Mapping):
        return transfer_flags, speed_flags
    df_app = parameters.get('df_application') if isinstance(parameters, Mapping) else None
    flow_inputs = parameters.get('flow_inputs') if isinstance(parameters, Mapping) else None
    df_meta = metadata.get('df_metadata')

    def _add_transfer(tag: str) -> None:
        text = _text(tag)
        if text not in transfer_flags:
            transfer_flags.append(text)

    study_kind, layer_a, layer_b, rule_c_issues = audit_study_rule_c(metadata, grid)
    if rule_c_issues:
        _add_transfer('graded_t_provenance_invalid' if study_kind == 'graded_t' else 'graded_l_provenance_invalid')
    if layer_a or layer_b:
        _add_transfer(
            'graded_t_uncalibrated_closures' if study_kind == 'graded_t' else 'graded_l_uncalibrated_closures'
        )
        if study_kind == 'graded_lt_sensitivity':
            _add_transfer('graded_lt_sensitivity_mode')
    for side in ('A', 'B'):
        sources = []
        if isinstance(df_app, Mapping) and isinstance(df_app.get(side), Mapping):
            sources.append(df_app[side])
        if isinstance(df_meta, Mapping) and isinstance(df_meta.get(side), Mapping):
            sources.append(df_meta[side])
        if isinstance(flow_inputs, Mapping):
            fi = flow_inputs.get(side)
            if isinstance(fi, Mapping) and isinstance(fi.get('metadata'), Mapping):
                sources.append(fi['metadata'])
        for src in sources:
            policy = src.get('transfer_policy')
            if isinstance(policy, str) and policy:
                _add_transfer(f'{side}:transfer_policy={policy}')
            for key in ('size_transfer', 'port_transfer', 'geometry_extrapolation'):
                if src.get(key) is True:
                    _add_transfer(f'{side}:{key}')
            raw_flags = src.get('transfer_flags')
            if isinstance(raw_flags, (list, tuple)):
                for item in raw_flags:
                    label = str(item).strip()
                    if not label:
                        continue
                    mapped = df_transfer_flag_name(label)
                    if mapped is not None:
                        _add_transfer(f'{side}:{mapped}')
                    else:
                        _add_transfer(f'{side}:transfer_flag={label}')
            elif isinstance(raw_flags, str) and raw_flags.strip():
                label = raw_flags.strip()
                mapped = df_transfer_flag_name(label)
                _add_transfer(f'{side}:{mapped}' if mapped is not None else f'{side}:transfer_flag={label}')
            if src.get('extrapolated') is True:
                tag = _text(f'{side}:df_velocity_extrapolated')
                if tag not in speed_flags:
                    speed_flags.append(tag)
    if isinstance(df_meta, Mapping):
        policy = df_meta.get('transfer_policy')
        if isinstance(policy, str) and policy:
            _add_transfer(f'df_metadata:transfer_policy={policy}')
        raw_top = df_meta.get('transfer_flags')
        if isinstance(raw_top, (list, tuple)):
            for item in raw_top:
                label = str(item).strip()
                if label:
                    _add_transfer(f'df_metadata:transfer_flag={label}')
        elif isinstance(raw_top, str) and raw_top.strip():
            _add_transfer(f'df_metadata:transfer_flag={raw_top.strip()}')
    return transfer_flags, speed_flags


def _int32(value):
    integer = operator.index(value)
    return ((integer + 2**31) % 2**32) - 2**31


def _double(value):
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f'must be real number, not {type(value).__name__}')
    return float(value)


def _absent_records(metadata, flux):
    paths: tuple[str, ...] = ('metadata.parameters', 'metadata.properties', 'metadata.design_fields', 'metadata.diagnostics',
             'metadata.diagnostics.richardson_info', 'metadata.diagnostics.convergence_detail',
             'metadata.diagnostics.model_h_balance', 'metadata.parameters.boundary_openings',
             'metadata.parameters.boundary_openings.A', 'metadata.parameters.boundary_openings.B',
             'boundary_fluxes.report', 'boundary_fluxes.report.A', 'boundary_fluxes.report.B')
    paths += tuple(prefix + '.' + name for prefix in ('boundary_fluxes.energy', 'boundary_fluxes.temperature',
        'boundary_fluxes.fine.energy', 'boundary_fluxes.fine.temperature')
        for name in ('residual', 'source_integral', 'advective_out', 'diffusive_out'))
    paths += tuple(prefix + '.' + side for prefix in ('boundary_fluxes.model_h', 'boundary_fluxes.fine.model_h_balance')
                   for side in ('A', 'B'))
    paths += tuple('boundary_fluxes.true_h.' + name for name in ('boundary_power', 'boundary_power.A', 'boundary_power.B'))
    absent = []
    for path in paths:
        value = {'metadata': metadata, 'boundary_fluxes': flux}
        for key in path.split('.'):
            if not isinstance(value, Mapping) or key not in value:
                absent.append(path)
                break
            value = value[key]
    return absent


def _zone_temperatures(widths, temperatures, zone_id, zones, lengths, fractions, *, stacklevel=4):
    rows, x, y = core.call('zone_temperatures', [core.array(value) for value in widths], [core.array(value) for value in temperatures],
        core.labels(zone_id), len(zones), *(reject_boolean(value) for value in lengths),
        *(core.array(axis) for axis in fractions), stacklevel=stacklevel)
    return core.zone_report(zones, rows, x, y)
