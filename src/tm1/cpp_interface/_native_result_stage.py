from collections.abc import Mapping
import math, operator
from typing import Any
import numpy as np
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.model_configs.model_parameters import df_transfer_flag_name
from . import _native_result as core
from ._native_diagnostics import result_host_causes

_ERRORS = (TypeError, ValueError, OverflowError, KeyError, IndexError, AttributeError)
_READ_ERRORS = (KeyError, TypeError, IndexError, AttributeError)
_MISSING, _REQUIRED = object(), object()

class _Fault:
    cause: int; message: str; token: int; shape: tuple[int, ...]
    def __init__(self, error): self.error = error
def _read(values, key, default=_REQUIRED):
    if isinstance(values, _Fault): return values
    try: return values[key] if default is _REQUIRED else values.get(key, default)
    except _READ_ERRORS as error: return _Fault(error)
def _cause(error): return next((c for exc, c in result_host_causes() if isinstance(error, exc)), 8)
def _text(value): return value.encode('utf-8').partition(b'\0')[0].decode('utf-8')
def _int32(value): return ((operator.index(value) + 2**31) % 2**32) - 2**31
def _double(value):
    if isinstance(value, (str, bytes, bytearray)): raise TypeError(f'must be real number, not {type(value).__name__}')
    return float(value)
def _equality_flag(value):
    try:
        if isinstance(value, _Fault): raise value.error
        if value is None or value is _MISSING: return -1, None
        return (int(value), None) if type(value) is bool else (-3 if False == value else -2, None)
    except (TypeError, ValueError, KeyError, IndexError, AttributeError) as error:
        return -2, error
def _truth(value):
    if value is None or value is _MISSING: return -1
    if type(value) is bool: return int(value)
    return -3 if value == False else (-2 if value else -5)

class _Evidence:
    def __init__(self): self.exceptions, self.borrowed_gates = {}, {}
    def token(self, error):
        token, pending, visited = len(self.exceptions) + 1, [error], set()
        while pending:
            cur = pending.pop()
            if id(cur) in visited: continue
            visited.add(id(cur))
            BaseException.with_traceback(cur, None)
            pending.extend(r for a in ('__cause__', '__context__') if (r := BaseException.__dict__[a].__get__(cur)) is not None)
            if isinstance(cur, BaseExceptionGroup): pending.extend(BaseExceptionGroup.__dict__['exceptions'].__get__(cur))
        self.exceptions[token] = error
        return token
    def fault(self, error, shape=()):
        m = _Fault(None)
        m.cause, m.message, m.token, m.shape = _cause(error), str(error), self.token(error), shape
        return m
    def convert(self, value, convert, *, allow_none=True):
        if value is _MISSING or (value is None and allow_none): return None
        try:
            if isinstance(value, _Fault): raise value.error
            return convert(value)
        except _ERRORS as error: return self.fault(error)
    def scalar(self, v): return self.convert(v, core.scalar, allow_none=False)
    def number(self, v): return self.convert(v, _double)
    def integer(self, v): return self.convert(v, _int32)
    def text(self, v): return self.convert(v, _text)
    def arrays(self, v): return self.convert(v, lambda xs: [self.array(x) for x in xs], allow_none=False)
    def grid(self, v): return [self.array(_read(v, 'd' + ax, _MISSING)) for ax in 'xyz']
    def named(self, values, *, finite_keys=()):
        return self.convert(values, lambda items: {
            _text(k): self.array(v, finite_protocol=k in finite_keys) for k, v in items.items()}, allow_none=False)
    def label_text(self, value):
        if value is _MISSING or isinstance(value, _Fault): return self.text(value)
        if type(value) is str and '\0' not in value:
            try: return _text(value)
            except UnicodeEncodeError: pass
        return ''
    def flag(self, value):
        if isinstance(value, _Fault): return self.fault(value.error)
        return int(value) if type(value) is bool else -1 if value is None else -2
    def array(self, value, *, finite_protocol=False):
        if value is _MISSING: return None
        try:
            if isinstance(value, _Fault): raise value.error
            return core.array(value)
        except _ERRORS as error:
            failure, shape = error, ()
            if not isinstance(value, _Fault):
                if finite_protocol:
                    try: np.isfinite(np.asarray(value))
                    except (TypeError, ValueError) as fe: failure = fe
                try: shape = np.shape(value)
                except (TypeError, ValueError): pass
            return self.fault(failure, shape)
    def pressure(self, value):
        out = dict(grid=self.grid(value), pressure=self.array(_read(value, 'P', _MISSING)))
        for member, names in (('inlet_fraction', ('inlet_frac', 'inlet_fraction')),
                              ('outlet_fraction', ('outlet_frac', 'outlet_fraction')),
                              ('outlet_geom_fraction', ('outlet_geom_frac',))):
            frac = _read(value, names[0], _MISSING)
            if frac is _MISSING and len(names) == 2: frac = _read(value, names[1], _MISSING)
            out[member] = self.array(frac)
        out.update(
            reference=self.scalar(_read(value, 'P_ref_abs', _read(value, 'reference_abs_Pa', _MISSING))),
            inlet_absolute=self.scalar(_read(value, 'inlet_absolute_Pa', _MISSING)),
            outlet_absolute=self.scalar(_read(value, 'outlet_absolute_Pa', _MISSING)),
            unit=self.text(_read(value, 'unit', None)))
        return out
    def energy(self, value):
        phases = {}
        for name, solved in value['solved'].items():
            res, src = _read(_read(value, 'residual'), name), _read(_read(value, 'source_integral'), name)
            phases[_text(name)] = dict(
                solved=_truth(solved), residual=self.array(_MISSING if res is None else res),
                source_integral=self.array(_MISSING if src is None else src),
                **{m: self.named({} if (p := _read(_read(value, m), name)) is None else p) for m in ('advective_out', 'diffusive_out')})
        return dict(definition=self.text(_read(value, 'definition')), power_units=self.text(_read(value, 'power_units')),
                    physical_dimension=_int32(value['physical_dimension']),
                    physical_boundary_complete=_truth(value['physical_boundary_complete']),
                    phases=phases, prescribed_b_power=self.array(_read(value, 'prescribed_b_power')))
    def model(self, value, certificate=None, *, required=False):
        cert, default = value if certificate is None else certificate, _REQUIRED if required else None
        sides = []
        for s in 'AB':
            row = _read(value, s, _REQUIRED if required else {})
            rec = _read(_read(cert, 'sides', {}), s, row)
            info = dict(physical_boundary_complete=self.flag(_read(rec, 'physical_boundary_complete', default)))
            if not required:
                info['staggered_power'] = self.arrays(_read(row, 'h_faces_W_per_m', ()))
                info['boundary_power'] = self.named({k: v for k, v in row.items()
                                                     if k not in ('physical_boundary_complete', 'h_faces_W_per_m', 'passed')})
            sides.append(info)
        return dict(passed=self.flag(_read(cert, 'passed', default)),
                    physical_boundary_complete=self.flag(_read(cert, 'physical_boundary_complete', None)), sides=sides)
    def true_h(self, value):
        ver = _read(value, 'energy_algorithm_version', _MISSING)
        ver_val = ver if ver is _MISSING or isinstance(ver, _Fault) or (type(ver) is int and -(1 << 31) <= ver < (1 << 31)) else 0
        return dict(
            energy_algorithm=self.text(_read(value, 'energy_algorithm', None)),
            boundary_power_units=self.text(_read(value, 'boundary_power_units', None)),
            energy_algorithm_version=self.integer(ver_val), version_is_int=ver is _MISSING or type(ver) is int,
            physical_boundary_complete=_truth(value['physical_boundary_complete']) if 'physical_boundary_complete' in value else -4,
            sides=[dict(enthalpy=self.array(_read(value, 'h_' + s, _MISSING)),
                        inlet_enthalpy=self.scalar(_read(value, 'h_in_' + s, _MISSING)),
                        mass=self.arrays(_read(value, 'mass_flux_' + s, ())),
                        boundary_power=self.named(_read(_read(value, 'boundary_power', {}), s, {}))) for s in 'AB'])
    def thermal(self, value, model_certificate=None):
        sides = []
        for s in 'AB':
            mass, rep = _read(value, 'mass_' + s, _MISSING), _read(_read(value, 'report', {}), s, {})
            sides.append(dict(mass=self.arrays(()) if mass is _MISSING or mass is None else self.arrays(mass),
                              mass_recorded=mass is not _MISSING, mass_none=mass is None,
                              direction=self.integer(_read(rep, 'direction', _MISSING))))
        model = _read(value, 'model_h', _read(value, 'model_h_balance', None))
        out: dict[str, Any] = dict(
            sides=sides, true_h=self.convert(_read(value, 'true_h', None), self.true_h),
            model_h=self.convert(model, lambda row: self.model(row, model_certificate)),
            **{k: self.convert(_read(value, k, None), self.energy) for k in ('energy', 'temperature')})
        return out
    def fine(self, value):
        fields = {k: value[k] for k in ('Ta', 'Tb', 'Ts', 'ucA', 'vcA', 'ucB', 'vcB') if _read(value, k, None) is not None}
        return dict(
            grid=self.grid(value), thermal=self.thermal(value), empty_record=not value,
            fields=self.named(fields, finite_keys=('Ta', 'Tb', 'Ts')), epsilon=self.array(_read(value, 'eps', _MISSING)),
            sides=[dict(rho_cp=self.array(_read(value, 'rho_cp_' + s, _MISSING)),
                        inlet_fraction=self.array(_read(value, 'inlet_' + s, _MISSING)),
                        outlet_fraction=self.array(_read(value, 'outlet_' + s, _MISSING))) for s in 'AB'])
    def true_certificate(self, value):
        clips = _read(_read(value, 'enthalpy_clip_counts'), 'total')
        if isinstance(clips, _Fault): raise clips.error
        settings = _read(value, 'effective_settings')
        return dict(
            clip_counts=self.array(clips), converged=self.flag(_read(value, 'converged')),
            sides=[(self.scalar(_read(_read(value, n + '_energy_balance'), 'ratio', _MISSING)),
                    self.scalar(_read(settings, n + '_energy_tol', _MISSING))) for n in ('coupled', 'equation')])
    def ranges(self, values):
        rows = []
        for v in values:
            row = dict(captured=_truth(v['captured']), side=self.text(v['side']), quantity=self.text(v['quantity']),
                       source=[self.text(i) for i in v['source']],
                       **{k: self.text(v.get(k)) for k in ('constraint', 'stage', 'layout', 'unit', 'reason')})
            if v['captured'] is True:
                row.update(
                    bounds=tuple(_double(i) for i in v['bounds']), shape=tuple(map(operator.index, v['shape'])),
                    **{k: operator.index(v[k]) for k in ('size', 'low', 'high', 'nonfinite')},
                    **{k: None if v[k] is None else (self.number(v[k][0]), tuple(map(operator.index, v[k][1])))
                       for k in ('minimum', 'maximum')})
            rows.append(row)
        return rows
    def applicability(self, value):
        return dict(version=self.text(value['version']), inlet_recorded=_truth(value['inlet_recorded']),
                    inlet=self.ranges(value['inlet']), final=self.ranges(value['final']),
                    required=[(self.text(r['group']), self.text(r['side']), [self.text(k) for k in r['source']]) for r in value['required']],
                    scope_notes=[self.text(i) for i in value['scope_notes']])
    def pack(self, result, query, declaration_dimension, raw_field_names, gate_names):
        meta, flux = result.metadata, result.boundary_fluxes
        out = dict(result_id=_text(result.result_id), applicability=self.convert(meta.get('applicability_evidence'), self.applicability))
        if query == 1: return out
        try:
            dim = declaration_dimension(result, query)
            for key, probe in (('physical_dimension_slice', lambda d: ()[:d]), ('physical_dimension_index', range)):
                try: probe(dim)
                except TypeError as error: out[key] = self.fault(error)
            dim = (2 if dim == 2 else 3) if dim in (2, 3) else 0
        except (KeyError, TypeError, ValueError, IndexError, AttributeError) as error:
            dim, out['declaration_error'] = 0, self.fault(error)
        out['dimension'] = dim
        if 'dimension' in meta:
            d = meta['dimension']
            out['metadata_dimension'] = d if type(d) is int and d in (2, 3) else dim
        mode = meta.get('mode', 'full')
        if not isinstance(mode, str): out['invalid_mode_repr'] = _text(repr(mode))
        state, idx = flux.get('state'), result.run_status.get('outer_index')
        params, diags = meta.get('parameters', {}), meta.get('diagnostics', {})
        out.update(
            quantity_basis=self.text(meta.get('quantity_basis')), mass_unit=self.text(flux.get('mass_unit')),
            mode=self.text(mode if isinstance(mode, str) else repr(mode)), thermal_mode=self.text(meta.get('thermal_mode')),
            temperature_transport=self.text(meta.get('temperature_transport')), grid=self.grid(result.grid),
            thermal_state=self.text(state) if isinstance(state, str) else None,
            outer_index=idx if type(idx) is int and -(1 << 31) <= idx < (1 << 31) else None,
            thermal=self.thermal(flux, _read(diags, 'model_h_balance', None) if dim == 3 else None),
            fine=self.convert(flux.get('fine'), self.fine),
            sides=[dict(pressure=self.convert(v, self.pressure) if mode != 'quick_design' or isinstance(v, Mapping) else None)
                   for s in 'AB' for v in (result.pressure_evidence.get(s),)],
            field_metadata={_text(k): (self.text(_read(row, 'unit', '')),
                self.text(row.get('state')) if isinstance(row, Mapping) and isinstance(row.get('state'), str) else None)
                for k, row in result.field_metadata.items()},
            absent_records=_absent_records(meta, flux))
        if query == 2: return out
        out['fields'] = self.named(result.fields, finite_keys=raw_field_names(result.fields))
        self._qualification(out, result, diags, params, dim, gate_names)
        if query == 3: return out
        if mode == 'quick_design':
            self._quick(out, meta, flux, result.pressure_evidence)
            return out
        for side, row in zip('AB', out['sides']):
            temp, op = _read(params, 'T_in' + side, _MISSING), _read(_read(params, 'boundary_openings', {}), side, {})
            row.update(active=side in meta.get('active_fluids', ('A', 'B')),
                       direction=self.integer(_read(params, 'dir_' + side, _MISSING)),
                       inlet_temperature=self.array(temp), temperature_none=temp is None,
                       inlet_geom_fraction=self.array(_read(op, 'in_geom_frac', _MISSING)),
                       outlet_geom_fraction=self.array(_read(op, 'out_geom_frac', _MISSING)),
                       rho_cp=self.array(meta.get('rho_cp_' + side, _MISSING)))
        out.update(parameter_epsilon=self.array(_read(params, 'eps', _MISSING)),
                   design_epsilon=self.array(_read(meta.get('design_fields', {}), 'eps_arr', _MISSING)),
                   split_a=self.array(meta.get('split_A', _MISSING)),
                   solid_density=self.array(meta.get('solid_density_kg_m3', _MISSING)))
        return out
    def _quick(self, out, meta, flux, pressures):
        params, props = _read(meta, 'parameters'), _read(meta, 'properties')
        out.update(quick_model=self.label_text(_read(meta, 'model')),
                   arrangement=self.label_text(_read(params, 'arrangement')),
                   hydraulic_diameter=self.scalar(_read(params, 'D_h')))
        for side, row in zip('AB', out['sides']):
            b, pr, p = _read(flux, side), _read(props, side), _read(pressures, side)
            row['access'] = [self.fault(x.error) if isinstance(x, _Fault) else 1 for x in (b, pr, p)]
            row['quick'] = [self.scalar(_read(src, k)) for src, k in (
                (b, 'inlet_temperature_K'), (b, 'mass_flow_kg_s'), (b, 'cp_J_kgK'),
                (pr, 'rho'), (b, 'velocity_m_s'), (pr, 'mu'))]
            if row['pressure'] is None and not isinstance(p, _Fault):
                row['pressure'] = dict(inlet_absolute=self.scalar(_read(p, 'inlet_absolute_Pa')),
                                       outlet_absolute=self.scalar(_read(p, 'outlet_absolute_Pa')))
    def _qualification(self, out, result, diags, params, dim, gate_names):
        detail = _read(diags, 'convergence_detail', {})
        if isinstance(detail, _Fault):
            out['qualification_error'] = self.fault(detail.error)
            return
        state, (flag, error) = result.run_status.get('execution'), _equality_flag(result.run_status.get('converged'))
        gates = out['gates'] = {}
        out.update(execution=self.text(state if state is None or isinstance(state, str) else repr(state)),
                   converged=(flag, self.fault(error) if error is not None else None))
        for name in gate_names:
            if name not in detail: continue
            val = detail[name]
            flag, error = _equality_flag(val)
            rec: int | float | str | None = None
            if type(val) is int and -(1 << 63) <= val < (1 << 63): rec = val
            elif type(val) is float and not math.isnan(val): rec = val
            elif type(val) is str and '\0' not in val:
                try:
                    rec = _text(val)
                    if val == '': flag = -5
                except UnicodeEncodeError: self.borrowed_gates[name] = val
            elif val is not None and type(val) is not bool: self.borrowed_gates[name] = val
            gates[name] = (flag, self.fault(error) if error is not None else None, rec)
        out['true_h_certificate'] = self.convert(_read(diags, 'true_h_balance', None), self.true_certificate)
        model, levels = _read(diags, 'model_h_balance', _MISSING), out.setdefault('model_certificates', {})
        try:
            if isinstance(model, _Fault): raise model.error
            if dim == 2 and model is not _MISSING:
                for lvl, row in model.items(): levels[_text(lvl)] = self.model(row, required=True)
            elif dim == 3 and model is not _MISSING and model is not None:
                levels['main'] = self.model({}, model)
        except _ERRORS as error: out['model_certificate_error'] = self.fault(error)
        active, execution = _read(params, 'fluid_B_cfg'), result.metadata.get('execution_record', {})
        out.update(
            strict_ratios=[self.number(_read(diags, k, None)) for k in ('eps_A_strict', 'eps_A_strict_cellmax', 'eps_B_strict', 'eps_B_strict_cellmax')],
            source_power=[self.number(_read(diags, 'Q_s' + s, None)) for s in 'AB'],
            model_active_b=self.fault(active.error) if isinstance(active, _Fault) else int(active is not None),
            richardson=_truth(_read(_read(diags, 'richardson_info', {}), 'extrapolated', None)),
            execution_version=self.label_text(_read(execution, 'version', None)))
        sides = _read(execution, 'sides', {})
        if isinstance(access := _read(sides, 'A', {}), _Fault): out['execution_sides_access_error'] = self.fault(access.error)
        try:
            if isinstance(sides, _Fault): raise sides.error
            if not isinstance(sides, Mapping):
                set(sides); sides.values()
            records = list(sides.items())
        except (TypeError, ValueError, KeyError, IndexError, AttributeError) as error:
            out['execution_sides_error'] = self.fault(error)
            return
        executed = out['executed_sides'] = {}
        for name, row in records:
            val = _read(row, 'solved', None)
            fl = self.flag(val)
            if val is not None and type(val) is not bool and not isinstance(val, _Fault):
                try: fl = -2 if bool(val) else -5
                except (TypeError, ValueError) as error: fl = self.fault(error)
            executed[_text(name)] = self.text(_read(row, 'fluid', None)), fl
        out['transfer_flags'], out['speed_extrapolation_flags'] = _collect_c1_flags(result.metadata, params, result.grid)
def _iter_labels(raw):
    items = raw if isinstance(raw, (list, tuple)) else ((raw,) if isinstance(raw, str) else ())
    return [label for item in items if (label := str(item).strip())]

def _collect_c1_flags(metadata, parameters, grid=None):
    from tm1.data_types.persistence_validation import audit_study_rule_c
    transfer_flags: list[str] = []
    speed_flags: list[str] = []
    if not isinstance(metadata, Mapping): return transfer_flags, speed_flags
    df_app = parameters.get('df_application') if isinstance(parameters, Mapping) else None
    flow_inputs = parameters.get('flow_inputs') if isinstance(parameters, Mapping) else None
    df_meta = metadata.get('df_metadata')
    def _add(target: list[str], tag: str) -> None:
        if (text := _text(tag)) not in target: target.append(text)
    def _collect_src(src: Mapping[str, Any], prefix: str, *, map_flags: bool) -> None:
        if isinstance(pol := src.get('transfer_policy'), str) and pol: _add(transfer_flags, f'{prefix}:transfer_policy={pol}')
        for lbl in _iter_labels(src.get('transfer_flags')):
            mapped = df_transfer_flag_name(lbl) if map_flags else None
            _add(transfer_flags, f'{prefix}:{mapped}' if mapped is not None else f'{prefix}:transfer_flag={lbl}')
    study_kind, layer_a, layer_b, rule_c_issues = audit_study_rule_c(metadata, grid)
    pfx = 'graded_t' if study_kind == 'graded_t' else 'graded_l'
    if rule_c_issues: _add(transfer_flags, f'{pfx}_provenance_invalid')
    if layer_a or layer_b:
        _add(transfer_flags, f'{pfx}_uncalibrated_closures')
        if study_kind == 'graded_lt_sensitivity': _add(transfer_flags, 'graded_lt_sensitivity_mode')
    for side in ('A', 'B'):
        fi = flow_inputs.get(side) if isinstance(flow_inputs, Mapping) else None
        for src in (s for s in (df_app.get(side) if isinstance(df_app, Mapping) else None,
                                df_meta.get(side) if isinstance(df_meta, Mapping) else None,
                                fi.get('metadata') if isinstance(fi, Mapping) else None) if isinstance(s, Mapping)):
            _collect_src(src, side, map_flags=True)
            for key in ('size_transfer', 'port_transfer', 'geometry_extrapolation'):
                if src.get(key) is True: _add(transfer_flags, f'{side}:{key}')
            if src.get('extrapolated') is True: _add(speed_flags, f'{side}:df_velocity_extrapolated')
    if isinstance(df_meta, Mapping): _collect_src(df_meta, 'df_metadata', map_flags=False)
    return transfer_flags, speed_flags

def _absent_records(metadata, flux):
    paths: tuple[str, ...] = (
        'metadata.parameters', 'metadata.properties', 'metadata.design_fields', 'metadata.diagnostics',
        'metadata.diagnostics.richardson_info', 'metadata.diagnostics.convergence_detail',
        'metadata.diagnostics.model_h_balance', 'metadata.parameters.boundary_openings',
        'metadata.parameters.boundary_openings.A', 'metadata.parameters.boundary_openings.B',
        'boundary_fluxes.report', 'boundary_fluxes.report.A', 'boundary_fluxes.report.B',
        *(f'{p}.{n}' for p in ('boundary_fluxes.energy', 'boundary_fluxes.temperature',
                               'boundary_fluxes.fine.energy', 'boundary_fluxes.fine.temperature')
          for n in ('residual', 'source_integral', 'advective_out', 'diffusive_out')),
        *(f'{p}.{s}' for p in ('boundary_fluxes.model_h', 'boundary_fluxes.fine.model_h_balance') for s in 'AB'),
        *(f'boundary_fluxes.true_h.{n}' for n in ('boundary_power', 'boundary_power.A', 'boundary_power.B')))
    root, absent = {'metadata': metadata, 'boundary_fluxes': flux}, []
    for path in paths:
        cur: Any = root
        for key in path.split('.'):
            if not isinstance(cur, Mapping) or key not in cur:
                absent.append(path); break
            cur = cur[key]
    return absent
def _zone_temperatures(widths, temperatures, zone_id, zones, lengths, fractions, *, stacklevel=4):
    rows, x, y = core.call('zone_temperatures', [core.array(v) for v in widths], [core.array(v) for v in temperatures],
        core.labels(zone_id), len(zones), *(reject_boolean(v) for v in lengths),
        *(core.array(a) for a in fractions), stacklevel=stacklevel)
    return core.zone_report(zones, rows, x, y)
