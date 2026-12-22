from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from itertools import chain
from math import isfinite
from typing import Literal, Optional, get_args

from tm1.data_types.compute_config import (
    ComputeConfig, ExtrapPolicy, FeatureFlags, FluidConfig, FluidType,
    GeometryConfig, PartialBCConfig, Sco2NuConfig, SolverConfig, TPMSType,
    ZoneAxis, ZoneInputConfig,
)
from tm1.data_types.validator import parse_unit_decimal, parse_unit_value

DOMAIN_SHAPE_NOTICE = "当前仅支持矩形二维／长方体三维计算。\n六边形／八边形配置已不再支持载入，请使用矩形配置。\n原文件未修改。"

def _qt_text(widget) -> str:
    fn = getattr(widget, 'text', None) or getattr(widget, 'currentText', None) if widget is not None else None
    if fn is None: return ''
    try: return fn()
    except Exception: return ''

def _selected_topology(combo) -> TPMSType:
    if (name := combo.currentText()) not in get_args(TPMSType):
        raise ValueError(f'Unsupported TPMS topology {name!r}')
    return name

def _qt_num(widget, default, conv):
    if not (txt := _qt_text(widget).strip()): return default
    try: return conv(txt)
    except (TypeError, ValueError): return default

def _qt_float(widget, default): return _qt_num(widget, default, float)
def _qt_int(widget, default: int) -> int: return _qt_num(widget, default, int)

@dataclass(frozen=True)
class FieldSpec:
    path: str; widget: str = ''; family: str = ''; label: str = ''
    required_order: int = 0; when: Literal['always', '3d', 'velocity', 'mass_flow'] = 'always'
    disposition: Literal['edited', 'derived', 'api-only'] = 'edited'; positive: bool = True

    @property
    def definition(self):
        section, _, name = self.path.rpartition('.')
        return (ComputeConfig.__dataclass_fields__[section].default_factory if section else ComputeConfig).__dataclass_fields__[name]

    @property
    def default(self): return self.definition.default
    @property
    def unit(self): return self.definition.metadata['unit']

    def editor_text(self, title, side=''):
        sym, _, sub = self.definition.metadata['symbol'].partition('_')
        sub = ','.join(p for p in (sub, side) if p)
        qty = f'<i>{sym}</i>' + (f'<sub>{sub}</sub>' if sub else '')
        return f'{title} {qty}{"" if self.family == "count" else f" [{self.unit}]"}', ('' if self.default is None else str(self.default))

CONFIG_FIELDS = (
    *(FieldSpec(*r) for r in (
        ('geometry.L_dom_m', 'le_L', 'length', 'Domain Length (L)', 1), ('geometry.H_dom_m', 'le_H', 'length', 'Domain Height (H)', 2),
        ('geometry.Lz_m', 'le_Lz', 'length', 'Width Lz', 14, '3d'), ('geometry.L_cell_mm', 'le_Lcell', 'length', 'TPMS L_cell', 9),
        ('geometry.t_wall_mm', 'le_t', 'length', 'TPMS t', 10), ('geometry.k_s_W_mK', 'le_ks', 'conductivity', 'TPMS k_s', 11),
        ('solver.Nx', 'le_Nx', 'count', 'Grid Nx', 3), ('solver.Ny', 'le_Ny', 'count', 'Grid Ny', 4),
        ('solver.Nz', 'le_Nz', 'count', 'Grid Nz', 15, '3d'),
    )),
    *(FieldSpec(f'fluid_{s}.{a}', f'le_{w}{s}', fam, f'{lbl} {s} ({sym}{s})', o, when)
      for s, uo, to in (('A', 5, 7), ('B', 6, 8))
      for a, w, fam, lbl, sym, o, when in (
          ('u_mps', 'u', 'speed', 'Velocity', 'u_', uo, 'velocity'),
          ('T_in_K', 'Tin', 'temp', 'Inlet Temp', 'T_in', to, 'always'),
          ('P_in_Pa', 'Pin', 'pressure', 'Inlet Pressure', 'P_in', 0, 'always'),
      )),
    *(FieldSpec(f'fluid_{s}.mass_flow_kg_s', f'le_mass_flow{s}', 'mass_flow', f'Total mass flow {s} [kg/s]', o, 'mass_flow')
      for s, o in (('A', 12), ('B', 13))),
    *(FieldSpec(f'bc_{s}.{n}', f'le_pipe{s}_{n}', 'length', f'Pipe {s} {n}', positive=False)
      for names in (('in_ctr', 'in_w', 'out_ctr', 'out_w'), ('in_z_ctr', 'in_z_w', 'out_z_ctr', 'out_z_w'))
      for s in 'AB' for n in names),
    *(FieldSpec(p, w) for p, w in (
        ('geometry.tpms', 'combo_tpms'), ('df_mode', 'combo_df_mode'),
        ('fluid_A.type', 'combo_fluidA'), ('fluid_B.type', 'combo_fluidB'),
        ('bc_A.dir', 'combo_dirA'), ('bc_B.dir', 'combo_dirB'),
        ('flags.port_wall_refine', 'combo_grid'), ('flags.temp_unit', '_temp_unit'),
        ('extrap.allow', 'chk_allow_extrap'), ('sco2_nu.mode', 'combo_sco2_nu_mode'),
        ('zones.enabled', 'chk_zones'), ('zones.axis', 'combo_zone_axis'),
        ('zones.grid', 'zone_table'), ('zones.config', 'zone_table'),
    )),
    FieldSpec('flags.fixed_port_x_cells', 'combo_grid', disposition='derived'),
    *(FieldSpec(f'sco2_nu.{n}', '_sco2_nu_parameters') for n in ('alpha_D', 'alpha_G', 'parameter_version', 'source', 'applicability')),
    *(FieldSpec(f'zones.{n}', f'_{n}', disposition='derived') for n in ('pareto_x_decision', 'pareto_y_trans_inlet', 'pareto_y_trans_outlet')),
    FieldSpec('flags.variable_rho_cp', disposition='derived'),
    *(FieldSpec(f'bc_{s}.uniform_inlet_2d', disposition='derived') for s in 'AB'),
    *(FieldSpec(p, disposition='api-only') for p in (
        'flags.per_cell_hx_transfer', 'flags.graded_t_study', 'flags.graded_l_study',
        'flags.graded_lt_sensitivity_study', 'geometry.delta_levelset', 'envelope_mode',
        *(f'solver.{n}' for n in (
            'max_outer_ltne', 'outer_tol_K', 'max_iter_simple', 'simple_velocity_relaxation',
            'T_s_init_K', 'convergence_mode', 'mom_tol', 'mass_local_tol', 'mass_global_tol',
            'enthalpy_algorithm', 'enthalpy_temperature_tol_K', 'model_h_max_iterations',
            'model_h_temperature_tol_K', 'model_h_q_relative_tol', 'ltne_enthalpy_outer',
            'ltne_enthalpy_nsweep', 'ltne_enthalpy_omega', 'ltne_enthalpy_tol',
            'ltne_enthalpy_coupled_energy_tol', 'ltne_enthalpy_equation_energy_tol',
            'require_enthalpy_update_on_temperature')),
    )),
)
LINE_EDITS = {s.widget: s for s in CONFIG_FIELDS if s.family}
_BY_PATH = {s.path: s for s in CONFIG_FIELDS}
_REQUIRED = sorted((s for s in LINE_EDITS.values() if s.required_order != 0), key=lambda s: s.required_order)
COUNT_TOKEN_WHITELIST = frozenset(('cells', 'cell', 'pts', 'points', 'nodes'))

def _bound_input(window, path, default=None): return getattr(window, _BY_PATH[path].widget, default)

def _parse_field(field_attr: str, raw, unit_text: str, temp_unit: str, *, as_decimal: bool):
    if (spec := LINE_EDITS.get(field_attr)) is None: return None
    if spec.family == 'count':
        if (unit_text or '').strip().lower() not in COUNT_TOKEN_WHITELIST: return None
        if not as_decimal: return raw
        try: dec = Decimal(str(raw).strip())
        except (InvalidOperation, ValueError): return None
        return dec if dec.is_finite() else None
    return (parse_unit_decimal if as_decimal else parse_unit_value)(raw, unit_text, spec.family, target_unit=spec.unit, temp_unit=temp_unit)

def parse_field_decimal(field_attr: str, raw_text: str, unit_text: str, temp_unit: str = 'K') -> Optional[Decimal]:
    return _parse_field(field_attr, raw_text, unit_text, temp_unit, as_decimal=True)

def parse_field_value(field_attr: str, raw_value: float, unit_text: str, temp_unit: str = 'K') -> Optional[float]:
    return _parse_field(field_attr, raw_value, unit_text, temp_unit, as_decimal=False)

def mass_flow_active(window, side, *, is_3d=None):
    if is_3d is None:
        dim = getattr(window, 'combo_dim', None); is_3d = dim is not None and dim.currentIndex() == 1
    mode = getattr(window, 'combo_inlet_mode' + side, None)
    return bool(is_3d and mode is not None and mode.currentData() == 'mass_flow')

def inlet_input_active(window, name, *, is_3d=None):
    mode = LINE_EDITS[name].when
    return True if mode not in ('velocity', 'mass_flow') else (mass_flow_active(window, name[-1], is_3d=is_3d) == (mode == 'mass_flow'))

def field_active(window, spec, *, is_3d):
    return False if (not is_3d and (spec.when == '3d' or 2 not in spec.definition.metadata['dimensions'])) else inlet_input_active(window, spec.widget, is_3d=is_3d)

def blank_second_span(window, name):
    prefix, _, field = name.rpartition('_')
    if prefix not in ('le_pipeA_in_z', 'le_pipeA_out_z', 'le_pipeB_in_z', 'le_pipeB_out_z') or field not in ('ctr', 'w'):
        return False
    return all(not _qt_text(getattr(window, f'{prefix}_{s}', None)).strip() for s in ('ctr', 'w'))

def _read_section_fields(window, section, *, is_3d, speed_default=None):
    values = {}
    for spec in LINE_EDITS.values():
        owner, name = spec.path.split('.')
        if owner != section or (spec.when == '3d' and not is_3d) or (spec.when == 'mass_flow' and not mass_flow_active(window, section[-1], is_3d=is_3d)):
            continue
        w = getattr(window, spec.widget, None)
        d = speed_default if (spec.when == 'velocity' and speed_default is not None) else (0.0 if spec.when == 'mass_flow' else spec.default)
        values[name] = _qt_int(w, d) if spec.family == 'count' else (_temp_in_K(window, w, d) if spec.family == 'temp' else _qt_float(w, d))
    return values

def _validate_required_widgets(window, *, is_3d: bool) -> None:
    bad = []
    for spec in chain(_REQUIRED, (s for s in LINE_EDITS.values() if s.required_order == 0)):
        if not field_active(window, spec, is_3d=is_3d): continue
        text, req = _qt_text(getattr(window, spec.widget, None)).strip(), spec.required_order != 0
        if not text and not req: continue
        try: val = int(text) if spec.family == 'count' else float(text)
        except ValueError: bad.append(spec.label); continue
        if not isfinite(val) or (req and spec.family != 'temp' and val <= 0): bad.append(spec.label)
    if bad: raise ValueError(f"Invalid input in: {', '.join(bad)}")

def _parse_fluid_label(combo) -> FluidType:
    if combo is None: return 'air'
    try: label = combo.currentText()
    except Exception: return 'air'
    if isinstance(label, str):
        if not (fluid := label.strip().lower().replace('₂', '2')): return 'air'
        if fluid in get_args(FluidType): return fluid
    raise ValueError(f'Unsupported fluid label {label!r}')

def fluid_types_from_window(window) -> dict[str, FluidType]:
    return {s: _parse_fluid_label(_bound_input(window, f'fluid_{s}.type')) for s in 'AB'}

def _temp_in_K(window, widget, default_K: float) -> float:
    if widget is None: return default_K
    if (conv := getattr(window, '_temp_to_K', None)) is not None:
        try: return float(conv(widget))
        except Exception: pass
    return _qt_float(widget, default_K)

def _read_partial_bc(window, side: Literal['A', 'B'], *, is_3d: bool) -> 'PartialBCConfig':
    sec, d_def = f'bc_{side}', (3 if side == 'B' else 0)
    cb = _bound_input(window, f'{sec}.dir')
    try: dir_int = int(cb.currentIndex()) if cb is not None else d_def
    except Exception: dir_int = d_def
    bc = PartialBCConfig(dir=dir_int, uniform_inlet_2d=True,
                         **{n: _qt_float(_bound_input(window, f'{sec}.{n}'), getattr(PartialBCConfig, n)) for n in ('in_ctr', 'in_w', 'out_ctr', 'out_w')})
    if is_3d:
        for end in ('in', 'out'):
            c_txt, w_txt = _qt_text(_bound_input(window, f'{sec}.{end}_z_ctr')).strip(), _qt_text(_bound_input(window, f'{sec}.{end}_z_w')).strip()
            if not c_txt and not w_txt: continue
            lbl = f'Pipe {side} {end} second-transverse centre and width'
            if not c_txt or not w_txt: raise ValueError(f'{lbl} must be set together')
            try: center, width = float(c_txt), float(w_txt)
            except ValueError as err: raise ValueError(f'{lbl} must be finite numbers') from err
            if not (isfinite(center) and isfinite(width)): raise ValueError(f'{lbl} must be finite numbers')
            setattr(bc, f'{end}_z_ctr', center); setattr(bc, f'{end}_z_w', width)
    return bc

def _read_zone_input(window, geometry: GeometryConfig) -> ZoneInputConfig:
    chk = _bound_input(window, 'zones.enabled')
    enabled = chk is not None and chk.isChecked()
    if enabled and (cont := getattr(window, '_continuous_field_spec', None)) is not None:
        return ZoneInputConfig(enabled=True, axis='continuous', config=deepcopy(cont)).validate()
    axis: ZoneAxis = 'y'
    if (cb := _bound_input(window, 'zones.axis')) is not None:
        try: axis = ('y', 'x', 'grid')[max(0, min(int(cb.currentIndex()), 2))]
        except Exception: axis = 'y'
    config = grid = None
    if enabled:
        from tm1.applications.gui.ui.widgets.zone_table import build_zone_config
        config, grid = build_zone_config(_bound_input(window, 'zones.grid' if axis == 'grid' else 'zones.config'), axis, geometry.tpms, geometry.k_s_W_mK)
    return ZoneInputConfig(
        enabled=enabled, axis=axis, grid=grid, config=config,
        pareto_x_decision=deepcopy(_bound_input(window, 'zones.pareto_x_decision')),
        pareto_y_trans_inlet=float(_bound_input(window, 'zones.pareto_y_trans_inlet', ZoneInputConfig.pareto_y_trans_inlet)),
        pareto_y_trans_outlet=float(_bound_input(window, 'zones.pareto_y_trans_outlet', ZoneInputConfig.pareto_y_trans_outlet)),
    ).validate()

def _read_feature_flags(window) -> 'FeatureFlags':
    unit = _bound_input(window, 'flags.temp_unit', 'K')
    unit = unit if unit in ('K', 'C') else 'K'
    mesh = _bound_input(window, 'flags.port_wall_refine')
    sel = mesh.currentData() if mesh is not None else False
    if isinstance(sel, (tuple, list)): return FeatureFlags(fixed_port_x_cells=tuple(sel), temp_unit=unit)
    return FeatureFlags(port_wall_refine=bool(sel), variable_rho_cp=True, temp_unit=unit)

def _read_extrap_policy(window) -> 'ExtrapPolicy':
    chk = _bound_input(window, 'extrap.allow')
    return ExtrapPolicy(allow=bool(chk is not None and chk.isChecked()))

def validate_domain_shape(shape: int = 0) -> None:
    if type(shape) is not int or shape != 0: raise ValueError(DOMAIN_SHAPE_NOTICE)

def config_from_window(window, *, strict: bool = False, force_3d: Optional[bool] = None) -> ComputeConfig:
    if (is_3d := force_3d) is None:
        cd = getattr(window, 'combo_dim', None)
        is_3d = cd.currentIndex() == 1 if cd is not None else _qt_int(_bound_input(window, 'solver.Nz'), SolverConfig.Nz) >= 2
    if strict: _validate_required_widgets(window, is_3d=is_3d)
    sel_2d = not is_3d and (force_3d is not None or getattr(window, 'combo_dim', None) is not None)
    topo = _bound_input(window, 'geometry.tpms')
    geom = GeometryConfig(tpms=_selected_topology(topo) if topo is not None else GeometryConfig.tpms, **_read_section_fields(window, 'geometry', is_3d=is_3d))
    solver = SolverConfig(**_read_section_fields(window, 'solver', is_3d=not sel_2d))
    if is_3d and solver.Nz < 2: raise ValueError('Grid Nz must be >= 2 for 3D compute')
    ft = fluid_types_from_window(window)
    fA = FluidConfig(type=ft['A'], **_read_section_fields(window, 'fluid_A', is_3d=is_3d))
    fB = FluidConfig(type=ft['B'], **_read_section_fields(window, 'fluid_B', is_3d=is_3d, speed_default=fA.u_mps))
    zones = _read_zone_input(window, geom)
    if zones.enabled and zones.axis == 'continuous' and ('n_ctrl_z' in zones.config) != is_3d:
        raise ValueError('Continuous field dimension differs from the current case; restore the original dimension or clear the field')
    return ComputeConfig(
        fluid_A=fA, fluid_B=fB, geometry=geom, solver=solver,
        bc_A=_read_partial_bc(window, 'A', is_3d=is_3d), bc_B=_read_partial_bc(window, 'B', is_3d=is_3d),
        zones=zones, flags=_read_feature_flags(window), extrap=_read_extrap_policy(window),
        df_mode=df_mode_from_window(window), sco2_nu=sco2_nu_from_window(window),
    )

def df_mode_from_window(window):
    cb = _bound_input(window, 'df_mode')
    return (cb.currentData() if cb is not None else None) or ComputeConfig.df_mode

def sco2_nu_from_window(window):
    cb = _bound_input(window, 'sco2_nu.mode')
    mode = cb.currentData() if cb is not None else Sco2NuConfig.mode
    return replace(Sco2NuConfig(**_bound_input(window, 'sco2_nu.alpha_D', {})), mode=mode).validate()
