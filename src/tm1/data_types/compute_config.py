from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
import math
from math import fsum, isfinite
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Union
import warnings

from tm1.model_configs.model_parameters import air_pressure_limit_error, load_model_parameters

FluidType = Literal['air', 'water', 'sco2', 'co2']
DFMode = Literal['cfd_smooth', 'experimental']
TPMSType = Literal['Diamond', 'Gyroid']
ZoneAxis = Literal['x', 'y', 'grid', 'continuous']

_MODEL = load_model_parameters()
AIR_MAX_P_PA = float(_MODEL['air']['max_pressure_Pa'])
SCO2_P_RANGE_PA = tuple(_MODEL['sco2']['pressure_range_Pa'])
SCO2_T_RANGE_K = tuple(_MODEL['sco2']['temperature_range_K'])
_GEOMETRY_RESTRICTIONS = _MODEL['geometry_restrictions']


def validate_air_inlet_pressure(pressure, *, side=None, field=None, error_text=air_pressure_limit_error):
    if isinstance(pressure, bool):
        return
    try:
        value = float(pressure)
    except (TypeError, ValueError):
        return
    if value >= AIR_MAX_P_PA:
        from tm1.run_control.diagnostics import diagnosed
        raise diagnosed(ValueError(error_text(side)), 'input.invalid', field=field, side=side, P_abs_Pa=value, max_Pa=AIR_MAX_P_PA)


def validate_enthalpy_algorithm(algorithm, temperature_tolerance):
    if algorithm not in ('legacy_h_fou', 'temperature_fou', 'temperature_sou'):
        raise ValueError(f'unsupported enthalpy_algorithm: {algorithm}')
    if isinstance(temperature_tolerance, bool) or not isinstance(temperature_tolerance, (int, float)) or not isfinite(temperature_tolerance) or temperature_tolerance <= 0.:
        raise ValueError('enthalpy_temperature_tol_K must be finite and positive')


def validate_simple_velocity_relaxation(value):
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or not 0. < value <= 1.):
        raise ValueError('simple_velocity_relaxation must be in (0, 1]')


def reject_retired_research_options(config):
    outer = sorted(k for k in config if k in ('outer_anderson', 'outer_anderson_m', 'outer_anderson_trust', 'outer_anderson_patience'))
    if outer:
        raise ValueError(f'Outer property Anderson is retired: {outer}. Remove these research options.')
    retired = sorted(k for k in config if k in ('partial_B_closure', 'audit_zero_K_ffB_at_outlet') or (isinstance(k, str) and k.startswith(('m4_', 'chi_B_', 'audit_h2_'))))
    if retired:
        raise ValueError(f'B-side participation experiments are retired: {retired}. Remove these research options; physical port boundaries remain supported.')
    roughness = sorted(k for k in config if k in ('rough_mode', 'roughness_resolved'))
    if roughness:
        raise ValueError(f'Air roughness overrides are retired: {roughness}. Remove these research options.')


def _quantity(symbol, unit, range_ref='ComputeConfig.validate_static_inputs', *, dimensions=(2, 3)):
    return dict(symbol=symbol, unit=unit, dimensions=dimensions, range_ref=range_ref)


@dataclass
class FluidConfig:
    type: FluidType = 'air'
    u_mps: float = field(default=5.0, metadata=_quantity('u', 'm/s', 'ComputeConfig.validate'))
    T_in_K: float = field(default=300.0, metadata=_quantity('T_in', 'K'))
    P_in_Pa: float = field(default=101325.0, metadata=_quantity('P_in', 'Pa'))
    mass_flow_kg_s: Optional[float] = field(default=None, metadata=_quantity('ṁ', 'kg/s'))


@dataclass
class GeometryConfig:
    tpms: TPMSType = 'Gyroid'
    L_cell_mm: float = field(default=7.0, metadata=_quantity('L', 'mm', 'model_configs.df_domain.TRAIN_L'))
    t_wall_mm: float = field(default=0.6, metadata=_quantity('t', 'mm', 'model_configs.df_domain.TRAIN_T'))
    k_s_W_mK: float = field(default=16.0, metadata=_quantity('k_s', 'W/(m·K)'))
    L_dom_m: float = field(default=0.182, metadata=_quantity('L_x', 'm'))
    H_dom_m: float = field(default=0.042, metadata=_quantity('H', 'm'))
    Lz_m: Optional[float] = field(default=None, metadata=_quantity('L_z', 'm'))
    delta_levelset: float = field(default=0.0, metadata=_quantity('δ', '1'))


@dataclass
class SolverConfig:
    max_outer_ltne: Optional[int] = None
    outer_tol_K: Optional[float] = field(default=_MODEL['native_controls']['outer_tol_K'], metadata=_quantity('ΔT', 'K'))
    max_iter_simple: Optional[int] = None
    simple_velocity_relaxation: Optional[float] = None
    Nx: int = field(default=30, metadata=_quantity('N_x', '1'))
    Ny: int = field(default=60, metadata=_quantity('N_y', '1'))
    Nz: int = field(default=1, metadata=_quantity('N_z', '1'))
    T_s_init_K: Optional[float] = field(default=None, metadata=_quantity('T_s,0', 'K', 'native/solver/full_2d.cpp:validate (2D)'))
    convergence_mode: Optional[str] = None
    mom_tol: Optional[float] = None
    mass_local_tol: Optional[float] = None
    mass_global_tol: Optional[float] = None
    enthalpy_algorithm: Literal['legacy_h_fou', 'temperature_fou', 'temperature_sou'] = _MODEL['native_controls']['enthalpy_algorithm']
    enthalpy_temperature_tol_K: float = field(default=_MODEL['native_controls']['enthalpy_temperature_tol_K'], metadata=_quantity('ΔT', 'K', 'validate_enthalpy_algorithm'))
    model_h_max_iterations: Optional[int] = None
    model_h_temperature_tol_K: Optional[float] = field(default=None, metadata=_quantity('ΔT', 'K'))
    model_h_q_relative_tol: Optional[float] = None
    ltne_enthalpy_outer: Optional[int] = None
    ltne_enthalpy_nsweep: Optional[int] = None
    ltne_enthalpy_omega: Optional[float] = None
    ltne_enthalpy_tol: Optional[float] = None
    ltne_enthalpy_coupled_energy_tol: Optional[float] = None
    ltne_enthalpy_equation_energy_tol: Optional[float] = None
    require_enthalpy_update_on_temperature: bool = False


@dataclass
class PartialBCConfig:
    dir: int = 0
    in_ctr: float = field(default=0.0, metadata=_quantity('s_1,in', 'm'))
    in_w: float = field(default=0.0, metadata=_quantity('w_1,in', 'm'))
    out_ctr: float = field(default=0.0, metadata=_quantity('s_1,out', 'm'))
    out_w: float = field(default=0.0, metadata=_quantity('w_1,out', 'm'))
    in_z_ctr: Optional[float] = field(default=None, metadata=_quantity('s_2,in', 'm', dimensions=(3,)))
    in_z_w: Optional[float] = field(default=None, metadata=_quantity('w_2,in', 'm', dimensions=(3,)))
    out_z_ctr: Optional[float] = field(default=None, metadata=_quantity('s_2,out', 'm', dimensions=(3,)))
    out_z_w: Optional[float] = field(default=None, metadata=_quantity('w_2,out', 'm', dimensions=(3,)))
    uniform_inlet_2d: bool = False


def bc_to_dict(bc: 'PartialBCConfig', L_dom: float, H_dom: float, *, side: str = 'A', with_z: bool = False):
    for width in (bc.in_w, bc.out_w):
        try:
            ok = isfinite(width)
        except (TypeError, ValueError, OverflowError):
            ok = False
        if not ok:
            raise ValueError('port width must be finite before full-face normalization')
    cross_dim = H_dom if bc.dir in (0, 1) else L_dom
    if side == 'B' and bc.in_w <= 0 and bc.out_w <= 0:
        return None
    if (bc.in_w > 0 and bc.out_w > 0) or side == 'B':
        d: Dict[str, Any] = dict(dir=bc.dir, in_ctr=bc.in_ctr, in_w=bc.in_w, out_ctr=bc.out_ctr, out_w=bc.out_w)
    else:
        d = dict(dir=bc.dir, in_ctr=cross_dim / 2, in_w=cross_dim, out_ctr=cross_dim / 2, out_w=cross_dim)
    if with_z:
        for end in ('in', 'out'):
            c, w = getattr(bc, f'{end}_z_ctr'), getattr(bc, f'{end}_z_w')
            if c is not None or w is not None:
                d[f'{end}_z_ctr'], d[f'{end}_z_w'] = c, w
    elif bc.uniform_inlet_2d:
        d['uniform_inlet_2d'] = True
    return d


def _is_finite_real(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and isfinite(float(value))


def validate_continuous_field_spec(spec, *, is_3d: bool = True, require_list: bool = False) -> str | None:
    from tm1.model_configs.df_domain import TRAIN_L, TRAIN_T
    required = {'x_decision', 'n_ctrl_x', 'n_ctrl_y', 'symmetric_y', 'spline_order', 'L_bounds', 't_bounds'}
    if not isinstance(spec, (dict if require_list else Mapping)):
        return 'Continuous field config must be a mapping'
    extra_ok = {'n_ctrl_z'} if is_3d else set()
    if not required <= set(spec) or set(spec) - required - extra_ok:
        return f'Continuous field config requires {sorted(required)} and optional n_ctrl_z'
    ctrl_keys = ('n_ctrl_x', 'n_ctrl_y') + (('n_ctrl_z',) if 'n_ctrl_z' in spec else ())
    for name in (*ctrl_keys, 'spline_order'):
        if type(spec[name]) is not int:
            return f'Continuous field {name} must be an integer'
    if not 1 <= spec['spline_order'] <= 3:
        return 'Continuous field spline_order must be 1..3'
    if any(spec[k] < 1 for k in ctrl_keys):
        return 'Continuous field needs >=1 controls per axis'
    if type(spec['symmetric_y']) is not bool:
        return 'Continuous field symmetric_y must be boolean'
    seq_types = list if require_list else (list, tuple)
    for name in ('x_decision', 'L_bounds', 't_bounds'):
        vals = spec[name]
        if not isinstance(vals, seq_types) or any(not _is_finite_real(v) for v in vals):
            return f'Continuous field {name} must be a sequence of finite numbers'
    for name, res in (('L_bounds', TRAIN_L), ('t_bounds', TRAIN_T)):
        b = spec[name]
        if len(b) != 2 or not res[0] <= float(b[0]) <= float(b[1]) <= res[1]:
            return f'Continuous field {name} must be ordered within {res} mm'
    ny = (spec['n_ctrl_y'] + 1) // 2 if spec['symmetric_y'] else spec['n_ctrl_y']
    count = spec['n_ctrl_x'] * ny * spec.get('n_ctrl_z', 1)
    if len(spec['x_decision']) != 2 * count:
        return f'Continuous field x_decision must contain {2 * count} values'
    if any(not float(spec['L_bounds'][0]) <= float(v) <= float(spec['L_bounds'][1]) for v in spec['x_decision'][:count]):
        return 'Continuous field L control values must lie within L_bounds'
    if any(not float(spec['t_bounds'][0]) <= float(v) <= float(spec['t_bounds'][1]) for v in spec['x_decision'][count:]):
        return 'Continuous field t control values must lie within t_bounds'
    return None


@dataclass
class ZoneInputConfig:
    enabled: bool = False
    axis: ZoneAxis = 'y'
    grid: Optional[Dict[str, Any]] = None
    config: Optional[Any] = None
    pareto_x_decision: Optional[Any] = field(default=None, metadata=_quantity('L, t', 'mm', 'native/preprocess/preparation_case.cpp:sigmoid_geometry', dimensions=(2,)))
    pareto_y_trans_inlet: float = field(default=0.2, metadata=_quantity('y_in/H', '1', None, dimensions=(2,)))
    pareto_y_trans_outlet: float = field(default=0.2, metadata=_quantity('y_out/H', '1', None, dimensions=(2,)))

    def validate(self) -> 'ZoneInputConfig':
        if not self.enabled:
            return self
        if self.axis not in ('x', 'y', 'grid', 'continuous'):
            raise ValueError(f'Zone axis must be x, y, grid or continuous, got {self.axis!r}')
        if self.axis == 'continuous':
            if self.grid is not None or self.pareto_x_decision is not None:
                raise ValueError('Continuous field cannot also supply grid or sigmoid decisions')
            err = validate_continuous_field_spec(self.config, is_3d=True, require_list=True)
            if err is not None:
                raise ValueError(err)
            return self
        if self.axis != 'grid':
            return self
        if not isinstance(self.grid, dict) or not self.grid.get('cells'):
            raise ValueError('Enabled grid zones require non-empty grid cells')
        for idx, cell in enumerate(self.grid['cells'], 1):
            for axis in ('x', 'y'):
                try:
                    s, e = cell[f'{axis}0'], cell[f'{axis}1']
                    ok = math.isfinite(s) and math.isfinite(e) and 0 <= s < e <= 1
                except (KeyError, TypeError):
                    ok = False
                if not ok:
                    raise ValueError(f'Zone grid cell {idx}: {axis} coordinates must be finite and satisfy 0 <= start < end <= 1')
        return self


@dataclass
class ExtrapPolicy:
    allow: bool = False


@dataclass(slots=True)
class FeatureFlags:
    port_wall_refine: bool = False
    variable_rho_cp: bool = True
    temp_unit: Literal['K', 'C'] = 'K'
    fixed_port_x_cells: tuple[int, ...] | None = None
    per_cell_hx_transfer: bool = False
    graded_t_study: bool = False
    graded_l_study: bool = False
    graded_lt_sensitivity_study: bool = False


def validate_fixed_port_grid(cells, *, nx, is_3d, port_wall_refine):
    if not is_3d or port_wall_refine:
        raise ValueError('fixed_port_x_cells requires 3D without port_wall_refine')
    if not isinstance(cells, (list, tuple)) or len(cells) != 5 or any(type(n) is not int or n < 2 for n in cells) or sum(cells) != nx:
        raise ValueError('fixed_port_x_cells requires five integers >= 2 that sum to Nx')


def _extract_continuous_halves(cf):
    if not isinstance(cf, Mapping):
        return None
    try:
        nx, ny_raw, nz = int(cf['n_ctrl_x']), int(cf['n_ctrl_y']), int(cf.get('n_ctrl_z', 1))
        ny = (ny_raw + 1) // 2 if bool(cf.get('symmetric_y', False)) else ny_raw
        half = nx * ny * nz
        x = cf['x_decision']
    except (KeyError, TypeError, ValueError):
        return None
    if half <= 0 or not isinstance(x, (list, tuple)) or len(x) != 2 * half:
        return None
    if not all(_is_finite_real(v) for v in x):
        return None
    return [float(v) for v in x[:half]], [float(v) for v in x[half:]]


def graded_t_mean_wall_mm(continuous_field) -> float | None:
    halves = _extract_continuous_halves(continuous_field)
    return float(fsum(halves[1]) / len(halves[1])) if halves is not None else None


def graded_l_mean_cell_mm(continuous_field) -> float | None:
    halves = _extract_continuous_halves(continuous_field)
    return float(fsum(halves[0]) / len(halves[0])) if halves is not None else None


def _validate_uniform_graded_axis(cf, ref_mm: float, tol_mm: float, *, study: str, axis_idx: int, bkey: str, field_name: str) -> str | None:
    if not _is_finite_real(ref_mm):
        return f'{study} requires finite {field_name}'
    halves = _extract_continuous_halves(cf)
    if halves is None:
        return f'{study} requires valid continuous_field control layout'
    bnds = cf.get(bkey)
    if not isinstance(bnds, (list, tuple)) or len(bnds) != 2 or not all(_is_finite_real(v) for v in bnds):
        return f'{study} requires finite two-element {bkey}'
    ref = float(ref_mm)
    if abs(float(bnds[0]) - ref) > tol_mm or abs(float(bnds[1]) - ref) > tol_mm or any(abs(v - ref) > tol_mm for v in halves[axis_idx]):
        return f'{study} requires uniform controls matching geometry.{field_name}'
    return None


def validate_uniform_graded_l_mm(continuous_field, l_cell_mm: float, geom_tol_mm: float) -> str | None:
    return _validate_uniform_graded_axis(continuous_field, l_cell_mm, geom_tol_mm, study='graded_t_study', axis_idx=0, bkey='L_bounds', field_name='L_cell_mm')


def validate_uniform_graded_t_mm(continuous_field, t_wall_mm: float, geom_tol_mm: float) -> str | None:
    return _validate_uniform_graded_axis(continuous_field, t_wall_mm, geom_tol_mm, study='graded_l_study', axis_idx=1, bkey='t_bounds', field_name='t_wall_mm')


@dataclass(frozen=True)
class Sco2NuConfig:
    mode: str = 'cfd_smooth'
    alpha_D: float | None = field(default=None, metadata=_quantity('C_eff,D', '1', 'Sco2NuConfig.validate'))
    alpha_G: float | None = field(default=None, metadata=_quantity('C_eff,G', '1', 'Sco2NuConfig.validate'))
    parameter_version: str = ''
    source: str = ''
    applicability: str = ''

    def validate(self):
        if self.mode not in ('cfd_smooth', 'experimental'):
            raise ValueError(f'Unsupported sCO2 Nu mode: {self.mode!r}')
        for name in ('alpha_D', 'alpha_G'):
            val = getattr(self, name)
            if val is None and self.mode == 'cfd_smooth':
                continue
            if type(val) not in (int, float) or not math.isfinite(val) or val <= 0:
                raise ValueError(f'sCO2 Nu {name} must be finite and positive')
        for name in ('parameter_version', 'source', 'applicability'):
            val = getattr(self, name)
            if not isinstance(val, str) or (self.mode == 'experimental' and not val.strip()):
                raise ValueError(f'sCO2 Nu requires {name}')
        return self


@dataclass
class ComputeConfig:
    fluid_A: FluidConfig = field(default_factory=FluidConfig)
    fluid_B: FluidConfig = field(default_factory=FluidConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    bc_A: PartialBCConfig = field(default_factory=PartialBCConfig)
    bc_B: PartialBCConfig = field(default_factory=PartialBCConfig)
    zones: ZoneInputConfig = field(default_factory=ZoneInputConfig)
    extrap: ExtrapPolicy = field(default_factory=ExtrapPolicy)
    flags: FeatureFlags = field(default_factory=FeatureFlags)
    envelope_mode: str = 'raise'
    df_mode: DFMode = 'cfd_smooth'
    sco2_nu: Sco2NuConfig = field(default_factory=Sco2NuConfig)

    @property
    def is_3d(self) -> bool:
        return int(self.solver.Nz) >= 2

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> 'ComputeConfig':
        from tm1.file_io.text_file import read_json
        return cls.from_dict(read_json(path))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.flags.fixed_port_x_cells is None:
            data['flags'].pop('fixed_port_x_cells')
        else:
            data['flags']['fixed_port_x_cells'] = list(self.flags.fixed_port_x_cells)
        for k in ('per_cell_hx_transfer', 'graded_t_study', 'graded_l_study', 'graded_lt_sensitivity_study'):
            if not getattr(self.flags, k):
                data['flags'].pop(k)
        return data

    def to_json(self, path: Union[str, Path]) -> None:
        from tm1.file_io.text_file import write_json
        write_json(path, self.to_dict())

    def validate_static_inputs(self, *, _native_preparation: bool = False) -> 'ComputeConfig':
        _validate_static_settings(vars(self), lambda: self.is_3d, _native_preparation=_native_preparation)
        return self

    def validate(self, *, resolved_inlet_speeds: bool = False, _native_preparation: bool = False) -> 'ComputeConfig':
        try:
            return self._validate_inputs(resolved_inlet_speeds, _native_preparation)
        except (TypeError, ValueError, ArithmeticError):
            if _native_preparation:
                self._validate_inputs(resolved_inlet_speeds, False)
            raise

    def _validate_inputs(self, resolved_inlet_speeds, native_preparation):
        self.validate_static_inputs(_native_preparation=native_preparation)
        _validate_inlet_speeds(self.fluid_A, self.fluid_B, resolved_inlet_speeds)
        ge = self.geometry
        if self.df_mode == 'experimental' and not native_preparation:
            from tm1.cpp_interface import _native_df
            from tm1.model_configs.df_domain import CASE_GEOMETRY_LIMITS, TRAIN_L, TRAIN_T
            from tm1.model_configs.model_parameters import load_preparation_df_parameters
            if self.flags.per_cell_hx_transfer:
                if not TRAIN_L[0] <= ge.L_cell_mm <= TRAIN_L[1] or not TRAIN_T[0] <= ge.t_wall_mm <= TRAIN_T[1]:
                    raise ValueError(f'V2 geometry must lie inside the CFD grid: {CASE_GEOMETRY_LIMITS}')
                for side, fl in (('A', self.fluid_A), ('B', self.fluid_B)):
                    if fl.mass_flow_kg_s is not None and not resolved_inlet_speeds:
                        continue
                    try:
                        _native_df.selection(ge.tpms, fl.type, ge.L_cell_mm, ge.t_wall_mm, fl.u_mps, transfer=False, hx_design=True)
                    except ValueError as exc:
                        raise ValueError(f'experimental calibration unavailable for active side {side}: {exc}') from exc
                return self

            domain = (ge.L_dom_m, ge.H_dom_m, ge.Lz_m) if self.is_3d else (ge.L_dom_m, ge.H_dom_m)
            native_dom = all(type(v) in (int, float) for v in (*domain, ge.delta_levelset))
            gmode = (1 if self.zones.axis == 'continuous' else 2) if self.zones.enabled else 0
            fluids = (self.fluid_A.type, self.fluid_B.type)
            hx = None
            scope = _native_df.experiment_scope(ge.tpms, fluids, gmode, ge.L_cell_mm, ge.t_wall_mm, native_dom and ge.delta_levelset == 0., domain if native_dom else ())
            if scope is None:
                hx = load_preparation_df_parameters()['hx']
                cell, wall = hx['geometry_mm']
                tol = hx['geometry_absolute_tolerance_mm']
                transfer = gmode == 1 and ge.tpms == 'Gyroid' and fluids == ('air', 'water') and math.isclose(ge.L_cell_mm, cell, rel_tol=0., abs_tol=tol) and math.isclose(ge.t_wall_mm, wall, rel_tol=0., abs_tol=tol)
                layout, hx_domain = (not gmode or transfer or fluids == ('co2', 'co2')), None
            else:
                transfer, layout, hx_domain = scope
                if not native_dom:
                    hx_domain = None
            if not layout:
                raise ValueError('experimental calibration currently requires uniform L/t')
            for side, fl in (('A', self.fluid_A), ('B', self.fluid_B)):
                if fl.type == 'co2' or (fl.mass_flow_kg_s is not None and not resolved_inlet_speeds):
                    continue
                try:
                    sel = _native_df.selection(ge.tpms, fl.type, ge.L_cell_mm, ge.t_wall_mm, fl.u_mps, transfer=transfer, hx_design=True)
                    if not sel.branch:
                        _native_df.scales(ge.tpms, sel, ge.L_cell_mm, ge.t_wall_mm)
                except ValueError as exc:
                    raise ValueError(f'experimental calibration unavailable for active side {side}: {exc}') from exc
                if not sel.scope:
                    continue
                if hx_domain is None:
                    hx = hx or load_preparation_df_parameters()['hx']
                    hx_domain = ge.delta_levelset == 0. and all(math.isclose(v, t) for v, t in zip(domain, hx['domain_m']))
                if (fl.type == 'sco2' or transfer) and not hx_domain:
                    raise ValueError(f'experimental calibration side {side} is HX-effective and requires delta=0 with the matching campaign domain')
                if ge.delta_levelset != 0.:
                    raise ValueError(f'experimental calibration side {side} is HX-effective and requires delta=0')
        return self

    @classmethod
    def from_dict(cls, data: Dict[str, Any], *, prepared_grid: bool = False, _native_preparation: bool = False) -> 'ComputeConfig':
        if not isinstance(data, dict):
            raise ValueError('ComputeConfig must be a JSON object')
        reject_retired_research_options(data)
        if 'domain' not in data:
            return cls(**_decode_canonical_settings(cls, data, prepared_grid=prepared_grid)).validate(_native_preparation=_native_preparation)
        if set(data) - {'_meta', 'geometry', 'domain', '_excluded', 'sco2_nu'}:
            raise ValueError(f'mixed or unknown legacy config fields: {sorted(set(data) - {"_meta", "geometry", "domain", "_excluded", "sco2_nu"})}')
        gr, dr = data.get('geometry', {}) or {}, data.get('domain', {}) or {}
        if (ug := set(gr) - {'tpms', 'L_cell_mm', 't_wall_mm', 'k_s_W_mK'}):
            raise ValueError(f'legacy geometry has canonical or unknown fields: {sorted(ug)}')
        if (ud := set(dr) - {'L_dom_m', 'H_dom_m', 'Lz_m', 'n_units', 'a_flow_per_unit_m2'}):
            raise ValueError(f'legacy domain has unknown fields: {sorted(ud)}')
        geom = GeometryConfig(
            tpms=gr.get('tpms', 'Gyroid'), L_cell_mm=float(gr.get('L_cell_mm', 7.0)), t_wall_mm=float(gr.get('t_wall_mm', 0.6)),
            k_s_W_mK=float(gr.get('k_s_W_mK', 16.0)), L_dom_m=float(dr.get('L_dom_m', 0.182)), H_dom_m=float(dr.get('H_dom_m', 0.042)),
            Lz_m=float(dr['Lz_m']) if 'Lz_m' in dr else None,
        )
        return cls(geometry=geom, sco2_nu=Sco2NuConfig(**data.get('sco2_nu', {}))).validate()


def _validate_static_settings(values, is_3d, *, _native_preparation=False, port_windows_fit=None):
    solver, zones, extrap, flags, nu = values['solver'], values['zones'], values['extrap'], values['flags'], values['sco2_nu']
    df_mode, ge, fluid_a, fluid_b, bc_a, bc_b = values['df_mode'], values['geometry'], values['fluid_A'], values['fluid_B'], values['bc_A'], values['bc_B']

    validate_enthalpy_algorithm(solver.enthalpy_algorithm, solver.enthalpy_temperature_tol_K)
    validate_simple_velocity_relaxation(solver.simple_velocity_relaxation)
    for name in ('ltne_enthalpy_outer', 'ltne_enthalpy_nsweep', 'model_h_max_iterations'):
        v = getattr(solver, name)
        if v is not None and (type(v) is not int or v < (0 if name == 'ltne_enthalpy_nsweep' else 1)):
            raise ValueError(f'ComputeConfig.solver.{name} must be an integer')
    for name in ('ltne_enthalpy_omega', 'ltne_enthalpy_tol', 'ltne_enthalpy_coupled_energy_tol', 'ltne_enthalpy_equation_energy_tol', 'model_h_temperature_tol_K', 'model_h_q_relative_tol'):
        v = getattr(solver, name)
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v) or v <= 0. or (name == 'ltne_enthalpy_omega' and v > 1.)):
            raise ValueError(f'ComputeConfig.solver.{name} is invalid')
    if type(solver.require_enthalpy_update_on_temperature) is not bool:
        raise ValueError('ComputeConfig.solver.require_enthalpy_update_on_temperature must be boolean')
    for name, v in (
        ('zones.enabled', zones.enabled), ('extrap.allow', extrap.allow),
        ('flags.port_wall_refine', flags.port_wall_refine), ('flags.variable_rho_cp', flags.variable_rho_cp),
        ('flags.per_cell_hx_transfer', flags.per_cell_hx_transfer), ('flags.graded_t_study', flags.graded_t_study),
        ('flags.graded_l_study', flags.graded_l_study), ('flags.graded_lt_sensitivity_study', flags.graded_lt_sensitivity_study),
    ):
        if type(v) is not bool:
            raise ValueError(f'ComputeConfig.{name} must be boolean')
    for name in ('Nx', 'Ny', 'Nz', 'max_iter_simple', 'max_outer_ltne'):
        v = getattr(solver, name)
        if v is not None and type(v) is not int:
            raise ValueError(f'ComputeConfig.solver.{name}={v!r} must be an integer')
        if v is None and name not in ('max_iter_simple', 'max_outer_ltne'):
            raise ValueError(f'ComputeConfig.solver.{name}={v!r} must be an integer')
    if flags.fixed_port_x_cells is not None:
        validate_fixed_port_grid(flags.fixed_port_x_cells, nx=solver.Nx, is_3d=is_3d(), port_wall_refine=flags.port_wall_refine)
    zones.validate()
    if zones.enabled and zones.axis in ('x', 'y', 'grid'):
        src = zones.grid if zones.axis == 'grid' else zones.config
        for k, exp in (('tpms_type', ge.tpms), ('k_s', ge.k_s_W_mK)):
            act = src.get(k, exp) if isinstance(src, dict) else getattr(src, k, exp)
            if act != exp:
                raise ValueError(f'ComputeConfig.zones.{k}={act!r} conflicts with main geometry value {exp!r}')
    nu.validate()
    if zones.enabled and zones.axis == 'continuous':
        assert zones.config is not None
        if ge.delta_levelset != 0.0:
            raise ValueError('Continuous spatial fields require delta_levelset=0')
        if not is_3d() and 'n_ctrl_z' in zones.config:
            raise ValueError('2D continuous fields cannot supply n_ctrl_z')
    if df_mode not in ('cfd_smooth', 'experimental'):
        raise ValueError(f"ComputeConfig.df_mode={df_mode!r} — must be 'cfd_smooth' or 'experimental'")

    def _bad(name, v):
        raise ValueError(f'ComputeConfig.{name}={v!r} — must be finite and > 0')

    checks = [('geometry.L_dom_m', ge.L_dom_m), ('geometry.H_dom_m', ge.H_dom_m), ('geometry.L_cell_mm', ge.L_cell_mm),
              ('geometry.t_wall_mm', ge.t_wall_mm), ('geometry.k_s_W_mK', ge.k_s_W_mK)]
    if ge.Lz_m is not None:
        checks.append(('geometry.Lz_m', ge.Lz_m))
    for side, fl in (('A', fluid_a), ('B', fluid_b)):
        if fl.mass_flow_kg_s is not None:
            if type(fl.mass_flow_kg_s) not in (int, float) or not math.isfinite(fl.mass_flow_kg_s) or fl.mass_flow_kg_s <= 0:
                _bad(f'fluid_{side}.mass_flow_kg_s', fl.mass_flow_kg_s)
            if ge.Lz_m is None:
                raise ValueError('Total mass flow requires an explicit positive geometry.Lz_m')
        checks += [(f'fluid_{side}.T_in_K', fl.T_in_K), (f'fluid_{side}.P_in_Pa', fl.P_in_Pa)]
    for name, v in checks:
        try:
            fv = float(v)
        except (TypeError, ValueError):
            _bad(name, v)
        if not math.isfinite(fv) or fv <= 0.0:
            _bad(name, v)
    for name, n in (('solver.Nx', solver.Nx), ('solver.Ny', solver.Ny), ('solver.Nz', solver.Nz)):
        if n < 1:
            raise ValueError(f'ComputeConfig.{name}={n} — must be >= 1')
    if is_3d() and ge.Lz_m is None:
        raise ValueError(f'ComputeConfig.geometry.Lz_m is None but solver.Nz={solver.Nz} >= 2 requires explicit Lz_m')

    for side, bc in (('A', bc_a), ('B', bc_b)):
        if not isinstance(bc.uniform_inlet_2d, bool):
            raise ValueError(f'ComputeConfig.bc_{side}.uniform_inlet_2d must be boolean')
        if (bc.in_w <= 0.0) != (bc.out_w <= 0.0):
            raise ValueError(f'ComputeConfig.bc_{side}.in_w and out_w must both be positive, or both be <= 0')
        if _native_preparation and type(bc.dir) is int and 0 <= bc.dir < (6 if is_3d() else 4):
            flds: tuple = (bc.in_ctr, bc.in_w, bc.out_ctr, bc.out_w) if bc.in_w > 0 else (ge.H_dom_m if bc.dir < 2 else ge.L_dom_m,)
            if is_3d():
                for pair in ((bc.in_z_ctr, bc.in_z_w), (bc.out_z_ctr, bc.out_z_w)):
                    if any(v is not None for v in pair):
                        flds += pair
            if all(type(v) in (int, float, bool) for v in flds) and isfinite(bc.in_w) and isfinite(bc.out_w):
                continue
        pipe = bc_to_dict(bc, ge.L_dom_m, ge.H_dom_m, side='A', with_z=is_3d())
        if port_windows_fit is not None and type(bc.dir) is int and 0 <= bc.dir < 4 and not is_3d():
            cross = ge.H_dom_m if bc.dir < 2 else ge.L_dom_m
            win = (cross, pipe['in_ctr'], pipe['in_w'], pipe['out_ctr'], pipe['out_w'])
            if all(type(v) is float for v in win) and port_windows_fit(*win):
                continue
        from tm1.data_types.validator import validate_pipe_config
        errs = [str(p) for p in validate_pipe_config(pipe, ge.L_dom_m, ge.H_dom_m, Lz_dom=ge.Lz_m, is_3d=is_3d()) if p.severity == 'error']
        if errs:
            raise ValueError(f'ComputeConfig.bc_{side} is invalid: ' + '; '.join(errs))

    for gname, gval in (('solver.outer_tol_K', solver.outer_tol_K), ('solver.mom_tol', solver.mom_tol),
                        ('solver.mass_local_tol', solver.mass_local_tol), ('solver.mass_global_tol', solver.mass_global_tol)):
        if gval is not None:
            try:
                fv = float(gval)
            except (TypeError, ValueError):
                _bad(gname, gval)
            if not math.isfinite(fv) or fv <= 0.0:
                _bad(gname, gval)
    from tm1.run_control.run_environment import require_f2_mode
    require_f2_mode(solver.convergence_mode)
    if solver.max_iter_simple is not None and solver.max_iter_simple < 1:
        raise ValueError(f'ComputeConfig.solver.max_iter_simple={solver.max_iter_simple} — must be >= 1')
    if solver.max_outer_ltne is not None and solver.max_outer_ltne < 2:
        raise ValueError(f'ComputeConfig.solver.max_outer_ltne={solver.max_outer_ltne} — must be >= 2')

    from tm1.model_configs.df_domain import CASE_GEOMETRY_LIMITS, TRAIN_L, TRAIN_T
    if not TRAIN_L[0] <= ge.L_cell_mm <= TRAIN_L[1] or not TRAIN_T[0] <= ge.t_wall_mm <= TRAIN_T[1]:
        raise ValueError(f'V2 geometry must lie inside the CFD grid: {CASE_GEOMETRY_LIMITS}')

    active_studies = [n for n in ('graded_t_study', 'graded_l_study', 'graded_lt_sensitivity_study') if getattr(flags, n)]
    if len(active_studies) > 1:
        raise ValueError(f'ComputeConfig.flags study modes are mutually exclusive: {active_studies}')
    if flags.per_cell_hx_transfer and not active_studies:
        raise ValueError('ComputeConfig.flags.per_cell_hx_transfer requires a graded study flag')
    if active_studies:
        sf = active_studies[0]
        if not is_3d() or not (zones.enabled and zones.axis == 'continuous' and isinstance(zones.config, dict)) or ge.delta_levelset != 0.0:
            raise ValueError(f'ComputeConfig.flags.{sf} requires 3D continuous zones with delta_levelset=0')
        spec = zones.config
        if not (TRAIN_L[0] <= spec['L_bounds'][0] <= spec['L_bounds'][1] <= TRAIN_L[1]) or not (TRAIN_T[0] <= spec['t_bounds'][0] <= spec['t_bounds'][1] <= TRAIN_T[1]):
            raise ValueError(f'{sf} L/t bounds must lie inside the CFD grid: {CASE_GEOMETRY_LIMITS}')
        from tm1.model_configs.model_parameters import load_preparation_df_parameters
        gtol = float(load_preparation_df_parameters()['hx']['geometry_absolute_tolerance_mm'])
        if sf == 'graded_t_study':
            if (err := validate_uniform_graded_l_mm(spec, ge.L_cell_mm, gtol)) is not None:
                raise ValueError(f'ComputeConfig.flags.{err}')
            mt = graded_t_mean_wall_mm(spec)
            if mt is None or abs(ge.t_wall_mm - mt) > gtol:
                raise ValueError('ComputeConfig.flags.graded_t_study requires geometry.t_wall_mm equal to mean(t_ctrl)')
        elif sf == 'graded_l_study':
            if ge.tpms != 'Gyroid' or (fluid_a.type, fluid_b.type) != ('air', 'water'):
                raise ValueError('ComputeConfig.flags.graded_l_study requires Gyroid with air (A) and water (B)')
            if df_mode == 'experimental' and not flags.per_cell_hx_transfer:
                raise ValueError("ComputeConfig.flags.graded_l_study with df_mode='experimental' requires per_cell_hx_transfer=True")
            if (err := validate_uniform_graded_t_mm(spec, ge.t_wall_mm, gtol)) is not None:
                raise ValueError(f'ComputeConfig.flags.{err}')
            ml = graded_l_mean_cell_mm(spec)
            if ml is None or abs(ge.L_cell_mm - ml) > gtol:
                raise ValueError('ComputeConfig.flags.graded_l_study requires geometry.L_cell_mm equal to mean(L_ctrl)')
        else:
            ml, mt = graded_l_mean_cell_mm(spec), graded_t_mean_wall_mm(spec)
            if not flags.per_cell_hx_transfer or ml is None or abs(ge.L_cell_mm - ml) > gtol or mt is None or abs(ge.t_wall_mm - mt) > gtol:
                raise ValueError('ComputeConfig.flags.graded_lt_sensitivity_study requires per_cell_hx_transfer and mean L/t matching geometry')
    if flags.per_cell_hx_transfer and (df_mode != 'experimental' or ge.tpms != 'Gyroid' or (fluid_a.type, fluid_b.type) != ('air', 'water')):
        raise ValueError("ComputeConfig.flags.per_cell_hx_transfer requires experimental Gyroid air/water")

    fluids = (fluid_a.type, fluid_b.type)
    for side, fl in (('A', fluid_a), ('B', fluid_b)):
        if fl.type == 'air':
            validate_air_inlet_pressure(fl.P_in_Pa, side=side, field=f'fluid_{side}.P_in_Pa')
        elif fl.type == 'sco2':
            if not SCO2_T_RANGE_K[0] <= fl.T_in_K <= SCO2_T_RANGE_K[1]:
                raise ValueError(f'sCO2 fluid {side} temperature must be {SCO2_T_RANGE_K[0]:g}..{SCO2_T_RANGE_K[1]:g} K')
            if not SCO2_P_RANGE_PA[0] <= fl.P_in_Pa <= SCO2_P_RANGE_PA[1]:
                from tm1.run_control.diagnostics import diagnosed, record_value
                pr = record_value(fl.P_in_Pa)
                raise diagnosed(ValueError(f'sCO2 fluid {side} pressure must be {SCO2_P_RANGE_PA[0]/1e6:g}..{SCO2_P_RANGE_PA[1]/1e6:g} MPa'),
                                'input.invalid', field=f'fluid_{side}.P_in_Pa', side=side, P_abs_Pa=int(pr) if isinstance(pr, bool) else pr, bounds_Pa=SCO2_P_RANGE_PA)
    for fluid, label in (('sco2', 'sCO2 V2'), ('co2', 'CO2')):
        if fluid in fluids:
            if zones.enabled and zones.axis != 'continuous' and fluid in _GEOMETRY_RESTRICTIONS['discrete_zones']:
                raise ValueError(f'{label} does not support discrete zones')
            if ge.delta_levelset != 0. and fluid in _GEOMETRY_RESTRICTIONS['levelset_offset']:
                raise ValueError('CO2 requires symmetric delta_levelset=0 geometry' if fluid == 'co2' else 'sCO2 V2 requires delta_levelset=0')


def _validate_inlet_speeds(fluid_a, fluid_b, resolved_inlet_speeds):
    for side, fl in (('A', fluid_a), ('B', fluid_b)):
        if fl.mass_flow_kg_s is not None and not resolved_inlet_speeds:
            continue
        try:
            spd = float(fl.u_mps)
        except (TypeError, ValueError):
            spd = math.nan
        if not math.isfinite(spd) or spd <= 0:
            raise ValueError(f'ComputeConfig.fluid_{side}.u_mps={fl.u_mps!r} — must be finite and > 0')


def _decode_canonical_settings(cls, data, *, prepared_grid):
    unknown = set(data) - set(cls.__dataclass_fields__)
    if unknown:
        raise ValueError(f'unknown ComputeConfig fields: {sorted(unknown)}')
    so_d = dict(data.get('solver', {}) or {})
    if prepared_grid:
        so_d.setdefault('enthalpy_algorithm', 'temperature_sou')
        so_d.setdefault('enthalpy_temperature_tol_K', 1e-8)
    reject_retired_research_options(so_d)
    dropped = [k for k in ('alpha_T', 'tol_simple') if k in so_d]
    for k in dropped:
        del so_d[k]
    if dropped:
        warnings.warn(f"solver config keys {dropped} are retired and were ignored; F2 uses mom_tol, mass_local_tol and mass_global_tol. Full-compute and multi-condition solve budgets use 'solver'.", stacklevel=3)
    fl_d = dict(data.get('flags', {}) or {})
    reject_retired_research_options(fl_d)
    if isinstance(fl_d.get('fixed_port_x_cells'), list):
        fl_d['fixed_port_x_cells'] = tuple(fl_d['fixed_port_x_cells'])
    if 'wall_refine_3d' in fl_d:
        retired = fl_d.pop('wall_refine_3d')
        if type(retired) is not bool:
            raise ValueError('flags.wall_refine_3d must be boolean')
        if retired and not prepared_grid:
            raise ValueError('wall_refine_3d is retired. Select port_wall_refine with total grid counts.')
    return dict(
        fluid_A=FluidConfig(**(data.get('fluid_A') or {})),
        fluid_B=FluidConfig(**(data.get('fluid_B') or {})),
        geometry=GeometryConfig(**(data.get('geometry') or {})),
        solver=SolverConfig(**so_d),
        bc_A=PartialBCConfig(**(data.get('bc_A') or {})),
        bc_B=PartialBCConfig(**(data.get('bc_B') or {})),
        zones=ZoneInputConfig(**(data.get('zones') or {})),
        flags=FeatureFlags(**fl_d),
        extrap=ExtrapPolicy(**(data.get('extrap') or {})),
        envelope_mode=data.get('envelope_mode', 'raise'),
        df_mode=data.get('df_mode', 'cfd_smooth'),
        sco2_nu=Sco2NuConfig(**(data.get('sco2_nu') or {})),
    )


def _checked_saved_2d_settings(data, *, port_windows_fit=None):
    reject_retired_research_options(data)
    values = _decode_canonical_settings(ComputeConfig, data, prepared_grid=True)
    _validate_static_settings(values, lambda: int(values['solver'].Nz) >= 2, port_windows_fit=port_windows_fit)
    _validate_inlet_speeds(values['fluid_A'], values['fluid_B'], resolved_inlet_speeds=False)
    return values


__all__ = [
    'FluidType', 'DFMode', 'TPMSType', 'ZoneAxis', 'FluidConfig', 'GeometryConfig', 'SolverConfig',
    'PartialBCConfig', 'ZoneInputConfig', 'ExtrapPolicy', 'FeatureFlags', 'ComputeConfig', 'Sco2NuConfig',
]
