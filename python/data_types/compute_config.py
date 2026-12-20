from __future__ import annotations

from collections.abc import Mapping
import warnings
from dataclasses import asdict, dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple, Union

from tm1.model_configs.model_parameters import (
    air_pressure_limit_error, load_model_parameters,
)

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
        raise diagnosed(
            ValueError(error_text(side)), 'input.invalid',
            field=field, side=side, P_abs_Pa=value, max_Pa=AIR_MAX_P_PA,
        )

def validate_enthalpy_algorithm(algorithm, temperature_tolerance):
    if algorithm not in ('legacy_h_fou', 'temperature_fou', 'temperature_sou'):
        raise ValueError(f'unsupported enthalpy_algorithm: {algorithm}')
    if (isinstance(temperature_tolerance, bool)
            or not isinstance(temperature_tolerance, (int, float))
            or not isfinite(temperature_tolerance) or temperature_tolerance <= 0.):
        raise ValueError('enthalpy_temperature_tol_K must be finite and positive')

def validate_simple_velocity_relaxation(value):
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                              or not isfinite(value) or not 0. < value <= 1.):
        raise ValueError('simple_velocity_relaxation must be in (0, 1]')

def reject_retired_research_options(config):
    outer = sorted(key for key in config if key in (
        'outer_anderson', 'outer_anderson_m', 'outer_anderson_trust',
        'outer_anderson_patience'))
    if outer:
        raise ValueError(
            f'Outer property Anderson is retired: {outer}. Remove these research options.')
    retired = sorted(key for key in config
                     if key in ('partial_B_closure', 'audit_zero_K_ffB_at_outlet')
                     or isinstance(key, str) and key.startswith(('m4_', 'chi_B_', 'audit_h2_')))
    if retired:
        raise ValueError(
            f'B-side participation experiments are retired: {retired}. '
            'Remove these research options; physical port boundaries remain supported.')
    roughness = sorted(key for key in config if key in ('rough_mode', 'roughness_resolved'))
    if roughness:
        raise ValueError(
            f'Air roughness overrides are retired: {roughness}. Remove these research options.')

def _quantity(symbol, unit, range_ref='ComputeConfig.validate_static_inputs', *,
              dimensions=(2, 3)):
    return dict(symbol=symbol, unit=unit, dimensions=dimensions,
                range_ref=range_ref)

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
    outer_tol_K: Optional[float] = field(
        default=_MODEL['native_controls']['outer_tol_K'], metadata=_quantity('ΔT', 'K'))
    max_iter_simple: Optional[int] = None
    simple_velocity_relaxation: Optional[float] = None
    Nx: int = field(default=30, metadata=_quantity('N_x', '1'))
    Ny: int = field(default=60, metadata=_quantity('N_y', '1'))
    Nz: int = field(default=1, metadata=_quantity('N_z', '1'))
    T_s_init_K: Optional[float] = field(
        default=None, metadata=_quantity('T_s,0', 'K', 'native/solver/full_2d.cpp:validate (2D)'))
    convergence_mode: Optional[str] = None      # None -> pipelines resolve 'f2'
    mom_tol: Optional[float] = None
    mass_local_tol: Optional[float] = None
    mass_global_tol: Optional[float] = None
    enthalpy_algorithm: Literal['legacy_h_fou', 'temperature_fou', 'temperature_sou'] = _MODEL['native_controls']['enthalpy_algorithm']
    enthalpy_temperature_tol_K: float = field(
        default=_MODEL['native_controls']['enthalpy_temperature_tol_K'],
        metadata=_quantity('ΔT', 'K', 'validate_enthalpy_algorithm'))
    model_h_max_iterations: Optional[int] = None
    model_h_temperature_tol_K: Optional[float] = field(default=None, metadata=_quantity('ΔT', 'K'))
    model_h_q_relative_tol: Optional[float] = None
    ltne_enthalpy_outer: Optional[int] = None
    ltne_enthalpy_nsweep: Optional[int] = None
    ltne_enthalpy_omega: Optional[float] = None
    ltne_enthalpy_tol: Optional[float] = None  # normalized enthalpy update, not K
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

def bc_to_dict(bc: 'PartialBCConfig', L_dom: float, H_dom: float,
               *, side: str = 'A', with_z: bool = False):
    for width in (bc.in_w, bc.out_w):
        try:
            finite = isfinite(width)
        except (TypeError, ValueError, OverflowError):
            finite = False
        if not finite:
            raise ValueError('port width must be finite before full-face normalization')
    is_x_flow = bc.dir in (0, 1)
    cross_dim = H_dom if is_x_flow else L_dom
    if side == 'B' and bc.in_w <= 0 and bc.out_w <= 0:
        return None
    d: Dict[str, Any]
    if (bc.in_w > 0 and bc.out_w > 0) or side == 'B':
        d = dict(dir=bc.dir, in_ctr=bc.in_ctr, in_w=bc.in_w,
                 out_ctr=bc.out_ctr, out_w=bc.out_w)
    else:
        d = dict(dir=bc.dir, in_ctr=cross_dim / 2, in_w=cross_dim,
                 out_ctr=cross_dim / 2, out_w=cross_dim)
    if with_z:
        for end in ('in', 'out'):
            center, width = getattr(bc, f'{end}_z_ctr'), getattr(bc, f'{end}_z_w')
            if center is not None or width is not None:
                d[f'{end}_z_ctr'] = center
                d[f'{end}_z_w'] = width
    if not with_z and bc.uniform_inlet_2d:
        d['uniform_inlet_2d'] = True
    return d

@dataclass
class ZoneInputConfig:
    enabled: bool = False
    axis: ZoneAxis = 'y'
    grid: Optional[Dict[str, Any]] = None  # cells / tpms_type / k_s
    config: Optional[Any] = None  # 1D ZoneConfig or canonical 1D/continuous dictionary
    pareto_x_decision: Optional[Any] = field(
        default=None, metadata=_quantity('L, t', 'mm', 'native/preprocess/preparation_case.cpp:sigmoid_geometry',
                                         dimensions=(2,)))
    pareto_y_trans_inlet: float = field(
        default=0.2, metadata=_quantity('y_in/H', '1', None, dimensions=(2,)))
    pareto_y_trans_outlet: float = field(
        default=0.2, metadata=_quantity('y_out/H', '1', None, dimensions=(2,)))

    def validate(self) -> 'ZoneInputConfig':
        import math

        if not self.enabled:
            return self
        if self.axis not in ('x', 'y', 'grid', 'continuous'):
            raise ValueError(f'Zone axis must be x, y, grid or continuous, got {self.axis!r}')
        if self.axis == 'continuous':
            from tm1.model_configs.df_domain import TRAIN_L, TRAIN_T
            required = {'x_decision', 'n_ctrl_x', 'n_ctrl_y', 'symmetric_y',
                        'spline_order', 'L_bounds', 't_bounds'}
            spec = self.config
            if (not isinstance(spec, dict) or not required <= set(spec)
                    or set(spec) - required - {'n_ctrl_z'}):
                raise ValueError(f'Continuous field config requires {sorted(required)} and optional n_ctrl_z')
            if self.grid is not None or self.pareto_x_decision is not None:
                raise ValueError('Continuous field cannot also supply grid or sigmoid decisions')
            control_keys = ('n_ctrl_x', 'n_ctrl_y') + (('n_ctrl_z',) if 'n_ctrl_z' in spec else ())
            for name in (*control_keys, 'spline_order'):
                if type(spec[name]) is not int:
                    raise ValueError(f'Continuous field {name} must be an integer')
            order = spec['spline_order']
            if not 1 <= order <= 3:
                raise ValueError('Continuous field spline_order must be 1..3')
            if any(spec[name] < 1 for name in control_keys):
                raise ValueError('Continuous field needs >=1 controls per axis')
            if type(spec['symmetric_y']) is not bool:
                raise ValueError('Continuous field symmetric_y must be boolean')
            for name in ('x_decision', 'L_bounds', 't_bounds'):
                values = spec[name]
                if not isinstance(values, list) or any(
                        type(value) not in (int, float) or not math.isfinite(value) for value in values):
                    raise ValueError(f'Continuous field {name} must be a list of finite numbers')
            for name, resource in (('L_bounds', TRAIN_L), ('t_bounds', TRAIN_T)):
                bounds = spec[name]
                if len(bounds) != 2 or not resource[0] <= bounds[0] <= bounds[1] <= resource[1]:
                    raise ValueError(f'Continuous field {name} must be ordered within {resource} mm')
            ny = (spec['n_ctrl_y'] + 1) // 2 if spec['symmetric_y'] else spec['n_ctrl_y']
            count = spec['n_ctrl_x'] * ny * spec.get('n_ctrl_z', 1)
            if len(spec['x_decision']) != 2 * count:
                raise ValueError(f'Continuous field x_decision must contain {2 * count} values')
            for values, bounds in ((spec['x_decision'][:count], spec['L_bounds']),
                                   (spec['x_decision'][count:], spec['t_bounds'])):
                if any(not bounds[0] <= value <= bounds[1] for value in values):
                    raise ValueError('Continuous field control values must lie within their L/t bounds')
            return self
        if self.axis != 'grid':
            return self
        if not isinstance(self.grid, dict) or not self.grid.get('cells'):
            raise ValueError('Enabled grid zones require non-empty grid cells')
        for index, cell in enumerate(self.grid['cells'], 1):
            for axis in ('x', 'y'):
                try:
                    start, end = cell[f'{axis}0'], cell[f'{axis}1']
                    valid = (math.isfinite(start) and math.isfinite(end)
                             and 0 <= start < end <= 1)
                except (KeyError, TypeError):
                    valid = False
                if not valid:
                    raise ValueError(
                        f'Zone grid cell {index}: {axis} coordinates must be '
                        'finite and satisfy 0 <= start < end <= 1')
        return self

@dataclass
class ExtrapPolicy:
    allow: bool = False

@dataclass(slots=True)
class FeatureFlags:
    port_wall_refine: bool = False  # 2D/3D port-aligned graded grid; Nx/Ny/Nz are totals
    variable_rho_cp: bool = True   # default ON (local-P gas density; 2026-06-09)
    temp_unit: Literal['K', 'C'] = 'K'
    fixed_port_x_cells: tuple[int, ...] | None = None
    per_cell_hx_transfer: bool = False
    graded_t_study: bool = False
    graded_l_study: bool = False
    graded_lt_sensitivity_study: bool = False

def validate_fixed_port_grid(cells, *, nx, is_3d, port_wall_refine):
    if not is_3d or port_wall_refine:
        raise ValueError('fixed_port_x_cells requires 3D without port_wall_refine')
    if (not isinstance(cells, (list, tuple)) or len(cells) != 5
            or any(type(n) is not int or n < 2 for n in cells) or sum(cells) != nx):
        raise ValueError('fixed_port_x_cells requires five integers >= 2 that sum to Nx')

def _is_finite_real(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and isfinite(float(value))

def _extract_continuous_halves(continuous_field):
    if not isinstance(continuous_field, Mapping):
        return None
    try:
        nx = int(continuous_field['n_ctrl_x'])
        ny_raw = int(continuous_field['n_ctrl_y'])
        nz = int(continuous_field.get('n_ctrl_z', 1))
        sym_y = bool(continuous_field.get('symmetric_y', False))
        x_dec = continuous_field['x_decision']
    except (KeyError, TypeError, ValueError):
        return None
    ny = (ny_raw + 1) // 2 if sym_y else ny_raw
    half = nx * ny * nz
    if half <= 0 or not isinstance(x_dec, (list, tuple)) or len(x_dec) != 2 * half:
        return None
    l_ctrl, t_ctrl = x_dec[:half], x_dec[half:]
    if not (all(_is_finite_real(v) for v in l_ctrl) and all(_is_finite_real(v) for v in t_ctrl)):
        return None
    return [float(v) for v in l_ctrl], [float(v) for v in t_ctrl]

def graded_t_mean_wall_mm(continuous_field) -> float | None:
    from math import fsum

    halves = _extract_continuous_halves(continuous_field)
    if halves is None:
        return None
    _, t_ctrl = halves
    return float(fsum(t_ctrl) / len(t_ctrl))

def graded_l_mean_cell_mm(continuous_field) -> float | None:
    from math import fsum

    halves = _extract_continuous_halves(continuous_field)
    if halves is None:
        return None
    l_ctrl, _ = halves
    return float(fsum(l_ctrl) / len(l_ctrl))

def validate_continuous_field_spec(spec, *, is_3d: bool = True) -> str | None:
    from tm1.model_configs.df_domain import TRAIN_L, TRAIN_T

    required = {'x_decision', 'n_ctrl_x', 'n_ctrl_y', 'symmetric_y',
                'spline_order', 'L_bounds', 't_bounds'}
    if not isinstance(spec, Mapping):
        return 'Continuous field config must be a mapping'
    allowed_extra = {'n_ctrl_z'} if is_3d else set()
    if not required <= set(spec) or set(spec) - required - allowed_extra:
        return f'Continuous field config requires {sorted(required)} and optional n_ctrl_z'
    control_keys = ('n_ctrl_x', 'n_ctrl_y') + (('n_ctrl_z',) if 'n_ctrl_z' in spec else ())
    for name in (*control_keys, 'spline_order'):
        if type(spec[name]) is not int:
            return f'Continuous field {name} must be an integer'
    order = spec['spline_order']
    if not 1 <= order <= 3:
        return 'Continuous field spline_order must be 1..3'
    if any(spec[name] < 1 for name in control_keys):
        return 'Continuous field needs >=1 controls per axis'
    if type(spec['symmetric_y']) is not bool:
        return 'Continuous field symmetric_y must be boolean'
    for name in ('x_decision', 'L_bounds', 't_bounds'):
        values = spec[name]
        if not isinstance(values, (list, tuple)) or any(not _is_finite_real(v) for v in values):
            return f'Continuous field {name} must be a sequence of finite numbers'
    for name, resource in (('L_bounds', TRAIN_L), ('t_bounds', TRAIN_T)):
        bounds = spec[name]
        if len(bounds) != 2 or not resource[0] <= float(bounds[0]) <= float(bounds[1]) <= resource[1]:
            return f'Continuous field {name} must be ordered within {resource} mm'
    ny = (spec['n_ctrl_y'] + 1) // 2 if spec['symmetric_y'] else spec['n_ctrl_y']
    count = spec['n_ctrl_x'] * ny * spec.get('n_ctrl_z', 1)
    if len(spec['x_decision']) != 2 * count:
        return f'Continuous field x_decision must contain {2 * count} values'
    l_lo, l_hi = float(spec['L_bounds'][0]), float(spec['L_bounds'][1])
    t_lo, t_hi = float(spec['t_bounds'][0]), float(spec['t_bounds'][1])
    if any(not (l_lo <= float(v) <= l_hi) for v in spec['x_decision'][:count]):
        return 'Continuous field L control values must lie within L_bounds'
    if any(not (t_lo <= float(v) <= t_hi) for v in spec['x_decision'][count:]):
        return 'Continuous field t control values must lie within t_bounds'
    return None

def validate_uniform_graded_l_mm(continuous_field, l_cell_mm: float, geom_tol_mm: float) -> str | None:
    if not _is_finite_real(l_cell_mm):
        return 'graded_t_study requires finite L_cell_mm'
    halves = _extract_continuous_halves(continuous_field)
    if halves is None:
        return 'graded_t_study requires valid continuous_field control layout'
    l_bounds = continuous_field.get('L_bounds')
    if (not isinstance(l_bounds, (list, tuple)) or len(l_bounds) != 2
            or not all(_is_finite_real(v) for v in l_bounds)):
        return 'graded_t_study requires finite two-element L_bounds'
    l_lo, l_hi = float(l_bounds[0]), float(l_bounds[1])
    l_ref = float(l_cell_mm)
    l_ctrl, _ = halves
    if (abs(l_lo - l_ref) > geom_tol_mm or abs(l_hi - l_ref) > geom_tol_mm
            or any(abs(val - l_ref) > geom_tol_mm for val in l_ctrl)):
        return 'graded_t_study requires uniform L controls matching geometry.L_cell_mm'
    return None

def validate_uniform_graded_t_mm(continuous_field, t_wall_mm: float, geom_tol_mm: float) -> str | None:
    if not _is_finite_real(t_wall_mm):
        return 'graded_l_study requires finite t_wall_mm'
    halves = _extract_continuous_halves(continuous_field)
    if halves is None:
        return 'graded_l_study requires valid continuous_field control layout'
    t_bounds = continuous_field.get('t_bounds')
    if (not isinstance(t_bounds, (list, tuple)) or len(t_bounds) != 2
            or not all(_is_finite_real(v) for v in t_bounds)):
        return 'graded_l_study requires finite two-element t_bounds'
    t_lo, t_hi = float(t_bounds[0]), float(t_bounds[1])
    t_ref = float(t_wall_mm)
    _, t_ctrl = halves
    if (abs(t_lo - t_ref) > geom_tol_mm or abs(t_hi - t_ref) > geom_tol_mm
            or any(abs(val - t_ref) > geom_tol_mm for val in t_ctrl)):
        return 'graded_l_study requires uniform t controls matching geometry.t_wall_mm'
    return None

@dataclass(frozen=True)
class Sco2NuConfig:
    mode: str = 'cfd_smooth'
    alpha_D: float | None = field(default=None, metadata=_quantity('C_eff,D', '1', 'Sco2NuConfig.validate'))
    alpha_G: float | None = field(default=None, metadata=_quantity('C_eff,G', '1', 'Sco2NuConfig.validate'))
    parameter_version: str = ''
    source: str = ''
    applicability: str = ''

    def validate(self):
        import math
        if self.mode not in ('cfd_smooth', 'experimental'):
            raise ValueError(f'Unsupported sCO2 Nu mode: {self.mode!r}')
        for name in ('alpha_D', 'alpha_G'):
            value = getattr(self, name)
            if value is None and self.mode == 'cfd_smooth':
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'sCO2 Nu {name} must be finite and positive')
        for name in ('parameter_version', 'source', 'applicability'):
            value = getattr(self, name)
            if not isinstance(value, str) or (self.mode == 'experimental' and not value.strip()):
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
        if not self.flags.per_cell_hx_transfer:
            data['flags'].pop('per_cell_hx_transfer')
        if not self.flags.graded_t_study:
            data['flags'].pop('graded_t_study')
        if not self.flags.graded_l_study:
            data['flags'].pop('graded_l_study')
        if not self.flags.graded_lt_sensitivity_study:
            data['flags'].pop('graded_lt_sensitivity_study')
        return data

    def to_json(self, path: Union[str, Path]) -> None:
        from tm1.file_io.text_file import write_json
        write_json(path, self.to_dict())

    def validate_static_inputs(self, *, _native_preparation: bool = False) -> 'ComputeConfig':
        _validate_static_settings(vars(self), lambda: self.is_3d,
                                  _native_preparation=_native_preparation)
        return self

    def validate(self, *, resolved_inlet_speeds: bool = False, _native_preparation: bool = False) -> 'ComputeConfig':
        try:
            return self._validate_inputs(resolved_inlet_speeds, _native_preparation)
        except (TypeError, ValueError, ArithmeticError):
            if _native_preparation:
                self._validate_inputs(resolved_inlet_speeds, False)
            raise

    def _validate_inputs(self, resolved_inlet_speeds, native_preparation):
        import math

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
                        continue  # Preparation checks calibration after resolving the prescribed flow.
                    try:
                        _native_df.selection(
                            ge.tpms, fl.type, ge.L_cell_mm, ge.t_wall_mm,
                            fl.u_mps, transfer=False, hx_design=True,
                        )
                    except ValueError as exc:
                        raise ValueError(
                            f"experimental calibration unavailable for active side "
                            f"{side}: {exc}") from exc
                return self

            domain = (ge.L_dom_m, ge.H_dom_m, ge.Lz_m) if self.is_3d else (ge.L_dom_m, ge.H_dom_m)
            native_domain = all(type(value) in (int, float) for value in (*domain, ge.delta_levelset))
            geometry_mode = (1 if self.zones.axis == 'continuous' else 2) if self.zones.enabled else 0
            fluids = self.fluid_A.type, self.fluid_B.type
            hx = None
            scope = _native_df.experiment_scope(
                ge.tpms, fluids, geometry_mode, ge.L_cell_mm, ge.t_wall_mm,
                native_domain and ge.delta_levelset == 0., domain if native_domain else ())
            if scope is None:
                hx = load_preparation_df_parameters()['hx']
                cell, wall = hx['geometry_mm']
                tolerance = hx['geometry_absolute_tolerance_mm']
                transfer = (geometry_mode == 1 and ge.tpms == 'Gyroid' and fluids == ('air', 'water')
                            and math.isclose(ge.L_cell_mm, cell, rel_tol=0., abs_tol=tolerance)
                            and math.isclose(ge.t_wall_mm, wall, rel_tol=0., abs_tol=tolerance))
                layout = not geometry_mode or transfer or fluids == ('co2', 'co2')
            else:
                transfer, layout, hx_domain = scope
            if scope is None or not native_domain:
                hx_domain = None
            if not layout:
                raise ValueError(
                    "experimental calibration currently requires uniform L/t; "
                    "continuous Shanghai Gyroid air/water fields may use "
                    "the 7/0.6 calibration as an exploratory extrapolation")
            for side, fl in (('A', self.fluid_A),
                             ('B', self.fluid_B)):
                if fl.type == 'co2':
                    continue  # Fixed CO2 factors are independent of the global D-F selection.
                if fl.mass_flow_kg_s is not None and not resolved_inlet_speeds:
                    continue  # Preparation checks calibration after resolving the prescribed flow.
                try:
                    selection = _native_df.selection(ge.tpms, fl.type, ge.L_cell_mm, ge.t_wall_mm,
                                                     fl.u_mps, transfer=transfer, hx_design=True)
                    if not selection.branch:
                        _native_df.scales(ge.tpms, selection, ge.L_cell_mm, ge.t_wall_mm)
                except ValueError as exc:
                    raise ValueError(
                        f"experimental calibration unavailable for active side "
                        f"{side}: {exc}") from exc
                if not selection.scope:
                    continue
                if hx_domain is None:
                    if hx is None:
                        hx = load_preparation_df_parameters()['hx']
                    hx_domain = not (ge.delta_levelset != 0.) and all(
                        math.isclose(value, target) for value, target in zip(domain, hx['domain_m']))
                if fl.type == 'sco2' or transfer:
                    if not hx_domain:
                        raise ValueError(
                            f"experimental calibration side {side} is HX-effective "
                            "and requires delta=0 with the matching 0.182 x 0.042"
                            " x 0.042 m campaign domain")
                elif ge.delta_levelset != 0.:
                    raise ValueError(
                        f"experimental calibration side {side} is HX-effective "
                        "and requires delta=0")
        return self

    @classmethod
    def from_dict(cls, data: Dict[str, Any], *, prepared_grid: bool = False, _native_preparation: bool = False) -> 'ComputeConfig':
        if not isinstance(data, dict):
            raise ValueError('ComputeConfig must be a JSON object')
        reject_retired_research_options(data)
        if 'domain' not in data:
            values = _decode_canonical_settings(cls, data, prepared_grid=prepared_grid)
            return cls(**values).validate(_native_preparation=_native_preparation)

        unknown = set(data) - {'_meta', 'geometry', 'domain', '_excluded', 'sco2_nu'}
        if unknown:
            raise ValueError(f'mixed or unknown legacy config fields: {sorted(unknown)}')
        geom_raw = data.get('geometry', {}) or {}
        domain_raw = data.get('domain', {}) or {}
        unknown = set(geom_raw) - {'tpms', 'L_cell_mm', 't_wall_mm', 'k_s_W_mK'}
        if unknown:
            raise ValueError(f'legacy geometry has canonical or unknown fields: {sorted(unknown)}')
        unknown = set(domain_raw) - {'L_dom_m', 'H_dom_m', 'Lz_m',
                                     'n_units', 'a_flow_per_unit_m2'}
        if unknown:
            raise ValueError(f'legacy domain has unknown fields: {sorted(unknown)}')
        geom = GeometryConfig(
            tpms=geom_raw.get('tpms', 'Gyroid'),
            L_cell_mm=float(geom_raw.get('L_cell_mm', 7.0)),
            t_wall_mm=float(geom_raw.get('t_wall_mm', 0.6)),
            k_s_W_mK=float(geom_raw.get('k_s_W_mK', 16.0)),
            L_dom_m=float(domain_raw.get('L_dom_m', 0.182)),
            H_dom_m=float(domain_raw.get('H_dom_m', 0.042)),
            Lz_m=(float(domain_raw['Lz_m'])
                  if 'Lz_m' in domain_raw else None),
        )
        return cls(geometry=geom,
                   sco2_nu=Sco2NuConfig(**data.get('sco2_nu', {}))).validate()

def _validate_static_settings(values, is_3d, *, _native_preparation=False, port_windows_fit=None):
    import math

    solver = values['solver']
    zones = values['zones']
    extrap = values['extrap']
    flags = values['flags']
    nu = values['sco2_nu']
    df_mode = values['df_mode']
    ge = values['geometry']
    fluid_a = values['fluid_A']
    fluid_b = values['fluid_B']
    bc_a = values['bc_A']
    bc_b = values['bc_B']

    validate_enthalpy_algorithm(solver.enthalpy_algorithm,
                               solver.enthalpy_temperature_tol_K)

    validate_simple_velocity_relaxation(solver.simple_velocity_relaxation)
    for name in ('ltne_enthalpy_outer', 'ltne_enthalpy_nsweep', 'model_h_max_iterations'):
        value = getattr(solver, name)
        if value is None:
            continue
        minimum = 0 if name == 'ltne_enthalpy_nsweep' else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f'ComputeConfig.solver.{name} must be an integer >= {minimum}')
    for name in ('ltne_enthalpy_omega', 'ltne_enthalpy_tol',
                 'ltne_enthalpy_coupled_energy_tol', 'ltne_enthalpy_equation_energy_tol',
                 'model_h_temperature_tol_K', 'model_h_q_relative_tol'):
        value = getattr(solver, name)
        if value is None:
            continue
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not isfinite(value) or value <= 0.
                or name == 'ltne_enthalpy_omega' and value > 1.):
            raise ValueError(f'ComputeConfig.solver.{name} is invalid')
    require_h = solver.require_enthalpy_update_on_temperature
    if type(require_h) is not bool:
        raise ValueError('ComputeConfig.solver.require_enthalpy_update_on_temperature must be boolean')

    for name, value in (
            ('zones.enabled', zones.enabled),
            ('extrap.allow', extrap.allow),
            ('flags.port_wall_refine', flags.port_wall_refine),
            ('flags.variable_rho_cp', flags.variable_rho_cp),
            ('flags.per_cell_hx_transfer', flags.per_cell_hx_transfer),
            ('flags.graded_t_study', flags.graded_t_study),
            ('flags.graded_l_study', flags.graded_l_study),
            ('flags.graded_lt_sensitivity_study', flags.graded_lt_sensitivity_study)):
        if type(value) is not bool:
            raise ValueError(f'ComputeConfig.{name} must be boolean')
    for name in ('Nx', 'Ny', 'Nz', 'max_iter_simple', 'max_outer_ltne'):
        value = getattr(solver, name)
        if value is None and name in ('max_iter_simple', 'max_outer_ltne'):
            continue
        if type(value) is not int:
            raise ValueError(f'ComputeConfig.solver.{name}={value!r} must be an integer')

    if flags.fixed_port_x_cells is not None:
        validate_fixed_port_grid(flags.fixed_port_x_cells, nx=solver.Nx, is_3d=is_3d(),
                                 port_wall_refine=flags.port_wall_refine)

    zones.validate()
    if zones.enabled and zones.axis in ('x', 'y', 'grid'):
        zone_source = zones.grid if zones.axis == 'grid' else zones.config
        for key, expected in (('tpms_type', ge.tpms),
                              ('k_s', ge.k_s_W_mK)):
            actual = (zone_source.get(key, expected) if isinstance(zone_source, dict)
                      else getattr(zone_source, key, expected))
            if actual != expected:
                raise ValueError(f'ComputeConfig.zones.{key}={actual!r} conflicts '
                                 f'with main geometry value {expected!r}')
    nu.validate()
    if zones.enabled and zones.axis == 'continuous':
        assert zones.config is not None  # Required by zones.validate().
        if ge.delta_levelset != 0.0:
            raise ValueError('Continuous spatial fields require delta_levelset=0')
        if not is_3d() and 'n_ctrl_z' in zones.config:
            raise ValueError('2D continuous fields cannot supply n_ctrl_z')
    if df_mode not in ('cfd_smooth', 'experimental'):
        raise ValueError(
            f"ComputeConfig.df_mode={df_mode!r} — must be "
            "'cfd_smooth' or 'experimental'")

    def _bad(name, v):
        raise ValueError(
            f"ComputeConfig.{name}={v!r} — must be finite and > 0")

    checks = [
        ('geometry.L_dom_m', ge.L_dom_m),
        ('geometry.H_dom_m', ge.H_dom_m),
        ('geometry.L_cell_mm', ge.L_cell_mm),
        ('geometry.t_wall_mm', ge.t_wall_mm),
        ('geometry.k_s_W_mK', ge.k_s_W_mK),
    ]
    if ge.Lz_m is not None:
        checks.append(('geometry.Lz_m', ge.Lz_m))
    for side, fl in (('A', fluid_a), ('B', fluid_b)):
        if fl.mass_flow_kg_s is not None:
            if (type(fl.mass_flow_kg_s) not in (int, float)
                    or not math.isfinite(fl.mass_flow_kg_s) or fl.mass_flow_kg_s <= 0):
                _bad(f'fluid_{side}.mass_flow_kg_s', fl.mass_flow_kg_s)
            if ge.Lz_m is None:
                raise ValueError('Total mass flow requires an explicit positive geometry.Lz_m')
        checks += [
            (f'fluid_{side}.T_in_K', fl.T_in_K),
            (f'fluid_{side}.P_in_Pa', fl.P_in_Pa),
        ]
    for name, v in checks:
        try:
            fv = float(v)
        except (TypeError, ValueError):
            _bad(name, v)
        if not math.isfinite(fv) or fv <= 0.0:
            _bad(name, v)
    for name, n in (('solver.Nx', solver.Nx),
                    ('solver.Ny', solver.Ny),
                    ('solver.Nz', solver.Nz)):
        if n < 1:
            raise ValueError(
                f"ComputeConfig.{name}={n} — must be >= 1")

    if is_3d() and ge.Lz_m is None:
        raise ValueError(
            f"ComputeConfig.geometry.Lz_m is None but solver.Nz="
            f"{solver.Nz} >= 2 selects the 3D path, which requires an "
            "explicit domain depth (it used to silently fall back to "
            "0.042 m). Set geometry.Lz_m, or set Nz=1 for a 2D run.")

    for side, bc in (('A', bc_a), ('B', bc_b)):
        if not isinstance(bc.uniform_inlet_2d, bool):
            raise ValueError(f'ComputeConfig.bc_{side}.uniform_inlet_2d must be boolean')
        if (bc.in_w <= 0.0) != (bc.out_w <= 0.0):
            raise ValueError(
                f"ComputeConfig.bc_{side}.in_w and out_w must both be "
                "positive, or both be <= 0 for a full-face port")
        if _native_preparation and type(bc.dir) is int and 0 <= bc.dir < (6 if is_3d() else 4):
            fields: tuple = (bc.in_ctr, bc.in_w, bc.out_ctr, bc.out_w) if bc.in_w > 0 else (
                ge.H_dom_m if bc.dir < 2 else ge.L_dom_m,)
            if is_3d():
                for pair in ((bc.in_z_ctr, bc.in_z_w), (bc.out_z_ctr, bc.out_z_w)):
                    if any(v is not None for v in pair):
                        fields += pair
            if (all(type(v) in (int, float, bool) for v in fields)
                    and isfinite(bc.in_w) and isfinite(bc.out_w)):
                continue
        pipe = bc_to_dict(bc, ge.L_dom_m, ge.H_dom_m, side='A', with_z=is_3d())
        if port_windows_fit is not None and type(bc.dir) is int and 0 <= bc.dir < 4 and not is_3d():
            cross = ge.H_dom_m if bc.dir < 2 else ge.L_dom_m
            window = (cross, pipe['in_ctr'], pipe['in_w'], pipe['out_ctr'], pipe['out_w'])
            if all(type(value) is float for value in window) and port_windows_fit(*window):
                continue
        from tm1.data_types.validator import validate_pipe_config
        problems = validate_pipe_config(
            pipe, ge.L_dom_m, ge.H_dom_m,
            Lz_dom=ge.Lz_m, is_3d=is_3d())
        errors = [str(problem) for problem in problems
                  if problem.severity == 'error']
        if errors:
            raise ValueError(
                f"ComputeConfig.bc_{side} is invalid: " + "; ".join(errors))

    _gate_checks: Tuple[Tuple[str, Optional[float]], ...] = (
        ('solver.outer_tol_K', solver.outer_tol_K),
        ('solver.mom_tol', solver.mom_tol),
        ('solver.mass_local_tol', solver.mass_local_tol),
        ('solver.mass_global_tol', solver.mass_global_tol))
    for _gname, _gval in _gate_checks:
        if _gval is None:
            continue
        try:
            fv = float(_gval)
        except (TypeError, ValueError):
            _bad(_gname, _gval)
        if not math.isfinite(fv) or fv <= 0.0:
            _bad(_gname, _gval)
    from tm1.run_control.run_environment import require_f2_mode
    require_f2_mode(solver.convergence_mode)

    if solver.max_iter_simple is not None:
        mi = solver.max_iter_simple
        if mi < 1:
            raise ValueError(
                f"ComputeConfig.solver.max_iter_simple={mi} — must be >= 1")
    if solver.max_outer_ltne is not None:
        mo = solver.max_outer_ltne
        if mo < 2:
            raise ValueError(
                f"ComputeConfig.solver.max_outer_ltne={mo} — must be >= 2. "
                "A single outer pass can never satisfy the coupling "
                "criterion (it needs a previous iterate to compare "
                "against), so the run could only ever report "
                "converged=False.")

    from tm1.model_configs.df_domain import CASE_GEOMETRY_LIMITS, TRAIN_L, TRAIN_T
    if not TRAIN_L[0] <= ge.L_cell_mm <= TRAIN_L[1] or not TRAIN_T[0] <= ge.t_wall_mm <= TRAIN_T[1]:
        raise ValueError(f'V2 geometry must lie inside the CFD grid: {CASE_GEOMETRY_LIMITS}')

    active_studies = [
        name for name, enabled in (
            ('graded_t_study', flags.graded_t_study),
            ('graded_l_study', flags.graded_l_study),
            ('graded_lt_sensitivity_study', flags.graded_lt_sensitivity_study),
        )
        if enabled
    ]
    if len(active_studies) > 1:
        raise ValueError(f'ComputeConfig.flags study modes are mutually exclusive: {active_studies}')
    if flags.per_cell_hx_transfer and not active_studies:
        raise ValueError(
            'ComputeConfig.flags.per_cell_hx_transfer requires flags.graded_t_study=True, '
            'flags.graded_l_study=True, or flags.graded_lt_sensitivity_study=True'
        )
    if active_studies:
        study_flag = active_studies[0]
        if not is_3d():
            raise ValueError(f'ComputeConfig.flags.{study_flag} requires 3D (solver.Nz >= 2)')
        if not (zones.enabled and zones.axis == 'continuous' and isinstance(zones.config, dict)):
            raise ValueError(f'ComputeConfig.flags.{study_flag} requires enabled continuous zones')
        if ge.delta_levelset != 0.0:
            raise ValueError(f'ComputeConfig.flags.{study_flag} requires delta_levelset=0')
        spec = zones.config
        l_lo, l_hi = spec['L_bounds']
        t_lo, t_hi = spec['t_bounds']
        if not (TRAIN_L[0] <= l_lo <= l_hi <= TRAIN_L[1]) or not (TRAIN_T[0] <= t_lo <= t_hi <= TRAIN_T[1]):
            raise ValueError(f'{study_flag} L/t bounds must lie inside the CFD grid: {CASE_GEOMETRY_LIMITS}')
        from tm1.model_configs.model_parameters import load_preparation_df_parameters
        geom_tol = float(load_preparation_df_parameters()['hx']['geometry_absolute_tolerance_mm'])
        if study_flag == 'graded_t_study':
            l_err = validate_uniform_graded_l_mm(spec, ge.L_cell_mm, geom_tol)
            if l_err is not None:
                raise ValueError(f'ComputeConfig.flags.{l_err}')
            mean_t_mm = graded_t_mean_wall_mm(spec)
            if mean_t_mm is None or abs(ge.t_wall_mm - mean_t_mm) > geom_tol:
                raise ValueError('ComputeConfig.flags.graded_t_study requires geometry.t_wall_mm equal to mean(t_ctrl)')
        elif study_flag == 'graded_l_study':
            if ge.tpms != 'Gyroid' or (fluid_a.type, fluid_b.type) != ('air', 'water'):
                raise ValueError('ComputeConfig.flags.graded_l_study requires Gyroid with air (A) and water (B)')
            if df_mode == 'experimental' and not flags.per_cell_hx_transfer:
                raise ValueError(
                    "ComputeConfig.flags.graded_l_study with df_mode='experimental' requires "
                    'flags.per_cell_hx_transfer=True'
                )
            t_err = validate_uniform_graded_t_mm(spec, ge.t_wall_mm, geom_tol)
            if t_err is not None:
                raise ValueError(f'ComputeConfig.flags.{t_err}')
            mean_l_mm = graded_l_mean_cell_mm(spec)
            if mean_l_mm is None or abs(ge.L_cell_mm - mean_l_mm) > geom_tol:
                raise ValueError('ComputeConfig.flags.graded_l_study requires geometry.L_cell_mm equal to mean(L_ctrl)')
        else:
            if not flags.per_cell_hx_transfer:
                raise ValueError(
                    'ComputeConfig.flags.graded_lt_sensitivity_study requires flags.per_cell_hx_transfer=True'
                )
            mean_l_mm = graded_l_mean_cell_mm(spec)
            if mean_l_mm is None or abs(ge.L_cell_mm - mean_l_mm) > geom_tol:
                raise ValueError(
                    'ComputeConfig.flags.graded_lt_sensitivity_study requires geometry.L_cell_mm equal to mean(L_ctrl)'
                )
            mean_t_mm = graded_t_mean_wall_mm(spec)
            if mean_t_mm is None or abs(ge.t_wall_mm - mean_t_mm) > geom_tol:
                raise ValueError(
                    'ComputeConfig.flags.graded_lt_sensitivity_study requires geometry.t_wall_mm equal to mean(t_ctrl)'
                )
    if flags.per_cell_hx_transfer:
        if df_mode != 'experimental':
            raise ValueError("ComputeConfig.flags.per_cell_hx_transfer requires df_mode='experimental'")
        if ge.tpms != 'Gyroid' or (fluid_a.type, fluid_b.type) != ('air', 'water'):
            raise ValueError('ComputeConfig.flags.per_cell_hx_transfer requires Gyroid with air (A) and water (B)')

    fluids = (fluid_a.type, fluid_b.type)
    for side, fl in (('A', fluid_a), ('B', fluid_b)):
        if fl.type == 'air':
            validate_air_inlet_pressure(fl.P_in_Pa, side=side, field=f'fluid_{side}.P_in_Pa')
            continue
        if fl.type != 'sco2':
            continue
        if not SCO2_T_RANGE_K[0] <= fl.T_in_K <= SCO2_T_RANGE_K[1]:
            raise ValueError(f'sCO2 fluid {side} temperature must be {SCO2_T_RANGE_K[0]:g}..{SCO2_T_RANGE_K[1]:g} K')
        if not SCO2_P_RANGE_PA[0] <= fl.P_in_Pa <= SCO2_P_RANGE_PA[1]:
            from tm1.run_control.diagnostics import diagnosed, record_value
            pressure = record_value(fl.P_in_Pa)
            if isinstance(pressure, bool):
                pressure = int(pressure)
            problem = ValueError(f'sCO2 fluid {side} pressure must be {SCO2_P_RANGE_PA[0]/1e6:g}..{SCO2_P_RANGE_PA[1]/1e6:g} MPa')
            raise diagnosed(problem, 'input.invalid', field=f'fluid_{side}.P_in_Pa', side=side,
                            P_abs_Pa=pressure, bounds_Pa=SCO2_P_RANGE_PA)
    for fluid, label in (('sco2', 'sCO2 V2'), ('co2', 'CO2')):
        if fluid not in fluids:
            continue
        if zones.enabled and zones.axis != 'continuous' and fluid in _GEOMETRY_RESTRICTIONS['discrete_zones']:
            raise ValueError(f'{label} does not support discrete zones')
        if ge.delta_levelset != 0. and fluid in _GEOMETRY_RESTRICTIONS['levelset_offset']:
            message = 'CO2 requires symmetric delta_levelset=0 geometry' if fluid == 'co2' else 'sCO2 V2 requires delta_levelset=0'
            raise ValueError(message)

def _validate_inlet_speeds(fluid_a, fluid_b, resolved_inlet_speeds):
    import math

    for side, fluid in (('A', fluid_a), ('B', fluid_b)):
        if fluid.mass_flow_kg_s is not None and not resolved_inlet_speeds:
            continue
        try:
            speed = float(fluid.u_mps)
        except (TypeError, ValueError):
            speed = math.nan
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError(
                f'ComputeConfig.fluid_{side}.u_mps={fluid.u_mps!r} — must be finite and > 0')

def _decode_canonical_settings(cls, data, *, prepared_grid):
    unknown = set(data) - set(cls.__dataclass_fields__)
    if unknown:
        raise ValueError(f'unknown ComputeConfig fields: {sorted(unknown)}')
    fA_d = data.get('fluid_A', {}) or {}
    fB_d = data.get('fluid_B', {}) or {}
    ge_d = data.get('geometry', {}) or {}
    so_d = dict(data.get('solver', {}) or {})
    if prepared_grid:
        so_d.setdefault('enthalpy_algorithm', 'temperature_sou')
        so_d.setdefault('enthalpy_temperature_tol_K', 1e-8)
    reject_retired_research_options(so_d)
    _dropped = [k for k in ('alpha_T', 'tol_simple') if k in so_d]
    for key in _dropped:
        del so_d[key]
    if _dropped:
        warnings.warn(
            f"solver config keys {_dropped} are retired and were ignored; "
            "F2 uses mom_tol, mass_local_tol and mass_global_tol. "
            "Full-compute and multi-condition solve budgets use 'solver'.",
            stacklevel=3)
    bcA_d = data.get('bc_A', {}) or {}
    bcB_d = data.get('bc_B', {}) or {}
    zn_d = data.get('zones', {}) or {}
    fl_d = dict(data.get('flags', {}) or {})
    reject_retired_research_options(fl_d)
    if isinstance(fl_d.get('fixed_port_x_cells'), list):
        fl_d['fixed_port_x_cells'] = tuple(fl_d['fixed_port_x_cells'])
    if 'wall_refine_3d' in fl_d:
        retired = fl_d.pop('wall_refine_3d')
        if type(retired) is not bool:
            raise ValueError('flags.wall_refine_3d must be boolean')
        if retired and not prepared_grid:
            raise ValueError('wall_refine_3d is retired. Select port_wall_refine '
                             'with total grid counts, or use the archived source version.')
    ex_d = data.get('extrap', {}) or {}
    return dict(
        fluid_A=FluidConfig(**fA_d) if fA_d else FluidConfig(),
        fluid_B=FluidConfig(**fB_d) if fB_d else FluidConfig(),
        geometry=GeometryConfig(**ge_d) if ge_d else GeometryConfig(),
        solver=SolverConfig(**so_d) if so_d else SolverConfig(),
        bc_A=PartialBCConfig(**bcA_d) if bcA_d else PartialBCConfig(),
        bc_B=PartialBCConfig(**bcB_d) if bcB_d else PartialBCConfig(),
        zones=ZoneInputConfig(**zn_d) if zn_d else ZoneInputConfig(),
        flags=FeatureFlags(**fl_d) if fl_d else FeatureFlags(),
        extrap=ExtrapPolicy(**ex_d) if ex_d else ExtrapPolicy(),
        envelope_mode=data.get('envelope_mode', 'raise'),
        df_mode=data.get('df_mode', 'cfd_smooth'),
        sco2_nu=Sco2NuConfig(**data.get('sco2_nu', {})),
    )

def _checked_saved_2d_settings(data, *, port_windows_fit=None):
    reject_retired_research_options(data)
    values = _decode_canonical_settings(ComputeConfig, data, prepared_grid=True)
    _validate_static_settings(values, lambda: int(values['solver'].Nz) >= 2, port_windows_fit=port_windows_fit)
    _validate_inlet_speeds(values['fluid_A'], values['fluid_B'], resolved_inlet_speeds=False)
    return values

__all__ = [
    'FluidType', 'DFMode', 'TPMSType', 'ZoneAxis',
    'FluidConfig', 'GeometryConfig', 'SolverConfig',
    'PartialBCConfig', 'ZoneInputConfig',
    'ExtrapPolicy', 'FeatureFlags',
    'ComputeConfig', 'Sco2NuConfig',
]
