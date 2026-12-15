"""Parametric 3D design space (parametric_v1), PR 525 rule C hookup, and analytic pre-screen."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import json
import math
import os
from typing import Any

import numpy as np

from tm1.cpp_interface import _native_df, _native_grid, _native_properties
from tm1.data_types.compute_config import ComputeConfig, PartialBCConfig, validate_fixed_port_grid
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.model_configs.model_parameters import load_model_parameters, load_preparation_df_parameters
from tm1.physical_models import co2_correlations, fluid_props, tpms_geometry
from tm1.physical_models.grid import build_fixed_port_grid, build_port_wall_grid
from tm1.postprocess.verification_policy import (
    PARAMETRIC_MAX_LOW_RE_HEAT_SHARE,
    collect_per_side_drag_sources,
    validate_parametric_research_policy,
)
from tm1.preprocess.api import prepare_inlet_mass_capacities

from .multi_condition import ConditionInput, validate_inlet_temperatures
from .parametric_objectives import (
    DEFAULT_SOLID_DENSITY_KG_M3,
    DEFAULT_SOLID_MATERIAL_LABEL,
    core_solid_mass_kg,
    envelope_volume_m3,
    uses_plain_co2_geometry,
    validate_objective_degrees_of_freedom,
)
from .parametric_rounding import (
    ROUND_L_CELL_MM_STEP,
    ROUND_OUTER_DIM_M_STEP,
    ROUND_T_WALL_MM_STEP,
    _decimal_frac_in_bounds,
    _decimal_int_w_bounds,
    round_parametric_geometry,
)

PARAMETRIC_SPACE_FORMAT = 'parametric_v1'
LAYER1_PRESCREEN_VERSION = 'layer1_v1'
PRESCREEN_REJECTION_STAGES: tuple[str, ...] = (
    'bounds_cell_grid_mass_vol',
    'speed',
    'l1c_inlet_re',
    'l1a_air_df',
    'l1b_rounded',
)
_STAGE_TO_CODE = {stage: idx + 1 for idx, stage in enumerate(PRESCREEN_REJECTION_STAGES)}
ALL_PARAMETRIC_VARIABLES: tuple[str, ...] = (
    'L_dom_m',
    'H_dom_m',
    'Lz_m',
    'L_cell_mm',
    't_wall_mm',
    'w_frac',
    'in_ctr_frac',
    'out_ctr_frac',
)
PORT_VARIABLES = frozenset({'w_frac', 'in_ctr_frac', 'out_ctr_frac'})
DEFAULT_MIN_CELLS_PER_AXIS = 4
DEFAULT_MIN_PORT_WIDTH_M = 0.005

_SHANGHAI_PORT_RATIOS = {
    'in_ctr_frac': 154.0 / 182.0,
    'in_w_frac': 42.0 / 182.0,
    'out_ctr_frac': 28.0 / 182.0,
    'out_w_frac': 42.0 / 182.0,
}


def resolve_preparation_extrap_allow(base_config: ComputeConfig) -> bool:
    """Return effective native preparation extrapolation allowance matching three_d/preparation.py:173."""
    return bool(base_config.extrap.allow) or (
        os.environ.get('TPMSHX_ALLOW_EXTRAP', '').lower() in ('1', 'true', 'yes')
    )


def _inlet_re_bounds_by_fluid() -> dict[str, tuple[float, float]]:
    """Return single-source inlet Nu Reynolds bounds matching native preparation_case.cpp."""
    nu_cfg = load_model_parameters()['nu']
    return {
        'air': (float(nu_cfg['air_re_range'][0]), float(nu_cfg['air_re_range'][1])),
        'water': (float(nu_cfg['water_re_range'][0]), float(nu_cfg['water_re_range'][1])),
        'sco2': (float(nu_cfg['sco2_re_range'][0]), float(nu_cfg['sco2_re_range'][1])),
        'co2': (float(co2_correlations.RE_RANGE[0]), float(co2_correlations.RE_RANGE[1])),
    }


def _decimal_step_bounds(lo: float, hi: float, step: Decimal) -> tuple[int, int]:
    """Return exact integer grid step bounds [k_min, k_max] inside [lo, hi]."""
    lo_d = Decimal(str(float(lo)))
    hi_d = Decimal(str(float(hi)))
    k_min = int((lo_d / step).to_integral_value(rounding=ROUND_CEILING))
    while Decimal(k_min) * step < lo_d:
        k_min += 1
    while Decimal(k_min - 1) * step >= lo_d:
        k_min -= 1
    k_max = int((hi_d / step).to_integral_value(rounding=ROUND_FLOOR))
    while Decimal(k_max) * step > hi_d:
        k_max -= 1
    while Decimal(k_max + 1) * step <= hi_d:
        k_max += 1
    return k_min, k_max


def _empty_rejection_counts() -> dict[str, int]:
    return {stage: 0 for stage in PRESCREEN_REJECTION_STAGES}


def _finite_real(value: Any, name: str) -> float:
    reject_boolean(value)
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite real number, got {value!r}')
    return float(value)


def _positive_finite(value: Any, name: str) -> float:
    val = _finite_real(value, name)
    if val <= 0.0:
        raise ValueError(f'{name} must be positive, got {val}')
    return val


def _unit_fraction(value: Any, name: str, *, allow_zero: bool = False) -> float:
    val = _finite_real(value, name)
    if (val < 0.0) or (not allow_zero and val <= 0.0) or val > 1.0:
        raise ValueError(f'{name} must be in {"[0, 1]" if allow_zero else "(0, 1]"}, got {val}')
    return val


def normalize_parametric_port_template(
    port_template: str | Mapping[str, Any] = 'full_open',
) -> dict[str, Any]:
    """Validate and normalize a full_open, shanghai_staggered, or partial_template specification."""
    if isinstance(port_template, str):
        kind = port_template.strip().lower()
        if kind not in ('full_open', 'shanghai_staggered'):
            raise ValueError(f'unsupported port_template: {port_template!r}')
        return {'kind': kind}
    if not isinstance(port_template, Mapping):
        raise ValueError('port_template must be a template name or mapping')
    kind = str(port_template.get('kind', 'partial_template')).strip().lower()
    if kind in ('full_open', 'shanghai_staggered'):
        extra = set(port_template) - {'kind'}
        if extra:
            raise ValueError(f'{kind} port_template does not accept extra keys: {sorted(extra)}')
        return {'kind': kind}
    if kind != 'partial_template':
        raise ValueError(f'unsupported port_template kind: {kind!r}')
    normalized: dict[str, Any] = {'kind': 'partial_template'}
    for side in ('side_A', 'side_B'):
        raw = port_template.get(side)
        if raw is None:
            continue
        if not isinstance(raw, Mapping):
            raise ValueError(f'port_template.{side} must be a mapping')
        spec: dict[str, Any] = {}
        if 'dir' in raw and raw['dir'] is not None:
            direction = raw['dir']
            if type(direction) is not int or not 0 <= direction <= 5:
                raise ValueError(f'port_template.{side}.dir must be an integer in 0..5')
            spec['dir'] = direction
        for end in ('in', 'out'):
            ctr_key, w_key = f'{end}_ctr_frac', f'{end}_w_frac'
            if ctr_key in raw:
                spec[ctr_key] = _unit_fraction(raw[ctr_key], f'port_template.{side}.{ctr_key}', allow_zero=True)
            if w_key in raw:
                spec[w_key] = _unit_fraction(raw[w_key], f'port_template.{side}.{w_key}')
            if ctr_key in spec and w_key in spec:
                lo = spec[ctr_key] - 0.5 * spec[w_key]
                hi = spec[ctr_key] + 0.5 * spec[w_key]
                if lo < -1e-12 or hi > 1.0 + 1e-12:
                    raise ValueError(
                        f'port_template.{side} {end} window [{lo}, {hi}] exceeds [0, 1]'
                    )
            z_ctr_key, z_w_key = f'{end}_z_ctr_frac', f'{end}_z_w_frac'
            if (z_ctr_key in raw) != (z_w_key in raw):
                raise ValueError(f'port_template.{side} must provide {z_ctr_key} and {z_w_key} together')
            if z_ctr_key in raw:
                z_ctr = _unit_fraction(raw[z_ctr_key], f'port_template.{side}.{z_ctr_key}', allow_zero=True)
                z_w = _unit_fraction(raw[z_w_key], f'port_template.{side}.{z_w_key}')
                if z_ctr - 0.5 * z_w < -1e-12 or z_ctr + 0.5 * z_w > 1.0 + 1e-12:
                    raise ValueError(f'port_template.{side} {end} z-window exceeds [0, 1]')
                spec[z_ctr_key] = z_ctr
                spec[z_w_key] = z_w
        normalized[side] = spec
    return normalized


def _cross_axis_indices(direction: int) -> tuple[int, int]:
    """Return (cross1_axis, cross2_axis) matching native 3D preparation."""
    axis = direction // 2
    if axis == 0:
        return 1, 2
    if axis == 1:
        return 0, 2
    return 0, 1


def _cross_spans(direction: int, L_dom: float, H_dom: float, Lz: float) -> tuple[float, float]:
    lengths = (L_dom, H_dom, Lz)
    c1, c2 = _cross_axis_indices(direction)
    return lengths[c1], lengths[c2]


def _resolve_port_fractions(
    arrangement: str,
    template: Mapping[str, Any],
    *,
    port_overrides: Mapping[str, float] | None = None,
) -> tuple[
    tuple[str, int, float, float, float, float, float, float, float, float],
    tuple[str, int, float, float, float, float, float, float, float, float],
]:
    """Return canonical dimensionless per-side port ratios directly from template and active variables."""
    if arrangement not in ('cross', 'counter'):
        raise ValueError(f'unsupported arrangement: {arrangement!r}')
    kind = template['kind']
    if kind == 'shanghai_staggered' and arrangement != 'cross':
        raise ValueError('shanghai_staggered port_template requires cross arrangement')

    default_dir_a = 0
    default_dir_b = 3 if arrangement == 'cross' else 1
    full_a = ('A', default_dir_a, 0.5, 1.0, 0.5, 1.0, 0.5, 1.0, 0.5, 1.0)
    full_b = ('B', default_dir_b, 0.5, 1.0, 0.5, 1.0, 0.5, 1.0, 0.5, 1.0)

    if kind == 'shanghai_staggered':
        r = _SHANGHAI_PORT_RATIOS
        staggered_b = (
            'B', 3,
            float(r['in_ctr_frac']), float(r['in_w_frac']),
            float(r['out_ctr_frac']), float(r['out_w_frac']),
            0.5, 1.0, 0.5, 1.0,
        )
        return full_a, staggered_b

    if kind == 'partial_template':
        overrides = port_overrides or {}
        out: list[tuple[str, int, float, float, float, float, float, float, float, float]] = []
        for side_label, side_key, default_entry in (('A', 'side_A', full_a), ('B', 'side_B', full_b)):
            spec = dict(template.get(side_key) or {})
            if side_key == 'side_B':
                if 'w_frac' in overrides:
                    spec['in_w_frac'] = overrides['w_frac']
                    spec['out_w_frac'] = overrides['w_frac']
                if 'in_ctr_frac' in overrides:
                    spec['in_ctr_frac'] = overrides['in_ctr_frac']
                if 'out_ctr_frac' in overrides:
                    spec['out_ctr_frac'] = overrides['out_ctr_frac']
            if not spec:
                out.append(default_entry)
                continue
            out.append((
                side_label,
                int(spec.get('dir', default_entry[1])),
                float(spec.get('in_ctr_frac', 0.5)),
                float(spec.get('in_w_frac', 1.0)),
                float(spec.get('out_ctr_frac', 0.5)),
                float(spec.get('out_w_frac', 1.0)),
                float(spec.get('in_z_ctr_frac', 0.5)),
                float(spec.get('in_z_w_frac', 1.0)),
                float(spec.get('out_z_ctr_frac', 0.5)),
                float(spec.get('out_z_w_frac', 1.0)),
            ))
        return out[0], out[1]
    return full_a, full_b


def _build_port_bcs(
    arrangement: str,
    L_dom: float,
    H_dom: float,
    Lz: float,
    template: Mapping[str, Any],
    *,
    port_overrides: Mapping[str, float] | None = None,
) -> tuple[PartialBCConfig, PartialBCConfig]:
    """Map arrangement, template, and active B-side port variables onto PartialBCConfig objects."""
    frac_a, frac_b = _resolve_port_fractions(arrangement, template, port_overrides=port_overrides)
    out: list[PartialBCConfig] = []
    for _, direction, in_ctr, in_w, out_ctr, out_w, in_z_ctr, in_z_w, out_z_ctr, out_z_w in (frac_a, frac_b):
        c1, c2 = _cross_spans(direction, L_dom, H_dom, Lz)
        out.append(PartialBCConfig(
            dir=direction,
            in_ctr=in_ctr * c1, in_w=in_w * c1,
            out_ctr=out_ctr * c1, out_w=out_w * c1,
            in_z_ctr=in_z_ctr * c2, in_z_w=in_z_w * c2,
            out_z_ctr=out_z_ctr * c2, out_z_w=out_z_w * c2,
        ))
    return out[0], out[1]


def _port_dict(bc: PartialBCConfig) -> dict[str, Any]:
    row: dict[str, Any] = {
        'dir': bc.dir,
        'in_ctr': bc.in_ctr,
        'in_w': bc.in_w,
        'out_ctr': bc.out_ctr,
        'out_w': bc.out_w,
    }
    for key in ('in_z_ctr', 'in_z_w', 'out_z_ctr', 'out_z_w'):
        val = getattr(bc, key)
        if val is not None:
            row[key] = val
    return row


def resolve_parametric_drag_basis(
    topology: str,
    df_mode: str,
    conditions: Sequence[ConditionInput],
    L_cell_range_mm: tuple[float, float],
    t_wall_range_mm: tuple[float, float],
    *,
    delta_levelset: float = 0.0,
) -> dict[str, Any]:
    """Query native PR 525 selection across the cell box and enforce one drag basis per side.

    Never copies R, specimen table values, or transfer text in Python.
    """
    if df_mode not in ('cfd_smooth', 'experimental'):
        raise ValueError(f'unsupported df_mode: {df_mode!r}')
    df_params = load_preparation_df_parameters()
    if df_mode == 'cfd_smooth':
        sides: dict[str, dict[str, Any]] = {}
        for side in ('A', 'B'):
            fluid = str(getattr(conditions[0][1], 'fluid_' + side).type)
            if fluid == 'co2':
                scale_k, scale_f = _native_df.co2_factors()
                sides[side] = {
                    'mode': 'cfd_smooth',
                    'fluid': fluid,
                    'campaign': co2_correlations.APPLICATION_VERSION,
                    'scope': 'CO2-user-fixed',
                    'scale_K': float(scale_k),
                    'scale_F': float(scale_f),
                    'geometry_transfer_possible': False,
                }
            else:
                sides[side] = {
                    'mode': 'cfd_smooth',
                    'fluid': fluid,
                    'campaign': str(df_params['cfd_campaign']),
                    'scope': str(df_params['cfd_scope']),
                    'geometry_transfer_possible': False,
                }
        return {
            'df_mode': 'cfd_smooth',
            'topology': topology,
            'consistent': True,
            'sides': sides,
        }

    if float(delta_levelset) != 0.0:
        raise ValueError(
            'parametric_v1 experimental mode supports symmetric channels (delta_levelset == 0.0) only'
        )

    l_lo, l_hi = float(L_cell_range_mm[0]), float(L_cell_range_mm[1])
    t_lo, t_hi = float(t_wall_range_mm[0]), float(t_wall_range_mm[1])
    hx_l, hx_t = (float(v) for v in df_params['hx']['geometry_mm'])

    probe_points: list[tuple[float, float]] = [
        (l_lo, t_lo),
        (l_lo, t_hi),
        (l_hi, t_lo),
        (l_hi, t_hi),
        (0.5 * (l_lo + l_hi), 0.5 * (t_lo + t_hi)),
    ]
    if l_lo <= hx_l <= l_hi and t_lo <= hx_t <= t_hi:
        probe_points.append((hx_l, hx_t))
    spec_l_nodes = [float(v) for v in df_params['air_specimen']['L_nodes_mm']]
    spec_t_nodes = [float(v) for v in df_params['air_specimen']['t_nodes_mm']]
    for sl in spec_l_nodes:
        for st in spec_t_nodes:
            if l_lo <= sl <= l_hi and t_lo <= st <= t_hi:
                probe_points.append((sl, st))
    probe_points = list(dict.fromkeys(probe_points))

    fluid_pairs = list(dict.fromkeys(
        (cfg.fluid_A.type, cfg.fluid_B.type) for _, cfg, _, _ in conditions
    ))
    side_keys: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {'A': {}, 'B': {}}
    transfer_possible = {'A': False, 'B': False}
    unsupported_errors: list[str] = []

    for l_mm, t_mm in probe_points:
        for fluid_a, fluid_b in fluid_pairs:
            for side, fluid in (('A', fluid_a), ('B', fluid_b)):
                sel = _native_df.quick_side_selection(topology, fluid, l_mm, t_mm)
                if not sel['supported']:
                    unsupported_errors.append(
                        f'parametric_v1 experimental drag rule unsupported at {topology}({l_mm:g}/{t_mm:g}) '
                        f'side {side} ({fluid}): {sel["reason"]}'
                    )
                    continue
                key = ('experimental', str(sel['campaign']), str(sel['scope']))
                side_keys[side].setdefault(key, {
                    'mode': 'experimental',
                    'fluid': fluid,
                    'campaign': str(sel['campaign']),
                    'scope': str(sel['scope']),
                })
                if sel['geometry_transfer']:
                    transfer_possible[side] = True

    mixed: list[str] = []
    for side in ('A', 'B'):
        if len(side_keys[side]) > 1:
            labels = ', '.join(f'{camp}/{scope}' for _, camp, scope in side_keys[side])
            mixed.append(f'side {side} mixes drag rules [{labels}]')
    if mixed:
        raise ValueError(
            'parametric_v1 rejects parameter boxes that cross different real drag rules: '
            + '; '.join(mixed)
        )
    if unsupported_errors:
        raise ValueError(unsupported_errors[0])

    sides_out: dict[str, dict[str, Any]] = {}
    for side in ('A', 'B'):
        entry = dict(next(iter(side_keys[side].values())))
        entry['geometry_transfer_possible'] = transfer_possible[side]
        sides_out[side] = entry
    return {
        'df_mode': 'experimental',
        'topology': topology,
        'consistent': True,
        'sides': sides_out,
    }


def check_study_drag_basis_consistency(condition_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Verify single per-side drag basis across observed study rows using shared policy."""
    merged, records, consistent, signatures = collect_per_side_drag_sources(condition_rows)
    return {
        'consistent': consistent,
        'drag_sources': merged,
        'records': records,
        'signatures': signatures,
    }


@dataclass(frozen=True)
class ParametricSpace:
    """Validated parametric_v1 3D design space and deterministic analytic pre-screen."""

    base_config: ComputeConfig
    conditions: tuple[ConditionInput, ...]
    variables: tuple[str, ...]
    bounds: tuple[tuple[float, float], ...]
    port_template: dict[str, Any]
    arrangement: str
    objective_mode: str
    allow_df_speed_admission: bool
    allow_low_re_corners: bool
    max_low_re_heat_share: float
    allow_calibration_transfer: bool
    allow_nu_re_extrapolation: bool
    solid_density_kg_m3: float
    material_label: str
    M_max_kg: float | None
    V_max_m3: float | None
    min_cells_per_axis: int
    min_port_width_m: float
    drag_basis: dict[str, Any]
    screen_rounded: bool = True
    screen_air_1d_df: bool = True
    screen_inlet_re: bool = True
    preparation_extrap_allow: bool | None = None

    @property
    def effective_preparation_extrap_allow(self) -> bool:
        if self.preparation_extrap_allow is not None:
            return bool(self.preparation_extrap_allow)
        return resolve_preparation_extrap_allow(self.base_config)

    def layer1_prescreen_policy(self) -> dict[str, Any]:
        """Return frozen Layer 1 pre-screen metadata for study persistence and audit."""
        return {
            'version': LAYER1_PRESCREEN_VERSION,
            'screen_rounded': bool(self.screen_rounded),
            'screen_air_1d_df': bool(self.screen_air_1d_df),
            'air_1d_df_scope': 'all_air_sides',
            'screen_inlet_re': bool(self.screen_inlet_re),
            'effective_preparation_extrap_allow': bool(self.effective_preparation_extrap_allow),
        }

    @property
    def dim(self) -> int:
        return len(self.variables)

    @property
    def lower(self) -> np.ndarray:
        return np.asarray([pair[0] for pair in self.bounds], dtype=np.float64)

    @property
    def upper(self) -> np.ndarray:
        return np.asarray([pair[1] for pair in self.bounds], dtype=np.float64)

    @property
    def coarse_grid(self) -> tuple[int, int, int]:
        solver = self.base_config.solver
        return (int(solver.Nx), int(solver.Ny), int(solver.Nz))

    @property
    def port_wall_refine(self) -> bool:
        return bool(self.base_config.flags.port_wall_refine)

    def base_parameters(self) -> dict[str, float]:
        """Return full scalar parameter dict at the frozen base geometry and template."""
        geom = self.base_config.geometry
        params: dict[str, float] = {
            'L_dom_m': float(geom.L_dom_m),
            'H_dom_m': float(geom.H_dom_m),
            'Lz_m': float(geom.Lz_m),
            'L_cell_mm': float(geom.L_cell_mm),
            't_wall_mm': float(geom.t_wall_mm),
        }
        if self.port_template['kind'] == 'partial_template':
            side_b = self.port_template.get('side_B') or {}
            if 'in_w_frac' in side_b:
                params['w_frac'] = float(side_b['in_w_frac'])
            elif 'out_w_frac' in side_b:
                params['w_frac'] = float(side_b['out_w_frac'])
            else:
                params['w_frac'] = 1.0
            params['in_ctr_frac'] = float(side_b.get('in_ctr_frac', 0.5))
            params['out_ctr_frac'] = float(side_b.get('out_ctr_frac', 0.5))
        return params

    def decode_decision(self, x: Sequence[float] | np.ndarray) -> dict[str, float]:
        """Map a decision vector onto the complete parameter dictionary."""
        if isinstance(x, (str, bytes)):
            raise ValueError('decision vector must be a numeric sequence')
        arr = np.asarray(reject_boolean(x), dtype=np.float64)
        if arr.ndim != 1 or arr.size != self.dim:
            raise ValueError(f'decision vector must have length {self.dim}, got shape {arr.shape}')
        if not np.all(np.isfinite(arr)):
            raise ValueError('decision vector must contain finite numbers')
        params = self.base_parameters()
        for name, value in zip(self.variables, arr.tolist()):
            params[name] = float(value)
        return params

    def _port_overrides(self, params: Mapping[str, float]) -> dict[str, float]:
        overrides: dict[str, float] = {}
        for key in ('w_frac', 'in_ctr_frac', 'out_ctr_frac'):
            if key in self.variables and key in params:
                overrides[key] = float(params[key])
        return overrides

    def _build_bcs_for_params(self, params: Mapping[str, float]) -> tuple[PartialBCConfig, PartialBCConfig]:
        return _build_port_bcs(
            self.arrangement,
            params['L_dom_m'],
            params['H_dom_m'],
            params['Lz_m'],
            self.port_template,
            port_overrides=self._port_overrides(params),
        )

    def _coarse_grid_widths(
        self,
        lengths: tuple[float, float, float],
        ports: tuple[dict[str, Any], dict[str, Any]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return physical 3D coarse-grid widths for the configured solver counts."""
        counts = self.coarse_grid
        cells = self.base_config.flags.fixed_port_x_cells
        if cells is not None:
            validate_fixed_port_grid(cells, nx=counts[0], is_3d=True, port_wall_refine=self.port_wall_refine)
            return build_fixed_port_grid(lengths, counts, ports, cells)
        if self.port_wall_refine:
            widths = build_port_wall_grid(lengths, counts, ports)
            return widths[0], widths[1], widths[2]
        return tuple(
            np.full(n, length / n, dtype=np.float64)
            for n, length in zip(counts, lengths)
        )

    def build_condition_configs(
        self,
        x: Sequence[float] | np.ndarray,
    ) -> list[ConditionInput]:
        """Build 3D ComputeConfig tuples for all operating conditions at decision vector x."""
        params = self.decode_decision(x)
        bc_a, bc_b = self._build_bcs_for_params(params)
        built: list[ConditionInput] = []
        for cid, cfg, mdot_a, mdot_b in self.conditions:
            geom = replace(
                cfg.geometry,
                L_dom_m=params['L_dom_m'],
                H_dom_m=params['H_dom_m'],
                Lz_m=params['Lz_m'],
                L_cell_mm=params['L_cell_mm'],
                t_wall_mm=params['t_wall_mm'],
                delta_levelset=0.0,
            )
            built.append((
                cid,
                replace(cfg, geometry=geom, bc_A=bc_a, bc_B=bc_b),
                mdot_a,
                mdot_b,
            ))
        return built

    def _port_fraction_state(
        self, params: Mapping[str, float],
    ) -> tuple[
        tuple[str, int, float, float, float, float, float, float, float, float],
        tuple[str, int, float, float, float, float, float, float, float, float],
    ]:
        return _resolve_port_fractions(
            self.arrangement,
            self.port_template,
            port_overrides=self._port_overrides(params),
        )

    def check_port_mask_degeneration(
        self,
        x_a: Sequence[float] | np.ndarray,
        x_b: Sequence[float] | np.ndarray,
    ) -> dict[str, Any]:
        """Check whether two decision points with different port fractions collapse to one discrete mask."""
        res_a = self._check_raw_analytic_feasibility(x_a)
        res_b = self._check_raw_analytic_feasibility(x_b)
        sig_a = res_a['port_mask_signature']
        sig_b = res_b['port_mask_signature']
        sup_a = res_a['port_mask_support_signature']
        sup_b = res_b['port_mask_support_signature']
        ports_a = self._port_fraction_state(res_a['params']) if res_a['params'] else None
        ports_b = self._port_fraction_state(res_b['params']) if res_b['params'] else None
        ports_differ = ports_a is not None and ports_b is not None and ports_a != ports_b
        same_full_mask = sig_a is not None and sig_b is not None and sig_a == sig_b
        same_support = sup_a is not None and sup_b is not None and sup_a == sup_b
        return {
            'degenerate': bool(ports_differ and same_full_mask),
            'ports_differ': ports_differ,
            'same_full_mask': same_full_mask,
            'same_support': same_support,
            'port_mask_signature_a': sig_a,
            'port_mask_signature_b': sig_b,
            'port_mask_support_a': sup_a,
            'port_mask_support_b': sup_b,
        }

    def _check_raw_analytic_feasibility(
        self,
        x: Sequence[float] | np.ndarray,
        *,
        observed_port_masks: Sequence[tuple[Any, Any]] | None = None,
        capacity_reference: Mapping[str, Any] | None = None,
        sf_cache: dict[tuple[float, float], float] | None = None,
        df_cache: dict[tuple[float, float, float, float, float, float, float], bool] | None = None,
    ) -> dict[str, Any]:
        """Run deterministic raw Layer 1 pre-screen (without L1-b rounding) in canonical stage order.

        Stage order:
        1. bounds/cell/grid/mass/vol (``bounds_cell_grid_mass_vol``)
        2. inlet capacities & experimental speed window (``speed``)
        3. L1-c native preparation inlet-Re & CO2 Pr preflight (``l1c_inlet_re``)
        4. L1-a air 1D compressible Darcy-Forchheimer pressure-collapse check (``l1a_air_df``)
        """
        reasons: list[str] = []
        rejection_stage: str | None = None
        speed_extrap_flags: list[str] = []
        inlet_speeds: dict[str, dict[str, float]] = {}
        inlet_re: dict[str, dict[str, float]] = {}
        air_1d_df: dict[str, dict[str, Any]] = {}
        port_mask_spans: dict[str, dict[str, Any]] = {}
        port_mask_sig: tuple[Any, ...] | None = None
        port_mask_support_sig: tuple[Any, ...] | None = None
        port_fraction_state: tuple[Any, ...] | None = None
        speed_window_used = (
            None if self.base_config.df_mode != 'experimental'
            else ('application_u_mps' if self.allow_df_speed_admission else 'runtime_u_mps')
        )

        try:
            arr = np.asarray(reject_boolean(x), dtype=np.float64)
        except (TypeError, ValueError) as exc:
            return {
                'feasible': False,
                'reasons': [f'invalid_decision_vector: {exc}'],
                'rejection_stage': 'bounds_cell_grid_mass_vol',
                'params': {},
                'envelope_volume_m3': None,
                'core_mass_kg': None,
                'inlet_speeds_mps': inlet_speeds,
                'inlet_re': inlet_re,
                'air_1d_df': air_1d_df,
                'speed_window_used': speed_window_used,
                'speed_extrapolation_flags': speed_extrap_flags,
                'port_mask_spans': port_mask_spans,
                'port_mask_support_signature': port_mask_support_sig,
                'port_mask_signature': port_mask_sig,
                'port_fraction_state': port_fraction_state,
            }

        if arr.ndim != 1 or arr.size != self.dim or not np.all(np.isfinite(arr)):
            return {
                'feasible': False,
                'reasons': [f'decision vector must have {self.dim} finite values'],
                'rejection_stage': 'bounds_cell_grid_mass_vol',
                'params': {},
                'envelope_volume_m3': None,
                'core_mass_kg': None,
                'inlet_speeds_mps': inlet_speeds,
                'inlet_re': inlet_re,
                'air_1d_df': air_1d_df,
                'speed_window_used': speed_window_used,
                'speed_extrapolation_flags': speed_extrap_flags,
                'port_mask_spans': port_mask_spans,
                'port_mask_support_signature': port_mask_support_sig,
                'port_mask_signature': port_mask_sig,
                'port_fraction_state': port_fraction_state,
            }

        for idx, (name, (lo, hi)) in enumerate(zip(self.variables, self.bounds)):
            val = float(arr[idx])
            if val < lo or val > hi:
                reasons.append(f'out_of_bounds:{name}={val:g} not in [{lo:g}, {hi:g}]')

        params = self.decode_decision(arr)

        # CFD fixed-grid cell domain check from single source of truth.
        df_params = load_preparation_df_parameters()
        l_nodes = df_params['domain']['L_nodes_mm']
        t_nodes = df_params['domain']['t_nodes_mm']
        l_cell, t_wall = params['L_cell_mm'], params['t_wall_mm']
        if not (float(l_nodes[0]) <= l_cell <= float(l_nodes[-1])):
            reasons.append(f'cell_out_of_cfd_domain:L_cell_mm={l_cell:g}')
        if not (float(t_nodes[0]) <= t_wall <= float(t_nodes[-1])):
            reasons.append(f'cell_out_of_cfd_domain:t_wall_mm={t_wall:g}')

        # Minimum cells per axis check.
        cell_m = l_cell * 1e-3
        dims_positive = True
        for axis_name in ('L_dom_m', 'H_dom_m', 'Lz_m'):
            length = params[axis_name]
            if length <= 0.0:
                dims_positive = False
                reasons.append(f'nonpositive_dimension:{axis_name}={length:g}')
            elif cell_m > 0.0 and length / cell_m < self.min_cells_per_axis - 1e-12:
                reasons.append(
                    f'below_min_cells_per_axis:{axis_name}={length:g}m '
                    f'({length / cell_m:.2f} < {self.min_cells_per_axis} cells)'
                )

        # Port window in [0, 1] and physical minimum width check on BOTH transverse axes.
        bc_a: PartialBCConfig | None = None
        bc_b: PartialBCConfig | None = None
        port_face_valid = False
        if dims_positive:
            try:
                bc_a, bc_b = self._build_bcs_for_params(params)
            except ValueError as exc:
                reasons.append(f'invalid_ports:{exc}')
            else:
                port_face_valid = True
                port_fraction_state = self._port_fraction_state(params)
                for side_name, bc in (('A', bc_a), ('B', bc_b)):
                    c1, c2 = _cross_spans(bc.dir, params['L_dom_m'], params['H_dom_m'], params['Lz_m'])
                    for end in ('in', 'out'):
                        ctr = float(getattr(bc, f'{end}_ctr'))
                        width = float(getattr(bc, f'{end}_w'))
                        lo_edge = ctr - 0.5 * width
                        hi_edge = ctr + 0.5 * width
                        if width <= 0.0 or lo_edge < -1e-12 * c1 or hi_edge > c1 * (1.0 + 1e-12):
                            port_face_valid = False
                            reasons.append(
                                f'port_out_of_face:{side_name}_{end}[{lo_edge:g},{hi_edge:g}] vs [0,{c1:g}]'
                            )
                        is_partial = width < c1 * (1.0 - 1e-9)
                        if is_partial and width < self.min_port_width_m - 1e-12:
                            reasons.append(
                                f'port_below_min_width:{side_name}_{end}_w={width:g}m < {self.min_port_width_m:g}m'
                            )
                        z_ctr = getattr(bc, f'{end}_z_ctr')
                        z_w = getattr(bc, f'{end}_z_w')
                        if z_ctr is not None and z_w is not None:
                            z_width = float(z_w)
                            z_lo = float(z_ctr) - 0.5 * z_width
                            z_hi = float(z_ctr) + 0.5 * z_width
                            if z_width <= 0.0 or z_lo < -1e-12 * c2 or z_hi > c2 * (1.0 + 1e-12):
                                port_face_valid = False
                                reasons.append(f'port_z_out_of_face:{side_name}_{end}')
                            is_z_partial = z_width < c2 * (1.0 - 1e-9)
                            if is_z_partial and z_width < self.min_port_width_m - 1e-12:
                                reasons.append(
                                    f'port_z_below_min_width:{side_name}_{end}_z_w={z_width:g}m '
                                    f'< {self.min_port_width_m:g}m'
                                )

        # Discrete port mask span >= 2 cells on BOTH transverse axes of the actual coarse grid.
        if port_face_valid and bc_a is not None and bc_b is not None:
            lengths = (params['L_dom_m'], params['H_dom_m'], params['Lz_m'])
            ports = (_port_dict(bc_a), _port_dict(bc_b))
            try:
                widths = self._coarse_grid_widths(lengths, ports)
            except ValueError as exc:
                reasons.append(f'coarse_grid_invalid:{exc}')
            else:
                support_parts: list[Any] = []
                full_parts: list[Any] = []
                for side_name, pdict in (('A', ports[0]), ('B', ports[1])):
                    c1_axis, c2_axis = _cross_axis_indices(int(pdict['dir']))
                    dcross1 = widths[c1_axis]
                    dcross2 = widths[c2_axis]
                    try:
                        in_mask, out_mask = _native_grid.partial_masks(
                            pdict, dcross1, dcross2, len(dcross2),
                        )
                    except ValueError as exc:
                        reasons.append(f'discrete_port_mask_empty:{side_name}:{exc}')
                        continue
                    in_c1 = tuple(int(i) for i in np.flatnonzero(np.any(in_mask > 0.0, axis=1)))
                    in_c2 = tuple(int(i) for i in np.flatnonzero(np.any(in_mask > 0.0, axis=0)))
                    out_c1 = tuple(int(i) for i in np.flatnonzero(np.any(out_mask > 0.0, axis=1)))
                    out_c2 = tuple(int(i) for i in np.flatnonzero(np.any(out_mask > 0.0, axis=0)))
                    port_mask_spans[side_name] = {
                        'inlet_cells': len(in_c1),
                        'outlet_cells': len(out_c1),
                        'inlet_cross1_cells': len(in_c1),
                        'inlet_cross2_cells': len(in_c2),
                        'outlet_cross1_cells': len(out_c1),
                        'outlet_cross2_cells': len(out_c2),
                    }
                    support_parts.append((side_name, (in_c1, in_c2), (out_c1, out_c2)))
                    full_parts.append((
                        side_name,
                        in_mask.shape,
                        tuple(float(v).hex() for v in in_mask.ravel()),
                        out_mask.shape,
                        tuple(float(v).hex() for v in out_mask.ravel()),
                    ))
                    if len(in_c1) < 2:
                        reasons.append(f'discrete_port_span_lt2:{side_name}_inlet_cross1({len(in_c1)} < 2)')
                    if len(in_c2) < 2:
                        reasons.append(f'discrete_port_span_lt2:{side_name}_inlet_cross2({len(in_c2)} < 2)')
                    if len(out_c1) < 2:
                        reasons.append(f'discrete_port_span_lt2:{side_name}_outlet_cross1({len(out_c1)} < 2)')
                    if len(out_c2) < 2:
                        reasons.append(f'discrete_port_span_lt2:{side_name}_outlet_cross2({len(out_c2)} < 2)')
                if len(support_parts) == 2:
                    port_mask_support_sig = tuple(support_parts)
                    if self.base_config.flags.fixed_port_x_cells is not None:
                        # Different port edges can have the same opening fractions and cell indices.
                        full_parts.append(('dx', tuple(float(v).hex() for v in widths[0])))
                    port_mask_sig = tuple(full_parts)
                    if observed_port_masks is not None and port_fraction_state is not None:
                        for prev_frac, prev_sig in observed_port_masks:
                            if prev_frac != port_fraction_state and prev_sig == port_mask_sig:
                                reasons.append('port_mask_degenerate:distinct_port_fractions_share_identical_mask')
                                break

        # Analytic volume & native box solid mass checks.
        volume: float | None = None
        core_mass: float | None = None
        if params['L_dom_m'] > 0.0 and params['H_dom_m'] > 0.0 and params['Lz_m'] > 0.0:
            volume = envelope_volume_m3(params['L_dom_m'], params['H_dom_m'], params['Lz_m'])
            if self.V_max_m3 is not None and volume > self.V_max_m3:
                reasons.append(f'exceeds_V_max_m3:{volume:g} > {self.V_max_m3:g}')
            if (float(l_nodes[0]) <= l_cell <= float(l_nodes[-1])
                    and float(t_nodes[0]) <= t_wall <= float(t_nodes[-1])):
                uses_co2 = uses_plain_co2_geometry(
                    self.base_config.fluid_A.type, self.base_config.fluid_B.type,
                )
                mass_info = core_solid_mass_kg(
                    self.base_config.geometry.tpms,
                    l_cell,
                    t_wall,
                    params['L_dom_m'],
                    params['H_dom_m'],
                    params['Lz_m'],
                    solid_density_kg_m3=self.solid_density_kg_m3,
                    uses_co2=uses_co2,
                    material_label=self.material_label,
                )
                core_mass = mass_info['core_mass_kg']
                if self.M_max_kg is not None and core_mass > self.M_max_kg:
                    reasons.append(f'exceeds_M_max_kg:{core_mass:g} > {self.M_max_kg:g}')

        if reasons:
            rejection_stage = 'bounds_cell_grid_mass_vol'

        # Stage 2: Per-side inlet speed pre-screen via native prepare_inlet_mass_capacities
        # (or calibrated capacity_reference scaling when called from batch L1-b, with exact fallback near bounds).
        cond_configs: list[ConditionInput] | None = None
        g_info: dict[str, Any] | None = None
        if not reasons:
            hx = df_params['hx']
            u_tol = float(hx['velocity_absolute_tolerance_mps'])
            tpms = self.base_config.geometry.tpms
            df_mode = self.base_config.df_mode
            cond_configs = self.build_condition_configs(arr)
            ref_scale: dict[str, float] | None = None
            if capacity_reference is not None and bc_a is not None and bc_b is not None:
                uses_co2_ref = bool(capacity_reference['uses_co2'])
                g_info = (
                    co2_correlations.geometry(tpms, l_cell, t_wall)
                    if uses_co2_ref
                    else tpms_geometry.compute_geometry(tpms, l_cell, t_wall)
                )
                eps_cur = float(g_info['epsilon'])
                eps_ref = float(capacity_reference['epsilon'])
                area_ref = capacity_reference['inlet_areas']
                ref_scale = {}
                for side_k, bc_k in (('A', bc_a), ('B', bc_b)):
                    c1_k, c2_k = _cross_spans(bc_k.dir, params['L_dom_m'], params['H_dom_m'], params['Lz_m'])
                    z_wk = float(bc_k.in_z_w) if bc_k.in_z_w is not None else c2_k
                    ref_scale[side_k] = (eps_cur / eps_ref) * ((float(bc_k.in_w) * z_wk) / float(area_ref[side_k]))
            re_bounds_cache = (
                _inlet_re_bounds_by_fluid()
                if (ref_scale is not None and self.screen_inlet_re and not self.effective_preparation_extrap_allow)
                else None
            )
            for cid, cfg, mdot_a, mdot_b in cond_configs:
                used_exact = False
                if ref_scale is not None and cid in capacity_reference['capacities']:
                    cap_a = float(capacity_reference['capacities'][cid]['A']) * ref_scale['A']
                    cap_b = float(capacity_reference['capacities'][cid]['B']) * ref_scale['B']
                    u_a = float(mdot_a) / cap_a if cap_a > 0.0 else math.nan
                    u_b = float(mdot_b) / cap_b if cap_b > 0.0 else math.nan
                    near_bound = not (math.isfinite(u_a) and math.isfinite(u_b))
                    if not near_bound and df_mode == 'experimental':
                        assert speed_window_used is not None
                        for side, fluid, u_val in (('A', cfg.fluid_A.type, u_a), ('B', cfg.fluid_B.type, u_b)):
                            if self.drag_basis['sides'][side]['scope'] != 'HX-effective':
                                continue
                            if fluid not in hx[speed_window_used] or tpms not in hx[speed_window_used][fluid]:
                                near_bound = True
                                break
                            lo_w, hi_w = (float(v) for v in hx[speed_window_used][fluid][tpms])
                            if abs(u_val - (lo_w - u_tol)) <= 1e-5 * max(abs(lo_w), 1.0) or abs(u_val - (hi_w + u_tol)) <= 1e-5 * max(abs(hi_w), 1.0):
                                near_bound = True
                                break
                    if not near_bound and re_bounds_cache is not None and g_info is not None:
                        dh_chk = float(g_info['D_h'])
                        inlet_props_ref = capacity_reference.get('inlet_props') or {}
                        for side, fcfg, u_val in (('A', cfg.fluid_A, u_a), ('B', cfg.fluid_B, u_b)):
                            ftype = fcfg.type
                            cached_p = inlet_props_ref.get((cid, side))
                            if cached_p is not None:
                                rho_c, mu_c, _ = cached_p
                            else:
                                fm = fluid_props.get(ftype)
                                try:
                                    rho_c = float(fm.rho(float(fcfg.T_in_K), float(fcfg.P_in_Pa)))
                                    mu_c = float(fm.mu(float(fcfg.T_in_K), float(fcfg.P_in_Pa)))
                                except (ValueError, _native_properties.StateError):
                                    near_bound = True
                                    break
                            re_c = rho_c * u_val * dh_chk / mu_c
                            lo_r, hi_r = re_bounds_cache[ftype]
                            if abs(re_c - lo_r) <= 1e-5 * max(lo_r, 1.0) or abs(re_c - hi_r) <= 1e-5 * max(hi_r, 1.0):
                                near_bound = True
                                break
                    if near_bound:
                        used_exact = True
                else:
                    used_exact = True
                if used_exact:
                    try:
                        caps = prepare_inlet_mass_capacities(cfg)
                    except ValueError as exc:
                        reasons.append(f'{cid}:inlet_capacity_failed:{exc}')
                        continue
                    cap_a, cap_b = float(caps['A']), float(caps['B'])
                    if not (math.isfinite(cap_a) and cap_a > 0.0 and math.isfinite(cap_b) and cap_b > 0.0):
                        reasons.append(f'{cid}:invalid_inlet_mass_capacity')
                        continue
                    u_a = float(mdot_a) / cap_a
                    u_b = float(mdot_b) / cap_b
                inlet_speeds[cid] = {'A': u_a, 'B': u_b}
                if df_mode == 'experimental':
                    assert speed_window_used is not None
                    for side, fluid, u_val in (
                        ('A', cfg.fluid_A.type, u_a),
                        ('B', cfg.fluid_B.type, u_b),
                    ):
                        if self.drag_basis['sides'][side]['scope'] != 'HX-effective':
                            continue
                        if fluid not in hx[speed_window_used] or tpms not in hx[speed_window_used][fluid]:
                            reasons.append(f'{cid}:{side}:unsupported_experimental_speed_window({fluid}/{tpms})')
                            continue
                        lo, hi = (float(v) for v in hx[speed_window_used][fluid][tpms])
                        if u_val < lo - u_tol or u_val > hi + u_tol:
                            reasons.append(
                                f'{cid}:{side}:inlet_u_outside_{speed_window_used}('
                                f'{u_val:.6g} not in [{lo:.6g}, {hi:.6g}])'
                            )
                        elif self.allow_df_speed_admission:
                            rt_lo, rt_hi = (float(v) for v in hx['runtime_u_mps'][fluid][tpms])
                            if u_val < rt_lo - u_tol or u_val > rt_hi + u_tol:
                                speed_extrap_flags.append(f'{cid}:{side}:df_velocity_extrapolated')
            if reasons:
                rejection_stage = 'speed'

        # Compute shared geometry once for Stage 3 (L1-c) and Stage 4 (L1-a).
        if not reasons and g_info is None and (
            (self.screen_inlet_re and not self.effective_preparation_extrap_allow)
            or self.screen_air_1d_df
        ):
            assert cond_configs is not None
            tpms = self.base_config.geometry.tpms
            uses_co2 = uses_plain_co2_geometry(
                self.base_config.fluid_A.type, self.base_config.fluid_B.type,
            )
            g_info = (
                co2_correlations.geometry(tpms, l_cell, t_wall)
                if uses_co2
                else tpms_geometry.compute_geometry(tpms, l_cell, t_wall)
            )

        # Stage 3 (L1-c): Native preparation inlet-Re and CO2 Pr preflight check.
        if not reasons and self.screen_inlet_re and not self.effective_preparation_extrap_allow:
            assert cond_configs is not None and g_info is not None
            dh = float(g_info['D_h'])
            re_ranges = _inlet_re_bounds_by_fluid()
            co2_pr_bounds: tuple[float, float] | None = None
            inlet_props_ref = (capacity_reference.get('inlet_props') or {}) if capacity_reference is not None else {}
            for cid, cfg, _, _ in cond_configs:
                inlet_re[cid] = {}
                for side, fcfg in (('A', cfg.fluid_A), ('B', cfg.fluid_B)):
                    ftype = fcfg.type
                    u_in = float(inlet_speeds[cid][side])
                    cached_p = inlet_props_ref.get((cid, side))
                    if cached_p is not None:
                        rho, mu, pr_cached = cached_p
                        re_val = float(rho * u_in * dh / mu)
                    else:
                        fm = fluid_props.get(ftype)
                        T_in, P_in = float(fcfg.T_in_K), float(fcfg.P_in_Pa)
                        pr_cached = None
                        try:
                            rho = float(fm.rho(T_in, P_in))
                            mu = float(fm.mu(T_in, P_in))
                            re_val = float(_native_properties.reynolds(rho, u_in, dh, mu))
                        except (ValueError, _native_properties.StateError) as exc:
                            reasons.append(f'{cid}:{side}:inlet_re_property_error:{exc}')
                            continue
                    inlet_re[cid][side] = re_val
                    lo_re, hi_re = re_ranges[ftype]
                    if not (lo_re <= re_val <= hi_re):
                        reasons.append(
                            f'{cid}:{side}:inlet_re_outside_window({re_val:.6g} not in [{lo_re:g}, {hi_re:g}])'
                        )
                    if ftype == 'co2':
                        if co2_pr_bounds is None:
                            pr_b = co2_correlations.coefficients()['bounds']['Pr']
                            co2_pr_bounds = (float(pr_b[0]), float(pr_b[1]))
                        if pr_cached is not None:
                            pr_val = pr_cached
                        else:
                            fm = fluid_props.get(ftype)
                            T_in, P_in = float(fcfg.T_in_K), float(fcfg.P_in_Pa)
                            try:
                                cp_val = float(fm.cp(T_in, P_in))
                                k_val = float(fm.k(T_in, P_in))
                                pr_val = float(_native_properties.prandtl(mu, cp_val, k_val))
                            except (ValueError, _native_properties.StateError) as exc:
                                reasons.append(f'{cid}:{side}:co2_inlet_pr_property_error:{exc}')
                                continue
                        if not (co2_pr_bounds[0] <= pr_val <= co2_pr_bounds[1]):
                            reasons.append(
                                f'{cid}:{side}:co2_inlet_pr_outside_window('
                                f'{pr_val:.6g} not in [{co2_pr_bounds[0]:g}, {co2_pr_bounds[1]:g}])'
                            )
            if reasons:
                rejection_stage = 'l1c_inlet_re'

        # Stage 4 (L1-a): Air 1D compressible Darcy-Forchheimer pressure-collapse check (D4-A1).
        if not reasons and self.screen_air_1d_df:
            assert cond_configs is not None and g_info is not None
            eps_side = 0.5 * float(g_info['epsilon'])
            tpms = self.base_config.geometry.tpms
            df_mode = self.base_config.df_mode
            if df_mode != 'experimental':
                sF_air = 1.0
            elif sf_cache is not None:
                sf_k = (l_cell, t_wall)
                sF_air_cached = sf_cache.get(sf_k)
                if sF_air_cached is None:
                    sF_air_cached = float(_native_df.quick_side_selection(tpms, 'air', l_cell, t_wall)['scale_F'])
                    sf_cache[sf_k] = sF_air_cached
                sF_air = sF_air_cached
            else:
                sF_air = float(_native_df.quick_side_selection(tpms, 'air', l_cell, t_wall)['scale_F'])
            lengths = (params['L_dom_m'], params['H_dom_m'], params['Lz_m'])
            air_fm = fluid_props.get('air')
            for cid, cfg, mdot_a, mdot_b in cond_configs:
                T_min = min(float(cfg.fluid_A.T_in_K), float(cfg.fluid_B.T_in_K))
                for side, fcfg, bc, mdot in (
                    ('A', cfg.fluid_A, cfg.bc_A, mdot_a),
                    ('B', cfg.fluid_B, cfg.bc_B, mdot_b),
                ):
                    if fcfg.type != 'air':
                        continue
                    axis = int(bc.dir) // 2
                    L_flow = lengths[axis]
                    c1, c2 = _cross_spans(int(bc.dir), lengths[0], lengths[1], lengths[2])
                    A_face = c1 * c2
                    P_in = float(fcfg.P_in_Pa)
                    df_k = (l_cell, t_wall, L_flow, A_face, float(mdot), T_min, P_in)
                    if df_cache is not None and df_k in df_cache:
                        no_pos = df_cache[df_k]
                        if no_pos:
                            reasons.append(f'{cid}:{side}:air_1d_pressure_collapse_risk(no_positive_outlet)')
                        continue
                    G = float(mdot) / (eps_side * A_face)
                    air_mu_ref = (capacity_reference.get('air_t_min_mu') or {}) if capacity_reference is not None else {}
                    mu = air_mu_ref.get((cid, side))
                    if mu is None:
                        mu = float(air_fm.mu(T_min, P_in))
                    G_eff = sF_air * G
                    L_eff = L_flow / sF_air
                    dp, out_sq, no_pos = _native_df.pressure(
                        tpms, l_cell, t_wall, G_eff, T_min, P_in, mu, L_eff,
                        compressible=True, strict=False,
                    )
                    if df_cache is not None:
                        df_cache[df_k] = bool(no_pos)
                    out_sq_ratio = float(out_sq) / (P_in * P_in)
                    dp_frac = float(dp) / P_in
                    air_1d_df[f'{cid}.{side}'] = {
                        'G_kg_m2_s': G,
                        'L_flow_m': L_flow,
                        'scale_F': sF_air,
                        'P_in_Pa': P_in,
                        'T_min_K': T_min,
                        'outlet_squared_ratio': out_sq_ratio,
                        'dp_1d_over_Pin': dp_frac,
                        'no_positive_outlet': bool(no_pos),
                    }
                    if no_pos:
                        reasons.append(
                            f'{cid}:{side}:air_1d_pressure_collapse_risk('
                            f'no_positive_outlet,out_sq_ratio={out_sq_ratio:.6g},'
                            f'G={G:.6g},L={L_flow:.6g},sF={sF_air:.6g})'
                        )
            if reasons:
                rejection_stage = 'l1a_air_df'

        return {
            'feasible': not reasons,
            'reasons': list(dict.fromkeys(reasons)),
            'rejection_stage': rejection_stage,
            'params': params,
            'envelope_volume_m3': volume,
            'core_mass_kg': core_mass,
            'inlet_speeds_mps': inlet_speeds,
            'inlet_re': inlet_re,
            'air_1d_df': air_1d_df,
            'speed_window_used': speed_window_used,
            'speed_extrapolation_flags': list(dict.fromkeys(speed_extrap_flags)),
            'port_mask_spans': port_mask_spans,
            'port_mask_support_signature': port_mask_support_sig,
            'port_mask_signature': port_mask_sig,
            'port_fraction_state': port_fraction_state,
        }

    def check_analytic_feasibility(
        self,
        x: Sequence[float] | np.ndarray,
        *,
        observed_port_masks: Sequence[tuple[Any, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run deterministic Layer 1 pre-screen on continuous ``x`` and (under D1-A) rounded ``x_round``.

        Runs Stages 1-4 (bounds/cell/grid/mass/vol -> speed -> L1-c inlet Re -> L1-a air DF) on
        continuous ``x`` (with optional port-mask deduplication), then under ``screen_rounded=True``
        rounds via ``round_parametric_geometry`` and runs Stages 1-4 on ``x_round`` without mask
        deduplication.
        """
        raw = self._check_raw_analytic_feasibility(x, observed_port_masks=observed_port_masks)
        if not raw['feasible'] or not self.screen_rounded:
            raw['rounded_check'] = None
            return raw

        rounded_x, rounded_tpl, _rnd_lengths, ok, rnd_reasons = round_parametric_geometry(self, x)
        if not ok or rounded_x is None or rounded_tpl is None:
            return {
                **raw,
                'feasible': False,
                'reasons': list(dict.fromkeys(rnd_reasons)),
                'rejection_stage': 'l1b_rounded',
                'rounded_check': {
                    'ok': False,
                    'rounded_x_decision': None,
                    'reasons': list(rnd_reasons),
                    'raw_rejection_stage': None,
                },
            }
        try:
            norm_tpl = normalize_parametric_port_template(rounded_tpl)
        except ValueError as exc:
            r_reason = f'rounding_port_template_invalid:{exc}'
            return {
                **raw,
                'feasible': False,
                'reasons': [r_reason],
                'rejection_stage': 'l1b_rounded',
                'rounded_check': {
                    'ok': False,
                    'rounded_x_decision': rounded_x,
                    'reasons': [r_reason],
                    'raw_rejection_stage': None,
                },
            }
        space_r = self if norm_tpl == self.port_template else replace(self, port_template=norm_tpl)
        r_verdict = space_r._check_raw_analytic_feasibility(rounded_x, observed_port_masks=None)
        if not r_verdict['feasible']:
            r_reasons = [f'rounded_screen:{r}' for r in r_verdict['reasons']]
            return {
                **raw,
                'feasible': False,
                'reasons': list(dict.fromkeys(r_reasons)),
                'rejection_stage': 'l1b_rounded',
                'rounded_check': {
                    'ok': False,
                    'rounded_x_decision': rounded_x,
                    'reasons': list(r_verdict['reasons']),
                    'raw_rejection_stage': r_verdict['rejection_stage'],
                },
            }
        raw['rounded_check'] = {
            'ok': True,
            'rounded_x_decision': rounded_x,
            'reasons': [],
            'air_1d_df': r_verdict['air_1d_df'],
        }
        return raw

    def build_capacity_reference(self) -> dict[str, Any] | None:
        """Calibrate one native prepare_inlet_mass_capacities reference for exact batch screening."""
        center = 0.5 * (self.lower + self.upper)
        base = self.base_parameters()
        base_vec = np.asarray([base[name] for name in self.variables], dtype=np.float64)
        base_clamped = np.clip(base_vec, self.lower, self.upper)
        for probe in (center, base_clamped):
            params = self.decode_decision(probe)
            try:
                bc_a, bc_b = self._build_bcs_for_params(params)
                cond_configs = self.build_condition_configs(probe)
                caps_by_cid: dict[str, dict[str, float]] = {}
                for cid, cfg, _, _ in cond_configs:
                    caps = prepare_inlet_mass_capacities(cfg)
                    cap_a, cap_b = float(caps['A']), float(caps['B'])
                    if not (math.isfinite(cap_a) and cap_a > 0.0 and math.isfinite(cap_b) and cap_b > 0.0):
                        raise ValueError('nonpositive reference capacity')
                    caps_by_cid[cid] = {'A': cap_a, 'B': cap_b}
            except ValueError:
                continue
            uses_co2 = uses_plain_co2_geometry(
                self.base_config.fluid_A.type, self.base_config.fluid_B.type,
            )
            if uses_co2:
                g_ref = co2_correlations.geometry(
                    self.base_config.geometry.tpms, params['L_cell_mm'], params['t_wall_mm'],
                )
            else:
                g_ref = tpms_geometry.compute_geometry(
                    self.base_config.geometry.tpms, params['L_cell_mm'], params['t_wall_mm'],
                )
            eps_ref = float(g_ref['epsilon'])
            dh_ref = float(g_ref['D_h'])
            area_ref: dict[str, float] = {}
            for side, bc in (('A', bc_a), ('B', bc_b)):
                c1, c2 = _cross_spans(bc.dir, params['L_dom_m'], params['H_dom_m'], params['Lz_m'])
                z_w = float(bc.in_z_w) if bc.in_z_w is not None else c2
                area_ref[side] = float(bc.in_w) * z_w
            if eps_ref > 0.0 and dh_ref > 0.0 and area_ref['A'] > 0.0 and area_ref['B'] > 0.0:
                inlet_props_cache: dict[tuple[str, str], tuple[float, float, float | None]] = {}
                air_t_min_mu_cache: dict[tuple[str, str], float] = {}
                air_fm_ref = fluid_props.get('air')
                for cid, cfg, _, _ in self.conditions:
                    T_min_c = min(float(cfg.fluid_A.T_in_K), float(cfg.fluid_B.T_in_K))
                    for side, fcfg in (('A', cfg.fluid_A), ('B', cfg.fluid_B)):
                        ftype = fcfg.type
                        fm = fluid_props.get(ftype)
                        T_in, P_in = float(fcfg.T_in_K), float(fcfg.P_in_Pa)
                        try:
                            rho_v = float(fm.rho(T_in, P_in))
                            mu_v = float(fm.mu(T_in, P_in))
                            pr_v: float | None = None
                            if ftype == 'co2':
                                pr_v = float(_native_properties.prandtl(mu_v, float(fm.cp(T_in, P_in)), float(fm.k(T_in, P_in))))
                            inlet_props_cache[(cid, side)] = (rho_v, mu_v, pr_v)
                            if ftype == 'air':
                                air_t_min_mu_cache[(cid, side)] = float(air_fm_ref.mu(T_min_c, P_in))
                        except (ValueError, _native_properties.StateError):
                            pass
                return {
                    'capacities': caps_by_cid,
                    'epsilon': eps_ref,
                    'D_h': dh_ref,
                    'inlet_areas': area_ref,
                    'uses_co2': uses_co2,
                    'inlet_props': inlet_props_cache,
                    'air_t_min_mu': air_t_min_mu_cache,
                }
        return None

    def _screen_raw_candidates_with_stages(
        self,
        arr: np.ndarray,
        *,
        capacity_reference: Mapping[str, Any] | None = None,
        observed_port_masks: Sequence[tuple[Any, Any]] | None = None,
        df_pressure_fn: Any = None,
        df_quick_sel_fn: Any = None,
        reynolds_fn: Any = None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Screen batch through raw Stages 1-4 (no L1-b rounding), returning (feasible, stage_codes, n_scalar)."""
        n = arr.shape[0]
        if n == 0:
            return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int8), 0

        if capacity_reference is None:
            capacity_reference = self.build_capacity_reference()

        lower, upper = self.lower, self.upper
        feasible = np.all(np.isfinite(arr), axis=1) & np.all((arr >= lower) & (arr <= upper), axis=1)
        stage_code = np.where(feasible, np.int8(0), np.int8(1))
        needs_exact = np.zeros(n, dtype=bool)
        if not np.any(feasible):
            return feasible, stage_code, 0

        if capacity_reference is None:
            # Reference calibration failed (e.g. invalid properties at probe): resolve all via exact scalar.
            scalar_count = 0
            for i in np.flatnonzero(feasible):
                scalar_count += 1
                v = self._check_raw_analytic_feasibility(arr[i], observed_port_masks=observed_port_masks)
                feasible[i] = bool(v['feasible'])
                if not feasible[i]:
                    stage_code[i] = np.int8(_STAGE_TO_CODE.get(str(v.get('rejection_stage')), 1))
            return feasible, stage_code, scalar_count

        base = self.base_parameters()
        idx_map = {name: i for i, name in enumerate(self.variables)}

        def col(name: str) -> np.ndarray:
            if name in idx_map:
                return arr[:, idx_map[name]]
            return np.full(n, float(base[name]), dtype=np.float64)

        def _reject(mask_fail: np.ndarray, code: int) -> None:
            newly_failed = feasible & mask_fail
            feasible[newly_failed] = False
            stage_code[newly_failed] = np.int8(code)

        l_dom = col('L_dom_m')
        h_dom = col('H_dom_m')
        lz = col('Lz_m')
        l_cell = col('L_cell_mm')
        t_wall = col('t_wall_mm')

        df_params = load_preparation_df_parameters()
        l_nodes = df_params['domain']['L_nodes_mm']
        t_nodes = df_params['domain']['t_nodes_mm']
        _reject(
            ~(
                (l_cell >= float(l_nodes[0])) & (l_cell <= float(l_nodes[-1]))
                & (t_wall >= float(t_nodes[0])) & (t_wall <= float(t_nodes[-1]))
                & (l_dom > 0.0) & (h_dom > 0.0) & (lz > 0.0)
            ),
            1,
        )
        cell_m = l_cell * 1e-3
        min_cells = float(self.min_cells_per_axis)
        for length in (l_dom, h_dom, lz):
            ratio = np.where(cell_m > 0.0, length / cell_m, 0.0)
            _reject(ratio < min_cells - 1e-12, 1)
            needs_exact |= feasible & (np.abs(ratio - min_cells) <= 1e-6 * max(min_cells, 1.0))

        # Check port face bounds, minimum physical widths, and fixed-port segment clearances.
        frac_a, frac_b = _resolve_port_fractions(self.arrangement, self.port_template)
        lengths_tuple = (l_dom, h_dom, lz)
        inlet_areas: dict[str, np.ndarray] = {}
        fixed_cells = self.base_config.flags.fixed_port_x_cells
        has_partial_port = self.port_template['kind'] in ('partial_template', 'shanghai_staggered')
        port_vars_active = bool(set(self.variables) & PORT_VARIABLES)
        if observed_port_masks and port_vars_active and fixed_cells is None:
            needs_exact |= feasible

        partial_sides = 0
        for side_label, entry in (('A', frac_a), ('B', frac_b)):
            direction = int(entry[1])
            c1_idx, c2_idx = _cross_axis_indices(direction)
            c1 = lengths_tuple[c1_idx]
            c2 = lengths_tuple[c2_idx]
            in_ctr_f = col('in_ctr_frac') if (side_label == 'B' and 'in_ctr_frac' in idx_map) else np.full(n, entry[2])
            in_w_f = col('w_frac') if (side_label == 'B' and 'w_frac' in idx_map) else np.full(n, entry[3])
            out_ctr_f = col('out_ctr_frac') if (side_label == 'B' and 'out_ctr_frac' in idx_map) else np.full(n, entry[4])
            out_w_f = col('w_frac') if (side_label == 'B' and 'w_frac' in idx_map) else np.full(n, entry[5])
            in_z_ctr_f = np.full(n, entry[6])
            in_z_w_f = np.full(n, entry[7])
            out_z_ctr_f = np.full(n, entry[8])
            out_z_w_f = np.full(n, entry[9])

            for ctr_f, w_f in ((in_ctr_f, in_w_f), (out_ctr_f, out_w_f)):
                w_m = w_f * c1
                lo_e = (ctr_f - 0.5 * w_f) * c1
                hi_e = (ctr_f + 0.5 * w_f) * c1
                _reject(~((w_m > 0.0) & (lo_e >= -1e-12 * c1) & (hi_e <= c1 * (1.0 + 1e-12))), 1)
                is_partial = w_m < c1 * (1.0 - 1e-9)
                _reject(is_partial & (w_m < self.min_port_width_m - 1e-12), 1)
                needs_exact |= feasible & is_partial & (
                    np.abs(w_m - self.min_port_width_m) <= 1e-6 * self.min_port_width_m
                )

            for z_ctr_f, z_w_f in ((in_z_ctr_f, in_z_w_f), (out_z_ctr_f, out_z_w_f)):
                zw_m = z_w_f * c2
                zlo = (z_ctr_f - 0.5 * z_w_f) * c2
                zhi = (z_ctr_f + 0.5 * z_w_f) * c2
                _reject(~((zw_m > 0.0) & (zlo >= -1e-12 * c2) & (zhi <= c2 * (1.0 + 1e-12))), 1)
                is_z_partial = zw_m < c2 * (1.0 - 1e-9)
                _reject(is_z_partial & (zw_m < self.min_port_width_m - 1e-12), 1)

            inlet_areas[side_label] = (in_w_f * c1) * (in_z_w_f * c2)

            if fixed_cells is not None:
                has_z_partial = np.any((in_z_w_f < 1.0 - 1e-9) | (out_z_w_f < 1.0 - 1e-9))
                has_c1_partial = np.any((in_w_f < 1.0 - 1e-9) | (out_w_f < 1.0 - 1e-9))
                if has_z_partial:
                    needs_exact |= feasible
                elif has_c1_partial:
                    partial_sides += 1
                    if c1_idx != 0 or partial_sides > 1:
                        needs_exact |= feasible
                    else:
                        in_lo = in_ctr_f - 0.5 * in_w_f
                        in_hi = in_ctr_f + 0.5 * in_w_f
                        out_lo = out_ctr_f - 0.5 * out_w_f
                        out_hi = out_ctr_f + 0.5 * out_w_f
                        left_lo = np.minimum(in_lo, out_lo)
                        left_hi = np.where(in_lo <= out_lo, in_hi, out_hi)
                        right_lo = np.where(in_lo <= out_lo, out_lo, in_lo)
                        right_hi = np.where(in_lo <= out_lo, out_hi, in_hi)
                        segs = (left_lo, left_hi - left_lo, right_lo - left_hi, right_hi - right_lo, 1.0 - right_hi)
                        min_seg = np.minimum.reduce(segs)
                        _reject(min_seg <= 0.001 - 1e-6, 1)
                        needs_exact |= feasible & (min_seg <= 0.001 + 1e-4)

        if fixed_cells is not None and partial_sides != 1:
            needs_exact |= feasible

        if fixed_cells is None and (self.port_wall_refine or has_partial_port):
            needs_exact |= feasible

        # Analytic volume check.
        volume = l_dom * h_dom * lz
        if self.V_max_m3 is not None:
            v_lim = float(self.V_max_m3)
            _reject(volume > v_lim * (1.0 + 1e-6), 1)
            needs_exact |= feasible & (np.abs(volume - v_lim) <= 1e-6 * v_lim)

        surv_idx = np.flatnonzero(feasible)
        if surv_idx.size == 0:
            return feasible, stage_code, 0

        # Batch porosity and D_h via native geometry fields (or scalar when frozen).
        eps_ref = float(capacity_reference['epsilon'])
        dh_ref = float(capacity_reference.get('D_h', 0.0))
        uses_co2 = bool(capacity_reference['uses_co2'])
        cell_varies = ('L_cell_mm' in idx_map) or ('t_wall_mm' in idx_map)
        tpms = self.base_config.geometry.tpms
        if not cell_varies:
            eps_surv = np.full(surv_idx.size, eps_ref, dtype=np.float64)
            if dh_ref <= 0.0:
                g_tmp = (
                    co2_correlations.geometry(tpms, float(base['L_cell_mm']), float(base['t_wall_mm']))
                    if uses_co2
                    else tpms_geometry.compute_geometry(tpms, float(base['L_cell_mm']), float(base['t_wall_mm']))
                )
                dh_ref = float(g_tmp['D_h'])
            dh_surv = np.full(surv_idx.size, dh_ref, dtype=np.float64)
        elif uses_co2:
            g_list = [
                co2_correlations.geometry(tpms, float(l_cell[i]), float(t_wall[i]))
                for i in surv_idx
            ]
            eps_surv = np.asarray([float(g['epsilon']) for g in g_list], dtype=np.float64)
            dh_surv = np.asarray([float(g['D_h']) for g in g_list], dtype=np.float64)
        else:
            g_fields = tpms_geometry.compute_geometry_fields(tpms, l_cell[surv_idx], t_wall[surv_idx])
            eps_surv = np.asarray(g_fields['epsilon'], dtype=np.float64)
            dh_surv = np.asarray(g_fields['D_h'], dtype=np.float64)

        if self.M_max_kg is not None:
            m_lim = float(self.M_max_kg)
            mass_surv = self.solid_density_kg_m3 * volume[surv_idx] * (1.0 - eps_surv)
            bad_m = mass_surv > m_lim * (1.0 + 1e-6)
            near_m = (~bad_m) & (np.abs(mass_surv - m_lim) <= 1e-6 * m_lim)
            bad_idx = surv_idx[bad_m]
            feasible[bad_idx] = False
            stage_code[bad_idx] = np.int8(1)
            needs_exact[surv_idx[near_m]] = True

        # Keep index-aligned arrays on surv_idx for Stage 2, Stage 3, Stage 4.
        caps_ref = capacity_reference['capacities']
        area_ref = capacity_reference['inlet_areas']
        eps_ratio = eps_surv / eps_ref

        # Stage 2: Experimental speed window check anchored to native prepare_inlet_mass_capacities.
        u_by_cid_side: dict[tuple[str, str], np.ndarray] = {}
        for cid, cfg, mdot_a, mdot_b in self.conditions:
            for side, mdot in (('A', float(mdot_a)), ('B', float(mdot_b))):
                area_ratio = inlet_areas[side][surv_idx] / float(area_ref[side])
                cap_s = float(caps_ref[cid][side]) * eps_ratio * area_ratio
                u_by_cid_side[(cid, side)] = mdot / cap_s

        if self.base_config.df_mode == 'experimental':
            hx = df_params['hx']
            u_tol = float(hx['velocity_absolute_tolerance_mps'])
            speed_window_used = 'application_u_mps' if self.allow_df_speed_admission else 'runtime_u_mps'
            for cid, cfg, _, _ in self.conditions:
                for side, fluid in (('A', cfg.fluid_A.type), ('B', cfg.fluid_B.type)):
                    if self.drag_basis['sides'][side]['scope'] != 'HX-effective':
                        continue
                    if fluid not in hx[speed_window_used] or tpms not in hx[speed_window_used][fluid]:
                        still_ok = feasible[surv_idx]
                        bad_idx = surv_idx[still_ok]
                        feasible[bad_idx] = False
                        stage_code[bad_idx] = np.int8(2)
                        break
                    lo, hi = (float(v) for v in hx[speed_window_used][fluid][tpms])
                    u_s = u_by_cid_side[(cid, side)]
                    margin = 1e-6 * max(abs(lo), abs(hi), 1.0)
                    bad_u = feasible[surv_idx] & ((u_s < lo - u_tol - margin) | (u_s > hi + u_tol + margin))
                    near_u = feasible[surv_idx] & (~bad_u) & (
                        (u_s <= lo - u_tol + margin) | (u_s >= hi + u_tol - margin)
                    )
                    bad_idx = surv_idx[bad_u]
                    feasible[bad_idx] = False
                    stage_code[bad_idx] = np.int8(2)
                    needs_exact[surv_idx[near_u]] = True

        # Resolve Stage 1 & Stage 2 boundary/mask candidates exactly before Stage 3 & Stage 4
        # so rejection-stage attribution is exact.
        scalar_count = 0
        exact_12_idx = np.flatnonzero(feasible & needs_exact)
        resolved_exact = np.zeros(n, dtype=bool)
        for i in exact_12_idx:
            scalar_count += 1
            resolved_exact[i] = True
            v = self._check_raw_analytic_feasibility(arr[i], observed_port_masks=observed_port_masks)
            feasible[i] = bool(v['feasible'])
            if not feasible[i]:
                stage_code[i] = np.int8(_STAGE_TO_CODE.get(str(v.get('rejection_stage')), 1))

        # Stage 3 (L1-c): Vectorized native _native_properties.reynolds inlet-Re & CO2 Pr preflight.
        if self.screen_inlet_re and not self.effective_preparation_extrap_allow:
            active_pos = np.flatnonzero(feasible[surv_idx] & (~resolved_exact[surv_idx]))
            if active_pos.size > 0:
                re_ranges = _inlet_re_bounds_by_fluid()
                co2_pr_bounds: tuple[float, float] | None = None
                needs_exact_l1c = np.zeros(n, dtype=bool)
                inlet_props_ref = (capacity_reference.get('inlet_props') or {}) if capacity_reference is not None else {}
                if reynolds_fn is None:
                    reynolds_fn = (
                        _native_properties.reynolds_caller()
                        if _native_properties.reynolds is _native_properties._UNPATCHED_REYNOLDS
                        else _native_properties.reynolds
                    )
                for cid, cfg, _, _ in self.conditions:
                    if active_pos.size == 0:
                        break
                    for side, fcfg in (('A', cfg.fluid_A), ('B', cfg.fluid_B)):
                        active_pos = np.flatnonzero(feasible[surv_idx] & (~resolved_exact[surv_idx]))
                        if active_pos.size == 0:
                            break
                        ftype = fcfg.type
                        cached_p = inlet_props_ref.get((cid, side))
                        if cached_p is not None:
                            rho, mu, pr_val = cached_p
                            if ftype == 'co2' and pr_val is not None:
                                if co2_pr_bounds is None:
                                    pr_b = co2_correlations.coefficients()['bounds']['Pr']
                                    co2_pr_bounds = (float(pr_b[0]), float(pr_b[1]))
                                if not (co2_pr_bounds[0] <= pr_val <= co2_pr_bounds[1]):
                                    bad_idx = surv_idx[active_pos]
                                    feasible[bad_idx] = False
                                    stage_code[bad_idx] = np.int8(3)
                                    continue
                        else:
                            fm = fluid_props.get(ftype)
                            T_in, P_in = float(fcfg.T_in_K), float(fcfg.P_in_Pa)
                            try:
                                rho = float(fm.rho(T_in, P_in))
                                mu = float(fm.mu(T_in, P_in))
                                if ftype == 'co2':
                                    if co2_pr_bounds is None:
                                        pr_b = co2_correlations.coefficients()['bounds']['Pr']
                                        co2_pr_bounds = (float(pr_b[0]), float(pr_b[1]))
                                    pr_val = float(_native_properties.prandtl(mu, float(fm.cp(T_in, P_in)), float(fm.k(T_in, P_in))))
                                    if not (co2_pr_bounds[0] <= pr_val <= co2_pr_bounds[1]):
                                        bad_idx = surv_idx[active_pos]
                                        feasible[bad_idx] = False
                                        stage_code[bad_idx] = np.int8(3)
                                        continue
                            except (ValueError, _native_properties.StateError):
                                needs_exact_l1c[surv_idx[active_pos]] = True
                                continue
                        u_act = u_by_cid_side[(cid, side)][active_pos]
                        dh_act = dh_surv[active_pos]
                        re_act = np.asarray(
                            reynolds_fn(rho, u_act, dh_act, mu),
                            dtype=np.float64,
                        )
                        lo_re, hi_re = re_ranges[ftype]
                        margin = 1e-6 * max(abs(lo_re), abs(hi_re), 1.0)
                        bad_re = (re_act < lo_re - margin) | (re_act > hi_re + margin)
                        near_re = (~bad_re) & ((re_act <= lo_re + margin) | (re_act >= hi_re - margin))
                        bad_idx = surv_idx[active_pos[bad_re]]
                        feasible[bad_idx] = False
                        stage_code[bad_idx] = np.int8(3)
                        needs_exact_l1c[surv_idx[active_pos[near_re]]] = True

                for i in np.flatnonzero(feasible & needs_exact_l1c & (~resolved_exact)):
                    scalar_count += 1
                    resolved_exact[i] = True
                    v = self._check_raw_analytic_feasibility(arr[i], observed_port_masks=observed_port_masks)
                    feasible[i] = bool(v['feasible'])
                    if not feasible[i]:
                        stage_code[i] = np.int8(_STAGE_TO_CODE.get(str(v.get('rejection_stage')), 3))

        # Stage 4 (L1-a): Single-source native _native_df.pressure check on all air sides (no Python P^2/R_air).
        if self.screen_air_1d_df:
            active_pos = np.flatnonzero(feasible[surv_idx] & (~resolved_exact[surv_idx]))
            if active_pos.size > 0:
                air_specs: list[tuple[int, int, int, float, float, float, float]] = []
                air_mu_ref = (capacity_reference.get('air_t_min_mu') or {}) if capacity_reference is not None else {}
                air_fm = None
                for cid, cfg, mdot_a, mdot_b in self.conditions:
                    T_min = min(float(cfg.fluid_A.T_in_K), float(cfg.fluid_B.T_in_K))
                    for side_label, fcfg, entry, mdot in (
                        ('A', cfg.fluid_A, frac_a, float(mdot_a)),
                        ('B', cfg.fluid_B, frac_b, float(mdot_b)),
                    ):
                        if fcfg.type != 'air':
                            continue
                        direction = int(entry[1])
                        axis = direction // 2
                        c1_idx, c2_idx = _cross_axis_indices(direction)
                        P_in = float(fcfg.P_in_Pa)
                        mu = air_mu_ref.get((cid, side_label))
                        if mu is None:
                            if air_fm is None:
                                air_fm = fluid_props.get('air')
                            mu = float(air_fm.mu(T_min, P_in))
                        air_specs.append((axis, c1_idx, c2_idx, mdot, T_min, P_in, float(mu)))
                if air_specs:
                    if df_pressure_fn is None:
                        df_pressure_fn = (
                            _native_df.pressure_caller(compressible=True)
                            if _native_df.pressure is _native_df._UNPATCHED_PRESSURE
                            else (
                                lambda topo, lc, tw, g_eff, t_m, p_in, mu_v, l_eff, strict=False: _native_df.pressure(
                                    topo, lc, tw, g_eff, t_m, p_in, mu_v, l_eff, compressible=True, strict=strict,
                                )
                            )
                        )
                    if df_quick_sel_fn is None:
                        df_quick_sel_fn = (
                            _native_df.quick_side_selection_caller()
                            if _native_df.quick_side_selection is _native_df._UNPATCHED_QUICK_SIDE_SELECTION
                            else _native_df.quick_side_selection
                        )
                    df_mode = self.base_config.df_mode
                    sf_const = (
                        1.0
                        if df_mode != 'experimental'
                        else (
                            float(df_quick_sel_fn(
                                tpms, 'air', float(base['L_cell_mm']), float(base['t_wall_mm']),
                            )['scale_F'])
                            if not cell_varies
                            else None
                        )
                    )
                    sf_cache: dict[tuple[float, float], float] = {}
                    df_cache: dict[tuple[float, float, float, float, float, float, float], bool] = {}
                    for pos in active_pos.tolist():
                        i = int(surv_idx[pos])
                        lc_i = float(l_cell[i])
                        tw_i = float(t_wall[i])
                        eps_side_i = 0.5 * float(eps_surv[pos])
                        lens_i = (float(l_dom[i]), float(h_dom[i]), float(lz[i]))
                        if sf_const is not None:
                            sF_i = sf_const
                        else:
                            sf_key = (lc_i, tw_i)
                            sF_i = sf_cache.get(sf_key)
                            if sF_i is None:
                                sF_i = float(df_quick_sel_fn(tpms, 'air', lc_i, tw_i)['scale_F'])
                                sf_cache[sf_key] = sF_i
                        for axis, c1_idx, c2_idx, mdot, T_min, P_in, mu in air_specs:
                            L_flow = lens_i[axis]
                            A_face = lens_i[c1_idx] * lens_i[c2_idx]
                            df_key = (lc_i, tw_i, L_flow, A_face, mdot, T_min, P_in)
                            no_pos = df_cache.get(df_key)
                            if no_pos is None:
                                G = mdot / (eps_side_i * A_face)
                                _, _, no_pos_raw = df_pressure_fn(
                                    tpms, lc_i, tw_i, sF_i * G, T_min, P_in, mu, L_flow / sF_i,
                                    strict=False,
                                )
                                no_pos = bool(no_pos_raw)
                                df_cache[df_key] = no_pos
                            if no_pos:
                                feasible[i] = False
                                stage_code[i] = np.int8(4)
                                break

        return feasible, stage_code, scalar_count

    def _try_vectorized_round_batch(
        self,
        arr: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Vectorize exact rounding for eligible spaces; return (X_round, needs_scalar) or None if non-equivalent."""
        n = arr.shape[0]
        idx_map = {name: i for i, name in enumerate(self.variables)}
        tpl_kind = self.port_template['kind']
        env_varies = any(v in idx_map for v in ('L_dom_m', 'H_dom_m', 'Lz_m'))

        # Non-equivalent branches route to exact scalar (Plan section 2.2):
        # fixed templates with varying envelope, local z-ports, partial templates without paired side_B w_frac.
        if tpl_kind != 'full_open':
            if env_varies or tpl_kind != 'partial_template':
                return None
            if 'w_frac' not in idx_map:
                return None
            frac_a, frac_b = _resolve_port_fractions(self.arrangement, self.port_template)
            # Local side_A ports or local z-ports route to exact scalar.
            for entry in (frac_a, frac_b):
                if entry[7] < 1.0 - 1e-12 or entry[9] < 1.0 - 1e-12:
                    return None
            if (
                abs(frac_a[3] - 1.0) > 1e-12
                or abs(frac_a[5] - 1.0) > 1e-12
                or abs(frac_a[2] - 0.5) > 1e-12
                or abs(frac_a[4] - 0.5) > 1e-12
                or 'side_A' in self.port_template
            ):
                return None

        # Precompute exact Decimal step bounds; any zero-grid-step interval routes to exact scalar.
        # Use exact float64 denominators (1000.0, 10.0, 20.0) so k_use / denom_f is bit-identical to
        # float(Decimal(k_use) * step_dec) (avoiding e.g. 1001 * 0.001 == 1.0010000000000001).
        step_map: dict[str, tuple[Decimal, float]] = {
            'L_dom_m': (ROUND_OUTER_DIM_M_STEP, 1000.0),
            'H_dom_m': (ROUND_OUTER_DIM_M_STEP, 1000.0),
            'Lz_m': (ROUND_OUTER_DIM_M_STEP, 1000.0),
            'L_cell_mm': (ROUND_L_CELL_MM_STEP, 10.0),
            't_wall_mm': (ROUND_T_WALL_MM_STEP, 20.0),
        }
        rounded = arr.copy()
        needs_scalar = np.zeros(n, dtype=bool)

        for name, (step_dec, denom_f) in step_map.items():
            if name not in idx_map:
                continue
            col_i = idx_map[name]
            lo, hi = self.bounds[col_i]
            k_min, k_max = _decimal_step_bounds(lo, hi, step_dec)
            if k_min > k_max:
                return None
            scaled = arr[:, col_i] * denom_f
            frac = np.abs(scaled - np.floor(scaled) - 0.5)
            needs_scalar |= frac <= 1e-6
            k_near = np.floor(scaled + 0.5).astype(np.int64)
            k_use = np.clip(k_near, k_min, k_max)
            rounded[:, col_i] = np.clip(k_use / denom_f, lo, hi)

        if tpl_kind == 'partial_template':
            base = self.base_parameters()
            _, frac_b = _resolve_port_fractions(self.arrangement, self.port_template)
            c1_m, _ = _cross_spans(int(frac_b[1]), base['L_dom_m'], base['H_dom_m'], base['Lz_m'])
            c1_mm_dec = Decimal(str(float(c1_m))) * Decimal('1000')
            s_max = int(c1_mm_dec.to_integral_value(rounding=ROUND_FLOOR))
            if s_max < 1 or c1_mm_dec != Decimal(s_max):
                return None
            w_col = idx_map['w_frac']
            w_bnd = self.bounds[w_col]
            w_min, w_max = _decimal_int_w_bounds(c1_mm_dec, s_max, w_bnd)
            if w_min > w_max:
                return None
            c1_mm_f = float(c1_mm_dec)
            w_vals = arr[:, w_col]
            in_ctr_vals = (
                arr[:, idx_map['in_ctr_frac']] if 'in_ctr_frac' in idx_map else np.full(n, frac_b[2], dtype=np.float64)
            )
            out_ctr_vals = (
                arr[:, idx_map['out_ctr_frac']] if 'out_ctr_frac' in idx_map else np.full(n, frac_b[4], dtype=np.float64)
            )
            raw_in_lo = (in_ctr_vals - 0.5 * w_vals) * c1_mm_f
            raw_in_hi = (in_ctr_vals + 0.5 * w_vals) * c1_mm_f
            raw_out_lo = (out_ctr_vals - 0.5 * w_vals) * c1_mm_f
            raw_out_hi = (out_ctr_vals + 0.5 * w_vals) * c1_mm_f
            for edge_arr in (raw_in_lo, raw_in_hi, raw_out_lo, raw_out_hi):
                needs_scalar |= np.abs(edge_arr - np.floor(edge_arr) - 0.5) <= 1e-6
            ind_in_lo = np.floor(raw_in_lo + 0.5).astype(np.int64)
            ind_in_hi = np.floor(raw_in_hi + 0.5).astype(np.int64)
            ind_out_lo = np.floor(raw_out_lo + 0.5).astype(np.int64)
            ind_out_hi = np.floor(raw_out_hi + 0.5).astype(np.int64)
            ind_w_in = ind_in_hi - ind_in_lo
            ind_w_out = ind_out_hi - ind_out_lo
            needs_scalar |= (ind_w_in != ind_w_out) | (ind_w_in < w_min) | (ind_w_in > w_max)
            needs_scalar |= (ind_in_lo < 0) | (ind_in_hi > s_max) | (ind_out_lo < 0) | (ind_out_hi > s_max)

            in_bnd = self.bounds[idx_map['in_ctr_frac']] if 'in_ctr_frac' in idx_map else None
            out_bnd = self.bounds[idx_map['out_ctr_frac']] if 'out_ctr_frac' in idx_map else None
            if in_bnd is None or out_bnd is None:
                # Fixed center fractions cannot change if not active variables -> route to scalar.
                return None

            in_sum = ind_in_lo + ind_in_hi
            out_sum = ind_out_lo + ind_out_hi
            in_ctr_r = in_sum / (2.0 * c1_mm_f)
            out_ctr_r = out_sum / (2.0 * c1_mm_f)
            needs_scalar |= (in_ctr_r <= in_bnd[0] + 1e-12) | (in_ctr_r >= in_bnd[1] - 1e-12)
            needs_scalar |= (out_ctr_r <= out_bnd[0] + 1e-12) | (out_ctr_r >= out_bnd[1] - 1e-12)

            # Map unique integer ratios through exact Decimal _decimal_frac_in_bounds for bit-exact parity.
            two_span_dec = Decimal('2') * c1_mm_dec
            uniq_w, inv_w = np.unique(ind_w_in, return_inverse=True)
            w_lut = np.asarray(
                [_decimal_frac_in_bounds(Decimal(int(u)), c1_mm_dec, w_bnd[0], w_bnd[1]) for u in uniq_w.tolist()],
                dtype=np.float64,
            )
            uniq_in, inv_in = np.unique(in_sum, return_inverse=True)
            in_lut = np.asarray(
                [_decimal_frac_in_bounds(Decimal(int(u)), two_span_dec, in_bnd[0], in_bnd[1]) for u in uniq_in.tolist()],
                dtype=np.float64,
            )
            uniq_out, inv_out = np.unique(out_sum, return_inverse=True)
            out_lut = np.asarray(
                [_decimal_frac_in_bounds(Decimal(int(u)), two_span_dec, out_bnd[0], out_bnd[1]) for u in uniq_out.tolist()],
                dtype=np.float64,
            )
            rounded[:, w_col] = w_lut[inv_w]
            rounded[:, idx_map['in_ctr_frac']] = in_lut[inv_in]
            rounded[:, idx_map['out_ctr_frac']] = out_lut[inv_out]

        return rounded, needs_scalar

    def screen_candidates_with_stats(
        self,
        candidates: Sequence[Sequence[float]] | np.ndarray,
        *,
        capacity_reference: Mapping[str, Any] | None = None,
        observed_port_masks: Sequence[tuple[Any, Any]] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Screen a batch with exact agreement to check_analytic_feasibility and ordered stage counters."""
        arr = np.asarray(candidates, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f'candidates must have shape (N, {self.dim}), got {arr.shape}')
        n = arr.shape[0]
        if n == 0:
            return np.zeros(0, dtype=bool), {
                'rejection_counts': _empty_rejection_counts(),
                'stage_codes': np.zeros(0, dtype=np.int8),
                'scalar_fallback_count': 0,
                'n_total': 0,
            }

        cap_ref = capacity_reference if capacity_reference is not None else self.build_capacity_reference()
        # Verify the native preparation extension once per pool and reuse the bound entry across raw & rounded stages.
        pool_df_pressure = None
        pool_df_quick_sel = None
        if self.screen_air_1d_df and any(
            cfg.fluid_A.type == 'air' or cfg.fluid_B.type == 'air' for _, cfg, _, _ in self.conditions
        ):
            pool_df_pressure = (
                _native_df.pressure_caller(compressible=True)
                if _native_df.pressure is _native_df._UNPATCHED_PRESSURE
                else (
                    lambda topo, lc, tw, g_eff, t_m, p_in, mu_v, l_eff, strict=False: _native_df.pressure(
                        topo, lc, tw, g_eff, t_m, p_in, mu_v, l_eff, compressible=True, strict=strict,
                    )
                )
            )
            pool_df_quick_sel = (
                _native_df.quick_side_selection_caller()
                if _native_df.quick_side_selection is _native_df._UNPATCHED_QUICK_SIDE_SELECTION
                else _native_df.quick_side_selection
            )
        pool_reynolds = None
        if self.screen_inlet_re and not self.effective_preparation_extrap_allow:
            pool_reynolds = (
                _native_properties.reynolds_caller()
                if _native_properties.reynolds is _native_properties._UNPATCHED_REYNOLDS
                else _native_properties.reynolds
            )
        feasible, stage_code, scalar_count = self._screen_raw_candidates_with_stages(
            arr,
            capacity_reference=cap_ref,
            observed_port_masks=observed_port_masks,
            df_pressure_fn=pool_df_pressure,
            df_quick_sel_fn=pool_df_quick_sel,
            reynolds_fn=pool_reynolds,
        )

        # Stage 5 (L1-b): Rounded-design screen on surviving candidates (D1-A).
        if self.screen_rounded:
            surv_idx = np.flatnonzero(feasible)
            if surv_idx.size > 0:
                vec_round = self._try_vectorized_round_batch(arr[surv_idx])
                if vec_round is None:
                    # Non-equivalent branch (e.g. variable envelope + partial_template such as P-1/P-3,
                    # or fixed partial template with varying envelope): round via exact Decimal scalar,
                    # group surviving rows by normalized rounded port_template, and batch-screen each group
                    # through _screen_raw_candidates_with_stages with the pool's verified native DF entry.
                    tpl_groups: dict[str, tuple[dict[str, Any], list[int], list[list[float]]]] = {}
                    for i in surv_idx.tolist():
                        scalar_count += 1
                        rx, rtpl, _rlens, ok_r, _rreasons = round_parametric_geometry(self, arr[i])
                        if not ok_r or rx is None:
                            feasible[i] = False
                            stage_code[i] = np.int8(5)
                            continue
                        try:
                            norm_tpl = normalize_parametric_port_template(rtpl)
                        except ValueError:
                            feasible[i] = False
                            stage_code[i] = np.int8(5)
                            continue
                        tpl_key = json.dumps(norm_tpl, sort_keys=True, separators=(',', ':'))
                        entry_grp = tpl_groups.get(tpl_key)
                        if entry_grp is None:
                            tpl_groups[tpl_key] = (norm_tpl, [i], [rx])
                        else:
                            entry_grp[1].append(i)
                            entry_grp[2].append(rx)
                    for norm_tpl, grp_indices, grp_rows in tpl_groups.values():
                        same_tpl = norm_tpl == self.port_template
                        space_r = self if same_tpl else replace(self, port_template=norm_tpl)
                        grp_arr = np.asarray(grp_rows, dtype=np.float64)
                        r_feas, _, r_scalar = space_r._screen_raw_candidates_with_stages(
                            grp_arr,
                            capacity_reference=cap_ref,
                            observed_port_masks=None,
                            df_pressure_fn=pool_df_pressure,
                            df_quick_sel_fn=pool_df_quick_sel,
                            reynolds_fn=pool_reynolds,
                        )
                        scalar_count += r_scalar
                        orig_arr = np.asarray(grp_indices, dtype=np.int64)
                        failed_orig = orig_arr[~r_feas]
                        feasible[failed_orig] = False
                        stage_code[failed_orig] = np.int8(5)
                else:
                    x_round_all, needs_scalar = vec_round
                    batch_orig_indices: list[int] = []
                    batch_round_rows: list[np.ndarray] = []
                    vec_pos = np.flatnonzero(~needs_scalar)
                    if vec_pos.size > 0:
                        batch_orig_indices.extend(int(surv_idx[p]) for p in vec_pos.tolist())
                        batch_round_rows.append(x_round_all[vec_pos])
                    scalar_rows: list[list[float]] = []
                    scalar_orig_indices: list[int] = []
                    for pos in np.flatnonzero(needs_scalar).tolist():
                        i = int(surv_idx[pos])
                        scalar_count += 1
                        rx, _rtpl, _rlens, ok_r, _rreasons = round_parametric_geometry(self, arr[i])
                        if not ok_r or rx is None:
                            feasible[i] = False
                            stage_code[i] = np.int8(5)
                        else:
                            scalar_orig_indices.append(i)
                            scalar_rows.append(rx)
                    if scalar_rows:
                        batch_orig_indices.extend(scalar_orig_indices)
                        batch_round_rows.append(np.asarray(scalar_rows, dtype=np.float64))
                    if batch_round_rows:
                        all_round_arr = (
                            batch_round_rows[0]
                            if len(batch_round_rows) == 1
                            else np.vstack(batch_round_rows)
                        )
                        r_feas, _, r_scalar = self._screen_raw_candidates_with_stages(
                            all_round_arr,
                            capacity_reference=cap_ref,
                            observed_port_masks=None,
                            df_pressure_fn=pool_df_pressure,
                            df_quick_sel_fn=pool_df_quick_sel,
                            reynolds_fn=pool_reynolds,
                        )
                        scalar_count += r_scalar
                        orig_arr = np.asarray(batch_orig_indices, dtype=np.int64)
                        failed_orig = orig_arr[~r_feas]
                        feasible[failed_orig] = False
                        stage_code[failed_orig] = np.int8(5)

        rej_counts = {
            stage: int(np.count_nonzero(stage_code == (idx + 1)))
            for idx, stage in enumerate(PRESCREEN_REJECTION_STAGES)
        }
        return feasible, {
            'rejection_counts': rej_counts,
            'stage_codes': stage_code,
            'scalar_fallback_count': int(scalar_count),
            'n_total': int(n),
        }

    def screen_candidates(
        self,
        candidates: Sequence[Sequence[float]] | np.ndarray,
        *,
        capacity_reference: Mapping[str, Any] | None = None,
        observed_port_masks: Sequence[tuple[Any, Any]] | None = None,
    ) -> np.ndarray:
        """Screen a batch of candidates with exact agreement to check_analytic_feasibility."""
        feasible, _ = self.screen_candidates_with_stats(
            candidates,
            capacity_reference=capacity_reference,
            observed_port_masks=observed_port_masks,
        )
        return feasible

    def to_dict(self) -> dict[str, Any]:
        """Serialize the parametric_v1 space specification to JSON-safe fields."""
        result = {
            'format': PARAMETRIC_SPACE_FORMAT,
            'dim': self.dim,
            'variables': list(self.variables),
            'bounds': [[float(lo), float(hi)] for lo, hi in self.bounds],
            'arrangement': self.arrangement,
            'port_template': deepcopy(self.port_template),
            'objective_mode': self.objective_mode,
            'coarse_grid': list(self.coarse_grid),
            'port_wall_refine': self.port_wall_refine,
            'df_mode': self.base_config.df_mode,
            'topology': self.base_config.geometry.tpms,
            'delta_levelset': 0.0,
            'allow_df_speed_admission': self.allow_df_speed_admission,
            'allow_low_re_corners': self.allow_low_re_corners,
            'max_low_re_heat_share': self.max_low_re_heat_share,
            'allow_calibration_transfer': self.allow_calibration_transfer,
            'allow_nu_re_extrapolation': False,
            'solid_density_kg_m3': self.solid_density_kg_m3,
            'material_label': self.material_label,
            'M_max_kg': self.M_max_kg,
            'V_max_m3': self.V_max_m3,
            'min_cells_per_axis': self.min_cells_per_axis,
            'min_port_width_m': self.min_port_width_m,
            'drag_basis': deepcopy(self.drag_basis),
        }
        if self.base_config.flags.fixed_port_x_cells is not None:
            result['fixed_port_x_cells'] = list(self.base_config.flags.fixed_port_x_cells)
        return result


def build_parametric_space(
    conditions: Sequence[ConditionInput],
    *,
    variables: Sequence[str],
    bounds: Sequence[tuple[float, float]],
    port_template: str | Mapping[str, Any] = 'full_open',
    arrangement: str = 'cross',
    objective_mode: str = 'pareto_q_dp',
    allow_df_speed_admission: bool = False,
    allow_low_re_corners: bool = False,
    max_low_re_heat_share: float = PARAMETRIC_MAX_LOW_RE_HEAT_SHARE,
    allow_calibration_transfer: bool | None = None,
    allow_nu_re_extrapolation: bool = False,
    solid_density_kg_m3: float = DEFAULT_SOLID_DENSITY_KG_M3,
    material_label: str = DEFAULT_SOLID_MATERIAL_LABEL,
    M_max_kg: float | None = None,
    V_max_m3: float | None = None,
    min_cells_per_axis: int = DEFAULT_MIN_CELLS_PER_AXIS,
    min_port_width_m: float = DEFAULT_MIN_PORT_WIDTH_M,
    screen_rounded: bool = True,
    screen_air_1d_df: bool = True,
    screen_inlet_re: bool = True,
    preparation_extrap_allow: bool | None = None,
) -> ParametricSpace:
    """Validate and build a parametric_v1 3D design space with PR 525 drag-basis checks."""
    inputs = deepcopy(tuple(conditions))
    if not inputs or len(inputs) > 4:
        raise ValueError('parametric_v1 requires 1 to 4 operating conditions')
    ids = [row[0] for row in inputs]
    if any(not isinstance(cid, str) or not cid for cid in ids) or len(set(ids)) != len(ids):
        raise ValueError('parametric_v1 requires unique nonempty string condition IDs')

    for cid, cfg, mdot_a, mdot_b in inputs:
        if not isinstance(cfg, ComputeConfig):
            raise TypeError(f'{cid}: config must be ComputeConfig')
        if not cfg.is_3d:
            raise ValueError(f'{cid}: parametric_v1 requires a 3D ComputeConfig (Nz >= 2)')
        if float(cfg.geometry.delta_levelset) != 0.0:
            raise ValueError(f'{cid}: parametric_v1 requires symmetric channels (delta_levelset == 0.0)')
        if cfg.zones.enabled:
            raise ValueError(f'{cid}: parametric_v1 requires uniform cell geometry (zones disabled)')
        validate_inlet_temperatures(cid, cfg.fluid_A.T_in_K, cfg.fluid_B.T_in_K)
        _positive_finite(mdot_a, f'{cid}.mass_flow_A_kg_s')
        _positive_finite(mdot_b, f'{cid}.mass_flow_B_kg_s')

    frozen_keys = ('geometry', 'zones', 'bc_A', 'bc_B', 'flags', 'solver', 'df_mode',
                   'sco2_nu', 'envelope_mode', 'extrap')
    first_dict = asdict(inputs[0][1])
    for cid, cfg, _, _ in inputs[1:]:
        curr = asdict(cfg)
        if (any(curr[k] != first_dict[k] for k in frozen_keys)
                or any(curr['fluid_' + s]['type'] != first_dict['fluid_' + s]['type'] for s in 'AB')):
            raise ValueError(f'{cid}: base geometry, grid, fluid types, and df_mode must match across conditions')

    base_config = inputs[0][1]
    template = normalize_parametric_port_template(port_template)
    if arrangement not in ('cross', 'counter'):
        raise ValueError(f'unsupported arrangement: {arrangement!r}')
    if template['kind'] == 'shanghai_staggered' and arrangement != 'cross':
        raise ValueError('shanghai_staggered port_template requires cross arrangement')

    if base_config.df_mode == 'experimental' and template['kind'] == 'partial_template':
        has_a = bool(template.get('side_A'))
        has_b = bool(template.get('side_B'))
        for cid, cfg, _, _ in inputs:
            if has_a and cfg.fluid_A.type not in ('air', 'water'):
                raise ValueError(
                    f'{cid}: partial_template on side A in experimental mode supports air/water only'
                )
            if has_b and cfg.fluid_B.type not in ('air', 'water'):
                raise ValueError(
                    f'{cid}: partial_template on side B in experimental mode supports air/water only'
                )

    eff_transfer = (base_config.df_mode == 'experimental') if allow_calibration_transfer is None else allow_calibration_transfer
    policy = validate_parametric_research_policy(
        allow_low_re_corners,
        max_low_re_heat_share,
        allow_nu_re_extrapolation=allow_nu_re_extrapolation,
        allow_df_speed_admission=allow_df_speed_admission,
        allow_calibration_transfer=eff_transfer,
    )

    var_tuple = tuple(variables)
    if not (2 <= len(var_tuple) <= 8) or len(set(var_tuple)) != len(var_tuple):
        raise ValueError('parametric_v1 requires 2 to 8 unique active decision variables')
    unknown_vars = [v for v in var_tuple if v not in ALL_PARAMETRIC_VARIABLES]
    if unknown_vars:
        raise ValueError(f'unsupported parametric_v1 variables: {unknown_vars}')
    if (set(var_tuple) & PORT_VARIABLES) and template['kind'] != 'partial_template':
        raise ValueError('port decision variables require port_template kind="partial_template"')

    validate_objective_degrees_of_freedom(objective_mode, var_tuple)

    if len(bounds) != len(var_tuple):
        raise ValueError(f'bounds length ({len(bounds)}) must match variables length ({len(var_tuple)})')
    norm_bounds: list[tuple[float, float]] = []
    df_params = load_preparation_df_parameters()
    l_domain = (float(df_params['domain']['L_nodes_mm'][0]), float(df_params['domain']['L_nodes_mm'][-1]))
    t_domain = (float(df_params['domain']['t_nodes_mm'][0]), float(df_params['domain']['t_nodes_mm'][-1]))

    for name, pair in zip(var_tuple, bounds):
        if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
            raise ValueError(f'bounds for {name} must be a (lower, upper) pair')
        lo = _finite_real(pair[0], f'{name}.lower')
        hi = _finite_real(pair[1], f'{name}.upper')
        if not lo < hi:
            raise ValueError(f'bounds for {name} must satisfy lower < upper, got ({lo}, {hi})')
        if name in ('L_dom_m', 'H_dom_m', 'Lz_m') and lo <= 0.0:
            raise ValueError(f'{name} lower bound must be positive, got {lo}')
        if name == 'L_cell_mm' and (lo < l_domain[0] or hi > l_domain[1]):
            raise ValueError(f'L_cell_mm bounds [{lo}, {hi}] exceed CFD domain [{l_domain[0]}, {l_domain[1]}]')
        if name == 't_wall_mm' and (lo < t_domain[0] or hi > t_domain[1]):
            raise ValueError(f't_wall_mm bounds [{lo}, {hi}] exceed CFD domain [{t_domain[0]}, {t_domain[1]}]')
        if name == 'w_frac' and (lo <= 0.0 or hi > 1.0):
            raise ValueError(f'w_frac bounds [{lo}, {hi}] must lie in (0, 1]')
        if name in ('in_ctr_frac', 'out_ctr_frac') and (lo < 0.0 or hi > 1.0):
            raise ValueError(f'{name} bounds [{lo}, {hi}] must lie in [0, 1]')
        norm_bounds.append((lo, hi))

    # Validate frozen cell values lie in CFD domain too.
    if not (l_domain[0] <= float(base_config.geometry.L_cell_mm) <= l_domain[1]):
        raise ValueError(
            f'base L_cell_mm={base_config.geometry.L_cell_mm} exceeds CFD domain [{l_domain[0]}, {l_domain[1]}]'
        )
    if not (t_domain[0] <= float(base_config.geometry.t_wall_mm) <= t_domain[1]):
        raise ValueError(
            f'base t_wall_mm={base_config.geometry.t_wall_mm} exceeds CFD domain [{t_domain[0]}, {t_domain[1]}]'
        )

    l_range = (
        norm_bounds[var_tuple.index('L_cell_mm')] if 'L_cell_mm' in var_tuple
        else (float(base_config.geometry.L_cell_mm), float(base_config.geometry.L_cell_mm))
    )
    t_range = (
        norm_bounds[var_tuple.index('t_wall_mm')] if 't_wall_mm' in var_tuple
        else (float(base_config.geometry.t_wall_mm), float(base_config.geometry.t_wall_mm))
    )

    drag_basis = resolve_parametric_drag_basis(
        base_config.geometry.tpms,
        base_config.df_mode,
        inputs,
        l_range,
        t_range,
        delta_levelset=float(base_config.geometry.delta_levelset),
    )

    density = _positive_finite(solid_density_kg_m3, 'solid_density_kg_m3')
    if not isinstance(material_label, str) or not material_label.strip():
        raise ValueError('material_label must be a nonempty string')
    m_max = None if M_max_kg is None else _positive_finite(M_max_kg, 'M_max_kg')
    v_max = None if V_max_m3 is None else _positive_finite(V_max_m3, 'V_max_m3')
    if type(min_cells_per_axis) is not int or min_cells_per_axis < 1:
        raise ValueError(f'min_cells_per_axis must be an integer >= 1, got {min_cells_per_axis!r}')
    min_pw = _positive_finite(min_port_width_m, 'min_port_width_m')

    if type(screen_rounded) is not bool:
        raise ValueError('screen_rounded must be a boolean')
    if type(screen_air_1d_df) is not bool:
        raise ValueError('screen_air_1d_df must be a boolean')
    if type(screen_inlet_re) is not bool:
        raise ValueError('screen_inlet_re must be a boolean')
    if preparation_extrap_allow is not None and type(preparation_extrap_allow) is not bool:
        raise ValueError('preparation_extrap_allow must be a boolean or None')

    return ParametricSpace(
        base_config=base_config,
        conditions=inputs,
        variables=var_tuple,
        bounds=tuple(norm_bounds),
        port_template=template,
        arrangement=arrangement,
        objective_mode=objective_mode,
        allow_df_speed_admission=policy['allow_df_speed_admission'],
        allow_low_re_corners=policy['allow_low_re_corners'],
        max_low_re_heat_share=policy['max_low_re_heat_share'],
        allow_calibration_transfer=policy['allow_calibration_transfer'],
        allow_nu_re_extrapolation=False,
        solid_density_kg_m3=density,
        material_label=material_label.strip(),
        M_max_kg=m_max,
        V_max_m3=v_max,
        min_cells_per_axis=min_cells_per_axis,
        min_port_width_m=min_pw,
        drag_basis=drag_basis,
        screen_rounded=screen_rounded,
        screen_air_1d_df=screen_air_1d_df,
        screen_inlet_re=screen_inlet_re,
        preparation_extrap_allow=preparation_extrap_allow,
    )
