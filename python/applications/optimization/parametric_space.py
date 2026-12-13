"""Parametric 3D design space (parametric_v1), PR 525 rule C hookup, and analytic pre-screen."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import math
from typing import Any

import numpy as np

from tm1.cpp_interface import _native_df, _native_grid
from tm1.data_types.compute_config import ComputeConfig, PartialBCConfig, validate_fixed_port_grid
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.model_configs.model_parameters import load_preparation_df_parameters
from tm1.physical_models import co2_correlations, tpms_geometry
from tm1.physical_models.grid import build_fixed_port_grid, build_port_wall_grid
from tm1.postprocess.research_admission import DEFAULT_MAX_LOW_RE_HEAT_SHARE
from tm1.postprocess.verification_policy import (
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

PARAMETRIC_SPACE_FORMAT = 'parametric_v1'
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
        res_a = self.check_analytic_feasibility(x_a)
        res_b = self.check_analytic_feasibility(x_b)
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

    def check_analytic_feasibility(
        self,
        x: Sequence[float] | np.ndarray,
        *,
        observed_port_masks: Sequence[tuple[Any, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run deterministic analytic pre-screen before any 3D solve.

        Checks box bounds, CFD cell domain, minimum cells per axis, port bounds and
        minimum physical width on both transverse axes, discrete port mask span (>= 2 cells
        on both transverse axes on the coarse grid), optional mask degeneration against
        observed_port_masks, optional M_max_kg/V_max_m3, and per-side inlet speeds via
        prepare_inlet_mass_capacities under the 1c velocity window switch.
        """
        reasons: list[str] = []
        speed_extrap_flags: list[str] = []
        inlet_speeds: dict[str, dict[str, float]] = {}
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
                'params': {},
                'envelope_volume_m3': None,
                'core_mass_kg': None,
                'inlet_speeds_mps': inlet_speeds,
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
                'params': {},
                'envelope_volume_m3': None,
                'core_mass_kg': None,
                'inlet_speeds_mps': inlet_speeds,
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

        # Per-side inlet speed pre-screen via native prepare_inlet_mass_capacities.
        if not reasons:
            hx = df_params['hx']
            u_tol = float(hx['velocity_absolute_tolerance_mps'])
            tpms = self.base_config.geometry.tpms
            df_mode = self.base_config.df_mode
            cond_configs = self.build_condition_configs(arr)
            for cid, cfg, mdot_a, mdot_b in cond_configs:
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

        return {
            'feasible': not reasons,
            'reasons': list(dict.fromkeys(reasons)),
            'params': params,
            'envelope_volume_m3': volume,
            'core_mass_kg': core_mass,
            'inlet_speeds_mps': inlet_speeds,
            'speed_window_used': speed_window_used,
            'speed_extrapolation_flags': list(dict.fromkeys(speed_extrap_flags)),
            'port_mask_spans': port_mask_spans,
            'port_mask_support_signature': port_mask_support_sig,
            'port_mask_signature': port_mask_sig,
            'port_fraction_state': port_fraction_state,
        }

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
                eps_ref = float(co2_correlations.geometry(
                    self.base_config.geometry.tpms, params['L_cell_mm'], params['t_wall_mm'],
                )['epsilon'])
            else:
                eps_ref = float(tpms_geometry.compute_geometry(
                    self.base_config.geometry.tpms, params['L_cell_mm'], params['t_wall_mm'],
                )['epsilon'])
            area_ref: dict[str, float] = {}
            for side, bc in (('A', bc_a), ('B', bc_b)):
                c1, c2 = _cross_spans(bc.dir, params['L_dom_m'], params['H_dom_m'], params['Lz_m'])
                z_w = float(bc.in_z_w) if bc.in_z_w is not None else c2
                area_ref[side] = float(bc.in_w) * z_w
            if eps_ref > 0.0 and area_ref['A'] > 0.0 and area_ref['B'] > 0.0:
                return {
                    'capacities': caps_by_cid,
                    'epsilon': eps_ref,
                    'inlet_areas': area_ref,
                    'uses_co2': uses_co2,
                }
        return None

    def screen_candidates(
        self,
        candidates: Sequence[Sequence[float]] | np.ndarray,
        *,
        capacity_reference: Mapping[str, Any] | None = None,
        observed_port_masks: Sequence[tuple[Any, Any]] | None = None,
    ) -> np.ndarray:
        """Screen a batch of candidates with exact agreement to check_analytic_feasibility."""
        arr = np.asarray(candidates, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f'candidates must have shape (N, {self.dim}), got {arr.shape}')
        n = arr.shape[0]
        if n == 0:
            return np.zeros(0, dtype=bool)

        # Respect monkeypatched check_analytic_feasibility in tests.
        patched = (
            type(self).check_analytic_feasibility is not _ORIG_CHECK_ANALYTIC_FEASIBILITY
            or 'check_analytic_feasibility' in self.__dict__
        )
        if patched or capacity_reference is None:
            return np.asarray(
                [self.check_analytic_feasibility(row, observed_port_masks=observed_port_masks)['feasible']
                 for row in arr],
                dtype=bool,
            )

        lower, upper = self.lower, self.upper
        feasible = np.all(np.isfinite(arr), axis=1) & np.all((arr >= lower) & (arr <= upper), axis=1)
        needs_exact = np.zeros(n, dtype=bool)
        if not np.any(feasible):
            return feasible

        base = self.base_parameters()
        idx_map = {name: i for i, name in enumerate(self.variables)}

        def col(name: str) -> np.ndarray:
            if name in idx_map:
                return arr[:, idx_map[name]]
            return np.full(n, float(base[name]), dtype=np.float64)

        l_dom = col('L_dom_m')
        h_dom = col('H_dom_m')
        lz = col('Lz_m')
        l_cell = col('L_cell_mm')
        t_wall = col('t_wall_mm')

        df_params = load_preparation_df_parameters()
        l_nodes = df_params['domain']['L_nodes_mm']
        t_nodes = df_params['domain']['t_nodes_mm']
        feasible &= (
            (l_cell >= float(l_nodes[0])) & (l_cell <= float(l_nodes[-1]))
            & (t_wall >= float(t_nodes[0])) & (t_wall <= float(t_nodes[-1]))
            & (l_dom > 0.0) & (h_dom > 0.0) & (lz > 0.0)
        )
        cell_m = l_cell * 1e-3
        min_cells = float(self.min_cells_per_axis)
        for length in (l_dom, h_dom, lz):
            ratio = np.where(cell_m > 0.0, length / cell_m, 0.0)
            feasible &= ratio >= min_cells - 1e-12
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
                feasible &= (w_m > 0.0) & (lo_e >= -1e-12 * c1) & (hi_e <= c1 * (1.0 + 1e-12))
                is_partial = w_m < c1 * (1.0 - 1e-9)
                feasible &= (~is_partial) | (w_m >= self.min_port_width_m - 1e-12)
                needs_exact |= feasible & is_partial & (
                    np.abs(w_m - self.min_port_width_m) <= 1e-6 * self.min_port_width_m
                )

            for z_ctr_f, z_w_f in ((in_z_ctr_f, in_z_w_f), (out_z_ctr_f, out_z_w_f)):
                zw_m = z_w_f * c2
                zlo = (z_ctr_f - 0.5 * z_w_f) * c2
                zhi = (z_ctr_f + 0.5 * z_w_f) * c2
                feasible &= (zw_m > 0.0) & (zlo >= -1e-12 * c2) & (zhi <= c2 * (1.0 + 1e-12))
                is_z_partial = zw_m < c2 * (1.0 - 1e-9)
                feasible &= (~is_z_partial) | (zw_m >= self.min_port_width_m - 1e-12)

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
                        feasible &= min_seg > 0.001 - 1e-6
                        needs_exact |= feasible & (min_seg <= 0.001 + 1e-4)

        if fixed_cells is not None and partial_sides != 1:
            needs_exact |= feasible

        if fixed_cells is None and (self.port_wall_refine or has_partial_port):
            # Non-fixed partial or wall-refined grids can change discrete mask spans per geometry.
            needs_exact |= feasible

        # Analytic volume check.
        volume = l_dom * h_dom * lz
        if self.V_max_m3 is not None:
            v_lim = float(self.V_max_m3)
            feasible &= volume <= v_lim * (1.0 + 1e-6)
            needs_exact |= feasible & (np.abs(volume - v_lim) <= 1e-6 * v_lim)

        surv_idx = np.flatnonzero(feasible)
        if surv_idx.size == 0:
            return feasible

        # Batch porosity via native geometry fields (or scalar when frozen).
        eps_ref = float(capacity_reference['epsilon'])
        uses_co2 = bool(capacity_reference['uses_co2'])
        cell_varies = ('L_cell_mm' in idx_map) or ('t_wall_mm' in idx_map)
        if not cell_varies:
            eps_surv = np.full(surv_idx.size, eps_ref, dtype=np.float64)
        elif uses_co2:
            tpms = self.base_config.geometry.tpms
            eps_surv = np.asarray(
                [float(co2_correlations.geometry(tpms, float(l_cell[i]), float(t_wall[i]))['epsilon'])
                 for i in surv_idx],
                dtype=np.float64,
            )
        else:
            eps_surv = np.asarray(
                tpms_geometry.compute_geometry_fields(
                    self.base_config.geometry.tpms, l_cell[surv_idx], t_wall[surv_idx],
                )['epsilon'],
                dtype=np.float64,
            )

        if self.M_max_kg is not None:
            m_lim = float(self.M_max_kg)
            mass_surv = self.solid_density_kg_m3 * volume[surv_idx] * (1.0 - eps_surv)
            bad_m = mass_surv > m_lim * (1.0 + 1e-6)
            near_m = (~bad_m) & (np.abs(mass_surv - m_lim) <= 1e-6 * m_lim)
            feasible[surv_idx[bad_m]] = False
            needs_exact[surv_idx[near_m]] = True

        # Experimental speed window check anchored to native prepare_inlet_mass_capacities.
        if self.base_config.df_mode == 'experimental':
            hx = df_params['hx']
            u_tol = float(hx['velocity_absolute_tolerance_mps'])
            tpms = self.base_config.geometry.tpms
            speed_window_used = 'application_u_mps' if self.allow_df_speed_admission else 'runtime_u_mps'
            caps_ref = capacity_reference['capacities']
            area_ref = capacity_reference['inlet_areas']
            eps_ratio = eps_surv / eps_ref
            for cid, cfg, mdot_a, mdot_b in self.conditions:
                for side, fluid, mdot in (('A', cfg.fluid_A.type, float(mdot_a)), ('B', cfg.fluid_B.type, float(mdot_b))):
                    if self.drag_basis['sides'][side]['scope'] != 'HX-effective':
                        continue
                    if fluid not in hx[speed_window_used] or tpms not in hx[speed_window_used][fluid]:
                        feasible[surv_idx] = False
                        break
                    lo, hi = (float(v) for v in hx[speed_window_used][fluid][tpms])
                    area_ratio = inlet_areas[side][surv_idx] / float(area_ref[side])
                    cap_s = float(caps_ref[cid][side]) * eps_ratio * area_ratio
                    u_s = mdot / cap_s
                    margin = 1e-6 * max(abs(lo), abs(hi), 1.0)
                    bad_u = (u_s < lo - u_tol - margin) | (u_s > hi + u_tol + margin)
                    near_u = (~bad_u) & (
                        (u_s <= lo - u_tol + margin) | (u_s >= hi + u_tol - margin)
                    )
                    feasible[surv_idx[bad_u]] = False
                    needs_exact[surv_idx[near_u]] = True

        # Authoritative check on every boundary, non-fixed partial-port, or degenerate-check candidate.
        exact_idx = np.flatnonzero(feasible & needs_exact)
        for i in exact_idx:
            feasible[i] = bool(
                self.check_analytic_feasibility(arr[i], observed_port_masks=observed_port_masks)['feasible']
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


_ORIG_CHECK_ANALYTIC_FEASIBILITY = ParametricSpace.check_analytic_feasibility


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
    max_low_re_heat_share: float = DEFAULT_MAX_LOW_RE_HEAT_SHARE,
    allow_calibration_transfer: bool | None = None,
    allow_nu_re_extrapolation: bool = False,
    solid_density_kg_m3: float = DEFAULT_SOLID_DENSITY_KG_M3,
    material_label: str = DEFAULT_SOLID_MATERIAL_LABEL,
    M_max_kg: float | None = None,
    V_max_m3: float | None = None,
    min_cells_per_axis: int = DEFAULT_MIN_CELLS_PER_AXIS,
    min_port_width_m: float = DEFAULT_MIN_PORT_WIDTH_M,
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
    )
