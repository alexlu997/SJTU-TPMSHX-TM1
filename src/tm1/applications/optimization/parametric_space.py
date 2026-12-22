from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import json, math, os
from typing import Any

import numpy as np

from tm1.cpp_interface import _native_df, _native_grid, _native_properties
from tm1.data_types.compute_config import ComputeConfig, PartialBCConfig, validate_fixed_port_grid
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.model_configs.model_parameters import load_model_parameters, load_preparation_df_parameters
from tm1.physical_models import co2_correlations, fluid_props, tpms_geometry
from tm1.physical_models.grid import build_fixed_port_grid, build_port_wall_grid
from tm1.postprocess.verification_policy import (
    PARAMETRIC_MAX_LOW_RE_HEAT_SHARE, collect_per_side_drag_sources, validate_parametric_research_policy,
)
from tm1.preprocess.api import prepare_inlet_mass_capacities
from .multi_condition import ConditionInput, validate_inlet_temperatures
from .parametric_objectives import (
    DEFAULT_SOLID_DENSITY_KG_M3, DEFAULT_SOLID_MATERIAL_LABEL,
    core_solid_mass_kg, envelope_volume_m3, uses_plain_co2_geometry, validate_objective_degrees_of_freedom,
)
from .parametric_rounding import (
    ROUND_L_CELL_MM_STEP, ROUND_OUTER_DIM_M_STEP, ROUND_T_WALL_MM_STEP,
    _decimal_frac_in_bounds, _decimal_int_w_bounds, round_parametric_geometry,
)

PARAMETRIC_SPACE_FORMAT = 'parametric_v1'
LAYER1_PRESCREEN_VERSION = 'layer1_v1'
PRESCREEN_REJECTION_STAGES: tuple[str, ...] = ('bounds_cell_grid_mass_vol', 'speed', 'l1c_inlet_re', 'l1a_air_df', 'l1b_rounded')
_STAGE_TO_CODE = {stage: idx + 1 for idx, stage in enumerate(PRESCREEN_REJECTION_STAGES)}
ALL_PARAMETRIC_VARIABLES: tuple[str, ...] = ('L_dom_m', 'H_dom_m', 'Lz_m', 'L_cell_mm', 't_wall_mm', 'w_frac', 'in_ctr_frac', 'out_ctr_frac')
PORT_VARIABLES = frozenset({'w_frac', 'in_ctr_frac', 'out_ctr_frac'})
DEFAULT_MIN_CELLS_PER_AXIS = 4
DEFAULT_MIN_PORT_WIDTH_M = 0.005
_SHANGHAI_PORT_RATIOS = {'in_ctr_frac': 154.0 / 182.0, 'in_w_frac': 42.0 / 182.0, 'out_ctr_frac': 28.0 / 182.0, 'out_w_frac': 42.0 / 182.0}

def resolve_preparation_extrap_allow(base_config: ComputeConfig) -> bool:
    return bool(base_config.extrap.allow) or os.environ.get('TPMSHX_ALLOW_EXTRAP', '').lower() in ('1', 'true', 'yes')

def _inlet_re_bounds_by_fluid() -> dict[str, tuple[float, float]]:
    nu = load_model_parameters()['nu']
    return {**{k: (float(nu[f'{k}_re_range'][0]), float(nu[f'{k}_re_range'][1])) for k in ('air', 'water', 'sco2')},
            'co2': (float(co2_correlations.RE_RANGE[0]), float(co2_correlations.RE_RANGE[1]))}

def _co2_pr_bounds() -> tuple[float, float]:
    pr_b = co2_correlations.coefficients()['bounds']['Pr']
    return float(pr_b[0]), float(pr_b[1])

def _tpms_geom_info(tpms: str, l_cell: float, t_wall: float, uses_co2: bool) -> dict[str, Any]:
    return co2_correlations.geometry(tpms, l_cell, t_wall) if uses_co2 else tpms_geometry.compute_geometry(tpms, l_cell, t_wall)

def _inlet_props(cid: str, side: str, fcfg: Any, cache: Mapping[tuple[str, str], tuple[float, float, float | None]], *, need_pr: bool = False) -> tuple[float, float, float | None, bool]:
    if (cached := cache.get((cid, side))) is not None:
        return cached[0], cached[1], cached[2], True
    fm, T_in, P_in = fluid_props.get(fcfg.type), float(fcfg.T_in_K), float(fcfg.P_in_Pa)
    rho, mu = float(fm.rho(T_in, P_in)), float(fm.mu(T_in, P_in))
    pr = float(_native_properties.prandtl(mu, float(fm.cp(T_in, P_in)), float(fm.k(T_in, P_in)))) if (need_pr and fcfg.type == 'co2') else None
    return rho, mu, pr, False

def _resolve_df_callers(df_p: Any = None, df_q: Any = None) -> tuple[Any, Any]:
    if df_p is None:
        df_p = _native_df.pressure_caller(compressible=True) if _native_df.pressure is _native_df._UNPATCHED_PRESSURE else lambda *a, strict=False: _native_df.pressure(*a, compressible=True, strict=strict)
    if df_q is None:
        df_q = _native_df.quick_side_selection_caller() if _native_df.quick_side_selection is _native_df._UNPATCHED_QUICK_SIDE_SELECTION else _native_df.quick_side_selection
    return df_p, df_q

def _resolve_reynolds_caller(re_fn: Any = None) -> Any:
    return re_fn if re_fn is not None else (_native_properties.reynolds_caller() if _native_properties.reynolds is _native_properties._UNPATCHED_REYNOLDS else _native_properties.reynolds)

def _decimal_step_bounds(lo: float, hi: float, step: Decimal) -> tuple[int, int]:
    lo_d, hi_d = Decimal(str(float(lo))), Decimal(str(float(hi)))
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

def _check_finite(value: Any, name: str, *, mode: str = 'finite') -> float:
    reject_boolean(value)
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite real number, got {value!r}')
    val = float(value)
    if mode == 'pos' and val <= 0.0:
        raise ValueError(f'{name} must be positive, got {val}')
    if mode in ('unit', 'unit0') and (val < 0.0 or (mode == 'unit' and val <= 0.0) or val > 1.0):
        raise ValueError(f'{name} must be in {"[0, 1]" if mode == "unit0" else "(0, 1]"}, got {val}')
    return val

_finite_real = _check_finite
_positive_finite = lambda value, name: _check_finite(value, name, mode='pos')
_unit_fraction = lambda value, name, *, allow_zero=False: _check_finite(value, name, mode='unit0' if allow_zero else 'unit')

def normalize_parametric_port_template(port_template: str | Mapping[str, Any] = 'full_open') -> dict[str, Any]:
    if isinstance(port_template, str):
        kind = port_template.strip().lower()
        if kind not in ('full_open', 'shanghai_staggered'):
            raise ValueError(f'unsupported port_template: {port_template!r}')
        return {'kind': kind}
    if not isinstance(port_template, Mapping):
        raise ValueError('port_template must be a template name or mapping')
    kind = str(port_template.get('kind', 'partial_template')).strip().lower()
    if kind in ('full_open', 'shanghai_staggered'):
        if extra := set(port_template) - {'kind'}:
            raise ValueError(f'{kind} port_template does not accept extra keys: {sorted(extra)}')
        return {'kind': kind}
    if kind != 'partial_template':
        raise ValueError(f'unsupported port_template kind: {kind!r}')
    normalized: dict[str, Any] = {'kind': 'partial_template'}
    for side in ('side_A', 'side_B'):
        if (raw := port_template.get(side)) is None:
            continue
        if not isinstance(raw, Mapping):
            raise ValueError(f'port_template.{side} must be a mapping')
        spec: dict[str, Any] = {}
        if raw.get('dir') is not None:
            if type(raw['dir']) is not int or not 0 <= raw['dir'] <= 5:
                raise ValueError(f'port_template.{side}.dir must be an integer in 0..5')
            spec['dir'] = raw['dir']
        for end in ('in', 'out'):
            for ck, wk, req_pair, z_tag in ((f'{end}_ctr_frac', f'{end}_w_frac', False, ''), (f'{end}_z_ctr_frac', f'{end}_z_w_frac', True, 'z-')):
                if req_pair and ((ck in raw) != (wk in raw)):
                    raise ValueError(f'port_template.{side} must provide {ck} and {wk} together')
                if ck in raw:
                    spec[ck] = _unit_fraction(raw[ck], f'port_template.{side}.{ck}', allow_zero=True)
                if wk in raw:
                    spec[wk] = _unit_fraction(raw[wk], f'port_template.{side}.{wk}')
                if ck in spec and wk in spec:
                    lo, hi = spec[ck] - 0.5 * spec[wk], spec[ck] + 0.5 * spec[wk]
                    if lo < -1e-12 or hi > 1.0 + 1e-12:
                        raise ValueError(f'port_template.{side} {end} {z_tag}window {f"[{lo}, {hi}] " if not z_tag else ""}exceeds [0, 1]')
        normalized[side] = spec
    return normalized

def _cross_axis_indices(direction: int) -> tuple[int, int]:
    axis = direction // 2
    return (1, 2) if axis == 0 else (0, 2) if axis == 1 else (0, 1)

def _cross_spans(direction: int, L_dom: float, H_dom: float, Lz: float) -> tuple[float, float]:
    c1, c2 = _cross_axis_indices(direction)
    lengths = (L_dom, H_dom, Lz)
    return lengths[c1], lengths[c2]

def _resolve_port_fractions(
    arrangement: str, template: Mapping[str, Any], *, port_overrides: Mapping[str, float] | None = None,
) -> tuple[tuple[str, int, float, float, float, float, float, float, float, float],
           tuple[str, int, float, float, float, float, float, float, float, float]]:
    if arrangement not in ('cross', 'counter'):
        raise ValueError(f'unsupported arrangement: {arrangement!r}')
    kind = template['kind']
    if kind == 'shanghai_staggered' and arrangement != 'cross':
        raise ValueError('shanghai_staggered port_template requires cross arrangement')
    full_a = ('A', 0, 0.5, 1.0, 0.5, 1.0, 0.5, 1.0, 0.5, 1.0)
    full_b = ('B', 3 if arrangement == 'cross' else 1, 0.5, 1.0, 0.5, 1.0, 0.5, 1.0, 0.5, 1.0)
    if kind == 'shanghai_staggered':
        r = _SHANGHAI_PORT_RATIOS
        return full_a, ('B', 3, float(r['in_ctr_frac']), float(r['in_w_frac']),
                        float(r['out_ctr_frac']), float(r['out_w_frac']), 0.5, 1.0, 0.5, 1.0)
    if kind != 'partial_template':
        return full_a, full_b
    overrides = port_overrides or {}
    out = []
    for side_label, side_key, default_entry in (('A', 'side_A', full_a), ('B', 'side_B', full_b)):
        spec = dict(template.get(side_key) or {})
        if side_key == 'side_B':
            if 'w_frac' in overrides:
                spec['in_w_frac'] = spec['out_w_frac'] = overrides['w_frac']
            for k in ('in_ctr_frac', 'out_ctr_frac'):
                if k in overrides:
                    spec[k] = overrides[k]
        out.append(default_entry if not spec else (
            side_label, int(spec.get('dir', default_entry[1])),
            float(spec.get('in_ctr_frac', 0.5)), float(spec.get('in_w_frac', 1.0)),
            float(spec.get('out_ctr_frac', 0.5)), float(spec.get('out_w_frac', 1.0)),
            float(spec.get('in_z_ctr_frac', 0.5)), float(spec.get('in_z_w_frac', 1.0)),
            float(spec.get('out_z_ctr_frac', 0.5)), float(spec.get('out_z_w_frac', 1.0)),
        ))
    return out[0], out[1]

def _build_port_bcs(
    arrangement: str, L_dom: float, H_dom: float, Lz: float, template: Mapping[str, Any], *,
    port_overrides: Mapping[str, float] | None = None,
) -> tuple[PartialBCConfig, PartialBCConfig]:
    out = []
    for _, d, ic, iw, oc, ow, izc, izw, ozc, ozw in _resolve_port_fractions(arrangement, template, port_overrides=port_overrides):
        c1, c2 = _cross_spans(d, L_dom, H_dom, Lz)
        out.append(PartialBCConfig(dir=d, in_ctr=ic * c1, in_w=iw * c1, out_ctr=oc * c1, out_w=ow * c1,
                                   in_z_ctr=izc * c2, in_z_w=izw * c2, out_z_ctr=ozc * c2, out_z_w=ozw * c2))
    return out[0], out[1]

def _port_dict(bc: PartialBCConfig) -> dict[str, Any]:
    row: dict[str, Any] = {'dir': bc.dir, 'in_ctr': bc.in_ctr, 'in_w': bc.in_w, 'out_ctr': bc.out_ctr, 'out_w': bc.out_w}
    for key in ('in_z_ctr', 'in_z_w', 'out_z_ctr', 'out_z_w'):
        if (val := getattr(bc, key)) is not None:
            row[key] = val
    return row

def resolve_parametric_drag_basis(
    topology: str, df_mode: str, conditions: Sequence[ConditionInput],
    L_cell_range_mm: tuple[float, float], t_wall_range_mm: tuple[float, float], *, delta_levelset: float = 0.0,
) -> dict[str, Any]:
    if df_mode not in ('cfd_smooth', 'experimental'):
        raise ValueError(f'unsupported df_mode: {df_mode!r}')
    df_params = load_preparation_df_parameters()
    if df_mode == 'cfd_smooth':
        sides: dict[str, dict[str, Any]] = {}
        for side in ('A', 'B'):
            fluid = str(getattr(conditions[0][1], 'fluid_' + side).type)
            if fluid == 'co2':
                sk, sf = _native_df.co2_factors()
                sides[side] = {'mode': 'cfd_smooth', 'fluid': fluid, 'campaign': co2_correlations.APPLICATION_VERSION,
                               'scope': 'CO2-user-fixed', 'scale_K': float(sk), 'scale_F': float(sf), 'geometry_transfer_possible': False}
            else:
                sides[side] = {'mode': 'cfd_smooth', 'fluid': fluid, 'campaign': str(df_params['cfd_campaign']),
                               'scope': str(df_params['cfd_scope']), 'geometry_transfer_possible': False}
        return {'df_mode': 'cfd_smooth', 'topology': topology, 'consistent': True, 'sides': sides}

    if float(delta_levelset) != 0.0:
        raise ValueError('parametric_v1 experimental mode supports symmetric channels (delta_levelset == 0.0) only')
    l_lo, l_hi = float(L_cell_range_mm[0]), float(L_cell_range_mm[1])
    t_lo, t_hi = float(t_wall_range_mm[0]), float(t_wall_range_mm[1])
    hx_l, hx_t = (float(v) for v in df_params['hx']['geometry_mm'])
    probes = [(l_lo, t_lo), (l_lo, t_hi), (l_hi, t_lo), (l_hi, t_hi), (0.5 * (l_lo + l_hi), 0.5 * (t_lo + t_hi))]
    if l_lo <= hx_l <= l_hi and t_lo <= hx_t <= t_hi:
        probes.append((hx_l, hx_t))
    probes.extend(
        (float(sl), float(st))
        for sl in df_params['air_specimen']['L_nodes_mm']
        for st in df_params['air_specimen']['t_nodes_mm']
        if l_lo <= float(sl) <= l_hi and t_lo <= float(st) <= t_hi
    )
    fluid_pairs = list(dict.fromkeys((cfg.fluid_A.type, cfg.fluid_B.type) for _, cfg, _, _ in conditions))
    side_keys: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {'A': {}, 'B': {}}
    transfer_possible, unsupported = {'A': False, 'B': False}, []
    for l_mm, t_mm in dict.fromkeys(probes):
        for fluid_a, fluid_b in fluid_pairs:
            for side, fluid in (('A', fluid_a), ('B', fluid_b)):
                sel = _native_df.quick_side_selection(topology, fluid, l_mm, t_mm)
                if not sel['supported']:
                    unsupported.append(f'parametric_v1 experimental drag rule unsupported at {topology}({l_mm:g}/{t_mm:g}) side {side} ({fluid}): {sel["reason"]}')
                    continue
                camp, scope = str(sel['campaign']), str(sel['scope'])
                side_keys[side].setdefault(('experimental', camp, scope), {'mode': 'experimental', 'fluid': fluid, 'campaign': camp, 'scope': scope})
                if sel['geometry_transfer']:
                    transfer_possible[side] = True
    if mixed := [f'side {s} mixes drag rules [{", ".join(f"{c}/{sc}" for _, c, sc in side_keys[s])}]' for s in ('A', 'B') if len(side_keys[s]) > 1]:
        raise ValueError('parametric_v1 rejects parameter boxes that cross different real drag rules: ' + '; '.join(mixed))
    if unsupported:
        raise ValueError(unsupported[0])
    return {'df_mode': 'experimental', 'topology': topology, 'consistent': True,
            'sides': {s: {**next(iter(side_keys[s].values())), 'geometry_transfer_possible': transfer_possible[s]} for s in ('A', 'B')}}

def check_study_drag_basis_consistency(condition_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    merged, records, consistent, signatures = collect_per_side_drag_sources(condition_rows)
    return {'consistent': consistent, 'drag_sources': merged, 'records': records, 'signatures': signatures}

@dataclass(frozen=True)
class ParametricSpace:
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
        return bool(self.preparation_extrap_allow) if self.preparation_extrap_allow is not None else resolve_preparation_extrap_allow(self.base_config)
    @property
    def dim(self) -> int: return len(self.variables)
    @property
    def lower(self) -> np.ndarray: return np.asarray([p[0] for p in self.bounds], dtype=np.float64)
    @property
    def upper(self) -> np.ndarray: return np.asarray([p[1] for p in self.bounds], dtype=np.float64)
    @property
    def coarse_grid(self) -> tuple[int, int, int]: return (int(self.base_config.solver.Nx), int(self.base_config.solver.Ny), int(self.base_config.solver.Nz))
    @property
    def port_wall_refine(self) -> bool: return bool(self.base_config.flags.port_wall_refine)

    def layer1_prescreen_policy(self) -> dict[str, Any]:
        return {
            'version': LAYER1_PRESCREEN_VERSION, 'screen_rounded': bool(self.screen_rounded),
            'screen_air_1d_df': bool(self.screen_air_1d_df), 'air_1d_df_scope': 'all_air_sides',
            'screen_inlet_re': bool(self.screen_inlet_re), 'effective_preparation_extrap_allow': bool(self.effective_preparation_extrap_allow),
        }

    def _speed_window_used(self) -> str | None:
        return None if self.base_config.df_mode != 'experimental' else ('application_u_mps' if self.allow_df_speed_admission else 'runtime_u_mps')

    def _hx_side_windows(self, hx: Mapping[str, Any], sw: str, cfg: ComputeConfig) -> list[tuple[str, str, tuple[float, float] | None]]:
        tpms = self.base_config.geometry.tpms
        return [
            (s, f, (float(hx[sw][f][tpms][0]), float(hx[sw][f][tpms][1])) if (f in hx[sw] and tpms in hx[sw][f]) else None)
            for s, f in (('A', cfg.fluid_A.type), ('B', cfg.fluid_B.type)) if self.drag_basis['sides'][s]['scope'] == 'HX-effective'
        ]

    def base_parameters(self) -> dict[str, float]:
        g = self.base_config.geometry
        params = {'L_dom_m': float(g.L_dom_m), 'H_dom_m': float(g.H_dom_m), 'Lz_m': float(g.Lz_m), 'L_cell_mm': float(g.L_cell_mm), 't_wall_mm': float(g.t_wall_mm)}
        if self.port_template['kind'] == 'partial_template':
            sb = self.port_template.get('side_B') or {}
            params.update(w_frac=float(sb['in_w_frac'] if 'in_w_frac' in sb else sb.get('out_w_frac', 1.0)),
                          in_ctr_frac=float(sb.get('in_ctr_frac', 0.5)), out_ctr_frac=float(sb.get('out_ctr_frac', 0.5)))
        return params

    def decode_decision(self, x: Sequence[float] | np.ndarray) -> dict[str, float]:
        if isinstance(x, (str, bytes)):
            raise ValueError('decision vector must be a numeric sequence')
        arr = np.asarray(reject_boolean(x), dtype=np.float64)
        if arr.ndim != 1 or arr.size != self.dim:
            raise ValueError(f'decision vector must have length {self.dim}, got shape {arr.shape}')
        if not np.all(np.isfinite(arr)):
            raise ValueError('decision vector must contain finite numbers')
        return {**self.base_parameters(), **{name: float(val) for name, val in zip(self.variables, arr.tolist())}}

    def _port_overrides(self, params: Mapping[str, float]) -> dict[str, float]:
        return {k: float(params[k]) for k in ('w_frac', 'in_ctr_frac', 'out_ctr_frac') if k in self.variables and k in params}

    def _build_bcs_for_params(self, params: Mapping[str, float]) -> tuple[PartialBCConfig, PartialBCConfig]:
        return _build_port_bcs(self.arrangement, params['L_dom_m'], params['H_dom_m'], params['Lz_m'], self.port_template, port_overrides=self._port_overrides(params))

    def _coarse_grid_widths(self, lengths: tuple[float, float, float], ports: tuple[dict[str, Any], dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        counts, cells = self.coarse_grid, self.base_config.flags.fixed_port_x_cells
        if cells is not None:
            validate_fixed_port_grid(cells, nx=counts[0], is_3d=True, port_wall_refine=self.port_wall_refine)
            return build_fixed_port_grid(lengths, counts, ports, cells)
        if self.port_wall_refine:
            w = build_port_wall_grid(lengths, counts, ports)
            return w[0], w[1], w[2]
        return tuple(np.full(n, length / n, dtype=np.float64) for n, length in zip(counts, lengths))

    def build_condition_configs(self, x: Sequence[float] | np.ndarray) -> list[ConditionInput]:
        params = self.decode_decision(x)
        bc_a, bc_b = self._build_bcs_for_params(params)
        return [
            (cid, replace(cfg, geometry=replace(cfg.geometry, L_dom_m=params['L_dom_m'], H_dom_m=params['H_dom_m'], Lz_m=params['Lz_m'],
                                                L_cell_mm=params['L_cell_mm'], t_wall_mm=params['t_wall_mm'], delta_levelset=0.0),
                          bc_A=bc_a, bc_B=bc_b), ma, mb)
            for cid, cfg, ma, mb in self.conditions
        ]

    def _port_fraction_state(self, params: Mapping[str, float]):
        return _resolve_port_fractions(self.arrangement, self.port_template, port_overrides=self._port_overrides(params))

    def check_port_mask_degeneration(self, x_a: Sequence[float] | np.ndarray, x_b: Sequence[float] | np.ndarray) -> dict[str, Any]:
        ra, rb = self._check_raw_analytic_feasibility(x_a), self._check_raw_analytic_feasibility(x_b)
        sa, sb, sup_a, sup_b = ra['port_mask_signature'], rb['port_mask_signature'], ra['port_mask_support_signature'], rb['port_mask_support_signature']
        pa, pb = (self._port_fraction_state(r['params']) if r['params'] else None for r in (ra, rb))
        ports_differ, same_full = (pa is not None and pb is not None and pa != pb), (sa is not None and sb is not None and sa == sb)
        return {
            'degenerate': bool(ports_differ and same_full), 'ports_differ': ports_differ, 'same_full_mask': same_full,
            'same_support': sup_a is not None and sup_b is not None and sup_a == sup_b,
            'port_mask_signature_a': sa, 'port_mask_signature_b': sb, 'port_mask_support_a': sup_a, 'port_mask_support_b': sup_b,
        }

    def _air_scale_f(self, l_cell: float, t_wall: float, sf_cache: dict[tuple[float, float], float] | None = None, quick_sel_fn: Any = None) -> float:
        if self.base_config.df_mode != 'experimental':
            return 1.0
        qfn, tpms = quick_sel_fn or _native_df.quick_side_selection, self.base_config.geometry.tpms
        if sf_cache is None:
            return float(qfn(tpms, 'air', l_cell, t_wall)['scale_F'])
        if (val := sf_cache.get((l_cell, t_wall))) is None:
            val = sf_cache[(l_cell, t_wall)] = float(qfn(tpms, 'air', l_cell, t_wall)['scale_F'])
        return val

    def _air_df_specs(self, frac_a: tuple[Any, ...], frac_b: tuple[Any, ...], cap_ref: Mapping[str, Any] | None) -> list[tuple[str, str, int, int, int, float, float, float, float]]:
        specs, air_mu_ref, air_fm = [], (cap_ref.get('air_t_min_mu') or {}) if cap_ref is not None else {}, None
        for cid, cfg, ma, mb in self.conditions:
            T_min = min(float(cfg.fluid_A.T_in_K), float(cfg.fluid_B.T_in_K))
            for side, fcfg, entry, mdot in (('A', cfg.fluid_A, frac_a, float(ma)), ('B', cfg.fluid_B, frac_b, float(mb))):
                if fcfg.type != 'air':
                    continue
                d, P_in = int(entry[1]), float(fcfg.P_in_Pa)
                c1_idx, c2_idx = _cross_axis_indices(d)
                if (mu := air_mu_ref.get((cid, side))) is None:
                    air_fm = air_fm or fluid_props.get('air')
                    mu = float(air_fm.mu(T_min, P_in))
                specs.append((cid, side, d // 2, c1_idx, c2_idx, mdot, T_min, P_in, float(mu)))
        return specs

    def _raw_verdict(self, reasons: list[str], stage: str | None, **extra: Any) -> dict[str, Any]:
        return {
            'feasible': not reasons, 'reasons': list(dict.fromkeys(reasons)), 'rejection_stage': stage,
            'params': extra.get('params') or {}, 'envelope_volume_m3': extra.get('volume'),
            'core_mass_kg': extra.get('core_mass'), 'inlet_speeds_mps': extra.get('inlet_speeds') or {},
            'inlet_re': extra.get('inlet_re') or {}, 'air_1d_df': extra.get('air_1d_df') or {},
            'speed_window_used': extra.get('speed_window_used'),
            'speed_extrapolation_flags': list(dict.fromkeys(extra.get('speed_extrap_flags') or ())),
            'port_mask_spans': extra.get('port_mask_spans') or {},
            'port_mask_support_signature': extra.get('port_mask_support_sig'),
            'port_mask_signature': extra.get('port_mask_sig'), 'port_fraction_state': extra.get('port_fraction_state'),
        }

    def _is_near_ref_bounds(
        self, cid: str, cfg: ComputeConfig, u_map: Mapping[str, float], hx: Mapping[str, Any],
        u_tol: float, sw: str | None, re_bounds: Mapping[str, tuple[float, float]] | None,
        g_info: Mapping[str, Any] | None, props_ref: Mapping[tuple[str, str], tuple[float, float, float | None]],
    ) -> bool:
        if not (math.isfinite(u_map['A']) and math.isfinite(u_map['B'])):
            return True
        if sw is not None:
            for side, _, win in self._hx_side_windows(hx, sw, cfg):
                if win is None or abs(u_map[side] - (win[0] - u_tol)) <= 1e-5 * max(abs(win[0]), 1.0) or abs(u_map[side] - (win[1] + u_tol)) <= 1e-5 * max(abs(win[1]), 1.0):
                    return True
        if re_bounds is not None and g_info is not None:
            dh = float(g_info['D_h'])
            for side, fcfg in (('A', cfg.fluid_A), ('B', cfg.fluid_B)):
                try:
                    rho_c, mu_c, _, _ = _inlet_props(cid, side, fcfg, props_ref)
                except (ValueError, _native_properties.StateError):
                    return True
                re_c, (lo_r, hi_r) = rho_c * u_map[side] * dh / mu_c, re_bounds[fcfg.type]
                if abs(re_c - lo_r) <= 1e-5 * max(lo_r, 1.0) or abs(re_c - hi_r) <= 1e-5 * max(hi_r, 1.0):
                    return True
        return False

    def _check_raw_analytic_feasibility(
        self, x: Sequence[float] | np.ndarray, *, observed_port_masks: Sequence[tuple[Any, Any]] | None = None,
        capacity_reference: Mapping[str, Any] | None = None, sf_cache: dict[tuple[float, float], float] | None = None,
        df_cache: dict[tuple[float, float, float, float, float, float, float], bool] | None = None,
    ) -> dict[str, Any]:
        reasons, stage, speed_extrap = [], None, []
        inlet_speeds, inlet_re, air_1d_df, port_mask_spans = {}, {}, {}, {}
        port_mask_sig = port_mask_support_sig = port_fraction_state = None
        speed_window = self._speed_window_used()
        try:
            arr = np.asarray(reject_boolean(x), dtype=np.float64)
        except (TypeError, ValueError) as exc:
            return self._raw_verdict([f'invalid_decision_vector: {exc}'], 'bounds_cell_grid_mass_vol', speed_window_used=speed_window)
        if arr.ndim != 1 or arr.size != self.dim or not np.all(np.isfinite(arr)):
            return self._raw_verdict([f'decision vector must have {self.dim} finite values'], 'bounds_cell_grid_mass_vol', speed_window_used=speed_window)

        for val, (name, (lo, hi)) in zip(arr.tolist(), zip(self.variables, self.bounds)):
            if val < lo or val > hi:
                reasons.append(f'out_of_bounds:{name}={val:g} not in [{lo:g}, {hi:g}]')

        params, df_params = self.decode_decision(arr), load_preparation_df_parameters()
        l_nodes, t_nodes = df_params['domain']['L_nodes_mm'], df_params['domain']['t_nodes_mm']
        l_cell, t_wall = params['L_cell_mm'], params['t_wall_mm']
        l_ok, t_ok = (float(l_nodes[0]) <= l_cell <= float(l_nodes[-1])), (float(t_nodes[0]) <= t_wall <= float(t_nodes[-1]))
        if not l_ok:
            reasons.append(f'cell_out_of_cfd_domain:L_cell_mm={l_cell:g}')
        if not t_ok:
            reasons.append(f'cell_out_of_cfd_domain:t_wall_mm={t_wall:g}')

        cell_m, dims_positive = l_cell * 1e-3, True
        for ax in ('L_dom_m', 'H_dom_m', 'Lz_m'):
            length = params[ax]
            if length <= 0.0:
                dims_positive = False
                reasons.append(f'nonpositive_dimension:{ax}={length:g}')
            elif cell_m > 0.0 and length / cell_m < self.min_cells_per_axis - 1e-12:
                reasons.append(f'below_min_cells_per_axis:{ax}={length:g}m ({length / cell_m:.2f} < {self.min_cells_per_axis} cells)')

        bc_a = bc_b = None
        port_face_valid = False
        if dims_positive:
            try:
                bc_a, bc_b = self._build_bcs_for_params(params)
            except ValueError as exc:
                reasons.append(f'invalid_ports:{exc}')
            else:
                port_face_valid, port_fraction_state = True, self._port_fraction_state(params)
                for sname, bc in (('A', bc_a), ('B', bc_b)):
                    c1, c2 = _cross_spans(bc.dir, params['L_dom_m'], params['H_dom_m'], params['Lz_m'])
                    for end in ('in', 'out'):
                        for ctr, width, span, is_z in ((float(getattr(bc, f'{end}_ctr')), float(getattr(bc, f'{end}_w')), c1, False),
                                                       (getattr(bc, f'{end}_z_ctr'), getattr(bc, f'{end}_z_w'), c2, True)):
                            if ctr is None or width is None:
                                continue
                            ctr_f, w_f = float(ctr), float(width)
                            lo_e, hi_e = ctr_f - 0.5 * w_f, ctr_f + 0.5 * w_f
                            if w_f <= 0.0 or lo_e < -1e-12 * span or hi_e > span * (1.0 + 1e-12):
                                port_face_valid = False
                                reasons.append(f'port_z_out_of_face:{sname}_{end}' if is_z else f'port_out_of_face:{sname}_{end}[{lo_e:g},{hi_e:g}] vs [0,{span:g}]')
                            if w_f < span * (1.0 - 1e-9) and w_f < self.min_port_width_m - 1e-12:
                                reasons.append(f'{"port_z_below_min_width" if is_z else "port_below_min_width"}:{sname}_{end}_{"z_w" if is_z else "w"}={w_f:g}m < {self.min_port_width_m:g}m')

        if port_face_valid and bc_a is not None and bc_b is not None:
            lengths, ports = (params['L_dom_m'], params['H_dom_m'], params['Lz_m']), (_port_dict(bc_a), _port_dict(bc_b))
            try:
                widths = self._coarse_grid_widths(lengths, ports)
            except ValueError as exc:
                reasons.append(f'coarse_grid_invalid:{exc}')
            else:
                support_parts, full_parts = [], []
                for sname, pdict in (('A', ports[0]), ('B', ports[1])):
                    c1_ax, c2_ax = _cross_axis_indices(int(pdict['dir']))
                    dc1, dc2 = widths[c1_ax], widths[c2_ax]
                    try:
                        in_mask, out_mask = _native_grid.partial_masks(pdict, dc1, dc2, len(dc2))
                    except ValueError as exc:
                        reasons.append(f'discrete_port_mask_empty:{sname}:{exc}')
                        continue
                    (in_c1, in_c2), (out_c1, out_c2) = ((tuple(int(i) for i in np.flatnonzero(np.any(m > 0.0, axis=1))),
                                                         tuple(int(i) for i in np.flatnonzero(np.any(m > 0.0, axis=0)))) for m in (in_mask, out_mask))
                    port_mask_spans[sname] = {'inlet_cells': len(in_c1), 'outlet_cells': len(out_c1), 'inlet_cross1_cells': len(in_c1),
                                              'inlet_cross2_cells': len(in_c2), 'outlet_cross1_cells': len(out_c1), 'outlet_cross2_cells': len(out_c2)}
                    support_parts.append((sname, (in_c1, in_c2), (out_c1, out_c2)))
                    full_parts.append((sname, in_mask.shape, tuple(float(v).hex() for v in in_mask.ravel()),
                                       out_mask.shape, tuple(float(v).hex() for v in out_mask.ravel())))
                    for tag, sp in (('inlet_cross1', in_c1), ('inlet_cross2', in_c2), ('outlet_cross1', out_c1), ('outlet_cross2', out_c2)):
                        if len(sp) < 2:
                            reasons.append(f'discrete_port_span_lt2:{sname}_{tag}({len(sp)} < 2)')
                if len(support_parts) == 2:
                    port_mask_support_sig = tuple(support_parts)
                    if self.base_config.flags.fixed_port_x_cells is not None:
                        full_parts.append(('dx', tuple(float(v).hex() for v in widths[0])))
                    port_mask_sig = tuple(full_parts)
                    if observed_port_masks and port_fraction_state is not None and any(pf != port_fraction_state and ps == port_mask_sig for pf, ps in observed_port_masks):
                        reasons.append('port_mask_degenerate:distinct_port_fractions_share_identical_mask')

        volume = core_mass = None
        tpms = self.base_config.geometry.tpms
        uses_co2 = uses_plain_co2_geometry(self.base_config.fluid_A.type, self.base_config.fluid_B.type)
        if dims_positive:
            volume = envelope_volume_m3(params['L_dom_m'], params['H_dom_m'], params['Lz_m'])
            if self.V_max_m3 is not None and volume > self.V_max_m3:
                reasons.append(f'exceeds_V_max_m3:{volume:g} > {self.V_max_m3:g}')
            if l_ok and t_ok:
                core_mass = core_solid_mass_kg(tpms, l_cell, t_wall, params['L_dom_m'], params['H_dom_m'], params['Lz_m'],
                                               solid_density_kg_m3=self.solid_density_kg_m3, uses_co2=uses_co2, material_label=self.material_label)['core_mass_kg']
                if self.M_max_kg is not None and core_mass > self.M_max_kg:
                    reasons.append(f'exceeds_M_max_kg:{core_mass:g} > {self.M_max_kg:g}')
        if reasons:
            stage = 'bounds_cell_grid_mass_vol'

        cond_configs, g_info = None, None
        inlet_props_ref = (capacity_reference.get('inlet_props') or {}) if capacity_reference is not None else {}
        if not reasons:
            hx, u_tol, cond_configs, ref_scale = df_params['hx'], float(df_params['hx']['velocity_absolute_tolerance_mps']), self.build_condition_configs(arr), None
            if capacity_reference is not None and bc_a is not None and bc_b is not None:
                g_info = _tpms_geom_info(tpms, l_cell, t_wall, bool(capacity_reference['uses_co2']))
                eps_r = float(g_info['epsilon']) / float(capacity_reference['epsilon'])
                ref_scale = {sk: eps_r * (float(bck.in_w) * (float(bck.in_z_w) if bck.in_z_w is not None else _cross_spans(bck.dir, params['L_dom_m'], params['H_dom_m'], params['Lz_m'])[1])) / float(capacity_reference['inlet_areas'][sk]) for sk, bck in (('A', bc_a), ('B', bc_b))}
            re_bounds_cache = _inlet_re_bounds_by_fluid() if (ref_scale is not None and self.screen_inlet_re and not self.effective_preparation_extrap_allow) else None
            for cid, cfg, mdot_a, mdot_b in cond_configs:
                used_exact = True
                if ref_scale is not None and cid in capacity_reference['capacities']:
                    cap_a, cap_b = float(capacity_reference['capacities'][cid]['A']) * ref_scale['A'], float(capacity_reference['capacities'][cid]['B']) * ref_scale['B']
                    u_a, u_b = (float(mdot_a) / cap_a if cap_a > 0.0 else math.nan), (float(mdot_b) / cap_b if cap_b > 0.0 else math.nan)
                    used_exact = self._is_near_ref_bounds(cid, cfg, {'A': u_a, 'B': u_b}, hx, u_tol, speed_window, re_bounds_cache, g_info, inlet_props_ref)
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
                    u_a, u_b = float(mdot_a) / cap_a, float(mdot_b) / cap_b
                inlet_speeds[cid] = {'A': u_a, 'B': u_b}
                if speed_window is not None:
                    for side, fluid, win in self._hx_side_windows(hx, speed_window, cfg):
                        if win is None:
                            reasons.append(f'{cid}:{side}:unsupported_experimental_speed_window({fluid}/{tpms})')
                            continue
                        uv = inlet_speeds[cid][side]
                        if uv < win[0] - u_tol or uv > win[1] + u_tol:
                            reasons.append(f'{cid}:{side}:inlet_u_outside_{speed_window}({uv:.6g} not in [{win[0]:.6g}, {win[1]:.6g}])')
                        elif self.allow_df_speed_admission:
                            rt_lo, rt_hi = (float(v) for v in hx['runtime_u_mps'][fluid][tpms])
                            if uv < rt_lo - u_tol or uv > rt_hi + u_tol:
                                speed_extrap.append(f'{cid}:{side}:df_velocity_extrapolated')
            if reasons:
                stage = 'speed'

        if not reasons and g_info is None and ((self.screen_inlet_re and not self.effective_preparation_extrap_allow) or self.screen_air_1d_df):
            g_info = _tpms_geom_info(tpms, l_cell, t_wall, uses_co2)

        if not reasons and self.screen_inlet_re and not self.effective_preparation_extrap_allow:
            assert cond_configs is not None and g_info is not None
            dh, re_ranges, co2_pr_bounds = float(g_info['D_h']), _inlet_re_bounds_by_fluid(), None
            for cid, cfg, _, _ in cond_configs:
                inlet_re[cid] = {}
                for side, fcfg in (('A', cfg.fluid_A), ('B', cfg.fluid_B)):
                    ftype, u_in = fcfg.type, float(inlet_speeds[cid][side])
                    try:
                        rho, mu, pr_cached, from_cache = _inlet_props(cid, side, fcfg, inlet_props_ref)
                        re_val = float(rho * u_in * dh / mu) if from_cache else float(_native_properties.reynolds(rho, u_in, dh, mu))
                    except (ValueError, _native_properties.StateError) as exc:
                        reasons.append(f'{cid}:{side}:inlet_re_property_error:{exc}')
                        continue
                    inlet_re[cid][side] = re_val
                    lo_re, hi_re = re_ranges[ftype]
                    if not (lo_re <= re_val <= hi_re):
                        reasons.append(f'{cid}:{side}:inlet_re_outside_window({re_val:.6g} not in [{lo_re:g}, {hi_re:g}])')
                    if ftype == 'co2':
                        co2_pr_bounds = co2_pr_bounds or _co2_pr_bounds()
                        if pr_cached is not None:
                            pr_val = pr_cached
                        else:
                            fm, T_in, P_in = fluid_props.get(ftype), float(fcfg.T_in_K), float(fcfg.P_in_Pa)
                            try:
                                pr_val = float(_native_properties.prandtl(mu, float(fm.cp(T_in, P_in)), float(fm.k(T_in, P_in))))
                            except (ValueError, _native_properties.StateError) as exc:
                                reasons.append(f'{cid}:{side}:co2_inlet_pr_property_error:{exc}')
                                continue
                        if not (co2_pr_bounds[0] <= pr_val <= co2_pr_bounds[1]):
                            reasons.append(f'{cid}:{side}:co2_inlet_pr_outside_window({pr_val:.6g} not in [{co2_pr_bounds[0]:g}, {co2_pr_bounds[1]:g}])')
            if reasons:
                stage = 'l1c_inlet_re'

        if not reasons and self.screen_air_1d_df:
            assert g_info is not None
            eps_side, sF_air = 0.5 * float(g_info['epsilon']), self._air_scale_f(l_cell, t_wall, sf_cache=sf_cache)
            lengths = (params['L_dom_m'], params['H_dom_m'], params['Lz_m'])
            frac_a, frac_b = _resolve_port_fractions(self.arrangement, self.port_template)
            for cid, side, axis, c1_idx, c2_idx, mdot, T_min, P_in, mu in self._air_df_specs(frac_a, frac_b, capacity_reference):
                L_flow, A_face = lengths[axis], lengths[c1_idx] * lengths[c2_idx]
                df_k = (l_cell, t_wall, L_flow, A_face, mdot, T_min, P_in)
                if df_cache is not None and df_k in df_cache:
                    if df_cache[df_k]:
                        reasons.append(f'{cid}:{side}:air_1d_pressure_collapse_risk(no_positive_outlet)')
                    continue
                G = mdot / (eps_side * A_face)
                dp, out_sq, no_pos = _native_df.pressure(tpms, l_cell, t_wall, sF_air * G, T_min, P_in, mu, L_flow / sF_air, compressible=True, strict=False)
                if df_cache is not None:
                    df_cache[df_k] = bool(no_pos)
                out_sq_ratio = float(out_sq) / (P_in * P_in)
                air_1d_df[f'{cid}.{side}'] = {'G_kg_m2_s': G, 'L_flow_m': L_flow, 'scale_F': sF_air, 'P_in_Pa': P_in, 'T_min_K': T_min,
                                              'outlet_squared_ratio': out_sq_ratio, 'dp_1d_over_Pin': float(dp) / P_in, 'no_positive_outlet': bool(no_pos)}
                if no_pos:
                    reasons.append(f'{cid}:{side}:air_1d_pressure_collapse_risk(no_positive_outlet,out_sq_ratio={out_sq_ratio:.6g},G={G:.6g},L={L_flow:.6g},sF={sF_air:.6g})')
            if reasons:
                stage = 'l1a_air_df'

        return self._raw_verdict(reasons, stage, params=params, volume=volume, core_mass=core_mass, inlet_speeds=inlet_speeds,
                                 inlet_re=inlet_re, air_1d_df=air_1d_df, speed_window_used=speed_window, speed_extrap_flags=speed_extrap,
                                 port_mask_spans=port_mask_spans, port_mask_support_sig=port_mask_support_sig,
                                 port_mask_sig=port_mask_sig, port_fraction_state=port_fraction_state)

    @staticmethod
    def _round_fail(raw: dict[str, Any], rx: list[float] | None, reasons: Sequence[str], *, raw_stage: str | None = None, top: Sequence[str] | None = None) -> dict[str, Any]:
        return {**raw, 'feasible': False, 'reasons': list(dict.fromkeys(reasons if top is None else top)),
                'rejection_stage': 'l1b_rounded',
                'rounded_check': {'ok': False, 'rounded_x_decision': rx, 'reasons': list(reasons), 'raw_rejection_stage': raw_stage}}

    def check_analytic_feasibility(self, x: Sequence[float] | np.ndarray, *, observed_port_masks: Sequence[tuple[Any, Any]] | None = None) -> dict[str, Any]:
        raw = self._check_raw_analytic_feasibility(x, observed_port_masks=observed_port_masks)
        if not raw['feasible'] or not self.screen_rounded:
            raw['rounded_check'] = None
            return raw
        rx, rtpl, _, ok, rnd_reasons = round_parametric_geometry(self, x)
        if not ok or rx is None or rtpl is None:
            return self._round_fail(raw, None, rnd_reasons)
        try:
            norm_tpl = normalize_parametric_port_template(rtpl)
        except ValueError as exc:
            return self._round_fail(raw, rx, [f'rounding_port_template_invalid:{exc}'])
        rv = (self if norm_tpl == self.port_template else replace(self, port_template=norm_tpl))._check_raw_analytic_feasibility(rx, observed_port_masks=None)
        if not rv['feasible']:
            return self._round_fail(raw, rx, rv['reasons'], raw_stage=rv['rejection_stage'], top=[f'rounded_screen:{r}' for r in rv['reasons']])
        raw['rounded_check'] = {'ok': True, 'rounded_x_decision': rx, 'reasons': [], 'air_1d_df': rv['air_1d_df']}
        return raw

    def build_capacity_reference(self) -> dict[str, Any] | None:
        base = self.base_parameters()
        probes = (0.5 * (self.lower + self.upper), np.clip(np.asarray([base[v] for v in self.variables], dtype=np.float64), self.lower, self.upper))
        uses_co2 = uses_plain_co2_geometry(self.base_config.fluid_A.type, self.base_config.fluid_B.type)
        for probe in probes:
            params = self.decode_decision(probe)
            try:
                bc_a, bc_b = self._build_bcs_for_params(params)
                caps_by_cid = {}
                for cid, cfg, _, _ in self.build_condition_configs(probe):
                    caps = prepare_inlet_mass_capacities(cfg)
                    ca, cb = float(caps['A']), float(caps['B'])
                    if not (math.isfinite(ca) and ca > 0.0 and math.isfinite(cb) and cb > 0.0):
                        raise ValueError('nonpositive reference capacity')
                    caps_by_cid[cid] = {'A': ca, 'B': cb}
            except ValueError:
                continue
            g_ref = _tpms_geom_info(self.base_config.geometry.tpms, params['L_cell_mm'], params['t_wall_mm'], uses_co2)
            eps_ref, dh_ref = float(g_ref['epsilon']), float(g_ref['D_h'])
            area_ref = {s: float(bc.in_w) * (float(bc.in_z_w) if bc.in_z_w is not None else _cross_spans(bc.dir, params['L_dom_m'], params['H_dom_m'], params['Lz_m'])[1]) for s, bc in (('A', bc_a), ('B', bc_b))}
            if not (eps_ref > 0.0 and dh_ref > 0.0 and area_ref['A'] > 0.0 and area_ref['B'] > 0.0):
                continue
            inlet_props_cache, air_mu_cache, air_fm = {}, {}, fluid_props.get('air')
            for cid, cfg, _, _ in self.conditions:
                T_min = min(float(cfg.fluid_A.T_in_K), float(cfg.fluid_B.T_in_K))
                for side, fcfg in (('A', cfg.fluid_A), ('B', cfg.fluid_B)):
                    try:
                        rho_v, mu_v, pr_v, _ = _inlet_props(cid, side, fcfg, {}, need_pr=True)
                        inlet_props_cache[(cid, side)] = (rho_v, mu_v, pr_v)
                        if fcfg.type == 'air':
                            air_mu_cache[(cid, side)] = float(air_fm.mu(T_min, float(fcfg.P_in_Pa)))
                    except (ValueError, _native_properties.StateError):
                        pass
            return {'capacities': caps_by_cid, 'epsilon': eps_ref, 'D_h': dh_ref, 'inlet_areas': area_ref,
                    'uses_co2': uses_co2, 'inlet_props': inlet_props_cache, 'air_t_min_mu': air_mu_cache}
        return None

    def _run_exact_fallback(
        self, arr: np.ndarray, indices: np.ndarray, feasible: np.ndarray, stage_code: np.ndarray,
        default_code: int, observed_port_masks: Sequence[tuple[Any, Any]] | None, resolved: np.ndarray | None = None,
    ) -> int:
        for i in indices:
            if resolved is not None:
                resolved[i] = True
            v = self._check_raw_analytic_feasibility(arr[i], observed_port_masks=observed_port_masks)
            feasible[i] = bool(v['feasible'])
            if not feasible[i]:
                stage_code[i] = np.int8(_STAGE_TO_CODE.get(str(v.get('rejection_stage')), default_code))
        return int(indices.size)

    def _screen_raw_candidates_with_stages(
        self, arr: np.ndarray, *, capacity_reference: Mapping[str, Any] | None = None,
        observed_port_masks: Sequence[tuple[Any, Any]] | None = None,
        df_pressure_fn: Any = None, df_quick_sel_fn: Any = None, reynolds_fn: Any = None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        n = arr.shape[0]
        if n == 0:
            return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int8), 0
        if capacity_reference is None:
            capacity_reference = self.build_capacity_reference()

        lower, upper = self.lower, self.upper
        feasible = np.all(np.isfinite(arr), axis=1) & np.all((arr >= lower) & (arr <= upper), axis=1)
        stage_code = np.where(feasible, np.int8(0), np.int8(1))
        if not np.any(feasible):
            return feasible, stage_code, 0
        if capacity_reference is None:
            return feasible, stage_code, self._run_exact_fallback(arr, np.flatnonzero(feasible), feasible, stage_code, 1, observed_port_masks)

        needs_exact, base = np.zeros(n, dtype=bool), self.base_parameters()
        idx_map = {name: i for i, name in enumerate(self.variables)}
        col = lambda name: arr[:, idx_map[name]] if name in idx_map else np.full(n, float(base[name]), dtype=np.float64)

        def _reject(mask_fail: np.ndarray, code: int) -> None:
            newly = feasible & mask_fail
            feasible[newly], stage_code[newly] = False, np.int8(code)

        l_dom, h_dom, lz, l_cell, t_wall = col('L_dom_m'), col('H_dom_m'), col('Lz_m'), col('L_cell_mm'), col('t_wall_mm')
        df_params = load_preparation_df_parameters()
        l_nodes, t_nodes = df_params['domain']['L_nodes_mm'], df_params['domain']['t_nodes_mm']
        _reject(~((l_cell >= float(l_nodes[0])) & (l_cell <= float(l_nodes[-1])) & (t_wall >= float(t_nodes[0])) & (t_wall <= float(t_nodes[-1])) & (l_dom > 0.0) & (h_dom > 0.0) & (lz > 0.0)), 1)
        cell_m, min_cells = l_cell * 1e-3, float(self.min_cells_per_axis)
        for length in (l_dom, h_dom, lz):
            ratio = np.where(cell_m > 0.0, length / cell_m, 0.0)
            _reject(ratio < min_cells - 1e-12, 1)
            needs_exact |= feasible & (np.abs(ratio - min_cells) <= 1e-6 * max(min_cells, 1.0))

        frac_a, frac_b = _resolve_port_fractions(self.arrangement, self.port_template)
        lengths_tuple, inlet_areas = (l_dom, h_dom, lz), {}
        fixed_cells = self.base_config.flags.fixed_port_x_cells
        if observed_port_masks and (set(self.variables) & PORT_VARIABLES) and fixed_cells is None:
            needs_exact |= feasible

        partial_sides = 0
        for side_label, entry in (('A', frac_a), ('B', frac_b)):
            c1_idx, c2_idx = _cross_axis_indices(int(entry[1]))
            c1, c2, is_b = lengths_tuple[c1_idx], lengths_tuple[c2_idx], side_label == 'B'
            in_ctr_f = col('in_ctr_frac') if (is_b and 'in_ctr_frac' in idx_map) else np.full(n, entry[2])
            in_w_f = col('w_frac') if (is_b and 'w_frac' in idx_map) else np.full(n, entry[3])
            out_ctr_f = col('out_ctr_frac') if (is_b and 'out_ctr_frac' in idx_map) else np.full(n, entry[4])
            out_w_f = col('w_frac') if (is_b and 'w_frac' in idx_map) else np.full(n, entry[5])
            in_z_ctr_f, in_z_w_f, out_z_ctr_f, out_z_w_f = (np.full(n, entry[k]) for k in (6, 7, 8, 9))
            for span, pairs, track in ((c1, ((in_ctr_f, in_w_f), (out_ctr_f, out_w_f)), True), (c2, ((in_z_ctr_f, in_z_w_f), (out_z_ctr_f, out_z_w_f)), False)):
                for ctr_f, w_f in pairs:
                    w_m, lo_e, hi_e = w_f * span, (ctr_f - 0.5 * w_f) * span, (ctr_f + 0.5 * w_f) * span
                    _reject(~((w_m > 0.0) & (lo_e >= -1e-12 * span) & (hi_e <= span * (1.0 + 1e-12))), 1)
                    is_p = w_m < span * (1.0 - 1e-9)
                    _reject(is_p & (w_m < self.min_port_width_m - 1e-12), 1)
                    if track:
                        needs_exact |= feasible & is_p & (np.abs(w_m - self.min_port_width_m) <= 1e-6 * self.min_port_width_m)
            inlet_areas[side_label] = (in_w_f * c1) * (in_z_w_f * c2)
            if fixed_cells is not None:
                if np.any((in_z_w_f < 1.0 - 1e-9) | (out_z_w_f < 1.0 - 1e-9)):
                    needs_exact |= feasible
                elif np.any((in_w_f < 1.0 - 1e-9) | (out_w_f < 1.0 - 1e-9)):
                    partial_sides += 1
                    if c1_idx != 0 or partial_sides > 1:
                        needs_exact |= feasible
                    else:
                        in_lo, in_hi = in_ctr_f - 0.5 * in_w_f, in_ctr_f + 0.5 * in_w_f
                        out_lo, out_hi = out_ctr_f - 0.5 * out_w_f, out_ctr_f + 0.5 * out_w_f
                        in_first = in_lo <= out_lo
                        left_lo, left_hi = np.minimum(in_lo, out_lo), np.where(in_first, in_hi, out_hi)
                        right_lo, right_hi = np.where(in_first, out_lo, in_lo), np.where(in_first, out_hi, in_hi)
                        min_seg = np.minimum.reduce((left_lo, left_hi - left_lo, right_lo - left_hi, right_hi - right_lo, 1.0 - right_hi))
                        _reject(min_seg <= 0.001 - 1e-6, 1)
                        needs_exact |= feasible & (min_seg <= 0.001 + 1e-4)

        has_partial_port = self.port_template['kind'] in ('partial_template', 'shanghai_staggered')
        if (fixed_cells is not None and partial_sides != 1) or (fixed_cells is None and (self.port_wall_refine or has_partial_port)):
            needs_exact |= feasible

        volume = l_dom * h_dom * lz
        if self.V_max_m3 is not None:
            v_lim = float(self.V_max_m3)
            _reject(volume > v_lim * (1.0 + 1e-6), 1)
            needs_exact |= feasible & (np.abs(volume - v_lim) <= 1e-6 * v_lim)

        surv_idx = np.flatnonzero(feasible)
        if surv_idx.size == 0:
            return feasible, stage_code, 0

        eps_ref, dh_ref = float(capacity_reference['epsilon']), float(capacity_reference.get('D_h', 0.0))
        uses_co2, cell_varies = bool(capacity_reference['uses_co2']), ('L_cell_mm' in idx_map) or ('t_wall_mm' in idx_map)
        tpms = self.base_config.geometry.tpms
        if not cell_varies:
            if dh_ref <= 0.0:
                dh_ref = float(_tpms_geom_info(tpms, float(base['L_cell_mm']), float(base['t_wall_mm']), uses_co2)['D_h'])
            eps_surv, dh_surv = np.full(surv_idx.size, eps_ref, dtype=np.float64), np.full(surv_idx.size, dh_ref, dtype=np.float64)
        elif uses_co2:
            g_list = [co2_correlations.geometry(tpms, float(l_cell[i]), float(t_wall[i])) for i in surv_idx]
            eps_surv, dh_surv = np.asarray([float(g['epsilon']) for g in g_list], dtype=np.float64), np.asarray([float(g['D_h']) for g in g_list], dtype=np.float64)
        else:
            gf = tpms_geometry.compute_geometry_fields(tpms, l_cell[surv_idx], t_wall[surv_idx])
            eps_surv, dh_surv = np.asarray(gf['epsilon'], dtype=np.float64), np.asarray(gf['D_h'], dtype=np.float64)

        if self.M_max_kg is not None:
            m_lim = float(self.M_max_kg)
            mass_s = self.solid_density_kg_m3 * volume[surv_idx] * (1.0 - eps_surv)
            bad_m = mass_s > m_lim * (1.0 + 1e-6)
            feasible[surv_idx[bad_m]], stage_code[surv_idx[bad_m]] = False, np.int8(1)
            needs_exact[surv_idx[(~bad_m) & (np.abs(mass_s - m_lim) <= 1e-6 * m_lim)]] = True

        caps_ref, area_ref, eps_ratio = capacity_reference['capacities'], capacity_reference['inlet_areas'], eps_surv / eps_ref
        u_by_cid_side = {
            (cid, side): mdot / (float(caps_ref[cid][side]) * eps_ratio * (inlet_areas[side][surv_idx] / float(area_ref[side])))
            for cid, _, ma, mb in self.conditions for side, mdot in (('A', float(ma)), ('B', float(mb)))
        }

        if (sw := self._speed_window_used()) is not None:
            hx = df_params['hx']
            u_tol = float(hx['velocity_absolute_tolerance_mps'])
            for cid, cfg, _, _ in self.conditions:
                for side, _, win in self._hx_side_windows(hx, sw, cfg):
                    if win is None:
                        bad_idx = surv_idx[feasible[surv_idx]]
                        feasible[bad_idx], stage_code[bad_idx] = False, np.int8(2)
                        break
                    u_s, margin = u_by_cid_side[(cid, side)], 1e-6 * max(abs(win[0]), abs(win[1]), 1.0)
                    bad_u = feasible[surv_idx] & ((u_s < win[0] - u_tol - margin) | (u_s > win[1] + u_tol + margin))
                    near_u = feasible[surv_idx] & (~bad_u) & ((u_s <= win[0] - u_tol + margin) | (u_s >= win[1] + u_tol - margin))
                    feasible[surv_idx[bad_u]], stage_code[surv_idx[bad_u]] = False, np.int8(2)
                    needs_exact[surv_idx[near_u]] = True

        resolved = np.zeros(n, dtype=bool)
        scalar_count = self._run_exact_fallback(arr, np.flatnonzero(feasible & needs_exact), feasible, stage_code, 1, observed_port_masks, resolved)

        if self.screen_inlet_re and not self.effective_preparation_extrap_allow:
            active_pos = np.flatnonzero(feasible[surv_idx] & (~resolved[surv_idx]))
            if active_pos.size > 0:
                re_ranges, co2_pr_bounds = _inlet_re_bounds_by_fluid(), None
                needs_exact_l1c, inlet_props_ref = np.zeros(n, dtype=bool), capacity_reference.get('inlet_props') or {}
                reynolds_fn = _resolve_reynolds_caller(reynolds_fn)
                for cid, cfg, _, _ in self.conditions:
                    if active_pos.size == 0:
                        break
                    for side, fcfg in (('A', cfg.fluid_A), ('B', cfg.fluid_B)):
                        active_pos = np.flatnonzero(feasible[surv_idx] & (~resolved[surv_idx]))
                        if active_pos.size == 0:
                            break
                        try:
                            rho, mu, pr_val, _ = _inlet_props(cid, side, fcfg, inlet_props_ref, need_pr=True)
                        except (ValueError, _native_properties.StateError):
                            needs_exact_l1c[surv_idx[active_pos]] = True
                            continue
                        if fcfg.type == 'co2' and pr_val is not None:
                            co2_pr_bounds = co2_pr_bounds or _co2_pr_bounds()
                            if not (co2_pr_bounds[0] <= pr_val <= co2_pr_bounds[1]):
                                bad_idx = surv_idx[active_pos]
                                feasible[bad_idx], stage_code[bad_idx] = False, np.int8(3)
                                continue
                        re_act = np.asarray(reynolds_fn(rho, u_by_cid_side[(cid, side)][active_pos], dh_surv[active_pos], mu), dtype=np.float64)
                        lo_re, hi_re = re_ranges[fcfg.type]
                        margin = 1e-6 * max(abs(lo_re), abs(hi_re), 1.0)
                        bad_re = (re_act < lo_re - margin) | (re_act > hi_re + margin)
                        feasible[surv_idx[active_pos[bad_re]]], stage_code[surv_idx[active_pos[bad_re]]] = False, np.int8(3)
                        needs_exact_l1c[surv_idx[active_pos[(~bad_re) & ((re_act <= lo_re + margin) | (re_act >= hi_re - margin))]]] = True
                scalar_count += self._run_exact_fallback(arr, np.flatnonzero(feasible & needs_exact_l1c & (~resolved)), feasible, stage_code, 3, observed_port_masks, resolved)

        if self.screen_air_1d_df:
            active_pos = np.flatnonzero(feasible[surv_idx] & (~resolved[surv_idx]))
            if active_pos.size > 0 and (air_specs := self._air_df_specs(frac_a, frac_b, capacity_reference)):
                df_pressure_fn, df_quick_sel_fn = _resolve_df_callers(df_pressure_fn, df_quick_sel_fn)
                sf_const = self._air_scale_f(float(base['L_cell_mm']), float(base['t_wall_mm']), quick_sel_fn=df_quick_sel_fn) if (self.base_config.df_mode != 'experimental' or not cell_varies) else None
                sf_cache, df_cache = {}, {}
                for pos in active_pos.tolist():
                    i = int(surv_idx[pos])
                    lc_i, tw_i, eps_side_i = float(l_cell[i]), float(t_wall[i]), 0.5 * float(eps_surv[pos])
                    lens_i = (float(l_dom[i]), float(h_dom[i]), float(lz[i]))
                    sF_i = sf_const if sf_const is not None else self._air_scale_f(lc_i, tw_i, sf_cache=sf_cache, quick_sel_fn=df_quick_sel_fn)
                    for _, _, axis, c1_idx, c2_idx, mdot, T_min, P_in, mu in air_specs:
                        L_flow, A_face = lens_i[axis], lens_i[c1_idx] * lens_i[c2_idx]
                        df_key = (lc_i, tw_i, L_flow, A_face, mdot, T_min, P_in)
                        if (no_pos := df_cache.get(df_key)) is None:
                            _, _, no_pos_raw = df_pressure_fn(tpms, lc_i, tw_i, sF_i * (mdot / (eps_side_i * A_face)), T_min, P_in, mu, L_flow / sF_i, strict=False)
                            no_pos = df_cache[df_key] = bool(no_pos_raw)
                        if no_pos:
                            feasible[i], stage_code[i] = False, np.int8(4)
                            break

        return feasible, stage_code, scalar_count

    def _try_vectorized_round_batch(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        n, idx_map, tpl_kind = arr.shape[0], {name: i for i, name in enumerate(self.variables)}, self.port_template['kind']
        if tpl_kind != 'full_open':
            if any(v in idx_map for v in ('L_dom_m', 'H_dom_m', 'Lz_m')) or tpl_kind != 'partial_template' or 'w_frac' not in idx_map or 'in_ctr_frac' not in idx_map or 'out_ctr_frac' not in idx_map:
                return None
            frac_a, frac_b = _resolve_port_fractions(self.arrangement, self.port_template)
            if (any(e[7] < 1.0 - 1e-12 or e[9] < 1.0 - 1e-12 for e in (frac_a, frac_b))
                    or abs(frac_a[3] - 1.0) > 1e-12 or abs(frac_a[5] - 1.0) > 1e-12
                    or abs(frac_a[2] - 0.5) > 1e-12 or abs(frac_a[4] - 0.5) > 1e-12 or 'side_A' in self.port_template):
                return None

        rounded, needs_scalar = arr.copy(), np.zeros(n, dtype=bool)
        for name, step_dec, denom_f in (('L_dom_m', ROUND_OUTER_DIM_M_STEP, 1000.0), ('H_dom_m', ROUND_OUTER_DIM_M_STEP, 1000.0),
                                        ('Lz_m', ROUND_OUTER_DIM_M_STEP, 1000.0), ('L_cell_mm', ROUND_L_CELL_MM_STEP, 10.0), ('t_wall_mm', ROUND_T_WALL_MM_STEP, 20.0)):
            if name not in idx_map:
                continue
            ci = idx_map[name]
            lo, hi = self.bounds[ci]
            k_min, k_max = _decimal_step_bounds(lo, hi, step_dec)
            if k_min > k_max:
                return None
            scaled = arr[:, ci] * denom_f
            needs_scalar |= np.abs(scaled - np.floor(scaled) - 0.5) <= 1e-6
            rounded[:, ci] = np.clip(np.clip(np.floor(scaled + 0.5).astype(np.int64), k_min, k_max) / denom_f, lo, hi)

        if tpl_kind == 'partial_template':
            base = self.base_parameters()
            c1_m, _ = _cross_spans(int(_resolve_port_fractions(self.arrangement, self.port_template)[1][1]), base['L_dom_m'], base['H_dom_m'], base['Lz_m'])
            c1_mm_dec = Decimal(str(float(c1_m))) * Decimal('1000')
            s_max = int(c1_mm_dec.to_integral_value(rounding=ROUND_FLOOR))
            w_col, in_col, out_col = idx_map['w_frac'], idx_map['in_ctr_frac'], idx_map['out_ctr_frac']
            w_bnd, in_bnd, out_bnd = self.bounds[w_col], self.bounds[in_col], self.bounds[out_col]
            w_min, w_max = _decimal_int_w_bounds(c1_mm_dec, s_max, w_bnd) if (s_max >= 1 and c1_mm_dec == Decimal(s_max)) else (1, 0)
            if w_min > w_max:
                return None
            c1_mm_f = float(c1_mm_dec)
            w_v, in_v, out_v = arr[:, w_col], arr[:, in_col], arr[:, out_col]
            raw_edges = ((in_v - 0.5 * w_v) * c1_mm_f, (in_v + 0.5 * w_v) * c1_mm_f, (out_v - 0.5 * w_v) * c1_mm_f, (out_v + 0.5 * w_v) * c1_mm_f)
            for edge in raw_edges:
                needs_scalar |= np.abs(edge - np.floor(edge) - 0.5) <= 1e-6
            i_lo, i_hi, o_lo, o_hi = (np.floor(e + 0.5).astype(np.int64) for e in raw_edges)
            w_in, w_out, in_sum, out_sum = i_hi - i_lo, o_hi - o_lo, i_lo + i_hi, o_lo + o_hi
            needs_scalar |= (w_in != w_out) | (w_in < w_min) | (w_in > w_max) | (i_lo < 0) | (i_hi > s_max) | (o_lo < 0) | (o_hi > s_max)
            for s_arr, bnd in ((in_sum, in_bnd), (out_sum, out_bnd)):
                ctr_r = s_arr / (2.0 * c1_mm_f)
                needs_scalar |= (ctr_r <= bnd[0] + 1e-12) | (ctr_r >= bnd[1] - 1e-12)
            for ci, vals_i, denom_d, bnd in ((w_col, w_in, c1_mm_dec, w_bnd), (in_col, in_sum, Decimal('2') * c1_mm_dec, in_bnd), (out_col, out_sum, Decimal('2') * c1_mm_dec, out_bnd)):
                uniq, inv = np.unique(vals_i, return_inverse=True)
                rounded[:, ci] = np.asarray([_decimal_frac_in_bounds(Decimal(int(u)), denom_d, bnd[0], bnd[1]) for u in uniq.tolist()], dtype=np.float64)[inv]
        return rounded, needs_scalar

    def screen_candidates_with_stats(
        self, candidates: Sequence[Sequence[float]] | np.ndarray, *,
        capacity_reference: Mapping[str, Any] | None = None,
        observed_port_masks: Sequence[tuple[Any, Any]] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        arr = np.asarray(candidates, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f'candidates must have shape (N, {self.dim}), got {arr.shape}')
        n = arr.shape[0]
        if n == 0:
            return np.zeros(0, dtype=bool), {'rejection_counts': _empty_rejection_counts(), 'stage_codes': np.zeros(0, dtype=np.int8), 'scalar_fallback_count': 0, 'n_total': 0}

        cap_ref = capacity_reference if capacity_reference is not None else self.build_capacity_reference()
        has_air = self.screen_air_1d_df and any(cfg.fluid_A.type == 'air' or cfg.fluid_B.type == 'air' for _, cfg, _, _ in self.conditions)
        df_p, df_q = _resolve_df_callers() if has_air else (None, None)
        re_fn = _resolve_reynolds_caller() if (self.screen_inlet_re and not self.effective_preparation_extrap_allow) else None
        call_kw = dict(capacity_reference=cap_ref, df_pressure_fn=df_p, df_quick_sel_fn=df_q, reynolds_fn=re_fn)
        feasible, stage_code, scalar_count = self._screen_raw_candidates_with_stages(arr, observed_port_masks=observed_port_masks, **call_kw)

        def _apply_rounded(space_r: ParametricSpace, rows_arr: np.ndarray, orig_idx: Sequence[int]) -> None:
            nonlocal scalar_count
            rf, _, rs = space_r._screen_raw_candidates_with_stages(rows_arr, observed_port_masks=None, **call_kw)
            scalar_count += rs
            failed = np.asarray(orig_idx, dtype=np.int64)[~rf]
            feasible[failed], stage_code[failed] = False, np.int8(5)

        if self.screen_rounded and (surv_idx := np.flatnonzero(feasible)).size > 0:
            vec_round = self._try_vectorized_round_batch(arr[surv_idx])
            if vec_round is not None:
                x_round_all, needs_scalar = vec_round
                vec_pos = np.flatnonzero(~needs_scalar)
                batch_orig = [int(surv_idx[p]) for p in vec_pos.tolist()]
                batch_rows = [x_round_all[vec_pos]] if vec_pos.size > 0 else []
                scalar_indices = [int(surv_idx[p]) for p in np.flatnonzero(needs_scalar).tolist()]
            else:
                batch_orig, batch_rows, scalar_indices = [], [], surv_idx.tolist()
            tpl_groups: dict[str, tuple[dict[str, Any], list[int], list[list[float]]]] = {}
            scalar_rows: list[list[float]] = []
            for i in scalar_indices:
                scalar_count += 1
                rx, rtpl, _, ok_r, _ = round_parametric_geometry(self, arr[i])
                if not ok_r or rx is None:
                    feasible[i], stage_code[i] = False, np.int8(5)
                    continue
                if vec_round is not None:
                    batch_orig.append(i)
                    scalar_rows.append(rx)
                else:
                    try:
                        norm_tpl = normalize_parametric_port_template(rtpl)
                    except ValueError:
                        feasible[i], stage_code[i] = False, np.int8(5)
                        continue
                    grp = tpl_groups.setdefault(json.dumps(norm_tpl, sort_keys=True, separators=(',', ':')), (norm_tpl, [], []))
                    grp[1].append(i)
                    grp[2].append(rx)
            if vec_round is not None:
                if scalar_rows:
                    batch_rows.append(np.asarray(scalar_rows, dtype=np.float64))
                if batch_rows:
                    _apply_rounded(self, batch_rows[0] if len(batch_rows) == 1 else np.vstack(batch_rows), batch_orig)
            else:
                for norm_tpl, grp_idx, grp_rows in tpl_groups.values():
                    _apply_rounded(self if norm_tpl == self.port_template else replace(self, port_template=norm_tpl), np.asarray(grp_rows, dtype=np.float64), grp_idx)

        return feasible, {
            'rejection_counts': {s: int(np.count_nonzero(stage_code == idx + 1)) for idx, s in enumerate(PRESCREEN_REJECTION_STAGES)},
            'stage_codes': stage_code, 'scalar_fallback_count': int(scalar_count), 'n_total': int(n),
        }

    def screen_candidates(
        self, candidates: Sequence[Sequence[float]] | np.ndarray, *,
        capacity_reference: Mapping[str, Any] | None = None,
        observed_port_masks: Sequence[tuple[Any, Any]] | None = None,
    ) -> np.ndarray:
        return self.screen_candidates_with_stats(candidates, capacity_reference=capacity_reference, observed_port_masks=observed_port_masks)[0]

    def to_dict(self) -> dict[str, Any]:
        result = {
            'format': PARAMETRIC_SPACE_FORMAT, 'dim': self.dim, 'variables': list(self.variables),
            'bounds': [[float(lo), float(hi)] for lo, hi in self.bounds], 'arrangement': self.arrangement,
            'port_template': deepcopy(self.port_template), 'objective_mode': self.objective_mode,
            'coarse_grid': list(self.coarse_grid), 'port_wall_refine': self.port_wall_refine,
            'df_mode': self.base_config.df_mode, 'topology': self.base_config.geometry.tpms, 'delta_levelset': 0.0,
            'allow_df_speed_admission': self.allow_df_speed_admission, 'allow_low_re_corners': self.allow_low_re_corners,
            'max_low_re_heat_share': self.max_low_re_heat_share, 'allow_calibration_transfer': self.allow_calibration_transfer,
            'allow_nu_re_extrapolation': False, 'solid_density_kg_m3': self.solid_density_kg_m3,
            'material_label': self.material_label, 'M_max_kg': self.M_max_kg, 'V_max_m3': self.V_max_m3,
            'min_cells_per_axis': self.min_cells_per_axis, 'min_port_width_m': self.min_port_width_m,
            'drag_basis': deepcopy(self.drag_basis),
        }
        if self.base_config.flags.fixed_port_x_cells is not None:
            result['fixed_port_x_cells'] = list(self.base_config.flags.fixed_port_x_cells)
        return result

def build_parametric_space(
    conditions: Sequence[ConditionInput], *, variables: Sequence[str], bounds: Sequence[tuple[float, float]],
    port_template: str | Mapping[str, Any] = 'full_open', arrangement: str = 'cross', objective_mode: str = 'pareto_q_dp',
    allow_df_speed_admission: bool = False, allow_low_re_corners: bool = False,
    max_low_re_heat_share: float = PARAMETRIC_MAX_LOW_RE_HEAT_SHARE, allow_calibration_transfer: bool | None = None,
    allow_nu_re_extrapolation: bool = False, solid_density_kg_m3: float = DEFAULT_SOLID_DENSITY_KG_M3,
    material_label: str = DEFAULT_SOLID_MATERIAL_LABEL, M_max_kg: float | None = None, V_max_m3: float | None = None,
    min_cells_per_axis: int = DEFAULT_MIN_CELLS_PER_AXIS, min_port_width_m: float = DEFAULT_MIN_PORT_WIDTH_M,
    screen_rounded: bool = True, screen_air_1d_df: bool = True, screen_inlet_re: bool = True,
    preparation_extrap_allow: bool | None = None,
) -> ParametricSpace:
    inputs = deepcopy(tuple(conditions))
    if not inputs or len(inputs) > 4:
        raise ValueError('parametric_v1 requires 1 to 4 operating conditions')
    ids = [row[0] for row in inputs]
    if any(not isinstance(cid, str) or not cid for cid in ids) or len(set(ids)) != len(ids):
        raise ValueError('parametric_v1 requires unique nonempty string condition IDs')
    for cid, cfg, ma, mb in inputs:
        if not isinstance(cfg, ComputeConfig):
            raise TypeError(f'{cid}: config must be ComputeConfig')
        for bad, msg in ((not cfg.is_3d, 'a 3D ComputeConfig (Nz >= 2)'),
                         (float(cfg.geometry.delta_levelset) != 0.0, 'symmetric channels (delta_levelset == 0.0)'),
                         (cfg.zones.enabled, 'uniform cell geometry (zones disabled)')):
            if bad:
                raise ValueError(f'{cid}: parametric_v1 requires {msg}')
        validate_inlet_temperatures(cid, cfg.fluid_A.T_in_K, cfg.fluid_B.T_in_K)
        _positive_finite(ma, f'{cid}.mass_flow_A_kg_s')
        _positive_finite(mb, f'{cid}.mass_flow_B_kg_s')

    frozen_keys = ('geometry', 'zones', 'bc_A', 'bc_B', 'flags', 'solver', 'df_mode', 'sco2_nu', 'envelope_mode', 'extrap')
    first_dict = asdict(inputs[0][1])
    for cid, cfg, _, _ in inputs[1:]:
        curr = asdict(cfg)
        if any(curr[k] != first_dict[k] for k in frozen_keys) or any(curr['fluid_' + s]['type'] != first_dict['fluid_' + s]['type'] for s in 'AB'):
            raise ValueError(f'{cid}: base geometry, grid, fluid types, and df_mode must match across conditions')

    base_config, template = inputs[0][1], normalize_parametric_port_template(port_template)
    if arrangement not in ('cross', 'counter'):
        raise ValueError(f'unsupported arrangement: {arrangement!r}')
    if template['kind'] == 'shanghai_staggered' and arrangement != 'cross':
        raise ValueError('shanghai_staggered port_template requires cross arrangement')
    if base_config.df_mode == 'experimental' and template['kind'] == 'partial_template':
        for side in ('A', 'B'):
            if template.get(f'side_{side}'):
                for cid, cfg, _, _ in inputs:
                    if getattr(cfg, f'fluid_{side}').type not in ('air', 'water'):
                        raise ValueError(f'{cid}: partial_template on side {side} in experimental mode supports air/water only')

    eff_transfer = (base_config.df_mode == 'experimental') if allow_calibration_transfer is None else allow_calibration_transfer
    policy = validate_parametric_research_policy(
        allow_low_re_corners, max_low_re_heat_share, allow_nu_re_extrapolation=allow_nu_re_extrapolation,
        allow_df_speed_admission=allow_df_speed_admission, allow_calibration_transfer=eff_transfer,
    )
    var_tuple = tuple(variables)
    if not (2 <= len(var_tuple) <= 8) or len(set(var_tuple)) != len(var_tuple):
        raise ValueError('parametric_v1 requires 2 to 8 unique active decision variables')
    if unknown_vars := [v for v in var_tuple if v not in ALL_PARAMETRIC_VARIABLES]:
        raise ValueError(f'unsupported parametric_v1 variables: {unknown_vars}')
    if (set(var_tuple) & PORT_VARIABLES) and template['kind'] != 'partial_template':
        raise ValueError('port decision variables require port_template kind="partial_template"')
    validate_objective_degrees_of_freedom(objective_mode, var_tuple)
    if len(bounds) != len(var_tuple):
        raise ValueError(f'bounds length ({len(bounds)}) must match variables length ({len(var_tuple)})')

    df_params = load_preparation_df_parameters()
    cfd_domains = {
        'L_cell_mm': (float(df_params['domain']['L_nodes_mm'][0]), float(df_params['domain']['L_nodes_mm'][-1])),
        't_wall_mm': (float(df_params['domain']['t_nodes_mm'][0]), float(df_params['domain']['t_nodes_mm'][-1])),
    }
    norm_bounds: list[tuple[float, float]] = []
    for name, pair in zip(var_tuple, bounds):
        if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
            raise ValueError(f'bounds for {name} must be a (lower, upper) pair')
        lo, hi = _finite_real(pair[0], f'{name}.lower'), _finite_real(pair[1], f'{name}.upper')
        if not lo < hi:
            raise ValueError(f'bounds for {name} must satisfy lower < upper, got ({lo}, {hi})')
        if name in ('L_dom_m', 'H_dom_m', 'Lz_m') and lo <= 0.0:
            raise ValueError(f'{name} lower bound must be positive, got {lo}')
        if name in cfd_domains and (lo < cfd_domains[name][0] or hi > cfd_domains[name][1]):
            raise ValueError(f'{name} bounds [{lo}, {hi}] exceed CFD domain [{cfd_domains[name][0]}, {cfd_domains[name][1]}]')
        if (name == 'w_frac' and (lo <= 0.0 or hi > 1.0)) or (name in ('in_ctr_frac', 'out_ctr_frac') and (lo < 0.0 or hi > 1.0)):
            raise ValueError(f'{name} bounds [{lo}, {hi}] must lie in {"(0, 1]" if name == "w_frac" else "[0, 1]"}')
        norm_bounds.append((lo, hi))

    for attr, dom in cfd_domains.items():
        if not (dom[0] <= (val := float(getattr(base_config.geometry, attr))) <= dom[1]):
            raise ValueError(f'base {attr}={val} exceeds CFD domain [{dom[0]}, {dom[1]}]')

    l_range = norm_bounds[var_tuple.index('L_cell_mm')] if 'L_cell_mm' in var_tuple else (float(base_config.geometry.L_cell_mm),) * 2
    t_range = norm_bounds[var_tuple.index('t_wall_mm')] if 't_wall_mm' in var_tuple else (float(base_config.geometry.t_wall_mm),) * 2
    drag_basis = resolve_parametric_drag_basis(
        base_config.geometry.tpms, base_config.df_mode, inputs, l_range, t_range, delta_levelset=float(base_config.geometry.delta_levelset),
    )

    density = _positive_finite(solid_density_kg_m3, 'solid_density_kg_m3')
    if not isinstance(material_label, str) or not material_label.strip():
        raise ValueError('material_label must be a nonempty string')
    m_max, v_max = (None if v is None else _positive_finite(v, k) for k, v in (('M_max_kg', M_max_kg), ('V_max_m3', V_max_m3)))
    if type(min_cells_per_axis) is not int or min_cells_per_axis < 1:
        raise ValueError(f'min_cells_per_axis must be an integer >= 1, got {min_cells_per_axis!r}')
    min_pw = _positive_finite(min_port_width_m, 'min_port_width_m')
    for fname, fval in (('screen_rounded', screen_rounded), ('screen_air_1d_df', screen_air_1d_df), ('screen_inlet_re', screen_inlet_re)):
        if type(fval) is not bool:
            raise ValueError(f'{fname} must be a boolean')
    if preparation_extrap_allow is not None and type(preparation_extrap_allow) is not bool:
        raise ValueError('preparation_extrap_allow must be a boolean or None')

    return ParametricSpace(
        base_config=base_config, conditions=inputs, variables=var_tuple, bounds=tuple(norm_bounds),
        port_template=template, arrangement=arrangement, objective_mode=objective_mode,
        allow_df_speed_admission=policy['allow_df_speed_admission'], allow_low_re_corners=policy['allow_low_re_corners'],
        max_low_re_heat_share=policy['max_low_re_heat_share'], allow_calibration_transfer=policy['allow_calibration_transfer'],
        allow_nu_re_extrapolation=False, solid_density_kg_m3=density, material_label=material_label.strip(),
        M_max_kg=m_max, V_max_m3=v_max, min_cells_per_axis=min_cells_per_axis, min_port_width_m=min_pw,
        drag_basis=drag_basis, screen_rounded=screen_rounded, screen_air_1d_df=screen_air_1d_df,
        screen_inlet_re=screen_inlet_re, preparation_extrap_allow=preparation_extrap_allow,
    )
