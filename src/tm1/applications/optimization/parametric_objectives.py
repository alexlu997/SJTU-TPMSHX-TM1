from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
import math
from typing import Any

from tm1.cpp_interface import _native_result_checks
from tm1.data_types.metric_spec import full_metric_version
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.physical_models import co2_correlations, tpms_geometry

DEFAULT_SOLID_DENSITY_KG_M3 = 7900.0
DEFAULT_SOLID_MATERIAL_LABEL = '304 stainless steel'
OBJECTIVE_MODES = ('pareto_q_dp', 'min_mass', 'min_volume')
HEAT_AGGREGATION_MODES = ('worst_ratio', 'mean_ratio')
FINITE_Q_MIN_REF_POINT = (0.95, -1.05)
PRESSURE_RATIO_REF_VALUE = -1.05
DEFAULT_UNBOUNDED_Q_REF_W = 0.0
MACRO_VARIABLES = frozenset({'L_dom_m', 'H_dom_m', 'Lz_m'})
MASS_VARIABLES = frozenset({'L_dom_m', 'H_dom_m', 'Lz_m', 'L_cell_mm', 't_wall_mm'})

_OPTIONAL_OUTLET_LIMITS = {
    'T_out_A_min_K': ('T_out_A', 'K', 'outlet_temperature_shortfall_A', True),
    'T_out_A_max_K': ('T_out_A', 'K', 'outlet_temperature_excess_A', False),
    'T_out_B_min_K': ('T_out_B', 'K', 'outlet_temperature_shortfall_B', True),
    'T_out_B_max_K': ('T_out_B', 'K', 'outlet_temperature_excess_B', False),
    'P_out_A_min_Pa': ('P_out_A', 'Pa', 'outlet_pressure_shortfall_A', True),
    'P_out_A_max_Pa': ('P_out_A', 'Pa', 'outlet_pressure_excess_A', False),
    'P_out_B_min_Pa': ('P_out_B', 'Pa', 'outlet_pressure_shortfall_B', True),
    'P_out_B_max_Pa': ('P_out_B', 'Pa', 'outlet_pressure_excess_B', False),
}
_REQUIRED_DP_KEYS = ('dP_A_max_Pa', 'dP_B_max_Pa')
_ALLOWED_CONDITION_LIMIT_KEYS = frozenset({'Q_min_W', *_REQUIRED_DP_KEYS, *_OPTIONAL_OUTLET_LIMITS})
_ALLOWED_REQUIREMENT_KEYS = frozenset({
    'objective_mode', 'heat_aggregation', 'has_q_min', 'solid_density_kg_m3',
    'material_label', 'M_max_kg', 'V_max_m3', 'Q_ref_W', 'conditions',
})


def _pos_float(value: Any, name: str) -> float:
    reject_boolean(value)
    if not isinstance(value, (int, float)) or not math.isfinite(value) or float(value) <= 0.0:
        raise ValueError(f'{name} must be finite and positive, got {value!r}')
    return float(value)


def uses_plain_co2_geometry(fluid_a: str, fluid_b: str) -> bool:
    return 'co2' in (str(fluid_a), str(fluid_b))


def envelope_volume_m3(L_dom_m: float, H_dom_m: float, Lz_m: float) -> float:
    return float(_pos_float(L_dom_m, 'L_dom_m') * _pos_float(H_dom_m, 'H_dom_m') * _pos_float(Lz_m, 'Lz_m'))


def core_solid_mass_kg(
    tpms: str, L_cell_mm: float, t_wall_mm: float, L_dom_m: float, H_dom_m: float, Lz_m: float,
    solid_density_kg_m3: float = DEFAULT_SOLID_DENSITY_KG_M3, *,
    uses_co2: bool = False, material_label: str = DEFAULT_SOLID_MATERIAL_LABEL,
) -> dict[str, Any]:
    length, height, depth = _pos_float(L_dom_m, 'L_dom_m'), _pos_float(H_dom_m, 'H_dom_m'), _pos_float(Lz_m, 'Lz_m')
    cell, wall, density = _pos_float(L_cell_mm, 'L_cell_mm'), _pos_float(t_wall_mm, 't_wall_mm'), _pos_float(solid_density_kg_m3, 'solid_density_kg_m3')
    if not isinstance(material_label, str) or not material_label.strip():
        raise ValueError('material_label must be a nonempty string')
    geom, geom_model = (co2_correlations.geometry(tpms, cell, wall), 'co2_correlations') if uses_co2 else (tpms_geometry.compute_geometry(tpms, cell, wall), 'tpms_geometry')
    epsilon = float(geom['epsilon'])
    bulk = _native_result_checks.box_bulk_mass(_native_result_checks.box_density_length(density, length), height, depth)
    return {
        'core_mass_kg': float(_native_result_checks.box_solid_mass(bulk, epsilon)),
        'envelope_volume_m3': float(length * height * depth), 'epsilon': epsilon,
        'solid_density_kg_m3': density, 'material_label': material_label.strip(),
        'topology': str(tpms), 'L_cell_mm': cell, 't_wall_mm': wall,
        'geometry_model': geom_model, 'mass_unit': 'kg', 'volume_unit': 'm3',
    }


def resolve_pressure_limit_pa(limit_pa: float | None = None, *, limit_frac: float | None = None, P_in_Pa: float | None = None, label: str = 'dP_max') -> float:
    if (limit_pa is None) == (limit_frac is None):
        raise ValueError(f'{label}: specify exactly one of limit_pa or limit_frac')
    return _pos_float(limit_pa, f'{label}_Pa') if limit_pa is not None else float(_pos_float(limit_frac, f'{label}_frac') * _pos_float(P_in_Pa, f'{label}.P_in_Pa'))


def validate_objective_degrees_of_freedom(objective_mode: str, active_variables: Sequence[str]) -> None:
    if objective_mode not in OBJECTIVE_MODES:
        raise ValueError(f'unsupported objective_mode: {objective_mode!r}; expected {OBJECTIVE_MODES}')
    active = set(active_variables)
    if not active:
        raise ValueError('parametric optimization requires at least one active decision variable')
    if objective_mode == 'min_volume' and not (active & MACRO_VARIABLES):
        raise ValueError('min_volume has zero degrees of freedom when L_dom_m, H_dom_m, and Lz_m are all frozen')
    if objective_mode == 'min_mass' and not (active & MASS_VARIABLES):
        raise ValueError('min_mass has zero degrees of freedom when L_dom_m, H_dom_m, Lz_m, L_cell_mm, and t_wall_mm are all frozen')
    if objective_mode == 'pareto_q_dp' and len(active) < 2:
        raise ValueError('pareto_q_dp requires at least 2 active decision variables')


def validate_parametric_requirements(requirements: Mapping[str, Any], condition_ids: Sequence[str]) -> dict[str, Any]:
    if not isinstance(requirements, Mapping):
        raise ValueError('requirements must be a mapping')
    unknown = set(requirements) - _ALLOWED_REQUIREMENT_KEYS
    if unknown:
        raise ValueError(f'unsupported requirement keys: {sorted(unknown)}')
    ids = tuple(condition_ids)
    if not ids or len(ids) > 4 or any(not isinstance(c, str) or not c for c in ids) or len(set(ids)) != len(ids):
        raise ValueError('parametric requirements require 1 to 4 unique nonempty condition IDs')
    mode = requirements.get('objective_mode', 'pareto_q_dp')
    agg = requirements.get('heat_aggregation', 'worst_ratio')
    if mode not in OBJECTIVE_MODES or agg not in HEAT_AGGREGATION_MODES:
        raise ValueError(f'unsupported objective_mode/heat_aggregation: {mode!r}/{agg!r}')
    density = _pos_float(requirements.get('solid_density_kg_m3', DEFAULT_SOLID_DENSITY_KG_M3), 'solid_density_kg_m3')
    mat = requirements.get('material_label', DEFAULT_SOLID_MATERIAL_LABEL)
    if not isinstance(mat, str) or not mat.strip():
        raise ValueError('material_label must be a nonempty string')
    m_max = _pos_float(requirements['M_max_kg'], 'M_max_kg') if requirements.get('M_max_kg') is not None else None
    v_max = _pos_float(requirements['V_max_m3'], 'V_max_m3') if requirements.get('V_max_m3') is not None else None
    raw_conds = requirements.get('conditions')
    if not isinstance(raw_conds, Mapping) or set(raw_conds) != set(ids):
        raise ValueError('requirements.conditions must match all condition IDs')
    norm_conds: dict[str, dict[str, float]] = {}
    q_flags: list[bool] = []
    for cid in ids:
        row = raw_conds[cid]
        if not isinstance(row, Mapping):
            raise ValueError(f'{cid}: condition limits must be a mapping')
        if set(row) - _ALLOWED_CONDITION_LIMIT_KEYS:
            raise ValueError(f'{cid}: unsupported condition limit keys: {sorted(set(row) - _ALLOWED_CONDITION_LIMIT_KEYS)}')
        for dp_k in _REQUIRED_DP_KEYS:
            if dp_k not in row:
                raise ValueError(f'{cid}: {dp_k} is required')
        clean = {k: _pos_float(v, f'{cid}.{k}') for k, v in row.items() if not (v is None and k == 'Q_min_W')}
        for qty, u in (('T_out', 'K'), ('P_out', 'Pa')):
            for s in 'AB':
                lo_k, hi_k = f'{qty}_{s}_min_{u}', f'{qty}_{s}_max_{u}'
                if lo_k in clean and hi_k in clean and clean[lo_k] > clean[hi_k]:
                    raise ValueError(f'{cid}: {lo_k} must not exceed {hi_k}')
        q_flags.append('Q_min_W' in clean)
        norm_conds[cid] = clean
    if any(q_flags) and not all(q_flags):
        raise ValueError('Q_min_W must be provided for all conditions or omitted for all conditions')
    has_q_min = all(q_flags)
    if 'has_q_min' in requirements and (type(requirements['has_q_min']) is not bool or requirements['has_q_min'] != has_q_min):
        raise ValueError('requirements.has_q_min disagrees with per-condition Q_min_W entries')
    if mode in ('min_mass', 'min_volume') and not has_q_min:
        raise ValueError(f'{mode} requires Q_min_W for every condition')
    q_ref = requirements.get('Q_ref_W')
    if q_ref is not None:
        if mode != 'pareto_q_dp' or has_q_min:
            raise ValueError('Q_ref_W is supported only for pareto_q_dp when Q_min_W is omitted')
        q_ref = _pos_float(q_ref, 'Q_ref_W')
    out: dict[str, Any] = {
        'objective_mode': mode, 'heat_aggregation': agg, 'has_q_min': has_q_min,
        'solid_density_kg_m3': density, 'material_label': mat.strip(), 'conditions': norm_conds,
    }
    for k, v in (('M_max_kg', m_max), ('V_max_m3', v_max), ('Q_ref_W', q_ref)):
        if v is not None:
            out[k] = v
    return deepcopy(out)


def _normalize_requirements(requirements: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(requirements, Mapping) or not isinstance(requirements.get('conditions'), Mapping):
        raise ValueError('requirements and requirements.conditions must be mappings')
    return validate_parametric_requirements(requirements, tuple(requirements['conditions']))


def extra_constraint_keys(requirements: Mapping[str, Any]) -> tuple[str, ...]:
    req = _normalize_requirements(requirements)
    sel = set().union(*req['conditions'].values())
    outlets = tuple(spec[2] for k, spec in _OPTIONAL_OUTLET_LIMITS.items() if k in sel)
    if req['objective_mode'] in ('min_mass', 'min_volume'):
        return ('heat_shortfall', 'pressure_excess_A', 'pressure_excess_B', *outlets)
    return ('heat_shortfall', *outlets) if req['has_q_min'] and req['heat_aggregation'] == 'mean_ratio' else outlets


def parametric_reference_point(requirements: Mapping[str, Any], *, n_completed: int | None = None) -> list[float] | None:
    req = _normalize_requirements(requirements)
    if req['objective_mode'] != 'pareto_q_dp' or (n_completed is not None and n_completed <= 0):
        return None
    if req['has_q_min']:
        return [float(FINITE_Q_MIN_REF_POINT[0]), float(FINITE_Q_MIN_REF_POINT[1])]
    return [float(req.get('Q_ref_W', DEFAULT_UNBOUNDED_Q_REF_W)), float(PRESSURE_RATIO_REF_VALUE)]


def parametric_model_schema(requirements: Mapping[str, Any]) -> dict[str, Any]:
    req = _normalize_requirements(requirements)
    mode, extra = req['objective_mode'], list(extra_constraint_keys(req))
    if mode == 'pareto_q_dp':
        derived = ([{'name': 'heat_shortfall', 'formula': '1.0 - Z[..., 0]'}] if req['has_q_min'] and req['heat_aggregation'] == 'worst_ratio' else []) + [{'name': 'pressure_excess', 'formula': '-Z[..., 1] - 1.0'}]
        return {'objective_mode': mode, 'objective_columns': ['U', '-R'], 'extra_constraint_columns': extra,
                'derived_constraints': derived, 'ref_point': parametric_reference_point(req),
                'has_q_min': req['has_q_min'], 'heat_aggregation': req['heat_aggregation']}
    return {'objective_mode': mode, 'objective_columns': ['-core_mass_kg' if mode == 'min_mass' else '-envelope_volume_m3'],
            'extra_constraint_columns': extra, 'derived_constraints': [], 'ref_point': None,
            'has_q_min': True, 'heat_aggregation': req['heat_aggregation']}


def _read_native_metric(summary: Mapping[str, Any], cid: str, name: str, expected_unit: str) -> float:
    m = summary['performance'].metrics.get(name)
    if m is None or m.status != 'available' or m.value is None or not math.isfinite(m.value) or m.spec.unit != expected_unit or m.spec.definition_version != full_metric_version(name):
        raise ValueError(f'{cid}: {name} requires a current available native metric in {expected_unit}')
    return float(m.value)


def _geometry_from_summary(summary: Mapping[str, Any]) -> tuple[str, float, float, float, float, float, bool]:
    cfg = summary['config_snapshot']
    if cfg['solver']['Nz'] <= 1:
        raise ValueError('parametric_v1 objectives require full 3D results (Nz >= 2)')
    g = cfg['geometry']
    return (str(g['tpms']), float(g['L_cell_mm']), float(g['t_wall_mm']), float(g['L_dom_m']), float(g['H_dom_m']), float(g['Lz_m']),
            uses_plain_co2_geometry(cfg['fluid_A']['type'], cfg['fluid_B']['type']))


def evaluate_parametric_observation(summaries: Mapping[str, Mapping[str, Any]], requirements: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    req = _normalize_requirements(requirements)
    cids = tuple(req['conditions'])
    if set(summaries) != set(cids):
        raise ValueError('summaries condition IDs must match requirements.conditions')
    geom0 = _geometry_from_summary(summaries[cids[0]])
    for cid in cids[1:]:
        if _geometry_from_summary(summaries[cid]) != geom0:
            raise ValueError(f'{cid}: geometry or fluid model disagrees with condition {cids[0]}')
    mass_info = core_solid_mass_kg(*geom0[:6], solid_density_kg_m3=req['solid_density_kg_m3'], uses_co2=geom0[6], material_label=req['material_label'])
    core_mass, env_vol = mass_info['core_mass_kg'], mass_info['envelope_volume_m3']
    checks, q_cold_map, q_ratio_map = {}, {}, {}
    dp_a_res, dp_b_res, heat_res, all_res = [], [], [], []
    opt_res: dict[str, list[float]] = {spec[2]: [] for k, spec in _OPTIONAL_OUTLET_LIMITS.items() if any(k in r for r in req['conditions'].values())}
    max_dp_ratio, gov_dp_cid, gov_dp_side = -math.inf, '', ''

    for cid in cids:
        s, lim = summaries[cid], req['conditions'][cid]
        q_cold, q_hot = -_read_native_metric(s, cid, 'Q_B', 'W'), _read_native_metric(s, cid, 'Q_A', 'W')
        dp_a, dp_b = _read_native_metric(s, cid, 'dP_A', 'Pa'), _read_native_metric(s, cid, 'dP_B', 'Pa')
        e_imb = _read_native_metric(s, cid, 'energy_imbalance_rel', '1')
        q_cold_map[cid] = q_cold
        r_a, r_b = dp_a / lim['dP_A_max_Pa'], dp_b / lim['dP_B_max_Pa']
        if r_a >= max_dp_ratio:
            max_dp_ratio, gov_dp_cid, gov_dp_side = r_a, cid, 'A'
        if r_b > max_dp_ratio:
            max_dp_ratio, gov_dp_cid, gov_dp_side = r_b, cid, 'B'
        dp_a_res.append(r_a - 1.0); dp_b_res.append(r_b - 1.0)
        cres: dict[str, float] = {'pressure_excess_A': r_a - 1.0, 'pressure_excess_B': r_b - 1.0}
        cact: dict[str, float] = {'Q_W': q_cold, 'Q_hot_W': q_hot, 'dP_A_Pa': dp_a, 'dP_B_Pa': dp_b, 'dP_A_ratio': r_a, 'dP_B_ratio': r_b, 'energy_imbalance_rel': e_imb}
        if req['has_q_min']:
            qr = q_cold / lim['Q_min_W']
            q_ratio_map[cid] = qr; heat_res.append(1.0 - qr); cres['heat_shortfall'] = 1.0 - qr; cact['Q_ratio'] = qr
        for lk, (mn, u, rn, is_min) in _OPTIONAL_OUTLET_LIMITS.items():
            if lk in lim:
                val = _read_native_metric(s, cid, mn, u)
                cact[f'{mn}_{u}'] = val
                r = 1.0 - val / lim[lk] if is_min else val / lim[lk] - 1.0
                cres[rn] = r; opt_res[rn].append(r)
        all_res.extend(cres.values())
        entry: dict[str, Any] = {**cact, 'positive_cold_heat': q_cold > 0.0, 'residuals': cres, 'max_residual': float(max(cres.values())), 'feasible': q_cold > 0.0 and all(v <= 0.0 for v in cres.values())}
        for extra_k in ('acceptance', 'eligibility'):
            if extra_k in s:
                entry[extra_k] = s[extra_k]
        checks[cid] = entry

    analytic_res: dict[str, float] = {}
    if 'M_max_kg' in req:
        analytic_res['mass_excess'] = core_mass / req['M_max_kg'] - 1.0
    if 'V_max_m3' in req:
        analytic_res['volume_excess'] = env_vol / req['V_max_m3'] - 1.0
    all_res.extend(analytic_res.values())
    if req['has_q_min']:
        gov_q = min(cids, key=lambda c: q_ratio_map[c])
        u_val = float(q_ratio_map[gov_q] if req['heat_aggregation'] == 'worst_ratio' else sum(q_ratio_map.values()) / len(cids))
        heat_unit = '1'
    else:
        gov_q = min(cids, key=lambda c: q_cold_map[c])
        u_val, heat_unit = float(sum(q_cold_map.values()) / len(cids)), 'W'
    r_val = float(max_dp_ratio)
    feasible = all(checks[c]['feasible'] for c in cids) and all(v <= 0.0 for v in analytic_res.values())
    max_viol = float(max(0.0, *(v for v in all_res if math.isfinite(v))))
    if not all(math.isfinite(v) for v in (u_val, r_val, core_mass, env_vol, max_viol)):
        raise ValueError('parametric objectives must be finite')
    obj: dict[str, Any] = {
        'objective_mode': req['objective_mode'], 'U': u_val, 'R': r_val, 'heat_objective_unit': heat_unit,
        'heat_aggregation': req['heat_aggregation'] if req['has_q_min'] else 'mean_W',
        'governing_heat_condition': gov_q, 'governing_dp_condition': gov_dp_cid, 'governing_dp_side': gov_dp_side,
        'core_mass_kg': core_mass, 'envelope_volume_m3': env_vol, 'solid_density_kg_m3': mass_info['solid_density_kg_m3'],
        'material_label': mass_info['material_label'], 'epsilon': mass_info['epsilon'],
        'pressure_excess_A': float(max(dp_a_res)), 'pressure_excess_B': float(max(dp_b_res)),
        'feasible': feasible, 'max_violation': max_viol,
        **({'heat_shortfall': float(max(heat_res))} if heat_res else {}),
        **{rn: float(max(vs)) for rn, vs in opt_res.items()},
        **({'analytic_residuals': analytic_res} if analytic_res else {}),
    }
    return obj, checks


def parametric_model_observation(objectives: Mapping[str, Any], requirements: Mapping[str, Any]) -> list[float]:
    req = _normalize_requirements(requirements)
    mode = req['objective_mode']
    if mode == 'pareto_q_dp':
        vals = [float(objectives['U']), -float(objectives['R'])]
    elif mode == 'min_mass':
        vals = [-float(objectives['core_mass_kg'])]
    elif mode == 'min_volume':
        vals = [-float(objectives['envelope_volume_m3'])]
    else:
        raise ValueError(f'unsupported objective_mode: {mode!r}')
    vals.extend(float(objectives[k]) for k in extra_constraint_keys(req))
    if not all(math.isfinite(v) for v in vals):
        raise ValueError('parametric model observation must be finite')
    return vals
