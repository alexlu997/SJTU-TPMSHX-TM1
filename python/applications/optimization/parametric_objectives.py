"""Parametric 3D optimization objectives, constraints, and native box-mass queries."""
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
_ALLOWED_CONDITION_LIMIT_KEYS = frozenset({
    'Q_min_W',
    *_REQUIRED_DP_KEYS,
    *_OPTIONAL_OUTLET_LIMITS,
})
_ALLOWED_REQUIREMENT_KEYS = frozenset({
    'objective_mode',
    'heat_aggregation',
    'has_q_min',
    'solid_density_kg_m3',
    'material_label',
    'M_max_kg',
    'V_max_m3',
    'Q_ref_W',
    'conditions',
})


def _positive_finite_float(value: Any, name: str) -> float:
    reject_boolean(value)
    if not isinstance(value, (int, float)) or not math.isfinite(value) or float(value) <= 0.0:
        raise ValueError(f'{name} must be finite and positive, got {value!r}')
    return float(value)


def uses_plain_co2_geometry(fluid_a: str, fluid_b: str) -> bool:
    """Match native preparation: switch to co2_correlations only when plain 'co2' is present."""
    return 'co2' in (str(fluid_a), str(fluid_b))


def envelope_volume_m3(L_dom_m: float, H_dom_m: float, Lz_m: float) -> float:
    """Return the outer core box volume in m3."""
    length = _positive_finite_float(L_dom_m, 'L_dom_m')
    height = _positive_finite_float(H_dom_m, 'H_dom_m')
    depth = _positive_finite_float(Lz_m, 'Lz_m')
    return float(length * height * depth)


def core_solid_mass_kg(
    tpms: str,
    L_cell_mm: float,
    t_wall_mm: float,
    L_dom_m: float,
    H_dom_m: float,
    Lz_m: float,
    solid_density_kg_m3: float = DEFAULT_SOLID_DENSITY_KG_M3,
    *,
    uses_co2: bool = False,
    material_label: str = DEFAULT_SOLID_MATERIAL_LABEL,
) -> dict[str, Any]:
    """Compute uniform-cell core solid mass via total porosity epsilon and native box_solid_mass."""
    length = _positive_finite_float(L_dom_m, 'L_dom_m')
    height = _positive_finite_float(H_dom_m, 'H_dom_m')
    depth = _positive_finite_float(Lz_m, 'Lz_m')
    cell = _positive_finite_float(L_cell_mm, 'L_cell_mm')
    wall = _positive_finite_float(t_wall_mm, 't_wall_mm')
    density = _positive_finite_float(solid_density_kg_m3, 'solid_density_kg_m3')
    if not isinstance(material_label, str) or not material_label.strip():
        raise ValueError('material_label must be a nonempty string')

    # Use total porosity epsilon from the selected geometry model, never single-side porosity.
    if uses_co2:
        geom = co2_correlations.geometry(tpms, cell, wall)
        geom_model = 'co2_correlations'
    else:
        geom = tpms_geometry.compute_geometry(tpms, cell, wall)
        geom_model = 'tpms_geometry'
    epsilon = float(geom['epsilon'])

    density_length = _native_result_checks.box_density_length(density, length)
    bulk_mass = _native_result_checks.box_bulk_mass(density_length, height, depth)
    solid_mass = _native_result_checks.box_solid_mass(bulk_mass, epsilon)
    volume = envelope_volume_m3(length, height, depth)
    return {
        'core_mass_kg': float(solid_mass),
        'envelope_volume_m3': volume,
        'epsilon': epsilon,
        'solid_density_kg_m3': density,
        'material_label': material_label.strip(),
        'topology': str(tpms),
        'L_cell_mm': cell,
        't_wall_mm': wall,
        'geometry_model': geom_model,
        'mass_unit': 'kg',
        'volume_unit': 'm3',
    }


def resolve_pressure_limit_pa(
    limit_pa: float | None = None,
    *,
    limit_frac: float | None = None,
    P_in_Pa: float | None = None,
    label: str = 'dP_max',
) -> float:
    """Resolve an explicit Pa limit or convert a relative inlet pressure fraction to Pa."""
    if (limit_pa is None) == (limit_frac is None):
        raise ValueError(f'{label}: specify exactly one of limit_pa or limit_frac')
    if limit_pa is not None:
        return _positive_finite_float(limit_pa, f'{label}_Pa')
    frac = _positive_finite_float(limit_frac, f'{label}_frac')
    p_in = _positive_finite_float(P_in_Pa, f'{label}.P_in_Pa')
    return float(frac * p_in)


def validate_objective_degrees_of_freedom(
    objective_mode: str,
    active_variables: Sequence[str],
) -> None:
    """Reject objective modes that have zero effective degrees of freedom in the active variables."""
    if objective_mode not in OBJECTIVE_MODES:
        raise ValueError(f'unsupported objective_mode: {objective_mode!r}; expected {OBJECTIVE_MODES}')
    active = set(active_variables)
    if not active:
        raise ValueError('parametric optimization requires at least one active decision variable')
    if objective_mode == 'min_volume' and not (active & MACRO_VARIABLES):
        raise ValueError(
            'min_volume has zero degrees of freedom when L_dom_m, H_dom_m, and Lz_m are all frozen'
        )
    if objective_mode == 'min_mass' and not (active & MASS_VARIABLES):
        raise ValueError(
            'min_mass has zero degrees of freedom when L_dom_m, H_dom_m, Lz_m, L_cell_mm, and t_wall_mm are all frozen'
        )
    if objective_mode == 'pareto_q_dp' and len(active) < 2:
        raise ValueError('pareto_q_dp requires at least 2 active decision variables')


def validate_parametric_requirements(
    requirements: Mapping[str, Any],
    condition_ids: Sequence[str],
) -> dict[str, Any]:
    """Validate parametric objectives, limits, density, and all-or-none Q_min_W rules."""
    if not isinstance(requirements, Mapping):
        raise ValueError('requirements must be a mapping')
    unknown = set(requirements) - _ALLOWED_REQUIREMENT_KEYS
    if unknown:
        raise ValueError(f'unsupported requirement keys: {sorted(unknown)}')

    ids = tuple(condition_ids)
    if not ids or len(ids) > 4 or any(not isinstance(cid, str) or not cid for cid in ids) or len(set(ids)) != len(ids):
        raise ValueError('parametric requirements require 1 to 4 unique nonempty condition IDs')

    objective_mode = requirements.get('objective_mode', 'pareto_q_dp')
    if objective_mode not in OBJECTIVE_MODES:
        raise ValueError(f'unsupported objective_mode: {objective_mode!r}; expected {OBJECTIVE_MODES}')

    heat_aggregation = requirements.get('heat_aggregation', 'worst_ratio')
    if heat_aggregation not in HEAT_AGGREGATION_MODES:
        raise ValueError(
            f'unsupported heat_aggregation: {heat_aggregation!r}; expected {HEAT_AGGREGATION_MODES}'
        )

    density = _positive_finite_float(
        requirements.get('solid_density_kg_m3', DEFAULT_SOLID_DENSITY_KG_M3),
        'solid_density_kg_m3',
    )
    material_label = requirements.get('material_label', DEFAULT_SOLID_MATERIAL_LABEL)
    if not isinstance(material_label, str) or not material_label.strip():
        raise ValueError('material_label must be a nonempty string')

    m_max = requirements.get('M_max_kg')
    if m_max is not None:
        m_max = _positive_finite_float(m_max, 'M_max_kg')
    v_max = requirements.get('V_max_m3')
    if v_max is not None:
        v_max = _positive_finite_float(v_max, 'V_max_m3')

    raw_conditions = requirements.get('conditions')
    if not isinstance(raw_conditions, Mapping) or set(raw_conditions) != set(ids):
        raise ValueError('requirements.conditions must match all condition IDs')

    normalized_conditions: dict[str, dict[str, float]] = {}
    q_min_flags: list[bool] = []
    for cid in ids:
        row = raw_conditions[cid]
        if not isinstance(row, Mapping):
            raise ValueError(f'{cid}: condition limits must be a mapping')
        extra = set(row) - _ALLOWED_CONDITION_LIMIT_KEYS
        if extra:
            raise ValueError(f'{cid}: unsupported condition limit keys: {sorted(extra)}')
        for dp_key in _REQUIRED_DP_KEYS:
            if dp_key not in row:
                raise ValueError(f'{cid}: {dp_key} is required')
        clean_row: dict[str, float] = {}
        for key, value in row.items():
            if value is None and key == 'Q_min_W':
                continue
            clean_row[key] = _positive_finite_float(value, f'{cid}.{key}')
        for quantity, unit in (('T_out', 'K'), ('P_out', 'Pa')):
            for side in 'AB':
                lo_key = f'{quantity}_{side}_min_{unit}'
                hi_key = f'{quantity}_{side}_max_{unit}'
                if lo_key in clean_row and hi_key in clean_row and clean_row[lo_key] > clean_row[hi_key]:
                    raise ValueError(f'{cid}: {lo_key} must not exceed {hi_key}')
        q_min_flags.append('Q_min_W' in clean_row)
        normalized_conditions[cid] = clean_row

    if any(q_min_flags) and not all(q_min_flags):
        raise ValueError('Q_min_W must be provided for all conditions or omitted for all conditions')
    has_q_min = all(q_min_flags)
    if 'has_q_min' in requirements:
        if type(requirements['has_q_min']) is not bool or requirements['has_q_min'] != has_q_min:
            raise ValueError('requirements.has_q_min disagrees with per-condition Q_min_W entries')
    if objective_mode in ('min_mass', 'min_volume') and not has_q_min:
        raise ValueError(f'{objective_mode} requires Q_min_W for every condition')

    q_ref_w = requirements.get('Q_ref_W')
    if q_ref_w is not None:
        if objective_mode != 'pareto_q_dp' or has_q_min:
            raise ValueError('Q_ref_W is supported only for pareto_q_dp when Q_min_W is omitted')
        q_ref_w = _positive_finite_float(q_ref_w, 'Q_ref_W')

    result: dict[str, Any] = {
        'objective_mode': objective_mode,
        'heat_aggregation': heat_aggregation,
        'has_q_min': has_q_min,
        'solid_density_kg_m3': density,
        'material_label': material_label.strip(),
        'conditions': normalized_conditions,
    }
    if m_max is not None:
        result['M_max_kg'] = m_max
    if v_max is not None:
        result['V_max_m3'] = v_max
    if q_ref_w is not None:
        result['Q_ref_W'] = q_ref_w
    return deepcopy(result)


def _normalize_requirements(requirements: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(requirements, Mapping):
        raise ValueError('requirements must be a mapping')
    raw_conditions = requirements.get('conditions')
    if not isinstance(raw_conditions, Mapping):
        raise ValueError('requirements.conditions must be a mapping')
    return validate_parametric_requirements(requirements, tuple(raw_conditions))


def extra_constraint_keys(requirements: Mapping[str, Any]) -> tuple[str, ...]:
    """Return non-redundant GP constraint column names in deterministic order.

    Under pareto_q_dp with M2 (worst_ratio), both heat and pressure constraints derive
    from the posterior [U, -R] tensor without duplicate GP columns.
    Under pareto_q_dp with M1 (mean_ratio), mean U >= 1 does not imply every condition
    passes, so worst heat_shortfall enters as an explicit GP column.
    """
    req = _normalize_requirements(requirements)
    selected_outlet = set().union(*(row for row in req['conditions'].values()))
    outlet_keys = tuple(
        spec[2] for key, spec in _OPTIONAL_OUTLET_LIMITS.items() if key in selected_outlet
    )
    mode = req['objective_mode']
    if mode in ('min_mass', 'min_volume'):
        return ('heat_shortfall', 'pressure_excess_A', 'pressure_excess_B', *outlet_keys)
    if req['has_q_min'] and req['heat_aggregation'] == 'mean_ratio':
        return ('heat_shortfall', *outlet_keys)
    return outlet_keys


def parametric_reference_point(
    requirements: Mapping[str, Any],
    *,
    n_completed: int | None = None,
) -> list[float] | None:
    """Return the fixed hypervolume reference point for pareto_q_dp, or None when unavailable."""
    req = _normalize_requirements(requirements)
    if req['objective_mode'] != 'pareto_q_dp':
        return None
    if n_completed is not None and n_completed <= 0:
        return None
    if req['has_q_min']:
        return [float(FINITE_Q_MIN_REF_POINT[0]), float(FINITE_Q_MIN_REF_POINT[1])]
    q_ref = float(req.get('Q_ref_W', DEFAULT_UNBOUNDED_Q_REF_W))
    return [q_ref, float(PRESSURE_RATIO_REF_VALUE)]


def parametric_model_schema(requirements: Mapping[str, Any]) -> dict[str, Any]:
    """Return the explicit model output columns, derived constraints, and reference point."""
    req = _normalize_requirements(requirements)
    mode = req['objective_mode']
    extra_keys = extra_constraint_keys(req)
    if mode == 'pareto_q_dp':
        derived: list[dict[str, Any]] = []
        if req['has_q_min'] and req['heat_aggregation'] == 'worst_ratio':
            derived.append({'name': 'heat_shortfall', 'formula': '1.0 - Z[..., 0]'})
        derived.append({'name': 'pressure_excess', 'formula': '-Z[..., 1] - 1.0'})
        return {
            'objective_mode': mode,
            'objective_columns': ['U', '-R'],
            'extra_constraint_columns': list(extra_keys),
            'derived_constraints': derived,
            'ref_point': parametric_reference_point(req),
            'has_q_min': req['has_q_min'],
            'heat_aggregation': req['heat_aggregation'],
        }
    obj_col = '-core_mass_kg' if mode == 'min_mass' else '-envelope_volume_m3'
    return {
        'objective_mode': mode,
        'objective_columns': [obj_col],
        'extra_constraint_columns': list(extra_keys),
        'derived_constraints': [],
        'ref_point': None,
        'has_q_min': True,
        'heat_aggregation': req['heat_aggregation'],
    }


def _read_native_metric(summary: Mapping[str, Any], cid: str, name: str, expected_unit: str) -> float:
    metrics = summary['performance'].metrics
    metric = metrics.get(name)
    if (metric is None
            or metric.status != 'available'
            or metric.value is None
            or not math.isfinite(metric.value)
            or metric.spec.unit != expected_unit
            or metric.spec.definition_version != full_metric_version(name)):
        raise ValueError(f'{cid}: {name} requires a current available native metric in {expected_unit}')
    return float(metric.value)


def _geometry_from_summary(summary: Mapping[str, Any]) -> tuple[str, float, float, float, float, float, bool]:
    cfg = summary['config_snapshot']
    solver = cfg['solver']
    if solver['Nz'] <= 1:
        raise ValueError('parametric_v1 objectives require full 3D results (Nz >= 2)')
    geom = cfg['geometry']
    uses_co2 = uses_plain_co2_geometry(cfg['fluid_A']['type'], cfg['fluid_B']['type'])
    return (
        str(geom['tpms']),
        float(geom['L_cell_mm']),
        float(geom['t_wall_mm']),
        float(geom['L_dom_m']),
        float(geom['H_dom_m']),
        float(geom['Lz_m']),
        uses_co2,
    )


def _uses_co2_for_design_geometry(
    design_geometry: Mapping[str, Any],
    first_summary: Mapping[str, Any],
) -> bool:
    snapshot_uses_co2: bool | None = None
    cfg = first_summary.get('config_snapshot')
    if isinstance(cfg, Mapping) and isinstance(cfg.get('fluid_A'), Mapping) and isinstance(cfg.get('fluid_B'), Mapping):
        snapshot_uses_co2 = uses_plain_co2_geometry(cfg['fluid_A']['type'], cfg['fluid_B']['type'])

    explicit_from_fluids: bool | None = None
    if 'fluid_A' in design_geometry or 'fluid_B' in design_geometry:
        if 'fluid_A' not in design_geometry or 'fluid_B' not in design_geometry:
            raise ValueError('design_geometry must provide fluid_A and fluid_B together')
        fa = design_geometry['fluid_A']['type'] if isinstance(design_geometry['fluid_A'], Mapping) else design_geometry['fluid_A']
        fb = design_geometry['fluid_B']['type'] if isinstance(design_geometry['fluid_B'], Mapping) else design_geometry['fluid_B']
        explicit_from_fluids = uses_plain_co2_geometry(str(fa), str(fb))

    if 'uses_co2' in design_geometry:
        if type(design_geometry['uses_co2']) is not bool:
            raise ValueError('design_geometry.uses_co2 must be a boolean')
        explicit_flag = design_geometry['uses_co2']
        if explicit_from_fluids is not None and explicit_flag != explicit_from_fluids:
            raise ValueError('design_geometry.uses_co2 disagrees with design_geometry fluids')
        if snapshot_uses_co2 is not None and explicit_flag != snapshot_uses_co2:
            raise ValueError('design_geometry.uses_co2 disagrees with condition fluid selection')
        return explicit_flag
    if explicit_from_fluids is not None:
        if snapshot_uses_co2 is not None and explicit_from_fluids != snapshot_uses_co2:
            raise ValueError('design_geometry fluids disagree with condition fluid selection')
        return explicit_from_fluids
    if snapshot_uses_co2 is not None:
        return snapshot_uses_co2
    return False


def evaluate_parametric_observation(
    summaries: Mapping[str, Mapping[str, Any]],
    requirements: Mapping[str, Any],
    *,
    design_geometry: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute parametric objectives ([U, -R], -m, -V) and per-condition constraint checks."""
    req = _normalize_requirements(requirements)
    condition_ids = tuple(req['conditions'])
    if set(summaries) != set(condition_ids):
        raise ValueError('summaries condition IDs must match requirements.conditions')

    first_summary = summaries[condition_ids[0]]
    if design_geometry is not None:
        tpms = str(design_geometry['tpms'])
        l_cell = float(design_geometry['L_cell_mm'])
        t_wall = float(design_geometry['t_wall_mm'])
        l_dom = float(design_geometry['L_dom_m'])
        h_dom = float(design_geometry['H_dom_m'])
        lz = float(design_geometry['Lz_m'])
        uses_co2 = _uses_co2_for_design_geometry(design_geometry, first_summary)
    else:
        tpms, l_cell, t_wall, l_dom, h_dom, lz, uses_co2 = _geometry_from_summary(first_summary)

    mass_info = core_solid_mass_kg(
        tpms, l_cell, t_wall, l_dom, h_dom, lz,
        solid_density_kg_m3=req['solid_density_kg_m3'],
        uses_co2=uses_co2,
        material_label=req['material_label'],
    )
    core_mass = mass_info['core_mass_kg']
    envelope_vol = mass_info['envelope_volume_m3']

    checks: dict[str, dict[str, Any]] = {}
    q_cold_by_cond: dict[str, float] = {}
    q_ratio_by_cond: dict[str, float] = {}
    dp_a_residuals: list[float] = []
    dp_b_residuals: list[float] = []
    heat_residuals: list[float] = []
    optional_residuals: dict[str, list[float]] = {
        spec[2]: [] for key, spec in _OPTIONAL_OUTLET_LIMITS.items()
        if any(key in row for row in req['conditions'].values())
    }

    max_dp_ratio = -math.inf
    governing_dp_condition = ''
    governing_dp_side = ''
    all_residuals: list[float] = []

    for cid in condition_ids:
        summary = summaries[cid]
        limits = req['conditions'][cid]
        q_b_signed = _read_native_metric(summary, cid, 'Q_B', 'W')
        q_cold = -q_b_signed
        q_hot = _read_native_metric(summary, cid, 'Q_A', 'W')
        dp_a = _read_native_metric(summary, cid, 'dP_A', 'Pa')
        dp_b = _read_native_metric(summary, cid, 'dP_B', 'Pa')
        energy_imbalance = _read_native_metric(summary, cid, 'energy_imbalance_rel', '1')

        q_cold_by_cond[cid] = q_cold
        r_a = dp_a / limits['dP_A_max_Pa']
        r_b = dp_b / limits['dP_B_max_Pa']
        if r_a >= max_dp_ratio:
            max_dp_ratio = r_a
            governing_dp_condition = cid
            governing_dp_side = 'A'
        if r_b > max_dp_ratio:
            max_dp_ratio = r_b
            governing_dp_condition = cid
            governing_dp_side = 'B'

        res_dp_a = r_a - 1.0
        res_dp_b = r_b - 1.0
        dp_a_residuals.append(res_dp_a)
        dp_b_residuals.append(res_dp_b)

        cond_residuals: dict[str, float] = {
            'pressure_excess_A': res_dp_a,
            'pressure_excess_B': res_dp_b,
        }
        cond_actual: dict[str, float] = {
            'Q_W': q_cold,
            'Q_hot_W': q_hot,
            'dP_A_Pa': dp_a,
            'dP_B_Pa': dp_b,
            'dP_A_ratio': r_a,
            'dP_B_ratio': r_b,
            'energy_imbalance_rel': energy_imbalance,
        }

        positive_heat_ok = q_cold > 0.0
        if req['has_q_min']:
            q_ratio = q_cold / limits['Q_min_W']
            q_ratio_by_cond[cid] = q_ratio
            res_q = 1.0 - q_ratio
            heat_residuals.append(res_q)
            cond_residuals['heat_shortfall'] = res_q
            cond_actual['Q_ratio'] = q_ratio

        for limit_key, (metric_name, unit, res_name, is_min) in _OPTIONAL_OUTLET_LIMITS.items():
            if limit_key not in limits:
                continue
            val = _read_native_metric(summary, cid, metric_name, unit)
            cond_actual[f'{metric_name}_{unit}'] = val
            res = 1.0 - val / limits[limit_key] if is_min else val / limits[limit_key] - 1.0
            cond_residuals[res_name] = res
            optional_residuals[res_name].append(res)

        all_residuals.extend(cond_residuals.values())
        cond_feasible = positive_heat_ok and all(v <= 0.0 for v in cond_residuals.values())
        cond_entry: dict[str, Any] = {
            **cond_actual,
            'positive_cold_heat': positive_heat_ok,
            'residuals': cond_residuals,
            'max_residual': float(max(cond_residuals.values())),
            'feasible': cond_feasible,
        }
        if 'acceptance' in summary:
            cond_entry['acceptance'] = summary['acceptance']
        if 'eligibility' in summary:
            cond_entry['eligibility'] = summary['eligibility']
        checks[cid] = cond_entry

    # Optional analytic mass/volume hard limits.
    analytic_residuals: dict[str, float] = {}
    if 'M_max_kg' in req:
        analytic_residuals['mass_excess'] = core_mass / req['M_max_kg'] - 1.0
    if 'V_max_m3' in req:
        analytic_residuals['volume_excess'] = envelope_vol / req['V_max_m3'] - 1.0
    all_residuals.extend(analytic_residuals.values())

    if req['has_q_min']:
        governing_heat_condition = min(condition_ids, key=lambda c: q_ratio_by_cond[c])
        if req['heat_aggregation'] == 'worst_ratio':
            u_val = float(q_ratio_by_cond[governing_heat_condition])
        else:
            u_val = float(sum(q_ratio_by_cond.values()) / len(condition_ids))
        heat_unit = '1'
    else:
        governing_heat_condition = min(condition_ids, key=lambda c: q_cold_by_cond[c])
        u_val = float(sum(q_cold_by_cond.values()) / len(condition_ids))
        heat_unit = 'W'

    r_val = float(max_dp_ratio)
    feasible = (
        all(checks[c]['feasible'] for c in condition_ids)
        and all(v <= 0.0 for v in analytic_residuals.values())
    )
    max_violation = float(max(0.0, *(v for v in all_residuals if math.isfinite(v))))

    objectives: dict[str, Any] = {
        'objective_mode': req['objective_mode'],
        'U': u_val,
        'R': r_val,
        'heat_objective_unit': heat_unit,
        'heat_aggregation': req['heat_aggregation'] if req['has_q_min'] else 'mean_W',
        'governing_heat_condition': governing_heat_condition,
        'governing_dp_condition': governing_dp_condition,
        'governing_dp_side': governing_dp_side,
        'core_mass_kg': core_mass,
        'envelope_volume_m3': envelope_vol,
        'solid_density_kg_m3': mass_info['solid_density_kg_m3'],
        'material_label': mass_info['material_label'],
        'epsilon': mass_info['epsilon'],
        'pressure_excess_A': float(max(dp_a_residuals)),
        'pressure_excess_B': float(max(dp_b_residuals)),
        'feasible': feasible,
        'max_violation': max_violation,
    }
    if heat_residuals:
        objectives['heat_shortfall'] = float(max(heat_residuals))
    for res_name, vals in optional_residuals.items():
        objectives[res_name] = float(max(vals))
    if analytic_residuals:
        objectives['analytic_residuals'] = analytic_residuals

    if not all(
        math.isfinite(v)
        for v in (u_val, r_val, core_mass, envelope_vol, max_violation)
    ):
        raise ValueError('parametric objectives must be finite')

    return objectives, checks


def parametric_model_observation(
    objectives: Mapping[str, Any],
    requirements: Mapping[str, Any],
) -> list[float]:
    """Return maximized model columns and nonpositive feasible constraint columns.

    Under pareto_q_dp, columns [0, 1] are strictly [U, -R] for IdentityMCMultiOutputObjective.
    Under min_mass / min_volume, column 0 is -core_mass_kg / -envelope_volume_m3.
    """
    req = _normalize_requirements(requirements)
    mode = req['objective_mode']
    extra_keys = extra_constraint_keys(req)
    if mode == 'pareto_q_dp':
        values = [float(objectives['U']), -float(objectives['R'])]
    elif mode == 'min_mass':
        values = [-float(objectives['core_mass_kg'])]
    elif mode == 'min_volume':
        values = [-float(objectives['envelope_volume_m3'])]
    else:
        raise ValueError(f'unsupported objective_mode: {mode!r}')
    values.extend(float(objectives[key]) for key in extra_keys)
    if not all(math.isfinite(v) for v in values):
        raise ValueError('parametric model observation must be finite')
    return values
