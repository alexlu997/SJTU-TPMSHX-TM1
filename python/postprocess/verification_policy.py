"""Shared 3D verification policy built only on postprocess evidence."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

from tm1.data_types.metric_spec import full_metric_version
from tm1.model_configs.model_parameters import df_transfer_flag_name
from tm1.postprocess.claims import EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED
from tm1.postprocess.research_admission import (
    DEFAULT_MAX_LOW_RE_HEAT_SHARE,
    low_re_corner_settings,
)

FINE_METRIC_TOL = 0.01
FINE_DP_METRIC_TOL = 0.02
DP_FINE_METRICS = ('dP_hot_Pa', 'dP_cold_Pa')
MAX_APPROVED_LOW_RE_HEAT_SHARE = DEFAULT_MAX_LOW_RE_HEAT_SHARE
# Temporary assumption ASSUMP-PARAMETRIC-LOW-RE-NU (docs/model-resources.en.md):
# remove the 5% low-Re heat-share cap on the parametric 3D path only.
PARAMETRIC_MAX_LOW_RE_HEAT_SHARE = 1.0
FIVE_METRICS = ('Q_hot_W', 'dP_hot_Pa', 'dP_cold_Pa', 'T_out_hot_K', 'T_out_cold_K')
POLICY_MODES = ('quick', 'bo')
BO_FINE_METRICS = (
    'Q_hot_W',
    'Q_cold_uptake_W',
    'dP_hot_Pa',
    'dP_cold_Pa',
    'T_out_hot_K',
    'T_out_cold_K',
)
BO_FINE_METRIC_NATIVE_SPECS: dict[str, tuple[str, str]] = {
    'Q_hot_W': ('Q_A', 'W'),
    'Q_cold_uptake_W': ('Q_B', 'W'),
    'dP_hot_Pa': ('dP_A', 'Pa'),
    'dP_cold_Pa': ('dP_B', 'Pa'),
    'T_out_hot_K': ('T_out_A', 'K'),
    'T_out_cold_K': ('T_out_B', 'K'),
}


def bo_expected_metric_specs() -> dict[str, tuple[str, str]]:
    """Return expected (unit, definition_version) pairs for all six 3D BO fine-check metrics."""
    return {
        key: (unit, full_metric_version(native_name))
        for key, (native_name, unit) in BO_FINE_METRIC_NATIVE_SPECS.items()
    }

PER_SIDE_ACCURACY_STATEMENT: dict[str, Any] = {
    'air_side': {
        'validation_scope': 'shanghai_straight_air_2026_04_01_16_cases',
        'dp_rmsre_pct': 5.29,
        'dp_within_10pct': '15/16',
        'q_rmsre_pct': 0.90,
        'note_en': (
            'Straight air (April 1, 16 cases): pressure-drop RMSRE 5.29% (15/16 within 10%), '
            'heat-duty RMSRE 0.90%. Applies to straight air on that rig only; never a two-side accuracy.'
        ),
        'note_zh': (
            '直通空气（4月1日16组）：压降 RMSRE 5.29%（15/16在±10%内），'
            '放热量 RMSRE 0.90%（仅针对该台架直通空气，绝不作为双侧精度）。'
        ),
    },
    'water_side': {
        'validation_scope': 'shanghai_straight_water_2026_04_07_and_unit_cell_cfd',
        'q_validation_status': EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED,
        'dp_high_flow_rmsre_pct': 0.99,
        'dp_high_flow_computable': '9/10',
        'dp_high_flow_within_10pct': '9/9',
        'dp_all_positive_rmsre_pct': 15.40,
        'dp_all_positive_cases': '14/16',
        'q_april1_all_rmsre_pct': 16.67,
        'q_april7_high_flow_rmsre_pct': 20.41,
        'nu_gyroid_vs_cfd_rmsre_pct': 10.62,
        'note_en': (
            'Water-side heat duty has no 10% physical validation yet because the present experiments '
            'have hot/cold imbalance (April 1 all 16 cases 16.67%, April 7 high-flow 20.41%; '
            'unit-cell Gyroid water Nu vs CFD 10.62%). Straight water high-flow pressure drop '
            '(April 7 G7-G16: 9/10 computable, 9/9 within 10%) RMSRE is 0.99% (positive 14/16 RMSRE 15.40%).'
        ),
        'note_zh': (
            '水侧换热量因现有实验冷热不闭合（4月1日全组16.67%、4月7日高流量段20.41%，'
            '单胞水 Nu Gyroid 对 CFD 10.62%）尚未建立10%实物验收；'
            '直通水高流量段（4月7日 G7–G16：10组中9组可算，9/9在±10%内）压降 RMSRE 0.99%（全段正压降14/16组15.40%）。'
        ),
    },
    'core_and_transfer_scope': {
        'physical_validation': EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED,
        'note_en': (
            'Predictions cover core static pressure drop only, without external pipe or manifold '
            'distribution losses. Meter-scale cores and unmeasured port layouts have no physical validation.'
        ),
        'note_zh': (
            '模型仅预测芯体静压降，不含外部管路与集流腔分配损失；'
            '非上海尺寸/米级芯体与未实测端口布置均无实物验证对照（physical_validation = not_established）。'
        ),
    },
}


def validate_low_re_corner_policy(allow_low_re_corners: bool, max_low_re_heat_share: float) -> None:
    """Enforce PR 2a approved low-Re corner threshold (hard 5% cap at recommendation boundary)."""
    low_re_corner_settings(allow_low_re_corners, max_low_re_heat_share)
    if float(max_low_re_heat_share) > MAX_APPROVED_LOW_RE_HEAT_SHARE:
        raise ValueError(
            f'max_low_re_heat_share={max_low_re_heat_share} exceeds the approved 5% '
            f'({MAX_APPROVED_LOW_RE_HEAT_SHARE}) PR 2a recommendation cap'
        )


def validate_parametric_research_policy(
    allow_low_re_corners: bool = False,
    max_low_re_heat_share: float = PARAMETRIC_MAX_LOW_RE_HEAT_SHARE,
    *,
    allow_nu_re_extrapolation: bool = False,
    allow_df_speed_admission: bool = False,
    allow_calibration_transfer: bool = False,
) -> dict[str, Any]:
    """Validate parametric research flags, allow low-Re share in [0, 1], and reject high-Re extrapolation."""
    if type(allow_nu_re_extrapolation) is not bool:
        raise ValueError('allow_nu_re_extrapolation must be a boolean')
    if allow_nu_re_extrapolation:
        raise ValueError(
            'allow_nu_re_extrapolation is forbidden on the parametric optimization path'
        )
    if type(allow_df_speed_admission) is not bool:
        raise ValueError('allow_df_speed_admission must be a boolean')
    if type(allow_calibration_transfer) is not bool:
        raise ValueError('allow_calibration_transfer must be a boolean')
    low_re_corner_settings(allow_low_re_corners, max_low_re_heat_share)
    return {
        'allow_nu_re_extrapolation': False,
        'allow_low_re_corners': allow_low_re_corners,
        'max_low_re_heat_share': float(max_low_re_heat_share),
        'allow_df_speed_admission': allow_df_speed_admission,
        'allow_calibration_transfer': allow_calibration_transfer,
    }


def validate_fine_metric_tol(fine_metric_tol: float) -> float:
    """Enforce the 1% heat/temperature final-check gate ceiling (callers may tighten, never loosen)."""
    if (isinstance(fine_metric_tol, bool)
            or not isinstance(fine_metric_tol, (int, float))
            or not math.isfinite(fine_metric_tol)
            or fine_metric_tol <= 0.0
            or float(fine_metric_tol) > FINE_METRIC_TOL):
        raise ValueError(
            f'fine_metric_tol must be in (0, {FINE_METRIC_TOL}]; '
            f'the 1% heat/temperature final-check gate can only be tightened, got {fine_metric_tol!r}'
        )
    return float(fine_metric_tol)


def validate_fine_dp_metric_tol(fine_dp_metric_tol: float) -> float:
    """Enforce the 2% pressure-drop final-check gate ceiling (callers may tighten, never loosen)."""
    if (isinstance(fine_dp_metric_tol, bool)
            or not isinstance(fine_dp_metric_tol, (int, float))
            or not math.isfinite(fine_dp_metric_tol)
            or fine_dp_metric_tol <= 0.0
            or float(fine_dp_metric_tol) > FINE_DP_METRIC_TOL):
        raise ValueError(
            f'fine_dp_metric_tol must be in (0, {FINE_DP_METRIC_TOL}]; '
            f'the 2% pressure-drop final-check gate can only be tightened, got {fine_dp_metric_tol!r}'
        )
    return float(fine_dp_metric_tol)


def validate_strict_refinement(coarse: Sequence[int], fine: Sequence[int]) -> None:
    """Require strict refinement in every direction (Nx, Ny, Nz)."""
    if len(coarse) != 3 or len(fine) != 3:
        raise ValueError('coarse and fine grids must each contain 3 axis counts (Nx, Ny, Nz)')
    if not all(
        type(c) is int and type(f) is int and c >= 2 and f > c
        for c, f in zip(coarse, fine)
    ):
        raise ValueError(
            f'fine_grid {tuple(fine)} must strictly refine coarse_grid {tuple(coarse)} '
            'in every direction (Nx, Ny, Nz)'
        )


def drag_source_entry(side: str, df_app_side: Any, df_meta_side: Any, df_mode: str | None) -> dict[str, Any]:
    """Merge base df_metadata with per-side df_application and flag conflicts."""
    merged: dict[str, Any] = {}
    if df_mode:
        merged['mode'] = str(df_mode)
    conflict = False
    if isinstance(df_app_side, Mapping) and isinstance(df_meta_side, Mapping):
        for key in ('campaign', 'scope', 'scale_F_mode', 'scale_F_sha256'):
            av, mv = df_app_side.get(key), df_meta_side.get(key)
            if av is not None and mv is not None and av != mv:
                conflict = True
        for key in ('scale_K', 'scale_F', 'scale_F_min', 'scale_F_max'):
            av, mv = df_app_side.get(key), df_meta_side.get(key)
            if (av is not None and mv is not None and not isinstance(av, bool) and not isinstance(mv, bool)
                    and isinstance(av, (int, float)) and isinstance(mv, (int, float))
                    and not math.isclose(float(av), float(mv), rel_tol=1e-12, abs_tol=1e-15)):
                conflict = True
        if ((df_app_side.get('scale_F_mode') == 'field' and df_meta_side.get('scale_F') is not None)
                or (df_meta_side.get('scale_F_mode') == 'field' and df_app_side.get('scale_F') is not None)):
            conflict = True
    if isinstance(df_meta_side, Mapping) and 'applied_cF' in df_meta_side:
        def _cf_bounds(value: Any) -> tuple[float, float] | None:
            if isinstance(value, Mapping):
                lo, hi = value.get('min'), value.get('max')
                if (not isinstance(lo, bool) and not isinstance(hi, bool)
                        and isinstance(lo, (int, float)) and isinstance(hi, (int, float))
                        and math.isfinite(float(lo)) and math.isfinite(float(hi))
                        and float(lo) <= float(hi)):
                    return (float(lo), float(hi))
                return None
            if not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value)):
                scalar = float(value)
                return (scalar, scalar)
            return None

        meta_bounds = _cf_bounds(df_meta_side.get('applied_cF'))
        app_cf = df_app_side.get('applied_cF') if isinstance(df_app_side, Mapping) else None
        if meta_bounds is None:
            conflict = True
        elif app_cf is not None:
            app_bounds = _cf_bounds(app_cf)
            if (app_bounds is None
                    or not math.isclose(meta_bounds[0], app_bounds[0], rel_tol=1e-12, abs_tol=1e-15)
                    or not math.isclose(meta_bounds[1], app_bounds[1], rel_tol=1e-12, abs_tol=1e-15)):
                conflict = True
    for src in (df_meta_side, df_app_side):
        if not isinstance(src, Mapping):
            continue
        for key in ('mode', 'campaign', 'scope', 'application_scope', 'transfer_policy',
                    'geometry_application', 'scale_K', 'scale_F', 'scale_F_mode',
                    'scale_F_min', 'scale_F_max', 'scale_F_sha256', 'extrapolated'):
            if key in src and src[key] is not None:
                merged[key] = src[key]
    if merged.get('scale_F_mode') == 'field':
        merged.pop('scale_F', None)
    if conflict:
        merged['source_conflict'] = True
    return merged


def known_side_source_key(entry: Any) -> tuple[str | None, str | None, str | None] | None:
    """Return canonical (mode, campaign, scope) key only when campaign or scope is known."""
    if not isinstance(entry, Mapping):
        return None
    if entry.get('campaign') is None and entry.get('scope') is None:
        return None
    return (
        str(entry['mode']) if entry.get('mode') is not None else None,
        str(entry['campaign']) if entry.get('campaign') is not None else None,
        str(entry['scope']) if entry.get('scope') is not None else None,
    )


def format_side_source_key(side: str, key: tuple[str | None, str | None, str | None]) -> str:
    """Format one side's canonical drag-source key."""
    mode, campaign, scope = key
    return f'{side}={campaign or mode or "unknown"}/{scope or "unknown"}'


def _row_drag_sources(row: Mapping[str, Any]) -> Mapping[str, Any]:
    el = row.get('eligibility')
    if isinstance(el, Mapping):
        ds = el.get('drag_sources')
        if isinstance(ds, Mapping) and ds:
            return ds
    direct = row.get('drag_sources')
    if isinstance(direct, Mapping):
        return direct
    return {}


def collect_per_side_drag_sources(
    conditions: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], bool, list[str]]:
    """Collect known per-side drag sources and verify single-basis consistency per side.

    Report a mismatch only when the same side (A or B) has two known and different
    sources. Never treat an unknown side (for example after a failure) as a second source.
    """
    known_by_side: dict[str, dict[tuple[str | None, str | None, str | None], dict[str, Any]]] = {
        'A': {}, 'B': {},
    }
    fallback_by_side: dict[str, dict[str, Any]] = {}
    observed_pairs: list[tuple[
        tuple[tuple[str | None, str | None, str | None] | None,
              tuple[str | None, str | None, str | None] | None],
        dict[str, Any],
    ]] = []
    seen_pairs: set[tuple[
        tuple[str | None, str | None, str | None] | None,
        tuple[str | None, str | None, str | None] | None,
    ]] = set()

    for row in conditions:
        ds = _row_drag_sources(row)
        if not isinstance(ds, Mapping):
            continue
        pair_keys: list[tuple[str | None, str | None, str | None] | None] = []
        for side in ('A', 'B'):
            entry = ds.get(side)
            if isinstance(entry, Mapping) and entry and side not in fallback_by_side:
                fallback_by_side[side] = dict(entry)
            key = known_side_source_key(entry)
            pair_keys.append(key)
            if key is not None and key not in known_by_side[side]:
                known_by_side[side][key] = dict(entry)
        pair = (pair_keys[0], pair_keys[1])
        if (pair[0] is not None or pair[1] is not None) and pair not in seen_pairs:
            seen_pairs.add(pair)
            observed_pairs.append((pair, {'A': ds.get('A'), 'B': ds.get('B')}))

    consistent = len(known_by_side['A']) <= 1 and len(known_by_side['B']) <= 1
    merged_sources: dict[str, Any] = {}
    for side in ('A', 'B'):
        if known_by_side[side]:
            merged_sources[side] = next(iter(known_by_side[side].values()))
        elif side in fallback_by_side:
            merged_sources[side] = fallback_by_side[side]

    records: list[dict[str, Any]] = []
    signatures: list[str] = []
    if consistent:
        key_a = next(iter(known_by_side['A']), None)
        key_b = next(iter(known_by_side['B']), None)
        if key_a is not None or key_b is not None:
            sig_parts = []
            if key_a is not None:
                sig_parts.append(format_side_source_key('A', key_a))
            if key_b is not None:
                sig_parts.append(format_side_source_key('B', key_b))
            sig_str = ', '.join(sig_parts)
            signatures.append(sig_str)
            records.append({
                'signature': sig_str,
                'A': merged_sources.get('A'),
                'B': merged_sources.get('B'),
            })
    else:
        for (key_a, key_b), pair_ds in observed_pairs:
            sig_parts = []
            if key_a is not None:
                sig_parts.append(format_side_source_key('A', key_a))
            if key_b is not None:
                sig_parts.append(format_side_source_key('B', key_b))
            sig_str = ', '.join(sig_parts)
            signatures.append(sig_str)
            records.append({
                'signature': sig_str,
                'A': pair_ds.get('A'),
                'B': pair_ds.get('B'),
            })
    return merged_sources, records, consistent, signatures


def detect_transfer_and_extrapolation_flags(
    field_metadata: Mapping[str, Any],
    qualification: Mapping[str, Any],
    claims: Mapping[str, Any],
    acceptance: Mapping[str, Any],
    *,
    max_low_re_heat_share_cap: float = MAX_APPROVED_LOW_RE_HEAT_SHARE,
    allow_low_re_within_margin: bool = False,
) -> dict[str, Any]:
    """Detect transfer, extrapolation, and research-exception flags with item-by-item matching."""
    if (isinstance(max_low_re_heat_share_cap, bool)
            or not isinstance(max_low_re_heat_share_cap, (int, float))
            or not math.isfinite(max_low_re_heat_share_cap)
            or not 0.0 <= float(max_low_re_heat_share_cap) <= 1.0):
        raise ValueError(
            f'max_low_re_heat_share_cap must be in [0, 1], got {max_low_re_heat_share_cap!r}'
        )
    if type(allow_low_re_within_margin) is not bool:
        raise ValueError('allow_low_re_within_margin must be a boolean')
    low_re_cap = float(max_low_re_heat_share_cap)
    transfer_flags: list[str] = []
    transfer_sources: list[dict[str, Any]] = []
    extrapolation_flags: list[str] = []
    df_extrapolation_flags: list[str] = []
    exceptions_used: list[str] = []

    params = field_metadata.get('parameters') or {}
    df_app = params.get('df_application') if isinstance(params, Mapping) else {}
    flow_inputs = params.get('flow_inputs') if isinstance(params, Mapping) else {}
    df_meta = field_metadata.get('df_metadata') if isinstance(field_metadata, Mapping) else {}
    if not isinstance(df_app, Mapping):
        df_app = {}
    if not isinstance(flow_inputs, Mapping):
        flow_inputs = {}
    if not isinstance(df_meta, Mapping):
        df_meta = {}
    meta_mode = df_meta.get('mode') or (params.get('df_mode') if isinstance(params, Mapping) else None)
    from tm1.data_types.persistence_validation import audit_study_rule_c
    study_kind, layer_a, layer_b, rule_c_issues = audit_study_rule_c(field_metadata)
    if rule_c_issues:
        invalid_flag = 'graded_t_provenance_invalid' if study_kind == 'graded_t' else 'graded_l_provenance_invalid'
        transfer_flags.append(invalid_flag)
        transfer_sources.append({
            'side': 'shared',
            'flag': invalid_flag,
            'reason': rule_c_issues[0],
        })
    if layer_a or layer_b:
        study_flag = 'graded_t_uncalibrated_closures' if study_kind == 'graded_t' else 'graded_l_uncalibrated_closures'
        transfer_flags.append(study_flag)
        transfer_sources.append({
            'side': 'shared',
            'flag': study_flag,
        })
        if study_kind == 'graded_lt_sensitivity':
            transfer_flags.append('graded_lt_sensitivity_mode')
            transfer_sources.append({
                'side': 'shared',
                'flag': 'graded_lt_sensitivity_mode',
            })

    drag_sources: dict[str, Any] = {}
    for side in ('A', 'B'):
        merged_side = drag_source_entry(side, df_app.get(side), df_meta.get(side), meta_mode)
        if merged_side:
            drag_sources[side] = merged_side
            if merged_side.get('source_conflict'):
                conflict_flag = f'{side}:drag_source_conflict'
                if conflict_flag not in transfer_flags:
                    transfer_flags.append(conflict_flag)
                    transfer_sources.append({'side': side, 'flag': conflict_flag})
        fi_side = flow_inputs.get(side)
        fi_meta = fi_side.get('metadata') if isinstance(fi_side, Mapping) else None
        for src in (df_app.get(side), df_meta.get(side), fi_meta):
            if not isinstance(src, Mapping):
                continue
            policy = src.get('transfer_policy')
            if policy:
                flag = f'{side}:transfer_policy={policy}'
                if flag not in transfer_flags:
                    transfer_flags.append(flag)
                    transfer_sources.append({
                        'side': side,
                        'transfer_policy': policy,
                        'campaign': src.get('campaign'),
                        'scope': src.get('scope'),
                    })
            for flag_key in ('size_transfer', 'port_transfer', 'geometry_extrapolation'):
                if src.get(flag_key):
                    flag = f'{side}:{flag_key}'
                    if flag not in transfer_flags:
                        transfer_flags.append(flag)
                        transfer_sources.append({
                            'side': side,
                            'flag': flag_key,
                            'campaign': src.get('campaign'),
                            'scope': src.get('scope'),
                        })
            raw_flags = src.get('transfer_flags')
            flag_items = (
                list(raw_flags) if isinstance(raw_flags, (list, tuple))
                else [raw_flags] if isinstance(raw_flags, str)
                else []
            )
            for item in flag_items:
                label = str(item).strip()
                if not label:
                    continue
                mapped = df_transfer_flag_name(label)
                flag = f'{side}:{mapped}' if mapped is not None else f'{side}:transfer_flag={label}'
                if flag not in transfer_flags:
                    transfer_flags.append(flag)
                    transfer_sources.append({
                        'side': side,
                        'flag': mapped or label,
                        'campaign': src.get('campaign'),
                        'scope': src.get('scope'),
                    })
            if src.get('extrapolated') is True:
                flag = f'{side}:df_velocity_extrapolated'
                if flag not in df_extrapolation_flags:
                    df_extrapolation_flags.append(flag)
                    extrapolation_flags.append(flag)

    if df_meta.get('transfer_policy'):
        policy = df_meta['transfer_policy']
        flag = f'df_metadata:transfer_policy={policy}'
        if flag not in transfer_flags:
            transfer_flags.append(flag)
    raw_top_flags = df_meta.get('transfer_flags')
    top_items = (
        list(raw_top_flags) if isinstance(raw_top_flags, (list, tuple))
        else [raw_top_flags] if isinstance(raw_top_flags, str)
        else []
    )
    for item in top_items:
        label = str(item).strip()
        if label:
            flag = f'df_metadata:transfer_flag={label}'
            if flag not in transfer_flags:
                transfer_flags.append(flag)

    for section in ('design', 'optimization'):
        sec_map = qualification.get(section)
        if not isinstance(sec_map, Mapping):
            continue
        for raw_flag in sec_map.get('transfer_flags') or ():
            flag = str(raw_flag)
            if flag not in transfer_flags:
                transfer_flags.append(flag)
        for raw_flag in sec_map.get('speed_extrapolation_flags') or ():
            flag = str(raw_flag)
            if flag not in df_extrapolation_flags:
                df_extrapolation_flags.append(flag)
            if flag not in extrapolation_flags:
                extrapolation_flags.append(flag)

    extrapolated_range_rows: list[Mapping[str, Any]] = []
    for row in claims.get('ranges', ()):
        if not isinstance(row, Mapping):
            continue
        status = row.get('status')
        if row.get('extrapolated') is True or (status is not None and status != 'within_original'):
            extrapolated_range_rows.append(row)
            src_str = '/'.join(str(part) for part in (row.get('source') or ()))
            extrapolation_flags.append(f"{row.get('group')}:{row.get('side')}:{src_str}:{status}")

    corner = acceptance.get('low_re_corners')
    low_re_heat_share: dict[str, float | None] = {'A': None, 'B': None}
    corner_approved = False
    matched_corner_keys: set[tuple[str, str, tuple[str, ...], str]] = set()
    cap_violations: list[str] = []

    if isinstance(corner, Mapping):
        raw_limit = corner.get('max_heat_share')
        limit_ok = (
            not isinstance(raw_limit, bool)
            and isinstance(raw_limit, (int, float))
            and math.isfinite(raw_limit)
            and 0.0 <= float(raw_limit) <= low_re_cap
        )
        eff_limit = float(raw_limit) if limit_ok else low_re_cap
        sides = corner.get('sides') or {}
        for side in ('A', 'B'):
            if isinstance(sides, Mapping) and side in sides and isinstance(sides[side], Mapping) and 'heat_share' in sides[side]:
                val = float(sides[side]['heat_share'])
                low_re_heat_share[side] = val
                if not math.isfinite(val) or val < 0.0 or val > low_re_cap:
                    if low_re_cap == MAX_APPROVED_LOW_RE_HEAT_SHARE:
                        cap_violations.append(
                            f'{side}:low_re_heat_share_exceeds_5pct_cap({val:.5f}>{low_re_cap:.2f})'
                        )
                    else:
                        cap_violations.append(
                            f'{side}:low_re_heat_share_exceeds_cap({val:.5f}>{low_re_cap:.2f})'
                        )
                elif corner.get('passed') is True and limit_ok and val > eff_limit:
                    cap_violations.append(
                        f'{side}:low_re_heat_share_exceeds_limit({val:.5f}>{eff_limit:.5f})'
                    )
        if not limit_ok:
            if low_re_cap == MAX_APPROVED_LOW_RE_HEAT_SHARE:
                cap_violations.append(f'low_re_corner_limit_exceeds_5pct_cap({raw_limit!r})')
            else:
                cap_violations.append(f'low_re_corner_limit_exceeds_cap({raw_limit!r}>{low_re_cap:.2f})')
        outside_checks = corner.get('outside_checks') or ()
        if (corner.get('passed') is True
                and limit_ok
                and not cap_violations
                and all(low_re_heat_share[s] is not None for s in ('A', 'B'))
                and bool(outside_checks)):
            all_low_re_checks = True
            for chk in outside_checks:
                if not isinstance(chk, Mapping):
                    all_low_re_checks = False
                    break
                src = tuple(str(p) for p in (chk.get('source') or ()))
                status = chk.get('status')
                base_ok = (
                    chk.get('group') == 'final'
                    and chk.get('quantity') == 'Re'
                    and len(src) == 3
                    and src[0] in ('nu', 'nu_raw')
                    and chk.get('side') in ('A', 'B')
                )
                if not allow_low_re_within_margin:
                    row_ok = base_ok and status == 'outside_limit'
                elif base_ok and status in ('outside_limit', 'within_margin'):
                    bnds = chk.get('bounds')
                    cmin = chk.get('minimum')
                    cmax = chk.get('maximum')
                    side_key = str(chk['side'])
                    param_fluid = params.get('fluid_type_' + side_key) if isinstance(params, Mapping) else None
                    param_topo = params.get('tpms_type') if isinstance(params, Mapping) else None
                    if (
                        chk.get('constraint', 'parameter') == 'parameter'
                        and src[1] in ('air', 'water')
                        and src[2] in ('Gyroid', 'Diamond')
                        and (param_fluid is None or src[1] == param_fluid)
                        and (param_topo is None or src[2] == param_topo)
                        and isinstance(bnds, (list, tuple)) and len(bnds) == 2
                        and isinstance(cmin, (list, tuple)) and len(cmin) >= 1
                        and isinstance(cmax, (list, tuple)) and len(cmax) >= 1
                    ):
                        lo_b = _finite_real(bnds[0])
                        hi_b = _finite_real(bnds[1])
                        obs_min = _finite_real(cmin[0])
                        obs_max = _finite_real(cmax[0])
                        ab = chk.get('allowed_bounds')
                        ab_ok = True
                        if ab is not None:
                            if not isinstance(ab, (list, tuple)) or len(ab) != 2:
                                ab_ok = False
                            else:
                                ab_lo = _finite_real(ab[0])
                                if ab_lo is None or obs_min is None:
                                    ab_ok = False
                                else:
                                    ab_lo_margin = math.nextafter(ab_lo, -math.inf)
                                    if status == 'within_margin':
                                        ab_ok = obs_min >= ab_lo_margin
                                    else:
                                        ab_ok = obs_min < ab_lo_margin
                        elif status == 'outside_limit':
                            ab_ok = False
                        row_ok = (
                            ab_ok
                            and lo_b is not None and hi_b is not None
                            and obs_min is not None and obs_max is not None
                            and 0.0 <= obs_min < lo_b and obs_max <= hi_b
                        )
                    else:
                        row_ok = False
                else:
                    row_ok = False
                if not row_ok:
                    all_low_re_checks = False
                    break
                matched_corner_keys.add((str(chk['group']), str(chk['side']), src, str(status)))
            corner_approved = all_low_re_checks and bool(matched_corner_keys)

    design_qual = qualification.get('design') or {}
    opt_qual = qualification.get('optimization') or {}
    model_scope_qual = qualification.get('model_scope') or {}

    design_eligible = design_qual.get('eligible') is True
    design_status = design_qual.get('status')
    design_reasons = [str(r) for r in (design_qual.get('reasons') or ())]
    design_reqs = design_qual.get('requirements') if isinstance(design_qual.get('requirements'), Mapping) else {}
    strict_opt_passed = opt_qual.get('passed') is True
    opt_status = opt_qual.get('status')
    opt_reasons = [str(r) for r in (opt_qual.get('reasons') or ())]
    opt_deferred = [str(r) for r in (opt_qual.get('deferred') or ())]
    model_scope_ok = (not model_scope_qual) or (model_scope_qual.get('passed') is True)
    research_admitted = acceptance.get('passed') is True

    formal_eligible = (
        design_eligible
        and (design_status is None or design_status == 'eligible')
        and all(v is True for v in design_reqs.values())
        and strict_opt_passed
        and not opt_deferred
        and model_scope_ok
        and not transfer_flags
        and not extrapolation_flags
        and claims.get('extrapolated') is not True
    )

    transfer_adm = acceptance.get('calibration_transfer')
    approved_transfer_flags: set[str] = set()
    transfer_exceptions: list[str] = []
    if isinstance(transfer_adm, Mapping) and transfer_adm.get('passed') is True:
        for item in transfer_adm.get('admitted_flags') or ():
            approved_transfer_flags.add(str(item))
        for item in transfer_adm.get('exceptions') or ():
            text = str(item)
            if text in ('size_transfer', 'unknown_port_transfer', 'water_geometry_transfer',
                        'air_geometry_transfer', 'graded_t_per_cell_rule_c',
                        'graded_t_uncalibrated_closures', 'graded_l_per_cell_rule_c',
                        'graded_l_uncalibrated_closures', 'graded_lt_sensitivity',
                        'graded_lt_sensitivity_mode'):
                transfer_exceptions.append(text)

    speed_adm = acceptance.get('df_speed_admission')
    approved_speed_flags: set[str] = set()
    matched_speed_keys: set[tuple[str, str, tuple[str, ...], str]] = set()
    speed_approved = False
    if isinstance(speed_adm, Mapping) and speed_adm.get('passed') is True:
        for item in speed_adm.get('admitted_flags') or ():
            approved_speed_flags.add(str(item))
        for chk in speed_adm.get('admitted_checks') or ():
            if not isinstance(chk, Mapping):
                continue
            src = tuple(str(p) for p in (chk.get('source') or ()))
            if (chk.get('group') == 'inlet'
                    and chk.get('quantity') == 'inlet u'
                    and len(src) == 3
                    and src[0] == 'df-experimental'
                    and chk.get('side') in ('A', 'B')):
                matched_speed_keys.add((str(chk['group']), str(chk['side']), src, str(chk['status'])))
        for side_key, side_info in (speed_adm.get('sides') or {}).items():
            if not isinstance(side_info, Mapping):
                continue
            fluid = side_info.get('fluid')
            topo = side_info.get('topology')
            status = side_info.get('status')
            if side_key in ('A', 'B') and fluid and topo and status in ('outside_limit', 'within_margin'):
                matched_speed_keys.add(('inlet', str(side_key), ('df-experimental', str(fluid), str(topo)), str(status)))
        speed_approved = bool(approved_speed_flags or matched_speed_keys)

    unapproved_rejects: list[str] = []
    matched_by_low_re = False
    matched_by_speed = False
    matched_by_transfer = False
    all_transfer_flags_approved = (
        bool(transfer_flags)
        and all(flag in approved_transfer_flags for flag in transfer_flags)
    )
    all_df_extrap_flags_approved = (
        bool(df_extrapolation_flags)
        and all(flag in approved_speed_flags for flag in df_extrapolation_flags)
    )

    if not formal_eligible:
        unapproved_rejects.extend(cap_violations)
        for item in opt_deferred:
            unapproved_rejects.append(f'deferred_qualification:{item}')
        if not model_scope_ok:
            unapproved_rejects.append('model_scope_not_passed')

        if not design_eligible or (design_status is not None and design_status != 'eligible') or any(v is not True for v in design_reqs.values()):
            non_true_gates = [str(gate) for gate, val in design_reqs.items() if val is not True]
            combined_design_items = list(dict.fromkeys([*design_reasons, *non_true_gates]))
            if not combined_design_items:
                unapproved_rejects.append(f'unverified_design_qualification:{design_status or "unknown"}')
            else:
                for reason in combined_design_items:
                    if reason == 'applicability' and (corner_approved or speed_approved):
                        if corner_approved:
                            matched_by_low_re = True
                        if speed_approved:
                            matched_by_speed = True
                    elif reason == 'calibration_transfer' and all_transfer_flags_approved:
                        matched_by_transfer = True
                    elif reason == 'speed_extrapolation' and all_df_extrap_flags_approved:
                        matched_by_speed = True
                    else:
                        unapproved_rejects.append(f'design_reject:{reason}')

        if not strict_opt_passed:
            if not opt_reasons:
                unapproved_rejects.append(f'optimization_not_passed:{opt_status or "unknown"}')
            else:
                for reason in opt_reasons:
                    if reason == 'applicability' and (corner_approved or speed_approved):
                        if corner_approved:
                            matched_by_low_re = True
                        if speed_approved:
                            matched_by_speed = True
                    elif reason == 'calibration_transfer' and all_transfer_flags_approved:
                        matched_by_transfer = True
                    elif reason == 'speed_extrapolation' and all_df_extrap_flags_approved:
                        matched_by_speed = True
                    else:
                        unapproved_rejects.append(f'optimization_reject:{reason}')

        if not research_admitted:
            if isinstance(corner, Mapping) and corner.get('reasons'):
                unapproved_rejects.extend(str(r) for r in corner['reasons'])
            elif isinstance(speed_adm, Mapping) and speed_adm.get('reasons'):
                unapproved_rejects.extend(str(r) for r in speed_adm['reasons'])
            elif isinstance(transfer_adm, Mapping) and transfer_adm.get('reasons'):
                unapproved_rejects.extend(str(r) for r in transfer_adm['reasons'])
            elif opt_reasons:
                unapproved_rejects.extend(str(r) for r in opt_reasons)
            else:
                unapproved_rejects.append('research_admission_rejected')

        for flag in transfer_flags:
            if flag in approved_transfer_flags:
                matched_by_transfer = True
            else:
                unapproved_rejects.append(f'unapproved_transfer:{flag}')

        for flag in df_extrapolation_flags:
            if flag in approved_speed_flags:
                matched_by_speed = True
            else:
                unapproved_rejects.append(f'unapproved_extrapolation:{flag}')

        for row in extrapolated_range_rows:
            src = tuple(str(p) for p in (row.get('source') or ()))
            key = (str(row.get('group')), str(row.get('side')), src, str(row.get('status')))
            if corner_approved and key in matched_corner_keys:
                matched_by_low_re = True
            elif speed_approved and key in matched_speed_keys:
                matched_by_speed = True
            else:
                unapproved_rejects.append(
                    f"unapproved_extrapolation:{key[0]}:{key[1]}:{'/'.join(src)}:{key[3]}"
                )

        if claims.get('extrapolated') is True and not extrapolated_range_rows:
            unapproved_rejects.append('unapproved_extrapolation:unspecified')

        if matched_by_low_re and corner_approved:
            exceptions_used.append('low_re_corners')
        if matched_by_speed and speed_approved:
            exceptions_used.append('df_speed_admission')
        if matched_by_transfer and transfer_exceptions:
            exceptions_used.extend(transfer_exceptions)

        if acceptance.get('nu_re_extrapolated') is True and not matched_by_low_re:
            unapproved_rejects.append('unapproved_nu_re_extrapolation')

    exploration_eligible = (
        not formal_eligible
        and research_admitted
        and bool(exceptions_used)
        and not unapproved_rejects
    )

    return {
        'design_eligible': design_eligible,
        'strict_optimization_passed': strict_opt_passed,
        'research_admitted': research_admitted,
        'formal_eligible': formal_eligible,
        'exploration_eligible': exploration_eligible,
        'exceptions_used': list(dict.fromkeys(exceptions_used)),
        'transfer_flags': list(dict.fromkeys(transfer_flags)),
        'transfer_sources': transfer_sources,
        'extrapolation_flags': list(dict.fromkeys(extrapolation_flags)),
        'unapproved_rejects': list(dict.fromkeys(unapproved_rejects)),
        'low_re_heat_share': low_re_heat_share,
        'drag_sources': drag_sources,
    }


def _finite_real(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _validate_policy_mode(mode: str) -> str:
    if type(mode) is not str or mode not in POLICY_MODES:
        raise ValueError(f'unsupported verification policy mode: {mode!r}; expected {POLICY_MODES}')
    return mode


def _normalize_spec_pair(raw: Any) -> tuple[str, str] | None:
    if isinstance(raw, (list, tuple)) and len(raw) == 2 and all(isinstance(v, str) for v in raw):
        return (raw[0], raw[1])
    return None


def _bo_metric_specs_valid(
    coarse: Mapping[str, Any],
    fine: Mapping[str, Any],
    metric_names: Sequence[str],
) -> bool:
    c_specs = coarse.get('metric_specs')
    f_specs = fine.get('metric_specs')
    if not isinstance(c_specs, Mapping) or not isinstance(f_specs, Mapping):
        return False
    expected = bo_expected_metric_specs()
    for name in metric_names:
        exp = expected.get(name)
        if exp is None:
            return False
        if _normalize_spec_pair(c_specs.get(name)) != exp or _normalize_spec_pair(f_specs.get(name)) != exp:
            return False
    return True


def compare_coarse_fine_metrics(
    coarse_conditions: Sequence[Mapping[str, Any]],
    fine_conditions: Sequence[Mapping[str, Any]],
    *,
    rel_tol: float = FINE_METRIC_TOL,
    dp_rel_tol: float = FINE_DP_METRIC_TOL,
    mode: str = 'quick',
    id_key: str = 'case',
) -> dict[str, Any]:
    """Compare coarse and fine metrics across all conditions under an explicit policy mode.

    In ``mode='quick'`` (default), compares FIVE_METRICS (Q_hot_W, dP_hot_Pa, dP_cold_Pa,
    T_out_hot_K, T_out_cold_K), ignores optional metric_specs metadata, and keeps legacy
    Quick condition matching.
    In ``mode='bo'``, compares all six BO_FINE_METRICS (including both Q_A and -Q_B so
    max(rel_diff(Q_A), rel_diff(-Q_B)) <= rel_tol), requires complete current 3D native
    metric_specs (W, Pa, K) on both grids, and enforces exact condition-set equality.
    Heat duties and outlet temperatures (absolute K denominator) use ``rel_tol`` (<= 1%);
    pressure drops (dP_hot_Pa, dP_cold_Pa) use ``dp_rel_tol`` (<= 2%).
    """
    policy_mode = _validate_policy_mode(mode)
    is_bo = policy_mode == 'bo'
    tol = validate_fine_metric_tol(rel_tol)
    dp_tol = validate_fine_dp_metric_tol(dp_rel_tol)
    metric_names = BO_FINE_METRICS if is_bo else FIVE_METRICS
    metric_tols = {
        name: (dp_tol if name in DP_FINE_METRICS else tol)
        for name in metric_names
    }
    coarse_ids = [row[id_key] for row in coarse_conditions]
    fine_ids = [row[id_key] for row in fine_conditions]
    if len(set(coarse_ids)) != len(coarse_ids) or len(set(fine_ids)) != len(fine_ids):
        raise ValueError('duplicate condition IDs are not supported in coarse-to-fine comparison')

    by_case_fine = {row[id_key]: row for row in fine_conditions}
    coarse_id_set = set(coarse_ids)
    per_case: list[dict[str, Any]] = []
    max_rel_diff = 0.0
    max_norm_ratio = -1.0
    limiting_rel_diff = 0.0
    limiting_metric = ''
    limiting_case: Any = None
    all_comparable = True

    for coarse in coarse_conditions:
        case_id = coarse[id_key]
        fine = by_case_fine.get(case_id)
        if (coarse.get('status') != 'completed' or fine is None or fine.get('status') != 'completed'
                or not isinstance(coarse.get('metrics'), Mapping)
                or not isinstance(fine.get('metrics'), Mapping)
                or (is_bo and not _bo_metric_specs_valid(coarse, fine, metric_names))):
            all_comparable = False
            per_case.append({id_key: case_id, 'comparable': False, 'within_tolerance': False, 'rel_diffs': {}})
            continue

        parsed: dict[str, tuple[float, float]] = {}
        invalid = False
        for name in metric_names:
            c_val = _finite_real(coarse['metrics'].get(name))
            f_val = _finite_real(fine['metrics'].get(name))
            if c_val is None or f_val is None:
                invalid = True
                break
            parsed[name] = (c_val, f_val)
        if invalid:
            all_comparable = False
            per_case.append({id_key: case_id, 'comparable': False, 'within_tolerance': False, 'rel_diffs': {}})
            continue

        diffs: dict[str, float] = {}
        case_max = 0.0
        case_within = True
        for name in metric_names:
            c_val, f_val = parsed[name]
            denom = max(abs(f_val), 1e-30)
            rel = abs(c_val - f_val) / denom
            m_tol = metric_tols[name]
            diffs[name] = rel
            if rel > m_tol:
                case_within = False
            if rel > case_max:
                case_max = rel
            if rel > max_rel_diff:
                max_rel_diff = rel
            norm_ratio = rel / m_tol
            if (norm_ratio > max_norm_ratio
                    or (norm_ratio == max_norm_ratio and rel >= limiting_rel_diff)):
                max_norm_ratio = norm_ratio
                limiting_rel_diff = rel
                limiting_metric = name
                limiting_case = case_id

        row_entry: dict[str, Any] = {
            id_key: case_id,
            'comparable': True,
            'within_tolerance': case_within,
            'max_rel_diff': case_max,
            'rel_diffs': diffs,
        }
        if is_bo:
            row_entry['heat_max_rel_diff'] = max(diffs['Q_hot_W'], diffs['Q_cold_uptake_W'])
        per_case.append(row_entry)

    if is_bo:
        for fine in fine_conditions:
            case_id = fine[id_key]
            if case_id not in coarse_id_set:
                all_comparable = False
                per_case.append({
                    id_key: case_id,
                    'comparable': False,
                    'within_tolerance': False,
                    'rel_diffs': {},
                    'reason': 'extra_fine_condition',
                })

    within_tol = all_comparable and bool(per_case) and all(row['within_tolerance'] for row in per_case)
    result: dict[str, Any] = {
        'tolerance_rel': tol,
        'dp_tolerance_rel': dp_tol,
        'metric_tolerances_rel': dict(metric_tols),
        'comparable': all_comparable and bool(per_case),
        'within_tolerance': within_tol,
        'max_rel_diff': max_rel_diff if all_comparable and per_case else None,
        'limiting_rel_diff': limiting_rel_diff if all_comparable and per_case else None,
        'limiting_metric': limiting_metric,
        'limiting_case': limiting_case,
        'per_case': per_case,
    }
    if is_bo:
        result['mode'] = 'bo'
    return result


def summarize_stage_conditions(conditions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate constraints, eligibility, drag sources, exceptions, and timings across one stage."""
    if not conditions:
        return {
            'all_completed': False,
            'constraints_passed': False,
            'worst_margin_norm': None,
            'design_eligible': False,
            'formal_eligible': False,
            'exploration_eligible': False,
            'research_admitted': False,
            'exceptions_used': [],
            'transfer_flags': [],
            'transfer_sources': [],
            'extrapolation_flags': [],
            'unapproved_rejects': ['no_conditions'],
            'low_re_heat_share_max': {'A': None, 'B': None},
            'drag_sources': {},
            'drag_source_signatures': [],
            'total_input_ready_s': 0.0,
        }
    all_completed = all(row.get('status') == 'completed' for row in conditions)
    constraints_passed = all_completed and all(
        bool((row.get('constraints') or {}).get('passed')) for row in conditions
    )
    margins = [
        row['constraints']['worst_margin_norm']
        for row in conditions
        if isinstance(row.get('constraints'), Mapping)
        and row['constraints'].get('worst_margin_norm') is not None
    ]
    design_eligible = all_completed and all(
        bool((row.get('eligibility') or {}).get('design_eligible')) for row in conditions
    )
    research_admitted = all_completed and all(
        bool((row.get('eligibility') or {}).get('research_admitted')) for row in conditions
    )
    exceptions = list(dict.fromkeys(
        item for row in conditions for item in (row.get('eligibility') or {}).get('exceptions_used', ())
    ))
    transfer_flags = list(dict.fromkeys(
        item for row in conditions for item in (row.get('eligibility') or {}).get('transfer_flags', ())
    ))
    transfer_sources = [
        item for row in conditions for item in (row.get('eligibility') or {}).get('transfer_sources', ())
    ]
    extrapolation_flags = list(dict.fromkeys(
        item for row in conditions for item in (row.get('eligibility') or {}).get('extrapolation_flags', ())
    ))
    unapproved_rejects = list(dict.fromkeys(
        item for row in conditions for item in (row.get('eligibility') or {}).get('unapproved_rejects', ())
    ))
    low_re_max: dict[str, float | None] = {}
    for side in ('A', 'B'):
        vals = [
            row['eligibility']['low_re_heat_share'][side]
            for row in conditions
            if isinstance(row.get('eligibility'), Mapping)
            and isinstance(row['eligibility'].get('low_re_heat_share'), Mapping)
            and row['eligibility']['low_re_heat_share'].get(side) is not None
        ]
        low_re_max[side] = max(vals) if vals else None

    drag_sources_first, _records, candidate_drag_consistent, drag_signatures = collect_per_side_drag_sources(
        conditions,
    )
    if not candidate_drag_consistent:
        unapproved_rejects.append(
            'mixed_drag_source_within_candidate:' + ' | '.join(drag_signatures)
        )

    formal_eligible = (
        constraints_passed
        and design_eligible
        and all(bool((row.get('eligibility') or {}).get('formal_eligible')) for row in conditions)
        and not exceptions
        and not transfer_flags
        and not extrapolation_flags
        and not unapproved_rejects
    )
    exploration_eligible = (
        constraints_passed
        and not formal_eligible
        and research_admitted
        and all(
            bool((row.get('eligibility') or {}).get('formal_eligible'))
            or bool((row.get('eligibility') or {}).get('exploration_eligible'))
            for row in conditions
        )
        and bool(exceptions)
        and not unapproved_rejects
    )
    total_input_ready_s = sum(
        float((row.get('timings_s') or {}).get('input_ready_s', 0.0)) for row in conditions
    )
    return {
        'all_completed': all_completed,
        'constraints_passed': constraints_passed,
        'worst_margin_norm': float(min(margins)) if margins else None,
        'design_eligible': design_eligible,
        'formal_eligible': formal_eligible,
        'exploration_eligible': exploration_eligible,
        'research_admitted': research_admitted,
        'exceptions_used': exceptions,
        'transfer_flags': transfer_flags,
        'transfer_sources': transfer_sources,
        'extrapolation_flags': extrapolation_flags,
        'unapproved_rejects': list(dict.fromkeys(unapproved_rejects)),
        'low_re_heat_share_max': low_re_max,
        'drag_sources': drag_sources_first,
        'drag_source_signatures': drag_signatures,
        'total_input_ready_s': total_input_ready_s,
    }


def condition_eligibility_tier(cond: Mapping[str, Any]) -> str:
    """Return 'formal', 'exploration', or 'rejected' for one condition row."""
    el = cond.get('eligibility') or {}
    if el.get('formal_eligible'):
        return 'formal'
    if el.get('exploration_eligible'):
        return 'exploration'
    return 'rejected'


def _grid_counts(row: Mapping[str, Any]) -> tuple[int, int, int] | None:
    grid = row.get('grid')
    if not isinstance(grid, Mapping):
        return None
    counts = (grid.get('Nx'), grid.get('Ny'), grid.get('Nz'))
    if all(type(v) is int and v >= 2 for v in counts):
        return counts[0], counts[1], counts[2]
    return None


def check_fine_grid_flips(
    coarse_conditions: Sequence[Mapping[str, Any]],
    fine_conditions: Sequence[Mapping[str, Any]],
    coarse_summary: Mapping[str, Any],
    fine_summary: Mapping[str, Any],
    comparison: Mapping[str, Any],
    *,
    fine_metric_tol: float = FINE_METRIC_TOL,
    fine_dp_metric_tol: float = FINE_DP_METRIC_TOL,
    mode: str | None = None,
    id_key: str = 'case',
) -> list[str]:
    """Detect fine-grid flips using the same explicit Quick or BO mode as metric comparison.

    When ``mode`` is omitted, inherits ``comparison['mode']`` (defaulting to ``'quick'`` for
    legacy comparison records). In ``'bo'`` mode, always enforces strict 3-axis grid
    refinement, explicit worst_margin_norm sign-flip checks, and extra fine condition checks.
    """
    cmp_mode = _validate_policy_mode(comparison.get('mode', 'quick'))
    if mode is None:
        policy_mode = cmp_mode
    else:
        policy_mode = _validate_policy_mode(mode)
        if cmp_mode != policy_mode:
            raise ValueError(
                f'check_fine_grid_flips mode {policy_mode!r} disagrees with comparison mode {cmp_mode!r}'
            )
    is_bo = policy_mode == 'bo'
    tol = validate_fine_metric_tol(fine_metric_tol)
    dp_tol = validate_fine_dp_metric_tol(fine_dp_metric_tol)
    flip_reasons: list[str] = []
    if not fine_summary['constraints_passed']:
        flip_reasons.append('constraint_flip_on_fine_grid')

    fine_by_case = {row[id_key]: row for row in fine_conditions}
    coarse_ids = {row[id_key] for row in coarse_conditions}
    for c_row in coarse_conditions:
        case_id = c_row[id_key]
        f_row = fine_by_case.get(case_id)
        if f_row is None or f_row.get('status') != 'completed':
            flip_reasons.append(f'fine_condition_failed({id_key}={case_id})')
            continue
        if is_bo:
            c_grid = _grid_counts(c_row)
            f_grid = _grid_counts(f_row)
            if c_grid is None or f_grid is None or not all(f > c for f, c in zip(f_grid, c_grid)):
                flip_reasons.append(f'grid_not_strictly_refined({id_key}={case_id})')
        c_constraints = c_row.get('constraints') or {}
        f_constraints = f_row.get('constraints') or {}
        if bool(c_constraints.get('passed')) != bool(f_constraints.get('passed')):
            flip_reasons.append(f'condition_constraint_flip_on_fine_grid({id_key}={case_id})')
        if is_bo:
            c_margin = _finite_real(c_constraints.get('worst_margin_norm'))
            f_margin = _finite_real(f_constraints.get('worst_margin_norm'))
            if c_margin is not None and f_margin is not None and (c_margin >= 0.0) != (f_margin >= 0.0):
                flip_reasons.append(f'margin_sign_flip_on_fine_grid({id_key}={case_id})')
        c_tier = condition_eligibility_tier(c_row)
        f_tier = condition_eligibility_tier(f_row)
        if c_tier != f_tier:
            flip_reasons.append(f'eligibility_flip_on_fine_grid({id_key}={case_id}:{c_tier}->{f_tier})')
        if bool((c_row.get('eligibility') or {}).get('design_eligible')) != bool((f_row.get('eligibility') or {}).get('design_eligible')):
            flip_reasons.append(f'design_eligibility_flip_on_fine_grid({id_key}={case_id})')
        c_ds = _row_drag_sources(c_row)
        f_ds = _row_drag_sources(f_row)
        for side in ('A', 'B'):
            c_key = known_side_source_key(c_ds.get(side))
            f_key = known_side_source_key(f_ds.get(side))
            if c_key is not None and f_key is not None and c_key != f_key:
                flip_reasons.append(
                    f'drag_source_flip_on_fine_grid({id_key}={case_id}:'
                    f'{format_side_source_key(side, c_key)}->{format_side_source_key(side, f_key)})'
                )

    if is_bo:
        for f_row in fine_conditions:
            case_id = f_row[id_key]
            if case_id not in coarse_ids:
                flip_reasons.append(f'extra_fine_condition({id_key}={case_id})')

    if coarse_summary['formal_eligible'] and not fine_summary['formal_eligible']:
        flip_reasons.append('formal_eligibility_flip_on_fine_grid')
    if coarse_summary['exploration_eligible'] and not fine_summary['exploration_eligible']:
        flip_reasons.append('exploration_eligibility_flip_on_fine_grid')
    if not (fine_summary['formal_eligible'] or fine_summary['exploration_eligible']):
        flip_reasons.append('eligibility_rejected_on_fine_grid')
    if not comparison['within_tolerance']:
        lim_metric = str(comparison.get('limiting_metric') or '')
        lim_tol = dp_tol if lim_metric in DP_FINE_METRICS else tol
        lim_val = comparison.get('limiting_rel_diff', comparison.get('max_rel_diff'))
        flip_reasons.append(
            f'fine_grid_diff_exceeds_{lim_tol * 100:.2g}pct'
            f'({lim_metric}={lim_val})'
        )
    return list(dict.fromkeys(flip_reasons))
