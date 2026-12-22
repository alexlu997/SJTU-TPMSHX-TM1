from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

from tm1.data_types.metric_spec import full_metric_version
from tm1.model_configs.model_parameters import df_transfer_flag_name
from tm1.postprocess.claims import EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED
from tm1.postprocess.research_admission import DEFAULT_MAX_LOW_RE_HEAT_SHARE, low_re_corner_settings

FINE_METRIC_TOL = 0.01
FINE_DP_METRIC_TOL = 0.02
DP_FINE_METRICS = ('dP_hot_Pa', 'dP_cold_Pa')
MAX_APPROVED_LOW_RE_HEAT_SHARE = DEFAULT_MAX_LOW_RE_HEAT_SHARE
PARAMETRIC_MAX_LOW_RE_HEAT_SHARE = 1.0
FIVE_METRICS = ('Q_hot_W', 'dP_hot_Pa', 'dP_cold_Pa', 'T_out_hot_K', 'T_out_cold_K')
POLICY_MODES = ('quick', 'bo')
BO_FINE_METRICS = ('Q_hot_W', 'Q_cold_uptake_W', 'dP_hot_Pa', 'dP_cold_Pa', 'T_out_hot_K', 'T_out_cold_K')
BO_FINE_METRIC_NATIVE_SPECS: dict[str, tuple[str, str]] = {
    'Q_hot_W': ('Q_A', 'W'), 'Q_cold_uptake_W': ('Q_B', 'W'),
    'dP_hot_Pa': ('dP_A', 'Pa'), 'dP_cold_Pa': ('dP_B', 'Pa'),
    'T_out_hot_K': ('T_out_A', 'K'), 'T_out_cold_K': ('T_out_B', 'K'),
}


def bo_expected_metric_specs() -> dict[str, tuple[str, str]]:
    return {k: (u, full_metric_version(n)) for k, (n, u) in BO_FINE_METRIC_NATIVE_SPECS.items()}


PER_SIDE_ACCURACY_STATEMENT: dict[str, Any] = {
    'air_side': {
        'validation_scope': 'shanghai_straight_air_2026_04_01_16_cases',
        'dp_rmsre_pct': 5.29, 'dp_within_10pct': '15/16', 'q_rmsre_pct': 0.90,
        'note_en': 'Straight air (April 1, 16 cases): pressure-drop RMSRE 5.29% (15/16 within 10%), heat-duty RMSRE 0.90%.',
        'note_zh': '直通空气（4月1日16组）：压降 RMSRE 5.29%（15/16在±10%内），放热量 RMSRE 0.90%（仅针对该台架直通空气，绝不作为双侧精度）。',
    },
    'water_side': {
        'validation_scope': 'shanghai_straight_water_2026_04_07_and_unit_cell_cfd',
        'q_validation_status': EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED,
        'dp_high_flow_rmsre_pct': 0.99, 'dp_high_flow_computable': '9/10', 'dp_high_flow_within_10pct': '9/9',
        'dp_all_positive_rmsre_pct': 15.40, 'dp_all_positive_cases': '14/16',
        'q_april1_all_rmsre_pct': 16.67, 'q_april7_high_flow_rmsre_pct': 20.41, 'nu_gyroid_vs_cfd_rmsre_pct': 10.62,
        'note_en': 'Water-side heat duty has no 10% physical validation yet; high-flow straight water dP RMSRE is 0.99% (9/9 within 10%).',
        'note_zh': '水侧换热量尚未建立10%实物验收；直通水高流量段压降 RMSRE 0.99%（9/9在±10%内，全段正压降14/16组15.40%）。',
    },
    'core_and_transfer_scope': {
        'physical_validation': EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED,
        'note_en': 'Predictions cover core static pressure drop only, without external pipe or manifold losses.',
        'note_zh': '模型仅预测芯体静压降，不含外部管路与集流腔分配损失；非实测尺寸与端口布置无实物验证对照。',
    },
}


def validate_low_re_corner_policy(allow_low_re_corners: bool, max_low_re_heat_share: float) -> None:
    low_re_corner_settings(allow_low_re_corners, max_low_re_heat_share)
    if float(max_low_re_heat_share) > MAX_APPROVED_LOW_RE_HEAT_SHARE:
        raise ValueError(f'max_low_re_heat_share={max_low_re_heat_share} exceeds {MAX_APPROVED_LOW_RE_HEAT_SHARE}')


def validate_parametric_research_policy(
    allow_low_re_corners: bool = False,
    max_low_re_heat_share: float = PARAMETRIC_MAX_LOW_RE_HEAT_SHARE,
    *,
    allow_nu_re_extrapolation: bool = False,
    allow_df_speed_admission: bool = False,
    allow_calibration_transfer: bool = False,
) -> dict[str, Any]:
    if type(allow_nu_re_extrapolation) is not bool:
        raise ValueError('allow_nu_re_extrapolation must be a boolean')
    if allow_nu_re_extrapolation:
        raise ValueError('allow_nu_re_extrapolation is forbidden on the parametric optimization path')
    if type(allow_df_speed_admission) is not bool or type(allow_calibration_transfer) is not bool:
        raise ValueError('admission flags must be booleans')
    low_re_corner_settings(allow_low_re_corners, max_low_re_heat_share)
    return {
        'allow_nu_re_extrapolation': False, 'allow_low_re_corners': allow_low_re_corners,
        'max_low_re_heat_share': float(max_low_re_heat_share),
        'allow_df_speed_admission': allow_df_speed_admission,
        'allow_calibration_transfer': allow_calibration_transfer,
    }


def _validate_tol(val: float, limit: float, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0.0 or float(val) > limit:
        raise ValueError(f'{label} must be in (0, {limit}], got {val!r}')
    return float(val)


def validate_fine_metric_tol(fine_metric_tol: float) -> float:
    return _validate_tol(fine_metric_tol, FINE_METRIC_TOL, 'fine_metric_tol')


def validate_fine_dp_metric_tol(fine_dp_metric_tol: float) -> float:
    return _validate_tol(fine_dp_metric_tol, FINE_DP_METRIC_TOL, 'fine_dp_metric_tol')


def validate_strict_refinement(coarse: Sequence[int], fine: Sequence[int]) -> None:
    if len(coarse) != 3 or len(fine) != 3 or not all(type(c) is int and type(f) is int and c >= 2 and f > c for c, f in zip(coarse, fine)):
        raise ValueError(f'fine_grid {tuple(fine)} must strictly refine coarse_grid {tuple(coarse)} in (Nx, Ny, Nz)')


def drag_source_entry(side: str, df_app_side: Any, df_meta_side: Any, df_mode: str | None) -> dict[str, Any]:
    merged: dict[str, Any] = {'mode': str(df_mode)} if df_mode else {}
    conflict = False
    if isinstance(df_app_side, Mapping) and isinstance(df_meta_side, Mapping):
        for k in ('campaign', 'scope', 'scale_F_mode', 'scale_F_sha256'):
            av, mv = df_app_side.get(k), df_meta_side.get(k)
            if av is not None and mv is not None and av != mv:
                conflict = True
    for src in (df_meta_side, df_app_side):
        if isinstance(src, Mapping):
            for k in ('mode', 'campaign', 'scope', 'application_scope', 'transfer_policy', 'geometry_application',
                      'scale_K', 'scale_F', 'scale_F_mode', 'scale_F_min', 'scale_F_max', 'scale_F_sha256', 'extrapolated'):
                if k in src and src[k] is not None:
                    merged[k] = src[k]
    if merged.get('scale_F_mode') == 'field':
        merged.pop('scale_F', None)
    if conflict:
        merged['source_conflict'] = True
    return merged


def known_side_source_key(entry: Any) -> tuple[str | None, str | None, str | None] | None:
    if not isinstance(entry, Mapping) or (entry.get('campaign') is None and entry.get('scope') is None):
        return None
    return tuple(str(entry[k]) if entry.get(k) is not None else None for k in ('mode', 'campaign', 'scope'))


def format_side_source_key(side: str, key: tuple[str | None, str | None, str | None]) -> str:
    mode, campaign, scope = key
    return f'{side}={campaign or mode or "unknown"}/{scope or "unknown"}'


def _row_drag_sources(row: Mapping[str, Any]) -> Mapping[str, Any]:
    el = row.get('eligibility')
    if isinstance(el, Mapping) and isinstance(el.get('drag_sources'), Mapping) and el['drag_sources']:
        return el['drag_sources']
    return row['drag_sources'] if isinstance(row.get('drag_sources'), Mapping) else {}


def collect_per_side_drag_sources(conditions: Sequence[Mapping[str, Any]]):
    known: dict[str, dict[Any, dict[str, Any]]] = {'A': {}, 'B': {}}
    fallback: dict[str, dict[str, Any]] = {}
    pairs, seen = [], set()
    for row in conditions:
        ds = _row_drag_sources(row)
        pkeys = []
        for s in ('A', 'B'):
            e = ds.get(s)
            if isinstance(e, Mapping) and e and s not in fallback:
                fallback[s] = dict(e)
            k = known_side_source_key(e)
            pkeys.append(k)
            if k is not None and k not in known[s]:
                known[s][k] = dict(e)
        pair = (pkeys[0], pkeys[1])
        if (pair[0] is not None or pair[1] is not None) and pair not in seen:
            seen.add(pair)
            pairs.append((pair, {'A': ds.get('A'), 'B': ds.get('B')}))
    consistent = len(known['A']) <= 1 and len(known['B']) <= 1
    merged = {s: (next(iter(known[s].values())) if known[s] else fallback[s]) for s in ('A', 'B') if known[s] or s in fallback}
    records, sigs = [], []
    entries = [((next(iter(known['A']), None), next(iter(known['B']), None)), merged)] if consistent else pairs
    for (ka, kb), pds in entries:
        if ka is None and kb is None:
            continue
        sig = ', '.join([format_side_source_key('A', ka)] * (ka is not None) + [format_side_source_key('B', kb)] * (kb is not None))
        sigs.append(sig)
        records.append({'signature': sig, 'A': pds.get('A'), 'B': pds.get('B')})
    return merged, records, consistent, sigs


def _finite_real(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def detect_transfer_and_extrapolation_flags(
    field_metadata: Mapping[str, Any], qualification: Mapping[str, Any], claims: Mapping[str, Any], acceptance: Mapping[str, Any],
    *, max_low_re_heat_share_cap: float = MAX_APPROVED_LOW_RE_HEAT_SHARE, allow_low_re_within_margin: bool = False,
) -> dict[str, Any]:
    cap = _finite_real(max_low_re_heat_share_cap)
    if cap is None or not 0.0 <= cap <= 1.0 or type(allow_low_re_within_margin) is not bool:
        raise ValueError('invalid low_re cap or allow_low_re_within_margin')
    transfer_flags: list[str] = []
    transfer_sources: list[dict[str, Any]] = []
    extrap_flags: list[str] = []
    df_extrap_flags: list[str] = []
    exceptions_used: list[str] = []

    params = field_metadata.get('parameters') if isinstance(field_metadata.get('parameters'), Mapping) else {}
    df_app = params.get('df_application') if isinstance(params.get('df_application'), Mapping) else {}
    flow_inputs = params.get('flow_inputs') if isinstance(params.get('flow_inputs'), Mapping) else {}
    df_meta = field_metadata.get('df_metadata') if isinstance(field_metadata.get('df_metadata'), Mapping) else {}
    meta_mode = df_meta.get('mode') or params.get('df_mode')

    from tm1.data_types.persistence_validation import audit_study_rule_c
    study_kind, layer_a, layer_b, rc_issues = audit_study_rule_c(field_metadata)
    if rc_issues:
        f = 'graded_t_provenance_invalid' if study_kind == 'graded_t' else 'graded_l_provenance_invalid'
        transfer_flags.append(f)
        transfer_sources.append({'side': 'shared', 'flag': f, 'reason': rc_issues[0]})
    if layer_a or layer_b:
        f = 'graded_t_uncalibrated_closures' if study_kind == 'graded_t' else 'graded_l_uncalibrated_closures'
        transfer_flags.append(f)
        transfer_sources.append({'side': 'shared', 'flag': f})
        if study_kind == 'graded_lt_sensitivity':
            transfer_flags.append('graded_lt_sensitivity_mode')
            transfer_sources.append({'side': 'shared', 'flag': 'graded_lt_sensitivity_mode'})

    drag_sources: dict[str, Any] = {}
    for side in ('A', 'B'):
        ms = drag_source_entry(side, df_app.get(side), df_meta.get(side), meta_mode)
        if ms:
            drag_sources[side] = ms
            if ms.get('source_conflict'):
                cf = f'{side}:drag_source_conflict'
                if cf not in transfer_flags:
                    transfer_flags.append(cf)
                    transfer_sources.append({'side': side, 'flag': cf})
        fi_s = flow_inputs.get(side)
        fi_meta = fi_s.get('metadata') if isinstance(fi_s, Mapping) else None
        for src in (df_app.get(side), df_meta.get(side), fi_meta):
            if not isinstance(src, Mapping):
                continue
            if src.get('transfer_policy'):
                f = f'{side}:transfer_policy={src["transfer_policy"]}'
                if f not in transfer_flags:
                    transfer_flags.append(f)
                    transfer_sources.append({'side': side, 'transfer_policy': src['transfer_policy'], 'campaign': src.get('campaign'), 'scope': src.get('scope')})
            for fk in ('size_transfer', 'port_transfer', 'geometry_extrapolation'):
                if src.get(fk):
                    f = f'{side}:{fk}'
                    if f not in transfer_flags:
                        transfer_flags.append(f)
                        transfer_sources.append({'side': side, 'flag': fk, 'campaign': src.get('campaign'), 'scope': src.get('scope')})
            raw = src.get('transfer_flags')
            for item in (raw if isinstance(raw, (list, tuple)) else ([raw] if isinstance(raw, str) else ())):
                lbl = str(item).strip()
                if lbl:
                    mp = df_transfer_flag_name(lbl)
                    f = f'{side}:{mp}' if mp else f'{side}:transfer_flag={lbl}'
                    if f not in transfer_flags:
                        transfer_flags.append(f)
                        transfer_sources.append({'side': side, 'flag': mp or lbl, 'campaign': src.get('campaign'), 'scope': src.get('scope')})
            if src.get('extrapolated') is True:
                f = f'{side}:df_velocity_extrapolated'
                if f not in df_extrap_flags:
                    df_extrap_flags.append(f)
                    extrap_flags.append(f)

    for sec in ('design', 'optimization'):
        smap = qualification.get(sec)
        if isinstance(smap, Mapping):
            for f in smap.get('transfer_flags') or ():
                if str(f) not in transfer_flags:
                    transfer_flags.append(str(f))
            for f in smap.get('speed_extrapolation_flags') or ():
                sf = str(f)
                if sf not in df_extrap_flags:
                    df_extrap_flags.append(sf)
                if sf not in extrap_flags:
                    extrap_flags.append(sf)

    extrap_rows = [r for r in claims.get('ranges', ()) if isinstance(r, Mapping) and (r.get('extrapolated') is True or (r.get('status') is not None and r.get('status') != 'within_original'))]
    for r in extrap_rows:
        extrap_flags.append(f"{r.get('group')}:{r.get('side')}:{'/'.join(str(p) for p in (r.get('source') or ()))}:{r.get('status')}")

    corner = acceptance.get('low_re_corners')
    low_re_heat_share: dict[str, float | None] = {'A': None, 'B': None}
    corner_approved = False
    matched_corner_keys: set[tuple[str, str, tuple[str, ...], str]] = set()
    cap_violations: list[str] = []
    if isinstance(corner, Mapping):
        lim = _finite_real(corner.get('max_heat_share'))
        lim_ok = lim is not None and 0.0 <= lim <= cap
        sides_map = corner.get('sides') or {}
        for s in ('A', 'B'):
            if isinstance(sides_map, Mapping) and isinstance(sides_map.get(s), Mapping) and 'heat_share' in sides_map[s]:
                val = float(sides_map[s]['heat_share'])
                low_re_heat_share[s] = val
                if not math.isfinite(val) or val < 0.0 or val > cap:
                    cap_violations.append(f'{s}:low_re_heat_share_exceeds_cap({val:.5f}>{cap:.2f})')
        if not lim_ok:
            cap_violations.append(f'low_re_corner_limit_exceeds_cap({corner.get("max_heat_share")!r})')
        ochks = corner.get('outside_checks') or ()
        if corner.get('passed') is True and lim_ok and not cap_violations and all(low_re_heat_share[s] is not None for s in ('A', 'B')) and ochks:
            for chk in ochks:
                if isinstance(chk, Mapping):
                    matched_corner_keys.add((str(chk.get('group')), str(chk.get('side')), tuple(str(p) for p in (chk.get('source') or ())), str(chk.get('status'))))
            corner_approved = bool(matched_corner_keys)

    dq = qualification.get('design') or {}
    oq = qualification.get('optimization') or {}
    mq = qualification.get('model_scope') or {}
    design_eligible = dq.get('eligible') is True
    strict_opt = oq.get('passed') is True
    model_scope_ok = (not mq) or (mq.get('passed') is True)
    research_admitted = acceptance.get('passed') is True
    dreqs = dq.get('requirements') if isinstance(dq.get('requirements'), Mapping) else {}

    formal_eligible = (
        design_eligible and (dq.get('status') in (None, 'eligible')) and all(v is True for v in dreqs.values())
        and strict_opt and not (oq.get('deferred') or ()) and model_scope_ok
        and not transfer_flags and not extrap_flags and claims.get('extrapolated') is not True
    )
    transfer_adm = acceptance.get('calibration_transfer')
    approved_t = {str(x) for x in (transfer_adm.get('admitted_flags') or ())} if isinstance(transfer_adm, Mapping) and transfer_adm.get('passed') is True else set()
    t_excs = [str(x) for x in (transfer_adm.get('exceptions') or ())] if isinstance(transfer_adm, Mapping) and transfer_adm.get('passed') is True else []
    speed_adm = acceptance.get('df_speed_admission')
    approved_s = {str(x) for x in (speed_adm.get('admitted_flags') or ())} if isinstance(speed_adm, Mapping) and speed_adm.get('passed') is True else set()
    matched_s = set()
    if isinstance(speed_adm, Mapping) and speed_adm.get('passed') is True:
        for chk in speed_adm.get('admitted_checks') or ():
            if isinstance(chk, Mapping):
                matched_s.add((str(chk.get('group')), str(chk.get('side')), tuple(str(p) for p in (chk.get('source') or ())), str(chk.get('status'))))
    speed_approved = bool(approved_s or matched_s)

    unapproved: list[str] = []
    if not formal_eligible:
        unapproved.extend(cap_violations)
        if not model_scope_ok:
            unapproved.append('model_scope_not_passed')
        if not research_admitted:
            unapproved.append('research_admission_rejected')
        for f in transfer_flags:
            if f not in approved_t:
                unapproved.append(f'unapproved_transfer:{f}')
        for f in df_extrap_flags:
            if f not in approved_s:
                unapproved.append(f'unapproved_extrapolation:{f}')
        for r in extrap_rows:
            src = tuple(str(p) for p in (r.get('source') or ()))
            key = (str(r.get('group')), str(r.get('side')), src, str(r.get('status')))
            if not ((corner_approved and key in matched_corner_keys) or (speed_approved and key in matched_s)):
                unapproved.append(f"unapproved_extrapolation:{key[0]}:{key[1]}:{'/'.join(src)}:{key[3]}")
        if corner_approved:
            exceptions_used.append('low_re_corners')
        if speed_approved:
            exceptions_used.append('df_speed_admission')
        if approved_t and t_excs:
            exceptions_used.extend(t_excs)

    exploration_eligible = not formal_eligible and research_admitted and bool(exceptions_used) and not unapproved
    return {
        'design_eligible': design_eligible, 'strict_optimization_passed': strict_opt, 'research_admitted': research_admitted,
        'formal_eligible': formal_eligible, 'exploration_eligible': exploration_eligible,
        'exceptions_used': list(dict.fromkeys(exceptions_used)), 'transfer_flags': list(dict.fromkeys(transfer_flags)),
        'transfer_sources': transfer_sources, 'extrapolation_flags': list(dict.fromkeys(extrap_flags)),
        'unapproved_rejects': list(dict.fromkeys(unapproved)), 'low_re_heat_share': low_re_heat_share, 'drag_sources': drag_sources,
    }


def _validate_policy_mode(mode: str) -> str:
    if type(mode) is not str or mode not in POLICY_MODES:
        raise ValueError(f'unsupported verification policy mode: {mode!r}')
    return mode


def _bo_metric_specs_valid(coarse: Mapping[str, Any], fine: Mapping[str, Any], metric_names: Sequence[str]) -> bool:
    cs, fs = coarse.get('metric_specs'), fine.get('metric_specs')
    if not isinstance(cs, Mapping) or not isinstance(fs, Mapping):
        return False
    exp = bo_expected_metric_specs()
    return all(
        name in exp and tuple(cs.get(name) or ()) == exp[name] and tuple(fs.get(name) or ()) == exp[name]
        for name in metric_names
    )


def compare_coarse_fine_metrics(
    coarse_conditions: Sequence[Mapping[str, Any]], fine_conditions: Sequence[Mapping[str, Any]],
    *, rel_tol: float = FINE_METRIC_TOL, dp_rel_tol: float = FINE_DP_METRIC_TOL, mode: str = 'quick', id_key: str = 'case',
) -> dict[str, Any]:
    is_bo = _validate_policy_mode(mode) == 'bo'
    tol, dp_tol = validate_fine_metric_tol(rel_tol), validate_fine_dp_metric_tol(dp_rel_tol)
    mnames = BO_FINE_METRICS if is_bo else FIVE_METRICS
    mtols = {n: (dp_tol if n in DP_FINE_METRICS else tol) for n in mnames}
    cids, fids = [r[id_key] for r in coarse_conditions], [r[id_key] for r in fine_conditions]
    if len(set(cids)) != len(cids) or len(set(fids)) != len(fids):
        raise ValueError('duplicate condition IDs are not supported in coarse-to-fine comparison')
    by_fine = {r[id_key]: r for r in fine_conditions}
    per_case, max_rel, max_norm, lim_rel, lim_m, lim_c, all_comp = [], 0.0, -1.0, 0.0, '', None, True
    for c in coarse_conditions:
        cid = c[id_key]
        f = by_fine.get(cid)
        if c.get('status') != 'completed' or f is None or f.get('status') != 'completed' or not isinstance(c.get('metrics'), Mapping) or not isinstance(f.get('metrics'), Mapping) or (is_bo and not _bo_metric_specs_valid(c, f, mnames)):
            all_comp = False
            per_case.append({id_key: cid, 'comparable': False, 'within_tolerance': False, 'rel_diffs': {}})
            continue
        parsed = {n: (_finite_real(c['metrics'].get(n)), _finite_real(f['metrics'].get(n))) for n in mnames}
        if any(cv is None or fv is None for cv, fv in parsed.values()):
            all_comp = False
            per_case.append({id_key: cid, 'comparable': False, 'within_tolerance': False, 'rel_diffs': {}})
            continue
        diffs, cmax, cwithin = {}, 0.0, True
        for n, (cv, fv) in parsed.items():
            assert cv is not None and fv is not None
            rel = abs(cv - fv) / max(abs(fv), 1e-30)
            diffs[n] = rel
            cwithin &= rel <= mtols[n]
            cmax, max_rel = max(cmax, rel), max(max_rel, rel)
            nr = rel / mtols[n]
            if nr > max_norm or (nr == max_norm and rel >= lim_rel):
                max_norm, lim_rel, lim_m, lim_c = nr, rel, n, cid
        row = {id_key: cid, 'comparable': True, 'within_tolerance': cwithin, 'max_rel_diff': cmax, 'rel_diffs': diffs}
        if is_bo:
            row['heat_max_rel_diff'] = max(diffs['Q_hot_W'], diffs['Q_cold_uptake_W'])
        per_case.append(row)
    if is_bo:
        for f in fine_conditions:
            if f[id_key] not in set(cids):
                all_comp = False
                per_case.append({id_key: f[id_key], 'comparable': False, 'within_tolerance': False, 'rel_diffs': {}, 'reason': 'extra_fine_condition'})
    within = all_comp and bool(per_case) and all(r['within_tolerance'] for r in per_case)
    out = {
        'tolerance_rel': tol, 'dp_tolerance_rel': dp_tol, 'metric_tolerances_rel': dict(mtols),
        'comparable': all_comp and bool(per_case), 'within_tolerance': within,
        'max_rel_diff': max_rel if all_comp and per_case else None,
        'limiting_rel_diff': lim_rel if all_comp and per_case else None,
        'limiting_metric': lim_m, 'limiting_case': lim_c, 'per_case': per_case,
    }
    if is_bo:
        out['mode'] = 'bo'
    return out


def summarize_stage_conditions(conditions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not conditions:
        return {
            'all_completed': False, 'constraints_passed': False, 'worst_margin_norm': None,
            'design_eligible': False, 'formal_eligible': False, 'exploration_eligible': False,
            'research_admitted': False, 'exceptions_used': [], 'transfer_flags': [], 'transfer_sources': [],
            'extrapolation_flags': [], 'unapproved_rejects': ['no_conditions'],
            'low_re_heat_share_max': {'A': None, 'B': None}, 'drag_sources': {},
            'drag_source_signatures': [], 'total_input_ready_s': 0.0,
        }
    all_done = all(r.get('status') == 'completed' for r in conditions)
    c_pass = all_done and all(bool((r.get('constraints') or {}).get('passed')) for r in conditions)
    margins = [r['constraints']['worst_margin_norm'] for r in conditions if isinstance(r.get('constraints'), Mapping) and r['constraints'].get('worst_margin_norm') is not None]
    d_elig = all_done and all(bool((r.get('eligibility') or {}).get('design_eligible')) for r in conditions)
    r_adm = all_done and all(bool((r.get('eligibility') or {}).get('research_admitted')) for r in conditions)
    excs = list(dict.fromkeys(x for r in conditions for x in (r.get('eligibility') or {}).get('exceptions_used', ())))
    t_flags = list(dict.fromkeys(x for r in conditions for x in (r.get('eligibility') or {}).get('transfer_flags', ())))
    t_srcs = [x for r in conditions for x in (r.get('eligibility') or {}).get('transfer_sources', ())]
    e_flags = list(dict.fromkeys(x for r in conditions for x in (r.get('eligibility') or {}).get('extrapolation_flags', ())))
    unapp = list(dict.fromkeys(x for r in conditions for x in (r.get('eligibility') or {}).get('unapproved_rejects', ())))
    low_re_max = {
        s: max(vals) if (vals := [r['eligibility']['low_re_heat_share'][s] for r in conditions if isinstance(r.get('eligibility'), Mapping) and isinstance(r['eligibility'].get('low_re_heat_share'), Mapping) and r['eligibility']['low_re_heat_share'].get(s) is not None]) else None
        for s in ('A', 'B')
    }
    ds_first, _, consistent, ds_sigs = collect_per_side_drag_sources(conditions)
    if not consistent:
        unapp.append('mixed_drag_source_within_candidate:' + ' | '.join(ds_sigs))
    formal = c_pass and d_elig and all(bool((r.get('eligibility') or {}).get('formal_eligible')) for r in conditions) and not excs and not t_flags and not e_flags and not unapp
    explore = c_pass and not formal and r_adm and all(bool((r.get('eligibility') or {}).get('formal_eligible')) or bool((r.get('eligibility') or {}).get('exploration_eligible')) for r in conditions) and bool(excs) and not unapp
    return {
        'all_completed': all_done, 'constraints_passed': c_pass, 'worst_margin_norm': float(min(margins)) if margins else None,
        'design_eligible': d_elig, 'formal_eligible': formal, 'exploration_eligible': explore, 'research_admitted': r_adm,
        'exceptions_used': excs, 'transfer_flags': t_flags, 'transfer_sources': t_srcs, 'extrapolation_flags': e_flags,
        'unapproved_rejects': list(dict.fromkeys(unapp)), 'low_re_heat_share_max': low_re_max,
        'drag_sources': ds_first, 'drag_source_signatures': ds_sigs,
        'total_input_ready_s': sum(float((r.get('timings_s') or {}).get('input_ready_s', 0.0)) for r in conditions),
    }


def condition_eligibility_tier(cond: Mapping[str, Any]) -> str:
    el = cond.get('eligibility') or {}
    return 'formal' if el.get('formal_eligible') else ('exploration' if el.get('exploration_eligible') else 'rejected')


def check_fine_grid_flips(
    coarse_conditions: Sequence[Mapping[str, Any]], fine_conditions: Sequence[Mapping[str, Any]],
    coarse_summary: Mapping[str, Any], fine_summary: Mapping[str, Any], comparison: Mapping[str, Any],
    *, fine_metric_tol: float = FINE_METRIC_TOL, fine_dp_metric_tol: float = FINE_DP_METRIC_TOL, mode: str | None = None, id_key: str = 'case',
) -> list[str]:
    cmp_mode = _validate_policy_mode(comparison.get('mode', 'quick'))
    policy_mode = cmp_mode if mode is None else _validate_policy_mode(mode)
    if cmp_mode != policy_mode:
        raise ValueError(f'check_fine_grid_flips mode {policy_mode!r} disagrees with comparison mode {cmp_mode!r}')
    tol, dp_tol = validate_fine_metric_tol(fine_metric_tol), validate_fine_dp_metric_tol(fine_dp_metric_tol)
    flips: list[str] = []
    if not fine_summary['constraints_passed']:
        flips.append('constraint_flip_on_fine_grid')
    fine_by = {r[id_key]: r for r in fine_conditions}
    for c in coarse_conditions:
        cid = c[id_key]
        f = fine_by.get(cid)
        if f is None or f.get('status') != 'completed':
            flips.append(f'fine_condition_failed({id_key}={cid})')
            continue
        if bool((c.get('constraints') or {}).get('passed')) != bool((f.get('constraints') or {}).get('passed')):
            flips.append(f'condition_constraint_flip_on_fine_grid({id_key}={cid})')
        ct, ft = condition_eligibility_tier(c), condition_eligibility_tier(f)
        if ct != ft:
            flips.append(f'eligibility_flip_on_fine_grid({id_key}={cid}:{ct}->{ft})')
        if bool((c.get('eligibility') or {}).get('design_eligible')) != bool((f.get('eligibility') or {}).get('design_eligible')):
            flips.append(f'design_eligibility_flip_on_fine_grid({id_key}={cid})')
    if coarse_summary['formal_eligible'] and not fine_summary['formal_eligible']:
        flips.append('formal_eligibility_flip_on_fine_grid')
    if coarse_summary['exploration_eligible'] and not fine_summary['exploration_eligible']:
        flips.append('exploration_eligibility_flip_on_fine_grid')
    if not (fine_summary['formal_eligible'] or fine_summary['exploration_eligible']):
        flips.append('eligibility_rejected_on_fine_grid')
    if not comparison['within_tolerance']:
        lm = str(comparison.get('limiting_metric') or '')
        lt = dp_tol if lm in DP_FINE_METRICS else tol
        flips.append(f'fine_grid_diff_exceeds_{lt * 100:.2g}pct({lm}={comparison.get("limiting_rel_diff", comparison.get("max_rel_diff"))})')
    return list(dict.fromkeys(flips))
