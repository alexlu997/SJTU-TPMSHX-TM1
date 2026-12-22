from __future__ import annotations

from collections.abc import Mapping
from math import inf, isfinite, nextafter

import numpy as np

from tm1.model_configs.model_parameters import df_transfer_flag_name

DEFAULT_MAX_LOW_RE_HEAT_SHARE = 0.05
NO_MEASURED_SPEED_DATA_NOTE = 'no measured data at this speed'


def low_re_corner_settings(allow_low_re_corners: bool = False, max_low_re_heat_share: float = DEFAULT_MAX_LOW_RE_HEAT_SHARE) -> dict[str, object]:
    if type(allow_low_re_corners) is not bool:
        raise ValueError('allow_low_re_corners must be a boolean')
    if type(max_low_re_heat_share) not in (int, float) or not 0 <= max_low_re_heat_share <= 1:
        raise ValueError('max_low_re_heat_share must be a fraction from 0 to 1')
    if not allow_low_re_corners and max_low_re_heat_share == DEFAULT_MAX_LOW_RE_HEAT_SHARE:
        return {}
    return dict(allow_low_re_corners=allow_low_re_corners, max_low_re_heat_share=max_low_re_heat_share)


def research_admission_settings(
    allow_low_re_corners: bool = False,
    max_low_re_heat_share: float = DEFAULT_MAX_LOW_RE_HEAT_SHARE,
    *,
    allow_df_speed_admission: bool = False,
    allow_calibration_transfer: bool = False,
) -> dict[str, object]:
    if type(allow_df_speed_admission) is not bool or type(allow_calibration_transfer) is not bool:
        raise ValueError('admission flags must be booleans')
    policy = low_re_corner_settings(allow_low_re_corners, max_low_re_heat_share)
    if allow_df_speed_admission:
        policy['allow_df_speed_admission'] = True
    if allow_calibration_transfer:
        policy['allow_calibration_transfer'] = True
    return policy


def _side_df_sources(field, side: str) -> list[Mapping[str, object]]:
    metadata = getattr(field, 'metadata', None)
    if not isinstance(metadata, Mapping):
        return []
    params = metadata.get('parameters') if isinstance(metadata.get('parameters'), Mapping) else {}
    sources: list[Mapping[str, object]] = []
    for src in (
        (params.get('df_application') or {}).get(side) if isinstance(params.get('df_application'), Mapping) else None,
        ((params.get('flow_inputs') or {}).get(side) or {}).get('metadata') if isinstance(params.get('flow_inputs'), Mapping) and isinstance((params.get('flow_inputs') or {}).get(side), Mapping) else None,
        (metadata.get('df_metadata') or {}).get(side) if isinstance(metadata.get('df_metadata'), Mapping) else None,
    ):
        if isinstance(src, Mapping):
            sources.append(src)
    return sources


def _collect_recorded_c1_flags(field, qualification) -> tuple[list[str], list[str]]:
    transfer: list[str] = []
    speed: list[str] = []
    add_t = lambda tag: transfer.append(tag) if tag not in transfer else None
    add_s = lambda tag: speed.append(tag) if tag not in speed else None
    for sec in ('design', 'optimization'):
        smap = qualification.get(sec) or {}
        for item in smap.get('transfer_flags') or ():
            add_t(str(item))
        for item in smap.get('speed_extrapolation_flags') or ():
            add_s(str(item))
    metadata = getattr(field, 'metadata', None)
    if not isinstance(metadata, Mapping):
        return transfer, speed
    from tm1.data_types.persistence_validation import audit_study_rule_c
    study_kind, layer_a, layer_b, issues = audit_study_rule_c(metadata, getattr(field, 'grid', None))
    if issues:
        add_t('graded_t_provenance_invalid' if study_kind == 'graded_t' else 'graded_l_provenance_invalid')
    if layer_a or layer_b:
        add_t('graded_t_uncalibrated_closures' if study_kind == 'graded_t' else 'graded_l_uncalibrated_closures')
        if study_kind == 'graded_lt_sensitivity':
            add_t('graded_lt_sensitivity_mode')
    for side in ('A', 'B'):
        for src in _side_df_sources(field, side):
            if isinstance(src.get('transfer_policy'), str) and src['transfer_policy']:
                add_t(f'{side}:transfer_policy={src["transfer_policy"]}')
            for key in ('size_transfer', 'port_transfer', 'geometry_extrapolation'):
                if src.get(key) is True:
                    add_t(f'{side}:{key}')
            raw = src.get('transfer_flags')
            items = raw if isinstance(raw, (list, tuple)) else ([raw] if isinstance(raw, str) else ())
            for item in items:
                label = str(item).strip()
                if label:
                    mapped = df_transfer_flag_name(label)
                    add_t(f'{side}:{mapped}' if mapped else f'{side}:transfer_flag={label}')
            if src.get('extrapolated') is True:
                add_s(f'{side}:df_velocity_extrapolated')
    df_meta = metadata.get('df_metadata')
    if isinstance(df_meta, Mapping):
        if isinstance(df_meta.get('transfer_policy'), str) and df_meta['transfer_policy']:
            add_t(f'df_metadata:transfer_policy={df_meta["transfer_policy"]}')
        raw = df_meta.get('transfer_flags')
        items = raw if isinstance(raw, (list, tuple)) else ([raw] if isinstance(raw, str) else ())
        for item in items:
            if str(item).strip():
                add_t(f'df_metadata:transfer_flag={str(item).strip()}')
    return transfer, speed


def _side_fluid_and_topology(field, side: str) -> tuple[str | None, str | None]:
    meta = getattr(field, 'metadata', None)
    if not isinstance(meta, Mapping):
        return None, None
    params = meta.get('parameters') if isinstance(meta.get('parameters'), Mapping) else {}
    fluid = params.get('fluid_type_' + side)
    topo = params.get('tpms_type')
    if fluid is None and isinstance(meta.get('execution_record'), Mapping):
        sides = meta['execution_record'].get('sides')
        if isinstance(sides, Mapping) and isinstance(sides.get(side), Mapping):
            fluid = sides[side].get('fluid')
    return (str(fluid) if fluid is not None else None, str(topo) if topo is not None else None)


def _is_df_speed_row(row: Mapping[str, object]) -> bool:
    src = tuple(str(x) for x in (row.get('source') or ()))
    return row.get('group') == 'inlet' and row.get('quantity') == 'inlet u' and len(src) == 3 and src[0] == 'df-experimental' and row.get('side') in ('A', 'B')


def _approved_hx_source(fluid: str | None, topology: str | None, sources: list[Mapping[str, object]]) -> tuple[bool, str]:
    if fluid not in ('air', 'water') or topology not in ('Diamond', 'Gyroid'):
        return False, f'unsupported fluid/topology ({fluid}/{topology})'
    from tm1.model_configs.model_parameters import load_preparation_df_parameters
    hx = load_preparation_df_parameters()['hx']
    expected = str(hx['gyroid_air_calibration']['version']) if (fluid == 'air' and topology == 'Gyroid') else 'water-air-hx-7-6'
    matched = False
    for src in sources:
        scope, campaign = src.get('scope'), src.get('campaign')
        if scope is not None and scope != 'HX-effective':
            return False, f'scope={scope!r} is not HX-effective'
        if campaign is not None and campaign != expected:
            return False, f'campaign={campaign!r} != {expected!r}'
        if scope == 'HX-effective' and campaign == expected:
            matched = True
    return (True, '') if matched else (False, f'missing approved HX-effective/{expected} source')


def df_speed_admission(field, qualification, application, outside_rows, transfer_flags):
    from tm1.model_configs.model_parameters import load_preparation_df_parameters
    hx = load_preparation_df_parameters()['hx']
    tol = float(hx['velocity_absolute_tolerance_mps'])
    sides: dict[str, dict[str, object]] = {}
    reasons: list[str] = []
    admitted_checks: list[dict[str, object]] = []
    admitted_flags: list[str] = []
    strict_reasons: list[str] = []
    if qualification['model_scope']['passed'] is not True:
        reasons.append('model_scope')
    if application.get('missing'):
        reasons.append('incomplete applicability evidence')

    def _check_row(side: str, row: Mapping[str, object], require_outside: bool):
        src = tuple(str(x) for x in (row.get('source') or ()))
        if len(src) != 3 or src[0] != 'df-experimental':
            reasons.append(f'{side}: invalid df-experimental source {src!r}')
            return None
        fluid, topo = src[1], src[2]
        ef, et = _side_fluid_and_topology(field, side)
        if fluid != ef or topo != et:
            reasons.append(f'{side}: fluid/topology mismatch ({fluid}/{topo} != {ef}/{et})')
            return None
        ok_hx, why = _approved_hx_source(fluid, topo, _side_df_sources(field, side))
        if not ok_hx:
            reasons.append(f'{side}: {why}')
            return None
        status = str(row.get('status'))
        if status not in (('outside_limit',) if require_outside else ('outside_limit', 'within_margin')):
            reasons.append(f'{side}: status {status!r} not admissible')
            return None
        mn, mx = row.get('minimum'), row.get('maximum')
        if not (isinstance(mn, (list, tuple)) and isinstance(mx, (list, tuple)) and mn and mx):
            reasons.append(f'{side}: missing observed inlet speed')
            return None
        u_min, u_max = float(mn[0]), float(mx[0])
        app_lo, app_hi = (float(v) for v in hx['application_u_mps'][fluid][topo])
        if not (isfinite(u_min) and isfinite(u_max) and app_lo - tol <= u_min and u_max <= app_hi + tol):
            reasons.append(f'{side}: speed [{u_min:g}, {u_max:g}] outside application window ({app_lo}, {app_hi})')
            return None
        cal_lo, cal_hi = (float(v) for v in hx['runtime_u_mps'][fluid][topo])
        if not (u_min < cal_lo - tol or u_max > cal_hi + tol):
            reasons.append(f'{side}: speed inside calibration window ({cal_lo}, {cal_hi})')
            return None
        allowed = row.get('allowed_bounds')
        strict_msg = f'{side}: {fluid}/{topo} inlet u={u_min:g} m/s; {NO_MEASURED_SPEED_DATA_NOTE}'
        return dict(
            fluid=fluid, topology=topo, inlet_u_min_mps=u_min, inlet_u_max_mps=u_max,
            application_window_mps=[app_lo, app_hi], strict_allowed_bounds_mps=list(allowed) if allowed is not None else None,
            status=status, strict_reason=strict_msg, note=NO_MEASURED_SPEED_DATA_NOTE,
        )

    for row in outside_rows:
        if _is_df_speed_row(row):
            side = str(row['side'])
            entry = _check_row(side, row, True)
            if entry is not None:
                strict_reasons.append(str(entry['strict_reason']))
                admitted_checks.append(row)
                sides[side] = entry
    inlet_rows = application.get('checks', {}).get('inlet', ())
    for flag in transfer_flags:
        if not flag.endswith(':df_velocity_extrapolated'):
            continue
        side = flag.split(':', 1)[0]
        if side in sides:
            admitted_flags.append(flag)
            continue
        matched = [dict(group='inlet', **r) for r in inlet_rows if r.get('side') == side and r.get('quantity') == 'inlet u' and tuple(str(x) for x in (r.get('source') or ()))[:1] == ('df-experimental',)]
        if len(matched) != 1:
            reasons.append(f'{side}: missing df-experimental inlet u row for {flag}')
            continue
        entry = _check_row(side, matched[0], False)
        if entry is not None:
            strict_reasons.append(str(entry['strict_reason']))
            sides[side] = entry
            admitted_flags.append(flag)
    return dict(
        passed=not reasons and bool(admitted_checks or admitted_flags),
        sides=sides, note=NO_MEASURED_SPEED_DATA_NOTE,
        strict_reasons=list(dict.fromkeys(strict_reasons)), admitted_checks=admitted_checks,
        admitted_flags=list(dict.fromkeys(admitted_flags)), reasons=list(dict.fromkeys(reasons)),
        design_eligible=qualification['design']['eligible'],
    )


def calibration_transfer_admission(field, qualification, transfer_flags):
    reasons, admitted, exceptions = [], [], []
    if qualification['model_scope']['passed'] is not True:
        reasons.append('model_scope')
    meta = getattr(field, 'metadata', None)
    from tm1.data_types.persistence_validation import audit_study_rule_c
    _, layer_a, layer_b, issues = audit_study_rule_c(meta, getattr(field, 'grid', None))
    if issues:
        reasons.append(f'provenance_invalid:{issues[0]}')
    geom_exc = {
        'water-geometry-transfer': 'water_geometry_transfer',
        'gyroid-air-geometry-transfer': 'air_geometry_transfer',
        'graded-t-per-cell-rule-c': 'graded_t_per_cell_rule_c',
        'graded-l-per-cell-rule-c': 'graded_l_per_cell_rule_c',
        'graded-lt-sensitivity': 'graded_lt_sensitivity',
    }
    for flag in transfer_flags:
        if flag.endswith(':df_velocity_extrapolated'):
            continue
        if flag in ('graded_t_uncalibrated_closures', 'graded_l_uncalibrated_closures', 'graded_lt_sensitivity_mode'):
            if issues or not (layer_a or layer_b):
                reasons.append(f'unapproved_transfer:{flag}')
            else:
                admitted.append(flag)
                exceptions.append(flag)
            continue
        if ':' not in flag:
            reasons.append(f'unapproved_transfer:{flag}')
            continue
        side, kind = flag.split(':', 1)
        fluid, topo = _side_fluid_and_topology(field, side)
        sources = _side_df_sources(field, side)
        ok_hx, why = _approved_hx_source(fluid, topo, sources)
        if not ok_hx:
            reasons.append(f'unapproved_transfer:{flag} ({why})')
        elif kind in ('size_transfer', 'port_transfer'):
            admitted.append(flag)
            exceptions.append('size_transfer' if kind == 'size_transfer' else 'unknown_port_transfer')
        elif kind == 'geometry_extrapolation':
            ga = next((s.get('geometry_application') for s in sources if s.get('geometry_application')), None)
            if ga in geom_exc:
                admitted.append(flag)
                exceptions.append(geom_exc[ga])
            else:
                reasons.append(f'unapproved_transfer:{flag} (unsupported geometry transfer)')
        else:
            reasons.append(f'unapproved_transfer:{flag}')
    return dict(
        passed=not reasons and bool(admitted),
        admitted_flags=list(dict.fromkeys(admitted)),
        exceptions=list(dict.fromkeys(exceptions)),
        reasons=list(dict.fromkeys(reasons)),
        design_eligible=qualification['design']['eligible'],
    )


def corner_heat_share(field, side, checks, volume):
    from tm1.model_configs.model_parameters import load_model_parameters
    from tm1.physical_models.fluid_props import get
    from tm1.physical_models.tpms_calc import nu_re_window
    from tm1.run_control.run_warnings import cache_warning_records, warning_scope

    params = field.metadata['parameters']
    fluid = params['fluid_type_' + side]
    if fluid not in ('air', 'water'):
        raise ValueError('low Re corner admission requires air or water on both sides')
    topology = params['tpms_type']
    lower, upper = nu_re_window(fluid)
    raw = [r for r in checks['final'] if r['side'] == side and tuple(r['source']) == ('nu_raw', fluid, topology) and r['quantity'] == 'Re']
    inlet = [r for r in checks['inlet'] if r['side'] == side and tuple(r['source']) == ('nu', fluid, topology) and r['quantity'] == 'Re']
    if (len(raw) != 1 or not inlet or any(r['captured'] is not True for r in inlet)
            or raw[0]['captured'] is not True or raw[0]['nonfinite']
            or tuple(raw[0]['bounds']) != (lower, upper) or tuple(raw[0]['shape']) != volume.shape
            or raw[0]['size'] != volume.size):
        raise ValueError(f'{side}: incomplete inlet or final Nu Re evidence')
    raw = raw[0]
    if params.get('delta_levelset', 0.) != 0. or params.get('zone_grid_cells'):
        raise ValueError('unverified thermal geometry for low Re corner admission')
    spatial = bool(params.get('continuous_field'))
    geom = params['thermal_geometry']['fields' if spatial else 'uniform']
    diameter, area = np.asarray(geom['D_h']), np.asarray(geom['A_0'])
    length = np.asarray(field.metadata['design_fields']['L_field_m'])
    data = field.fields
    u, v, w, hv, ts, tf = (np.asarray(data[k]) for k in ('uc' + side, 'vc' + side, 'wc' + side, 'h_v' + side, 'Ts', 'T' + side.lower()))
    if any(a.shape != volume.shape or not np.isfinite(a).all() for a in (u, v, w, hv, ts, tf)):
        raise ValueError(f'{side}: missing or invalid final fields')
    mp = load_model_parameters()
    p_abs = np.asarray(data['P_thermal_' + side]) if fluid == 'air' else float(params.get('P_in' + side) or mp['constants']['standard_pressure_pa'])
    speed = np.sqrt(u * u + v * v + w * w) + 1e-12
    fm = get(fluid)
    with warning_scope({}), cache_warning_records(None):
        mu = np.asarray(fm.mu(tf, p_abs), dtype=float)
        k_loc = np.asarray(fm.k(tf, p_abs), dtype=float)
        if fluid == 'air':
            rho = p_abs / (float(mp['envelope']['r_air_default']) * tf)
            pr_loc = np.full(volume.shape, float(mp['nu']['pr_air']), dtype=float)
        else:
            rho = np.asarray(fm.rho(tf, p_abs), dtype=float)
            pr_loc = np.asarray(fm.cp(tf, p_abs), dtype=float) * mu / k_loc
        re_field = rho * speed * diameter / mu
        nu_loc = fm.nu(topology, np.maximum(re_field, 1.0), None, length * 1000.0, diameter * 1000.0, pr_loc)
    hv_mid = area * (np.maximum(nu_loc, float(mp['nu']['laminar_floor'])) * k_loc / diameter)
    if (not np.isfinite(re_field).all()
            or int(np.count_nonzero(re_field < lower)) != raw['low']
            or int(np.count_nonzero(re_field > upper)) != raw['high']
            or not np.isclose(float(re_field.min()), raw['minimum'][0], rtol=1e-9, atol=1e-12)
            or not np.isclose(float(re_field.max()), raw['maximum'][0], rtol=1e-9, atol=1e-12)):
        raise ValueError(f'{side}: reconstructed Re differs from final nu_raw')
    hv_err = float(np.max(np.abs(hv - hv_mid) / np.maximum(np.abs(hv), 1e-30)))
    if not np.all(hv > 0) or hv_err > 1e-6:
        raise ValueError(f'{side}: saved h_v differs from the final Nu Re sample')
    heat = np.abs(hv * (ts - tf) * volume)
    total = float(np.sum(heat))
    if not isfinite(total) or total <= 0:
        raise ValueError(f'{side}: unsigned heat is zero or nonfinite')
    share = min(1.0, float(np.sum(heat[re_field < lower])) / total)
    return dict(fluid=fluid, re_lower=lower, re_min=raw['minimum'][0], re_max=raw['maximum'][0],
                cells_below=raw['low'], cells=raw['size'], heat_share=share, hv_max_relative_error=hv_err)


def _is_low_re_row(field, row: Mapping[str, object], allow_within_margin: bool) -> bool:
    status = row.get('status')
    if status not in (('within_margin', 'outside_limit') if allow_within_margin else ('outside_limit',)):
        return False
    src = tuple(str(x) for x in (row.get('source') or ()))
    params = field.metadata.get('parameters', {}) if isinstance(getattr(field, 'metadata', None), Mapping) else {}
    side = row.get('side')
    if not (row.get('group') == 'final' and row.get('constraint', 'parameter') == 'parameter' and row.get('quantity') == 'Re'
            and len(src) == 3 and src[0] in ('nu', 'nu_raw') and side in ('A', 'B')
            and src[1] == params.get('fluid_type_' + str(side)) and src[2] == params.get('tpms_type')):
        return False
    bnds, mn, mx = row.get('bounds'), row.get('minimum'), row.get('maximum')
    if not (isinstance(bnds, (list, tuple)) and len(bnds) == 2 and isinstance(mn, (list, tuple)) and mn and isinstance(mx, (list, tuple)) and mx):
        return False
    rmin, rmax, lo, hi = float(mn[0]), float(mx[0]), float(bnds[0]), float(bnds[1])
    if rmin < 0.0 or rmax > hi:
        return False
    ab = row.get('allowed_bounds')
    if status == 'outside_limit':
        return ab is not None and len(ab) == 2 and rmin < nextafter(float(ab[0]), -inf)
    return rmin < lo


def low_re_corner_admission(field, qualification, application, outside, limit, *, ignore_reasons=(), allow_within_margin=False):
    sides = {}
    ignored = {'applicability', *ignore_reasons}
    reasons = [k for k in qualification['optimization']['reasons'] if k not in ignored]
    if qualification['model_scope']['passed'] is not True:
        reasons.append('model_scope')
    if application.get('missing') or not outside:
        reasons.append('incomplete applicability evidence')
    for row in outside:
        if not _is_low_re_row(field, row, allow_within_margin):
            reasons.append(f"{row['group']} {row['side']} {'/'.join(row['source'])} outside the permitted range")
    try:
        if field.grid['dimension'] != 3:
            raise ValueError('low Re corner admission requires a full 3D result')
        dx, dy, dz = (np.asarray(field.grid['d' + a]) for a in 'xyz')
        volume = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
        for side in 'AB':
            sides[side] = corner_heat_share(field, side, application['checks'], volume)
            if sides[side]['heat_share'] > limit:
                reasons.append(f'{side}: low Re heat share exceeds the limit')
    except (KeyError, IndexError, TypeError, ValueError) as error:
        reasons.append(f'field evidence: {error}')
    return dict(passed=not reasons, max_heat_share=limit, sides=sides, reasons=list(dict.fromkeys(reasons)),
                outside_checks=outside, design_eligible=qualification['design']['eligible'])


def evaluate_research_acceptance(
    field, qualification, allow_nu_re_extrapolation=False, *,
    corner_limit=None, allow_df_speed_admission=False, allow_calibration_transfer=False, include_low_re_margin=False,
):
    if type(include_low_re_margin) is not bool:
        raise ValueError('include_low_re_margin must be a boolean')
    strict = qualification['optimization']['passed'] is True
    opt_reasons = list(qualification['optimization']['reasons'])
    transfer_flags, speed_flags = _collect_recorded_c1_flags(field, qualification)
    outside, all_outside, expert_nu_rows = [], [], []
    corner = speed_adm = transfer_adm = None
    admitted = False

    if not strict:
        need_app = corner_limit is not None or allow_df_speed_admission or 'applicability' in opt_reasons
        application = None
        if need_app:
            from tm1.data_types.portable_data import mutable_data
            from tm1.postprocess.api import evaluate_applicability
            application = evaluate_applicability(field)
            all_outside = [dict(group=g, **mutable_data(r)) for g, rows in application.get('checks', {}).items() for r in rows if r['within_limit'] is not True]
        df_speed_out = [r for r in all_outside if _is_df_speed_row(r)]
        non_speed_out = [r for r in all_outside if not _is_df_speed_row(r)]
        margin_rows = []
        if include_low_re_margin and corner_limit is not None and application is not None:
            from tm1.data_types.portable_data import mutable_data
            margin_rows = [rc for r in application.get('checks', {}).get('final', ()) if (rc := dict(group='final', **mutable_data(r)))['status'] == 'within_margin' and _is_low_re_row(field, rc, True)]
        if allow_df_speed_admission and application is not None and (df_speed_out or speed_flags):
            speed_adm = df_speed_admission(field, qualification, application, df_speed_out, speed_flags)
        if allow_calibration_transfer and transfer_flags:
            transfer_adm = calibration_transfer_admission(field, qualification, transfer_flags)
        if corner_limit is not None and application is not None:
            base_rows = non_speed_out if (speed_adm and speed_adm['passed']) else all_outside
            corner_rows = [*base_rows, *margin_rows]
            ignore = tuple(r for r, ok in (('calibration_transfer', bool(transfer_adm and transfer_adm['passed'])), ('speed_extrapolation', bool(speed_adm and speed_adm['passed']))) if ok)
            if corner_rows or 'applicability' in opt_reasons:
                corner = low_re_corner_admission(field, qualification, application, corner_rows, corner_limit, ignore_reasons=ignore, allow_within_margin=include_low_re_margin)
        if allow_nu_re_extrapolation and set(opt_reasons) <= {'applicability', 'calibration_transfer', 'speed_extrapolation'} and 'applicability' in opt_reasons and qualification['model_scope']['passed'] is True and application is not None:
            cand = non_speed_out if (speed_adm and speed_adm['passed']) else all_outside
            if cand and not application.get('missing') and all(
                r['status'] == 'outside_limit' and r['quantity'] == 'Re'
                and r.get('constraint', 'parameter') == 'parameter'
                and len(r['source']) == 3 and r['source'][0] in ('nu', 'nu_raw')
                and r['source'][1] in ('air', 'water') and r['source'][2] in ('Gyroid', 'Diamond')
                and r['side'] in ('A', 'B') and r['minimum'][0] >= 0.
                for r in cand
            ):
                expert_nu_rows = cand
        uncovered = []
        for reason in opt_reasons:
            if reason == 'applicability':
                if application is None or application.get('missing') or not all_outside or not ((not df_speed_out or (speed_adm and speed_adm['passed'])) and (not non_speed_out or expert_nu_rows or (corner and corner['passed']))):
                    uncovered.append('applicability')
            elif reason == 'calibration_transfer':
                if not transfer_flags or not (transfer_adm and transfer_adm['passed']) or not set(transfer_flags) <= set(transfer_adm['admitted_flags']):
                    uncovered.append('calibration_transfer')
            elif reason == 'speed_extrapolation':
                if not speed_flags or not (speed_adm and speed_adm['passed']) or not set(speed_flags) <= set(speed_adm['admitted_flags']):
                    uncovered.append('speed_extrapolation')
            else:
                uncovered.append(reason)
        if qualification['model_scope']['passed'] is not True:
            uncovered.append('model_scope')
        if include_low_re_margin and corner is not None and not corner['passed']:
            uncovered.append('low_re_corners')
        admitted = bool(opt_reasons) and not uncovered
        if admitted:
            outside = [*expert_nu_rows, *(corner['outside_checks'] if corner and corner['passed'] else ()), *(speed_adm['admitted_checks'] if speed_adm and speed_adm['passed'] else ())]
    elif include_low_re_margin and corner_limit is not None:
        from tm1.data_types.portable_data import mutable_data
        from tm1.postprocess.api import evaluate_applicability
        application = evaluate_applicability(field)
        margin_rows = [rc for r in application.get('checks', {}).get('final', ()) if (rc := dict(group='final', **mutable_data(r)))['status'] == 'within_margin' and _is_low_re_row(field, rc, True)]
        if margin_rows:
            corner = low_re_corner_admission(field, qualification, application, margin_rows, corner_limit, allow_within_margin=True)
            if corner['passed']:
                admitted, outside = True, list(corner['outside_checks'])

    final_passed = (strict or admitted) and not (include_low_re_margin and corner is not None and not corner['passed'])
    nu_accepted = bool(expert_nu_rows or (corner and corner['passed']))
    verdict: dict[str, object] = dict(
        passed=final_passed, strict_passed=strict, nu_re_extrapolated=nu_accepted and final_passed,
        extrapolation_checks=outside if final_passed else [],
    )
    if corner is not None:
        verdict['low_re_corners'] = corner
    if speed_adm is not None:
        verdict['df_speed_admission'] = speed_adm
    if transfer_adm is not None:
        verdict['calibration_transfer'] = transfer_adm
    if not verdict['passed'] and 'applicability' in opt_reasons and corner is None:
        verdict['outside_checks'] = all_outside
    return verdict
