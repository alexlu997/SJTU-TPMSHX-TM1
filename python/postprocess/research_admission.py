"""Evaluate explicit research admission rules on full 3D FieldResult evidence."""
from __future__ import annotations

from collections.abc import Mapping
from math import inf, isfinite, nextafter

import numpy as np

from tm1.model_configs.model_parameters import df_transfer_flag_name

DEFAULT_MAX_LOW_RE_HEAT_SHARE = 0.05
NO_MEASURED_SPEED_DATA_NOTE = 'no measured data at this speed'


def low_re_corner_settings(
    allow_low_re_corners: bool = False,
    max_low_re_heat_share: float = DEFAULT_MAX_LOW_RE_HEAT_SHARE,
) -> dict[str, object]:
    """Return the optional research policy for a study or verification record."""
    if type(allow_low_re_corners) is not bool:
        raise ValueError('allow_low_re_corners must be a boolean')
    if (type(max_low_re_heat_share) not in (int, float)
            or not 0 <= max_low_re_heat_share <= 1):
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
    """Return non-default research admission flags while keeping strict records untouched."""
    if type(allow_df_speed_admission) is not bool:
        raise ValueError('allow_df_speed_admission must be a boolean')
    if type(allow_calibration_transfer) is not bool:
        raise ValueError('allow_calibration_transfer must be a boolean')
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
    params = metadata.get('parameters')
    sources: list[Mapping[str, object]] = []
    if isinstance(params, Mapping):
        df_app = params.get('df_application')
        if isinstance(df_app, Mapping) and isinstance(df_app.get(side), Mapping):
            sources.append(df_app[side])
        flow_inputs = params.get('flow_inputs')
        if isinstance(flow_inputs, Mapping):
            fi = flow_inputs.get(side)
            if isinstance(fi, Mapping) and isinstance(fi.get('metadata'), Mapping):
                sources.append(fi['metadata'])
    df_meta = metadata.get('df_metadata')
    if isinstance(df_meta, Mapping) and isinstance(df_meta.get(side), Mapping):
        sources.append(df_meta[side])
    return sources


def _collect_recorded_c1_flags(field, qualification) -> tuple[list[str], list[str]]:
    transfer_flags: list[str] = []
    speed_flags: list[str] = []

    def _add_transfer(tag: str) -> None:
        if tag not in transfer_flags:
            transfer_flags.append(tag)

    for section in ('design', 'optimization'):
        raw_transfer = (qualification.get(section) or {}).get('transfer_flags') or ()
        for item in raw_transfer:
            _add_transfer(str(item))
        raw_speed = (qualification.get(section) or {}).get('speed_extrapolation_flags') or ()
        for item in raw_speed:
            text = str(item)
            if text not in speed_flags:
                speed_flags.append(text)
    metadata = getattr(field, 'metadata', None)
    if not isinstance(metadata, Mapping):
        return transfer_flags, speed_flags
    from tm1.data_types.persistence_validation import audit_study_rule_c
    study_kind, layer_a, layer_b, rule_c_issues = audit_study_rule_c(metadata, getattr(field, 'grid', None))
    if rule_c_issues:
        _add_transfer('graded_t_provenance_invalid' if study_kind == 'graded_t' else 'graded_l_provenance_invalid')
    if layer_a or layer_b:
        _add_transfer(
            'graded_t_uncalibrated_closures' if study_kind == 'graded_t' else 'graded_l_uncalibrated_closures'
        )
        if study_kind == 'graded_lt_sensitivity':
            _add_transfer('graded_lt_sensitivity_mode')
    for side in ('A', 'B'):
        for src in _side_df_sources(field, side):
            policy = src.get('transfer_policy')
            if isinstance(policy, str) and policy:
                _add_transfer(f'{side}:transfer_policy={policy}')
            for key in ('size_transfer', 'port_transfer', 'geometry_extrapolation'):
                if src.get(key) is True:
                    _add_transfer(f'{side}:{key}')
            raw_flags = src.get('transfer_flags')
            if isinstance(raw_flags, (list, tuple)):
                for item in raw_flags:
                    label = str(item).strip()
                    if not label:
                        continue
                    mapped = df_transfer_flag_name(label)
                    _add_transfer(f'{side}:{mapped}' if mapped is not None else f'{side}:transfer_flag={label}')
            elif isinstance(raw_flags, str) and raw_flags.strip():
                label = raw_flags.strip()
                mapped = df_transfer_flag_name(label)
                _add_transfer(f'{side}:{mapped}' if mapped is not None else f'{side}:transfer_flag={label}')
            if src.get('extrapolated') is True:
                tag = f'{side}:df_velocity_extrapolated'
                if tag not in speed_flags:
                    speed_flags.append(tag)
    df_meta = metadata.get('df_metadata')
    if isinstance(df_meta, Mapping):
        policy = df_meta.get('transfer_policy')
        if isinstance(policy, str) and policy:
            _add_transfer(f'df_metadata:transfer_policy={policy}')
        raw_top = df_meta.get('transfer_flags')
        if isinstance(raw_top, (list, tuple)):
            for item in raw_top:
                label = str(item).strip()
                if label:
                    _add_transfer(f'df_metadata:transfer_flag={label}')
        elif isinstance(raw_top, str) and raw_top.strip():
            _add_transfer(f'df_metadata:transfer_flag={raw_top.strip()}')
    return transfer_flags, speed_flags


def _side_fluid_and_topology(field, side: str) -> tuple[str | None, str | None]:
    metadata = getattr(field, 'metadata', None)
    if not isinstance(metadata, Mapping):
        return None, None
    params = metadata.get('parameters')
    fluid = None
    topology = None
    if isinstance(params, Mapping):
        fluid = params.get('fluid_type_' + side)
        topology = params.get('tpms_type')
    if fluid is None:
        exec_rec = metadata.get('execution_record')
        if isinstance(exec_rec, Mapping):
            sides = exec_rec.get('sides')
            if isinstance(sides, Mapping) and isinstance(sides.get(side), Mapping):
                fluid = sides[side].get('fluid')
    return (str(fluid) if fluid is not None else None,
            str(topology) if topology is not None else None)


def _is_df_speed_row(row: Mapping[str, object]) -> bool:
    source = tuple(str(item) for item in (row.get('source') or ()))
    return (row.get('group') == 'inlet'
            and row.get('quantity') == 'inlet u'
            and len(source) == 3
            and source[0] == 'df-experimental'
            and row.get('side') in ('A', 'B'))


def _speed_within_application_window(fluid: str, topology: str, u_min: float, u_max: float) -> tuple[bool, tuple[float, float] | None]:
    if fluid not in ('air', 'water') or topology not in ('Diamond', 'Gyroid'):
        return False, None
    from tm1.model_configs.model_parameters import load_preparation_df_parameters
    hx = load_preparation_df_parameters()['hx']
    lo, hi = (float(v) for v in hx['application_u_mps'][fluid][topology])
    tol = float(hx['velocity_absolute_tolerance_mps'])
    if not (isfinite(u_min) and isfinite(u_max) and u_min > 0.0 and u_max > 0.0):
        return False, (lo, hi)
    return (lo - tol <= u_min and u_max <= hi + tol), (lo, hi)


def _speed_outside_calibration_window(fluid: str, topology: str, u_min: float, u_max: float) -> tuple[bool, tuple[float, float] | None]:
    """Check whether observed inlet speeds lie outside the measured HX calibration window."""
    if fluid not in ('air', 'water', 'sco2') or topology not in ('Diamond', 'Gyroid'):
        return False, None
    from tm1.model_configs.model_parameters import load_preparation_df_parameters
    hx = load_preparation_df_parameters()['hx']
    bounds = hx['runtime_u_mps'][fluid][topology]
    tol = float(hx['velocity_absolute_tolerance_mps'])
    lo, hi = float(bounds[0]), float(bounds[1])
    outside = (
        isfinite(u_min)
        and isfinite(u_max)
        and (u_min < lo - tol or u_max > hi + tol)
    )
    return outside, (lo, hi)


def df_speed_admission(field, qualification, application, outside_rows, transfer_flags):
    """Admit Decision 1c-A speeds inside application_u_mps while preserving strict speed rejects."""
    sides: dict[str, dict[str, object]] = {}
    reasons: list[str] = []
    admitted_checks: list[dict[str, object]] = []
    admitted_flags: list[str] = []
    strict_reasons: list[str] = []
    if qualification['model_scope']['passed'] is not True:
        reasons.append('model_scope')
    if application.get('missing'):
        reasons.append('incomplete applicability evidence')

    def _validate_speed_row(side: str, row: Mapping[str, object], *, require_outside_gate: bool) -> dict[str, object] | None:
        source = tuple(str(item) for item in (row.get('source') or ()))
        if len(source) != 3 or source[0] != 'df-experimental':
            reasons.append(f'{side}: invalid df-experimental inlet u check source {source!r}')
            return None
        fluid, topology = source[1], source[2]
        expected_fluid, expected_topology = _side_fluid_and_topology(field, side)
        if expected_fluid is None or expected_topology is None:
            reasons.append(f'{side}: missing side fluid/topology metadata for df-experimental admission')
            return None
        if fluid != expected_fluid:
            reasons.append(f'{side}: df-experimental fluid mismatch ({fluid} != {expected_fluid})')
            return None
        if topology != expected_topology:
            reasons.append(f'{side}: df-experimental topology mismatch ({topology} != {expected_topology})')
            return None
        ok_hx, hx_reason = _approved_hx_source(fluid, topology, _side_df_sources(field, side))
        if not ok_hx:
            reasons.append(f'{side}: {hx_reason} for df-experimental speed admission')
            return None
        status = str(row.get('status'))
        valid_statuses = ('outside_limit',) if require_outside_gate else ('outside_limit', 'within_margin')
        if status not in valid_statuses:
            reasons.append(f'{side}: df-experimental status {status!r} is not admissible')
            return None
        minimum = row.get('minimum')
        maximum = row.get('maximum')
        if not (isinstance(minimum, (list, tuple)) and isinstance(maximum, (list, tuple))
                and len(minimum) >= 1 and len(maximum) >= 1):
            reasons.append(f'{side}: missing observed inlet speed for df-experimental admission')
            return None
        u_min, u_max = float(minimum[0]), float(maximum[0])
        within_app, app_bounds = _speed_within_application_window(fluid, topology, u_min, u_max)
        if not within_app:
            reasons.append(
                f'{side}: {fluid}/{topology} speed [{u_min:g}, {u_max:g}] m/s '
                f'outside preparation window {app_bounds}'
            )
            return None
        outside_cal, cal_bounds = _speed_outside_calibration_window(fluid, topology, u_min, u_max)
        if not outside_cal:
            reasons.append(
                f'{side}: {fluid}/{topology} speed [{u_min:g}, {u_max:g}] m/s '
                f'is inside measured calibration window {cal_bounds}'
            )
            return None
        allowed = row.get('allowed_bounds')
        if status == 'outside_limit':
            if not (isinstance(allowed, (list, tuple)) and len(allowed) == 2):
                reasons.append(f'{side}: missing strict admission gate bounds for df-experimental admission')
                return None
            gate_lo, gate_hi = float(allowed[0]), float(allowed[1])
            if not (u_min < gate_lo or u_max > gate_hi):
                reasons.append(
                    f'{side}: {fluid}/{topology} speed [{u_min:g}, {u_max:g}] m/s '
                    f'is not outside strict admission gate ({gate_lo:g}, {gate_hi:g})'
                )
                return None
            strict_msg = (
                f'{side}: {fluid}/{topology} inlet u={u_min:g} m/s outside admission margin gate '
                f'({gate_lo:g}, {gate_hi:g}) m/s; {NO_MEASURED_SPEED_DATA_NOTE}'
            )
        else:
            # status == 'within_margin': inside the admission margin gate, outside measured calibration window.
            if cal_bounds is None:
                reasons.append(f'{side}: missing measured calibration window bounds for df-experimental admission')
                return None
            if isinstance(allowed, (list, tuple)) and len(allowed) == 2:
                gate_lo, gate_hi = float(allowed[0]), float(allowed[1])
                if u_min < gate_lo or u_max > gate_hi:
                    reasons.append(
                        f'{side}: {fluid}/{topology} speed [{u_min:g}, {u_max:g}] m/s '
                        f'does not match within_margin gate ({gate_lo:g}, {gate_hi:g})'
                    )
                    return None
            cal_lo, cal_hi = cal_bounds
            strict_msg = (
                f'{side}: {fluid}/{topology} inlet u={u_min:g} m/s inside admission margin gate '
                f'but outside measured calibration window ({cal_lo:g}, {cal_hi:g}) m/s; '
                f'{NO_MEASURED_SPEED_DATA_NOTE}'
            )
        return dict(
            fluid=fluid,
            topology=topology,
            inlet_u_min_mps=u_min,
            inlet_u_max_mps=u_max,
            application_window_mps=list(app_bounds) if app_bounds is not None else None,
            strict_allowed_bounds_mps=list(allowed) if allowed is not None else None,
            status=status,
            strict_reason=strict_msg,
            note=NO_MEASURED_SPEED_DATA_NOTE,
        )

    for row in outside_rows:
        if not _is_df_speed_row(row):
            continue
        side = str(row['side'])
        entry = _validate_speed_row(side, row, require_outside_gate=True)
        if entry is None:
            continue
        strict_reasons.append(str(entry['strict_reason']))
        admitted_checks.append(row)
        sides[side] = entry

    # Also match <side>:df_velocity_extrapolated flags against a real df-experimental inlet u check row
    # (including within_margin speeds outside runtime_u and inside [0.9*lo, 1.1*hi]). No metadata-only approval.
    inlet_rows = application.get('checks', {}).get('inlet', ())
    for flag in transfer_flags:
        if not flag.endswith(':df_velocity_extrapolated'):
            continue
        side = flag.split(':', 1)[0]
        if side not in ('A', 'B'):
            reasons.append(f'invalid df velocity flag: {flag}')
            continue
        if side in sides:
            admitted_flags.append(flag)
            continue
        matched_inlet = [
            dict(group='inlet', **row) for row in inlet_rows
            if row.get('side') == side
            and row.get('quantity') == 'inlet u'
            and tuple(str(x) for x in (row.get('source') or ()))[:1] == ('df-experimental',)
        ]
        if len(matched_inlet) != 1:
            reasons.append(f'{side}: missing df-experimental inlet u check row for {flag}')
            continue
        entry = _validate_speed_row(side, matched_inlet[0], require_outside_gate=False)
        if entry is None:
            continue
        strict_reasons.append(str(entry['strict_reason']))
        sides[side] = entry
        admitted_flags.append(flag)

    passed = not reasons and bool(admitted_checks or admitted_flags)
    return dict(
        passed=passed,
        sides=sides,
        note=NO_MEASURED_SPEED_DATA_NOTE,
        strict_reasons=list(dict.fromkeys(strict_reasons)),
        admitted_checks=admitted_checks,
        admitted_flags=list(dict.fromkeys(admitted_flags)),
        reasons=list(dict.fromkeys(reasons)),
        design_eligible=qualification['design']['eligible'],
    )


def _approved_hx_source(fluid: str | None, topology: str | None, sources: list[Mapping[str, object]]) -> tuple[bool, str]:
    """Verify that recorded side D-F metadata comes from an approved air/water HX-effective source."""
    if fluid not in ('air', 'water'):
        return False, f'fluid={fluid}'
    if topology not in ('Diamond', 'Gyroid'):
        return False, f'topology={topology}'
    from tm1.model_configs.model_parameters import load_preparation_df_parameters
    hx = load_preparation_df_parameters()['hx']
    expected_campaign = (
        str(hx['gyroid_air_calibration']['version'])
        if (fluid == 'air' and topology == 'Gyroid')
        else 'water-air-hx-7-6'
    )
    matched_hx = False
    for src in sources:
        scope = src.get('scope')
        campaign = src.get('campaign')
        if scope is not None and scope != 'HX-effective':
            return False, f'scope={scope!r} is not HX-effective'
        if campaign is not None and campaign != expected_campaign:
            return False, f'campaign={campaign!r} != {expected_campaign!r}'
        if scope == 'HX-effective' and campaign == expected_campaign:
            matched_hx = True
    if not matched_hx:
        return False, f'missing approved HX-effective/{expected_campaign} source'
    return True, ''


def calibration_transfer_admission(field, qualification, transfer_flags):
    """Check the size, port and cell geometry transfers for each side."""
    reasons: list[str] = []
    admitted_flags: list[str] = []
    exceptions: list[str] = []
    if qualification['model_scope']['passed'] is not True:
        reasons.append('model_scope')
    metadata = getattr(field, 'metadata', None)
    params = metadata.get('parameters') if isinstance(metadata, Mapping) else None
    params = params if isinstance(params, Mapping) else {}
    from tm1.data_types.persistence_validation import audit_study_rule_c
    study_kind, layer_a, layer_b, rule_c_issues = audit_study_rule_c(metadata, getattr(field, 'grid', None))
    if rule_c_issues:
        invalid_flag = 'graded_t_provenance_invalid' if study_kind == 'graded_t' else 'graded_l_provenance_invalid'
        reasons.append(f'{invalid_flag}:{rule_c_issues[0]}')

    def _hx_sides_approved(flag_name: str) -> bool:
        if not layer_b:
            return True
        hx_failed = False
        for side_name in ('A', 'B'):
            fl_s, topo_s = _side_fluid_and_topology(field, side_name)
            hx_ok, hx_why = _approved_hx_source(fl_s, topo_s, _side_df_sources(field, side_name))
            if not hx_ok:
                reasons.append(f'unapproved_transfer:{flag_name} (side {side_name}: {hx_why})')
                hx_failed = True
        return not hx_failed

    for flag in transfer_flags:
        if flag.endswith(':df_velocity_extrapolated'):
            continue
        if flag == 'graded_t_uncalibrated_closures':
            if rule_c_issues or not layer_a or study_kind != 'graded_t':
                reasons.append(f'unapproved_transfer:{flag} (invalid graded_t_study provenance)')
                continue
            if not _hx_sides_approved(flag):
                continue
            admitted_flags.append(flag)
            exceptions.append('graded_t_uncalibrated_closures')
            continue
        if flag == 'graded_l_uncalibrated_closures':
            if rule_c_issues or not layer_a or study_kind not in ('graded_l', 'graded_lt_sensitivity'):
                reasons.append(f'unapproved_transfer:{flag} (invalid graded_l_study provenance)')
                continue
            expected_df_mode = 'experimental' if layer_b else 'cfd_smooth'
            if params.get('df_mode') != expected_df_mode:
                reasons.append(f'unapproved_transfer:{flag} (df_mode={params.get("df_mode")!r} != {expected_df_mode!r})')
                continue
            side_a_ft = _side_fluid_and_topology(field, 'A')
            side_b_ft = _side_fluid_and_topology(field, 'B')
            if side_a_ft != ('air', 'Gyroid') or side_b_ft != ('water', 'Gyroid'):
                reasons.append(f'unapproved_transfer:{flag} (requires Gyroid air/water, got A={side_a_ft}, B={side_b_ft})')
                continue
            if not _hx_sides_approved(flag):
                continue
            admitted_flags.append(flag)
            exceptions.append('graded_l_uncalibrated_closures')
            continue
        if flag == 'graded_lt_sensitivity_mode':
            if rule_c_issues or not layer_b or study_kind != 'graded_lt_sensitivity':
                reasons.append(f'unapproved_transfer:{flag} (invalid graded_lt_sensitivity_study provenance)')
                continue
            if not _hx_sides_approved(flag):
                continue
            admitted_flags.append(flag)
            exceptions.append('graded_lt_sensitivity_mode')
            continue
        if ':' not in flag:
            reasons.append(f'unapproved_transfer:{flag}')
            continue
        side, kind = flag.split(':', 1)
        if side not in ('A', 'B'):
            reasons.append(f'unapproved_transfer:{flag}')
            continue
        fluid, topology = _side_fluid_and_topology(field, side)
        sources = _side_df_sources(field, side)
        if kind in ('size_transfer', 'port_transfer'):
            hx_ok, hx_why = _approved_hx_source(fluid, topology, sources)
            if not hx_ok:
                reasons.append(f'unapproved_transfer:{flag} ({hx_why})')
                continue
            admitted_flags.append(flag)
            exceptions.append('size_transfer' if kind == 'size_transfer' else 'unknown_port_transfer')
        elif kind == 'geometry_extrapolation':
            geom_app = next((s.get('geometry_application') for s in sources if s.get('geometry_application')), None)
            if fluid == 'water' and geom_app == 'water-geometry-transfer':
                exception = 'water_geometry_transfer'
            elif fluid == 'air' and topology == 'Gyroid' and geom_app == 'gyroid-air-geometry-transfer':
                exception = 'air_geometry_transfer'
            elif (fluid == 'air' and topology == 'Gyroid'
                  and geom_app == 'graded-t-per-cell-rule-c'
                  and params.get('per_cell_hx_transfer') is True
                  and params.get('graded_t_study') is True
                  and any(s.get('scale_F_mode') == 'field' for s in sources)):
                exception = 'graded_t_per_cell_rule_c'
            elif (fluid == 'air' and topology == 'Gyroid'
                  and geom_app == 'graded-l-per-cell-rule-c'
                  and params.get('per_cell_hx_transfer') is True
                  and params.get('graded_l_study') is True
                  and any(s.get('scale_F_mode') == 'field' for s in sources)):
                exception = 'graded_l_per_cell_rule_c'
            elif (fluid == 'air' and topology == 'Gyroid'
                  and geom_app == 'graded-lt-sensitivity'
                  and params.get('per_cell_hx_transfer') is True
                  and params.get('graded_lt_sensitivity_study') is True
                  and any(s.get('scale_F_mode') == 'field' for s in sources)):
                exception = 'graded_lt_sensitivity'
            else:
                reasons.append(f'unapproved_transfer:{flag} (unsupported geometry transfer)')
                continue
            hx_ok, hx_why = _approved_hx_source(fluid, topology, sources)
            if not hx_ok:
                reasons.append(f'unapproved_transfer:{flag} ({hx_why})')
                continue
            admitted_flags.append(flag)
            exceptions.append(exception)
        else:
            reasons.append(f'unapproved_transfer:{flag}')

    passed = not reasons and bool(admitted_flags)
    return dict(
        passed=passed,
        admitted_flags=list(dict.fromkeys(admitted_flags)),
        exceptions=list(dict.fromkeys(exceptions)),
        reasons=list(dict.fromkeys(reasons)),
        design_eligible=qualification['design']['eligible'],
    )


def corner_heat_share(field, side, checks, volume):
    """Check the last thermal sample and integrate unsigned heat on one side."""
    from tm1.model_configs.model_parameters import load_model_parameters
    from tm1.physical_models.fluid_props import get
    from tm1.physical_models.tpms_calc import nu_re_window
    from tm1.run_control.run_warnings import cache_warning_records, warning_scope

    parameters = field.metadata['parameters']
    fluid = parameters['fluid_type_' + side]
    if fluid not in ('air', 'water'):
        raise ValueError('low Re corner admission requires air or water on both sides')
    topology = parameters['tpms_type']
    lower, upper = nu_re_window(fluid)
    raw = [row for row in checks['final'] if row['side'] == side
           and tuple(row['source']) == ('nu_raw', fluid, topology) and row['quantity'] == 'Re']
    inlet = [row for row in checks['inlet'] if row['side'] == side
             and tuple(row['source']) == ('nu', fluid, topology) and row['quantity'] == 'Re']
    if (len(raw) != 1 or not inlet or any(row['captured'] is not True for row in inlet)
            or raw[0]['captured'] is not True or raw[0]['nonfinite']
            or tuple(raw[0]['bounds']) != (lower, upper) or tuple(raw[0]['shape']) != volume.shape
            or raw[0]['size'] != volume.size):
        raise ValueError(f'{side}: incomplete inlet or final Nu Re evidence')
    raw = raw[0]
    thermal = parameters['thermal_geometry']
    if parameters.get('delta_levelset', 0.) != 0. or parameters.get('zone_grid_cells'):
        raise ValueError('unverified thermal geometry for low Re corner admission')
    spatial = bool(parameters.get('continuous_field'))
    geometry = thermal['fields' if spatial else 'uniform']
    diameter, area = (np.asarray(geometry[key]) for key in ('D_h', 'A_0'))
    length = np.asarray(field.metadata['design_fields']['L_field_m'])
    if (any(a.shape != (volume.shape if spatial else ()) for a in (diameter, area))
            or length.shape not in ((), volume.shape) or (spatial and length.shape != volume.shape)
            or any(not np.all(np.isfinite(a) & (a > 0)) for a in (diameter, area, length))):
        raise ValueError(f'{side}: invalid thermal geometry')

    data = field.fields
    u, v, w, hv, ts, tf = (np.asarray(data[name]) for name in
        ('uc' + side, 'vc' + side, 'wc' + side, 'h_v' + side, 'Ts', 'T' + side.lower()))
    if any(a.shape != volume.shape or not np.isfinite(a).all() for a in (u, v, w, hv, ts, tf)):
        raise ValueError(f'{side}: missing or invalid final fields')
    model_params = load_model_parameters()
    p_in = parameters.get('P_in' + side)
    if fluid == 'air':
        p_abs = np.asarray(data['P_thermal_' + side])
        if p_abs.shape != volume.shape or not np.all(np.isfinite(p_abs) & (p_abs > 0)):
            raise ValueError(f'{side}: missing or invalid local air pressure field')
    else:
        p_abs = float(p_in) if p_in is not None else float(model_params['constants']['standard_pressure_pa'])
    speed = np.sqrt(u * u + v * v + w * w) + 1e-12
    fluid_model = get(fluid)
    r_air = float(model_params['envelope']['r_air_default'])
    pr_air = float(model_params['nu']['pr_air'])
    laminar_floor = float(model_params['nu']['laminar_floor'])

    def _eval_local_props(temp_field):
        if not np.all(np.isfinite(temp_field) & (temp_field > 0)):
            raise ValueError(f'{side}: nonpositive temperature during local h_v reconstruction')
        with warning_scope({}), cache_warning_records(None):
            mu_loc = np.asarray(fluid_model.mu(temp_field, p_abs), dtype=float)
            k_loc = np.asarray(fluid_model.k(temp_field, p_abs), dtype=float)
            if fluid == 'air':
                rho_loc = p_abs / (r_air * temp_field)
                pr_loc = np.full(volume.shape, pr_air, dtype=float)
            else:
                rho_loc = np.asarray(fluid_model.rho(temp_field, p_abs), dtype=float)
                cp_loc = np.asarray(fluid_model.cp(temp_field, p_abs), dtype=float)
                pr_loc = cp_loc * mu_loc / k_loc
        if any(not np.all(np.isfinite(a) & (a > 0)) for a in (rho_loc, mu_loc, k_loc, pr_loc)):
            raise ValueError(f'{side}: nonpositive transport property during local h_v reconstruction')
        return rho_loc, mu_loc, k_loc, pr_loc

    def _eval_nu_hv(re_field, k_field, pr_field):
        with warning_scope({}), cache_warning_records(None):
            nu_loc = fluid_model.nu(
                topology, np.maximum(re_field, 1.), None, length * 1000., diameter * 1000., pr_field)
        return area * (np.maximum(nu_loc, laminar_floor) * k_field / diameter)

    diag = field.metadata.get('diagnostics') if isinstance(field.metadata, Mapping) else None
    conv_detail = diag.get('convergence_detail') if isinstance(diag, Mapping) else None
    outer_dt_seq = (
        conv_detail.get('outer_dT') if isinstance(conv_detail, Mapping) else None
    ) or (diag.get('outer_dT') if isinstance(diag, Mapping) else None)
    dt_bound = 0.0
    if isinstance(outer_dt_seq, (list, tuple)) and outer_dt_seq:
        last_entry = outer_dt_seq[-1]
        if isinstance(last_entry, Mapping):
            raw_dt = last_entry.get('T' + side.lower())
        else:
            raw_dt = last_entry
        last_dt = _finite_real_number(raw_dt)
        if last_dt is None or last_dt < 0.0:
            raise ValueError(f'{side}: invalid outer_dT diagnostic')
        if 'outer_tol_K' in parameters and parameters['outer_tol_K'] is not None:
            outer_tol = _finite_real_number(parameters['outer_tol_K'])
            if outer_tol is None or outer_tol <= 0.0:
                raise ValueError(f'{side}: invalid outer_tol_K')
            max_allowed_dt = outer_tol
        else:
            max_allowed_dt = float(model_params['native_controls']['outer_tol_K'])
        if last_dt > max_allowed_dt:
            raise ValueError(f'{side}: final outer_dT exceeds outer_tol_K')
        dt_bound = last_dt

    rho_mid, mu_mid, k_mid, pr_mid = _eval_local_props(tf)
    re_mid = rho_mid * speed * diameter / mu_mid
    hv_mid = _eval_nu_hv(re_mid, k_mid, pr_mid)
    if dt_bound > 0.0:
        t_lo = tf - dt_bound
        t_hi = tf + dt_bound
        rho_lo, mu_lo, k_lo, pr_lo = _eval_local_props(t_lo)
        rho_hi, mu_hi, k_hi, pr_hi = _eval_local_props(t_hi)
        rho_min = np.minimum(rho_lo, rho_hi)
        rho_max = np.maximum(rho_lo, rho_hi)
        if fluid == 'water':
            from tm1.model_configs.units import CELSIUS_ZERO_K
            wd = model_params['water']['density']
            if wd[2] != 0.0:
                t_peak = float(CELSIUS_ZERO_K) - float(wd[1]) / (2.0 * float(wd[2]))
                if t_peak > 0.0 and np.any((t_lo < t_peak) & (t_peak < t_hi)):
                    with warning_scope({}), cache_warning_records(None):
                        rho_peak = float(fluid_model.rho(t_peak, p_abs))
                    inside = (t_lo < t_peak) & (t_peak < t_hi)
                    rho_min = np.where(inside, np.minimum(rho_min, rho_peak), rho_min)
                    rho_max = np.where(inside, np.maximum(rho_max, rho_peak), rho_max)
        mu_min = np.minimum(mu_lo, mu_hi)
        mu_max = np.maximum(mu_lo, mu_hi)
        k_min = np.minimum(k_lo, k_hi)
        k_max = np.maximum(k_lo, k_hi)
        pr_min = np.minimum(pr_lo, pr_hi)
        pr_max = np.maximum(pr_lo, pr_hi)
        # Sound interval bounds across [tf - dt_bound, tf + dt_bound]: each
        # empirical property is enclosed on the interval (including any water
        # density vertex), Nu(Re, Pr) is non-decreasing in Re and Pr across the
        # laminar-floor kink, and h_v = A_0 * Nu * k / D_h is non-decreasing in
        # both Nu and k.
        re_min_c = (rho_min * speed * diameter / mu_max) * (1.0 - 1e-12)
        re_max_c = (rho_max * speed * diameter / mu_min) * (1.0 + 1e-12)
        hv_min_c = _eval_nu_hv(re_min_c, k_min, pr_min) * (1.0 - 1e-12)
        hv_max_c = _eval_nu_hv(re_max_c, k_max, pr_max) * (1.0 + 1e-12)
    else:
        re_min_c = re_mid * (1.0 - 1e-12)
        re_max_c = re_mid * (1.0 + 1e-12)
        hv_min_c = hv_mid * (1.0 - 1e-12)
        hv_max_c = hv_mid * (1.0 + 1e-12)

    low_min = int(np.count_nonzero(re_max_c < lower))
    low_max = int(np.count_nonzero(re_min_c < lower))
    high_min = int(np.count_nonzero(re_min_c > upper))
    high_max = int(np.count_nonzero(re_max_c > upper))
    if (not np.isfinite(re_mid).all()
            or not (low_min <= raw['low'] <= low_max)
            or not (high_min <= raw['high'] <= high_max)
            or not (float(re_min_c.min()) <= raw['minimum'][0] <= float(re_max_c.min()))
            or not (float(re_min_c.max()) <= raw['maximum'][0] <= float(re_max_c.max()))):
        raise ValueError(f'{side}: reconstructed Re differs from final nu_raw')
    if not np.all(hv > 0) or not np.all((hv >= hv_min_c) & (hv <= hv_max_c)):
        raise ValueError(f'{side}: saved h_v differs from the final Nu Re sample')

    definitely_low = np.array(re_max_c < lower, dtype=bool, copy=True)
    ambiguous = (re_min_c < lower) & ~definitely_low
    raw_low = int(raw['low'])
    ambiguous_count = int(np.count_nonzero(ambiguous))
    if dt_bound > 0.0 and 0 < raw_low - low_min < ambiguous_count:
        # Disambiguate straddling cells using saved h_v where Re(T) and h_v(T)
        # are verified strictly monotone (and above the Nu laminar floor).
        idx = np.flatnonzero(ambiguous)
        t_lo_a = np.broadcast_to(t_lo, volume.shape).ravel()[idx]
        t_hi_a = np.broadcast_to(t_hi, volume.shape).ravel()[idx]
        p_a = np.broadcast_to(p_abs, volume.shape).ravel()[idx]
        spd_a = np.broadcast_to(speed, volume.shape).ravel()[idx]
        dh_a = np.broadcast_to(diameter, volume.shape).ravel()[idx]
        area_a = np.broadcast_to(area, volume.shape).ravel()[idx]
        len_a = np.broadcast_to(length, volume.shape).ravel()[idx]
        hv_a = np.broadcast_to(hv, volume.shape).ravel()[idx]

        def _eval_subset(temp_vec):
            with warning_scope({}), cache_warning_records(None):
                mu_v = np.asarray(fluid_model.mu(temp_vec, p_a), dtype=float)
                k_v = np.asarray(fluid_model.k(temp_vec, p_a), dtype=float)
                if fluid == 'air':
                    rho_v = p_a / (r_air * temp_vec)
                    pr_v = np.full(temp_vec.shape, pr_air, dtype=float)
                else:
                    rho_v = np.asarray(fluid_model.rho(temp_vec, p_a), dtype=float)
                    cp_v = np.asarray(fluid_model.cp(temp_vec, p_a), dtype=float)
                    pr_v = cp_v * mu_v / k_v
                re_v = rho_v * spd_a * dh_a / mu_v
                nu_raw_v = np.asarray(
                    fluid_model.nu(topology, np.maximum(re_v, 1.0), None, len_a * 1000.0, dh_a * 1000.0, pr_v),
                    dtype=float,
                )
            hv_v = area_a * (np.maximum(nu_raw_v, laminar_floor) * k_v / dh_a)
            return re_v, nu_raw_v, hv_v

        re_lo_a, nu_lo_a, _ = _eval_subset(t_lo_a)
        re_hi_a, nu_hi_a, _ = _eval_subset(t_hi_a)
        monotone_ok = (nu_lo_a > laminar_floor) & (nu_hi_a > laminar_floor)
        if fluid == 'water':
            monotone_ok &= (t_lo_a >= 273.15) & (t_hi_a <= 373.15)

        re_pt_min = np.minimum(re_lo_a, re_hi_a)
        re_pt_max = np.maximum(re_lo_a, re_hi_a)

        resolved_low = monotone_ok & (re_pt_max * (1.0 + 1e-12) < lower)
        resolved_high = monotone_ok & (re_pt_min * (1.0 - 1e-12) >= lower)
        bracketed = monotone_ok & ~resolved_low & ~resolved_high & ((re_lo_a < lower) != (re_hi_a < lower))
        if np.any(bracketed):
            # Bisect Re(t_cross) = lower on [t_lo, t_hi]. Air Re decreases with T; water Re increases with T.
            b_idx = np.flatnonzero(bracketed)
            lo_t = t_lo_a[b_idx].copy()
            hi_t = t_hi_a[b_idx].copy()
            re_lo_b = re_lo_a[b_idx]
            for _ in range(52):
                mid_t = 0.5 * (lo_t + hi_t)
                with warning_scope({}), cache_warning_records(None):
                    mu_m = np.asarray(fluid_model.mu(mid_t, p_a[b_idx]), dtype=float)
                    if fluid == 'air':
                        rho_m = p_a[b_idx] / (r_air * mid_t)
                    else:
                        rho_m = np.asarray(fluid_model.rho(mid_t, p_a[b_idx]), dtype=float)
                re_m = rho_m * spd_a[b_idx] * dh_a[b_idx] / mu_m
                same_side = (re_m >= lower) == (re_lo_b >= lower)
                lo_t = np.where(same_side, mid_t, lo_t)
                hi_t = np.where(same_side, hi_t, mid_t)
            t_cross = 0.5 * (lo_t + hi_t)
            with warning_scope({}), cache_warning_records(None):
                mu_c = np.asarray(fluid_model.mu(t_cross, p_a[b_idx]), dtype=float)
                k_c = np.asarray(fluid_model.k(t_cross, p_a[b_idx]), dtype=float)
                if fluid == 'air':
                    pr_c = np.full(t_cross.shape, pr_air, dtype=float)
                else:
                    cp_c = np.asarray(fluid_model.cp(t_cross, p_a[b_idx]), dtype=float)
                    pr_c = cp_c * mu_c / k_c
                nu_c = np.asarray(
                    fluid_model.nu(
                        topology, np.full(t_cross.shape, max(lower, 1.0), dtype=float),
                        None, len_a[b_idx] * 1000.0, dh_a[b_idx] * 1000.0, pr_c,
                    ),
                    dtype=float,
                )
            hv_cross = area_a[b_idx] * (np.maximum(nu_c, laminar_floor) * k_c / dh_a[b_idx])
            # For both air (Re, h_v decreasing in T) and liquid water (Re, h_v increasing in T),
            # Re(T) < lower iff h_v(T) < h_v(t_cross) when Nu > laminar_floor.
            hv_b = hv_a[b_idx]
            resolved_low[b_idx] = hv_b < hv_cross * (1.0 - 1e-12)
            resolved_high[b_idx] = hv_b > hv_cross * (1.0 + 1e-12)

        definitely_low.flat[idx[resolved_low]] = True
        ambiguous.flat[idx[resolved_low | resolved_high]] = False
        low_min = int(np.count_nonzero(definitely_low))
        ambiguous_count = int(np.count_nonzero(ambiguous))
        if not (low_min <= raw_low <= low_min + ambiguous_count):
            raise ValueError(f'{side}: saved h_v inconsistent with final nu_raw low count')

    heat = np.abs(hv * (ts - tf) * volume)
    total = float(np.sum(heat))
    if not isfinite(total) or total <= 0:
        raise ValueError(f'{side}: unsigned heat is zero or nonfinite')
    remaining_low = raw_low - low_min
    if remaining_low == 0:
        low_heat = float(np.sum(heat[definitely_low]))
    elif remaining_low == ambiguous_count:
        low_heat = float(np.sum(heat[definitely_low | ambiguous]))
    else:
        # Sound upper bound over the remaining unresolved boundary cells.
        extra = float(np.sum(np.sort(heat[ambiguous])[-remaining_low:]))
        low_heat = float(np.sum(heat[definitely_low])) + extra
    # Clamp pairwise-sum rounding so a non-negative subset share stays in [0, 1].
    share = min(1.0, low_heat / total)
    return dict(fluid=fluid, re_lower=lower, re_min=raw['minimum'][0], re_max=raw['maximum'][0],
                cells_below=raw['low'], cells=raw['size'], heat_share=share,
                hv_max_relative_error=float(np.max(np.abs(hv - hv_mid) / hv)))


def _finite_real_number(value: object) -> float | None:
    """Return a finite float for non-boolean numbers, or None otherwise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if isfinite(val) else None


def _final_low_re_row_bounds(field, row: Mapping[str, object]) -> tuple[str, float, float, float, float, float | None] | None:
    """Return (status, lo, hi, rmin, rmax, ab_lo) for a final air/water Nu Re row, or None."""
    if not isinstance(row, Mapping):
        return None
    status = row.get('status')
    if status not in ('within_margin', 'outside_limit'):
        return None
    source = tuple(str(item) for item in (row.get('source') or ()))
    side = row.get('side')
    metadata = getattr(field, 'metadata', None)
    params = metadata.get('parameters', {}) if isinstance(metadata, Mapping) else {}
    if not isinstance(params, Mapping):
        return None
    bounds = row.get('bounds')
    minimum = row.get('minimum')
    maximum = row.get('maximum')
    if not (
        row.get('group') == 'final'
        and row.get('constraint', 'parameter') == 'parameter'
        and row.get('quantity') == 'Re'
        and len(source) == 3
        and source[0] in ('nu', 'nu_raw')
        and side in ('A', 'B')
        and source[1] in ('air', 'water')
        and source[1] == params.get('fluid_type_' + str(side))
        and source[2] in ('Gyroid', 'Diamond')
        and source[2] == params.get('tpms_type')
        and isinstance(bounds, (list, tuple)) and len(bounds) == 2
        and isinstance(minimum, (list, tuple)) and len(minimum) >= 1
        and isinstance(maximum, (list, tuple)) and len(maximum) >= 1
    ):
        return None
    lo = _finite_real_number(bounds[0])
    hi = _finite_real_number(bounds[1])
    rmin = _finite_real_number(minimum[0])
    rmax = _finite_real_number(maximum[0])
    if lo is None or hi is None or rmin is None or rmax is None:
        return None
    ab_lo: float | None = None
    allowed = row.get('allowed_bounds')
    if allowed is not None:
        if not isinstance(allowed, (list, tuple)) or len(allowed) != 2:
            return None
        ab_lo = _finite_real_number(allowed[0])
        if ab_lo is None:
            return None
    return str(status), lo, hi, rmin, rmax, ab_lo


def _has_final_low_re_margin_row(field, row: Mapping[str, object]) -> bool:
    """Return True when a final within_margin air/water Nu Re row contains low-Re cells (even if high-Re also occurs)."""
    parsed = _final_low_re_row_bounds(field, row)
    if parsed is None:
        return False
    status, lo, _hi, rmin, _rmax, ab_lo = parsed
    if status != 'within_margin':
        return False
    if ab_lo is not None and rmin < nextafter(ab_lo, -inf):
        return False
    return 0.0 <= rmin < lo


def _is_final_pure_low_re_row(field, row: Mapping[str, object]) -> bool:
    """Return True only when a final air/water Nu Re row extrapolates solely below calibrated lower Re (rmax <= hi)."""
    parsed = _final_low_re_row_bounds(field, row)
    if parsed is None:
        return False
    status, lo, hi, rmin, rmax, ab_lo = parsed
    if rmax > hi:
        return False
    if status == 'outside_limit':
        return ab_lo is not None and 0.0 <= rmin < nextafter(ab_lo, -inf)
    if ab_lo is not None and rmin < nextafter(ab_lo, -inf):
        return False
    return 0.0 <= rmin < lo


def low_re_corner_admission(
    field, qualification, application, outside, limit, *, ignore_reasons=(), allow_within_margin=False,
):
    """Evaluate 3D low-Re corner admission while retaining strict qualification status."""
    sides = {}
    ignored = {'applicability', *ignore_reasons}
    reasons = list(key for key in qualification['optimization']['reasons'] if key not in ignored)
    if qualification['model_scope']['passed'] is not True:
        reasons.append('model_scope')
    if application.get('missing') or not outside:
        reasons.append('incomplete applicability evidence')
    for row in outside:
        source = row['source']
        if allow_within_margin:
            row_permitted = _is_final_pure_low_re_row(field, row)
        else:
            row_permitted = (
                row['group'] == 'final' and row['status'] == 'outside_limit'
                and row.get('constraint', 'parameter') == 'parameter' and row['quantity'] == 'Re'
                and len(source) == 3 and source[0] in ('nu', 'nu_raw') and row['side'] in ('A', 'B')
                and source[1] == field.metadata.get('parameters', {}).get('fluid_type_' + row['side'])
                and source[2] == field.metadata.get('parameters', {}).get('tpms_type')
                and 0 <= row['minimum'][0] < row['allowed_bounds'][0]
                and row['maximum'][0] <= row['allowed_bounds'][1]
            )
        if not row_permitted:
            reasons.append(f"{row['group']} {row['side']} {'/'.join(source)} outside the permitted range")
    try:
        if field.grid['dimension'] != 3:
            raise ValueError('low Re corner admission requires a full 3D result')
        dx, dy, dz = (np.asarray(field.grid['d' + axis]) for axis in 'xyz')
        if any(d.ndim != 1 or not d.size or not np.all(np.isfinite(d) & (d > 0)) for d in (dx, dy, dz)):
            raise ValueError('invalid cell widths')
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
    field,
    qualification,
    allow_nu_re_extrapolation=False,
    *,
    corner_limit=None,
    allow_df_speed_admission=False,
    allow_calibration_transfer=False,
    include_low_re_margin=False,
):
    """Retain the strict verdict when a study permits approved research exceptions."""
    if type(include_low_re_margin) is not bool:
        raise ValueError('include_low_re_margin must be a boolean')
    strict = qualification['optimization']['passed'] is True
    opt_reasons = list(qualification['optimization']['reasons'])
    transfer_flags, speed_flags = _collect_recorded_c1_flags(field, qualification)
    outside = []
    all_outside = []
    corner = None
    speed_adm = None
    transfer_adm = None
    expert_nu_rows = []

    def _collect_low_re_margin_rows(app: Mapping[str, object]) -> list[dict[str, object]]:
        from tm1.data_types.portable_data import mutable_data

        found = []
        for raw_row in app.get('checks', {}).get('final', ()):
            row_copy = dict(group='final', **mutable_data(raw_row))
            if _has_final_low_re_margin_row(field, row_copy):
                found.append(row_copy)
        return found

    if not strict:
        need_app = (
            corner_limit is not None
            or allow_df_speed_admission
            or 'applicability' in opt_reasons
        )
        application = None
        if need_app:
            from tm1.postprocess.api import evaluate_applicability
            from tm1.data_types.portable_data import mutable_data
            application = evaluate_applicability(field)
            all_outside = [
                dict(group=group, **mutable_data(row))
                for group, rows in application.get('checks', {}).items()
                for row in rows if row['within_limit'] is not True
            ]

        df_speed_outside = [row for row in all_outside if _is_df_speed_row(row)]
        non_speed_outside = [row for row in all_outside if not _is_df_speed_row(row)]
        low_re_margin_rows = (
            _collect_low_re_margin_rows(application)
            if (include_low_re_margin and corner_limit is not None and application is not None)
            else []
        )

        if allow_df_speed_admission and application is not None:
            if df_speed_outside or speed_flags:
                speed_adm = df_speed_admission(field, qualification, application, df_speed_outside, speed_flags)

        if allow_calibration_transfer and transfer_flags:
            transfer_adm = calibration_transfer_admission(field, qualification, transfer_flags)

        # Evaluate low-Re corners on remaining (non-df-speed) outside rows and, on parametric path, lower-margin rows.
        if corner_limit is not None and application is not None:
            if non_speed_outside or low_re_margin_rows or not (speed_adm and speed_adm['passed']):
                base_rows = non_speed_outside if (speed_adm and speed_adm['passed']) else all_outside
                corner_rows = [*base_rows, *low_re_margin_rows] if low_re_margin_rows else base_rows
                ignore = tuple(
                    reason for reason, ok in (
                        ('calibration_transfer', bool(transfer_adm and transfer_adm['passed'])),
                        ('speed_extrapolation', bool(speed_adm and speed_adm['passed'])),
                    ) if ok
                )
                if corner_rows or 'applicability' in opt_reasons:
                    corner = low_re_corner_admission(
                        field, qualification, application, corner_rows, corner_limit,
                        ignore_reasons=ignore, allow_within_margin=include_low_re_margin,
                    )

        # Evaluate expert Nu Re extrapolation (existing BO mass-requirements toggle).
        expert_scope = (
            allow_nu_re_extrapolation
            and set(opt_reasons) <= {'applicability', 'calibration_transfer', 'speed_extrapolation'}
            and 'applicability' in opt_reasons
            and qualification['model_scope']['passed'] is True
            and application is not None
        )
        if expert_scope:
            candidate_rows = non_speed_outside if (speed_adm and speed_adm['passed']) else all_outside
            if candidate_rows and not application.get('missing') and all(
                row['status'] == 'outside_limit' and row['quantity'] == 'Re'
                and row.get('constraint', 'parameter') == 'parameter'
                and len(row['source']) == 3 and row['source'][0] in ('nu', 'nu_raw')
                and row['source'][1] in ('air', 'water') and row['source'][2] in ('Gyroid', 'Diamond')
                and row['side'] in ('A', 'B') and row['minimum'][0] >= 0.
                for row in candidate_rows
            ):
                expert_nu_rows = candidate_rows

        # Verify every optimization rejection reason is covered by an enabled, passed exception.
        uncovered_reasons: list[str] = []
        for reason in opt_reasons:
            if reason == 'applicability':
                if application is None or application.get('missing') or not all_outside:
                    uncovered_reasons.append('applicability')
                    continue
                covered_speed = (not df_speed_outside) or (speed_adm is not None and speed_adm['passed'])
                covered_other = (
                    not non_speed_outside
                    or bool(expert_nu_rows)
                    or (corner is not None and corner['passed'])
                )
                if not (covered_speed and covered_other):
                    uncovered_reasons.append('applicability')
            elif reason == 'calibration_transfer':
                if not transfer_flags or transfer_adm is None or not transfer_adm['passed']:
                    uncovered_reasons.append('calibration_transfer')
                    continue
                if not set(transfer_flags) <= set(transfer_adm['admitted_flags']):
                    uncovered_reasons.append('calibration_transfer')
            elif reason == 'speed_extrapolation':
                if not speed_flags or speed_adm is None or not speed_adm['passed']:
                    uncovered_reasons.append('speed_extrapolation')
                    continue
                if not set(speed_flags) <= set(speed_adm['admitted_flags']):
                    uncovered_reasons.append('speed_extrapolation')
            else:
                uncovered_reasons.append(reason)

        if qualification['model_scope']['passed'] is not True:
            uncovered_reasons.append('model_scope')
        if include_low_re_margin and corner is not None and not corner['passed']:
            uncovered_reasons.append('low_re_corners')

        admitted = bool(opt_reasons) and not uncovered_reasons
        if admitted:
            outside = [
                *expert_nu_rows,
                *(corner['outside_checks'] if corner and corner['passed'] else ()),
                *(speed_adm['admitted_checks'] if speed_adm and speed_adm['passed'] else ()),
            ]
    else:
        admitted = False
        if include_low_re_margin and corner_limit is not None:
            from tm1.postprocess.api import evaluate_applicability

            application = evaluate_applicability(field)
            low_re_margin_rows = _collect_low_re_margin_rows(application)
            if low_re_margin_rows:
                corner = low_re_corner_admission(
                    field, qualification, application, low_re_margin_rows, corner_limit,
                    allow_within_margin=True,
                )
                if corner['passed']:
                    admitted = True
                    outside = list(corner['outside_checks'])

    corner_failed_margin = bool(include_low_re_margin and corner is not None and not corner['passed'])
    final_passed = (strict or admitted) and not corner_failed_margin
    nu_accepted = bool(expert_nu_rows or (corner and corner['passed']))
    verdict: dict[str, object] = dict(
        passed=final_passed,
        strict_passed=strict,
        nu_re_extrapolated=nu_accepted and final_passed,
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
