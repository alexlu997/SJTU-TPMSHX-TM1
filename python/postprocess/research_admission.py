"""Evaluate explicit research admission rules on full 3D FieldResult evidence."""
from __future__ import annotations

from math import isfinite

import numpy as np

DEFAULT_MAX_LOW_RE_HEAT_SHARE = 0.05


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
    props = parameters['prepared']['properties'][side]
    rho, mu, k, cp = (props[key] for key in ('rho', 'mu', 'k', 'cp'))
    if not all(isfinite(value) and value > 0 for value in (rho, mu, k, cp)):
        raise ValueError(f'{side}: invalid inlet properties')
    re = rho * (np.sqrt(u*u + v*v + w*w) + 1e-12) * diameter / mu
    below = re < lower
    if (not np.isfinite(re).all() or np.count_nonzero(below) != raw['low']
            or np.count_nonzero(re > upper) != raw['high']
            or not np.allclose([re.min(), re.max()], [raw['minimum'][0], raw['maximum'][0]],
                               rtol=1e-12, atol=0.)):
        raise ValueError(f'{side}: reconstructed Re differs from final nu_raw')
    # The check reads saved evidence. Discard notices from the repeated correlation call.
    with warning_scope({}), cache_warning_records(None):
        nu = get(fluid).nu(topology, np.maximum(re, 1.), None, length * 1000., diameter * 1000., cp * mu / k)
    expected = area * (np.maximum(nu, load_model_parameters()['nu']['laminar_floor']) * k / diameter)
    if not np.allclose(hv, expected, rtol=1e-12, atol=0.) or not np.all(hv > 0):
        raise ValueError(f'{side}: saved h_v differs from the final Nu Re sample')
    heat = np.abs(hv * (ts - tf) * volume)
    total = float(np.sum(heat))
    if not isfinite(total) or total <= 0:
        raise ValueError(f'{side}: unsigned heat is zero or nonfinite')
    return dict(fluid=fluid, re_lower=lower, re_min=raw['minimum'][0], re_max=raw['maximum'][0],
                cells_below=raw['low'], cells=raw['size'], heat_share=float(np.sum(heat[below])) / total,
                hv_max_relative_error=float(np.max(np.abs(hv - expected) / hv)))


def low_re_corner_admission(field, qualification, application, outside, limit):
    """Evaluate 3D low-Re corner admission while retaining strict qualification status."""
    sides = {}
    reasons = list(key for key in qualification['optimization']['reasons'] if key != 'applicability')
    if qualification['model_scope']['passed'] is not True:
        reasons.append('model_scope')
    if application.get('missing') or not outside:
        reasons.append('incomplete applicability evidence')
    for row in outside:
        source = row['source']
        if not (row['group'] == 'final' and row['status'] == 'outside_limit'
                and row.get('constraint', 'parameter') == 'parameter' and row['quantity'] == 'Re'
                and len(source) == 3 and source[0] in ('nu', 'nu_raw') and row['side'] in ('A', 'B')
                and source[1] == field.metadata.get('parameters', {}).get('fluid_type_' + row['side'])
                and source[2] == field.metadata.get('parameters', {}).get('tpms_type')
                and 0 <= row['minimum'][0] < row['allowed_bounds'][0]
                and row['maximum'][0] <= row['allowed_bounds'][1]):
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


def evaluate_research_acceptance(field, qualification, allow_nu_re_extrapolation=False, *, corner_limit=None):
    """Retain the strict verdict when a study permits finite Nu Re or low-Re corner exceptions."""
    strict = qualification['optimization']['passed'] is True
    outside = []
    all_outside = []
    expert_scope = (allow_nu_re_extrapolation and qualification['optimization']['reasons'] == ['applicability']
                    and qualification['model_scope']['passed'] is True)
    corner = None
    if not strict and (corner_limit is not None or 'applicability' in qualification['optimization']['reasons']):
        from tm1.postprocess.api import evaluate_applicability
        from tm1.data_types.portable_data import mutable_data
        application = evaluate_applicability(field)
        outside = [dict(group=group, **mutable_data(row)) for group, rows in application.get('checks', {}).items()
                   for row in rows if row['within_limit'] is not True]
        all_outside = outside
        if corner_limit is not None:
            corner = low_re_corner_admission(field, qualification, application, outside, corner_limit)
        if not expert_scope or application.get('missing') or not all(
                row['status'] == 'outside_limit' and row['quantity'] == 'Re'
                and row.get('constraint', 'parameter') == 'parameter'
                and len(row['source']) == 3 and row['source'][0] in ('nu', 'nu_raw')
                and row['source'][1] in ('air', 'water') and row['source'][2] in ('Gyroid', 'Diamond')
                and row['side'] in ('A', 'B') and row['minimum'][0] >= 0.
                for row in outside):
            outside = []
    accepted = outside or (corner['outside_checks'] if corner and corner['passed'] else [])
    verdict = dict(passed=strict or bool(accepted), strict_passed=strict,
                   nu_re_extrapolated=bool(accepted), extrapolation_checks=accepted)
    if corner is not None:
        verdict['low_re_corners'] = corner
    elif not verdict['passed'] and 'applicability' in qualification['optimization']['reasons']:
        verdict['outside_checks'] = all_outside
    return verdict
