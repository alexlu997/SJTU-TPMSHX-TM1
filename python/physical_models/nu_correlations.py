from __future__ import annotations
import warnings
import numpy as np
from tm1.physical_models._native_gateway import _native_properties
from tm1.physical_models._native_gateway import record_range
from tm1.physical_models._native_gateway import TOPOLOGY_CODES, geometry_topology
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.model_configs.model_parameters import load_model_parameters
from tm1.run_control.run_warnings import record_warning

_MODEL_PARAMETERS = load_model_parameters()
_NU_PARAMETERS = _MODEL_PARAMETERS['nu']
DESIGN_NU_REFERENCE_STATES = {fl: tuple(st) for fl, st in _MODEL_PARAMETERS['design_nu_reference_states'].items()}
Pr_AIR, NU_ROUGHNESS_FACTOR, NU_LAM_FLOOR = _NU_PARAMETERS['pr_air'], _NU_PARAMETERS['roughness_factor'], _NU_PARAMETERS['laminar_floor']
NU_RE_FIT_RANGE, NU_COEFFS = tuple(_NU_PARAMETERS['air_re_range']), _NU_PARAMETERS['air_coefficients']
WATER_NU_RE_RANGE, WATER_NU_COEFFS = tuple(_NU_PARAMETERS['water_re_range']), _NU_PARAMETERS['water_coefficients']
SCO2_NU_RE_RANGE, SCO2_NU_COEFFS = tuple(_NU_PARAMETERS['sco2_re_range']), _NU_PARAMETERS['sco2_coefficients']
_EXTRAP_WARNED: set[tuple[str, str]] = set()
_WATER_NU_WARNED: set[str] = set()
_SCO2_NU_WARNED: set[str] = set()
def reset_extrap_warn_registry() -> None: _EXTRAP_WARNED.clear()
def _re_notices(Re_min, Re_max, bounds, warned, key_fn, template):
    lo, hi = bounds
    for side, oob in (('lo', Re_min < lo), ('hi', Re_max > hi)):
        if oob and (key := key_fn(side)) not in warned:
            warned.add(key)
            yield template.format(Re_min=Re_min, Re_max=Re_max, lo=lo, hi=hi)
def _emit_re_warn(fluid, tpms_type, raw, bounds, label, notices):
    if record_range(('nu', fluid, tpms_type), raw, bounds, label=label, quantity='Re', unit='-'): return
    for msg in notices: warnings.warn(msg, stacklevel=4)
def _extrap_notices(tpms_type, Re_min, Re_max):
    return _re_notices(Re_min, Re_max, NU_RE_FIT_RANGE, _EXTRAP_WARNED, lambda s: (tpms_type, s),
                       f"[Nu extrap] {tpms_type}: Re=[{{Re_min:.0f}},{{Re_max:.0f}}] outside fit window "
                       f"[{{lo:.0f}},{{hi:.0f}}]. Suppressing further warnings for this (tpms, side).")
def _warn_extrap(tpms_type, Re_min, Re_max, raw):
    _emit_re_warn('air', tpms_type, raw, NU_RE_FIT_RANGE, f'[Nu extrap] {tpms_type}', _extrap_notices(tpms_type, Re_min, Re_max))
def _water_nu_notices(Re_min, Re_max, tpms_type):
    return _re_notices(Re_min, Re_max, WATER_NU_RE_RANGE, _WATER_NU_WARNED, lambda s: s,
                       "[water Nu extrap] Re=[{Re_min:.0f},{Re_max:.0f}] outside water-CFD fit window [{lo:.0f},{hi:.0f}].")
def _warn_water_nu(Re_min, Re_max, tpms_type, raw):
    _emit_re_warn('water', tpms_type, raw, WATER_NU_RE_RANGE, f'[water Nu extrap] {tpms_type}', _water_nu_notices(Re_min, Re_max, tpms_type))
def _sco2_nu_notices(Re_min, Re_max, tpms_type):
    return _re_notices(Re_min, Re_max, SCO2_NU_RE_RANGE, _SCO2_NU_WARNED, lambda s: s,
                       "[sCO2 Nu extrap] Re=[{Re_min:.0f},{Re_max:.0f}] outside sCO2-CFD fit window [{lo:.0f},{hi:.0f}].")
def _warn_sco2_nu(Re_min, Re_max, tpms_type, raw):
    _emit_re_warn('sco2', tpms_type, raw, SCO2_NU_RE_RANGE, f'[sCO2 Nu extrap] {tpms_type}', _sco2_nu_notices(Re_min, Re_max, tpms_type))
def record_air_nu_scalar_ranges(tpms_type, raw_Re):
    values = np.asarray(reject_boolean(raw_Re), dtype=np.float64).ravel()
    if not values.size: return
    from tm1.physical_models._native_gateway import _native_result_checks
    for idx in _native_result_checks.scalar_samples(values, *NU_RE_FIT_RANGE):
        val = float(values[idx])
        _warn_extrap(tpms_type, val, val, val)
def nu_from_Re(tpms_type, Re, eps_f, L_mm, D_h_mm, *, Pr=Pr_AIR):
    del eps_f
    Re_arr = np.asarray(reject_boolean(Re), dtype=np.float64)
    prepared, extrema = _native_properties.nu_inputs(0, Re)
    if Re_arr.ndim == 0: _warn_extrap(tpms_type, float(Re_arr), float(Re_arr), Re_arr)
    elif Re_arr.size: _warn_extrap(tpms_type, float(extrema[0]), float(extrema[1]), Re)
    return _native_properties.nusselt(0, TOPOLOGY_CODES[tpms_type], prepared, Pr, L_mm, D_h_mm)
def nu_vec(tpms_type, Re, L_mm, D_h_mm, *, Re_floor=10.0, Pr=Pr_AIR):
    prepared, extrema = _native_properties.nu_inputs(1, Re, re_floor=Re_floor)
    if np.asarray(prepared).size: _warn_extrap(tpms_type, float(extrema[0]), float(extrema[1]), Re)
    return _native_properties.nusselt(1, TOPOLOGY_CODES[tpms_type], prepared, Pr, L_mm, D_h_mm)
def nu_water_topo(tpms_type, Re, Pr_water):
    prepared, extrema = _native_properties.nu_inputs(2, Re)
    if np.asarray(prepared).size: _warn_water_nu(float(extrema[0]), float(extrema[1]), tpms_type, Re)
    return _native_properties.nusselt(2, TOPOLOGY_CODES[tpms_type], prepared, Pr_water)
def record_raw_nu_range(fluid, tpms_type, Re):
    from .co2_correlations import RE_RANGE
    bounds = {'air': NU_RE_FIT_RANGE, 'water': WATER_NU_RE_RANGE, 'sco2': SCO2_NU_RE_RANGE, 'co2': RE_RANGE}[fluid]
    record_range(('nu_raw', fluid, tpms_type), Re, bounds, label=f'[{fluid} Nu raw] {tpms_type}', quantity='Re', unit='-')
def record_quick_sco2_pr_notice():
    temperature, pressure = DESIGN_NU_REFERENCE_STATES['sco2']
    record_warning(('design-sco2-representative-pr',),
                   f'sCO2 Nu uses representative Pr queried at {temperature:g} K / {pressure / 1e6:g} MPa, '
                   'not at this case inlet or mean state. The smooth-wall CFD correlation joint qualification for this case is not established.')
def warn_sco2_nu_evidence(*, side, stage, tpms_type, L_mm, t_mm, P_in):
    geom = (f'zoned L=[{np.min(L_mm):g},{np.max(L_mm):g}] mm, t=[{np.min(t_mm):g},{np.max(t_mm):g}] mm'
            if np.ndim(L_mm) > 0 else f'L={L_mm:g} mm, t={t_mm:g} mm')
    message = (
        f'[sCO2 Nu evidence] {stage}, side={side}, {tpms_type}, {geom}; Nu uses scalar P_in={P_in:g} Pa. '
        'Joint qualification remains unverified: the old CFD evidence uses heating at Twall=Tref+50 K and '
        'period-2/3 bulk properties. The reported subset requires P>=10 MPa AND Tb>=Tpc(P)-2 K within that '
        'campaign; Tpc, joint Pr/P/T coverage, actual wall temperature and heating/cooling qualification are '
        'not established here. Pressure or Re-window membership alone is not a PASS.')
    if P_in < 10e6: message += ' P_in<10 MPa does not meet the subset necessary pressure condition.'
    if P_in > 15e6: message += ' P_in>15 MPa exceeds the old campaign pressure envelope (8/10/12/15 MPa).'
    if not record_warning(('nu-evidence', 'sco2', side, stage), message): warnings.warn(message, stacklevel=2)
def sco2_nu_parameters(tpms_type, settings=None):
    code = geometry_topology(tpms_type)
    if code in (0, 1): return code, 1.0 if settings is None else (settings.alpha_D if code == 0 else settings.alpha_G)
    raise ValueError(f'unsupported sCO2 Nu topology {tpms_type!r} (code {code})')
def _sco2_nu(tpms_type, Re, Pr_sco2, L_mm, D_h_mm, settings=None):
    topology, alpha = sco2_nu_parameters(tpms_type, settings if settings is not None and settings.mode != 'cfd_smooth' else None)
    if tpms_type not in SCO2_NU_COEFFS:
        raise NotImplementedError(f"sCO2 Nu fit only available for {sorted(SCO2_NU_COEFFS)} (2026-07 sCO2 CFD campaign); {tpms_type!r} unsupported.")
    prepared, extrema = _native_properties.nu_inputs(3, Re)
    if np.asarray(prepared).size: _warn_sco2_nu(float(extrema[0]), float(extrema[1]), tpms_type, Re)
    return _native_properties.nusselt(3, topology, prepared, Pr_sco2, L_mm, D_h_mm, alpha=alpha)
def nu_sco2_topo(tpms_type, Re, Pr_sco2, L_mm, D_h_mm): return _sco2_nu(tpms_type, Re, Pr_sco2, L_mm, D_h_mm)
def sco2_effective_nu_config():
    import json
    from importlib.resources import files
    from tm1.data_types.compute_config import Sco2NuConfig
    return Sco2NuConfig(**json.loads(files('tm1.model_configs').joinpath('sco2_effective_nu.json').read_text(encoding='utf-8'))).validate()
def nu_sco2_selected(tpms_type, Re, Pr, L_mm, D_h_mm, *, settings):
    settings.validate()
    return _sco2_nu(tpms_type, Re, Pr, L_mm, D_h_mm, settings)
def sco2_nu_metadata(settings):
    if settings is None:
        from tm1.data_types.compute_config import Sco2NuConfig
        settings = Sco2NuConfig()
    settings.validate()
    if settings.mode == 'experimental':
        return dict(mode=settings.mode, model_version='sco2-cfd-common-multiplier-v1', alpha_D=settings.alpha_D,
                    alpha_G=settings.alpha_G, parameter_version=settings.parameter_version, source=settings.source,
                    applicability=settings.applicability,
                    interpretation='Total C_eff times the CFD base, applied once; not measured local Nu')
    return dict(mode=settings.mode, model_version='sco2-cfd-smooth',
                coefficients={name: dict(values) for name, values in SCO2_NU_COEFFS.items()})
def sco2_nu_notices(config):
    if getattr(config, 'sco2_nu', None) is None or config.sco2_nu.mode != 'experimental' or 'sco2' not in (config.fluid_A.type, config.fluid_B.type):
        return []
    s = config.sco2_nu.validate()
    msg = (f"sCO2 Nu experimental effective correction [{s.parameter_version}]; source: {s.source}; "
           f"declared applicability: {s.applicability}. This selection does not certify local Nu or whole-unit validation.")
    g = config.geometry
    if g.L_cell_mm != 7.0 or g.t_wall_mm != 0.6 or g.delta_levelset != 0.0 or config.zones.enabled:
        msg += ' Experimental geometry extrapolation beyond the uniform 7 mm / 0.6 mm specimen.'
    return [msg]
