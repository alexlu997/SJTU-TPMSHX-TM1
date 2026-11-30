"""Python interface to the native Nusselt correlations.

Scalar and array calls use nu_point in native/numerics/fluid_properties.cpp.
This module also reports correlation ranges and reads model coefficients.

API
---
``nu_from_Re(tpms, Re, eps_f, L_mm, D_h_mm)``       — scalar path, air
``nu_vec(tpms, Re_arr, L_mm, D_h_mm, *, Re_floor=10)`` — vector path, air
``nu_water_topo(tpms, Re, Pr_water)`` — PRODUCTION water (per-topology direct
                                       water-CFD fit, WATER_NU_COEFFS)
Historical Pr-substitution and Yan comparisons live in tests/python/water_nu_reference.py.

Roughness factor
----------------
``NU_ROUGHNESS_FACTOR = 1.28`` — SLM Sa≈31 µm roughness enhancement.
Multiplies the smooth-wall air Nu uniformly. Its historical derivation is
φ_rough = ⟨Q_exp / Q_DB(Re)⟩ across 0°/30°/45°/60°/90° print angles ≈ 1.28.
See ``docs/model-resources.md`` for current resources and applicability.

Form
----
3p pure power-law (refit 2026-04-28 on 试验记录表_整理版_v3.1.xlsx)::

    Nu_smooth = c · Pr^(1/3) · Re^a · (D_h/L)^d
    Nu        = NU_ROUGHNESS_FACTOR · Nu_smooth

Convention
----------
``Re = ρ·u·D_h / μ``      (D_h-based, single-stream u)
``eps_f = ε_full / 2``    (single-stream porosity — currently unused in Nu,
                          kept for API back-compat)
``Nu = h · D_h / k_f``    (standard, smooth wall)
"""
from __future__ import annotations

import warnings
from tm1.model_configs.model_parameters import load_model_parameters
from tm1.run_control.run_warnings import record_warning
import numpy as np
from tm1.cpp_interface import _native_properties
from tm1.cpp_interface._native_result_checks import record_range
from tm1.cpp_interface._native_values import TOPOLOGY_CODES, geometry_topology
from tm1.data_types.numeric_inputs import reject_boolean

# ── Constants ────────────────────────────────────────────────────────────

_MODEL_PARAMETERS = load_model_parameters()
_NU_PARAMETERS = _MODEL_PARAMETERS['nu']
DESIGN_NU_REFERENCE_STATES = {
    fluid: tuple(state)
    for fluid, state in _MODEL_PARAMETERS['design_nu_reference_states'].items()
}
Pr_AIR = _NU_PARAMETERS['pr_air']
NU_ROUGHNESS_FACTOR = _NU_PARAMETERS['roughness_factor']
NU_RE_FIT_RANGE = tuple(_NU_PARAMETERS['air_re_range'])
# Keep the same local-Re floor for the 2D and 3D heat-transfer builders.
NU_LAM_FLOOR = _NU_PARAMETERS['laminar_floor']

# Fixed 3p power-law coefficients from the shared model resource.
NU_COEFFS = _NU_PARAMETERS['air_coefficients']

# Module-level mutable: one-shot extrap warning per (tpms, side).
# Set is a session-scoped registry; clear by importer if tests need fresh
# warnings (rare — most tests should suppress via warnings.catch_warnings).
_EXTRAP_WARNED: set[tuple[str, str]] = set()


def reset_extrap_warn_registry() -> None:
    """Re-arm the standalone air Nu registry; pipeline runs own their records."""
    _EXTRAP_WARNED.clear()


# ── Internal ─────────────────────────────────────────────────────────────

def _warn_extrap(tpms_type, Re_min, Re_max, raw):
    """One-shot warning per (tpms, 'lo'|'hi') when Re leaves the fit window."""
    if record_range(('nu', 'air', tpms_type), raw, NU_RE_FIT_RANGE,
                    label=f'[Nu extrap] {tpms_type}', quantity='Re', unit='-'):
        return
    for message in _extrap_notices(tpms_type, Re_min, Re_max):
        warnings.warn(message, stacklevel=3)


def _extrap_notices(tpms_type, Re_min, Re_max):
    """Yield existing standalone notices in their registry update order."""
    lo, hi = NU_RE_FIT_RANGE
    for side, oob in (('lo', Re_min < lo), ('hi', Re_max > hi)):
        if not oob:
            continue
        message = (
            f"[Nu extrap] {tpms_type}: Re=[{Re_min:.0f},{Re_max:.0f}] "
            f"outside fit window [{lo:.0f},{hi:.0f}]. "
            "Suppressing further warnings for this (tpms, side).")
        if (tpms_type, side) not in _EXTRAP_WARNED:
            _EXTRAP_WARNED.add((tpms_type, side))
            yield message


def record_air_nu_scalar_ranges(tpms_type, raw_Re):
    """Record a C-order scalar sequence without computing unused Nu values."""
    values = np.asarray(reject_boolean(raw_Re), dtype=np.float64).ravel()
    if not values.size:
        return
    from tm1.cpp_interface import _native_result_checks

    lo, hi = NU_RE_FIT_RANGE
    for index in _native_result_checks.scalar_samples(values, lo, hi):
        value = float(values[index])
        _warn_extrap(tpms_type, value, value, value)


# ── Public API ───────────────────────────────────────────────────────────

def nu_from_Re(tpms_type, Re, eps_f, L_mm, D_h_mm, *, Pr=Pr_AIR):
    """Return native air Nu, including its existing roughness factor.

    Scalar Re converts to a Python float; arrays use float64. Original Pr,
    L and Dh types still determine intermediate rounding and the result type.
    This entry applies no Re floor or laminar Nu floor. eps_f is unused.
    """
    del eps_f
    Re_arr = np.asarray(reject_boolean(Re), dtype=np.float64)
    prepared, extrema = _native_properties.nu_inputs(0, Re)
    if Re_arr.ndim == 0:
        _warn_extrap(tpms_type, float(Re_arr), float(Re_arr), Re_arr)
    elif Re_arr.size:
        _warn_extrap(tpms_type, float(extrema[0]), float(extrema[1]), Re)
    topology = TOPOLOGY_CODES[tpms_type]
    return _native_properties.nusselt(0, topology, prepared, Pr, L_mm, D_h_mm)


def nu_vec(tpms_type, Re, L_mm, D_h_mm, *, Re_floor=10.0, Pr=Pr_AIR):
    """Vectorised Nu. ``Re_floor=10`` matches legacy
    ``sigmoid_field._nu_vec`` behaviour (prevents Re^a blow-up at u→0).
    L_mm / D_h_mm accept scalar or ndarray broadcastable to ``Re``."""
    prepared, extrema = _native_properties.nu_inputs(1, Re, re_floor=Re_floor)
    if np.asarray(prepared).size:
        _warn_extrap(tpms_type, float(extrema[0]), float(extrema[1]), Re)
    topology = TOPOLOGY_CODES[tpms_type]
    return _native_properties.nusselt(1, topology, prepared, Pr, L_mm, D_h_mm)




# ── Topology-specific DIRECT water fits (design-tool lineage) ────────
# Direct per-topology fits Nu = c·Re^a·Pr^(1/3) on water unit-cell CFD.
# REFIT 2026-07-23 on the corrected upload (data/raw_data/Water-CFD/
# 水数值模拟数据.xlsx, 40 geometries D+G L∈[4,8]×t∈[0.3,0.6], ~46 Re each,
# Re 94–50624), loaded via preprocess/offline/load_water_cfd.py (repo Dh, entrance
# period dropped → Nu_dev target). Replaces the 2026-06-12 coeffs (fit on the
# retired water-cfd-raw.xlsx, kept in git). Adding a (D_h/L)^d geometry term
# does NOT help water (d≈0 Diamond / +0.08 Gyroid, RMSRE unchanged) — the
# 2-parameter form is kept. Accuracy: RMSRE ~10%, LOGO (leave-one-geometry-out)
# medAPE Diamond 6.8% / Gyroid 8.2%. D_7_3/4/5 share the sCO2 flow-data quirk;
# the retained fit includes them; uncertain flow data can affect Re and the fit.
WATER_NU_RE_RANGE = tuple(_NU_PARAMETERS['water_re_range'])
WATER_NU_COEFFS = _NU_PARAMETERS['water_coefficients']
# Retired 2026-06-12 coeffs (old data), for reference:
#   Diamond c=0.3427 a=0.6626;  Gyroid c=0.4445 a=0.6361.

# One-shot extrapolation warning per side for the water Nu fit (robustness
# 2026-06-25): the air path already warns outside its window; the water path
# previously extrapolated silently.
_WATER_NU_WARNED: set[str] = set()


def _warn_water_nu(Re_min, Re_max, tpms_type, raw):
    if record_range(('nu', 'water', tpms_type), raw, WATER_NU_RE_RANGE,
                    label=f'[water Nu extrap] {tpms_type}', quantity='Re', unit='-'):
        return
    for message in _water_nu_notices(Re_min, Re_max, tpms_type):
        warnings.warn(message, stacklevel=3)


def _water_nu_notices(Re_min, Re_max, tpms_type):
    """Yield existing standalone notices in their registry update order."""
    lo, hi = WATER_NU_RE_RANGE
    for side, oob in (('lo', Re_min < lo), ('hi', Re_max > hi)):
        if not oob:
            continue
        message = (f"[water Nu extrap] Re=[{Re_min:.0f},{Re_max:.0f}] outside "
                   f"water-CFD fit window [{lo:.0f},{hi:.0f}].")
        if side not in _WATER_NU_WARNED:
            _WATER_NU_WARNED.add(side)
            yield message


def nu_water_topo(tpms_type, Re, Pr_water):
    """Return native water Nu for the specified topology and Prandtl number.

    The water fit uses max(Re, 1) for each scalar or array element."""
    prepared, extrema = _native_properties.nu_inputs(2, Re)
    if np.asarray(prepared).size:
        _warn_water_nu(float(extrema[0]), float(extrema[1]), tpms_type, Re)
    topology = TOPOLOGY_CODES[tpms_type]
    return _native_properties.nusselt(2, topology, prepared, Pr_water)


# ── Supercritical CO2 DIRECT fit (smooth-wall unit-cell CFD) ──
# REFIT 2026-07-26 on the Gyroid L=8 completion — Diamond 20 + Gyroid **20**
# geometries (Gyroid was 17). The 07-26 upload is PURELY ADDITIVE: all 4400
# prior Gyroid core rows survive bit-identically (max rel dev 3e-16), and the
# 1000 new rows are all at L=8 — G_8_3 went 80→270 cases (it had been only 7%
# sampled) and G_8_4/5/6 went 0→270 (they had been ABSENT, i.e. RBF-
# extrapolated). Diamond is untouched and its coefficients are unchanged to
# the stored precision — that is the control for this re-baseline.
# Gyroid moved c 0.201101→0.192994, a 0.720625→0.722221, d −0.013529→−0.044313:
# the geometry exponent d is what a filled-in L=8 column should move most.
#
# Prior lineage — REFIT 2026-07-23 on the corrected upload, Diamond 20 +
# Gyroid 17 geometries L∈[4,8]×t∈[0.3,0.6] mm (was 15+12 on L∈[4,7]); the earlier
# export's mesh Dh ran ~6% high and D_7_6/G_7_6 were RBF-EXTRAPOLATED, so the
# 2026-07-15 coeffs below (kept in git) fit a partly-wrong geometry envelope.
# The new data corrects Dh (agrees with tpms_calc to <0.4%) and gives REAL CFD
# at D_7_6/G_7_6, which is why the geometry exponent d moved most
# (Diamond −0.434→−0.282, Gyroid −0.109→−0.014). P∈{8,10,12,15} MPa on the
# pseudocritical line, Twall = Tref+50K, RANS, no gravity. Fitted on period-2/3
# segments with LOCAL bulk properties (CoolProp at (P, T_b)); V0b pure-bulk
# form (no wall-ratio — ΔT≡50K makes those exponents non-general, user
# decision 2026-07-15). Fit + validation: validation/sco2_cfd/fit_nu_sco2.py,
# local .cache/reports/sco2_cfd/; archived outputs: docs/history/README.md.
# Diamond D_7_3/4/5 remain in the stored fit despite a documented mdot/Um
# inconsistency. Nu not explicitly using velocity does not validate Re or
# remove its effect on Nu(Re) fitting; see preprocess/offline/load_sco2_cfd.py.
#
# Form  Nu = c·Re^a·Pr_b^(1/3)·(D_h/L)^d      [bulk properties at (T_b, P)]
# Accuracy (2026-07-26): far-critical RMSRE Diamond 9.3% / Gyroid 7.4%,
# all-data ~19% both; LOGO (leave-one-geometry-out) medAPE Diamond 9.5% /
# Gyroid 7.9% (was 8.4% on 17 geometries — it IMPROVED while the fit task got
# harder by 3 geometries, which is the sign the L=8 column was the weak spot).
#
# Smooth CFD base. The retired experiment/apparent-Nu ratios did not isolate
# roughness from geometry, reduction or model effects. Explicit current
# C_eff selection calibrates complete-model Q; it is not a measured local
# roughness enhancement. Source and scope: docs/model-resources.md.
# This lineage REPLACED the D-7-6 single-geometry EXPERIMENTAL fit
# (0.28·Re^0.75·Pr^⅓, rough, Diamond 7/0.6 only) on 2026-07-15; that fit could
# not extrapolate in geometry (history: docs/history/retired-tools.md).
#
# VALIDITY (per-cell medAPE, see validation/sco2_cfd/README.md):
#   usable    P ≥ 10 MPa and T_b ≥ T_pc(P) − 2 K  →  4–12 %
#   FAILURE   8 MPa near-critical (T_b−T_pc ∈ [−2,+5] K): 18–61 %
#   FAILURE   liquid-like side T_b ≤ T_pc − 5 K at P ≤ 10 MPa: up to ~27 %
# Re window = local-property Re_b coverage of the fit data.
SCO2_NU_RE_RANGE = tuple(_NU_PARAMETERS['sco2_re_range'])
SCO2_NU_COEFFS = _NU_PARAMETERS['sco2_coefficients']
# Retired Gyroid coeffs from the 2026-07-23 fit (17 geometries, L=8 column
# only 7% sampled at t=0.3 and absent at t=0.4/0.5/0.6), for reference:
#            Gyroid  c=0.201101 a=0.720625 d=-0.013529.
# Retired 2026-07-15 coeffs (old data, wrong-Dh + extrapolated 7/0.6), for
# reference: Diamond c=0.166714 a=0.705490 d=-0.434198;
#            Gyroid  c=0.199133 a=0.719463 d=-0.109010.

_SCO2_NU_WARNED: set[str] = set()


def record_raw_nu_range(fluid, tpms_type, Re):
    """Observe an upstream Re before its floor, separately from Nu source inputs."""
    from .co2_correlations import RE_RANGE
    bounds = {'air': NU_RE_FIT_RANGE, 'water': WATER_NU_RE_RANGE,
              'sco2': SCO2_NU_RE_RANGE, 'co2': RE_RANGE}[fluid]
    record_range(('nu_raw', fluid, tpms_type), Re, bounds,
                 label=f'[{fluid} Nu raw] {tpms_type}', quantity='Re', unit='-')


def record_quick_sco2_pr_notice():
    temperature, pressure = DESIGN_NU_REFERENCE_STATES['sco2']
    record_warning(('design-sco2-representative-pr',),
                   f'sCO2 Nu uses representative Pr queried at {temperature:g} K / {pressure / 1e6:g} MPa, '
                   'not at this case inlet or mean state. The smooth-wall CFD '
                   'correlation joint qualification for this case is not established.')


def _warn_sco2_nu(Re_min, Re_max, tpms_type, raw):
    if record_range(('nu', 'sco2', tpms_type), raw, SCO2_NU_RE_RANGE,
                    label=f'[sCO2 Nu extrap] {tpms_type}', quantity='Re', unit='-'):
        return
    for message in _sco2_nu_notices(Re_min, Re_max, tpms_type):
        warnings.warn(message, stacklevel=3)


def _sco2_nu_notices(Re_min, Re_max, tpms_type):
    """Yield existing standalone notices in their registry update order."""
    lo, hi = SCO2_NU_RE_RANGE
    for side, oob in (('lo', Re_min < lo), ('hi', Re_max > hi)):
        if not oob:
            continue
        message = (f"[sCO2 Nu extrap] Re=[{Re_min:.0f},{Re_max:.0f}] outside "
                   f"sCO2-CFD fit window [{lo:.0f},{hi:.0f}].")
        if side not in _SCO2_NU_WARNED:
            _SCO2_NU_WARNED.add(side)
            yield message


def warn_sco2_nu_evidence(*, side, stage, tpms_type, L_mm, t_mm, P_in):
    # Source: SCO2_NU_COEFFS lineage/VALIDITY above and
    # validation/sco2_cfd/README.md, Nu validity and campaign pressure levels.
    if np.ndim(L_mm) > 0:
        geometry = (f'zoned L=[{np.min(L_mm):g},{np.max(L_mm):g}] mm, '
                    f't=[{np.min(t_mm):g},{np.max(t_mm):g}] mm')
    else:
        geometry = f'L={L_mm:g} mm, t={t_mm:g} mm'
    message = (
        f'[sCO2 Nu evidence] {stage}, side={side}, {tpms_type}, '
        f'{geometry}; Nu uses scalar P_in={P_in:g} Pa. '
        'Joint qualification remains unverified: the old CFD evidence uses '
        'heating at Twall=Tref+50 K and period-2/3 bulk properties. '
        'The reported subset requires P>=10 MPa AND Tb>=Tpc(P)-2 K within '
        'that campaign; Tpc, joint Pr/P/T coverage, actual wall temperature '
        'and heating/cooling qualification are not established here. '
        'Pressure or Re-window membership alone is not a PASS.')
    if P_in < 10e6:
        message += ' P_in<10 MPa does not meet the subset necessary pressure condition.'
    if P_in > 15e6:
        message += ' P_in>15 MPa exceeds the old campaign pressure envelope (8/10/12/15 MPa).'
    if not record_warning(('nu-evidence', 'sco2', side, stage), message):
        warnings.warn(message, stacklevel=2)


def sco2_nu_parameters(tpms_type, settings=None):
    """Return the native topology code and the sCO2 Nu multiplier."""
    code = geometry_topology(tpms_type)
    if code == 0:
        return code, 1.0 if settings is None else settings.alpha_D
    if code == 1:
        return code, 1.0 if settings is None else settings.alpha_G
    raise ValueError(f'unsupported sCO2 Nu topology {tpms_type!r} (code {code})')


def _sco2_nu(tpms_type, Re, Pr_sco2, L_mm, D_h_mm, settings=None):
    topology, alpha = sco2_nu_parameters(
        tpms_type, settings if settings is not None and settings.mode != 'cfd_smooth' else None)
    if tpms_type not in SCO2_NU_COEFFS:
        raise NotImplementedError(
            f"sCO2 Nu fit only available for {sorted(SCO2_NU_COEFFS)} "
            f"(2026-07 sCO2 CFD campaign); {tpms_type!r} unsupported.")
    prepared, extrema = _native_properties.nu_inputs(3, Re)
    if np.asarray(prepared).size:
        _warn_sco2_nu(float(extrema[0]), float(extrema[1]), tpms_type, Re)
    return _native_properties.nusselt(3, topology, prepared, Pr_sco2, L_mm, D_h_mm, alpha=alpha)


def nu_sco2_topo(tpms_type, Re, Pr_sco2, L_mm, D_h_mm):
    """Supercritical-CO2 Nu = c·Re^a·Pr^(1/3)·(D_h/L)^d (smooth wall; table
    above). Array-safe ``np.maximum(Re, 1.0)`` floor, mirroring
    ``nu_water_topo``. ``L_mm`` / ``D_h_mm`` feed the geometry term — the
    ratio is unit-agnostic but both must be in the SAME unit (convention:
    mm, matching the FluidModel.nu signature).

    An unknown topology raises ValueError. A missing CFD fit for a supported
    topology raises NotImplementedError.
    Pr is the BULK Prandtl at (T_b, P) — no wall-property ratio by design.
    Validity/failure bands: see SCO2_NU_COEFFS block comment.

    Stays smooth-wall by contract. ``nu_sco2_selected`` applies the explicitly
    selected total effective amplitude; no historical gamma is stacked here.
    """
    return _sco2_nu(tpms_type, Re, Pr_sco2, L_mm, D_h_mm)


def sco2_effective_nu_config():
    """Load the current, explicitly selected C_eff calibration from one resource."""
    import json
    from importlib.resources import files
    from tm1.data_types.compute_config import Sco2NuConfig

    resource = files('tm1.model_configs').joinpath('sco2_effective_nu.json')
    return Sco2NuConfig(**json.loads(resource.read_text(encoding='utf-8'))).validate()


def nu_sco2_selected(tpms_type, Re, Pr, L_mm, D_h_mm, *, settings):
    """Apply total C_eff once, before the caller's existing Nu floor."""
    settings.validate()
    return _sco2_nu(tpms_type, Re, Pr, L_mm, D_h_mm, settings)


def sco2_nu_metadata(settings):
    """Actual selected model, without attributing inactive parameters to CFD."""
    if settings is None:
        from tm1.data_types.compute_config import Sco2NuConfig
        settings = Sco2NuConfig()
    settings.validate()
    info = {'mode': settings.mode, 'model_version': 'sco2-cfd-common-multiplier-v1'}
    if settings.mode == 'experimental':
        info.update(alpha_D=settings.alpha_D, alpha_G=settings.alpha_G,
                    parameter_version=settings.parameter_version, source=settings.source,
                    applicability=settings.applicability,
                    interpretation='Total C_eff times the CFD base, applied once; not measured local Nu')
    else:
        info.update(model_version='sco2-cfd-smooth', coefficients={name: dict(values) for name, values in SCO2_NU_COEFFS.items()})
    return info


def sco2_nu_notices(config):
    """Source scope remains distinct from a successful numerical solve."""
    if getattr(config, 'sco2_nu', None) is None or config.sco2_nu.mode != 'experimental':
        return []
    settings = config.sco2_nu
    if 'sco2' not in (config.fluid_A.type, config.fluid_B.type):
        return []
    settings.validate()
    message = (f"sCO2 Nu experimental effective correction [{settings.parameter_version}]; "
               f"source: {settings.source}; declared applicability: {settings.applicability}. "
               "This selection does not certify local Nu or whole-unit validation.")
    g = config.geometry
    if g.L_cell_mm != 7.0 or g.t_wall_mm != 0.6 or g.delta_levelset != 0.0 or config.zones.enabled:
        message += ' Experimental geometry extrapolation beyond the uniform 7 mm / 0.6 mm specimen.'
    return [message]
