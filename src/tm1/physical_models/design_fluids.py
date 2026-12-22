from __future__ import annotations
from tm1.run_control.run_warnings import range_context

from tm1.physical_models import fluid_props as _registry
from tm1.physical_models.fluid_props import Props as Props
from tm1.physical_models._native_gateway import _native_properties
from tm1.physical_models.tpms_calc import nu_from_Re, nu_re_window as nu_re_window
from tm1.physical_models.nu_correlations import (
    DESIGN_NU_REFERENCE_STATES as DESIGN_NU_REFERENCE_STATES,
    NU_RE_FIT_RANGE as NU_RE_FIT_RANGE,
    WATER_NU_RE_RANGE as WATER_NU_RE_RANGE,
    SCO2_NU_RE_RANGE as SCO2_NU_RE_RANGE,
    nu_water_topo,
    nu_sco2_topo,
    _warn_extrap, _warn_water_nu, _warn_sco2_nu, record_quick_sco2_pr_notice,
)
from tm1.physical_models.tpms_props import record_temperature_ranges

def record_native_design_ranges(fluid, topo, temperature, reynolds):
    record_temperature_ranges(fluid, temperature, source='property')
    if fluid in DESIGN_NU_REFERENCE_STATES:
        with range_context(stage='design-nu-representative-pr', layout='scalar'):
            record_temperature_ranges(fluid, DESIGN_NU_REFERENCE_STATES[fluid][0], source='property')
    if fluid == 'air':
        _warn_extrap(topo, reynolds, reynolds, reynolds)
    elif fluid == 'water':
        _warn_water_nu(max(reynolds, 1.), max(reynolds, 1.), topo, reynolds)
    elif fluid == 'sco2':
        record_quick_sco2_pr_notice()
        _warn_sco2_nu(max(reynolds, 1.), max(reynolds, 1.), topo, reynolds)
    else:
        raise ValueError(f'unknown fluid {fluid!r}')

def fluid_props(fluid: str, T_K: float, P_Pa: float) -> Props:
    # Absolute pressure enters air density and sCO2 properties. Current water
    # property primitives and the other air correlations depend on T only.
    m = _registry.get(fluid)            # raises ValueError on unknown
    _registry.check_water_state(m.name, T_K, P_Pa, where='quick-design properties')
    rho = m.rho(T_K, P_Pa); mu = m.mu(T_K, P_Pa)
    k = m.k(T_K, P_Pa); cp = m.cp(T_K, P_Pa)
    return Props(rho, mu, k, cp, _native_properties.prandtl(mu, cp, k))

def fluid_nu(fluid: str, topo: str, Re: float, eps_f: float,
             L_mm: float, D_h_mm: float) -> float:
    if fluid == "air":
        return nu_from_Re(topo, Re, eps_f, L_mm, D_h_mm)
    if fluid == "water":
        with range_context(stage='design-nu-representative-pr', layout='scalar'):
            Pr_w = fluid_props("water", *DESIGN_NU_REFERENCE_STATES['water']).Pr
        return nu_water_topo(topo, Re, Pr_w)
    if fluid == "sco2":
        # representative far-from-critical sCO2 (D-7-6 mid ~480K/9MPa)
        with range_context(stage='design-nu-representative-pr', layout='scalar'):
            Pr_s = fluid_props("sco2", *DESIGN_NU_REFERENCE_STATES['sco2']).Pr
        record_quick_sco2_pr_notice()
        return nu_sco2_topo(topo, Re, Pr_s, L_mm, D_h_mm)
    raise ValueError(f"unknown fluid {fluid!r}")
