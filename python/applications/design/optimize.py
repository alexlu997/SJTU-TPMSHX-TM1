from __future__ import annotations
import numpy as np
from scipy.optimize import minimize

from .sizing import size_fixed_cell, Design, RHO_S
from tm1.model_configs.model_parameters import load_quick_design_parameters

_QUICK_PARAMETERS = load_quick_design_parameters()
K_STEEL = _QUICK_PARAMETERS['k_s']
from tm1.run_control.module_ports import RunControl

from tm1.model_configs.df_domain import TRAIN_L as L_BOUNDS, TRAIN_T as T_BOUNDS

def warm_start_joint(cases, baseline: Design, arrangement: str = "cross",
                     maxiter: int = 20, rho_s: float = RHO_S,
                     k_s: float = K_STEEL, prop_model: str = "const",
                     height=None, control: RunControl | None = None,
                     max_span_m: float | None = None,
                     max_length_m: float | None = None,
                     df_mode: str = "cfd_smooth",
                     _study_drag_basis: dict | None = None) -> Design:
    from .cases import validate_design_cases
    validate_design_cases(cases)
    bound_kwargs = {}
    if max_span_m is not None:
        bound_kwargs['max_span_m'] = max_span_m
    if max_length_m is not None:
        bound_kwargs['max_length_m'] = max_length_m
    topo = baseline.topo
    l_bounds, t_bounds = L_BOUNDS, T_BOUNDS
    study_basis = _study_drag_basis
    if study_basis is None and df_mode != "cfd_smooth":
        baseline_basis = getattr(baseline, 'drag_basis', None)
        if baseline_basis is not None and baseline_basis.get('stayed_smooth'):
            study_basis = dict(baseline_basis, refine_bounds=None)
        else:
            from tm1.preprocess.quick_design import resolve_study_drag_basis
            study_basis = resolve_study_drag_basis(cases, [(topo, baseline.l, baseline.t)], df_mode=df_mode)
    if study_basis is not None:
        bound_kwargs['df_mode'] = study_basis['effective_df_mode']
        bound_kwargs['_study_drag_basis'] = study_basis
        if study_basis.get('refine_bounds') is not None:
            l_bounds, t_bounds = study_basis['refine_bounds']
            if l_bounds[0] >= l_bounds[1] and t_bounds[0] >= t_bounds[1]:
                return baseline
    control = control or RunControl()

    def obj(x) -> float:
        control.check_cancelled()
        l, t = float(x[0]), float(x[1])
        if not (l_bounds[0] <= l <= l_bounds[1]
                and t_bounds[0] <= t <= t_bounds[1]):
            return 1e9
        d = size_fixed_cell(cases, topo, l, t, arrangement, rho_s=rho_s,
                            k_s=k_s, prop_model=prop_model, height=height, control=control,
                            **bound_kwargs)
        return d.V if d.feasible else 1e9

    res = minimize(obj, np.array([baseline.l, baseline.t]),
                   method="Nelder-Mead", bounds=[l_bounds, t_bounds],
                   options={"xatol": 0.05, "fatol": 1e-6, "maxiter": maxiter})
    d = size_fixed_cell(cases, topo, float(res.x[0]), float(res.x[1]),
                        arrangement, rho_s=rho_s, k_s=k_s, prop_model=prop_model,
                        height=height, control=control, **bound_kwargs)
    if (not d.feasible) or d.V >= baseline.V:      # 下界对照 → 回退
        return baseline
    return d
