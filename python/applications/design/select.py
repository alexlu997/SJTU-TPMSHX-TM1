from __future__ import annotations
from tm1.model_configs.df_domain import TRAIN_L_NODES, TRAIN_T_NODES
from .sizing import size_fixed_cell, RHO_S
from tm1.model_configs.model_parameters import load_quick_design_parameters

_QUICK_PARAMETERS = load_quick_design_parameters()
K_STEEL = _QUICK_PARAMETERS['k_s']
from tm1.run_control.module_ports import RunControl
from tm1.run_control.cancellation import CancelledError
from tm1.run_control.provenance import source_context, study_source

class SelectionCancelled(CancelledError):

    def __init__(self, results):
        super().__init__('Design selection cancelled; completed candidates retained')
        self.results = list(results)

def _in_study(snapshot, size, *args, **kwargs):
    with study_source(snapshot):
        return size(*args, **kwargs)

NODES = {"topo": ["Diamond", "Gyroid"],
         "l": list(TRAIN_L_NODES), "t": list(TRAIN_T_NODES)}

def _pool_width(n_jobs, control, count):
    from joblib import effective_n_jobs
    budget = control.native_cpu_threads()
    requested = budget if n_jobs is None else effective_n_jobs(n_jobs)
    return min(requested, budget, count)

def enumerate_select(cases, arrangement="cross", nodes=None, rho_s=RHO_S,
                     n_jobs=1, k_s=K_STEEL, prop_model="const", height=None,
                     control: RunControl | None = None, *, completed: list | None = None,
                     max_span_m: float | None = None, max_length_m: float | None = None,
                     df_mode: str = "cfd_smooth", _study_drag_basis: dict | None = None):
    if completed:
        raise ValueError('completed must be empty for each selection run')
    from .cases import validate_design_cases
    validate_design_cases(cases)
    bound_kwargs = {}
    if max_span_m is not None:
        bound_kwargs['max_span_m'] = max_span_m
    if max_length_m is not None:
        bound_kwargs['max_length_m'] = max_length_m
    nd = nodes or NODES
    combos = [(topo, l, t) for topo in nd["topo"]
              for l in nd["l"] for t in nd["t"]]
    if _study_drag_basis is not None:
        study_basis = _study_drag_basis
        bound_kwargs['df_mode'] = study_basis['effective_df_mode']
        bound_kwargs['_study_drag_basis'] = study_basis
    elif df_mode != "cfd_smooth":
        from tm1.preprocess.quick_design import resolve_study_drag_basis
        study_basis = resolve_study_drag_basis(cases, combos, df_mode=df_mode)
        bound_kwargs['df_mode'] = study_basis['effective_df_mode']
        bound_kwargs['_study_drag_basis'] = study_basis
    control = control or RunControl()
    results = [] if completed is None else completed
    try:
        control.check_cancelled()
        width = 1 if n_jobs == 1 or len(combos) <= 1 else _pool_width(n_jobs, control, len(combos))
        if width == 1:
            for topo, l, t in combos:
                control.check_cancelled()
                results.append(size_fixed_cell(cases, topo, l, t, arrangement,
                                               rho_s=rho_s, k_s=k_s, prop_model=prop_model,
                                               height=height, control=control, **bound_kwargs))
        else:
            from joblib import Parallel, delayed
            worker_control = RunControl(
                backend=control.backend, native_library=control.native_library,
                native_table_directory=control.native_table_directory,
                cpu_threads=control.native_cpu_threads() // width)
            snapshot = source_context()
            with Parallel(n_jobs=width, backend="loky") as parallel:
                for start in range(0, len(combos), width):
                    control.check_cancelled()
                    results.extend(parallel(
                        delayed(_in_study)(snapshot, size_fixed_cell, cases, topo, l, t, arrangement,
                                           rho_s=rho_s, k_s=k_s, prop_model=prop_model,
                                           height=height, control=worker_control, **bound_kwargs)
                        for topo, l, t in combos[start:start + width]))
        control.check_cancelled()
    except CancelledError as exc:
        raise SelectionCancelled(results) from exc
    feasible = [d for d in results if d.feasible]
    best = min(feasible, key=lambda d: d.V) if feasible else None
    return results, best          # results = 全部候选 (含不可行, 供汇总表 40 行)

def pareto_tags(designs) -> dict:
    tags: dict = {}
    feasible = [d for d in designs if getattr(d, "feasible", False)]
    if not feasible:
        return tags
    for key, name in [(lambda d: d.V, "min-V"),
                      (lambda d: d.weight, "min-wt"),
                      (lambda d: d.dP_hot_max, "min-dP")]:
        b = min(feasible, key=key)
        tags.setdefault(id(b), []).append(name)
    return tags
