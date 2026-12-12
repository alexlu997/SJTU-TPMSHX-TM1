"""枚举选型: 遍历 {拓扑×l×t}, 各跑 size_fixed_cell, Pareto-tag。"""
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
    """A stopped search retains fully evaluated candidates, never a partial solve."""

    def __init__(self, results):
        super().__init__('Design selection cancelled; completed candidates retained')
        self.results = list(results)


def _in_study(snapshot, size, *args, **kwargs):
    """Size one candidate in a worker process with the source snapshot of the parent study."""
    with study_source(snapshot):
        return size(*args, **kwargs)


# The default candidates use the calibrated D-F nodes.
NODES = {"topo": ["Diamond", "Gyroid"],
         "l": list(TRAIN_L_NODES), "t": list(TRAIN_T_NODES)}

def _pool_width(n_jobs, control, count):
    """Return the process count W = min(R, B, count) for two or more candidates.

    B is the CPU budget of the run (RunControl.native_cpu_threads). R is the joblib
    request: n_jobs, where -1 is all CPUs and -2 is all but one, or B if n_jobs is None.
    """
    from joblib import effective_n_jobs
    budget = control.native_cpu_threads()
    requested = budget if n_jobs is None else effective_n_jobs(n_jobs)
    return min(requested, budget, count)


def enumerate_select(cases, arrangement="cross", nodes=None, rho_s=RHO_S,
                     n_jobs=1, k_s=K_STEEL, prop_model="const", height=None,
                     control: RunControl | None = None, *, completed: list | None = None,
                     max_span_m: float | None = None, max_length_m: float | None = None,
                     df_mode: str = "cfd_smooth", _study_drag_basis: dict | None = None):
    """枚举 {拓扑×l×t}, 各跑 size_fixed_cell, 取可行件 + min-V best。
    候选彼此独立 → n_jobs!=1 时用 joblib(loky 进程, 绕 GIL)跨候选并行
    (size_fixed_cell 为顶层函数, 可 pickle); n_jobs=1 走串行(确定性/测试)。
    n_jobs=None 为自动: 请求宽度等于 CPU 预算。进程数 W 不超过 CPU 预算 B,
    每个进程内候选的 RunControl 得预算 B // W; W=1 时串行并使用全部预算。
    快速设计原生调用不接收线程数, 预算只限制进程数。
    结果顺序按 combos 不变, 故并行与串行 feasible/best 一致。
    k_s: 固体热导率 [W/(m·K)]; prop_model: 物性取值温 (const/mean), 均传入定尺。
    height: 矩形迎风高 [m] (None=方形 sz=s, 现状/UI 默认), 透传 size_fixed_cell。
    max_span_m / max_length_m: 外包宽/长上限 [m] (None=默认 S_MAX/LX_MAX), 显式透传至串行与 loky 进程。
    completed: 本次调用的空列表；即使抛出原异常，也保留已完成候选。
    并行只加入完整成功的 wave，失败 wave 的局部结果不在返回范围内。"""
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
            # Finish the active wave before honouring cancellation. Host callbacks
            # remain in this process; no queued candidates launch after that wave.
            # The W processes share the CPU budget B: each candidate RunControl gets the budget B // W.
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
    """对每件标记其所属"某目标最优"tag (仅在可行件中比, 避免不可行件 V=0 误选)。"""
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
