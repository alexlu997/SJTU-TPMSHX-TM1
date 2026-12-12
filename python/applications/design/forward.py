"""Quick design through public preparation, solver and postprocessing APIs."""
from dataclasses import dataclass, field
from uuid import uuid4
from tm1.run_control.module_ports import RunControl
from tm1.data_types.portable_data import mutable_data
from tm1.data_types.performance_result import MetricValue
from tm1.run_control.diagnostics import record_value
from tm1.run_control.run_warnings import record_warning
from tm1.model_configs.model_parameters import load_quick_design_parameters

_QUICK_PARAMETERS = load_quick_design_parameters()
K_STEEL = _QUICK_PARAMETERS['k_s']
LTNE_TOL = _QUICK_PARAMETERS['tol']
from tm1.cpp_interface import _native_flow

@dataclass
class ForwardResult:
    T_out_hot: float; T_out_cold: float
    Q_hot: float; Q_cold: float
    dP_hot_frac: float; dP_cold_frac: float
    Re_hot: float; Re_cold: float
    fields: tuple | None = field(default=None, repr=False)  # (Ta,Tb,Ts) 供 warm-start

    run_status: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    energy_imbalance: MetricValue | None = None
    # Typed records {code, message, details}: the preparation records, then the solver records.
    diagnostic_records: tuple = ()
    drag_basis: dict | None = None

def forward(case, topo: str, l: float, t: float, s: float, Lx: float,
            arrangement: str = "cross", init=None, k_s: float = K_STEEL,
            prop_model: str = "const", tol: float = LTNE_TOL,
            height=None, *, df_mode: str = "cfd_smooth",
            control: RunControl | None = None) -> ForwardResult:
    from tm1.preprocess.api import prepare_quick_design
    from tm1.solvers.api import run_case
    from tm1.postprocess.api import evaluate
    control = control or RunControl()
    control.check_cancelled()
    prep_kwargs = dict(init=init, k_s=k_s, prop_model=prop_model, tol=tol, height=height)
    if df_mode != "cfd_smooth":
        prep_kwargs["df_mode"] = df_mode
    prepared = prepare_quick_design(
        case, topo, l, t, s, Lx, arrangement, case_id=str(uuid4()), **prep_kwargs)
    result = run_case(prepared, control=control)
    performance = evaluate(result)
    names = ('T_out_A', 'T_out_B', 'Q', 'Q_cold', 'dP_A', 'dP_B', 'Re_A', 'Re_B')
    values = []
    for name in names:
        metric = performance.metrics[name]
        if metric.status != 'available':
            raise ValueError(f'quick-design {name}: {metric.status}: {metric.reason}')
        values.append(metric.value)
    values[4] = _native_flow.relative_pressure(values[4], case.P_in_h)
    values[5] = _native_flow.relative_pressure(values[5], case.P_in_c)
    messages = list(result.metadata['diagnostics']['warnings_list'])
    for message in messages:
        record_warning(('quick-design', message), message)
    return ForwardResult(*values, fields=tuple(result.fields[name] for name in ('Ta', 'Tb', 'Ts')),
                         run_status=mutable_data(result.run_status), warnings=messages,
                         energy_imbalance=performance.metrics.get('energy_imbalance_rel'),
                         diagnostic_records=record_value((*prepared.metadata['diagnostic_records'],
                                                          *result.metadata['diagnostic_records'])),
                         drag_basis=mutable_data(prepared.parameters['drag_basis']) if 'drag_basis' in prepared.parameters else None)
