"""Read independent result reports from the native result module."""
import json

from . import _native_result as core, extensions
from ._native_diagnostics import native_code, native_error
from ._native_result_stage import _Evidence, _Fault, _text

__all__ = ['query_result', 'METRICS', 'APPLICABILITY', 'PHYSICAL_BALANCE', 'QUALIFICATION']

METRICS = 0
APPLICABILITY = 1
PHYSICAL_BALANCE = 2
QUALIFICATION = 3


def _result_error(status, cause, message):
    operation = 'tpmshx_result_stage_query_v3'
    if status == 4 and cause == 6:
        return native_error('result', operation, status, message, cause=cause, key=message)
    if status == 4 and native_code('result', operation, status, cause=cause) == 'contract.unknown_status':
        message = 'native result stage returned an invalid numerical cause'
    return native_error('result', operation, status, message or f'native result stage failed with status {status}',
                        cause=cause)


def query_result(result, query, declaration_dimension, raw_field_names, *, metric_spec=None, metrics=None):
    """Return the report and metric rows in their recorded order."""
    module = extensions.load('result').module
    packed = _Evidence()
    try:
        tree = packed.pack(result, query, declaration_dimension, raw_field_names, module.saved_gate_names)
        selection = (tuple(_text(getattr(metric_spec, field)) for field in ('name', 'unit', 'definition_version', 'description'))
                     if metric_spec is not None else None)
        supplied = {_text(name): _text(value.status) for name, value in (metrics or {}).items()}

        def emit(events):
            try:
                core.notify(events, stacklevel=6)
            except BaseException as error:
                return packed.fault(error)
            return None

        output, events, status, cause, _, token, message = module.query(tree, _Fault, query, selection, supplied, emit)
        if status and token:
            if token in packed.exceptions:
                raise packed.exceptions[token]
            raise native_error('result', 'tpmshx_result_stage_query_v3', status,
                               f'Native result returned unknown host token {token}', cause=cause, unresolved_token=token)
        core.notify(events, stacklevel=5)
        if status:
            raise _result_error(status, cause, message)
        text, rows = output
        report = json.loads(text)
        if packed.borrowed_gates:
            qualification = report['qualification'] if query == METRICS else report
            gates = qualification['convergence']['gates']
            for name in gates.keys() & packed.borrowed_gates.keys():
                gates[name] = packed.borrowed_gates[name]
        return report, rows if query == METRICS else ()
    finally:
        packed.exceptions.clear()
