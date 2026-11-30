"""Compare public result queries with the independent Python reference."""
from dataclasses import asdict


def native_report(result, query='evaluate', request=None, metrics=None):
    from tm1.postprocess import api
    if query == 'evaluate':
        return metric_report(api.evaluate(result, request))
    if query == 'qualification':
        return thaw(api.evaluate_qualification(result, metrics))
    return thaw(getattr(api, 'evaluate_' + query)(result))


def python_report(result, request=None):
    from tests.python.native.result_reference.api import evaluate
    return metric_report(evaluate(result, request))


def metric_report(value):
    return {'source_result_id': value.source_result_id,
            'metrics': {k: asdict(v) for k, v in value.metrics.items()},
            'qualification': thaw(value.qualification)}


def thaw(value):
    from collections.abc import Mapping
    if isinstance(value, Mapping):
        return {k: thaw(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [thaw(v) for v in value]
    return value
