"""Measure nested HDF5 reads in a separate installed-runtime export, not a desktop frame."""
import json
from pathlib import Path
import sys
from time import perf_counter_ns

from tm1.applications.worker import field_exchange

root = Path.cwd().resolve()
assert Path(sys.executable).resolve().is_relative_to(root)
job = Path(sys.argv[1])
record = json.loads(job.read_text(encoding='utf8'))
terminal = json.loads(job.with_name('terminal.json').read_text(encoding='utf8'))
assert record['route'] == 'run.full' and terminal['state'] == 'completed'
snapshot = dict(terminal, job_id=record['job_id'], route=record['route'])
spans = {}


def wrap(name):
    original = getattr(field_exchange, name)

    def timed(*args, **kwargs):
        start = perf_counter_ns()
        result = original(*args, **kwargs)
        spans.setdefault(name, []).append((perf_counter_ns()-start)/1e6)
        return result

    setattr(field_exchange, name, timed)


for op in ('load_result_header', 'load_result_field', 'load_metrics'):
    wrap(op)
exchange = field_exchange.FieldExchange(root/'exchange')
try:
    start = perf_counter_ns()
    desc = exchange.export_job(snapshot)
    elapsed = (perf_counter_ns()-start)/1e6
    assert len(spans['load_result_field']) == 3
    hdf5 = sum(spans['load_result_header']) + sum(spans['load_result_field'])
    assert exchange.release(desc['resource_id']) == {'released': True}
    assert exchange._reserved_bytes == 0
    print(json.dumps(dict(job=desc['job_id'], result=desc['result_id'], size=desc['byte_length'],
                          export_ms=elapsed, hdf5_api_ms=hdf5, spans=spans)))
finally:
    exchange.close()
