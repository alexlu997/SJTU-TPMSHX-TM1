"""Measure process startup and query latency with the public worker and CLI entries."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import numpy as np

from tm1.applications.protocol.catalog import Catalog
from tm1.data_types.compute_config import ComputeConfig
from .client import HELLO, ROOT, worker
from .test_queries import GEOMETRY, GRID, POINT, SWEEP


def measure(folder):
    catalog = Catalog()
    start = perf_counter()
    with worker(folder / 'jobs', catalog=catalog) as client:
        client.call('protocol.hello', HELLO)
        startup = perf_counter() - start
        cfg = ComputeConfig()
        short = [('model.tpms_geometry', GEOMETRY), ('model.suggest_grid', GRID), ('model.tpms_point', POINT),
                 ('case.resolve_inlet_flow', {'config': cfg.to_dict()}), ('case.preflight', {'config': cfg.to_dict()})]
        for method, params in short:
            client.call(method, params)
        data = json.loads((ROOT / 'examples/three_module/air_2d.json').read_text())
        data['solver'].update(Nx=70, Ny=90)
        input_file = folder / 'input.json'
        input_file.write_text(json.dumps(data), encoding='utf-8')
        output = folder / 'load'
        times = {name: [] for name, _ in short}
        # The first saved checkpoint proves that the competing process reached the solver.
        with subprocess.Popen([sys.executable, str(ROOT / 'main.py'), 'run', str(input_file), str(output),
                               '--case-id', 'worker-load', '--cpu-threads', '1', '--checkpoint-interval', '30'],
                              stdout=sys.stderr) as load:
            while not (output / 'checkpoint.h5').is_file():
                if load.poll() is not None:
                    raise RuntimeError('Load process ended before the first solver checkpoint')
                sleep(.01)
            for _ in range(30):
                for method, params in short:
                    t = perf_counter()
                    client.send(method, params)
                    response = client.read_frame()
                    times[method].append(1000 * (perf_counter() - t))
                    assert 'result' in client.validate(response)
            assert load.poll() is None, 'The competing solve ended before the last sample'
            assert load.wait(timeout=180) in (0, 2)
            assert (output / 'metrics.json').exists()
        job = client.call('job.submit', dict(route='run.full', idempotency_key='during-sweep', cpu_limit=1,
            args=dict(config=ComputeConfig.from_dict(data).to_dict(), case_id='cancel-me',
                      output_dir=str(folder / 'cancel-load'), checkpoint_interval_s=30)))
        job_id = job['job_id']
        client.wait_state(job_id, {'running'})
        t = perf_counter()
        sweep = client.send('design.sensitivity_sweep', dict(SWEEP, steps=25))
        queued = perf_counter()
        point = client.send('model.tpms_geometry', GEOMETRY)
        cancel_start = perf_counter()
        cancel = client.send('job.cancel', dict(job_id=job_id))
        replies = {}
        while len(replies) < 3:
            response = client.read_frame()
            arrived = perf_counter()
            client.validate(response)
            if 'id' in response:
                replies[response['id']] = arrived, response['result']
        elapsed = replies[sweep][0] - t
        delay = replies[point][0] - queued
        cancel_ms = 1000 * (replies[cancel][0] - cancel_start)
        assert replies[cancel][0] < replies[sweep][0] <= replies[point][0]
        assert replies[sweep][1]['failure_count'] == 0 and replies[cancel][1]['cancel_requested']
        client.wait_state(job_id, {'cancelled'})
        client.call('sys.shutdown', {})
    return dict(start_s=startup, samples_per_method=30,
                short_p95_ms={k: float(np.percentile(v, 95)) for k, v in times.items()},
                sweep_25x25_s=elapsed, short_during_sweep_s=delay, cancel_during_sweep_ms=cancel_ms)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--ci-limits', action='store_true')
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        measurements = measure(Path(folder))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(measurements, indent=2) + '\n', encoding='utf-8')
    print(args.output.read_text(encoding='utf-8'))
    if args.ci_limits:
        assert measurements['start_s'] < 5
        assert max(measurements['short_p95_ms'].values()) < 20
