from __future__ import annotations

import json
import os
from pathlib import Path
import time

import pytest

from tm1.applications.protocol.framing import ProtocolError
from tm1.applications.worker.field_exchange import FieldExchange
from tm1.applications.worker.surface_mesh import GeometryCache, export_surface_mesh
from tm1.file_io.output_lock import hold_lock
from tm1.postprocess.lattice_mesh import MeshLimitError, extract_lattice_mesh_native

from .client import HELLO, worker

_CASES_DIR = Path(__file__).resolve().parents[3] / 'examples' / 'cases'


def _load_case(name: str) -> dict:
    return json.loads((_CASES_DIR / name).read_text(encoding='utf-8'))


def test_bounded_mc_enforces_raw_limits_before_full_extraction():
    with pytest.raises(MeshLimitError):
        extract_lattice_mesh_native(
            topology='Gyroid', domain_m=(0.06, 0.03, 0.03), L_mm=7.0, t_mm=0.6,
            phase='S', detail='medium', max_vertices=64, max_triangles=4_000_000,
        )
    with pytest.raises(MeshLimitError):
        extract_lattice_mesh_native(
            topology='Gyroid', domain_m=(0.06, 0.03, 0.03), L_mm=7.0, t_mm=0.6,
            phase='S', detail='medium', max_vertices=2_500_000, max_triangles=64,
        )


def test_worker_crash_leaves_reclaimable_orphan_while_isolating_live_session(tmp_path):
    exchange_root = tmp_path / 'exchange'
    air3d = _load_case('air_3d.json')
    air3d['solver'] = {'Nx': 6, 'Ny': 5, 'Nz': 4}
    env = {**os.environ, 'TM1_FIELD_EXCHANGE_ROOT': str(exchange_root)}

    # Start Worker 1, publish a mesh without releasing, then hard-kill the entire
    # process tree (including any venv launcher child on Windows) to simulate crash.
    args = [
        os.sys.executable, str(Path(__file__).resolve().parents[3] / 'main.py'),
        'worker', '--job-store', str(tmp_path / 'store1'),
    ]
    import subprocess
    from tm1.applications.protocol.catalog import Catalog
    from .client import Client

    proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
    try:
        client = Client(proc, Catalog())
        hello1 = client.call('protocol.hello', HELLO)
        orphan_dir = exchange_root / hello1['field_exchange_session']
        desc = client.call('geometry.export_lattice_mesh', {'config': air3d, 'phase': 'S', 'detail': 'low'})
        assert (orphan_dir / f"{desc['resource_id']}.bin").is_file()
    finally:
        if os.name == 'nt':
            subprocess.run(['taskkill', '/F', '/T', '/PID', str(proc.pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        else:
            proc.kill()
        proc.wait(timeout=10)
        if proc.stdin:
            proc.stdin.close()
        if proc.stdout:
            proc.stdout.close()

    # Wait briefly for OS handle teardown, then confirm orphan session.lock is reclaimable.
    assert orphan_dir.is_dir()
    deadline = time.monotonic() + 5.0
    while True:
        try:
            with hold_lock(orphan_dir / 'session.lock'):
                break
        except Exception:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)

    # Live Worker 2 creates its own session without disturbing the orphan, and cleans its own on exit.
    with worker(tmp_path / 'store2', env=env) as client2:
        hello2 = client2.call('protocol.hello', HELLO)
        live_dir = exchange_root / hello2['field_exchange_session']
        assert live_dir != orphan_dir and live_dir.is_dir()
        d2 = client2.call('geometry.export_lattice_mesh', {'config': air3d, 'phase': 'A', 'detail': 'low'})
        assert (live_dir / f"{d2['resource_id']}.bin").is_file()
        assert client2.call('result.release_block', {'resource_id': d2['resource_id']}) == {'released': True}
    assert not live_dir.exists()


def test_worker_pause_resume_and_midrun_cancel_3d(tmp_path):
    exchange_root = tmp_path / 'exchange'
    air3d = _load_case('air_3d.json')
    air3d['solver'] = {'Nx': 16, 'Ny': 10, 'Nz': 8}
    env = {**os.environ, 'TM1_FIELD_EXCHANGE_ROOT': str(exchange_root)}

    with worker(tmp_path / 'store_pr', env=env) as client:
        hello = client.call('protocol.hello', HELLO)
        session_dir = exchange_root / hello['field_exchange_session']

        # 1. Pause a running 3D solve (enabled via checkpoint_interval_s), then resume from checkpoint
        # and verify 02-field-block + 03-surface-mesh export match the completed result identity.
        out_pr = tmp_path / 'run_pause_resume'
        sub = client.call('job.submit', {
            'route': 'run.full',
            'idempotency_key': 'm04-pause-resume',
            'cpu_limit': 1,
            'args': {'config': air3d, 'output_dir': str(out_pr), 'checkpoint_interval_s': 0.1},
        })
        job_id = sub['job_id']
        client.call('job.pause', {'job_id': job_id})
        paused_or_done = client.wait_state(job_id, ('paused', 'completed', 'failed'), timeout=60)
        assert paused_or_done['state'] in ('paused', 'completed'), paused_or_done

        if paused_or_done['state'] == 'paused':
            ckpt = paused_or_done['outputs']['checkpoint']
            assert Path(ckpt).is_file()
            resumed = client.call('job.submit', {
                'route': 'run.resume',
                'idempotency_key': 'm04-resume-ckpt',
                'cpu_limit': 1,
                'args': {'checkpoint_file': ckpt, 'output_dir': str(tmp_path / 'run_resumed_out')},
            })
            final_snap = client.wait_state(resumed['job_id'], ('completed', 'failed', 'cancelled'), timeout=60)
            final_job_id = resumed['job_id']
        else:
            final_snap = paused_or_done
            final_job_id = job_id

        assert final_snap['state'] == 'completed', final_snap
        fb = client.call('result.export_field_block', {'job_id': final_job_id})
        sm = client.call('result.export_surface_mesh', {
            'job_id': final_job_id, 'expected_result_id': fb['result_id'],
            'phase': 'S', 'field': 'Ts', 'detail': 'low',
        })
        assert (session_dir / f"{fb['resource_id']}.bin").is_file()
        assert (session_dir / f"{sm['resource_id']}.bin").is_file()
        assert client.call('result.release_block', {'resource_id': sm['resource_id']}) == {'released': True}
        assert client.call('result.release_block', {'resource_id': fb['resource_id']}) == {'released': True}

        # 2. Mid-run cancel on a larger 3D case settles cleanly without hanging or leaking children.
        big_air = json.loads(json.dumps(air3d))
        big_air['solver'] = {'Nx': 32, 'Ny': 18, 'Nz': 14}
        sub_c = client.call('job.submit', {
            'route': 'run.full',
            'idempotency_key': 'm04-cancel-midrun',
            'cpu_limit': 1,
            'args': {'config': big_air, 'output_dir': str(tmp_path / 'run_cancel')},
        })
        c_job = sub_c['job_id']
        time.sleep(0.15)
        client.call('job.cancel', {'job_id': c_job})
        settled = client.wait_state(c_job, ('cancelled', 'completed', 'failed'), timeout=60)
        assert settled['state'] in ('cancelled', 'completed'), settled


def test_corrupted_hdf5_and_truncated_metrics_leave_zero_quota(tmp_path):
    exchange = FieldExchange(tmp_path / 'exchange')
    cache = GeometryCache()
    try:
        bad_h5 = tmp_path / 'corrupt.h5'
        bad_m = tmp_path / 'corrupt_metrics.json'
        bad_h5.write_bytes(b'not-an-hdf5-file-truncated')
        bad_m.write_text('{bad json', encoding='utf-8')
        snap = {
            'job_id': 'j_corrupt', 'route': 'run.full', 'state': 'completed',
            'outputs': {'result': str(bad_h5), 'metrics': str(bad_m)},
        }
        with pytest.raises(ProtocolError) as err_fb:
            exchange.export_job(snap)
        assert err_fb.value.data['code'] == 'result.invalid'
        with pytest.raises(ProtocolError) as err_sm:
            export_surface_mesh(
                exchange, cache, job_snapshot=snap,
                expected_result_id='any-id', phase='S', field='Ts', detail='low',
            )
        assert err_sm.value.data['code'] == 'result.invalid'
        assert exchange._reserved_bytes == 0
        assert [p.name for p in exchange.session_dir.iterdir() if p.suffix == '.bin'] == []
    finally:
        exchange.close()
