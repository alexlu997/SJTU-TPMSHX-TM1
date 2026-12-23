from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import pytest

from tm1.applications.protocol.framing import ProtocolError
from tm1.applications.worker.field_exchange import FieldExchange
from tm1.applications.worker.surface_mesh import GeometryCache, export_surface_mesh
from tm1.compute import compute
from tm1.data_types.compute_config import ComputeConfig
from tm1.file_io.metrics_io import save_metrics
from tm1.file_io.output_lock import LockBusy, hold_lock
from tm1.file_io.result_io import save_result
from tm1.postprocess.lattice_mesh import MeshLimitError, extract_lattice_mesh_native

from .client import HELLO, worker

_CASES_DIR = Path(__file__).resolve().parents[3] / 'examples' / 'cases'


def _load_case(name: str) -> dict:
    return json.loads((_CASES_DIR / name).read_text(encoding='utf-8'))


def _pid_alive(pid: int) -> bool:
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.GetExitCodeProcess.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        ERROR_ACCESS_DENIED = 5
        ERROR_INVALID_PARAMETER = 87
        STILL_ACTIVE = 259
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            err = ctypes.get_last_error()
            if err == ERROR_INVALID_PARAMETER:
                return False
            if err == ERROR_ACCESS_DENIED:
                return True
            raise OSError(err, f'OpenProcess failed for pid {pid}')
        try:
            code = wintypes.DWORD(0)
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                err = ctypes.get_last_error()
                raise OSError(err, f'GetExitCodeProcess failed for pid {pid}')
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _spawned_child_pid(client, job_id: str) -> int | None:
    events = client.call('job.events', {'job_id': job_id, 'after_seq': 0, 'until_seq': 1000, 'limit': 100})
    for ev in events['events']:
        if ev.get('type') == 'control' and ev.get('data', {}).get('action') == 'spawned':
            return int(ev['data']['child_pid'])
    return None


def test_bounded_mc_enforces_raw_limits_before_full_extraction():
    with pytest.raises(MeshLimitError, match='marching cubes raw vertex'):
        extract_lattice_mesh_native(
            topology='Gyroid', domain_m=(0.06, 0.03, 0.03), L_mm=7.0, t_mm=0.6,
            phase='S', detail='medium', max_vertices=64, max_triangles=4_000_000,
        )
    with pytest.raises(MeshLimitError, match='marching cubes raw triangle'):
        extract_lattice_mesh_native(
            topology='Gyroid', domain_m=(0.06, 0.03, 0.03), L_mm=7.0, t_mm=0.6,
            phase='S', detail='medium', max_vertices=2_500_000, max_triangles=64,
        )


def test_worker_crash_leaves_reclaimable_orphan_while_isolating_live_session(tmp_path):
    exchange_root = tmp_path / 'exchange'
    air3d = _load_case('air_3d.json')
    air3d['solver'] = {'Nx': 6, 'Ny': 5, 'Nz': 4}
    env = {**os.environ, 'TM1_FIELD_EXCHANGE_ROOT': str(exchange_root)}

    # Start Worker 1, publish a mesh without releasing, then hard-kill the entire process tree.
    args = [
        os.sys.executable, str(Path(__file__).resolve().parents[3] / 'main.py'),
        'worker', '--job-store', str(tmp_path / 'store1'),
    ]
    from tm1.applications.protocol.catalog import Catalog
    from .client import Client

    proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
    try:
        client = Client(proc, Catalog())
        hello1 = client.call('protocol.hello', HELLO)
        orphan_dir = exchange_root / hello1['field_exchange_session']
        desc = client.call('geometry.export_lattice_mesh', {'config': air3d, 'phase': 'S', 'detail': 'low'})
        assert (orphan_dir / f"{desc['resource_id']}.bin").is_file()
        assert (orphan_dir / 'session.lock').is_file()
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

    # Confirm the orphan lock file still exists on disk and becomes reclaimable after crash.
    orphan_lock = orphan_dir / 'session.lock'
    assert orphan_dir.is_dir() and orphan_lock.is_file()
    deadline = time.monotonic() + 5.0
    while True:
        try:
            with hold_lock(orphan_lock):
                break
        except LockBusy:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)

    # Live Worker 2 keeps its own session.lock exclusively locked (cannot be reclaimed while alive).
    with worker(tmp_path / 'store2', env=env) as client2:
        hello2 = client2.call('protocol.hello', HELLO)
        live_dir = exchange_root / hello2['field_exchange_session']
        live_lock = live_dir / 'session.lock'
        assert live_dir != orphan_dir and live_lock.is_file()
        with pytest.raises(LockBusy):
            with hold_lock(live_lock):
                pass
        d2 = client2.call('geometry.export_lattice_mesh', {'config': air3d, 'phase': 'A', 'detail': 'low'})
        assert (live_dir / f"{d2['resource_id']}.bin").is_file()
        assert client2.call('result.release_block', {'resource_id': d2['resource_id']}) == {'released': True}
    assert not live_dir.exists()


def test_worker_strict_pause_resume_and_midrun_cancel_3d(tmp_path):
    exchange_root = tmp_path / 'exchange'
    air3d = _load_case('air_3d.json')
    # Large enough to stay running for >1 s so pause and cancel deterministically act mid-run.
    air3d['solver'] = {'Nx': 48, 'Ny': 24, 'Nz': 24}
    env = {**os.environ, 'TM1_FIELD_EXCHANGE_ROOT': str(exchange_root)}

    with worker(tmp_path / 'store_pr', env=env) as client:
        hello = client.call('protocol.hello', HELLO)
        session_dir = exchange_root / hello['field_exchange_session']

        # 1. Strict pause -> checkpoint -> run.resume -> completed -> 02 & 03 identity verification.
        out_pr = tmp_path / 'run_pause_resume'
        sub = client.call('job.submit', {
            'route': 'run.full',
            'idempotency_key': 'm04-strict-pause-resume',
            'cpu_limit': 1,
            'args': {'config': air3d, 'output_dir': str(out_pr), 'checkpoint_interval_s': 0.1},
        })
        job_id = sub['job_id']
        running_snap = client.wait_state(job_id, ('running',), timeout=30)
        assert running_snap['state'] == 'running'
        pause_pid = _spawned_child_pid(client, job_id)
        assert pause_pid is not None
        assert _pid_alive(pause_pid)

        client.call('job.pause', {'job_id': job_id})
        paused_snap = client.wait_state(job_id, ('paused', 'completed', 'failed'), timeout=60)
        assert paused_snap['state'] == 'paused', paused_snap
        assert not _pid_alive(pause_pid)

        ckpt = paused_snap['outputs']['checkpoint']
        assert Path(ckpt).is_file()

        resumed = client.call('job.submit', {
            'route': 'run.resume',
            'idempotency_key': 'm04-strict-resume-ckpt',
            'cpu_limit': 1,
            'args': {'checkpoint_file': ckpt, 'output_dir': str(tmp_path / 'run_resumed_out')},
        })
        resumed_job_id = resumed['job_id']
        assert resumed_job_id != job_id
        final_snap = client.wait_state(resumed_job_id, ('completed', 'failed', 'cancelled'), timeout=120)
        assert final_snap['state'] == 'completed', final_snap

        fb = client.call('result.export_field_block', {'job_id': resumed_job_id})
        sm = client.call('result.export_surface_mesh', {
            'job_id': resumed_job_id, 'expected_result_id': fb['result_id'],
            'phase': 'S', 'field': 'Ts', 'detail': 'low',
        })
        assert fb['job_id'] == resumed_job_id and sm['job_id'] == resumed_job_id
        assert fb['result_id'] == sm['result_id']
        assert (session_dir / f"{fb['resource_id']}.bin").is_file()
        assert (session_dir / f"{sm['resource_id']}.bin").is_file()
        assert client.call('result.release_block', {'resource_id': sm['resource_id']}) == {'released': True}
        assert client.call('result.release_block', {'resource_id': fb['resource_id']}) == {'released': True}

        # 2. Strict mid-run cancel -> settled as cancelled and child PID confirmed exited.
        sub_c = client.call('job.submit', {
            'route': 'run.full',
            'idempotency_key': 'm04-strict-cancel-midrun',
            'cpu_limit': 1,
            'args': {'config': air3d, 'output_dir': str(tmp_path / 'run_cancel')},
        })
        c_job = sub_c['job_id']
        running_c = client.wait_state(c_job, ('running',), timeout=30)
        assert running_c['state'] == 'running'
        cancel_pid = _spawned_child_pid(client, c_job)
        assert cancel_pid is not None
        assert _pid_alive(cancel_pid)

        client.call('job.cancel', {'job_id': c_job})
        settled = client.wait_state(c_job, ('cancelled', 'completed', 'failed'), timeout=60)
        assert settled['state'] == 'cancelled', settled
        deadline = time.monotonic() + 5.0
        while _pid_alive(cancel_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _pid_alive(cancel_pid)


def test_single_fault_corrupted_hdf5_and_corrupted_metrics_leave_zero_quota(tmp_path):
    air3d = _load_case('air_3d.json')
    air3d['solver'] = {'Nx': 5, 'Ny': 4, 'Nz': 3}
    _, res3d, met3d = compute(ComputeConfig.from_dict(air3d))
    good_h5 = tmp_path / 'good_results.h5'
    good_m = tmp_path / 'good_metrics.json'
    save_result(res3d, good_h5)
    save_metrics(met3d, good_m)

    exchange = FieldExchange(tmp_path / 'exchange')
    cache = GeometryCache()
    try:
        # Case A: ONLY HDF5 is corrupted; metrics.json is valid.
        bad_h5 = tmp_path / 'corrupt_only.h5'
        bad_h5.write_bytes(b'not-an-hdf5-file-truncated')
        snap_bad_h5 = {
            'job_id': 'j_bad_h5', 'route': 'run.full', 'state': 'completed',
            'outputs': {'result': str(bad_h5), 'metrics': str(good_m)},
        }
        with pytest.raises(ProtocolError) as err_fb_a:
            exchange.export_job(snap_bad_h5)
        assert err_fb_a.value.data['code'] == 'result.invalid'
        with pytest.raises(ProtocolError) as err_sm_a:
            export_surface_mesh(
                exchange, cache, job_snapshot=snap_bad_h5,
                expected_result_id=str(res3d.result_id), phase='S', field='Ts', detail='low',
            )
        assert err_sm_a.value.data['code'] == 'result.invalid'
        assert exchange._reserved_bytes == 0
        assert [p.name for p in exchange.session_dir.iterdir() if p.suffix == '.bin'] == []

        # Case B: HDF5 is valid; ONLY metrics.json is corrupted.
        bad_m = tmp_path / 'corrupt_only_metrics.json'
        bad_m.write_text('{bad json', encoding='utf-8')
        valid_h5_copy = tmp_path / 'valid_results_copy.h5'
        shutil.copy2(good_h5, valid_h5_copy)
        snap_bad_m = {
            'job_id': 'j_bad_metrics', 'route': 'run.full', 'state': 'completed',
            'outputs': {'result': str(valid_h5_copy), 'metrics': str(bad_m)},
        }
        with pytest.raises(ProtocolError) as err_fb_b:
            exchange.export_job(snap_bad_m)
        assert err_fb_b.value.data['code'] == 'result.invalid'
        with pytest.raises(ProtocolError) as err_sm_b:
            export_surface_mesh(
                exchange, cache, job_snapshot=snap_bad_m,
                expected_result_id=str(res3d.result_id), phase='S', field='Ts', detail='low',
            )
        assert err_sm_b.value.data['code'] == 'result.invalid'
        assert exchange._reserved_bytes == 0
        assert [p.name for p in exchange.session_dir.iterdir() if p.suffix == '.bin'] == []
    finally:
        exchange.close()
