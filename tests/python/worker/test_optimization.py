"""Check study routes, revisioned reports and the BO child process."""
from copy import deepcopy
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
from time import monotonic, sleep
from uuid import uuid4

import numpy as np
import pytest

from tm1.applications.protocol.catalog import Catalog
from tm1.applications.protocol.framing import encode
from tm1.applications.worker.job_store import TERMINAL
from tm1.data_types.compute_config import ComputeConfig
from tm1.file_io.text_file import read_json
from tm1.run_control.module_ports import RunControl
from .client import ROOT, worker


def study_settings(output):
    """Read the fixed seeded BO case from the step 1 reference inputs."""
    inputs = read_json(ROOT / 'engineering/scripts/restructure_cases.json')
    settings = dict(inputs['bo'])
    config = ComputeConfig.from_dict(dict(settings.pop('config'),
                                          fluid_A=inputs['fluids']['air'], fluid_B=inputs['fluids']['water']))
    flows = settings.pop('mass_flows_kg_s')
    row = {'condition_id': 'air-water'}
    for side, flow in zip('AB', flows):
        fluid = getattr(config, 'fluid_' + side)
        row.update({f'T_in_{side}_K': fluid.T_in_K, f'P_in_{side}_Pa': fluid.P_in_Pa,
                    f'mass_flow_{side}_kg_s': flow})
    return dict(settings, config=config.to_dict(), conditions=[row], output_dir=str(output),
                mass_requirements=None, workers=1)


def submit(client, route, args, cpu_limit=1):
    return client.call('job.submit', dict(route=route, args=args, cpu_limit=cpu_limit,
                                         idempotency_key=uuid4().hex))['job_id']


def test_last_study_update_is_published_without_another_callback(tmp_path, monkeypatch):
    from threading import Event
    from tm1.applications.optimization import optimization_job

    samples = []
    published = Event()
    stop = Event()
    wait = stop.wait
    waits = []

    def wake_early_once(seconds):
        waits.append(seconds)
        return wait(seconds / 2 if len(waits) == 1 else seconds)

    monkeypatch.setattr(stop, 'wait', wake_early_once)
    monkeypatch.setattr(optimization_job, 'Event', lambda: stop)

    def receive(kind, sample):
        samples.append(sample)
        if sample['report_rev'] == 2:
            published.set()

    report = dict(stage='initial', n_evaluated=0, n_usable=0, design_budget=2,
                  pareto_indices=[], history=[], baseline={})
    with optimization_job.LiveReports(tmp_path, receive) as writer:
        started = monotonic()
        writer(dict(report=report, conditions=[], elapsed_s=0., eta_s=None))
        completed = dict(report, n_evaluated=1, n_usable=1, pareto_indices=[0],
                         history=[dict(index=0, status='completed')])
        writer(dict(report=completed, conditions=[], elapsed_s=.2, eta_s=2.))
        assert [(s['report_rev'], s['n_usable']) for s in samples] == [(1, 0), (1, 0)]
        assert published.wait(5), samples
        assert len(waits) >= 2 and monotonic() - started >= 1
    last = samples[-1]
    assert (last['report_file'], last['n_evaluated'], last['n_usable'], last['elapsed_s']) == (
        'live/report-2.json', 1, 1, .2)
    assert read_json(tmp_path / last['report_file']) == completed


def test_large_report_stays_on_disk_and_each_sample_uses_its_revision(tmp_path):
    from tm1.applications.optimization import optimization_job as study
    from tm1.applications.protocol.framing import MAX_FRAME
    events = []
    writer = study.LiveReports(tmp_path, lambda kind, value: events.append(value))
    layout = dict(n_ctrl_x=99, n_ctrl_y=99, symmetric_y=False, spline_order=2,
                  L_bounds=[4., 8.], t_bounds=[.3, .6])
    design = [6.] * (99 * 99) + [.4] * (99 * 99)
    report = dict(format='optimization_v1', status='running', stage='initial', field_spec=layout,
                  dimension=2, n_evaluated=1, design_budget=256, n_usable=0, pareto_indices=[],
                  history=[dict(status='failed', reason='design failed', directory='design_0000', x_decision=design)],
                  baseline={'reason': 'baseline'}, reason='report', initial_designs=[design] * 256)
    conditions = [dict(condition_id=str(i) * 130, status='failed', stage=None, reason=f'{i}'+('x'*270))
                  for i in range(24)]
    update = dict(report=report, conditions=conditions, elapsed_s=1., eta_s=None)
    writer(update)
    first = events[-1]
    path = tmp_path / first['report_file']
    assert first['report_rev'] == 1 and path == tmp_path / 'live/report-1.json'
    assert path.stat().st_size > MAX_FRAME
    assert len(first['conditions_visible']) == 4 and first['conditions_total'] == 24
    assert len(first['conditions_visible'][0]['condition_id']) == 120
    assert first['reasons'] == [row['reason'][:240] for row in conditions[-18:]] + ['baseline', 'report']
    Catalog().validate('defs', 'update', first)
    assert len(encode(first)) < 65536

    report['initial_designs'] = []
    report['n_evaluated'] += 1
    conditions[-1]['reason'] = 'later condition'
    # Same stage and time: counters and reasons belong to the immutable first file.
    writer.written = monotonic()
    writer(update)
    assert events[-1]['n_evaluated'] == 1 and events[-1]['reasons'] == first['reasons']
    for stage in ['proposal', 'evaluation', 'model_fit', 'finished']:
        report['stage'] = stage
        writer(update)
    assert not path.exists()
    assert sorted(p.name for p in path.parent.iterdir()) == ['report-3.json', 'report-4.json', 'report-5.json']
    assert events[-1]['n_evaluated'] == 2 and 'later condition' in events[-1]['reasons']


def test_large_conditions_start_from_file_and_cancel_during_updates(tmp_path, monkeypatch):
    from tm1.applications.gui.controllers.worker_link import WorkerLink
    from tm1.applications.protocol.framing import MAX_FRAME
    link = WorkerLink(tmp_path, RunControl())
    store = link.store
    args = study_settings(tmp_path / 'study')
    row, = args['conditions']
    # These condition IDs are valid, distinct and large enough to require file-backed input.
    args.update(method='sobol', n_init=1, n_iter=0,
                conditions=[dict(row, condition_id=f'{i:04}-' + 'x'*65536) for i in range(257)])
    key = uuid4().hex
    # Use the test client to send the pending GUI request and check every worker response.
    monkeypatch.setattr(link, 'start', lambda: None)
    link.submit_job(key, 'optimization.study', args, 1)
    params = link.jobs[key].submit
    assert 'args' not in params and params['args_file'] == f'inputs/{key}.json'
    assert (store / params['args_file']).stat().st_size > MAX_FRAME
    with worker(store) as client:
        result = client.call('job.submit', params)
        identifier = result['job_id']
        saved = read_json(store / identifier / 'job.json')
        assert saved['args']['conditions'] == args['conditions']
        deadline = monotonic() + 60
        while 'update' not in result['latest'] and result['state'] not in TERMINAL:
            result = client.call('job.status', {'job_id': identifier})
            assert monotonic() < deadline, result['state']
            sleep(.02)
        sample = result['latest']['update']['data']
        assert 'args' not in result and (store / identifier / sample['report_file']).is_file()
        client.call('job.cancel', dict(job_id=identifier))
        stopped = client.wait_state(identifier, TERMINAL)
        assert stopped['state'] == 'cancelled', stopped['error']
        page = client.call('job.events', dict(job_id=identifier, after_seq=0,
                                              until_seq=stopped['last_seq'], limit=100))
        assert page['events'][-1]['data']['state'] == 'cancelled'


def test_sobol_pause_resume_and_independent_ntop_exports(tmp_path):
    direct = study_settings(tmp_path / 'source')
    direct.update(method='sobol', n_init=2, n_iter=0)
    with worker(tmp_path / 'jobs') as client:
        job = submit(client, 'optimization.study', direct)
        client.call('job.pause', {'job_id': job})
        paused = client.wait_state(job, TERMINAL)
        assert paused['state'] == 'paused', paused['error']
        checkpoint = Path(paused['outputs']['report'])
        original = checkpoint.read_bytes()
        resumed = submit(client, 'optimization.resume', dict(checkpoint_file=str(checkpoint),
                         output_dir=str(tmp_path / 'resumed'), workers=1))
        done = client.wait_state(resumed, TERMINAL)
        assert done['state'] == 'completed' and checkpoint.read_bytes() == original
        study = Path(done['outputs']['report']).parent
        record = read_json(done['outputs']['report'])
        index = record['pareto_indices'][0]
        params = dict(study_dir=str(study), design_index=index, out_parent=str(tmp_path), counts=[3, 2])
        other = submit(client, 'optimization.repeat', dict(input_file=done['outputs']['input'],
                       output_dir=str(tmp_path / 'cancelled'), workers=1))
        first = submit(client, 'optimization.export_ntop', params)
        client.call('job.cancel', dict(job_id=other))
        second = submit(client, 'optimization.export_ntop', params)
        assert client.wait_state(other, TERMINAL)['state'] == 'cancelled'
        exports = [client.wait_state(j, TERMINAL) for j in (first, second)]
        assert all(e['state'] == 'completed' for e in exports), exports
        paths = [Path(e['outputs']['directory']) for e in exports]
        assert paths[0] != paths[1]
        for path in paths:
            assert path.parent == tmp_path and path.name.startswith(f'ntop-design{index}-')
            assert len(path.name.rsplit('-', 1)[-1]) == 6
            assert {p.name for p in path.iterdir()} == {'Lfield.csv', 'tfield.csv', 'geometry.csv', 'controls.csv', 'provenance.json'}
        for name in ['geometry.csv', 'controls.csv', 'Lfield.csv', 'tfield.csv']:
            assert (paths[0]/name).read_bytes() == (paths[1]/name).read_bytes()
        outputs = exports[0]['outputs']
        geometry = np.loadtxt(outputs['csv_geometry'], delimiter=',', skiprows=1)
        for role, column in [('csv_L', 2), ('csv_t', 3)]:
            points = np.loadtxt(outputs[role], delimiter=',')
            assert points.shape == (6, 4)
            np.testing.assert_array_equal(points[:, :2], geometry[:, :2])
            np.testing.assert_array_equal(points[:, 2], 0.)
            np.testing.assert_array_equal(points[:, 3], geometry[:, column])
        invalid = submit(client, 'optimization.export_ntop', dict(params, design_index=len(record['history'])))
        rejected = client.wait_state(invalid, TERMINAL)
        assert rejected['state'] == 'failed' and rejected['outputs'] == {}
        assert 'Pareto' in rejected['error']['message'] and set(tmp_path.glob('ntop-design*')) == set(paths)
        for route, args in [('optimization.study', direct), ('optimization.resume', dict(
                checkpoint_file=str(checkpoint), output_dir=str(checkpoint.parent)))]:
            denied = client.wait_state(submit(client, route, args), TERMINAL)
            assert denied['error']['code'] == 'job.output_exists' and denied['outputs'] == {}
            assert checkpoint.read_bytes() == original


def test_locked_bo_seeded_designs_match_the_direct_reference(tmp_path):
    from tm1.applications.optimization.multi_condition_optimizer import run_multi_condition_optimization
    args = study_settings(tmp_path / 'worker-output')
    row, = args['conditions']
    settings = {k: args[k] for k in ('method', 'seed', 'n_init', 'n_iter', 'q_batch', 'field_spec')}
    control = RunControl(cpu_threads=1)
    direct = run_multi_condition_optimization([(row['condition_id'], ComputeConfig.from_dict(args['config']),
            row['mass_flow_A_kg_s'], row['mass_flow_B_kg_s'])], output_dir=tmp_path / 'direct',
            workers=1, control=control, **settings)
    with worker(tmp_path / 'store') as client:
        finished = client.wait_state(submit(client, 'optimization.study', args), TERMINAL, timeout=120)
    assert finished['state'] == 'completed', finished['error']
    actual = read_json(finished['outputs']['report'])
    assert actual['initial_designs'] == direct['initial_designs']
    assert actual['pareto_indices'] == direct['pareto_indices']
    assert len(actual['proposals']) == len(direct['proposals']) == 1
    assert len(actual['history']) == len(direct['history']) == 4
    for result, expected in zip(actual['history'], direct['history'], strict=True):
        for key in ('index', 'x_decision', 'objectives', 'status'):
            assert result[key] == expected[key]


@lru_cache(maxsize=1)
def _windows_apis():
    """Return kernel32 and ntdll bindings for direct Windows process inspection."""
    import ctypes
    from ctypes import wintypes

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ('dwSize', wintypes.DWORD),
            ('cntUsage', wintypes.DWORD),
            ('th32ProcessID', wintypes.DWORD),
            ('th32DefaultHeapID', ctypes.c_void_p),
            ('th32ModuleID', wintypes.DWORD),
            ('cntThreads', wintypes.DWORD),
            ('th32ParentProcessID', wintypes.DWORD),
            ('pcPriClassBase', wintypes.LONG),
            ('dwFlags', wintypes.DWORD),
            ('szExeFile', wintypes.WCHAR * 260),
        ]

    class UNICODE_STRING(ctypes.Structure):
        _fields_ = [
            ('Length', wintypes.USHORT),
            ('MaximumLength', wintypes.USHORT),
            ('Buffer', ctypes.c_void_p),
        ]

    class PROCESS_BASIC_INFORMATION(ctypes.Structure):
        _fields_ = [
            ('ExitStatus', wintypes.LONG),
            ('PebBaseAddress', ctypes.c_void_p),
            ('AffinityMask', ctypes.c_size_t),
            ('BasePriority', wintypes.LONG),
            ('UniqueProcessId', ctypes.c_size_t),
            ('InheritedFromUniqueProcessId', ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.Process32FirstW.argtypes = (wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W))
    kernel32.Process32FirstW.restype = wintypes.BOOL
    kernel32.Process32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W))
    kernel32.Process32NextW.restype = wintypes.BOOL
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL

    ntdll = ctypes.WinDLL('ntdll')
    ntdll.NtQueryInformationProcess.argtypes = (
        wintypes.HANDLE, wintypes.ULONG, wintypes.LPVOID, wintypes.ULONG, ctypes.POINTER(wintypes.ULONG),
    )
    ntdll.NtQueryInformationProcess.restype = wintypes.ULONG
    return ctypes, wintypes, kernel32, ntdll, PROCESSENTRY32W, UNICODE_STRING, PROCESS_BASIC_INFORMATION


def _open_windows_process(pid):
    _, _, kernel32, _, _, _, _ = _windows_apis()
    # PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE
    return kernel32.OpenProcess(0x00101000, False, pid)


def _close_windows_handles(handles):
    _, _, kernel32, _, _, _, _ = _windows_apis()
    for handle in handles:
        if handle:
            kernel32.CloseHandle(handle)


def _windows_process_exited(handle, timeout_ms=0):
    _, _, kernel32, _, _, _, _ = _windows_apis()
    return kernel32.WaitForSingleObject(handle, timeout_ms) == 0


def _windows_parent_pid(handle):
    ctypes, wintypes, _, ntdll, _, _, PROCESS_BASIC_INFORMATION = _windows_apis()
    info = PROCESS_BASIC_INFORMATION()
    needed = wintypes.ULONG(0)
    # ProcessBasicInformation (0)
    status = ntdll.NtQueryInformationProcess(
        handle, 0, ctypes.byref(info), ctypes.sizeof(info), ctypes.byref(needed),
    )
    if status != 0:
        return None
    return int(info.InheritedFromUniqueProcessId)


def _windows_command_line(handle):
    ctypes, wintypes, _, ntdll, _, UNICODE_STRING, _ = _windows_apis()
    size = 1024
    for _ in range(4):
        buf = ctypes.create_string_buffer(size)
        needed = wintypes.ULONG(0)
        # ProcessCommandLineInformation (60)
        status = ntdll.NtQueryInformationProcess(handle, 60, buf, size, ctypes.byref(needed))
        if status == 0:
            text = UNICODE_STRING.from_buffer(buf)
            if not text.Buffer or text.Length == 0:
                return ''
            return ctypes.wstring_at(text.Buffer, text.Length // 2)
        if status in (0xC0000023, 0xC0000004):
            size = max(needed.value, size * 2)
            continue
        return None
    return None


def _windows_child_map():
    ctypes, wintypes, kernel32, _, PROCESSENTRY32W, _, _ = _windows_apis()
    snap = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)  # TH32CS_SNAPPROCESS
    invalid = wintypes.HANDLE(-1).value
    if not snap or snap == invalid:
        raise ctypes.WinError(ctypes.get_last_error())
    by_parent = {}
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        if kernel32.Process32FirstW(snap, ctypes.byref(entry)):
            while True:
                by_parent.setdefault(entry.th32ParentProcessID, []).append(entry.th32ProcessID)
                if not kernel32.Process32NextW(snap, ctypes.byref(entry)):
                    break
    finally:
        kernel32.CloseHandle(snap)
    return by_parent


def _windows_spawn_pool_handles(launcher):
    """Return the job interpreter PID, live spawn_main child PIDs, and held handles.

    Hold SYNCHRONIZE handles for the launcher, interpreter, and spawn_main children
    once all three pool processes are observed alive so Windows cannot reuse those PIDs
    before the exit check runs.
    """
    by_parent = _windows_child_map()
    interpreter = launcher
    interpreter_handle = None
    candidates = by_parent.get(launcher, ())
    # A Windows venv launcher can put the job interpreter one level below the recorded PID.
    for pid in candidates:
        handle = _open_windows_process(pid)
        if not handle:
            continue
        if (not _windows_process_exited(handle, 0)
                and _windows_parent_pid(handle) == launcher
                and '--job-child' in (_windows_command_line(handle) or '')):
            interpreter = pid
            interpreter_handle = handle
            candidates = by_parent.get(interpreter, ())
            break
        _close_windows_handles((handle,))

    if interpreter_handle is None:
        interpreter_handle = _open_windows_process(interpreter)
    if not interpreter_handle or _windows_process_exited(interpreter_handle, 0):
        if interpreter_handle:
            _close_windows_handles((interpreter_handle,))
        return interpreter, [], {}

    handles = {interpreter: interpreter_handle}
    spawn_pids = []
    try:
        for pid in candidates:
            handle = _open_windows_process(pid)
            if not handle:
                continue
            if (not _windows_process_exited(handle, 0)
                    and _windows_parent_pid(handle) == interpreter
                    and 'spawn_main' in (_windows_command_line(handle) or '')):
                handles[pid] = handle
                spawn_pids.append(pid)
            else:
                _close_windows_handles((handle,))
        if len(spawn_pids) < 3:
            _close_windows_handles(handles.values())
            return interpreter, [], {}
        if launcher not in handles:
            launcher_handle = _open_windows_process(launcher)
            if launcher_handle:
                handles[launcher] = launcher_handle
        return interpreter, spawn_pids, handles
    except BaseException:
        _close_windows_handles(handles.values())
        raise


def _assert_windows_processes_exited(handles, timeout_s=5.0):
    """Wait up to timeout_s for each held Windows process handle to signal exit."""
    deadline = monotonic() + timeout_s
    remaining = dict(handles)
    while remaining:
        for pid in list(remaining):
            if _windows_process_exited(remaining[pid], 0):
                remaining.pop(pid)
        if not remaining:
            return
        wait_ms = int(min(0.05, max(0.0, deadline - monotonic())) * 1000)
        if wait_ms <= 0:
            break
        first_handle = next(iter(remaining.values()))
        _windows_process_exited(first_handle, wait_ms)
    still_alive = [pid for pid, handle in remaining.items() if not _windows_process_exited(handle, 0)]
    assert not still_alive, f'Processes still running after job end: {still_alive}'


def _windows_direct_worker_launch():
    """Return the base Python executable and environment without a Windows venv redirector.

    A Windows venv launcher puts its child interpreter in its own kill-on-close Job Object.
    That launcher job hides a missing TerminateJobObject call in TM1. Launching the base
    interpreter with the active venv site-packages on PYTHONPATH and PYTHONNOUSERSITE=1
    matches the frozen desktop process tree, where no venv redirector exists. The base
    site-packages stays on sys.path after the venv entries.
    """
    if sys.prefix == sys.base_prefix:
        return sys.executable, None
    executable = sys._base_executable
    assert Path(executable).is_file(), executable
    venv_root = Path(sys.prefix).resolve()
    entries = [str(ROOT)]
    for candidate in (sysconfig.get_path('purelib'), sysconfig.get_path('platlib'), *sys.path):
        if not candidate:
            continue
        path = Path(candidate).resolve()
        if path == venv_root or venv_root in path.parents:
            text = str(path)
            if text not in entries:
                entries.append(text)
    existing = os.environ.get('PYTHONPATH')
    if existing:
        for item in existing.split(os.pathsep):
            if item and item not in entries:
                entries.append(item)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(entries), PYTHONNOUSERSITE='1')
    return executable, env


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows Job Object acceptance')
def test_locked_bo_windows_process_exit_check_rejects_live_child():
    """Negative control: the process-exit check fails while a watched child stays alive."""
    child = subprocess.Popen([sys.executable, '-c', 'from time import sleep; sleep(30)'])
    handle = _open_windows_process(child.pid)
    assert handle
    try:
        assert _windows_parent_pid(handle) == os.getpid()
        with pytest.raises(AssertionError, match=str(child.pid)):
            _assert_windows_processes_exited({child.pid: handle}, timeout_s=0.1)
        child.kill()
        _assert_windows_processes_exited({child.pid: handle}, timeout_s=5.0)
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=5)
        _close_windows_handles((handle,))


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows Job Object acceptance')
@pytest.mark.parametrize('kill', [False, True])
def test_locked_bo_windows_spawn_pool_ends_with_its_child(tmp_path, kill):
    args = study_settings(tmp_path / 'study')
    args['conditions'].append(dict(args['conditions'][0], condition_id='second'))
    args.update(workers=2, method='sobol', n_iter=0, n_init=2)
    executable, env = _windows_direct_worker_launch()
    with worker(tmp_path / 'store', executable=executable, env=env) as client:
        identifier = submit(client, 'optimization.study', args, cpu_limit=2)
        state = client.wait_state(identifier, {'running'})
        launcher = state['child_pid']
        deadline = monotonic() + 60
        next_status = monotonic()
        handles = {}
        children = []
        # The pool has two workers plus the multiprocessing manager.
        try:
            while len(children) < 3:
                interpreter, children, handles = _windows_spawn_pool_handles(launcher)
                if len(children) >= 3:
                    break
                now = monotonic()
                if now >= next_status:
                    # Keep the worker stdout pipe drained and fail fast if the job ends early.
                    current = client.call('job.status', dict(job_id=identifier))
                    assert current['state'] not in TERMINAL, (current, interpreter, children)
                    next_status = now + 0.25
                assert now < deadline, (state, interpreter, children)
                sleep(0.02)
            # No venv redirector sits above --job-child, so production TerminateJobObject is under test.
            assert interpreter == launcher, (launcher, interpreter)
            if kill:
                subprocess.run(['taskkill', '/F', '/PID', str(interpreter)], check=True, capture_output=True)
            terminal = client.wait_state(identifier, TERMINAL)
            if kill:
                assert terminal['error']['code'] == 'worker.child_crashed'
            else:
                assert terminal['state'] == 'completed', terminal['error']
                assert read_json(terminal['outputs']['report'])['workers'] == 2
            _assert_windows_processes_exited(handles)
        finally:
            _close_windows_handles(handles.values())


def test_locked_bo_gui_is_torch_free_for_sobol_and_qlognei(tmp_path):
    subprocess.run([sys.executable, '-m', 'tests.python.worker.test_optimization', str(tmp_path)],
                   check=True, timeout=160)


def gui_studies(directory):
    from PySide6.QtWidgets import QApplication
    from tm1.applications.gui.controllers import main_thread_gc
    from tests.python.gui_worker_support import _wait_for, configured_window
    app = QApplication.instance() or QApplication([])
    main_thread_gc.install(app)
    with pytest.MonkeyPatch.context() as patch, configured_window(directory, patch, RunControl(cpu_threads=1)) as window:
        patch.setattr('tm1.applications.gui.ui.optimize_panel.optimization_output_dir', lambda: directory)
        page = window.optimization
        for method in ('sobol', 'qlognei'):
            args = study_settings(directory)
            args.update(method=method, n_init=2 if method == 'qlognei' else 8,
                        n_iter=1 if method == 'qlognei' else 0)
            if method == 'qlognei':
                args['mass_requirements'] = dict(solid_density_kg_m3=7800., conditions={
                    'air-water': dict(Q_min_W=1., dP_A_max_Pa=1e5, dP_B_max_Pa=1e5)})
            seen_progress, live = [], []
            patch.setattr(page, '_capture_input', lambda: deepcopy(args))
            page.progress_bar.valueChanged.connect(seen_progress.append)
            def record_live():
                live.append(page.live_details.text())
            page.fit_requested.connect(record_live)
            page.start()
            if method == 'sobol':
                _wait_for(lambda: page._last_drawn >= 1 and page.progress_bar.value() > 0, timeout=60)
                page.cancel_button.click()
            _wait_for(page.is_idle, timeout=120)
            expected = 'cancelled' if method == 'sobol' else 'completed'
            assert page.report['status'] == expected, page.status.text()
            assert any(percent > 0 for percent in seen_progress) and any('已评估' in text for text in live)
            assert 'torch' not in sys.modules
            page.progress_bar.valueChanged.disconnect(seen_progress.append)
            page.fit_requested.disconnect(record_live)
            app.processEvents()


if __name__ == '__main__':
    gui_studies(Path(sys.argv[1]))
