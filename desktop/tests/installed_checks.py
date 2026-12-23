"""Exercise a fresh installation without changing system or user settings."""
import argparse
import ctypes as ct
from ctypes import wintypes as wt
import json
import os
from pathlib import Path
import subprocess
from time import monotonic, sleep

from verify_kit import HERE, OUTPUT, REPORTS, SETUP, SOURCE, inventory, sha

K = ct.WinDLL('kernel32', use_last_error=True)
U = ct.WinDLL('user32', use_last_error=True)


def api(lib, name, result, *args):
    f = getattr(lib, name)
    f.restype, f.argtypes = result, args
    return f


class Entry(ct.Structure):
    _fields_ = [('size', wt.DWORD), ('usage', wt.DWORD), ('pid', wt.DWORD), ('heap', ct.c_size_t),
                ('module', wt.DWORD), ('threads', wt.DWORD), ('parent', wt.DWORD), ('priority', wt.LONG),
                ('flags', wt.DWORD), ('exe', wt.WCHAR * 260)]


snapshot = api(K, 'CreateToolhelp32Snapshot', wt.HANDLE, wt.DWORD, wt.DWORD)
first = api(K, 'Process32FirstW', wt.BOOL, wt.HANDLE, ct.POINTER(Entry))
advance = api(K, 'Process32NextW', wt.BOOL, wt.HANDLE, ct.POINTER(Entry))
close = api(K, 'CloseHandle', wt.BOOL, wt.HANDLE)
open_process = api(K, 'OpenProcess', wt.HANDLE, wt.DWORD, wt.BOOL, wt.DWORD)
image = api(K, 'QueryFullProcessImageNameW', wt.BOOL, wt.HANDLE, wt.DWORD, wt.LPWSTR, ct.POINTER(wt.DWORD))
terminate = api(K, 'TerminateProcess', wt.BOOL, wt.HANDLE, wt.UINT)
owner = api(U, 'GetWindowThreadProcessId', wt.DWORD, wt.HWND, ct.POINTER(wt.DWORD))
foreground = api(U, 'GetForegroundWindow', wt.HWND)
rect = api(U, 'GetClientRect', wt.BOOL, wt.HWND, ct.POINTER(wt.RECT))
origin = api(U, 'ClientToScreen', wt.BOOL, wt.HWND, ct.POINTER(wt.POINT))
at_point = api(U, 'WindowFromPoint', wt.HWND, wt.POINT)
ancestor = api(U, 'GetAncestor', wt.HWND, wt.HWND, wt.UINT)
post = api(U, 'PostMessageW', wt.BOOL, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)
find = api(U, 'FindWindowExW', wt.HWND, wt.HWND, wt.HWND, wt.LPCWSTR, wt.LPCWSTR)
api(U, 'SetThreadDpiAwarenessContext', wt.HANDLE, wt.HANDLE)(-4)


def processes():
    h = snapshot(2, 0)
    assert h != ct.c_void_p(-1).value
    try:
        entry = Entry(size=ct.sizeof(Entry))
        assert first(h, ct.byref(entry))
        result = {}
        while True:
            result[entry.pid] = (entry.parent, entry.exe.lower())
            if not advance(h, ct.byref(entry)):
                assert ct.get_last_error() == 18
                return result
    finally:
        close(h)


def children(pid):
    tree = {pid}
    procs = processes()
    while more := {p for p, (parent, name) in procs.items() if parent in tree and name == 'python.exe'} - tree:
        tree.update(more)
    return sorted(tree - {pid})


def kill_worker(pid, parent, dest):
    h = open_process(0x1001, False, pid)
    assert h
    try:
        buf, n = ct.create_unicode_buffer(32768), wt.DWORD(32768)
        assert image(h, 0, buf, ct.byref(n)) and Path(buf.value).samefile(dest / 'engine/python/python.exe')
        assert processes()[pid] == (parent, 'python.exe')
        assert terminate(h, 1)
    finally:
        close(h)


def pid_of(hwnd):
    pid = wt.DWORD()
    owner(hwnd, ct.byref(pid))
    return pid.value


def window(pid, title='TM1 Next  ·  桌面验证版'):
    h = None
    while h := find(None, h, None, title):
        if pid_of(h) == pid:
            return h


def unobscured(pid):
    h = window(pid)
    if not h:
        return False
    r, p = wt.RECT(), wt.POINT()
    if not rect(h, ct.byref(r)) or not origin(h, ct.byref(p)) or min(r.right, r.bottom) <= 0:
        return False
    return all(ancestor(at_point(wt.POINT(p.x + int(i*r.right), p.y + int(j*r.bottom))), 2) == h
               for i in (.05, .5, .95) for j in (.05, .5, .95))


def wait(fn, timeout=15):
    end = monotonic() + timeout
    while monotonic() < end:
        if v := fn():
            return v
        sleep(.04)
    raise TimeoutError(fn)


def clean_env():
    env = {k: v for k, v in os.environ.items() if k.upper() in {
        'SYSTEMROOT', 'WINDIR', 'SYSTEMDRIVE', 'TEMP', 'TMP', 'USERNAME', 'USERPROFILE', 'LOCALAPPDATA',
        'APPDATA', 'COMSPEC', 'PROGRAMFILES', 'PROGRAMFILES(X86)', 'PROGRAMDATA', 'NUMBER_OF_PROCESSORS'}}
    env['PATH'] = os.environ['SYSTEMROOT'] + r'\System32'
    return env


def install(label):
    dest = OUTPUT / 'sandbox' / f'{label} {sha(SETUP)[:10]}'
    dest.parent.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    assert not dest.exists(), dest
    subprocess.run(f'"{SETUP}" /S /D={dest}', cwd=HERE, env=clean_env(), check=True, timeout=90)
    assert inventory(dest) == inventory(SOURCE)
    return dest


def measure(dest, name, args):
    start = monotonic()
    proc = subprocess.Popen([dest / 'TM1.exe', '--benchmark', *args], cwd=dest, env=clean_env())
    out = dest / f'benchmark-{proc.pid}.json'
    samples = []
    active = 0
    try:
        while proc.poll() is None and not out.exists():
            age = monotonic()-start
            if age > (120 if args else 12):
                raise TimeoutError((name, proc.pid, samples[-4:]))
            samples.append((round(age, 3), unobscured(proc.pid)))
            active += int(pid_of(foreground()) == proc.pid)
            sleep(.1)
        proc.wait(timeout=20)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    data = json.loads(out.read_text(encoding='utf8'))
    data.update(probe=samples, foregroundSamples=active, destination=str(dest), file=out.name, exit=proc.returncode)
    print(name, data.get('error'), data.get('startup', {}).get('sinceMainMs'), data.get('field', {}).get('throughRafMs'),
          data.get('shell', {}).get('rafFps'), [(x['triangles'], x['rafFps']) for x in data.get('latticeRotation', [])],
          'probe', sum(s[1] for s in samples), len(samples), flush=True)
    (REPORTS / f'{name}.json').write_text(json.dumps(data, indent=2), encoding='utf8')
    assert data['passed'] and proc.returncode == 0, data.get('error')
    assert not children(proc.pid) and not any((dest / 'exchange').iterdir())
    if name in ('scene', 'diamond'):
        assert ('Gyroid' if name == 'scene' else 'Diamond') in data['label']
        assert [row['detail'] for row in data['recolor']] == ['低', '中', '高']
        for row in data['recolor']:
            print(name, row['detail'], {k: v for k, v in row.items() if k != 'intervals'}, flush=True)
            assert len(row['intervals']) == 20 and row['recolors'] == 21
            assert sorted(row['intervals'])[18] == row['p95Ms'] < 300
            assert row['described'] == row['opened'] == row['consumed'] == row['rebuilds'] == 0
        if name == 'scene':
            assert len(data['soak']) == 30
            assert all(not any(row['memory'].values()) for row in data['soak'])


def profile_io(dest, jobs):
    rows = []
    for name, path in jobs:
        row = json.loads(subprocess.check_output([dest/'engine/python/python.exe', '-B', '-c',
                                                 (HERE/'profile_io.py').read_text(encoding='utf8'), str(path)],
                                                cwd=dest, env=clean_env(), timeout=30))
        actual = json.loads((REPORTS/f'{name}.json').read_text(encoding='utf8'))
        assert (row['job'], row['result'], row['size']) == (actual['job']['id'], actual['job']['result'],
                                                           actual['field']['bytes'])
        assert not any((dest/'exchange').iterdir())
        rows.append(row)
    (REPORTS/'io.json').write_text(json.dumps(rows, indent=2), encoding='utf8')


def benchmarks(dest, cases):
    for label in ('fresh', 'warm1', 'warm2', 'warm3'):
        measure(dest, label, [])
    for name, path in cases:
        measure(dest, name, ['--job', path])
    measure(dest, 'diamond', ['--diamond'])
    measure(dest, 'scene', ['--scene'])
    profile_io(dest, cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--job', nargs=2, type=Path, metavar=('AIR72', 'AIR156'))
    group.add_argument('--recolor', action='store_true', help='Run both Shanghai scenes without job replay.')
    args = parser.parse_args()
    if args.recolor:
        dest = install('重着色验收')
        measure(dest, 'scene', ['--scene'])
        measure(dest, 'diamond', ['--diamond'])
    else:
        cases = [(name, path.resolve(strict=True)) for name, path in zip(('air72', 'air156'), args.job, strict=True)]
        benchmarks(install('性能验收'), cases)
