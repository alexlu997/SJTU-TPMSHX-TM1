"""Install and check the desktop kit in a new local sandbox with a restricted PATH."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

from test_engine import check_webview

HERE = Path(__file__).resolve().parent
TAG = os.environ.get('TM1_DESKTOP_TAG', 'local')
OUTPUT = Path(os.environ.get('TM1_DESKTOP_OUT', HERE.parent / 'tmp/kits')).resolve() / TAG
SETUP = OUTPUT / f'TM1-Next-{TAG}-x64.exe'
SOURCE = OUTPUT / 'stage'
REPORTS = OUTPUT / 'reports'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(root):
    return {p.relative_to(root): sha(p) for p in root.rglob('*') if p.is_file()}


def main():
    dest = OUTPUT / 'sandbox' / ('本机测试 ' + sha(SETUP)[:10])
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k.upper() in {
        'SYSTEMROOT', 'WINDIR', 'SYSTEMDRIVE', 'TEMP', 'TMP', 'USERNAME', 'USERPROFILE', 'LOCALAPPDATA',
        'APPDATA', 'COMSPEC', 'PROGRAMFILES', 'PROGRAMFILES(X86)', 'PROGRAMDATA', 'NUMBER_OF_PROCESSORS'}}
    env['PATH'] = os.environ['SYSTEMROOT'] + r'\System32'
    print('Install:', dest, flush=True)
    subprocess.run(f'"{SETUP}" /S /D={dest}', cwd=HERE, env=env, check=True, timeout=90)
    source = inventory(SOURCE)
    assert source and inventory(dest) == source
    for member in source:
        assert not any(p.lower().startswith(('coolprop', 'pyvista', 'vtk', 'scipy', 'native-deps'))
                       or p in {'pack.py', '__pycache__', 'tables', 'runs', 'webview'} for p in member.parts), member
    print('All installed files match the stage:', len(source), flush=True)
    exe = dest / 'TM1.exe'
    start = perf_counter()
    check = subprocess.run([exe, '--self-check'], cwd=dest, env=env, timeout=300)
    elapsed = perf_counter() - start
    report = json.loads((dest / 'self-check.json').read_text(encoding='utf-8'))
    print('WebView:', report.get('error', 'PASS'), 'exit:', check.returncode, 'elapsed:', elapsed, flush=True)
    assert report['passed'] and check.returncode == 0
    assert len(list((dest / 'runs').glob('*/run-*/results.h5'))) == 5
    assert not any((dest / 'exchange').iterdir())
    audit = subprocess.check_output([dest / 'engine/python/python.exe', '-B', '-c',
                                     (HERE / 'check_embedded.py').read_text(encoding='utf-8')],
                                    cwd=dest, env=env, text=True, timeout=90)
    embedded = json.loads(audit)
    print('Embedded checks:', embedded, flush=True)
    rows, meshes = check_webview(dest)
    print('History: Air 2D and 3D reloaded with new handles, identical fields, metrics, grids and pixels. Draft retained.')
    print('Mesh wire hashes matched:', len(meshes), 'bytes:', sum(meshes))
    print('Local recolor hashes and probes matched: Air, Shanghai and Air Diamond 3D; no mesh requests or rebuilds.')
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / 'embedded.json').write_text(json.dumps(embedded, indent=2) + '\n')
    (REPORTS / 'inventory.json').write_text(json.dumps({k.as_posix(): v for k, v in source.items()},
                                                          sort_keys=True, indent=2) + '\n')
    lines = [f'# TM1 Next {TAG} — local Windows x64 verification', '',
             'Local workflow verification only. Do not redistribute or use these results for design decisions.', '',
             '## Installed artifacts', '']
    for path in (SETUP, exe):
        line = f'`{path}` — {path.stat().st_size:,} bytes — SHA-256 `{sha(path)}`'
        lines.append('- ' + line)
        print(line)
    commit = (dest / 'engine-commit.txt').read_text().strip()
    lines.extend(['', f'Worker `{commit}`. All {len(source)} installed files matched `stage` before launch.',
                  'The child environment used only Windows System32 on PATH, without PYTHONPATH or library overrides.',
                  'See `inventory.json` for SHA-256 of every staged file.', '', '### Published libraries', ''])
    for name, info in json.loads((dest / 'native-hashes.json').read_text()).items():
        lines.append(f"- `{name}`: `{info['verified_source_commit']}`, ABI {info['abi']}, "
                     f"source changes {info['source_changes']}, SHA-256 `{info['sha256']}`")
    lines.extend(['', f"Geometry ABI {embedded['geometry_abi']}. Embedded distributions: " + ', '.join(embedded['packages']) + '.',
                  'No import spec or staged package for ' + ', '.join(embedded['absent']) + '.',
                  'NumPy ships its own libscipy_openblas64 DLL. This BLAS library is not the SciPy Python package.',
                  'No preset property tables. All session table folders and the exchange directory were empty after exit.',
                  '', '## Checks', '',
                  f'Hidden WebView2 self-check: {elapsed:.2f} s. Raw data: `{dest / "self-check.json"}`.',
                  'The installed self-check ran real solves. Separate single-thread direct API calls on the host verified every',
                  'saved field, design array, grid entry, run status, metric and design qualification, and the exact field bytes.', '',
                  '| Case | Fields + design arrays | Metrics | Converged | Design | Field SHA-256 |',
                  '|---|---:|---:|---|---|---|'])
    labels = ['Air 2D', 'Air 3D', 'Shanghai 2D', 'Shanghai 3D', 'Air Diamond 3D']
    for label, row in zip(labels, rows, strict=True):
        lines.append(f"| {label} | {row['fields']} + {row['design_fields']} | {row['metrics']} | "
                     f"{row['converged']} | {row['qualification']} | `{row['digest']}` |")
    transfers = report['transfers']
    lines.extend(['', 'Shanghai convergence does not imply design eligibility. Inspect the applicability diagnostics.', '',
                  '## Session history', '',
                  'After five solves, the WebView edited the Diamond draft and reopened Air 2D and Air 3D.',
                  'Both field exports had fresh handles and identical SHA-256, metrics, qualification and grid data.',
                  'All three 2D plots, the 3D exterior and the Ts and Ta lattice frames matched the first view.',
                  'The draft retained all nine numeric inputs and its topology. No extra solve ran.', '',
                  '## 3D rendering and transport', '',
                  f"All {len(meshes)} consumed mesh blocks ({sum(meshes):,} bytes) matched direct geometry and HDF5-based scalar SHA-256 digests.",
                  f"Of {transfers['opened']} nonempty mesh handles, {transfers['discarded']} late reply was deliberately superseded and discarded; "
                  'none remained outstanding. Each read or discard required a positive release acknowledgement.',
                  'Both 2D presets refused a 3D lattice. Setup tested Gyroid and Diamond plus S/A/B changes. Fixed isometric',
                  'same-frame readPixels verified nonblank surfaces and differences between modes, phases and fields.',
                  'The table shows occupied pixels and framebuffer checksums, not portable golden image hashes.', '',
                  '| Case | Exterior | S/Ts | S/Ta | B/Ta | Y cut | X cut | Z cut |', '|---|---|---|---|---|---|---|---|'])
    for i in (1, 3, 4):
        scene = report[report['cases'][i]['label'] + ' scene']
        shots = [scene[key] for key in ('shell', 'solid', 'recolored', 'b')]
        shots.extend(cut['half'] for cut in scene['clip']['cuts'])
        data = [f"{shot['occupied']} / {shot['hash']:08x}" for shot in shots]
        lines.append('| ' + labels[i] + ' | ' + ' | '.join(data) + ' |')
    lines.extend(['', 'All fifteen ray picks matched the saved HDF5 cell indices and three original float64 temperatures.',
                  'All twelve lattice picks matched the hit triangle, position and barycentric interpolation.',
                  'Each Y cut exposed the nearest retained back face. The X cut removed all hits on the same ray.',
                  'Each axis changed the framebuffer and restored its checksum without new mesh requests or builds.',
                  'Ts to Ta to Ts to Ta used no extra mesh requests or geometry builds. The wire digest stayed fixed.',
                  'The displayed float32 vertex digests matched Python sampling and the next independent Ta mesh export.',
                  'Three.js reported zero live geometries and textures after each 3D view closed. The shared renderer remained available.', '',
                  '## Embedded cache and quota probes', '',
                  f"Air Gyroid S medium, {embedded['geometry_bytes']:,} geometry bytes: cold {embedded['cold_ms']:.3f} ms, "
                  f"hot {embedded['hot_ms']:.3f} ms. One local sample per path, excluding publication, IPC and rendering.",
                  'The hot lookup returned the same object. A separate saved-result Ts to Ta switch added one miss and one hit.',
                  'Verified busy quota, oversize rejection, empty phase without a file, repeat release and cache clearing.',
                  'These checks use the installed Python runtime (`embedded.json`).', '',
                  'These are same-machine integration checks, not independent physical validation, a clean OS test, or a release audit.'])
    (REPORTS / 'verification.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
