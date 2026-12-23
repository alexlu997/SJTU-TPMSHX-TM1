"""Build a local Windows kit from clean sources and verified native images."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

DESKTOP = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('TM1_ROOT', DESKTOP.parent)).resolve()
TOOLS = Path(os.environ.get('TM1_DESKTOP_TOOLS_DIR', DESKTOP / 'tools')).resolve()
OUTPUT = Path(os.environ.get('TM1_DESKTOP_OUT', DESKTOP / 'tmp/kits')).resolve()
NATIVE = Path('native/lib/windows-x64')
PUBLISHED = Path(os.environ.get('TM1_NATIVE_DIR', ROOT / NATIVE))
PYTHON_SHA256 = '76f238f606250c87c6beac75dccd35ee99070a13490555936abb6cb64ecce3d0'

# Pin the published builds independently of the checkout that supplies the Worker.
BASE_NATIVE = '33d72a0e3d626f049890bf254bd94f5118306fae'
BUILDS = {
    'geometry': ('af2d01acaac4f71769e3fa68effa8c42daabb468', 5),
    'preparation': (BASE_NATIVE, 5),
    'solver': (BASE_NATIVE, 3),
    'result': (BASE_NATIVE, 3),
}


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def place(src, dest):
    dest.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(src, dest)


def find_nsis():
    if 'TM1_MAKENSIS' in os.environ:
        return Path(os.environ['TM1_MAKENSIS']).resolve()
    local = list(TOOLS.glob('nsis/*/makensis.exe'))
    if (TOOLS / 'nsis/makensis.exe').is_file():
        return TOOLS / 'nsis/makensis.exe'
    if len(local) == 1:
        return local[0]
    if not local:
        if exe := shutil.which('makensis.exe'):
            return Path(exe)
        for key in ('ProgramFiles(x86)', 'ProgramFiles'):
            exe = Path(os.environ[key]) / 'NSIS/makensis.exe'
            if exe.is_file():
                return exe
    raise ValueError('Set TM1_MAKENSIS to one NSIS compiler executable')


def find_crt():
    if 'TM1_VC_CRT_DIR' in os.environ:
        return Path(os.environ['TM1_VC_CRT_DIR'])
    dirs = [path for key in ('ProgramFiles', 'ProgramFiles(x86)')
            for path in Path(os.environ[key]).glob(
                'Microsoft Visual Studio/*/*/VC/Redist/MSVC/*/x64/Microsoft.VC*.CRT')
            if re.fullmatch(r'\d+(\.\d+)+', path.parents[1].name)]
    if not dirs:
        raise ValueError('Set TM1_VC_CRT_DIR to the x64 CRT directory')
    return max(dirs, key=lambda path: tuple(map(int, path.parents[1].name.split('.'))))


def stage_python(python):
    archive = TOOLS / 'python.zip'
    if sha(archive) != PYTHON_SHA256:
        raise ValueError('Unexpected embedded Python archive')
    with zipfile.ZipFile(archive) as z:
        z.extractall(python)
    stem = f'python{sys.version_info.major}{sys.version_info.minor}'
    config = python / f'{stem}._pth'
    if not config.is_file():
        raise ValueError('Use the same Python minor version as the embedded runtime')
    config.write_text(f'{stem}.zip\n.\n..\\src\n..\n', encoding='ascii')
    site = Path(sys.prefix) / 'Lib/site-packages'
    packages = ['h5py', 'numpy', 'numpy.libs', 'yaml', '_yaml']
    for name in ('numpy', 'h5py', 'pyyaml'):
        metadata, = site.glob(f'{name}-*.dist-info')
        packages.append(metadata.name)
    for name in packages:
        shutil.copytree(site / name, python / name,
                        ignore=shutil.ignore_patterns('tests', '__pycache__', '*.pyc', '*.pyi'))
    crt = find_crt()
    for dll in ('msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll'):
        place(crt / dll, python / dll)


def stage_native(engine):
    records = {}
    for component, (commit, abi) in BUILDS.items():
        name = f'_tm1_{component}.pyd'
        metadata = 'build.json' if component == 'solver' else f'{component}-build.json'
        dest = engine / NATIVE
        place(PUBLISHED / metadata, dest / metadata)
        place(PUBLISHED / name, dest / name)
        record = json.loads((dest / metadata).read_text(encoding='utf-8'))
        digest = sha(dest / name)
        if (record['component'] != component or record['platform'] != 'windows-x64'
                or record['source_commit'] != commit or record['source_changes'] != []
                or record['sha256'] != digest):
            raise ValueError(f'Unexpected native image: {name}')
        records[name] = dict(sha256=digest, matched_manifest=True, verified_source_commit=commit,
                             source_changes=0, abi=abi)
    probe = '''
import importlib, json, sys
sys.path.insert(0, 'native/lib/windows-x64')
modules = {name: importlib.import_module('_tm1_' + name) for name in sys.argv[1:]}
if not callable(modules['geometry'].lattice_surface):
    raise ValueError('Missing lattice_surface')
print(json.dumps({key: module.INTERFACE_VERSION for key, module in modules.items()}))
'''
    actual = subprocess.check_output([engine / 'python/python.exe', '-B', '-c', probe, *BUILDS],
                                     cwd=engine, text=True)
    if json.loads(actual) != {key: abi for key, (_, abi) in BUILDS.items()}:
        raise ValueError(f'Unexpected native interfaces: {actual}')
    return records


def stage():
    tag = os.environ.get('TM1_DESKTOP_TAG', 'local')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', tag):
        raise ValueError('Invalid kit tag')
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    if revision != os.environ.get('TM1_SOURCE_REVISION'):
        raise ValueError('Set TM1_SOURCE_REVISION to the expected full Worker commit ID')
    subprocess.run(['git', 'diff', '--quiet', revision, '--', 'src/tm1', 'main.py', 'examples/cases', 'LICENSE'],
                   cwd=ROOT, check=True)
    nsis = find_nsis()
    output = OUTPUT / tag
    output.mkdir(parents=True, exist_ok=False)
    kit = output / 'stage'
    engine = kit / 'engine'
    stage_python(engine / 'python')
    tracked = subprocess.check_output(['git', 'ls-files', '-z', 'src/tm1'], cwd=ROOT, encoding='utf-8')
    for name in tracked.split('\0'):
        if '/gui/' not in name and name.endswith(('.py', '.csv', '.json')):
            place(ROOT / name, engine / name)
    for name in ('main.py', 'examples/cases/air_2d.json', 'examples/cases/air_3d.json'):
        place(ROOT / name, engine / name)
    (kit / 'engine-commit.txt').write_text(revision + '\n')
    for name in ('postprocess/lattice_mesh.py', 'applications/worker/surface_mesh.py'):
        if not (engine / 'src/tm1' / name).is_file():
            raise FileNotFoundError(name)
    place(ROOT / 'LICENSE', kit / 'LICENSE.txt')
    records = stage_native(engine)
    place(DESKTOP / 'src-tauri/target/release/tm1-next.exe', kit / 'TM1.exe')
    (kit / 'native-hashes.json').write_text(json.dumps(records, indent=2))
    (kit / 'LOCAL-TEST-ONLY.txt').write_text(
        'Local workflow test only. Do not redistribute.\n'
        'Do not use the results for engineering decisions.\n'
        'Requires Windows x64 with WebView2. This kit has no AI or optimization service.\n')
    print('Worker:', revision, 'Native:', records, flush=True)
    subprocess.run([nsis, '/V3', '/INPUTCHARSET', 'UTF8', f'/DOUTPUT={output}', f'/DTAG={tag}',
                    DESKTOP / 'packaging/kit.nsi'], check=True)


if __name__ == '__main__':
    stage()
