"""Stage an isolated air and water test kit. Never package a development run folder."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

POC = Path(__file__).resolve().parent
ROOT = Path(os.environ['TM1_ROOT'])
KIT = POC / 'stage-m03'
REVISION = 'a73bbe1b0964a390acaac480cf06681add3e12e1'
BASE_NATIVE = '33d72a0e3d626f049890bf254bd94f5118306fae'
ENGINE = KIT / 'engine'
PYTHON = ENGINE / 'python'
PRIMARY = Path(os.environ['PRIMARY'])
NATIVE = Path('native/lib/windows-x64')
REDIST = Path('C:/Program Files/Microsoft Visual Studio/18/Community/VC/Redist/MSVC/14.52.37025/x64')


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def place(src, dest):
    dest.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(src, dest)


def stage():
    if KIT.exists():
        raise FileExistsError('Use a fresh stage directory')
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip() != REVISION:
        raise ValueError('Unexpected Engine revision')
    subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', 'src/tm1', 'main.py', 'examples/cases'],
                   cwd=ROOT, check=True)
    archive = POC / 'tools/python.zip'
    assert sha(archive) == '76f238f606250c87c6beac75dccd35ee99070a13490555936abb6cb64ecce3d0'
    with zipfile.ZipFile(archive) as z:
        z.extractall(PYTHON)
    (PYTHON / 'python313._pth').write_text('python313.zip\n.\n..\\src\n..\n', encoding='ascii')
    site = Path(sys.prefix) / 'Lib/site-packages'
    for name in ('h5py', 'numpy', 'numpy.libs', 'yaml', '_yaml', 'numpy-2.5.4.dist-info',
                 'h5py-3.16.0.dist-info', 'pyyaml-6.0.3.dist-info'):
        shutil.copytree(site / name, PYTHON / name,
                        ignore=shutil.ignore_patterns('tests', '__pycache__', '*.pyc', '*.pyi'))
    for dll in ('msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll'):
        place(REDIST / 'Microsoft.VC145.CRT' / dll, PYTHON / dll)
    tracked = subprocess.check_output(['git', 'ls-files', 'src/tm1'], cwd=ROOT, text=True).splitlines()
    for name in tracked:
        if '/gui/' not in name and name.endswith(('.py', '.csv', '.json')):
            place(ROOT / name, ENGINE / name)
    for name in ('main.py', 'examples/cases/air_2d.json', 'examples/cases/air_3d.json'):
        place(ROOT / name, ENGINE / name)
    (KIT / 'engine-commit.txt').write_text(REVISION + '\n')
    for name in ('postprocess/lattice_mesh.py', 'applications/worker/surface_mesh.py'):
        assert (ENGINE / 'src/tm1' / name).is_file()
    place(ROOT / 'LICENSE', KIT / 'LICENSE.txt')
    records = {}
    for stage_name in ('geometry', 'preparation', 'solver', 'result'):
        name = f'_tm1_{stage_name}.pyd'
        metadata = 'build.json' if stage_name == 'solver' else f'{stage_name}-build.json'
        record = json.loads((PRIMARY / NATIVE / metadata).read_text())
        place(PRIMARY / NATIVE / name, ENGINE / NATIVE / name)
        place(PRIMARY / NATIVE / metadata, ENGINE / NATIVE / metadata)
        digest = sha(ENGINE / NATIVE / name)
        matches = record.get('sha256') == digest
        expected = REVISION if stage_name == 'geometry' else BASE_NATIVE
        if not matches or record['source_commit'] != expected or record['source_changes']:
            raise ValueError(f'Unexpected native image: {name}')
        records[name] = dict(sha256=digest, matched_manifest=matches,
                             verified_source_commit=record['source_commit'] if matches else None)
    abi = subprocess.check_output([PYTHON / 'python.exe', '-B', '-c',
        'import sys; sys.path.insert(0, "native/lib/windows-x64"); import _tm1_geometry as g; '
        'assert callable(g.lattice_surface); print(g.INTERFACE_VERSION)'], cwd=ENGINE, text=True)
    if abi.strip() != '5':
        raise ValueError('Expected geometry ABI 5')
    records['_tm1_geometry.pyd']['abi'] = 5
    place(POC / 'src-tauri/target/release/tm1-next.exe', KIT / 'TM1.exe')
    (KIT / 'native-hashes.json').write_text(json.dumps(records, indent=2))
    (KIT / 'LOCAL-TEST-ONLY.txt').write_text('Local M0.3 workflow test only. Not for redistribution.\n'
        'Do not use the results for engineering decisions.\n'
        'Requires Windows x64 with WebView2. No AI or optimization service is included.\n')
    print(records)


if __name__ == '__main__':
    stage()
