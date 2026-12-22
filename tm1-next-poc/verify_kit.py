"""Install to an empty test folder. Run the hidden WebView test without developer paths."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

from test_engine import check_webview

HERE = Path(__file__).resolve().parent
SETUP = HERE / 'TM1-Next-M02-x64.exe'
DEST = HERE / 'sandbox' / ('M02 本机测试 ' + hashlib.sha256(SETUP.read_bytes()).hexdigest()[:10])
if DEST.exists():
    raise FileExistsError(DEST)
DEST.parent.mkdir(exist_ok=True)
env = {k: v for k, v in os.environ.items() if k.upper() in {
    'SYSTEMROOT', 'WINDIR', 'SYSTEMDRIVE', 'TEMP', 'TMP', 'USERNAME', 'USERPROFILE', 'LOCALAPPDATA',
    'APPDATA', 'COMSPEC', 'PROGRAMFILES', 'PROGRAMFILES(X86)', 'PROGRAMDATA', 'NUMBER_OF_PROCESSORS'}}
env['PATH'] = os.environ['SYSTEMROOT'] + r'\System32'
print('Install:', DEST, flush=True)
subprocess.run(f'"{SETUP}" /S /D={DEST}', cwd=HERE, env=env, check=True, timeout=90)
source = HERE / 'stage-m02'
assert not list(source.rglob('CoolProp*')) and not list(source.rglob('native-deps'))
assert not list(source.rglob('pack.py'))
for file in source.rglob('*'):
    if file.is_file():
        assert file.read_bytes() == (DEST / file.relative_to(source)).read_bytes(), file
print('All files match the stage.', flush=True)
start = perf_counter()
check = subprocess.run([str(DEST / 'TM1.exe'), '--self-check'], cwd=DEST, env=env, timeout=300)
report = json.loads((DEST / 'self-check.json').read_text(encoding='utf-8'))
print('Self-test:', report, check.returncode, 'elapsed:', perf_counter()-start, flush=True)
assert report['passed'] and check.returncode == 0
assert len(list((DEST / 'runs').glob('*/run-*/results.h5'))) == 4
check_webview(DEST)
for path in (SETUP, DEST / 'TM1.exe'):
    print(path, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())
