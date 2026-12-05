"""Build a public linked checkout for the separate agent test profile."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope='session')
def public_checkout(tmp_path_factory):
    temporary = tmp_path_factory.mktemp('tm1-agent')
    seed = temporary / 'source'
    checkout = temporary / '公开 TM1'
    seed.mkdir()
    # Copy the current public sources. The temporary repository owns its own worktree registration.
    files = subprocess.check_output(['git', 'ls-files', '-z', '--', 'main.py', 'tm1.py', 'python',
                                     'examples/three_module/air_2d.json'], cwd=ROOT).decode('utf-8')
    for name in files.split('\0'):
        if name and (ROOT / name).is_file():
            destination = seed / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, destination)
    git = ['git', '-C', str(seed), '-c', 'core.autocrlf=false', '-c', 'user.name=TM1 test',
           '-c', 'user.email=test@localhost', '-c', 'commit.gpgsign=false']
    for command in (['init', '-q'], ['add', '.'], ['commit', '-qm', 'Public test source'],
                    ['worktree', 'add', '--quiet', '--detach', str(checkout), 'HEAD']):
        subprocess.run(git + command, check=True, capture_output=True)
    assert (checkout / '.git').is_file()
    host, suffix = ('windows-x64', '.pyd') if os.name == 'nt' else ('macos-arm64', '.abi3.so')
    source = ROOT / 'native/lib' / host
    target = checkout / 'native/lib' / host
    target.mkdir(parents=True)
    for stage in ('geometry', 'preparation', 'solver', 'result'):
        record = 'build.json' if stage == 'solver' else f'{stage}-build.json'
        for name in (f'_tm1_{stage}{suffix}', record):
            shutil.copyfile(source / name, target / name)
    return checkout
