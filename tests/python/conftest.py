import os
from pathlib import Path
import sys

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
_SRC_ROOT = str(Path(__file__).resolve().parents[2] / 'src')
for _entry in (_SRC_ROOT, _REPO_ROOT):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)
_INHERITED_PYTHONPATH = os.environ.get('PYTHONPATH')
os.environ['PYTHONPATH'] = os.pathsep.join(
    part for part in (_SRC_ROOT, _REPO_ROOT, _INHERITED_PYTHONPATH) if part)

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import tm1  # noqa: F401 — verify the current checkout is importable

_app = None
try:
    import gc as _gc
    _gc.disable()
    from PySide6.QtWidgets import QApplication as _QApp
    _app = _QApp.instance() or _QApp(['pytest', '-platform', 'offscreen'])
except Exception:
    _gc.enable()
if _app is not None:
    from tm1.applications.gui.controllers import main_thread_gc as _main_thread_gc
    _main_thread_gc.install(_app)

@pytest.fixture(scope='session', autouse=True)
def _isolate_qt_user_storage(tmp_path_factory):
    try:
        from PySide6.QtCore import QStandardPaths
    except Exception:
        yield
        return
    base = tmp_path_factory.mktemp('tm1-user-storage')

    def _writable_location(location):
        name = getattr(location, 'name', str(location))
        target = base / name
        target.mkdir(parents=True, exist_ok=True)
        return str(target)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(QStandardPaths, 'writableLocation', _writable_location)
        yield

_FAST_TIER_MANIFEST = Path(__file__).with_name('_fast_tier_manifest.txt')

def _heavy_norm(nodeid: str) -> str:
    file_part, sep, rest = nodeid.replace('\\', '/').partition('::')
    return file_part.rsplit('/', 1)[-1] + sep + rest

def pytest_collection_modifyitems(config, items):
    try:
        raw = _FAST_TIER_MANIFEST.read_text(encoding='utf-8').splitlines()
    except OSError:
        return
    heavy = {_heavy_norm(ln.strip()) for ln in raw
             if ln.strip() and not ln.lstrip().startswith('#')}
    if not heavy:
        return
    import pytest as _pytest
    for item in items:
        if _heavy_norm(item.nodeid) in heavy:
            item.add_marker(_pytest.mark.heavy)
