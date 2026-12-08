"""Pytest fixtures and child-process source-root bootstrap.

The shared worktree venv intentionally has no editable project install. Some
tests start fresh Python processes from the package directory or a temporary
script directory, where the repository root is not on ``sys.path``. Export the
current checkout root through ``PYTHONPATH`` so those children import
``tm1`` from the same worktree as pytest.

2026-05-09 Phase Qt-headless fix: also forces ``QT_QPA_PLATFORM=offscreen``
*before* any test module imports PySide6. Without this, full-suite runs
on Windows would crash with exit code 9 once the first test instantiated
QApplication on the default 'windows' platform plugin (no display avail).
The individual Qt test files set this same env var via
``os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')``, but `setdefault`
is a no-op when Qt has already been initialised by a prior import in the
same process. Setting it here at conftest load time guarantees it lands
before any PySide6 module is imported.
"""
import os
from pathlib import Path

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
_INHERITED_PYTHONPATH = os.environ.get('PYTHONPATH')
os.environ['PYTHONPATH'] = os.pathsep.join(
    part for part in (_REPO_ROOT, _INHERITED_PYTHONPATH) if part)

# Must run BEFORE any PySide6 import — pytest loads conftest.py at session
# start, before collecting tests, so this env var is in place for every
# subsequent test_*.py import.
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import tm1  # noqa: F401 — verify the current checkout is importable


# 2026-05-09 — Eagerly instantiate a process-wide QApplication so that:
#   1. The first Qt-touching test doesn't pay the platform-plugin
#      bootstrap cost mid-test (improves CI determinism).
#   2. A prior test that calls QCoreApplication([]) cannot leave an incompatible application
#      instance that blocks the next test from creating a real QApplication.
#   3. The 'offscreen' platform is locked in BEFORE any test_*.py decides
#      whether to call QApplication([]) — guarantees no GUI window pops.
# Skipped silently when PySide6 is unavailable (rare; sentinel CI envs).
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
    """Redirect Qt user storage locations into pytest tmp_path for in-process runs."""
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


# The manifest lists tests with a measured call duration of at least 30 seconds.
# Apply the heavy marker before pytest selects tests with -m.
_FAST_TIER_MANIFEST = Path(__file__).with_name('_fast_tier_manifest.txt')


def _heavy_norm(nodeid: str) -> str:
    """Invocation-dir-independent node-id key: file BASENAME + test part.

    If you change the pytest root directory, the path prefix of a node ID can change.
    Test file basenames are unique across the
    ``tests/python`` directory and its subdirectories. This keeps the key stable.
    """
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
