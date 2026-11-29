"""Keep the active page and its thread alive until the last callback returns."""
import threading
from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from shiboken6 import isValid

from tests.python.gui_worker_support import _wait_for, win as win

@pytest.mark.parametrize('outcome', ['result', 'error'])
def test_close_keeps_thread_until_run_returns(win, monkeypatch, tmp_path, outcome):
    """A published result/error does not permit destruction of a running QThread."""
    from tm1.applications.gui.ui.quick_design_job import QuickDesignJob
    from tm1.applications.design.sizing import Design
    from tm1.applications.gui.ui.background_tasks import has_active_tasks

    release, terminal_sent = threading.Event(), threading.Event()
    backend_called = threading.Event()
    Worker = QuickDesignJob
    original_run = Worker.run

    def held_run(worker):
        original_run(worker)
        terminal_sent.set()
        assert release.wait(10)

    monkeypatch.setattr(Worker, 'run', held_run)
    def fail_or_result(*args, **kwargs):
        backend_called.set()
        if outcome == 'error':
            raise RuntimeError('terminal error before thread exit')
        return Design(False)

    monkeypatch.setattr('tm1.applications.design.cases.load_cases', lambda p: [SimpleNamespace(case='A', dPlim_h=.05, dPlim_c=.06)])
    monkeypatch.setattr('tm1.applications.design.sizing.size_fixed_cell', fail_or_result)
    owner, attr = win.quick_design, '_worker'
    owner.le_qd_file.setText('not-read.xlsx')
    owner.mode_selector.set_value('fixed')
    owner.submit()
    worker = getattr(owner, attr)
    win.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    try:
        assert terminal_sent.wait(5)
        assert backend_called.is_set()
        assert not win.close()
        assert has_active_tasks(win)
        _wait_for(lambda: worker.isInterruptionRequested())
        QApplication.processEvents()
        assert getattr(owner, attr) is worker and worker.isRunning()
        assert isValid(win) and isValid(worker)
        assert not win.close()
    finally:
        release.set()
    _wait_for(lambda: not isValid(win))
