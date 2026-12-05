"""Keep the window open until the active Quick Design job reports its terminal state."""
import threading

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from shiboken6 import isValid

from tm1.applications.design.cases import DesignCase
from tests.python.gui_worker_support import InProcessJobs, _wait_for, win as win


@pytest.mark.parametrize('outcome', ['result', 'error'])
def test_close_waits_for_the_terminal_state_of_the_job(win, monkeypatch, outcome):
    """A close request cancels the job and keeps the window until the terminal state arrives."""
    import importlib
    from tm1.applications.design.sizing import Design
    from tm1.applications.gui.ui.background_tasks import has_active_tasks

    release, entered = threading.Event(), threading.Event()

    def fail_or_result(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        if outcome == 'error':
            raise RuntimeError('terminal error after the close request')
        return Design(False)

    case = DesignCase(1, 'air', 500., 200000., .1, 'water', 300., 200000., .1, 10000., .05, .06)
    # Import workflow before the patch so select keeps the real size_fixed_cell binding.
    importlib.import_module('tm1.applications.design.workflow')
    monkeypatch.setattr('tm1.applications.design.cases.load_cases', lambda p: [case])
    monkeypatch.setattr('tm1.applications.design.sizing.size_fixed_cell', fail_or_result)
    jobs = InProcessJobs(win.worker_link, monkeypatch)
    page = win.quick_design
    page.le_qd_file.setText('not-read.xlsx')
    page.mode_selector.set_value('fixed')
    page.submit()
    win.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    try:
        assert entered.wait(5)
        assert not win.close()
        assert has_active_tasks(win)
        _wait_for(lambda: jobs.actions == [(jobs.key, 'cancel')])
        QApplication.processEvents()
        assert not page.is_idle() and isValid(win)
        assert not win.close()
    finally:
        release.set()
    _wait_for(lambda: not isValid(win))
