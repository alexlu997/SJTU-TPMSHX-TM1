"""Keep the window alive until the optimization job reaches a terminal state."""
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from shiboken6 import isValid

from tm1.applications.gui.ui.background_tasks import has_active_tasks
from tests.python.gui_worker_support import _wait_for, controlled_job, win as win
from tests.python.optimization_support import condition


@pytest.mark.parametrize('outcome', ['completed', 'failed'])
def test_close_waits_for_optimization_job(win, monkeypatch, tmp_path, outcome):
    monkeypatch.setattr('tm1.applications.gui.ui.optimize_panel.optimization_output_dir', lambda: tmp_path)
    win.combo_dim.setCurrentIndex(0)
    win.optimization.conditions = [condition()]
    job = controlled_job(win, monkeypatch)
    win.optimization.start()
    assert job.route == 'optimization.study' and job.args['config']
    win.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    assert not win.close() and has_active_tasks(win)
    _wait_for(lambda: (job.key, 'cancel') in job.actions)
    QApplication.processEvents()
    assert isValid(win) and not win.optimization.is_idle()
    assert not win.close()
    job.terminal(outcome, message='计算中止' if outcome == 'failed' else '')
    _wait_for(lambda: not isValid(win))
