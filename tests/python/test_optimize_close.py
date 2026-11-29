"""Keep the window alive until the optimization job reaches a terminal state."""
from pathlib import Path
from unittest.mock import Mock

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog
from shiboken6 import isValid

from tm1.applications.gui.ui.background_tasks import has_active_tasks
from tm1.file_io.text_file import read_json, write_json
from tests.python.gui_worker_support import _wait_for, controlled_job, win as win
from tests.python.optimization_support import condition, report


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


def test_close_waits_for_ntop_export_without_cancelling_it(win, monkeypatch, tmp_path):
    win.combo_dim.setCurrentIndex(0)
    page = win.optimization
    study = dict(format='optimization_v1', stage='finished', baseline=dict(status='completed'), **report(win))
    directory = tmp_path / 'study'
    directory.mkdir()
    write_json(directory / 'optimization.json', study)
    page.last_output_dir = directory
    page.show_pareto(study)
    page.select_design(0)
    monkeypatch.setattr(QDialog, 'exec', lambda _dialog: QDialog.DialogCode.Accepted)
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *args: str(tmp_path))
    action = Mock(wraps=win.worker_link.job_action)
    monkeypatch.setattr(win.worker_link, 'job_action', action)
    store, cpu_limit = win.worker_link.store, win.run_control.cpu_threads
    win.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    page.export_geometry()
    assert not page.is_idle() and not win.spin_cpu_cores.isEnabled()
    assert not win.close() and isValid(win)
    _wait_for(lambda: not isValid(win), timeout=60)
    action.assert_not_called()
    saved, = store.glob('*/job.json')
    job = read_json(saved)
    assert job['route'] == 'optimization.export_ntop' and job['cpu_limit'] == cpu_limit
    assert job['args'] == dict(design_index=0, study_dir=str(directory), out_parent=str(tmp_path), counts=[100, 50])
    terminal = read_json(saved.with_name('terminal.json'))
    assert terminal['state'] == 'completed', terminal['error']
    assert Path(terminal['outputs']['csv_geometry']).is_file()
