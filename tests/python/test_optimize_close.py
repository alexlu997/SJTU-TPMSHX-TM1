"""Keep the active page and its thread alive until the last callback returns."""
import threading

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from shiboken6 import isValid

from tm1.data_types.compute_config import ComputeConfig
from tests.python.gui_worker_support import _wait_for, win as win

@pytest.mark.parametrize('outcome', ['result', 'error'])
def test_close_keeps_thread_until_run_returns(win, monkeypatch, tmp_path, outcome):
    """A published result/error does not permit destruction of a running QThread."""
    from tm1.applications.gui.ui import optimize_panel
    from tm1.applications.gui.ui.optimize_job import OptimizationJob
    from tm1.applications.gui.ui.background_tasks import has_active_tasks

    release, terminal_sent = threading.Event(), threading.Event()
    backend_called = threading.Event()
    Worker = OptimizationJob
    original_run = Worker.run

    def held_run(worker):
        original_run(worker)
        terminal_sent.set()
        assert release.wait(10)

    monkeypatch.setattr(Worker, 'run', held_run)
    def fail_or_result(*args, **kwargs):
        assert isinstance(args[0][0][1], ComputeConfig)
        backend_called.set()
        if outcome == 'error':
            raise RuntimeError('terminal error before thread exit')
        return dict(status='completed', reason=None, method=kwargs['method'],
                    history=[], pareto_indices=[], n_evaluated=0, n_usable=0)

    monkeypatch.setattr('tm1.applications.optimization.multi_condition_optimizer.run_multi_condition_optimization', fail_or_result)
    monkeypatch.setattr(optimize_panel, 'optimization_output_dir', lambda: tmp_path)
    owner, attr = win.optimization, '_job'
    win.combo_dim.setCurrentIndex(0)
    owner.conditions = [dict(condition_id='close-test', T_in_A_K=400., P_in_A_Pa=130000., mass_flow_A_kg_s=.003,
                             T_in_B_K=295., P_in_B_Pa=120000., mass_flow_B_kg_s=.015)]
    owner.start()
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
