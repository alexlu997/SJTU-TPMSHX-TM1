"""Function-scoped worker test window and its existing lifecycle helpers."""
import time

import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication, QMessageBox
from shiboken6 import isValid

from tm1.data_types.compute_config import ComputeConfig, SolverConfig


def _wait_for(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        QApplication.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        time.sleep(0.001)
    assert predicate(), 'Qt worker/lifecycle did not finish'


def _fill_inlets(window, sides='AB'):
    """Wait for each requested fluid to publish a new readout."""
    labels = [getattr(window, '_v_Re' + side) for side in sides]
    for label in labels:
        label.clear()
    for side in sides:
        getattr(window, 'auto_fill_fluid_' + side.lower())()
    _wait_for(lambda: all(label.text() for label in labels))


@pytest.fixture
def win(tmp_path, monkeypatch):
    from tm1.applications.gui.controllers.session_manager import SessionManager
    from tm1.applications.gui.ui.main_window import Main_Menu

    original_init = SessionManager.__init__
    monkeypatch.setattr(SessionManager, '__init__',
                        lambda self, parent=None: original_init(
                            self, base_dir=tmp_path, parent=parent))
    monkeypatch.setenv('TPMSHX_DISABLE_3D_PANEL', '1')
    window = Main_Menu()
    monkeypatch.setattr(window.single_run, 'validate_inputs', lambda: True)
    _accept_preflight(window, monkeypatch)
    monkeypatch.setattr(window.single_run, '_preflight_3d', lambda config: (True, 8, '2×2×2'))
    monkeypatch.setattr(window.results, 'finalize_plots', lambda: None)
    monkeypatch.setattr('tm1.applications.gui.ui.plot_3d_results.finalize_plots_3d',
                        lambda _window: False)
    window._test_error_dialogs = []
    monkeypatch.setattr(QMessageBox, 'critical',
                        lambda *args: window._test_error_dialogs.append(args))
    link = window.worker_link
    yield window
    if isValid(window):
        window.single_run.compute.cancel()
        _wait_for(window.single_run.is_idle)
        # Some tests intentionally leave invalid drafts (e.g. a short Pareto
        # vector). Exercise saving, but discard those drafts during cleanup;
        # close-confirmation behavior itself is asserted inside the tests.
        with monkeypatch.context() as cleanup:
            cleanup.setattr(QMessageBox, 'warning',
                            lambda *args: QMessageBox.StandardButton.Discard)
            window.close()
    _wait_for(lambda: not link.active)
    if isValid(window):
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _accept_preflight(win, monkeypatch):
    """Isolate the solve lifecycle from the separate preflight process."""
    call = win.worker_link.call

    def dispatch(method, params, receive, error):
        if method == 'case.preflight':
            receive(dict(errors=[], warnings=[], info=[]))
        else:
            call(method, params, receive, error)

    monkeypatch.setattr(win.worker_link, 'call', dispatch)


def _configure(win, monkeypatch, mode):
    cfg = ComputeConfig(solver=SolverConfig(Nz=2 if mode == '3d' else 1))
    win.combo_dim.setCurrentIndex(1 if mode == '3d' else 0)
    monkeypatch.setattr('tm1.applications.gui.ui.window_config.config_from_window',
                        lambda *args, **kwargs: cfg)
    return cfg



def _stub_stages(monkeypatch, mode, prepare):
    """Keep the real workflow and display mapping; replace numerical stages."""
    from tests.python.test_module_result_mapping import _synthetic_results
    from tm1.compute import compute
    native, performance = _synthetic_results(2 if mode == '2d' else 3)
    monkeypatch.setattr('tm1.applications.execution.recovery.compute_run',
                        lambda config, directory, *, control, progress_cb, **kwargs:
                        compute(config, control=control, progress_cb=progress_cb))
    monkeypatch.setattr('tm1.preprocess.api.prepare_case', prepare)
    monkeypatch.setattr('tm1.solvers.api.run_case', lambda *a: native)
    monkeypatch.setattr('tm1.postprocess.api.evaluate', lambda *a: performance)


def _stub_compute_result(monkeypatch, execute):
    """Return a display fixture through the current saved-run boundary."""
    def run(config, directory, *, control, progress_cb, **kwargs):
        return None, execute(config, control=control, progress_cb=progress_cb), None
    monkeypatch.setattr('tm1.applications.execution.recovery.compute_run', run)
    monkeypatch.setattr('tm1.applications.result_adapter.to_compute_result',
                        lambda display, performance: display)
