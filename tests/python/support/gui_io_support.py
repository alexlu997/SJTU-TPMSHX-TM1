import pytest

@pytest.fixture(scope="module")
def win(tmp_path_factory, request):
    from PySide6.QtWidgets import QApplication
    _app = QApplication.instance() or QApplication(
        ['pytest', '-platform', 'offscreen'])
    from _pytest.monkeypatch import MonkeyPatch
    import tm1.applications.gui.controllers.session_manager as sm_mod
    mp = MonkeyPatch()
    request.addfinalizer(mp.undo)
    session_dir = tmp_path_factory.mktemp('session')
    orig_init = sm_mod.SessionManager.__init__

    def _init(self, base_dir=None, parent=None):
        orig_init(self, base_dir=base_dir if base_dir is not None else session_dir,
                  parent=parent)

    mp.setattr(sm_mod.SessionManager, '__init__', _init)
    import tm1.applications.gui.ui.shell.main_window as main_window
    w = main_window.Main_Menu()
    link = w.worker_link
    yield w
    from PySide6.QtWidgets import QMessageBox
    mp.setattr(QMessageBox, 'warning', lambda *args: QMessageBox.StandardButton.Discard)
    w.close()
    w.deleteLater()
    from PySide6.QtCore import QCoreApplication, QEvent
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    from tests.python.support.gui_worker_support import _wait_for
    _wait_for(lambda: not link.active)
