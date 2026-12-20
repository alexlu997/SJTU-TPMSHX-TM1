"""Function-scoped workbench window and shared recorded-field sample."""
import os
import numpy as np
import pytest

from tm1.data_types.compute_result import ComputeResult
from tm1.run_control.module_ports import RunControl

pytest.importorskip('PySide6')
from PySide6.QtCore import QCoreApplication, QEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402


@pytest.fixture
def win(tmp_path, monkeypatch):
    from tm1.applications.gui.controllers import user_storage
    from tm1.applications.gui.controllers.session_manager import SessionManager
    from tm1.applications.gui.ui.main_window import Main_Menu

    original_init = SessionManager.__init__

    def local_session(self, base_dir=None, parent=None):
        original_init(self, base_dir=base_dir or tmp_path, parent=parent)

    monkeypatch.setattr(SessionManager, '__init__', local_session)
    monkeypatch.setattr(user_storage, '_appearance_dir', lambda: tmp_path)
    solver = os.environ.get('TPMSHX_NATIVE_SOLVER_EXTENSION')
    window = Main_Menu(control=RunControl(native_library=solver) if solver else RunControl())
    window.showNormal()
    window.resize(1300, 760)
    QApplication.processEvents()
    yield window
    assert window.close(), 'workbench window refused to close'
    from tests.python.gui_worker_support import _wait_for
    _wait_for(lambda: not window.worker_link.active)
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _result(mode):
    shape = (4, 3, 3) if mode == '3d' else (4, 3)
    raw = np.arange(np.prod(shape), dtype=float).reshape(shape)
    fields = dict(Ta=raw + 350., Tb=raw + 300., Ts=raw + 320.,
                  P_fA=raw + 120000., P_fB=raw + 110000.,
                  ucA=raw + 1., vcA=raw + 2., ucB=raw + 3., vcB=raw + 4.,
                  N_x=4, N_y=3, L=.04, H=.03, dir_A=0, dir_B=3,
                  dx_arr=np.full(4, .01), dy_arr=np.full(3, .01))
    if mode == '3d':
        fields.update(wcA=raw + 5., wcB=raw + 6.,
                      vmag_A=np.sqrt(fields['ucA']**2 + fields['vcA']**2 + (raw + 5.)**2),
                      vmag_B=np.sqrt(fields['ucB']**2 + fields['vcB']**2 + (raw + 6.)**2),
                      dx=fields['dx_arr'], dy=fields['dy_arr'],
                      dz=np.array([.001, .002, .007]),
                      Lx=.04, Ly=.03, Lz=.01,
                      L_mm=np.full(shape, 7.), t_mm=np.full(shape, .5))
    else:
        fields.update(vmag_A=np.hypot(fields['ucA'], fields['vcA']),
                      vmag_B=np.hypot(fields['ucB'], fields['vcB']))
    return ComputeResult(Q_W=20., dP_A_Pa=10., dP_B_Pa=8.,
                         diagnostics={'mode': mode}, fields=fields,
                         metadata={'tpms': 'Gyroid', 'delta_levelset': 0.0,
                                   'source_result_id': 'workbench-sample'})
