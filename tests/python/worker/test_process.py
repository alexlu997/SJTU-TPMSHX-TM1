import os
import subprocess
import sys

from PySide6.QtCore import QIODevice, QProcess

from tm1.applications.protocol.catalog import Catalog
from tm1.applications.protocol.envelope import reply
from tm1.applications.protocol.framing import FrameDecoder, encode
from tests.python.gui_worker_support import _wait_for
from .client import HELLO
from .test_queries import GEOMETRY


def test_last_window_waits_for_worker_exit(tmp_path):
    # The outer limit includes GUI startup. The probe starts its 30 s limit at close.
    subprocess.run([sys.executable, '-m', 'tests.python.worker.probe', 'close-window', str(tmp_path)],
                   check=True, timeout=90)


def test_qprocess_standard_handles_and_exit(tmp_path):
    catalog = Catalog()
    process = QProcess()
    log = tmp_path / 'worker.log'
    process.setStandardErrorFile(str(log), QIODevice.OpenModeFlag.Append)
    process.start(sys.executable, ['-m', 'tests.python.worker.probe', '--job-store', str(tmp_path)])
    decoder = FrameDecoder()

    def call(method, params):
        message = dict(jsonrpc='2.0', method=method, id=method, params=params)
        process.write(encode(message))
        received = []
        def read():
            received.extend(decoder.feed(bytes(process.readAllStandardOutput())))
            return received or process.state() == QProcess.ProcessState.NotRunning
        _wait_for(read, timeout=15)
        assert received, log.read_text(encoding='utf-8')
        identifier, failed, result = reply(received[0])
        assert identifier == method and not failed, result
        catalog.validate(method, 'result', result)
        return result

    call('protocol.hello', HELLO)
    assert call('model.tpms_geometry', GEOMETRY)['D_h_m'] > 0.
    assert call('sys.shutdown', {}) == {}
    _wait_for(lambda: process.state() == QProcess.ProcessState.NotRunning)
    assert process.exitCode() == 0
    decoder.finish()
    text = log.read_text(encoding='utf-8')
    assert all(marker in text for marker in ('fd-1', 'fd-2'))
    if os.name == 'nt':
        assert all(marker in text for marker in ('handle--11', 'handle--12'))


def test_worker_loss_fails_pending_request_then_restarts(tmp_path):
    from tm1.applications.gui.controllers.worker_link import WorkerLink
    from tm1.run_control.module_ports import RunControl
    link = WorkerLink(tmp_path, RunControl())
    results, errors = [], []
    try:
        link.start()
        _wait_for(lambda: link.ready)
        link.call('model.tpms_geometry', GEOMETRY, results.append, errors.append)
        link.process.kill()
        _wait_for(lambda: link.process.state() == QProcess.ProcessState.NotRunning and errors)
        assert not results and errors[0]['code'] == 'worker.disconnected'
        link.call('model.tpms_geometry', GEOMETRY, results.append, errors.append)
        _wait_for(lambda: results)
        assert results[0]['D_h_m'] > 0 and len(errors) == 1
    finally:
        stopped = []
        link.stopped.connect(lambda: stopped.append(True))
        link.shutdown()
        _wait_for(lambda: stopped)
