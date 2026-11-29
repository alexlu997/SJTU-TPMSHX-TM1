"""Function-scoped worker test window and its existing lifecycle helpers."""
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from pathlib import Path
from threading import Event, Thread
import time

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QObject, Qt, Signal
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


@contextmanager
def configured_window(tmp_path, monkeypatch, control):
    """Create a window with its session, host settings and complete worker shutdown."""
    from tm1.applications.gui.controllers.session_manager import SessionManager
    from tm1.applications.gui.ui.main_window import Main_Menu

    original_init = SessionManager.__init__
    monkeypatch.setattr(SessionManager, '__init__',
                        lambda self, parent=None: original_init(
                            self, base_dir=tmp_path, parent=parent))
    monkeypatch.setenv('TPMSHX_DISABLE_3D_PANEL', '1')
    window = Main_Menu(control=control)
    link = window.worker_link
    try:
        yield window
    finally:
        if isValid(window):
            window.single_run.cancel()
            _wait_for(window.single_run.is_idle)
            # A test can leave an invalid draft. Discard it when closing the fixture.
            with monkeypatch.context() as cleanup:
                cleanup.setattr(QMessageBox, 'warning',
                                lambda *args: QMessageBox.StandardButton.Discard)
                window.close()
        _wait_for(lambda: not link.active)
        if isValid(window):
            window.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture
def win(tmp_path, monkeypatch):
    from tm1.run_control.module_ports import RunControl

    with configured_window(tmp_path, monkeypatch, RunControl()) as window:
        monkeypatch.setattr(window.single_run, 'validate_inputs', lambda: True)
        _accept_preflight(window, monkeypatch)
        monkeypatch.setattr(window.single_run, '_preflight_3d', lambda config: (True, 8, '2×2×2'))
        monkeypatch.setattr(window.results, 'finalize_plots', lambda: None)
        monkeypatch.setattr('tm1.applications.gui.ui.plot_3d_results.finalize_plots_3d',
                            lambda _window: False)
        window._test_error_dialogs = []
        monkeypatch.setattr(QMessageBox, 'critical',
                            lambda *args: window._test_error_dialogs.append(args))
        yield window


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
    native, performance = _synthetic_results(2 if mode == '2d' else 3)
    monkeypatch.setattr('tm1.preprocess.api.prepare_case', prepare)
    monkeypatch.setattr('tm1.solvers.api.run_case', lambda *a: native)
    monkeypatch.setattr('tm1.postprocess.api.evaluate', lambda *a: performance)


class ControlledJob:
    """Deliver a chosen public job event to the real page and saved-result reader."""

    def __init__(self, win, monkeypatch):
        self.link = win.worker_link
        self.results = {}
        self.actions = []
        self.submits = []
        monkeypatch.setattr(self.link, 'submit_job', self.submit)
        monkeypatch.setattr(self.link, 'job_action', lambda key, action: self.actions.append((key, action)))
        monkeypatch.setattr('tm1.applications.gui.controllers.result_field_loader.build_saved_compute_result',
                            self.read_result)
        monkeypatch.setattr('tm1.applications.gui.controllers.result_field_loader.load_all_saved_display_fields',
                            self.read_fields)
        monkeypatch.setattr('tm1.applications.gui.controllers.result_cache.load_all_saved_display_fields',
                            self.read_fields)

    def submit(self, key, route, args, cpu_limit):
        self.key = key
        self.route = route
        self.args = deepcopy(args)
        self.cpu_limit = cpu_limit
        self.directory = Path(args['output_dir'])
        self.submits.append(key)
        self.link.job_snapshot.emit(key, dict(job_id=key, state='submitted', latest={}))

    def event(self, kind, **data):
        self.link.job_event.emit(self.key, dict(job_id=self.key, type=kind, data=data))

    def terminal(self, state, *, outputs=None, message=''):
        self.event('state', state=state, outputs=outputs or {}, summary={},
                   error=dict(code='internal.error', message=message, details={}) if message else None)

    def complete(self, result):
        path = self.directory / 'results.h5'
        mode = result.diagnostics.get('mode', '2d')
        self.results[path] = mode, result, self.key
        self.terminal('completed', outputs=dict(result=str(path), metrics=str(path.with_name('metrics.json'))))

    def read_result(self, path, *, metrics_file):
        mode, display, identity = self.results[Path(path)]
        assert Path(metrics_file) == Path(path).with_name('metrics.json')
        return mode, display, identity, tuple(display.fields)

    def read_fields(self, path, *, mode, expected_result_id):
        actual_mode, display, identity = self.results[Path(path)]
        assert (mode, expected_result_id) == (actual_mode, identity)
        return display.fields


def controlled_job(win, monkeypatch):
    if not hasattr(win, '_test_jobs'):
        monkeypatch.setattr(win, '_test_jobs', ControlledJob(win, monkeypatch), raising=False)
    return win._test_jobs


class InProcessJobs(QObject):
    """Run each submitted route with its real handler in a thread of the test process.

    The test patches the route stages in this process. The checks at the worker boundary stay real:
    the strict JSON encoding of the submit, the job.submit and route schemas, the worker output form,
    the action list of the route, the handler exception capture, the output check and the job.event
    schema. Without a link this object is the link. A failed check of the outcome goes to
    `contract_errors` and to job_error.
    """
    job_snapshot = Signal(str, object)
    job_event = Signal(str, object)
    job_error = Signal(str, object)
    action_error = Signal(str, object)
    _finished = Signal(str, object)

    def __init__(self, link=None, monkeypatch=None):
        super().__init__()
        self.link = self if link is None else link
        self.submits = []
        self.actions = []
        self.stops = {}
        self.routes = {}
        self.threads = []
        self.contract_errors = []
        self._finished.connect(self._deliver, Qt.ConnectionType.QueuedConnection)
        if link is not None:
            monkeypatch.setattr(link, 'submit_job', self.submit_job)
            monkeypatch.setattr(link, 'job_action', self.job_action)

    def submit_job(self, key, route, args, cpu_limit):
        import json
        from tm1.applications.protocol.catalog import Catalog
        from tm1.applications.worker.control import check_worker_args
        from tm1.applications.worker.job_child import RouteContext
        from tm1.run_control.module_ports import RunControl

        catalog = Catalog()
        # WorkerLink.submit_job encodes the submit before it keeps the job: a NaN raises ValueError here.
        params = dict(route=route, idempotency_key=key, cpu_limit=cpu_limit, args=args)
        params = json.loads(json.dumps(params, ensure_ascii=False, allow_nan=False))
        catalog.validate('job.submit', 'params', params)
        catalog.validate(route, 'args', params['args'])
        check_worker_args(route, params['args'])
        args = params['args']
        self.key = key
        self.submits.append((key, route, deepcopy(args), cpu_limit))
        self.routes[key] = (route, args)
        stop = self.stops[key] = Event()
        control = RunControl(cpu_threads=cpu_limit, cancel_check=stop.is_set)

        def run():
            from tm1.applications.worker.job_store import bounded_event_data, failed, utc_now
            try:
                with ExitStack() as stack:
                    outcome = catalog.handler(route)(args, RouteContext(control, None, None, stack))
            except Exception as error:
                outcome = failed('failed', 'internal.error', str(error), type=type(error).__name__)
            try:
                outcome = json.loads(json.dumps(outcome, ensure_ascii=False, allow_nan=False))
                missing = next((role for role, value in outcome['outputs'].items() if not Path(value).exists()), None)
                if missing is not None:
                    outcome = failed('failed', 'worker.output_missing', 'A published output is missing', role=missing)
                catalog.validate(route, 'outputs', outcome['outputs'])
                event = dict(job_id=key, time_utc=utc_now(), seq=2, type='state',
                             data=bounded_event_data(dict(outcome, exit_code=0, ended_utc=utc_now())))
                catalog.validate('job.event', 'params', event)
            except Exception as error:
                self.contract_errors.append(error)
                event = None
            self._finished.emit(key, event)

        thread = Thread(target=run, name='in-process-route', daemon=True)
        self.threads.append(thread)
        thread.start()
        self.link.job_snapshot.emit(key, dict(job_id=key, state='submitted', latest={}))

    def job_action(self, key, action):
        from tm1.applications.worker.job_store import supported_actions
        self.actions.append((key, action))
        if action not in supported_actions(*self.routes[key]):
            self.link.action_error.emit(key, dict(code='job.action_unsupported',
                                                  message='The route does not support this action',
                                                  details=dict(action=action)))
            return
        self.stops[key].set()

    def _deliver(self, key, event):
        if event is None:
            error = self.contract_errors[-1]
            self.link.job_error.emit(key, dict(code='test.contract', message=str(error), details={}))
            return
        self.link.job_event.emit(key, event)
