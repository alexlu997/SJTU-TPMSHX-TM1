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
    labels = [getattr(window, '_v_Re' + side) for side in sides]
    for label in labels:
        label.clear()
    for side in sides:
        getattr(window, 'auto_fill_fluid_' + side.lower())()
    _wait_for(lambda: all(label.text() for label in labels))

@contextmanager
def configured_window(tmp_path, monkeypatch, control):
    from tm1.applications.gui.controllers.session_manager import SessionManager
    from tm1.applications.gui.ui.shell.main_window import Main_Menu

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
        monkeypatch.setattr('tm1.applications.gui.ui.plotting.plot_3d_results.finalize_plots_3d',
                            lambda _window: False)
        window._test_error_dialogs = []
        monkeypatch.setattr(QMessageBox, 'critical',
                            lambda *args: window._test_error_dialogs.append(args))
        yield window

def _accept_preflight(win, monkeypatch):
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
    monkeypatch.setattr('tm1.applications.gui.ui.shell.window_config.config_from_window',
                        lambda *args, **kwargs: cfg)
    return cfg

def _synthetic_results(dimension=3, *, delta_levelset=0.0):
    import numpy as np
    from tm1.data_types.field_result import FieldResult
    from tm1.data_types.metric_spec import MetricSpec
    from tm1.data_types.performance_result import MetricValue, PerformanceResult

    cell = np.arange(24.).reshape(2, 3, 4) if dimension == 3 else np.arange(6.).reshape(2, 3)
    L_m, t_m = .004 + cell * .0001, .0003 + cell * .00001
    grid = dict(dimension=3, axis_order=('x', 'y', 'z'), length_unit='m',
                dx=np.array([.05, .15]), dy=np.array([.01, .03, .06]),
                dz=np.array([.005, .01, .015, .02]))
    native_fields = {name: cell + offset for offset, name in enumerate(
        ('Ta', 'Tb', 'Ts', 'ucA', 'vcA', 'wcA',
         'ucB', 'vcB', 'wcB', 'vmag_A', 'vmag_B', 'h_vA', 'h_vB'))}
    for side, pressure in (('A', 101325.), ('B', 202650.)):
        native_fields['P_f' + side + '_display'] = pressure + cell
        native_fields['P_gauge_' + side] = cell
        native_fields['P_report_' + side] = pressure + cell + 500.
    parameters = dict(L=.2, H=.1, Lz=.05, extrap_reasons=[],
                      tpms_type='Gyroid', dir_A=1, dir_B=4, zone_config=None,
                      static_properties=dict(geometry=dict(epsilon=.8, D_h=.003, A_0=.01)),
                      fluid_A_cfg=dict(dir=1, in_ctr=.05, in_w=.1, out_ctr=.05, out_w=.1),
                      fluid_B_cfg=dict(dir=4, in_ctr=.16, in_w=.04, out_ctr=.03, out_w=.02,
                                       in_z_ctr=.025, in_z_w=.01, out_z_ctr=.07, out_z_w=.02),
                      prepared=dict(geometry=dict(epsilon=.8, D_h=.003, A_0=.01)))
    if dimension == 2:
        grid.update(dimension=2, axis_order=('x', 'y'))
        del grid['dz']
        parameters['run_settings'] = dict(geometry=dict(tpms='Gyroid', delta_levelset=delta_levelset))
    else:
        parameters['delta_levelset'] = delta_levelset
    native = FieldResult('synthetic-result', 'synthetic-case', 'test', grid=grid,
        fields=native_fields, run_status=dict(execution='completed', converged=True),
        metadata=dict(parameters=parameters,
                      design_fields=dict(L_field_m=L_m, t_field_m=t_m),
                      diagnostics=dict(dir_A=1, dir_B=4, mass_imbalance_rel_A=0., mass_imbalance_rel_B=0.,
                                       Q_A=100., Q_B=-100., energy_imbalance_rel=0.,
                                       Q_richardson_warn=False, residuals_A={}, residuals_B={}),
                      application=dict(coeffs={}, props={}, zones=None), design_mode='uniform',
                      model_metadata={}, df_metadata={}, quantity_basis='total', notices=[]))
    performance = PerformanceResult('synthetic-metrics', native.result_id, {
        name: MetricValue(value, MetricSpec(name, 'W/m' if dimension == 2 and unit == 'W' else unit,
            'pressure_face_v1' if name.startswith('dP') else 'native_boundary_v1'))
        for name, value, unit in (('Q', 100., 'W'), ('Q_A', 100., 'W'), ('Q_B', -100., 'W'),
                                 ('dP_A', 10., 'Pa'), ('dP_B', 20., 'Pa'),
                                 ('T_out_A', 330., 'K'), ('T_out_B', 310., 'K'))})
    return native, performance


def _stub_stages(monkeypatch, mode, prepare):
    native, performance = _synthetic_results(2 if mode == '2d' else 3)
    monkeypatch.setattr('tm1.preprocess.api.prepare_case', prepare)
    monkeypatch.setattr('tm1.solvers.api.run_case', lambda *a: native)
    monkeypatch.setattr('tm1.postprocess.api.evaluate', lambda *a: performance)

class ControlledJob:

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
