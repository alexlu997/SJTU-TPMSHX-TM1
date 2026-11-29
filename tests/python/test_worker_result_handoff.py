"""Real Qt pool/window regressions; only expensive numerical work is stubbed."""
from __future__ import annotations

from types import SimpleNamespace
import threading
import time

import numpy as np
import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox
from shiboken6 import isValid

from tm1.applications.gui.controllers.compute_orchestrator import ComputeOrchestrator
from tm1.run_control.cancellation import CancelledError
from tm1.applications.result_adapter import compute_result
from tm1.data_types.compute_config import ComputeConfig
from tm1.data_types.compute_result import ComputeResult
from tests.python.gui_worker_support import _stub_compute_result
from tests.python.gui_worker_support import _configure, _fill_inlets, _wait_for, win as win


def test_2d_tout_displays_result_scalars_across_units_and_direction_drafts(win):
    win._temp_unit = 'K'
    result = ComputeResult(Q_W=123., T_out_A_K=341.25, T_out_B_K=312.75,
        fields={'Ta': np.arange(6.).reshape(2, 3) + 400.,
                'Tb': np.arange(6.).reshape(2, 3) + 300.},
        diagnostics={'mode': '2d'})
    win.results.publish(result)
    assert (win.cache.get_result().T_out_A_K, win.cache.get_result().T_out_B_K) == (341.25, 312.75)
    for direction in range(4):
        win.combo_dirA.setCurrentIndex(direction)
        win.combo_dirB.setCurrentIndex(3-direction)
        win._update_tout(-1)
        items = win.readout_strip.items()
        assert float(items[3].value) == 341.25
        assert float(items[4].value) == 312.75
    win._toggle_temp_unit()
    items = win.readout_strip.items()
    assert items[3].unit == '°C' and items[4].unit == '°C'
    assert f'{items[3].value} / {items[4].value}' == '68.10 / 39.60'
    win._update_tout(0)
    items = win.readout_strip.items()
    assert float(items[3].value) == pytest.approx(68.10)
    assert float(items[4].value) == pytest.approx(39.60)
    win._toggle_temp_unit()
    items = win.readout_strip.items()
    assert items[3].unit == 'K' and items[4].unit == 'K'
    assert f'{items[3].value} / {items[4].value}' == '341.25 / 312.75'
    assert float(items[3].value) == 341.25
    assert float(items[4].value) == 312.75
    assert win.cache.get_result('2d').Q_W == result.Q_W == 123.


@pytest.mark.parametrize('mode', ['2d', '3d'])
@pytest.mark.parametrize('df_extrap', [False, True])
def test_real_source_warnings_do_not_set_df_ui_flag(win, monkeypatch, mode, df_extrap):
    from tm1.development.validation.surrogate_domain import check_surrogate_domain_at_point
    from tm1.physical_models.nu_correlations import nu_water_topo
    from tm1.physical_models.tpms_props import air_cp
    from tests.python.gui_worker_support import _stub_stages

    # Exercise the existing geometry reason carrier, not an out-of-domain solve.
    df_reasons = check_surrogate_domain_at_point(
        'Gyroid', 9 if df_extrap else 7, 0.4, 16, 5, 350, allow_extrap=True)
    def build(config, *, case_id):
        nu_water_topo('Gyroid', 1, 3)
        air_cp(1100)
        return object()

    _stub_stages(monkeypatch, mode, build)
    result = compute_result(ComputeConfig())
    result.extrap_reasons = list(df_reasons)
    assert any('[water Nu extrap]' in text for text in result.warnings)
    assert any('air_cp:' in text for text in result.warnings)
    assert result.extrap_reasons == df_reasons
    win.results.publish(result)
    assert win.results.summary()['warnings'] == result.warnings
    assert win.cache.get_result().extrap_reasons == df_reasons
    assert bool(win.results.summary()['extrap']) is df_extrap


def test_autofill_cache_and_draft_warnings_are_isolated_from_worker(win, monkeypatch):
    """Use real Auto-Fill/compute/Nu; stub only numerical phases of the worker."""
    from tm1.physical_models.tpms_calc import compute
    from tm1.run_control.run_warnings import current_warnings

    _configure(win, monkeypatch, '2d')
    # These deliberately tiny velocities probe Nu warnings, outside the
    # experiment-effective D-F application's velocity window.
    win.combo_df_mode.setCurrentIndex(win.combo_df_mode.findData('cfd_smooth'))
    win.combo_tpms.setCurrentText('Gyroid')
    win.le_Lcell.setText('7')
    win.le_t.setText('0.6')
    win.le_ks.setText('16')
    win.le_uA.setText('0.001')
    win.le_PinA.setText('101325')
    # Read the GUI's existing temperature unit conversion, not a guessed unit.
    temperature = win._temp_to_K(win.le_TinA)
    _fill_inlets(win, 'A')
    assert not win._test_error_dialogs
    ready, release = threading.Event(), threading.Event()

    def build(config, *, case_id):
        assert current_warnings() is not None
        ready.set()
        assert release.wait(10)
        compute('Gyroid', 7, 0.6, 0.001, temperature, 101325, 16, 'air')
        return {}

    from tests.python.gui_worker_support import _stub_stages
    _stub_stages(monkeypatch, '2d', build)
    monkeypatch.setattr(win.results, 'render', lambda mode: True)
    try:
        win.single_run.submit()
        _wait_for(ready.is_set)
        assert current_warnings() is None
        win.combo_fluidB.setCurrentIndex(1)  # water, distinct from run's air Nu
        win.le_uB.setText('0.000001')
        _fill_inlets(win, 'B')
        assert not win._test_error_dialogs
    finally:
        release.set()
    _wait_for(win.single_run.is_idle)
    result = win.single_run.compute.last_result()
    assert any('[Nu extrap]' in text for text in result.warnings)
    assert not any('[water Nu extrap]' in text for text in result.warnings)
    assert result.extrap_reasons == []
    # The same warmed inputs in a second worker still own their notices.
    win.single_run.submit()
    _wait_for(win.single_run.is_idle)
    assert win.single_run.compute.last_result().warnings == result.warnings


@pytest.mark.parametrize('dimensions', [(0,), (1, 0, 1)])
def test_real_window_config_preserves_explicit_pipeline_mode(win, monkeypatch, dimensions):
    """A hidden Nz survives switching to 2D; it must not select a 3D solve."""
    win.le_uA.clear()
    win.le_uB.clear()
    revision = win._form_revision
    _fill_inlets(win)
    assert float(win.le_uA.text()) > 0 and float(win.le_uB.text()) > 0
    assert win._form_revision == revision
    win.le_Nz.setText('5')
    assert isValid(win.combo_df_mode)
    assert win.isAncestorOf(win.combo_df_mode)
    calls = []

    def run(config, *, control, progress_cb):
        mode = '3d' if config.is_3d else '2d'
        calls.append((mode, config.solver.Nz))
        return ComputeResult(Q_W=123, diagnostics={'mode': mode})

    _stub_compute_result(monkeypatch, run)
    monkeypatch.setattr(win.results, 'render', lambda mode: True)
    for dim in dimensions:
        win.combo_dim.setCurrentIndex(dim)
        win.single_run.submit()
        _wait_for(win.single_run.is_idle)
        mode = '3d' if dim else '2d'
        assert win.single_run.compute.current_mode() == mode
        assert win.single_run.compute.last_result().diagnostics['mode'] == mode
    assert calls == [('3d' if dim else '2d', 5 if dim else 1) for dim in dimensions]
    assert win.le_Nz.text() == '5'


def test_default_window_dimension_and_port_validation(win):
    from tm1.applications.gui.ui.window_config import config_from_window

    # Startup applies the Shanghai 3D preset; select 2D with those defaults.
    win.combo_dim.setCurrentIndex(0)
    assert int(win.le_Nz.text()) >= 2
    cfg = config_from_window(win, strict=True)
    assert not cfg.is_3d
    cfg.bc_A.dir = 4
    with pytest.raises(ValueError, match='bc_A'):
        cfg.validate()
    win.combo_dim.setCurrentIndex(1)
    cfg = config_from_window(win, strict=True)
    assert cfg.is_3d
    cfg.bc_A.dir = 4
    cfg.bc_A.in_w = cfg.bc_A.out_w = 0
    cfg.validate()


@pytest.mark.parametrize('axis', [0, 2])
def test_real_window_zone_snapshot_is_independent(win, axis):
    from tm1.applications.gui.ui.window_config import config_from_window

    win.combo_dim.setCurrentIndex(0)
    win.chk_zones.setChecked(True)
    win.combo_zone_axis.setCurrentIndex(axis)
    win._pareto_x_decision = np.array([0.1, 0.2, 0.3])
    cfg = config_from_window(win)
    win._pareto_x_decision[:] = 9
    win.zone_table.item(0, win.zone_table.columnCount() - 2).setText('8')
    assert cfg.zones.pareto_x_decision == pytest.approx([0.1, 0.2, 0.3])
    if axis == 2:
        assert not hasattr(win, '_zone_grid')
        assert cfg.zones.config is None
        assert config_from_window(win).zones.grid['cells'][0]['L'] == 8
        assert cfg.zones.grid['cells'][0]['L'] == 6
    else:
        cfg.zones.config.compute_properties(5, 3, 400, 300)
        assert cfg.zones.config.zones[0].L_mm == 6
        fresh = config_from_window(win)
        assert fresh.zones.config.zones[0].L_mm == 8
        assert not fresh.zones.config.zones[0].props_A


@pytest.mark.parametrize('axis,invalid', [
    (axis, invalid) for axis in (0, 2) for invalid in ('missing', 'empty', 'text')
] + [(0, 'gap')])
def test_real_window_rejects_invalid_zone_input(win, monkeypatch, axis, invalid):
    win.chk_zones.setChecked(True)
    win.combo_zone_axis.setCurrentIndex(axis)
    if invalid == 'missing':
        win.zone_table.takeItem(0, 0)
    elif invalid == 'empty':
        win.zone_table.setRowCount(0)
    else:
        win.zone_table.item(0, 0).setText('bad' if invalid == 'text' else '10')
    warnings, starts = [], []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: warnings.append(args))
    win.single_run.compute.started.connect(starts.append)
    win.single_run.submit()
    assert warnings and warnings[0][1] == 'Invalid Input'
    assert not starts and win.single_run.compute.is_idle()


@pytest.mark.parametrize('dim', [0, 1])
def test_real_zoned_pipeline_error_never_publishes(win, monkeypatch, dim):
    win.combo_dim.setCurrentIndex(dim)
    win.chk_zones.setChecked(True)
    win.combo_zone_axis.setCurrentIndex(0)
    win.chk_allow_extrap.setChecked(True)
    # 2D water zones and 3D 1D zones are existing unsupported paths.
    win.combo_fluidB.setCurrentText('Water')
    published, errors, writes = [], [], []
    win.single_run.compute.finished.connect(published.append)
    win.single_run.compute.error.connect(lambda *args: errors.append(args))
    monkeypatch.setattr(win.results, 'publish', writes.append)
    monkeypatch.setattr('tm1.applications.execution.recovery.run_case',
                        lambda *args, **kwargs: pytest.fail('invalid zones reached solver'))
    monkeypatch.setattr('tm1.postprocess.api.evaluate',
                        lambda *args: pytest.fail('invalid zones reached postprocessing'))
    win.single_run.submit()
    _wait_for(win.single_run.is_idle)
    assert errors and not published and not writes
    assert win.single_run.compute.last_result() is None


@pytest.mark.parametrize('column,value', [(2, '100'), (3, '0'), (0, '-10'),
                                         (1, '110'), (2, 'nan'), (3, 'inf')])
def test_real_window_rejects_invalid_grid_rectangle(win, monkeypatch, column, value):
    from PySide6.QtWidgets import QTableWidgetItem

    win.chk_zones.setChecked(True)
    win.combo_zone_axis.setCurrentIndex(2)
    win.zone_table.setRowCount(1)
    for col, text in enumerate(('0', '100', '0', '100', '6', '0.3')):
        win.zone_table.setItem(0, col, QTableWidgetItem(text))
    win.zone_table.item(0, column).setText(value)
    warnings, starts = [], []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: warnings.append(args))
    win.single_run.compute.started.connect(starts.append)
    win.single_run.submit()
    assert warnings and 'cell 1' in warnings[0][2]
    assert not starts and win.single_run.compute.is_idle()


@pytest.mark.parametrize('mode', ['2d', '3d'])
def test_worker_publishes_payload_on_gui_thread_without_reentry(win, monkeypatch, mode):
    cfg = _configure(win, monkeypatch, mode)
    gui_thread = threading.get_ident()
    release = threading.Event()
    result = ComputeResult(
        Q_W=123.5, dP_A_Pa=42.0, dP_B_Pa=7.0, T_out_A_K=310.0,
        T_out_B_K=300.0, fields={'Ta': np.ones((2, 2))},
        diagnostics={'mode': mode}, metadata={'run': 'complete payload'})
    worker_seen, writes, cache_writes, rendered, payloads = [], [], [], [], []
    progress, iterations = [], []
    win.single_run.compute.finished.connect(payloads.append)
    win.progress.valueChanged.connect(
        lambda p: progress.append((threading.get_ident(), p)))
    win.single_run.compute.iteration.connect(lambda s: iterations.append((threading.get_ident(), s)))

    def run(config, *, control, progress_cb):
        progress_cb(37)
        if mode == '2d':
            control.iteration('iter 1/2')
        else:
            control.outer_iteration(1, 2)
        assert release.wait(10)
        worker_seen.append((threading.get_ident(), config, config.solver.Nz))
        return result

    _stub_compute_result(monkeypatch, run)
    original_write = win.results.publish
    original_cache = win.cache.set_result

    def write(payload):
        writes.append((threading.get_ident(), payload, win.single_run.compute.is_running()))
        original_write(payload)

    def cache_write(*args, **_kwargs):
        cache_writes.append((threading.get_ident(), args[0], args[1] is None))
        original_cache(*args)

    def render(mode):
        # Recreate nested event processing during an expensive render.
        def restart():
            rendered.append((win.single_run.compute.start('2d', lambda *a, **k: None, {}),
                             not win.single_run.is_idle(), win.btn_compute.isEnabled()))
        QTimer.singleShot(0, restart)
        QApplication.processEvents()
        return True

    monkeypatch.setattr(win.results, 'publish', write)
    monkeypatch.setattr(win.cache, 'set_result', cache_write)
    monkeypatch.setattr(win.results, 'render', render)
    try:
        win.single_run.submit()
        _wait_for(lambda: bool(iterations))
        assert win.progress.value() == 37
        assert win.single_run._iteration_label == ('iter 1/2' if mode == '2d' else 'outer 1/2')
        assert not writes and not cache_writes
        win.le_Nz.setText('99')  # UI edits cannot change the in-flight config.
    finally:
        release.set()
    _wait_for(win.single_run.is_idle)

    assert worker_seen[0][0] != gui_thread
    assert worker_seen[0][1] is cfg
    assert worker_seen[0][2] == (2 if mode == '3d' else 1)
    assert writes == [(gui_thread, result, True)]
    assert cache_writes == [(gui_thread, mode, False)]
    assert win.cache.get_result('3d' if mode == '2d' else '2d') is None
    assert payloads == [result] and payloads[0] is result
    assert win.single_run.compute.last_result() is result
    assert (gui_thread, 37) in progress
    assert iterations[0][0] == gui_thread
    assert rendered == [(False, True, False)]
    assert win.single_run.compute.current_mode() == mode
    cached = win.cache.get_result(mode)
    assert cached is not result
    assert cached.fields['Ta'] is result.fields['Ta']
    assert cached.Q_W == result.Q_W
    assert win.single_run.is_idle()
    assert win.btn_compute.isEnabled()
    assert win.btn_compute.receivers('2clicked(bool)') == 1


@pytest.mark.parametrize('mode', ['2d', '3d'])
def test_display_timing_reaches_result_and_export_cache(win, monkeypatch, mode):
    _configure(win, monkeypatch, mode)
    clock = [0.0]
    monkeypatch.setattr('tm1.applications.gui.ui.field_results.perf_counter',
                        lambda: clock[0])
    result = ComputeResult(
        Q_W=123.5, diagnostics={'mode': mode}, warnings=['retained warning'],
        metadata={'timings_s': {'prepare': 1.0, 'solve': 2.0, 'postprocess': 3.0}})
    _stub_compute_result(monkeypatch,
                        lambda config, **kwargs: result)
    original_write = win.results.publish
    original_end = win.single_run._finish
    original_finish = win._run_status_card.finish
    card_elapsed, provenance_elapsed = [], []
    # Worker time includes overhead beyond the 1+2+3-second phase timings.
    monkeypatch.setattr(win.single_run.compute, 'last_elapsed', lambda: 20.0)

    def write(payload):
        original_write(payload)
        clock[0] += 2.0

    def render(mode):
        clock[0] += 3.0
        return True

    def end(state, message):
        clock[0] += 100.0
        win.single_run._started_at -= 3600.0  # time spent waiting/reading is not compute work
        original_end(state, message)

    def finish(state, elapsed, **kwargs):
        card_elapsed.append(elapsed)
        original_finish(state, elapsed, **kwargs)

    monkeypatch.setattr(win.results, 'publish', write)
    monkeypatch.setattr(win.results, 'render', render)
    monkeypatch.setattr(win.single_run, '_finish', end)
    monkeypatch.setattr(win._run_status_card, 'finish', finish)
    monkeypatch.setattr(win.history, 'stamp_result_provenance', provenance_elapsed.append)
    win.single_run.submit()
    _wait_for(win.single_run.is_idle)

    expected = {'prepare': 1.0, 'solve': 2.0, 'postprocess': 3.0, 'display': 5.0}
    assert result.metadata['timings_s'] == {key: value for key, value in expected.items() if key != 'display'}
    cached = win.cache.get_result(mode)
    assert cached.metadata['timings_s'] == expected
    assert win.results.summary()['timings_s'] == expected
    assert card_elapsed == [6.0]
    assert provenance_elapsed == [25.0]
    assert win._last_elapsed_s == 6.0
    assert win._last_total_elapsed_s == 25.0
    assert win.results.summary()['warnings'] == ['retained warning']
    assert result.Q_W == 123.5


@pytest.mark.parametrize('mode', ['2d', '3d'])
@pytest.mark.parametrize('outcome', ['error', 'cancel', 'render_error'])
def test_terminal_paths_restore_ui(win, monkeypatch, mode, outcome):
    _configure(win, monkeypatch, mode)
    observed = []
    win.single_run.compute.error.connect(lambda *args: observed.append('error'))
    win.single_run.compute.cancelled.connect(lambda *args: observed.append('cancel'))
    win.single_run.compute.finished.connect(lambda *args: observed.append('finished'))

    def run(config, *, control, progress_cb):
        if outcome == 'error':
            raise RuntimeError('solver failed')
        if outcome == 'cancel':
            assert control.cancel_check()
            raise CancelledError('cancel checkpoint')
        return ComputeResult(Q_W=123, diagnostics={'mode': mode})

    def bad_render(mode):
        raise RuntimeError('render failed')

    _stub_compute_result(monkeypatch, run)
    if outcome == 'cancel':
        win.single_run.compute.started.connect(lambda _mode: win.single_run.cancel())
    if outcome == 'render_error':
        monkeypatch.setattr(win.results, 'render', bad_render)
    win.single_run.submit()
    _wait_for(win.single_run.is_idle)

    assert observed == ['finished' if outcome == 'render_error' else outcome]
    assert win.single_run.is_idle()
    assert win.btn_compute.isEnabled()
    assert win.btn_compute.receivers('2clicked(bool)') == 1
    assert not win.single_run._ticker.isActive()
    assert not win.progress.isVisible()
    if outcome == 'render_error':
        assert win.cache.has_results(mode), 'render failure destroyed valid data'
    assert bool(win._test_error_dialogs) == (outcome == 'error')


@pytest.mark.parametrize('failure', ['false', 'exception'])
@pytest.mark.parametrize('discard', [False, True])
def test_close_requires_choice_when_session_save_fails(win, monkeypatch, failure, discard):
    dialogs, disconnected = [], []

    def save():
        if failure == 'exception':
            raise OSError('disk full')
        return False

    def warning(*args):
        dialogs.append(args)
        return (QMessageBox.StandardButton.Discard if discard
                else QMessageBox.StandardButton.Cancel)

    with monkeypatch.context() as patch:
        patch.setattr(win.case_files, 'save_session', save)
        patch.setattr(QMessageBox, 'warning', warning)
        patch.setattr(win.signals, 'disconnect_all', lambda: disconnected.append(True))
        win.le_Lcell.setText('6.5')
        assert win.close() is discard
        assert len(dialogs) == 1
        assert dialogs[0][-1] == QMessageBox.StandardButton.Cancel
        assert dialogs[0][-2] == (QMessageBox.StandardButton.Cancel
                                  | QMessageBox.StandardButton.Discard)
        assert bool(disconnected) is discard
        if not discard:
            assert win.isEnabled()
            assert not getattr(win, '_close_pending', False)
            assert win.le_Lcell.text() == '6.5'
    if not discard:
        assert win.close(), 'saving successfully must allow a later close'
        assert win.case_files.store.load_session() is not None


def test_cancel_close_on_save_failure_keeps_live_compute(win, monkeypatch):
    release, entered = threading.Event(), threading.Event()

    def worker(cfg, cancel, progress_cb):
        entered.set()
        assert release.wait(10)
        assert not cancel.is_set(), 'cancelled closing must not cancel the computation'
        return ComputeResult(Q_W=123)

    monkeypatch.setattr(win.results, 'render', lambda mode: True)
    try:
        win.single_run.compute.start('2d', worker, ComputeConfig())
        _wait_for(entered.is_set)
        with monkeypatch.context() as patch:
            patch.setattr(win.case_files, 'save_session', lambda: False)
            patch.setattr(QMessageBox, 'warning',
                          lambda *args: QMessageBox.StandardButton.Cancel)
            assert not win.close()
            assert win.isEnabled() and not getattr(win, '_close_pending', False)
            assert win.single_run.compute.is_running()
    finally:
        release.set()
    _wait_for(win.single_run.is_idle)
    assert win.cache.get_result('2d').Q_W == 123
    assert win.btn_compute.isEnabled() and win.single_run.is_idle()
    assert win.close()


@pytest.mark.parametrize('outcome', ['success', 'error', 'cancel'])
@pytest.mark.parametrize('save_ok', [True, False])
def test_close_waits_for_terminal_delivery_and_runnable_exit(win, monkeypatch, outcome, save_ok):
    from tm1.applications.gui.controllers.compute_orchestrator import _ComputeRunnable

    release, terminal_sent = threading.Event(), threading.Event()
    tail_errors, writes = [], []
    saves, dialogs = [], []
    original_run = _ComputeRunnable.run

    def held_run(runnable):
        original_run(runnable)
        terminal_sent.set()
        try:
            assert release.wait(10)
            # The pool still owns this active runnable after terminal delivery.
            runnable._orch.progress.emit(95)
        except Exception as exc:
            tail_errors.append(exc)

    def worker(cfg, cancel, progress_cb):
        if outcome == 'error':
            raise RuntimeError('failure while closing')
        if outcome == 'cancel':
            raise ComputeOrchestrator.CancelledError()
        return ComputeResult(Q_W=123)

    monkeypatch.setattr(_ComputeRunnable, 'run', held_run)
    monkeypatch.setattr(win.results, 'publish', writes.append)
    monkeypatch.setattr(win.case_files, 'save_session', lambda: saves.append(True) or save_ok)
    monkeypatch.setattr(QMessageBox, 'warning',
                        lambda *args: dialogs.append(args) or QMessageBox.StandardButton.Discard)
    win.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    orch, cache = win.single_run.compute, win.cache
    try:
        orch.start('2d', worker, ComputeConfig())
        assert terminal_sent.wait(5)  # Deliberately do not drain Qt yet.
        t0 = time.monotonic()
        assert not win.close()
        assert time.monotonic() - t0 < 0.5, 'close blocked the GUI thread'
        assert isValid(win) and isValid(orch) and isValid(cache)
        assert win._close_pending and not win.isEnabled()
        _wait_for(lambda: not orch.is_running())
        assert not orch.is_idle(), 'terminal signal is not runnable completion'
        assert not win.close()
        assert isValid(win) and not writes
        assert not win._test_error_dialogs
    finally:
        release.set()
    _wait_for(lambda: not isValid(win))
    assert not isValid(orch) and not isValid(cache)
    assert not tail_errors, 'worker accessed a deleted QObject'
    assert len(saves) == 1 and len(dialogs) == (0 if save_ok else 1)


@pytest.mark.parametrize('mode', ['2d', '3d'])
def test_workspace_switch_waits_for_worker_publication_and_exit(win, monkeypatch, mode):
    from tm1.applications.gui.controllers.compute_orchestrator import _ComputeRunnable
    from tests.python.gui_workbench_support import _result

    _configure(win, monkeypatch, mode)
    accepted, result = _result(mode), _result(mode)
    accepted.Q_W, result.Q_W = 123., 456.
    win.results.publish(accepted)
    cached = win.cache.get_result(mode)
    entered, release = threading.Event(), threading.Event()
    terminal_sent, exit_worker = threading.Event(), threading.Event()
    original_run, original_save = _ComputeRunnable.run, win.case_files.save_session
    saves, notices = [], []

    def run(config, *, control, progress_cb):
        entered.set()
        assert release.wait(10)
        return result

    def held_run(runnable):
        original_run(runnable)
        terminal_sent.set()
        assert exit_worker.wait(10)

    def save():
        saves.append(True)
        return original_save()

    _stub_compute_result(monkeypatch, run)
    monkeypatch.setattr(_ComputeRunnable, 'run', held_run)
    monkeypatch.setattr(win.results, 'render', lambda mode: True)
    monkeypatch.setattr(win.case_files, 'save_session', save)
    monkeypatch.setattr(QMessageBox, 'information', lambda *args: notices.append(args[-1]))
    try:
        win.single_run.submit()
        assert entered.wait(5)
        win.le_Nx.setText('37')  # Ordinary draft edits remain available.
        draft = win.case_files.capture_current_preset('Current draft')
        next(a for a in win.history.build_load_menu().actions() if '工作区 B' in a.text()).trigger()
        assert win.case_files.active_workspace == 'A'
        assert win.case_files.capture_current_preset('Current draft') == draft
        assert win.cache.get_result(mode) is cached

        release.set()
        assert terminal_sent.wait(5)  # Result is queued; Qt has not delivered it.
        win.case_files.switch_workspace('B')  # The command-palette path uses this same method.
        assert win.case_files.active_workspace == 'A'
        assert win.cache.get_result(mode) is cached

        _wait_for(lambda: not win.single_run.compute.is_running())
        assert not win.single_run.compute.is_idle(), 'terminal delivery is not worker exit'
        published = win.cache.get_result(mode)
        assert published.Q_W == 456.
        next(a for a in win.history.build_load_menu().actions() if '工作区 B' in a.text()).trigger()
        assert win.case_files.active_workspace == 'A'
        assert win.case_files.capture_current_preset('Current draft') == draft
        assert win.cache.get_result(mode) is published
        assert not saves and len(notices) == 3
    finally:
        release.set()
        exit_worker.set()
        _wait_for(win.single_run.is_idle)

    next(a for a in win.history.build_load_menu().actions() if '工作区 B' in a.text()).trigger()
    assert win.case_files.active_workspace == 'B'
    assert saves == [True]
    assert not win.cache.has_any_results()
    assert not win._test_error_dialogs


@pytest.mark.parametrize('mode', ['2d', '3d'])
def test_close_cancels_live_pipeline_without_destroying_its_callbacks(win, monkeypatch, mode):
    _configure(win, monkeypatch, mode)
    release, entered = threading.Event(), threading.Event()
    cancellation_seen = []

    def run(config, *, control, progress_cb):
        entered.set()
        assert release.wait(10)
        cancellation_seen.append(control.cancel_check())
        progress_cb(90)
        if mode == '2d':
            control.iteration('last checkpoint')
        else:
            control.outer_iteration(2, 2)
        control.check_cancelled()

    _stub_compute_result(monkeypatch, run)
    win.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    try:
        win.single_run.submit()
        assert entered.wait(5)
        assert not win.close()
        assert isValid(win.single_run.compute) and win.single_run.compute.is_running()
        assert win._close_pending
        assert not win.single_run._ticker.isActive()
        win.single_run._ticker.timeout.emit()
        assert '正在关闭' in win.dialogs.last_notice
    finally:
        release.set()
    _wait_for(lambda: not isValid(win))
    assert cancellation_seen == [True]


@pytest.mark.parametrize('kind', ['optimize', 'quick_design'])
@pytest.mark.parametrize('outcome', ['result', 'error'])
def test_auxiliary_task_close_keeps_thread_until_run_returns(win, monkeypatch, tmp_path,
                                                            kind, outcome):
    """A published result/error does not permit destruction of a running QThread."""
    from tm1.applications.gui.ui import optimize_panel
    from tm1.applications.gui.ui.optimize_job import OptimizationJob
    from tm1.applications.gui.ui.quick_design_job import QuickDesignJob
    from tm1.applications.design.sizing import Design
    from tm1.applications.gui.ui.background_tasks import has_active_tasks

    release, terminal_sent = threading.Event(), threading.Event()
    backend_called = threading.Event()
    Worker = OptimizationJob if kind == 'optimize' else QuickDesignJob
    original_run = Worker.run

    def held_run(worker):
        original_run(worker)
        terminal_sent.set()
        assert release.wait(10)

    monkeypatch.setattr(Worker, 'run', held_run)
    def fail_or_result(*args, **kwargs):
        if kind == 'optimize':
            assert isinstance(args[0][0][1], ComputeConfig)
        backend_called.set()
        if outcome == 'error':
            raise RuntimeError('terminal error before thread exit')
        if kind == 'quick_design':
            return Design(False)
        return dict(status='completed', reason=None, method=kwargs['method'],
                    history=[], pareto_indices=[], n_evaluated=0, n_usable=0)

    monkeypatch.setattr('tm1.applications.optimization.multi_condition_optimizer.run_multi_condition_optimization',
                        fail_or_result)
    monkeypatch.setattr(optimize_panel, 'optimization_output_dir', lambda: tmp_path)
    monkeypatch.setattr('tm1.applications.design.cases.load_cases', lambda p: [SimpleNamespace(case='A', dPlim_h=.05, dPlim_c=.06)])
    monkeypatch.setattr('tm1.applications.design.sizing.size_fixed_cell', fail_or_result)
    if kind == 'optimize':
        owner, attr = win.optimization, '_job'
        win.combo_dim.setCurrentIndex(0)
        win.optimization.conditions = [dict(condition_id='close-test',
            T_in_A_K=400., P_in_A_Pa=130000., mass_flow_A_kg_s=.003,
            T_in_B_K=295., P_in_B_Pa=120000., mass_flow_B_kg_s=.015)]
        owner.start()
    else:
        owner = win.quick_design
        owner.le_qd_file.setText('not-read.xlsx')
        owner.mode_selector.set_value('fixed')
        attr = '_worker'
        owner.submit()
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


def test_quick_design_page_keeps_its_job_across_navigation(win, monkeypatch):
    from tm1.applications.design.sizing import Design
    entered, release = threading.Event(), threading.Event()
    def candidate(*args, control, **kwargs):
        entered.set()
        assert release.wait(10)
        control.check_cancelled()
        return Design(False)
    monkeypatch.setattr('tm1.applications.design.cases.load_cases', lambda p: [SimpleNamespace(case='A', dPlim_h=.05, dPlim_c=.06)])
    monkeypatch.setattr('tm1.applications.design.sizing.size_fixed_cell', candidate)
    page = win.quick_design
    page.le_qd_file.setText('unused.xlsx')
    page.mode_selector.set_value('fixed')
    win.workbench.show_quick_design()
    page.submit()
    try:
        _wait_for(entered.is_set)
        win.workbench.switch_tab('layout')
        assert win.page_stack.currentWidget() is win._workbench_canvas
        assert not page.is_idle() and not page._worker.isInterruptionRequested()
        win.btn_quick_design.click()
        assert win.page_stack.currentWidget() is page
        page._qd_cancel_btn.click()
        assert page._worker.isInterruptionRequested()
    finally:
        release.set()
    _wait_for(page.is_idle)
    assert win.page_stack.currentWidget() is page and page._qd_run_btn.isEnabled()
    assert '已取消' in page._qd_status.text()


@pytest.mark.parametrize('dimension,expected', [(0, (84, 24, 1)), (1, (92, 14, 10))])
def test_field_restore_uses_the_current_case_dimension_and_remains_undoable(win, dimension, expected):
    from tm1.applications.gui.ui.field_menu import _revert_field_to_default
    win.combo_dim.setCurrentIndex(dimension)
    win._temp_unit = 'C'
    for attr in ('le_Nx', 'le_Ny', 'le_Nz', 'le_ks', 'le_pipeB_in_z_ctr', 'le_TinA'):
        getattr(win, attr).setText('100')
    win.case_files.resync_undo_baseline()
    win._undo_stack.clear()
    for axis in 'xyz':
        attr = 'le_N' + axis
        _revert_field_to_default(win, getattr(win, attr), attr)
    assert tuple(int(getattr(win, 'le_N' + axis).text()) for axis in 'xyz') == expected
    _revert_field_to_default(win, win.le_TinA, 'le_TinA')
    assert float(win.le_TinA.text()) == pytest.approx(148.9083382933427, rel=0, abs=1e-12)
    win._undo_stack.undo()
    assert win.le_TinA.text() == '100'
    win._undo_stack.redo()
    assert float(win.le_TinA.text()) == pytest.approx(148.9083382933427, rel=0, abs=1e-12)
    for attr, expected_value in [('le_ks', 16.), ('le_pipeB_in_z_ctr', .021)]:
        _revert_field_to_default(win, getattr(win, attr), attr)
        assert float(getattr(win, attr).text()) == expected_value


@pytest.mark.parametrize('typed,expected', [('0.042 / 2', '0.021'), ('5 mm', '0.005')])
def test_normalized_field_edit_records_undo_and_final_validation(win, typed, expected):
    win.le_L.setText('0.1')
    win.case_files.resync_undo_baseline()
    win._undo_stack.clear()
    win.le_L.setText(typed)
    win.le_L.editingFinished.emit()
    assert win.le_L.text() == expected
    assert win.le_L.property('inpError') == 'false'
    assert win._field_history['le_L'][0] == expected
    assert win._undo_stack.count() == 1
    win._undo_stack.undo()
    assert win.le_L.text() == '0.1'
    win._undo_stack.redo()
    assert win.le_L.text() == expected
    assert win.le_L.property('inpError') == 'false'


@pytest.mark.parametrize('refined,expected', [(False, (36, 17, 17)), (True, (50, 17, 17))])
def test_geometry_grid_suggestion_uses_selected_scheme_and_preserves_edits(win, monkeypatch, refined, expected):
    from tm1.applications.worker.query import suggest_grid
    win.combo_dim.setCurrentIndex(1)
    win.combo_grid.setCurrentIndex(win.combo_grid.findData(refined))
    def query(method, params, receive, error):
        if method == 'model.tpms_geometry':
            receive(dict(porosity_frac=.7, a_s_1_m=100., D_h_m=.005, K_ss_W_mK=3.))
        else:
            assert method == 'model.suggest_grid'
            receive(suggest_grid(**params))
    monkeypatch.setattr(win.worker_link, 'call', query)
    win._user_edited_grid = False
    win.compute_tpms()
    assert tuple(int(getattr(win, 'le_N' + axis).text()) for axis in 'xyz') == expected
    for axis, count in zip('xyz', (111, 30, 20)):
        getattr(win, 'le_N' + axis).setText(str(count))
    win._mark_grid_edited()
    win.compute_tpms()
    assert tuple(int(getattr(win, 'le_N' + axis).text()) for axis in 'xyz') == (111, 30, 20)
    pending = []
    monkeypatch.setattr(win.worker_link, 'call', lambda method, params, receive, error: pending.append(receive))
    previous = win._v_eps.text()
    win.compute_tpms()
    win.le_Lcell.setText(str(float(win.le_Lcell.text()) + 1))
    pending.pop()(dict(porosity_frac=.1, a_s_1_m=20., D_h_m=.003, K_ss_W_mK=2.))
    assert win._v_eps.text() == previous


def test_form_edits_drop_pending_geometry(win, monkeypatch):
    from dataclasses import asdict
    from tests.python.test_sco2_nu_modes import SYNTHETIC
    from tm1.applications.gui.ui.zone_table import zone_remove_row

    pending = []
    monkeypatch.setattr(win.worker_link, 'call', lambda method, params, reply, error: pending.append(reply))
    previous = win._v_eps.text()

    def edit(change):
        win.compute_tpms()
        reply = pending.pop()
        change()
        reply(dict(porosity_frac=.1, a_s_1_m=20., D_h_m=.003, K_ss_W_mK=2.))
        assert win._v_eps.text() == previous

    win.le_Nx.setText('42')
    win.le_Nx.editingFinished.emit()
    edit(win._undo_stack.undo)
    edit(win._undo_stack.redo)
    win.combo_sco2_nu_mode.setCurrentIndex(win.combo_sco2_nu_mode.findData('experimental'))
    edit(lambda: win.case_files.set_sco2_nu_parameters(asdict(SYNTHETIC)))
    edit(lambda: zone_remove_row(win))
    handle = win._zone_handle_mgr
    handle._drag_row = 0
    handle._on_motion(SimpleNamespace(ydata=handle._Hmm * .4))
    edit(lambda: handle._on_release(None))
    assert win.zone_table.item(0, 1).text() == '40.0'
    win.zone_table.setRowCount(0)
    edit(lambda: win.case_files.apply_user_preset({'combos': {'combo_fluidA': 2}}, partial=True))
    assert win.combo_fluidA.currentText() == 'sCO₂'


@pytest.mark.parametrize('side', ['A', 'B'])
@pytest.mark.parametrize('index,fluid_type', [(0, 'air'), (1, 'water'), (2, 'sco2')])
def test_auto_fill_uses_same_fluid_type_as_config(win, monkeypatch, side, index, fluid_type):
    from tm1.applications.gui.ui.window_config import config_from_window
    win.combo_df_mode.setCurrentIndex(win.combo_df_mode.findData('cfd_smooth'))
    getattr(win, f'combo_fluid{side}').setCurrentIndex(index)
    monkeypatch.setattr(win, 'compute_tpms', lambda on_ready: on_ready())
    getattr(win, 'combo_inlet_mode' + side).setCurrentIndex(0)
    observed = []
    def query(method, params, receive, error):
        assert method == 'model.tpms_point'
        observed.append(params['fluid'])
        receive(dict(Re=1000., Nu=30., rho_kg_m3=10., dP_per_L_Pa_m=5., re_window=[400., 16000.]))
    monkeypatch.setattr(win.worker_link, 'call', query)
    win._auto_fill_fluid(side)
    cfg = config_from_window(win)
    assert observed == [fluid_type]
    assert getattr(cfg, f'fluid_{side}').type == fluid_type


@pytest.mark.parametrize('expression,expected,invalid', [
    ('10^1000', '=10^1000', True),
    ('(10^1000)/(10^1000)', '1', False),
])
def test_zone_expression_float_boundary_preserves_cell_validation(
        win, expression, expected, invalid):
    item = win.zone_table.item(0, win.zone_table.columnCount() - 2)
    item.setText('=' + expression)
    assert item.text() == expected
    assert item.data(Qt.ItemDataRole.UserRole + 1) == ('true' if invalid else 'false')
    assert item.toolTip() == ('Value must be > 0' if invalid else '')


@pytest.mark.parametrize('action', ['edit', 'cancel_confirm', 'cancel_reject', 'reject'])
def test_preflight_dialog_keeps_its_own_request(win, monkeypatch, action):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox

    requests, starts, busy = [], [], []
    run = win.single_run
    def capture(method, params, reply, error):
        assert method == 'case.preflight'
        requests.append((reply, error))
    monkeypatch.setattr(win.worker_link, 'call', capture)
    monkeypatch.setattr(run, '_start', lambda *args, **kwargs: starts.append(args[0]) or True)
    monkeypatch.setattr(QMessageBox, 'information', lambda *args: busy.append(True))
    run.submit()
    original = requests[0][0]
    warning = dict(errors=[], warnings=[dict(code=None, message='test warning', details={})], info=[])

    def during_dialog():
        box = QApplication.activeModalWidget()
        win.btn_compute.click()
        run.resume()
        if action in ('edit', 'reject'):
            win.le_Nx.setText(str(int(win.le_Nx.text()) + 1))
            win.le_Ny.setText(str(int(win.le_Ny.text()) + 1))
        if action.startswith('cancel_'):
            run.cancel()
            run.submit()
        button = QMessageBox.StandardButton.No if action.endswith('reject') else QMessageBox.StandardButton.Yes
        box.done(int(button))

    QTimer.singleShot(0, during_dialog)
    original(warning)
    assert not starts and len(busy) == 2
    if action == 'reject':
        assert win.dialogs.last_notice != '输入已更改，请重新开始计算'
    original(warning)  # A duplicate reply cannot consume the next request.
    if action.startswith('cancel_'):
        assert run._state == 'preflight'
    else:
        assert run.is_idle()
        run.submit()
    assert len(requests) == 2
    QTimer.singleShot(0, lambda: QApplication.activeModalWidget().done(int(QMessageBox.StandardButton.Yes)))
    requests[1][0](warning)
    requests[1][0](warning)
    assert len(starts) == 1 and run.is_idle()


@pytest.mark.parametrize('event', ['grid', 'exit'])
def test_preflight_and_grid_replies_share_a_pipe_read(win, monkeypatch, event):
    from tm1.applications.protocol.framing import encode

    link, run = win.worker_link, win.single_run
    def capture(method, params, receive, error):
        link.pending[method] = receive, error
    monkeypatch.setattr(link, 'call', capture)
    starts = []
    monkeypatch.setattr(run, '_start', lambda *args, **kwargs: starts.append(args))
    win._user_edited_grid = False
    win.compute_tpms()
    link.pending.pop('model.tpms_geometry')[0](dict(porosity_frac=.7, a_s_1_m=100., D_h_m=.005, K_ss_W_mK=3.))
    run.submit()
    warning = dict(errors=[], warnings=[dict(code=None, message='test warning', details={})], info=[])
    chunk = (encode(dict(jsonrpc='2.0', id='case.preflight', result=warning))
             + encode(dict(jsonrpc='2.0', id='model.suggest_grid', result=dict(Nx=99, Ny=31, Nz=23))))
    monkeypatch.setattr(link.process, 'readAllStandardOutput', lambda: chunk)
    during_dialog = []
    if event == 'exit':
        def finish_worker(report):
            link._finished()
            return True
        monkeypatch.setattr(run, '_confirm_preflight', finish_worker)
    else:
        dialog_exec = QMessageBox.exec
        def wait_for_grid(dialog):
            def confirm(count):
                during_dialog.append(count)
                dialog.done(int(QMessageBox.StandardButton.Yes))
            win.le_Nx.textChanged.connect(confirm)
            timeout = QTimer(dialog, singleShot=True, interval=1000)
            timeout.timeout.connect(dialog.reject)
            timeout.start()
            try:
                return dialog_exec(dialog)
            finally:
                win.le_Nx.textChanged.disconnect(confirm)
        monkeypatch.setattr(QMessageBox, 'exec', wait_for_grid)
    link._read()
    if event == 'grid':
        assert during_dialog == ['99']
    assert run.is_idle() and not starts and not link.last_error


@pytest.mark.parametrize('event', ['cancel', 'error', 'loss', 'edit', 'close'])
def test_preflight_ends_before_a_late_reply(win, monkeypatch, event):
    run = win.single_run
    requests, starts = [], []
    monkeypatch.setattr(win.worker_link, 'call', lambda method, params, reply, error: requests.append((reply, error)))
    monkeypatch.setattr(run, '_start', lambda *args, **kwargs: starts.append(args))
    run.submit()
    reply, error = requests[0]
    if event == 'cancel':
        run.cancel()
    elif event == 'error':
        error(dict(code='input.invalid', details={}, message='test failure'))
    elif event == 'loss':
        win.worker_link.lost.emit('test worker loss')
    elif event == 'edit':
        win.le_Nx.setText(str(int(win.le_Nx.text()) + 1))
    else:
        win.show()
        assert not win.close()
        _wait_for(lambda: not win.isVisible())
    reply(dict(errors=[], warnings=[], info=[]))
    assert run.is_idle() and not starts
