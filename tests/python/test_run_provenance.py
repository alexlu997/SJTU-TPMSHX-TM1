"""Accepted-run inputs survive GUI edits until result publication."""
from copy import deepcopy
import json
import threading

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox, QTableWidgetItem

from tm1.run_control.cancellation import CancelledError
from tm1.data_types.compute_result import ComputeResult
from tm1.applications.gui.ui.field_results import FieldResults
from tests.python.gui_worker_support import _stub_compute_result
from tests.python.gui_worker_support import win as win, _wait_for


def _fill_inlets(win):
    for fill in (win.auto_fill_fluid_a, win.auto_fill_fluid_b):
        fill()
        _wait_for(lambda: win.worker_link.ready and not win.worker_link.pending)


@pytest.fixture
def run_window(win, monkeypatch, tmp_path):
    monkeypatch.setattr(QMessageBox, 'information', lambda *args: None)
    win.le_Nx.setText('24')
    win.le_Ny.setText('18')
    win.le_Nz.setText('5')

    def render(window, **kwargs):
        return False  # These tests check scalar publication without a renderer.

    monkeypatch.setattr(win.results, 'finalize_plots',
                        lambda: FieldResults.finalize_plots(win.results))
    monkeypatch.setattr('tm1.applications.gui.ui.plot_2d_results.finalize_plots', render)
    monkeypatch.setattr('tm1.applications.gui.ui.plot_3d_results.finalize_plots_3d', render)
    monkeypatch.setattr('tm1.applications.gui.ui.plot_2d_results.ensure_result_plot',
                        lambda window, field: True)
    return win


def test_recent_menu_rebuild_releases_evicted_entries_and_keeps_restore(win):
    import gc
    import weakref
    from PySide6.QtWidgets import QMenu
    from shiboken6 import isValid

    class TrackedEntry(dict):
        """Keep the normal entry payload while observing its lifetime."""

    menu_count = len(win.findChildren(QMenu))
    win.results.publish(ComputeResult())
    for index in range(8):
        preset = win.case_files.capture_current_preset('Run inputs')
        preset['line_edits']['le_Nx'] = str(20 + index)
        win.cache.get_result().metadata["run_provenance"] = dict(preset=preset, preset_source='test', mode='2d',
                                   input_grid=[20 + index, 10], actual_grid=[20 + index, 10])
        win.history.push_recent_run()
        if index == 0:
            win.history.recent_runs[0] = TrackedEntry(win.history.recent_runs[0])
            evicted_entry = weakref.ref(win.history.recent_runs[0])
            win.history.rebuild_recent_menu()
            old_action = next(a for a in win.btn_recent.menu().actions()
                              if a.text().strip().startswith('#1'))
    gc.collect()
    assert len(win.history.recent_runs) == 5
    assert (len(win.findChildren(QMenu)), isValid(old_action), evicted_entry() is None) == (
        menu_count, False, True)

    menu = win.btn_recent.menu()
    current_action = next(a for a in menu.actions() if a.text().strip().startswith('#1'))
    current_action.trigger()
    assert win.le_Nx.text() == '27'
    next(a for a in menu.actions() if a.text() == '清除最近').trigger()
    assert len(win.history.recent_runs) == 0
    assert len(win.findChildren(QMenu)) == menu_count
    assert not isValid(current_action)
    assert any('暂无' in action.text() for action in menu.actions())


def _timeline_cells(window, monkeypatch):
    from PySide6.QtWidgets import QDialog, QTableWidget
    observed = []

    def inspect(dialog):
        table = dialog.findChild(QTableWidget)
        observed.append((
            [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())],
            [[(table.item(r, c).text(), table.item(r, c).toolTip())
              for c in range(table.columnCount())] for r in range(table.rowCount())]))
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QDialog, 'exec', inspect)
    window.history.show_full_timeline()
    return observed[0]


@pytest.mark.parametrize('mode', ['2d', '3d'])
@pytest.mark.parametrize('converged, q_status, label', [
    (True, 'available', '已收敛'),
    (False, 'available', '未收敛'),
    (True, 'invalid', '已收敛 · 指标不可用'),
    (False, 'invalid', '未收敛 · 指标不可用'),
])
def test_accepted_state_reaches_recent_menu_and_persisted_timeline(
        win, monkeypatch, mode, converged, q_status, label):
    from tests.python.gui_worker_support import _configure
    from tests.python.gui_workbench_support import _result

    _configure(win, monkeypatch, mode)
    win._toggle_temp_unit()  # History stores K values also when the run shows °C.
    result = _result(mode)
    result.converged = converged
    result.Q_W = 123. if q_status == 'available' else float('nan')
    statuses = dict.fromkeys(('Q', 'dP_A', 'dP_B', 'T_out_A', 'T_out_B'), 'available')
    statuses['Q'] = q_status
    result.T_out_A_K = 300.533042577627
    if q_status == 'available':
        result.T_out_B_K = 288.917364512
    else:
        result.T_out_B_K = float('nan')
        statuses['T_out_B'] = 'insufficient_data'
    reasons = {} if q_status == 'available' else {'Q': 'native heat evidence missing'}
    qualification = {
        'definition': 'result_qualification_v1',
        'design': {
            'status': 'rejected',
            'eligible': False,
            'requirements': {
                'execution': True,
                'convergence': converged,
                'physical': True,
                'applicability': False,
                'metrics': q_status == 'available',
                'model_scope': True,
                'full_solve': True,
            },
            'reasons': ['applicability'],
        },
        'optimization': {
            'status': 'failed',
            'passed': False,
            'reasons': ['applicability'],
            'deferred': [],
        },
        'applicability': {'passed': False, 'checks': []},
    }
    label += ' · 设计不合格'
    expected = dict(converged=converged, source_result_id='accepted-' + mode,
                    metric_status=dict(statuses), metric_reasons=dict(reasons),
                    qualification=deepcopy(qualification))
    result.metadata.update(source_result_id=expected['source_result_id'],
                           metric_status=statuses, metric_reasons=reasons, qualification=qualification)
    _stub_compute_result(monkeypatch, lambda config, **kwargs: result)
    monkeypatch.setattr(win.results, 'render', lambda mode: True)
    win.single_run.submit()
    _wait_for(win.single_run.is_idle)

    info_rejected = win.history.build_run_info_data(folder_path=None)
    assert any(row.label == '设计资格' and row.value == '未通过' for row in info_rejected.status_rows)

    entry = win.history.recent_runs[0]
    timeline = win.case_files.store.base_dir / '.session_timeline.jsonl'
    persisted = json.loads(timeline.read_text().splitlines()[-1])
    # History owns only a small snapshot, independent of mutable GUI results.
    cached = win.cache.get_result(mode)
    cached.converged = not converged
    cached.metadata['source_result_id'] = 'later-result'
    cached.metadata['metric_status']['Q'] = 'unsupported'
    cached.metadata['metric_reasons']['Q'] = 'later reason'
    cached.metadata['qualification']['design']['status'] = 'eligible'
    cached.metadata['qualification']['design']['eligible'] = True
    cached.metadata['qualification']['design']['reasons'] = []
    cached.metadata['qualification']['design']['requirements']['applicability'] = True
    info_eligible = win.history.build_run_info_data(folder_path=None)
    assert any(row.label == '设计资格' and row.value == '合格' for row in info_eligible.status_rows)
    for record in (entry, persisted):
        assert {key: record[key] for key in expected} == expected
        assert record['Q'] == (f'{123.:.{2 if mode == "3d" else 1}f}'
                               if q_status == 'available' else '—')
        assert record['T_out_A_K'] == 300.533042577627
        assert record['T_out_B_K'] == (288.917364512 if q_status == 'available' else None)
        assert 'ToutA' not in record
    assert 'NaN' not in timeline.read_text()
    menu = win.btn_recent.menu()
    action = next(a for a in menu.actions() if a.text().strip().startswith('#1'))
    assert label in action.text()
    assert expected['source_result_id'] in action.toolTip()
    assert menu.toolTipsVisible()
    headers, rows = _timeline_cells(win, monkeypatch)
    status_text, tooltip = rows[0][headers.index('状态')]
    assert status_text == label
    assert tooltip == action.toolTip()
    if expected['metric_reasons']:
        assert 'Q: invalid' in tooltip
        assert expected['metric_reasons']['Q'] in tooltip
    assert not win._test_error_dialogs


def test_legacy_history_keeps_unknown_state_without_rewriting_or_blocking_restore(win, monkeypatch):
    from collections import deque

    metrics = dict.fromkeys(('Q', 'dP_A', 'dP_B', 'T_out_A', 'T_out_B'), 'available')
    preset = win.case_files.capture_current_preset('Historical input')
    preset['line_edits']['le_Nx'] = '37'
    base = dict(ts='2000-01-01T00:00:00', label='00:00:00', Q='123.0',
                Q_unit='W/m', dP_A='10.0', dP_B='8.0', preset=preset)
    entries = [dict(base), dict(base, converged=True), dict(base, metric_status=metrics)]
    labels = [text + ' · 设计未核实' for text in
              ('状态未知', '已收敛 · 指标状态未知', '收敛状态未知')]
    win.history.recent_runs = deque(entries, maxlen=5)
    timeline = win.case_files.store.base_dir / '.session_timeline.jsonl'
    original = '\n'.join(json.dumps({k: v for k, v in e.items() if k != 'preset'})
                         for e in entries) + '\n'
    timeline.write_text(original, encoding='utf-8')
    win.history.rebuild_recent_menu()
    actions = [a for a in win.btn_recent.menu().actions() if a.text().strip().startswith('#')]
    for action, label in zip(actions, labels):
        assert label in action.text()
        assert '结果 ID：未知' in action.toolTip()
    headers, rows = _timeline_cells(win, monkeypatch)
    assert [row[headers.index('状态')][0] for row in rows] == labels[::-1]
    assert timeline.read_text(encoding='utf-8') == original
    actions[0].trigger()
    assert win.le_Nx.text() == '37'
    assert not win.cache.has_any_results()
    assert not win.single_run.compute.is_running()


def test_running_edits_recent_restore_and_consecutive_dimensions(run_window, monkeypatch):
    win = run_window
    gui_thread = threading.get_ident()
    original_capture = win.case_files.capture_current_preset
    captures = []

    def capture(name):
        captures.append(threading.get_ident())
        return original_capture(name)

    monkeypatch.setattr(win.case_files, 'capture_current_preset', capture)
    for dim in (0, 1):
        win.combo_dim.setCurrentIndex(dim)
        win.le_Nx.setText('24')
        win.le_Ny.setText('18')
        win.le_Nz.setText('5')
        win.case_files.active_preset_name = f'start-{dim}'
        win.combo_grid.setCurrentIndex(win.combo_grid.findData(True))
        _fill_inlets(win)
        expected = original_capture('Run inputs')
        release = threading.Event()
        keys = ('dx', 'dy', 'dz') if dim else ('dx_arr', 'dy_arr')
        sizes = (40, 34, 21) if dim else (27, 20)
        result = ComputeResult(Q_W=100 + dim, diagnostics={'mode': '3d' if dim else '2d'},
                               fields={k: np.ones(n) for k, n in zip(keys, sizes)})

        def run(config, *, control, progress_cb):
            assert release.wait(10)
            return result

        _stub_compute_result(monkeypatch, run)
        try:
            win.single_run.submit()
            # A busy click must not replace the accepted run's snapshot.
            win.combo_dim.setCurrentIndex(1 - dim)
            win.combo_fluidA.setCurrentIndex(1)
            win.le_Nx.setText('99')
            win.le_Nz.setText('13')
            win.case_files.active_preset_name = 'next draft'
            win.zone_table.setItem(0, 0, QTableWidgetItem('17'))
            win.single_run.submit()
            draft = original_capture('draft')
            QApplication.processEvents()
        finally:
            release.set()
        _wait_for(win.single_run.is_idle)
        assert win.single_run.compute.last_result() is result, (
            f"{win.single_run.compute.last_log()}\nGUI errors: {win._test_error_dialogs!r}")
        assert original_capture('draft') == draft, 'completion overwrote editable inputs'
        entry = win.history.recent_runs[0]
        restored = deepcopy(entry['preset'])
        restored['name'] = 'Run inputs'
        assert restored == expected
        assert float(entry['Q']) == 100 + dim
        assert entry['preset_source'] == f'start-{dim}'
        assert entry['mode'] == ('3d' if dim else '2d')
        assert entry['input_grid'] == (['24', '18', '5'] if dim else ['24', '18'])
        assert entry['actual_grid'] == list(sizes)
        provenance = result.metadata['run_provenance']
        assert provenance['preset'] == expected
        tip_fields = win.readout_strip.toolTip().split('  ·  ')
        assert f'预设：start-{dim}' in tip_fields
        input_grid = '24×18×5' if dim else '24×18'
        assert f'输入网格 {input_grid}' in tip_fields
        assert '实际网格 ' + '×'.join(map(str, sizes)) in tip_fields
        assert win.single_run.provenance is None
        win.single_run.compute.finished.emit(result)  # duplicate terminal delivery is ignored
        assert len(win.history.recent_runs) == dim + 1
        win.history.load_recent_run(entry)
        assert original_capture('Run inputs') == expected
        assert provenance['preset'] == expected
    assert captures and set(captures) == {gui_thread}


@pytest.mark.parametrize('outcome', ['error', 'cancel', 'reject', 'close'])
def test_failed_or_rejected_run_cannot_record_or_leak(run_window, monkeypatch, outcome):
    win = run_window
    win.combo_dim.setCurrentIndex(0)
    release = threading.Event()

    def run(config, *, control, progress_cb):
        assert release.wait(10)
        if outcome == 'error':
            raise RuntimeError('controlled failure')
        if outcome == 'cancel':
            raise CancelledError('controlled cancellation')
        return ComputeResult(Q_W=99)

    _stub_compute_result(monkeypatch, run)
    original_start = win.single_run.compute.start
    if outcome == 'reject':
        monkeypatch.setattr(win.single_run.compute, 'start', lambda *args, **kwargs: False)
    try:
        win.single_run.submit()
        if outcome == 'close':
            assert not win.close()
        elif outcome == 'cancel':
            win.single_run.cancel()
        win.le_Nx.setText('66')
    finally:
        release.set()
    _wait_for(win.single_run.is_idle)
    assert not win.history.recent_runs
    assert win.single_run.provenance is None
    if outcome == 'close':
        return
    monkeypatch.setattr(win.single_run.compute, 'start', original_start)
    _stub_compute_result(monkeypatch, lambda config, **kwargs: ComputeResult(Q_W=321))
    win.case_files.active_preset_name = 'recovery'
    _fill_inlets(win)
    win.single_run.submit()
    _wait_for(win.single_run.is_idle)
    assert len(win.history.recent_runs) == 1
    assert win.history.recent_runs[0]['input_grid'][0] == '66'
    assert win.history.recent_runs[0]['preset_source'] == 'recovery'


def test_snapshot_deepcopies_nested_preset_payload(run_window, monkeypatch):
    win = run_window
    payload = win.case_files.capture_current_preset('Run inputs')
    payload['zone_inputs']['pareto_x_decision'] = [6.0, 0.4]
    expected = deepcopy(payload)
    monkeypatch.setattr(win.case_files, 'capture_current_preset', lambda name: payload)
    release = threading.Event()

    def run(config, *, control, progress_cb):
        assert release.wait(10)
        return ComputeResult(Q_W=123)

    _stub_compute_result(monkeypatch, run)
    win.combo_dim.setCurrentIndex(0)
    try:
        win.single_run.submit()
        payload['zone_inputs']['pareto_x_decision'][0] = 99
        payload['line_edits']['le_Nx'] = '99'
    finally:
        release.set()
    _wait_for(win.single_run.is_idle)
    assert win.single_run.compute.last_result().metadata['run_provenance']['preset'] == expected
    assert win.history.recent_runs[0]['preset']['zone_inputs'] == expected['zone_inputs']


def test_python_export_restores_complete_gui_inputs(run_window, monkeypatch):
    from dataclasses import asdict
    from types import SimpleNamespace
    from tests.python.test_sco2_nu_modes import SYNTHETIC

    win = run_window
    win.combo_dim.setCurrentIndex(1)
    win.combo_fluidA.setCurrentIndex(2)
    win.combo_fluidB.setCurrentIndex(0)
    win.combo_dirA.setCurrentIndex(1)
    win.combo_df_mode.setCurrentIndex(0)
    win.combo_grid.setCurrentIndex(win.combo_grid.findData(True))
    win.case_files.set_sco2_nu_parameters(asdict(SYNTHETIC))
    win.combo_sco2_nu_mode.setCurrentIndex(1)
    win._temp_unit = 'C'
    win.le_TinA.setText('76.85')
    win.le_TinB.setText('26.85')
    win.combo_zone_axis.setCurrentIndex(1)
    win._zone_init_1d(2)
    win.zone_table.item(0, 2).setText('6.5')
    win.chk_zones.setChecked(True)
    win._pareto_x_decision = [6.5, .45] * 18
    win._pareto_y_trans_inlet, win._pareto_y_trans_outlet = .15, .18
    expected = win.case_files.capture_current_preset('Python inputs')
    copied = []
    monkeypatch.setattr(QApplication, 'clipboard',
                        lambda: SimpleNamespace(setText=copied.append))
    win.history.copy_inputs_as_python()

    win._apply_shanghai_defaults()
    win._temp_unit = 'K'
    win.le_TinA.setText('422')
    namespace = {'window': win}
    exec(compile(copied[0], '<generated GUI preset>', 'exec'), namespace)
    assert namespace['cfg'] == expected
    assert win.case_files.capture_current_preset('Python inputs') == expected
    assert win._temp_unit == 'C' and win.le_TinA.text() == '76.85'


@pytest.mark.parametrize('dim', [0, 1])
def test_started_signal_edits_happen_after_config_and_snapshot(run_window, monkeypatch, dim):
    win = run_window
    win.combo_dim.setCurrentIndex(dim)
    expected = win.case_files.capture_current_preset('Run inputs')
    received = []

    def edit_on_started(mode):
        win.le_Nx.setText('88')
        win.combo_dim.setCurrentIndex(1 - dim)
        QApplication.processEvents()

    def run(config, *, control, progress_cb):
        received.append(config.solver.Nx)
        return ComputeResult(Q_W=42, diagnostics={'mode': '3d' if dim else '2d'})

    _stub_compute_result(monkeypatch, run)
    win.single_run.compute.started.connect(edit_on_started)
    win.single_run.submit()
    _wait_for(win.single_run.is_idle)
    assert received == [24]
    assert win.single_run.compute.last_result().metadata['run_provenance']['preset'] == expected
    assert win.le_Nx.text() == '88'
    assert len(win.history.recent_runs) == 1


def test_footer_and_history_follow_each_successful_result(run_window, monkeypatch):
    win = run_window
    win.combo_dim.setCurrentIndex(0)
    for value in (100, 120, 180):
        _fill_inlets(win)
        _stub_compute_result(monkeypatch, lambda config, **kwargs: ComputeResult(Q_W=value))
        win.single_run.submit()
        _wait_for(win.single_run.is_idle)
        items = win.readout_strip.items()
        assert f'{items[0].value} {items[0].unit}' == f'{value:.1f} W/m'
    assert [entry['Q'] for entry in win.history.recent_runs] == ['180.0', '120.0', '100.0']


@pytest.mark.parametrize('dim', [0, 1])
@pytest.mark.parametrize('eos_key', ['enthalpy_eos', 'sco2_enthalpy_eos'])
def test_nu_run_snapshot_history_and_export(run_window, monkeypatch, tmp_path, dim, eos_key):
    import csv, json
    from dataclasses import asdict, replace
    from PySide6.QtWidgets import QFileDialog
    from tests.python.test_sco2_nu_modes import SYNTHETIC
    from tm1.physical_models.nu_correlations import sco2_nu_metadata
    win = run_window
    win.case_files.set_sco2_nu_parameters(asdict(SYNTHETIC))
    win.combo_sco2_nu_mode.setCurrentIndex(1)
    win.combo_dim.setCurrentIndex(dim)
    release = threading.Event()
    eos = {'algorithm': 'bicubic_iteration_heos_final_v1', 'sides': ['A', 'B']}
    resources = dict(cpu_thread_limit=8, requested_cpu_threads=8, policy='native_cpu_limit_v1')
    def run(config, *, control, progress_cb):
        assert config.sco2_nu == SYNTHETIC
        assert release.wait(10)
        return ComputeResult(Q_W=100., diagnostics={'mode': '3d' if dim else '2d'},
            metadata={'sco2_nu': sco2_nu_metadata(config.sco2_nu),
                      eos_key: eos, 'runtime_resources': resources,
                      'darcy_forchheimer': {'mode': config.df_mode}})
    _stub_compute_result(monkeypatch, run)
    try:
        win.single_run.submit()
        win.combo_sco2_nu_mode.setCurrentIndex(0)
        win.case_files.set_sco2_nu_parameters(asdict(replace(SYNTHETIC, alpha_D=1.3)))
    finally:
        release.set()
    _wait_for(win.single_run.is_idle)
    expected = sco2_nu_metadata(SYNTHETIC)
    assert win.history.recent_runs[0]['model_metadata']['sco2_nu'] == expected
    assert win.history.recent_runs[0]['model_metadata'][eos_key] == eos
    assert win.history.recent_runs[0]['runtime_resources'] == resources
    timeline = json.loads((win.case_files.store.base_dir / '.session_timeline.jsonl').read_text().splitlines()[-1])
    assert timeline['model_metadata']['sco2_nu'] == expected
    assert timeline['model_metadata'][eos_key] == eos
    assert timeline['runtime_resources'] == resources
    output = tmp_path / 'result.csv'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a: (str(output), ''))
    win.result_export.export_results()
    with output.open() as stream:
        rows = dict(csv.reader(stream))
    assert json.loads(rows['metadata'])['sco2_nu'] == expected
    assert json.loads(rows['metadata'])[eos_key] == eos
    assert json.loads(rows['metadata'])['runtime_resources'] == resources
    if dim:
        with np.load(tmp_path / 'result_fields.npz', allow_pickle=False) as saved:
            assert json.loads(saved['metadata'].item())['sco2_nu'] == expected
            assert json.loads(saved['metadata'].item())['runtime_resources'] == resources
            assert json.loads(saved['metadata'].item())[eos_key] == eos
