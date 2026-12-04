"""Desktop file action checks (openspec maintainability-closeout, 2026-07-03).

save_config/load_config JSON round-trip was 0%-tested despite being the
user's config persistence path — a broken key silently loses a field.
Offscreen Main_Menu fixture mirrors test_ui_layout_hygiene.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tm1.data_types.compute_result import ComputeResult
from tests.python import gui_workbench_support
from tests.python.gui_io_support import win as win

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
export_window = gui_workbench_support.win


def test_figure_export_records_current_source_and_version(tmp_path, monkeypatch, win):
    from PIL import Image
    from tm1._version import __version__
    from tm1.applications.gui.ui import result_export

    path = tmp_path / 'figure.png'
    choices = iter([('温度', True), ('150（屏幕）', True)])
    monkeypatch.setattr(result_export.QInputDialog, 'getItem', lambda *a, **kw: next(choices))
    monkeypatch.setattr(result_export.QFileDialog, 'getSaveFileName',
                        lambda *a, **kw: (str(path), 'PNG (*.png)'))
    roots = []
    def revision(root):
        roots.append(root)
        return {'revision': 'example-revision'}
    monkeypatch.setattr(result_export, 'repository_revision', revision)
    win.cache.replace_drawn_tabs({'temp'})
    monkeypatch.chdir(tmp_path)
    win.result_export.export_figure()
    with Image.open(path) as figure:
        assert figure.info['Source'] == 'https://github.com/alexlu997/SJTU-TPMSHX-TM1'
        assert figure.info['Software'] == f'SJTU-TPMSHX v{__version__}'
        assert figure.info['Keywords'] == 'commit=example'
    assert roots == [result_export.SOURCE_ROOT]


@pytest.mark.parametrize('side', ['A', 'B'])
def test_sco2_switch_default_and_explicit_pressure_preserved(win, side):
    from tm1.applications.gui.ui.window_config import config_from_window

    win._apply_shanghai_defaults()
    combo = getattr(win, f'combo_fluid{side}')
    pressure = getattr(win, f'le_Pin{side}')
    combo.setCurrentIndex(0)
    combo.setCurrentIndex(2)
    fluid = getattr(config_from_window(win), f'fluid_{side}')
    assert (fluid.type, fluid.u_mps, fluid.T_in_K, fluid.P_in_Pa) == (
        'sco2', 2., 350., 12e6)
    assert 'absolute' in pressure.toolTip() and '7.9–16 MPa' in pressure.toolTip()
    pressure.setText('11000000')
    assert getattr(config_from_window(win), f'fluid_{side}').P_in_Pa == 11e6
    assert pressure.text() == '11000000'
    for endpoint in ('7900000', '8000000', '16000000'):
        for previous_type in (0, 2):
            combo.setCurrentIndex(previous_type)
            win.case_files.apply_user_preset({
                'line_edits': {f'le_Pin{side}': endpoint},
                'combos': {f'combo_fluid{side}': 2},
            })
            assert pressure.text() == endpoint
            assert getattr(config_from_window(win), f'fluid_{side}').P_in_Pa == float(endpoint)


@pytest.mark.parametrize('dim,unit,fluids,axis,df', [
    (0, 'K', (0, 1), 0, 0),
    (1, 'C', (1, 0), 1, 0),
    (1, 'K', (2, 0), None, 1),
    (0, 'C', (0, 0), 2, 0),
])
def test_complete_config_menu_roundtrip(tmp_path, monkeypatch, win,
                                        dim, unit, fluids, axis, df):
    from dataclasses import asdict
    from PySide6.QtWidgets import QFileDialog, QTableWidgetItem, QMessageBox
    from tm1.applications.gui.ui.window_config import config_from_window

    win._apply_shanghai_defaults()
    win.combo_dim.setCurrentIndex(dim)
    win._temp_unit = unit
    win._sync_temp_unit_labels()
    win.combo_fluidA.setCurrentIndex(fluids[0])
    win.combo_fluidB.setCurrentIndex(fluids[1])
    win.combo_df_mode.setCurrentIndex(df)
    win.combo_tpms.setCurrentIndex(0)
    win.le_L.setText('0.182')
    win.le_H.setText('0.042' if df else '0.052')
    win.le_Lz.setText('0.042' if df else '0.063')
    win.le_Nx.setText('24')
    win.le_Ny.setText('18')
    win.le_Nz.setText('13')
    win.le_TinA.setText('126.85' if unit == 'C' else '400')
    win.le_TinB.setText('46.85' if unit == 'C' else '320')
    win.le_uA.setText('1.7')
    win.le_uB.setText('12' if df else '0.17')
    win.le_PinA.setText('8200000')
    win.le_PinB.setText('230000')
    win.le_Lcell.setText('7.0')
    win.le_t.setText('0.6')
    win.le_ks.setText('18.5')
    win.combo_dirA.setCurrentIndex(4 if dim else 1)
    win.combo_dirB.setCurrentIndex(2)
    for side in ('A', 'B'):
        for port, ctr in (('in', '0.018'), ('out', '0.029')):
            for suffix, value in (('ctr', ctr), ('w', '0.012'),
                                  ('z_ctr', '0.022'), ('z_w', '0.016')):
                getattr(win, f'le_pipe{side}_{port}_{suffix}').setText(value)
    win.chk_allow_extrap.setChecked(True)
    win.combo_grid.setCurrentIndex(win.combo_grid.findData(False))
    win.chk_zones.setChecked(axis is not None)
    win.combo_zone_axis.setCurrentIndex(axis or 0)
    win._pareto_x_decision = None
    win._pareto_y_trans_inlet = 0.15
    win._pareto_y_trans_outlet = 0.18
    if axis is not None:
        rows = ([['0', '40', '6', '0.4'], ['40', '100', '7', '0.5']]
                if axis != 2 else
                [[str(y0), str(y1), str(x0), str(x1), '6.5', '0.45']
                 for y0, y1 in ((0, 35), (35, 100))
                 for x0, x1 in ((0, 60), (60, 100))])
        win._grid_nx = 2
        win.zone_table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                win.zone_table.setItem(r, c, QTableWidgetItem(value))
        if axis == 2:
            win._pareto_x_decision = np.array([6.5, 0.45] * 18)
    saved = win.case_files.capture_current_preset('test')
    captured = config_from_window(win)
    # Verify representative inputs pass existing physical validation; the
    # persistence layer itself does not impose a new physical gate.
    from copy import deepcopy
    deepcopy(captured).validate()
    before = asdict(captured)
    if before['zones']['pareto_x_decision'] is not None:
        before['zones']['pareto_x_decision'] = list(before['zones']['pareto_x_decision'])
    errors = []
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a: errors.append(a))
    path = str(tmp_path / 'complete.json')
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a: (path, ''))
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a: (path, ''))
    load_actions = {a.text(): a for a in win.btn_recent.menu().actions()}
    save_actions = {a.text(): a for a in win.btn_save.menu().actions()}
    assert '保存配置文件…' in save_actions
    assert '加载配置文件…' in load_actions
    save_actions['保存配置文件…'].trigger()
    for name in win.case_files.SESSION_LINE_EDITS:
        getattr(win, name).setText('1')
    for name in win.case_files.PRESET_COMBOS:
        combo = getattr(win, name)
        if combo.count():
            combo.setCurrentIndex((combo.currentIndex() + 1) % combo.count())
    for name in win.case_files.PRESET_CHECKS:
        getattr(win, name).toggle()
    win._grid_nx = 3
    win.zone_table.setRowCount(1)
    win._pareto_x_decision = [8.0, 0.6] * 18
    win.cache.set_result('2d', ComputeResult())
    win._undo_last = {'le_L': 'old'}
    load_actions['加载配置文件…'].trigger()
    assert not errors
    assert win.combo_dim.currentIndex() == dim
    assert win.le_pipeA_in_z_ctr.isHidden() == (dim == 0)
    assert asdict(config_from_window(win)) == before
    assert win.case_files.capture_current_preset('test') == saved
    assert not win.cache.get_result('2d')
    assert not win.cache.has_results('2d') and not win.cache.has_results('3d')
    assert win._undo_last['le_L'] == '0.182'
    assert win._user_edited_grid
    # Exercise the real Compute entry point without starting numerical work.
    from tests.python.gui_worker_support import _accept_preflight, controlled_job
    from tm1.data_types.compute_config import ComputeConfig
    job = controlled_job(win, monkeypatch)
    monkeypatch.setattr(win.single_run, 'validate_inputs', lambda: True)
    _accept_preflight(win, monkeypatch)
    monkeypatch.setattr(win.single_run, '_preflight_3d', lambda config: (True, 8, 'test'))
    win.single_run.submit()
    assert job.route == 'run.full' and job.args['gui_provenance']['mode'] == ('3d' if dim else '2d')
    assert asdict(ComputeConfig.from_dict(job.args['config'])) == before
    job.terminal('cancelled')
    from tests.python.gui_worker_support import _wait_for
    _wait_for(win.single_run.is_idle)


@pytest.mark.parametrize('shape', [1, 2])
def test_polygon_file_is_rejected_without_changing_inputs_or_results(
        tmp_path, monkeypatch, win, shape):
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    from tm1.applications.gui.ui.window_config import DOMAIN_SHAPE_NOTICE

    win._apply_shanghai_defaults()
    before = win.case_files.capture_current_preset('current')
    old = win.case_files.capture_current_preset('polygon')
    old['combos'].update(combo_shape=shape, combo_edge_inA=2)
    old['line_edits'].update(le_L='0.333', le_mesh_density='1200')
    path = tmp_path / 'polygon.json'
    original = json.dumps({'config_format': 1, 'preset': old})
    path.write_text(original)
    result = ComputeResult()
    win.cache.set_result('2d', result)
    errors = []
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(path), ''))
    monkeypatch.setattr(QMessageBox, 'critical', lambda *args: errors.append(args[2]))
    assert not win.case_files.load_config()
    assert errors == [DOMAIN_SHAPE_NOTICE]
    assert win.case_files.capture_current_preset('current') == before
    assert win.cache.get_result('2d') is result
    assert path.read_text() == original


@pytest.mark.parametrize('shape', [1, 2])
def test_polygon_session_does_not_partially_restore(win, monkeypatch, shape):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QMessageBox
    from tm1.applications.gui.ui.window_config import DOMAIN_SHAPE_NOTICE

    win._apply_shanghai_defaults()
    before = win.case_files.capture_current_preset('current')
    old = win.case_files.capture_current_preset('polygon session')
    old['combos']['combo_shape'] = shape
    old['line_edits']['le_L'] = '0.333'
    monkeypatch.setattr(win.case_files.store, 'load_session', lambda *args: old)
    callbacks, notices = [], []
    monkeypatch.setattr(QTimer, 'singleShot', lambda interval, owner, callback: callbacks.append(callback))
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: notices.append(args[2]))
    win.case_files.restore_session()
    assert win.case_files.capture_current_preset('current') == before
    assert len(callbacks) == 1
    callbacks[0]()
    assert len(notices) == 1 and DOMAIN_SHAPE_NOTICE in notices[0]
    assert '保留当前' in notices[0]


@pytest.mark.parametrize('notice', ['information', 'warning'])
@pytest.mark.parametrize('delete_before_delivery', [False, True])
def test_deferred_session_notice_follows_window_lifetime(
        tmp_path, monkeypatch, notice, delete_before_delivery):
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication, QMessageBox
    from shiboken6 import isValid
    from tm1.applications.gui.controllers import session_manager
    from tm1.applications.gui.ui.main_window import Main_Menu

    original_init = session_manager.SessionManager.__init__
    monkeypatch.setattr(session_manager.SessionManager, '__init__',
                        lambda self, parent=None: original_init(
                            self, base_dir=tmp_path, parent=parent))
    window = Main_Menu()
    assert window.case_files.store.base_dir == tmp_path
    payload = {'checks': {'chk_var_rhocp': False}}
    if notice == 'warning':
        payload = {'combos': {'combo_shape': 1}}
    monkeypatch.setattr(window.case_files.store, 'load_session', lambda *_: payload)
    messages = []
    monkeypatch.setattr(QMessageBox, notice, lambda *args: messages.append(args[1:]))
    try:
        window.case_files.restore_session()
        assert not messages  # The notification is deferred, not synchronous.
        if delete_before_delivery:
            window.close()
            window.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            assert not isValid(window)
        QApplication.processEvents()
        assert len(messages) == (0 if delete_before_delivery else 1)
    finally:
        if isValid(window):
            window.close()
            window.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_old_rectangular_file_with_unused_mesh_field_remains_loadable(
        tmp_path, monkeypatch, win):
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    win._apply_shanghai_defaults()
    old = win.case_files.capture_current_preset('rectangle')
    old['line_edits'].update(le_L='0.195', le_mesh_density='auto')
    path = tmp_path / 'rectangle.json'
    original = json.dumps({'config_format': 1, 'preset': old})
    path.write_text(original)
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(path), ''))
    errors = []
    monkeypatch.setattr(QMessageBox, 'critical', lambda *args: errors.append(args[2]))
    assert win.case_files.load_config() and not errors
    assert win.le_L.text() == '0.195'
    current = win.case_files.capture_current_preset('current')
    assert current['combos']['combo_shape'] == 0
    assert 'le_mesh_density' not in current['line_edits']
    assert not any(name.startswith('combo_edge_') for name in current['combos'])
    assert path.read_text() == original


def test_save_load_config_roundtrip(tmp_path, monkeypatch, win):
    from PySide6.QtWidgets import QFileDialog
    cfg_path = str(tmp_path / 'cfg.json')

    win.le_Lcell.setText('6.5')
    win.le_t.setText('0.45')
    assert win.combo_df_mode.count() == 2
    win.combo_df_mode.setCurrentIndex(0)
    assert win.combo_df_mode.model().item(1).isEnabled()
    win.combo_fluidB.setCurrentText('Air')
    assert win.combo_df_mode.model().item(1).isEnabled()
    win.combo_df_mode.setCurrentIndex(1)
    monkeypatch.setattr(QFileDialog, 'getSaveFileName',
                        staticmethod(lambda *a, **k: (cfg_path, 'json')))
    win.case_files.save_config()

    data = json.loads(Path(cfg_path).read_text(encoding='utf-8'))
    assert data['config_format'] == 1
    assert 'le_rho_s' not in data['preset']['line_edits']
    assert data['preset']['line_edits']['le_Lcell'] == '6.5'
    assert data['preset']['line_edits']['le_t'] == '0.45'
    assert data['preset']['combos']['combo_df_mode'] == 1

    # A complete file from the old writer can include the retired edit.
    data['preset']['line_edits']['le_rho_s'] = '8123'
    Path(cfg_path).write_text(json.dumps(data), encoding='utf-8')
    # Perturb, then load back — fields must restore.
    win.le_Lcell.setText('9.9')
    win.le_t.setText('0.9')
    win.combo_df_mode.setCurrentIndex(0)
    monkeypatch.setattr(QFileDialog, 'getOpenFileName',
                        staticmethod(lambda *a, **k: (cfg_path, 'json')))
    win.case_files.load_config()
    assert win.le_Lcell.text() == '6.5'
    assert win.le_t.text() == '0.45'
    assert win.combo_df_mode.currentData() == 'experimental'


def test_load_config_cancel_is_noop(monkeypatch, win):
    from PySide6.QtWidgets import QFileDialog
    win.le_Lcell.setText('7.0')
    monkeypatch.setattr(QFileDialog, 'getOpenFileName',
                        staticmethod(lambda *a, **k: ('', '')))
    win.case_files.load_config()
    assert win.le_Lcell.text() == '7.0'


@pytest.mark.parametrize('damage', ['missing', 'unknown', 'combo', 'unit',
                                    'rows', 'pareto', 'numeric', 'boolean', 'version'])
def test_bad_config_does_not_partially_apply(tmp_path, monkeypatch, win, damage):
    from copy import deepcopy
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    before = win.case_files.capture_current_preset('test')
    preset = deepcopy(before)
    preset['line_edits']['le_L'] = '0.333'
    payload = {'config_format': 1, 'preset': preset}
    if damage == 'missing':
        del preset['checks']['chk_allow_extrap']
    elif damage == 'unknown':
        preset['line_edits']['statusBar'] = '42'
    elif damage == 'combo':
        preset['combos']['combo_fluidA'] = 999
    elif damage == 'unit':
        preset['temp_unit'] = 'F'
    elif damage == 'rows':
        preset['zone_inputs']['rows'] = [['0']]
    elif damage == 'pareto':
        preset['zone_inputs']['pareto_x_decision'] = {'__class__': 'bad'}
    elif damage == 'numeric':
        preset['line_edits']['le_PinA'] = 'NaN'
    elif damage == 'boolean':
        preset['line_edits']['le_PinA'] = True
    else:
        payload['config_format'] = 2
    path = tmp_path / 'bad.json'
    path.write_text(json.dumps(payload))
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a: (str(path), ''))
    errors = []
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a: errors.append(a))
    accepted = ComputeResult(Q_W=123.)
    win.cache.set_result('2d', accepted)
    assert win.case_files.load_config() is False
    assert errors
    assert win.case_files.capture_current_preset('test') == before
    assert win.cache.get_result('2d') is accepted
    win.cache.clear('2d')


@pytest.mark.parametrize('checks', [None, [], 'invalid'])
def test_continuous_session_rejects_invalid_checks_without_losing_state(
        win, monkeypatch, checks):
    from copy import deepcopy
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QMessageBox

    before = win.case_files.capture_current_preset('current')
    payload = deepcopy(before)
    payload['line_edits']['le_L'] = '0.333'
    payload['combos']['combo_dim'] = 0
    payload['continuous_field'] = dict(
        n_ctrl_x=3, n_ctrl_y=3, symmetric_y=False, spline_order=2,
        L_bounds=[4., 8.], t_bounds=[.3, .6],
        x_decision=[6.] * 9 + [.4] * 9)
    payload['checks'] = checks
    monkeypatch.setattr(win.case_files.store, 'load_session', lambda *args: payload)
    callbacks, messages = [], []
    monkeypatch.setattr(QTimer, 'singleShot', lambda delay, owner, callback: callbacks.append(callback))
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: messages.append(args[2]))
    accepted = ComputeResult(Q_W=123.)
    win.cache.set_result('2d', accepted)
    win.case_files.restore_session()
    for callback in callbacks:
        callback()
    assert len(messages) == 1 and 'Invalid checks' in messages[0]
    assert win.case_files.capture_current_preset('current') == before
    assert win.cache.get_result('2d') is accepted
    win.cache.clear('2d')


def test_config_io_failures_and_cancel(tmp_path, monkeypatch, win):
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    import tm1.applications.gui.controllers.session_manager as sm_mod

    errors = []
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a: errors.append(a))
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a: ('', ''))
    assert win.case_files.save_config() is False
    assert not errors
    path = tmp_path / 'existing.json'
    path.write_text('original file')
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a: (str(path), ''))

    def fail_replace(*args):
        raise OSError('replace denied')

    monkeypatch.setattr(sm_mod.os, 'replace', fail_replace)
    assert win.case_files.save_config() is False
    assert errors and path.read_text() == 'original file'
    assert not path.with_suffix('.json.tmp').exists()
    before = win.case_files.capture_current_preset('test')
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a: (str(path), ''))
    assert win.case_files.load_config() is False  # malformed JSON
    assert win.case_files.capture_current_preset('test') == before
    path.unlink()
    assert win.case_files.load_config() is False  # missing file
    assert win.case_files.capture_current_preset('test') == before


def test_legacy_file_preserves_fields_and_reports_missing_inputs(tmp_path, monkeypatch, win):
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    payload = {'L': '0.231', 'H': '0.051', 'rho_s': '8123', 'Nx': '22',
               'Ny': '17', 'L_cell': '6.5', 't': '0.45', 'k_s': '17',
               'u_A': '2.3', 'u_B': '0.21', 'T_inA': '130', 'T_inB': '42',
               'P_inA': '120000', 'P_inB': '240000', 'tpms_type': 'Diamond',
               'df_mode': 'experimental', 'dir_A': 1, 'dir_B': 2, 'T_s_init': ''}
    for side in ('A', 'B'):
        for port in ('in', 'out'):
            payload[f'pipe{side}_{port}_ctr'] = '0.024'
            payload[f'pipe{side}_{port}_w'] = '0.012'
    path = tmp_path / 'legacy.json'
    path.write_text(json.dumps(payload))
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a: (str(path), ''))
    warnings = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: warnings.append(a))
    win._temp_unit = 'C'
    win.combo_fluidA.setCurrentIndex(2)
    untouched = (win.le_Nz.text(), win.combo_dim.currentIndex(),
                 win.le_pipeA_in_z_w.text())
    expected = win.case_files.legacy_config_preset(payload)
    assert 'le_rho_s' not in expected['line_edits']
    assert win.case_files.load_config()
    assert warnings and '不是完整工况恢复' in warnings[0][2]
    for name, value in expected['line_edits'].items():
        assert getattr(win, name).text() == value
    for name, value in expected['combos'].items():
        assert getattr(win, name).currentIndex() == value
    assert win.combo_fluidA.currentIndex() == 2 and win._temp_unit == 'C'
    assert (win.le_Nz.text(), win.combo_dim.currentIndex(),
            win.le_pipeA_in_z_w.text()) == untouched


@pytest.mark.parametrize('sides', ['A', 'B', 'AB'])
def test_legacy_velocity_import_replaces_only_its_inlet_mode(win, tmp_path, monkeypatch, sides):
    from PySide6.QtWidgets import QMessageBox
    from tm1.preprocess.api import resolve_inlet_flow_config
    from tm1.applications.gui.ui.window_config import config_from_window

    win._apply_shanghai_defaults()
    before = config_from_window(win, strict=True)
    speeds = {'A': 5.0, 'B': 0.2}
    path = tmp_path / 'legacy-velocity.json'
    path.write_text(json.dumps({f'u_{side}': speeds[side] for side in sides}))
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: None)
    assert win.case_files.load_config_path(str(path))
    cfg = resolve_inlet_flow_config(config_from_window(win, strict=True))
    for side in 'AB':
        fluid = getattr(cfg, 'fluid_' + side)
        if side in sides:
            assert fluid.mass_flow_kg_s is None
            assert fluid.u_mps == speeds[side]
        else:
            original = getattr(before, 'fluid_' + side)
            assert fluid.mass_flow_kg_s == original.mass_flow_kg_s
            assert fluid.u_mps == pytest.approx(original.u_mps, rel=1e-14)


@pytest.mark.parametrize('name', [
    'Shanghai (3D Gyroid)', 'Shanghai (2D Gyroid)',
])
@pytest.mark.parametrize('unit', ['K', 'C'])
def test_shanghai_preset_restores_ports_and_valid_grid(win, name, unit):
    from dataclasses import asdict
    from tm1.data_types.compute_config import bc_to_dict
    from tm1.physical_models.grid import build_port_wall_grid
    from tests.python.test_sco2_nu_modes import SYNTHETIC
    from tm1.applications.gui.ui.window_config import config_from_window

    win._temp_unit = unit
    win._sync_temp_unit_labels()
    win.combo_fluidA.setCurrentIndex(2)
    win.combo_fluidB.setCurrentIndex(0)
    win.combo_dirA.setCurrentIndex(1)
    win.combo_dirB.setCurrentIndex(2)
    win.chk_zones.setChecked(True)
    win.combo_zone_axis.setCurrentIndex(2)
    win._pareto_x_decision = [6.0, 0.4] * 18
    win.case_files.set_sco2_nu_parameters(asdict(SYNTHETIC))
    win.combo_sco2_nu_mode.setCurrentIndex(1)
    win.chk_allow_extrap.setChecked(False)
    # Loading after a smaller case must not retain its 30 mm Z openings.
    win.le_Lz.setText('0.03')
    for side in ('A', 'B'):
        for end in ('in', 'out'):
            getattr(win, f'le_pipe{side}_{end}_z_ctr').setText('0.015')
            getattr(win, f'le_pipe{side}_{end}_z_w').setText('0.03')
    win.combo_df_mode.setCurrentIndex(0)
    win.case_files.load_named_preset(name)
    cfg = config_from_window(win)
    assert cfg.df_mode == 'experimental'
    assert (cfg.fluid_A.type, cfg.fluid_B.type) == ('air', 'water')
    assert (cfg.bc_A.dir, cfg.bc_B.dir) == (0, 3)
    assert (cfg.fluid_A.u_mps, cfg.fluid_A.T_in_K, cfg.fluid_A.P_in_Pa) == pytest.approx(
        (22.058558981502337, 148.9083382933427 + 273.15, 91037.40144727773 + 101325), rel=1e-14)
    assert (cfg.fluid_B.u_mps, cfg.fluid_B.T_in_K, cfg.fluid_B.P_in_Pa) == pytest.approx(
        (0.13366189204916, 26.88908245097393 + 273.15, 647.6013955892486 + 101325), rel=1e-14)
    for side, measured_flow in (('A', 1057 * 1.292 / 60000),
                                ('B', 5193 * 999.102 / 60000000)):
        target = getattr(cfg, 'fluid_' + side).mass_flow_kg_s
        if cfg.is_3d:
            assert target == pytest.approx(measured_flow, rel=1e-14)
        else:
            assert target is None
    assert win._temp_unit == unit
    assert cfg.sco2_nu.mode == 'cfd_smooth' and win._sco2_nu_parameters == {}
    assert not cfg.zones.enabled and cfg.zones.grid is None
    assert win._pareto_x_decision is None and win.combo_zone_axis.currentIndex() == 0
    assert cfg.extrap.allow
    assert win.case_files.active_preset_name == name
    for side in ('A', 'B'):
        for end in ('in', 'out'):
            assert getattr(win, f'le_pipe{side}_{end}_z_ctr').text() == '0.021'
            assert getattr(win, f'le_pipe{side}_{end}_z_w').text() == '0.042'
    geom, solver = cfg.geometry, cfg.solver
    lengths = (geom.L_dom_m, geom.H_dom_m)
    counts = (solver.Nx, solver.Ny)
    if cfg.is_3d:
        lengths += (geom.Lz_m,)
        counts += (solver.Nz,)
    ports = [bc_to_dict(getattr(cfg, f'bc_{side}'), *lengths[:2],
                        side=side, with_z=cfg.is_3d)
             for side in ('A', 'B')]
    grid = build_port_wall_grid(lengths, counts, ports)
    assert tuple(len(widths) for widths in grid) == counts


@pytest.mark.parametrize('name', ['Shanghai (3D Gyroid)', 'Shanghai (2D Gyroid)'])
def test_shanghai_recorded_inputs_survive_units_and_saved_preset(win, name, tmp_path):
    from dataclasses import replace
    from tm1.preprocess.api import prepare_inlet_mass_capacities, resolve_inlet_flow_config
    from tm1.applications.gui.ui.window_config import config_from_window

    win._temp_unit = 'K'
    win.case_files.load_named_preset(name)
    expected = (148.9083382933427 + 273.15, 26.88908245097393 + 273.15)
    for _ in range(4):
        win._toggle_temp_unit()
        cfg = config_from_window(win)
        assert (cfg.fluid_A.T_in_K, cfg.fluid_B.T_in_K) == pytest.approx(expected, rel=0, abs=1e-12)
    path = tmp_path / 'recorded-case.json'
    path.write_text(json.dumps(win.case_files.capture_current_preset('recorded case 8')))
    win.le_TinA.setText('350')
    win.le_mass_flowA.setText('0.01')
    win.case_files.apply_user_preset(json.loads(path.read_text()))
    cfg = config_from_window(win)
    assert (cfg.fluid_A.T_in_K, cfg.fluid_B.T_in_K) == pytest.approx(expected, rel=0, abs=1e-12)
    # The 2D velocity preset represents the same inlet at the specimen depth.
    cfg = replace(cfg, geometry=replace(cfg.geometry, Lz_m=.042))
    resolved = resolve_inlet_flow_config(cfg)
    capacities = prepare_inlet_mass_capacities(cfg)
    for side, measured_flow in (('A', 1057 * 1.292 / 60000),
                                ('B', 5193 * 999.102 / 60000000)):
        speed = getattr(resolved, 'fluid_' + side).u_mps
        assert speed * capacities[side] == pytest.approx(measured_flow, rel=1e-12)


def test_diamond_remains_available_without_a_shanghai_experiment_preset(win):
    from tm1.applications.gui.ui.window_config import config_from_window

    assert win.case_files.BUILTIN_PRESETS == ['Shanghai (3D Gyroid)', 'Shanghai (2D Gyroid)']
    win._apply_shanghai_defaults()
    win.combo_tpms.setCurrentIndex(win.combo_tpms.findText('Diamond'))
    for side, speed in (('A', '20'), ('B', '.133')):
        getattr(win, 'combo_inlet_mode' + side).setCurrentIndex(0)
        getattr(win, 'le_u' + side).setText(speed)
    saved = win.case_files.capture_current_preset('Shanghai (3D Diamond)')
    win._apply_shanghai_defaults()
    win.case_files.apply_user_preset(saved)
    cfg = config_from_window(win)
    assert cfg.geometry.tpms == 'Diamond'
    assert cfg.fluid_A.mass_flow_kg_s is None and cfg.fluid_A.u_mps == 20


@pytest.mark.parametrize('route', ['preset', 'session'])
@pytest.mark.parametrize('saved_mode', [None, 0, 1])
def test_saved_df_choice_is_preserved(win, monkeypatch, route, saved_mode):
    payload = {'combos': {} if saved_mode is None else {'combo_df_mode': saved_mode}}
    win.combo_df_mode.setCurrentIndex(1)
    if route == 'preset':
        win.case_files.apply_user_preset(payload)
    else:
        monkeypatch.setattr(win.case_files.store, 'load_session', lambda *args: payload)
        win.case_files.restore_session()
    assert win.combo_df_mode.currentIndex() == (saved_mode or 0)


def test_partial_preset_allowlist_and_session_preserves_saved_case(win):
    win._apply_shanghai_defaults()
    load_caption = win.btn_recent.text()
    win.case_files.apply_user_preset({'line_edits': {'le_L': '0.22', 'btn_recent': '123'},
                            'combos': {'combo_fluidA': 1}, 'temp_unit': 'C'})
    assert win.btn_recent.text() == load_caption
    assert win.le_L.text() == '0.22'
    win.le_Nx.setText('31')
    win.le_TinA.setText('70')
    assert win.case_files.save_session()
    win.combo_fluidA.setCurrentIndex(0)  # construction-time Air default
    win._apply_shanghai_defaults()
    win.combo_fluidB.setCurrentIndex(0)
    win.case_files.restore_session()
    assert win._temp_unit == 'K'
    assert win.le_Nx.text() == '31'
    assert float(win.le_TinA.text()) == pytest.approx(343.15)
    assert win.combo_grid.currentData() is False
    assert win.combo_fluidA.currentIndex() == 1
    assert win.combo_fluidB.currentIndex() == 1


@pytest.mark.parametrize('unit', ['K', 'C'])
def test_session_restores_complete_physical_case_in_kelvin(win, monkeypatch, unit):
    from dataclasses import asdict
    from tm1.applications.gui.ui.window_config import config_from_window

    win._apply_shanghai_defaults()
    win._temp_unit = unit
    win._sync_temp_unit_labels()
    win.combo_fluidA.setCurrentIndex(2)
    win.combo_fluidB.setCurrentIndex(0)
    win.combo_dirA.setCurrentIndex(1)
    win.combo_dirB.setCurrentIndex(2)
    win.combo_df_mode.setCurrentIndex(0)
    win.combo_grid.setCurrentIndex(win.combo_grid.findData(False))
    edits = {'le_L': '.06', 'le_H': '.03', 'le_Lz': '.03',
             'le_Nx': '30', 'le_Ny': '18', 'le_Nz': '10',
             'le_uA': '1.7', 'le_PinA': '12000000',
             'le_uB': '7.5', 'le_PinB': '201325',
             'le_TinA': '86.85' if unit == 'C' else '360',
             'le_TinB': '26.85' if unit == 'C' else '300'}
    for side, centre, width in (('A', '.015', '.020'), ('B', '.030', '.030')):
        for end in ('in', 'out'):
            for suffix, value in (('ctr', centre), ('w', width),
                                  ('z_ctr', '.01'), ('z_w', '.02')):
                edits[f'le_pipe{side}_{end}_{suffix}'] = value
    for name, value in edits.items():
        getattr(win, name).setText(value)
    # Include a repeating-decimal °F inlet so close/reopen checks exact equality.
    win.le_TinB.setText('70 F')
    win.le_TinB.editingFinished.emit()
    before = asdict(config_from_window(win))
    before['flags']['temp_unit'] = 'K'
    saved = {}
    monkeypatch.setattr(win.case_files.store, 'save_session', lambda payload, ws: saved.update(payload) or True)
    assert win.case_files.save_session()
    win._apply_shanghai_defaults()
    win.cache.set_result('2d', ComputeResult())
    monkeypatch.setattr(win.case_files.store, 'load_session', lambda ws: saved)
    win.case_files.restore_session()
    assert win._temp_unit == 'K'
    assert asdict(config_from_window(win)) == before
    assert not win.cache.get_result('2d')
    assert saved['temp_unit'] == unit  # loading did not rewrite the source payload


def test_partial_celsius_session_does_not_convert_missing_kelvin_field(win, monkeypatch):
    win._temp_unit = 'K'
    win._apply_shanghai_defaults()
    untouched = win.le_TinB.text()
    old = {'temp_unit': 'C', 'line_edits': {'le_TinA': '70'}, 'combos': {}}
    monkeypatch.setattr(win.case_files.store, 'load_session', lambda ws: old)
    win.case_files.restore_session()
    assert float(win.le_TinA.text()) == pytest.approx(343.15)
    assert float(win.le_TinB.text()) == float(untouched)


def test_workspaces_restore_their_own_zone_table_and_pareto_state(win, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QTableWidgetItem

    monkeypatch.setattr(win.case_files.store, '_base', tmp_path)
    monkeypatch.setattr(win.case_files, 'active_workspace', 'A')
    win._temp_unit = 'K'
    win._apply_shanghai_defaults()
    win.combo_df_mode.setCurrentIndex(0)
    win.combo_zone_axis.setCurrentIndex(2)
    win.chk_zones.setChecked(True)
    win._grid_nx = 2
    rows_a = [[str(y0), str(y1), str(x0), str(x1), '6.5', '0.45']
              for y0, y1 in ((0, 40), (40, 100))
              for x0, x1 in ((0, 60), (60, 100))]
    win.zone_table.setRowCount(len(rows_a))
    for r, row in enumerate(rows_a):
        for c, value in enumerate(row):
            win.zone_table.setItem(r, c, QTableWidgetItem(value))
    win._pareto_x_decision = [6.5, .45] * 18
    win._pareto_y_trans_inlet, win._pareto_y_trans_outlet = .15, .18
    saved_a = win.case_files.capture_current_preset('A')
    win.case_files.switch_workspace('B')
    win.combo_df_mode.setCurrentIndex(0)
    win.combo_dim.setCurrentIndex(0)
    win.combo_zone_axis.setCurrentIndex(1)
    win.chk_zones.setChecked(True)
    win._zone_init_1d(2)
    win.zone_table.item(0, 2).setText('8.0')
    saved_b = win.case_files.capture_current_preset('B')

    win.case_files.switch_workspace('A')
    restored_a = win.case_files.capture_current_preset('A')
    assert restored_a['zone_inputs'] == saved_a['zone_inputs']
    assert restored_a['combos']['combo_zone_axis'] == 2
    assert restored_a['checks']['chk_zones']
    on_disk = json.loads(win.case_files.store.session_path('A').read_text())
    assert on_disk['zone_inputs'] == saved_a['zone_inputs']
    win.case_files.switch_workspace('B')
    restored_b = win.case_files.capture_current_preset('B')
    assert restored_b['zone_inputs'] == saved_b['zone_inputs']
    assert restored_b['combos']['combo_zone_axis'] == 1
    assert restored_b['checks']['chk_zones']


def test_legacy_session_without_zone_data_disables_and_clears_stale_zones(win, monkeypatch):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QMessageBox

    win._apply_shanghai_defaults()
    win.combo_zone_axis.setCurrentIndex(2)
    win.chk_zones.setChecked(True)
    win._pareto_x_decision = [8.0, .5] * 18
    old = win.case_files.capture_current_preset('old session')
    old.pop('zone_inputs')
    old['combos'].pop('combo_zone_axis')
    callbacks, messages = [], []
    monkeypatch.setattr(win.case_files.store, 'load_session', lambda ws: old)
    monkeypatch.setattr(QTimer, 'singleShot', lambda interval, owner, callback: callbacks.append(callback))
    monkeypatch.setattr(QMessageBox, 'information', lambda *args: messages.append(args[2]))
    win.case_files.restore_session()
    assert not win.chk_zones.isChecked() and win.zone_table.rowCount() == 0
    assert win._pareto_x_decision is None
    assert win.combo_zone_axis.currentIndex() == 0 and win._grid_nx == 2
    assert old['checks']['chk_zones'] and 'zone_inputs' not in old
    for callback in callbacks:
        callback()
    assert len(messages) == 1 and '旧会话未保存分区数据' in messages[0]


@pytest.mark.parametrize('route', ['preset', 'recent', 'link'])
def test_shared_preset_callers_restore_new_inputs(monkeypatch, win, route):
    from types import SimpleNamespace
    from PySide6.QtWidgets import QInputDialog
    import tm1.applications.gui.ui.run_history as history

    win.chk_allow_extrap.setChecked(True)
    win.combo_zone_axis.setCurrentIndex(1)
    win.chk_zones.setChecked(True)
    win._zone_init_1d(2)
    saved = win.case_files.capture_current_preset('test')
    tokens = []
    monkeypatch.setattr(history, 'QApplication', SimpleNamespace(
        clipboard=lambda: SimpleNamespace(setText=tokens.append)))
    win.history.copy_reproducible_link()
    win.chk_allow_extrap.setChecked(False)
    win.combo_zone_axis.setCurrentIndex(2)
    if route == 'preset':
        win.history.load_user_preset(saved)
    elif route == 'recent':
        win.history.load_recent_run({'preset': saved, 'ts': 'test'})
    else:
        monkeypatch.setattr(QInputDialog, 'getText', lambda *a: (tokens[0], True))
        win.history.load_reproducible_link()
    assert win.case_files.capture_current_preset('test') == saved


def test_export_results_no_data_shows_dialog(monkeypatch, win):
    """Without results the export path must short-circuit on the info
    dialog — not crash, not write a file."""
    from PySide6.QtWidgets import QMessageBox
    hits = []
    monkeypatch.setattr(QMessageBox, 'information',
                        staticmethod(lambda *a, **k: hits.append(a)))
    # Fresh module-scoped window: no compute has run, so both the 2D
    # cache and _result_3d are empty by construction.
    win.result_export.export_results()
    assert hits, 'expected the No Results dialog'


def test_export_results_writes_2d_values(tmp_path, monkeypatch, export_window):
    from PySide6.QtWidgets import QFileDialog

    out = tmp_path / 'results.csv'
    # Explicitly absent status must remain unknown in the exported file.
    export_window.cache.set_result('2d', ComputeResult(
        Q_W=123.5, dP_A_Pa=45., dP_B_Pa=6., converged=None,
        warnings=None, extrap_reasons=None, metadata=None,
        fields={'Ta': np.array([[300., 301.], [302., 303.]]), 'L': .2, 'H': .1}))
    monkeypatch.setattr(
        QFileDialog, 'getSaveFileName',
        staticmethod(lambda *a, **k: (str(out), 'CSV')),
    )

    export_window.result_export.export_results()

    with out.open(encoding='utf-8', newline='') as stream:
        records = list(csv.reader(stream))
    assert records[:11] == [
        ['Parameter', 'Value'], ['Q [W/m]', '123.5000'],
        ['dP_A [Pa]', '45.00'], ['dP_B [Pa]', '6.00'],
        ['Ta_min [K]', '300.00'], ['Ta_max [K]', '303.00'],
        ['Grid Nx', '2'], ['Grid Ny', '2'],
        ['Lx [m]', '0.200000'], ['Ly [m]', '0.100000'],
        ['converged', 'unknown'],
    ]
    rows = dict(records)
    for key in ('converged', 'envelope_valid', 'outer_converged',
                'warnings', 'extrap_reasons'):
        assert rows[key] == 'unknown'


def test_export_results_writes_3d_values_and_fields(tmp_path, monkeypatch, win):
    from PySide6.QtWidgets import QFileDialog
    from tm1.data_types.compute_result import ComputeResult

    out = tmp_path / 'results.csv'
    field = np.arange(24.0).reshape(2, 3, 4)
    expected = {name: field + offset for offset, name in enumerate(
        ('Ta', 'Tb', 'Ts', 'ucA', 'vcA', 'wcA', 'ucB', 'vcB', 'wcB', 'vmag_A', 'vmag_B'))}
    expected.update(P_fA=101325. + field, P_fB=202650. + field,
                    L_mm=4. + field / 10., t_mm=.3 + field / 100.,
                    dx=np.array([.05, .15]), dy=np.array([.01, .03, .06]),
                    dz=np.array([.005, .01, .015, .02]))
    win.cache.set_result('3d', ComputeResult(Q_W=321.0, dP_A_Pa=54.0, dP_B_Pa=7.0,
        fields={**expected, 'Lx': .2, 'Ly': .1, 'Lz': .05}))
    monkeypatch.setattr(
        QFileDialog, 'getSaveFileName',
        staticmethod(lambda *a, **k: (str(out), 'CSV')),
    )

    win.result_export.export_results()

    with out.open(encoding='utf-8', newline='') as stream:
        records = list(csv.reader(stream))
    assert records[:15] == [
        ['Parameter', 'Value'], ['Q [W]', '321.0000'],
        ['dP_A [Pa]', '54.00'], ['dP_B [Pa]', '7.00'],
        ['T_inA [K]', '0.00'], ['u_A [m/s]', '0.0000'],
        ['Ta_min [K]', '0.00'], ['Ta_max [K]', '23.00'],
        ['Grid Nx', '2'], ['Grid Ny', '3'], ['Grid Nz', '4'],
        ['Lx [m]', '0.200000'], ['Ly [m]', '0.100000'], ['Lz [m]', '0.050000'],
        ['converged', 'true'],
    ]
    with np.load(tmp_path / 'results_fields.npz', allow_pickle=False) as fields:
        for name, values in expected.items():
            np.testing.assert_array_equal(fields[name], values, err_msg=name)
        np.testing.assert_array_equal(fields['vmag'], expected['vmag_A'])
        np.testing.assert_array_equal(fields['P_kPa'], expected['P_fA'] / 1000.)
        assert all(fields[name].dtype.kind != 'O' for name in fields.files)
        assert fields['converged'].item() == 'true'
        assert fields['warnings'].item() == '[]'
        assert fields['extrap_reasons'].item() == '[]'
        assert fields['envelope_valid'].item() == 'unknown'
        assert fields['outer_converged'].item() == 'unknown'


def test_export_failure_preserves_old_pair_and_memory_then_retries(tmp_path, monkeypatch, win):
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    from tm1.data_types.compute_result import ComputeResult
    csv_path = tmp_path / 'result.csv'
    npz_path = tmp_path / 'result_fields.npz'
    csv_path.write_text('previous successful CSV')
    npz_path.write_bytes(b'previous successful NPZ')
    result = ComputeResult(Q_W=321., fields={'Ta': np.ones((2, 2, 2))},
                           metadata={'source_result_id': 'next-run'})
    win.cache.set_result('3d', result)
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a: (str(csv_path), 'CSV'))
    errors = []
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a: errors.append(a[-1]))
    original = np.savez_compressed

    def fail(path, **kwargs):
        from pathlib import Path
        Path(path).write_bytes(b'partial NPZ')
        raise OSError('simulated full disk at NPZ write')

    monkeypatch.setattr(np, 'savez_compressed', fail)
    win.result_export.export_results()
    assert errors and 'full disk' in errors[-1]
    assert csv_path.read_text() == 'previous successful CSV'
    assert npz_path.read_bytes() == b'previous successful NPZ'
    assert win.cache.get_result('3d') is result
    monkeypatch.setattr(np, 'savez_compressed', original)
    win.result_export.export_results()
    assert 'next-run' in csv_path.read_text()
    with np.load(npz_path, allow_pickle=False) as fields:
        assert 'next-run' in fields['metadata'].item()
    assert sorted(p.name for p in tmp_path.iterdir()) == ['result.csv', 'result_fields.npz']


@pytest.mark.parametrize('converged,envelope,outer', [
    (True, True, True), (False, True, True), (True, False, True),
    (True, True, False),
])
def test_result_status_survives_notification_and_mode_switch(
        tmp_path, monkeypatch, win, converged, envelope, outer):
    import csv
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    from tm1.data_types.compute_result import ComputeResult
    from tm1.applications.gui.ui.plot_2d_results import finalize_plots

    notices, errors = [], []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: notices.append(a))
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a: errors.append(a))
    # These are existing-carrier messages, not proof of Nu source collection.
    warnings = ['经验外推, "边界"\n第二行', '另一条警告']
    reasons = ['L 超出范围,\n请核对', 'Re 外推']
    for index, mode in enumerate(('2d', '3d', '2d')):
        field = np.arange(8.0).reshape((2, 4) if mode == '2d' else (2, 2, 2)) + 300
        result = ComputeResult(
            Q_W=123 + index, dP_A_Pa=45, dP_B_Pa=6,
            converged=converged, warnings=warnings.copy(),
            extrap_reasons=reasons.copy(),
            diagnostics={'mode': mode, 'envelope_valid': envelope,
                         'convergence_detail': {'outer_converged': outer}},
            metadata={
                'source': {'name': f'accepted-{index}'},
                'darcy_forchheimer': {'mode': 'cfd_smooth'},
                'model_refs': [{'name': 'darcy_forchheimer', 'version': 'cfd_full_core_3cell_fixed_v2'}],
            },
            residuals={'Q_A': 10., 'Q_B': -9., 'Q_net': 1.,
                       'energy_imbalance_rel': .1},
            fields={key: field for key in
                    ('Ta', 'Tb', 'Ts', 'ucA', 'vcA', 'ucB', 'vcB', 'P_fA',
                     'P_fB', 'vmag_A')},
        )
        result.fields.update(N_x=2, N_y=4, L=0.2, H=0.1, dir_A=0, dir_B=2,
                             dx_arr=np.full(2, 0.1), dy_arr=np.full(4, 0.025))
        win.results.publish(result)
        expected_warnings = result.warnings.copy()
        if mode == '2d':
            finalize_plots(win)
            assert win.cache.get_result().warnings == expected_warnings
            assert not notices, 'completed solves must not wait for a warning popup'
            assert win.results.summary()['converged'] == converged
            assert win.cache.get_result('2d').warnings == expected_warnings
            # Result owns copies; a later notification/draft must not replace it.
            result.warnings.clear()
            result.extrap_reasons.clear()
            result.Q_W, result.dP_A_Pa, result.dP_B_Pa = -1., -2., -3.
            result.converged = not converged
            result.fields.update(Ta=np.full_like(field, -1.), L=9., H=8.)
            result.metadata['source']['name'] = 'changed-after-publication'
            result.diagnostics['envelope_valid'] = not envelope
            result.diagnostics['convergence_detail']['outer_converged'] = not outer
            result.residuals.update(Q_A=-100., Q_B=-200., Q_net=-300.,
                                    energy_imbalance_rel=99.)
            cached = win.cache.get_result('2d')
            assert cached.fields['Ta'] is field  # Preserve arrays, not the input mapping.
            for key, expected in (('Q_A', 10.), ('Q_B', -9.), ('Q_net', 1.),
                                  ('energy_imbalance_rel', .1)):
                assert cached.residuals[key] == expected
            assert win.results.summary()['Q_A'] == 10.
            assert win.results.summary()['closure_rel'] == .1
        out = tmp_path / f'{index}.csv'
        monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a: (str(out), ''))
        win.result_export.export_results()
        assert not errors
        with out.open(encoding='utf-8', newline='') as stream:
            rows = dict(csv.reader(stream))
        q_unit = 'W' if mode == '3d' else 'W/m'
        assert rows[f'Q [{q_unit}]'] == f'{123 + index:.4f}'
        assert rows['dP_A [Pa]'] == '45.00'
        assert rows['dP_B [Pa]'] == '6.00'
        assert rows['Ta_min [K]'] == '300.00'
        assert rows['Ta_max [K]'] == '307.00'
        assert json.loads(rows['metadata']) == {
            'source': {'name': f'accepted-{index}'},
            'darcy_forchheimer': {'mode': 'cfd_smooth'},
            'model_refs': [{'name': 'darcy_forchheimer', 'version': 'cfd_full_core_3cell_fixed_v2'}],
        }
        for key, value in (('converged', converged), ('envelope_valid', envelope),
                           ('outer_converged', outer), ('warnings', expected_warnings),
                           ('extrap_reasons', reasons)):
            assert json.loads(rows[key]) == value
        npz = tmp_path / f'{index}_fields.npz'
        if mode == '3d':
            with np.load(npz, allow_pickle=False) as saved:
                for key in saved.files:
                    assert saved[key].dtype.kind != 'O'
                for key in ('converged', 'envelope_valid', 'outer_converged',
                            'warnings', 'extrap_reasons'):
                    assert saved[key].item() == rows[key]
                np.testing.assert_array_equal(saved['vmag'], field)
                np.testing.assert_array_equal(saved['P_kPa'], field / 1000)
        else:
            assert not npz.exists()
            assert rows['Lx [m]'] == '0.200000'
            assert rows['Ly [m]'] == '0.100000'


def test_current_nu_button_explicit_selection_and_saved_parameter_restore(win):
    from dataclasses import asdict
    from tm1.physical_models.nu_correlations import sco2_effective_nu_config
    from tests.python.test_sco2_nu_modes import SYNTHETIC
    from tm1.applications.gui.ui.window_config import config_from_window

    win._apply_shanghai_defaults()
    assert config_from_window(win).sco2_nu.mode == 'cfd_smooth'
    win.case_files.set_sco2_nu_parameters(asdict(SYNTHETIC))
    win.combo_sco2_nu_mode.setCurrentIndex(1)
    previous = win.case_files.capture_current_preset('explicit previous parameters')
    df_mode = win.combo_df_mode.currentData()
    win.btn_sco2_nu_current.click()
    assert config_from_window(win).sco2_nu == sco2_effective_nu_config()
    assert win.combo_df_mode.currentData() == df_mode
    assert '2.4824' in win.lbl_sco2_nu_parameters.text()
    assert '4.1064' in win.lbl_sco2_nu_parameters.text()
    current = win.case_files.capture_current_preset('current parameters')
    win.case_files.apply_user_preset(previous)
    assert config_from_window(win).sco2_nu == SYNTHETIC
    win.case_files.apply_user_preset(current)
    assert config_from_window(win).sco2_nu == sco2_effective_nu_config()


@pytest.mark.parametrize('nu_mode,df_mode', [(0,0),(0,1),(1,0),(1,1)])
def test_nu_parameters_import_save_load_snapshot(win, monkeypatch, tmp_path, nu_mode, df_mode):
    from dataclasses import asdict
    from PySide6.QtWidgets import QFileDialog
    from tests.python.test_sco2_nu_modes import SYNTHETIC
    from tm1.applications.gui.ui.window_config import config_from_window
    win._apply_shanghai_defaults()
    parameter_file = tmp_path / 'synthetic.json'
    parameter_file.write_text(json.dumps(asdict(SYNTHETIC)))
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a: (str(parameter_file), ''))
    assert win.case_files.load_sco2_nu_parameters()
    parameter_file.unlink()  # Resolved contents, not an external-file dependency.
    win.combo_sco2_nu_mode.setCurrentIndex(nu_mode)
    win.combo_df_mode.setCurrentIndex(df_mode)
    original = config_from_window(win)
    output = tmp_path / 'saved.json'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a: (str(output), ''))
    assert win.case_files.save_config()
    win.case_files.set_sco2_nu_parameters({})
    win.combo_sco2_nu_mode.setCurrentIndex(0)
    win.combo_df_mode.setCurrentIndex(0)
    assert original.sco2_nu.alpha_D == .8
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a: (str(output), ''))
    assert win.case_files.load_config()
    assert config_from_window(win) == original
    old = win.case_files.capture_current_preset('old')
    del old['sco2_nu_parameters']
    del old['combos']['combo_sco2_nu_mode']
    win.case_files.apply_user_preset(old)
    assert config_from_window(win).sco2_nu.mode == 'cfd_smooth'
    assert config_from_window(win).sco2_nu.alpha_D is None


@pytest.mark.parametrize('missing_inlet_flags', [False, True])
def test_saved_older_solver_settings_upgrade_once_and_save_current_values(
        win, tmp_path, monkeypatch, missing_inlet_flags):
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    from tm1.applications.gui.ui.window_config import config_from_window

    win._apply_shanghai_defaults()
    win.combo_dim.setCurrentIndex(0)
    old = win.case_files.capture_current_preset('older inlet settings')
    old['combos'].pop('combo_grid')
    old['checks'].update(chk_port_wall_refine=False, chk_wall_refine_3d=True,
                         chk_var_rhocp=False)
    for side in ('A', 'B'):
        key = f'chk_uniform_inlet{side}_2d'
        if missing_inlet_flags:
            old['checks'].pop(key)
        else:
            old['checks'][key] = False
    path = tmp_path / 'input.json'
    original = json.dumps({'config_format': 1, 'preset': old})
    path.write_text(original)
    notices, errors = [], []
    monkeypatch.setattr(QMessageBox, 'information', lambda *args: notices.append(args[2]))
    monkeypatch.setattr(QMessageBox, 'critical', lambda *args: errors.append(args))
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(path), ''))
    assert win.case_files.load_config()
    assert not errors and len(notices) == 1
    assert all(part in notices[0] for part in ('流体 A', '流体 B', '六壁面', '局部密度'))
    assert path.read_text() == original
    config = config_from_window(win)
    assert config.bc_A.uniform_inlet_2d and config.bc_B.uniform_inlet_2d
    assert config.flags.variable_rho_cp
    assert not config.flags.port_wall_refine
    new_path = tmp_path / 'current.json'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *args: (str(new_path), ''))
    assert win.case_files.save_config()
    current = json.loads(new_path.read_text())['preset']
    assert all(current['checks'][key] == value for key, value in win.case_files.FIXED_SOLVER_CHECKS.items())
    assert 'chk_port_wall_refine' not in current['checks']
    assert 'chk_wall_refine_3d' not in current['checks']
    assert current['combos']['combo_grid'] == win.combo_grid.findData(False)
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(new_path), ''))
    assert win.case_files.load_config()
    assert len(notices) == 1


def test_session_restore_reports_solver_update_and_resave_removes_repeat(win, monkeypatch):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QMessageBox
    from tm1.applications.gui.ui.window_config import config_from_window

    win._apply_shanghai_defaults()
    old = win.case_files.capture_current_preset('previous session')
    old['checks']['chk_var_rhocp'] = False
    old['checks']['chk_uniform_inletB_2d'] = False
    monkeypatch.setattr(win.case_files.store, 'load_session', lambda *args: old)
    callbacks = []
    monkeypatch.setattr(QTimer, 'singleShot', lambda interval, owner, callback: callbacks.append((interval, callback)))
    messages = []
    monkeypatch.setattr(QMessageBox, 'information', lambda *args: messages.append(args[2]))
    win.case_files.restore_session()
    for interval, callback in callbacks:
        if interval == 0:
            callback()
    assert len(messages) == 1 and '局部密度热输运' in messages[0]
    assert '流体 B' in messages[0]
    config = config_from_window(win)
    assert config.flags.variable_rho_cp and config.bc_B.uniform_inlet_2d
    saved = []
    monkeypatch.setattr(win.case_files.store, 'save_session', lambda payload, *args: saved.append(payload) or True)
    assert win.case_files.save_session()
    assert win.case_files.solver_settings_notice(saved[0]) == ''


def _drop_json(window, path):
    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path))])
    event = QDropEvent(QPointF(0, 0), Qt.DropAction.CopyAction, mime,
                       Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    window.dropEvent(event)
    return event.isAccepted()


@pytest.mark.parametrize('file_format', ['current', 'preset', 'library', 'flat'])
@pytest.mark.parametrize('entry', ['menu', 'drop'])
def test_current_and_old_configs_use_the_same_import_path(
        tmp_path, monkeypatch, win, file_format, entry):
    from tm1.applications.gui.ui import case_files
    win._apply_shanghai_defaults()
    win.le_uA.setText('20.0')
    path = tmp_path / 'config.json'
    monkeypatch.setattr(case_files.QFileDialog, 'getSaveFileName',
                        lambda *a: (str(path), ''))
    assert win.case_files.save_config()
    payload = json.loads(path.read_text())
    if file_format == 'preset':
        payload = payload['preset']
    elif file_format == 'library':
        payload = {'presets': [payload['preset']]}
    elif file_format == 'flat':
        payload = {'u_A': '20.0'}
    path.write_text(json.dumps(payload))
    win.le_uA.setText('99')
    warnings = []
    monkeypatch.setattr(case_files.QMessageBox, 'warning',
                        lambda *a: warnings.append(a))
    monkeypatch.setattr(case_files.QMessageBox, 'critical',
                        lambda *a: pytest.fail(str(a)))
    monkeypatch.setattr(case_files.QFileDialog, 'getOpenFileName',
                        lambda *a: (str(path), ''))
    assert win.case_files.load_config() if entry == 'menu' else _drop_json(win, path)
    assert win.le_uA.text() == '20.0'
    assert bool(warnings) == (file_format == 'flat')


@pytest.mark.parametrize('entry', ['menu', 'drop'])
def test_both_import_entries_reject_unknown_format_without_changing_input(
        tmp_path, monkeypatch, win, entry):
    from tm1.applications.gui.ui import case_files
    path = tmp_path / 'bad.json'
    path.write_text(json.dumps({'config_format': 999, 'preset':
                                {'line_edits': {'le_uA': '1'}}}))
    win.le_uA.setText('99')
    errors = []
    monkeypatch.setattr(case_files.QMessageBox, 'critical', lambda *a: errors.append(a))
    monkeypatch.setattr(case_files.QFileDialog, 'getOpenFileName',
                        lambda *a: (str(path), ''))
    result = win.case_files.load_config() if entry == 'menu' else _drop_json(win, path)
    assert not result and win.le_uA.text() == '99'
    assert len(errors) == 1 and 'Unsupported configuration format' in errors[0][2]


def _study_front(X, F):
    return dict(status='completed', reason=None, method='qlognehvi',
        history=[dict(index=i, x_decision=list(x), status='completed',
                      objectives=dict(heat_gain_percent=-f[0], pressure_ratio=f[1]))
                 for i, (x, f) in enumerate(zip(X, F))], pareto_indices=list(range(len(X))),
        n_evaluated=len(X), n_usable=len(X))


def test_pareto_figure_copy_export_survives_field_result_then_clears_on_empty(
        tmp_path, monkeypatch, win):
    from PySide6.QtGui import QGuiApplication
    from tm1.applications.gui.ui import result_export
    front = _study_front([[.5, .6], [.3, .7]], [[-8., .8], [-9., 1.1]])
    win.cache.clear()
    win.btn_export.setEnabled(False)
    win.optimization.show_pareto(front)
    monkeypatch.setattr(win.workbench, 'active_tab', 'pareto')
    win.result_export.refresh_export_button()
    menu_actions = {action.text(): action for action in win.btn_export.menu().actions()}
    try:
        for state in ('pareto', 'preset-load', 'later-field-result'):
            if state == 'preset-load':
                win.case_files.invalidate_results_for_preset_load()
            if state == 'later-field-result':
                # Publishing a field snapshot clears its own rendered-tab flags.
                win.cache.set_result('2d', ComputeResult(Q_W=1.))
            QGuiApplication.clipboard().clear()
            assert win.btn_export.isEnabled()
            menu_actions['复制当前图像'].trigger()
            assert not QGuiApplication.clipboard().image().isNull()
            assert '已复制 pareto' in win.dialogs.last_notice
            calls = []
            def choose(*args):
                calls.append(args[3])
                return ('Pareto / 优化', True) if len(calls) == 1 else ('150（屏幕）', True)
            monkeypatch.setattr(result_export.QInputDialog, 'getItem', choose)
            path = tmp_path / f'{state}.png'
            monkeypatch.setattr(result_export.QFileDialog, 'getSaveFileName',
                                lambda *a, **kw: (str(path), 'PNG (*.png)'))
            menu_actions['导出图像 — PNG / SVG / PDF'].trigger()
            assert 'Pareto / 优化' in calls[0] and path.is_file()
        win.optimization.show_pareto(_study_front([], []))
        win.result_export.copy_figure_clipboard()
        assert '当前无可复制' in win.dialogs.last_notice
        choices = []
        monkeypatch.setattr(result_export.QInputDialog, 'getItem',
                            lambda *a: (choices.append(a[3]) or ('', False)))
        win.result_export.export_figure()
        assert choices and 'Pareto / 优化' not in choices[0]
        assert win.btn_export.isEnabled()  # Field results remain exportable.
        win.cache.clear()
        win.optimization.show_pareto(_study_front([], []))
        assert not win.btn_export.isEnabled()
    finally:
        win.cache.clear()
        win.optimization.show_pareto(_study_front([], []))


def test_continuous_field_preview_button_shows_and_exports_after_preset_load(
        win, monkeypatch, tmp_path):
    from PIL import Image
    from PySide6.QtWidgets import QPushButton
    from PySide6.QtGui import QGuiApplication
    from tm1.applications.gui.ui import result_export
    win.case_files.load_named_preset('Shanghai (2D Gyroid)')
    win.cache.clear()
    win.optimization.show_pareto(_study_front([], []))
    win.optimization.field_canvas.figure.clear()
    geometry_axes = tuple(win.canvas_layout.figure.axes)
    win.show()
    try:
        win.workbench.switch_tab('pareto')
        config_drawer = win.optimization.drawer_tabs()[0][1]
        preview = next(
            button for button in config_drawer.findChildren(QPushButton)
            if button.text() == '预览'
        )
        preview.click()
        assert win.workbench.active_tab == 'pareto'
        assert win.optimization.result_tabs.currentWidget() is win.optimization.field_canvas, win.optimization.status.text()
        assert win.optimization.field_canvas.isVisible()
        assert not win.cache.is_drawn('layout') and win.btn_export.isEnabled()
        assert tuple(win.canvas_layout.figure.axes) == geometry_axes
        assert not win.optimization.pareto_ready() and win.optimization.field_ready()
        images = [image for axis in win.optimization.field_canvas.figure.axes for image in axis.images]
        assert len(images) == 2 and all(np.isfinite(im.get_array()).all() for im in images)
        QGuiApplication.clipboard().clear()
        win.result_export.copy_figure_clipboard()
        assert not QGuiApplication.clipboard().image().isNull()
        assert '已复制 opt_field' in win.dialogs.last_notice
        # A later Compute preset is not the source of this retained field figure.
        win.case_files.load_named_preset('Shanghai (3D Gyroid)')
        assert win.optimization.field_ready()
        path = tmp_path / 'continuous-field-preview.png'
        options = []
        def choose(*args):
            options.append(args[3])
            return ('优化尺寸/壁厚场', True) if len(options) == 1 else ('150（屏幕）', True)
        monkeypatch.setattr(result_export.QInputDialog, 'getItem', choose)
        monkeypatch.setattr(result_export.QFileDialog, 'getSaveFileName',
                            lambda *a: (str(path), 'PNG (*.png)'))
        win.result_export.export_figure()
        assert path.is_file()
        assert options[0] == ['优化尺寸/壁厚场']
        with Image.open(path) as picture:
            assert picture.info['Title'] == 'SJTU-TPMSHX opt_field'
            assert 'Subject' not in picture.info
    finally:
        win.optimization.field_canvas.figure.clear()
        win.cache.clear()
        win.result_export.refresh_export_button()
        win.hide()


def test_optimization_copy_uses_selected_result_tab_and_rejects_empty_field(win, monkeypatch):
    from PySide6.QtGui import QColor, QGuiApplication, QPixmap
    from tm1.applications.gui.ui import result_export
    win.case_files.load_named_preset('Shanghai (2D Gyroid)')
    win.cache.clear()
    front = _study_front([[.5, .6]], [[-1., .8]])
    win.optimization.show_pareto(front)
    win.optimization.show_field_preview()
    monkeypatch.setattr(win.workbench, 'active_tab', 'pareto')
    clipboard = QGuiApplication.clipboard()
    try:
        for canvas, color in ((win.optimization.pareto_canvas, '#4488cc'), (win.optimization.field_canvas, '#dd6633')):
            pixmap = QPixmap(8, 8)
            pixmap.fill(QColor(color))
            monkeypatch.setattr(canvas, 'grab', lambda p=pixmap: p)
            win.optimization.result_tabs.setCurrentWidget(canvas)
            clipboard.clear()
            win.result_export.copy_figure_clipboard()
            assert clipboard.image().pixelColor(0, 0).name() == color
        win.optimization.field_canvas.figure.clear()
        clipboard.clear()
        win.result_export.copy_figure_clipboard()
        assert clipboard.image().isNull()
        assert '当前无可复制' in win.dialogs.last_notice
        choices = []
        monkeypatch.setattr(result_export.QInputDialog, 'getItem',
                            lambda *a: (choices.append(a[3]) or ('', False)))
        win.result_export.export_figure()
        assert choices == [['Pareto / 优化']]
        win.optimization.show_pareto(_study_front([], []))
        win.result_export.refresh_export_button()
        assert not win.btn_export.isEnabled()
    finally:
        win.optimization.show_pareto(_study_front([], []))
        win.optimization.field_canvas.figure.clear()
        win.optimization.result_tabs.setCurrentWidget(win.optimization.pareto_canvas)
        win.result_export.refresh_export_button()


@pytest.mark.parametrize('depth', ['invalid', '0', '-0.01'])
def test_optimization_validates_explicit_2d_flow_conversion_depth(win, depth):
    win.case_files.load_named_preset('Shanghai (2D Gyroid)')
    assert win.le_Lz.isHidden()
    case_depth = win.le_Lz.text()
    win.optimization.depth.setText(depth)
    assert win.le_Lz.text() == case_depth
    with pytest.raises(ValueError, match='2D total-flow depth'):
        win.optimization.capture_case()
    win.optimization.depth.setText('0.062')
    win.le_Lz.setText('0.042')
    assert win.optimization.capture_case().geometry.Lz_m == .062
    win.optimization.depth.setText('0.042')


def test_retained_pareto_export_does_not_take_new_compute_preset_name(
        win, monkeypatch, tmp_path):
    from PIL import Image
    from tm1.applications.gui.ui import result_export
    win.case_files.load_named_preset('Shanghai (2D Gyroid)')
    front = _study_front(np.ones((2, 18)), [[-1., .8], [-2., 1.1]])
    win.optimization.show_pareto(front)
    win.case_files.load_named_preset('Shanghai (3D Gyroid)')
    step_line = max(win.optimization.pareto_canvas.figure.axes[0].lines,
                    key=lambda line: len(line.get_xdata()))
    for pr, hg in ((.8, 1.), (1.1, 2.)):
        assert np.any(np.isclose(step_line.get_xdata(), pr) & np.isclose(step_line.get_ydata(), hg))
    path = tmp_path / 'retained-pareto.png'
    choices = iter([('Pareto / 优化', True), ('150（屏幕）', True)])
    monkeypatch.setattr(result_export.QInputDialog, 'getItem', lambda *a: next(choices))
    monkeypatch.setattr(result_export.QFileDialog, 'getSaveFileName',
                        lambda *a: (str(path), 'PNG (*.png)'))
    win.result_export.export_figure()
    with Image.open(path) as picture:
        assert 'Subject' not in picture.info
        assert picture.info['Title'] == 'SJTU-TPMSHX pareto'
    win.optimization.show_pareto(_study_front([], []))


@pytest.mark.parametrize('channels', [3, 4])
def test_optimization_volume_copy_and_export_require_current_render(
        win, monkeypatch, tmp_path, channels):
    from types import MethodType, SimpleNamespace
    from unittest.mock import Mock
    from PIL import Image
    from PySide6.QtGui import QGuiApplication
    from tm1.applications.gui.ui import result_export
    from tm1.applications.gui.ui.builders_canvas import refresh_field_controls
    from tm1.applications.gui.ui.panel_vis_3d import ThreeDVisPanel

    win.cache.clear()
    win.optimization.show_pareto(_study_front([], []))
    win.optimization.field_canvas.figure.clear()
    monkeypatch.setattr(win.workbench, 'active_tab', 'pareto')
    monkeypatch.setattr(win.optimization, 'volume_data', None)
    win.optimization.result_tabs.setCurrentWidget(win.optimization.volume_host)
    pixels = np.array([[[17, 119, 68, 255], [230, 40, 10, 128], [5, 60, 180, 255]],
                       [[25, 70, 130, 64], [90, 40, 220, 255], [240, 210, 20, 255]]],
                      dtype=np.uint8)[:, :, :channels].copy()
    expected = pixels.copy()
    plotter = Mock(suppress_rendering=True)
    plotter.screenshot.return_value = pixels
    panel = SimpleNamespace(
        _grid=object(), _field='L_mm', _volume_actor=object(), _data_actors=set(),
        _available_fields=('L_mm', 't_mm'), _arrays={'L_mm': object(), 't_mm': object()},
        _field_loader=None,
        _scale_mode='global', _display_mode='surface', _geometry='simple', _lattice_pending=None,
        plotter=plotter, status=Mock(), colorbar=Mock(), lattice_card=Mock(), grab=Mock(), field_changed=Mock(),
        _viewport_host=Mock(width=lambda: 0, height=lambda: 0),
        _set_export_typography=Mock(), _layout_overlays=Mock(),
        _capture_overlays=lambda: [],
        color_range_state=lambda: {'mode': 'global', 'ranges': {}},
    )
    panel.capture_image = MethodType(ThreeDVisPanel.capture_image, panel)
    panel.available_fields = MethodType(ThreeDVisPanel.available_fields, panel)
    panel.active_field = MethodType(ThreeDVisPanel.active_field, panel)
    panel.select_field = MethodType(ThreeDVisPanel.select_field, panel)
    monkeypatch.setattr(win.optimization, 'volume_panel', panel)
    monkeypatch.setattr(win.optimization, 'volume_data', {'new-design': True})
    monkeypatch.setattr(win.optimization, '_volume_ready', False)
    clipboard = QGuiApplication.clipboard()
    try:
        # A previous grid must not count as the newly requested design.
        win.result_export.refresh_export_button()
        assert not win.btn_export.isEnabled()
        clipboard.clear()
        win.result_export.copy_figure_clipboard()
        assert clipboard.image().isNull()
        panel.grab.assert_not_called()
        picker = Mock(return_value=('优化三维场', True))
        monkeypatch.setattr(result_export.QInputDialog, 'getItem', picker)
        win.result_export.export_figure()
        picker.assert_not_called()

        win.optimization._volume_ready = True
        win.result_export.refresh_export_button()
        assert win.btn_export.isEnabled()
        win.result_export.copy_figure_clipboard()
        panel.grab.assert_not_called()
        panel.plotter.render_window.Render.assert_called_once_with()
        assert panel.plotter.suppress_rendering is True
        panel.plotter.screenshot.assert_called_once_with(return_img=True)
        pixels[:] = 0
        image = clipboard.image()
        assert (image.width(), image.height()) == (3, 2)
        for y in range(2):
            for x in range(3):
                assert image.pixelColor(x, y).getRgb()[:channels] == tuple(expected[y, x])

        pixels[:] = expected
        panel.plotter.screenshot.reset_mock()
        path = tmp_path / 'optimization-volume.png'
        save_dialog = Mock(return_value=(str(path), 'PNG 图像 (*.png)'))
        monkeypatch.setattr(result_export.QFileDialog, 'getSaveFileName', save_dialog)
        win.result_export.export_figure()
        picker.assert_called_once()
        assert picker.call_args.args[3] == ['优化三维场']
        assert save_dialog.call_args.args[3] == 'PNG 图像 (*.png)'
        panel.plotter.screenshot.assert_called_once_with(return_img=True)
        with Image.open(path) as saved:
            np.testing.assert_array_equal(np.asarray(saved)[:, :, :channels], expected)

        # Background 3D export flushes the hidden plotter and restores suppress_rendering.
        monkeypatch.setattr(win, 'canvas_3d', panel)
        monkeypatch.setattr(win.workbench, 'volume_ready', True)
        monkeypatch.setattr(win.workbench, 'active_tab', '3d')
        panel.plotter.screenshot.reset_mock()
        panel.plotter.render_window.Render.reset_mock()
        clipboard.clear()
        win.result_export.copy_figure_clipboard()
        panel.plotter.render_window.Render.assert_called_once_with()
        assert panel.plotter.suppress_rendering is True
        panel.plotter.screenshot.assert_called_once_with(return_img=True)
        assert (clipboard.image().width(), clipboard.image().height()) == (3, 2)

        main_path = tmp_path / 'main-3d.png'
        monkeypatch.setattr(result_export.QFileDialog, 'getSaveFileName',
                            lambda *a: (str(main_path), 'PNG 图像 (*.png)'))
        main_picker = Mock(return_value=('三维视图', True))
        monkeypatch.setattr(result_export.QInputDialog, 'getItem', main_picker)
        win.result_export.export_figure()
        assert '三维视图' in main_picker.call_args.args[3]
        with Image.open(main_path) as saved_main:
            np.testing.assert_array_equal(np.asarray(saved_main)[:, :, :channels], expected)

        monkeypatch.setattr(win.workbench, 'active_tab', 'pareto')
        monkeypatch.setattr(win.workbench, 'volume_ready', False)
        monkeypatch.setattr(result_export.QInputDialog, 'getItem', picker)
        monkeypatch.setattr(result_export.QFileDialog, 'getSaveFileName', save_dialog)
        panel.plotter.screenshot.side_effect = RuntimeError('screenshot failed')
        warning = Mock()
        monkeypatch.setattr(result_export.QMessageBox, 'warning', warning)
        win.result_export.export_figure()
        assert warning.call_args.args[1:] == ('导出失败', 'screenshot failed')

        # Switching L/t via the real shared header 壁厚 t button clears _volume_actor on failure.
        panel._clim_for = lambda field: (.3, .6)
        panel._build_volume_grid = lambda: (panel._grid, 1.)
        panel._clear_data_actors = MethodType(ThreeDVisPanel._clear_data_actors, panel)
        panel._render_surface_actors = Mock(side_effect=RuntimeError('field switch failed'))
        panel._sync_colorbar = Mock()
        panel._update_status = Mock()
        panel._rebuild_scene = MethodType(ThreeDVisPanel._rebuild_scene, panel)
        refresh_field_controls(win)
        assert not win._3d_design_field_btn.isHidden() and not win._3d_wall_field_btn.isHidden()
        win._3d_wall_field_btn.click()
        assert panel._field == 't_mm' and panel._volume_actor is None
        panel.field_changed.emit.assert_not_called()
        assert win.optimization._volume_ready
        assert not win.optimization.volume_ready()
        win.result_export.refresh_export_button()
        assert not win.btn_export.isEnabled()
        panel.plotter.screenshot.reset_mock()
        picker.reset_mock()
        clipboard.clear()
        win.result_export.copy_figure_clipboard()
        win.result_export.export_figure()
        assert clipboard.image().isNull()
        panel.plotter.screenshot.assert_not_called()
        picker.assert_not_called()
    finally:
        win.optimization.result_tabs.setCurrentWidget(win.optimization.pareto_canvas)
        win.optimization._volume_ready = False
        win.result_export.refresh_export_button()


def test_gui_air_pressure_limit_rejects_form_preset_and_sensitivity(win, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    from tm1.applications.gui.ui.sensitivity import SensitivityDialog
    from tm1.model_configs.model_parameters import air_max_pressure_pa

    saved_preset = win.case_files.capture_current_preset('restore')
    try:
        # R8: Chinese help hint and error text naming the limit and MPa.
        assert '空气' in win._AIR_PRESSURE_HELP and '10 MPa' in win._AIR_PRESSURE_HELP

        # R7: Direct submit while le_PinA still has focus (no manual _field_validators call).
        win.combo_fluidA.setCurrentIndex(0)  # Air
        win.le_PinA.setFocus()
        win.le_PinA.setText(str(int(air_max_pressure_pa())))
        preflight_calls = []
        monkeypatch.setattr(win.single_run, 'preflight_grid', lambda cfg: preflight_calls.append(cfg))
        monkeypatch.setattr(QMessageBox, 'exec', lambda self: QMessageBox.StandardButton.Ok)
        win.single_run.submit()
        assert not preflight_calls
        assert win.le_PinA.property('inpError') == 'true'
        assert '空气' in win.le_PinA.toolTip() and '10 MPa' in win.le_PinA.toolTip()

        bad_preset = win.case_files.capture_current_preset('bad-air')
        with pytest.raises(ValueError, match=r'空气.*10 MPa'):
            win.case_files.validate_preset(bad_preset)

        # R3: Invalid fluid combo index must be rejected rather than guessed as Air.
        bad_idx_preset = dict(bad_preset, combos={**bad_preset['combos'], 'combo_fluidA': 99})
        with pytest.raises(ValueError, match=r'Unsupported selection: combo_fluidA'):
            win.case_files.validate_preset(bad_idx_preset)

        # R3: BO row import and preset load reject 10 MPa air row even with valid main form.
        win.le_PinA.setText('101325')
        win._field_validators['le_PinA']()
        win.optimization.use_current_condition()
        bo_row = dict(condition_id='c1', T_in_A_K=400.0, P_in_A_Pa=float(air_max_pressure_pa()),
                      mass_flow_A_kg_s=0.01, T_in_B_K=300.0, P_in_B_Pa=200000.0, mass_flow_B_kg_s=0.01)
        bo_file = tmp_path / 'bo_air_10mpa.json'
        bo_file.write_text(json.dumps({'conditions': [bo_row]}), encoding='utf-8')
        monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a, **k: (str(bo_file), 'JSON (*.json)'))
        win.optimization.import_conditions()
        assert win.optimization.conditions is None
        assert win.optimization._action_notice is not None
        assert '空气' in win.optimization._action_notice.detail
        assert '10 MPa' in win.optimization._action_notice.detail

        bad_bo_preset = win.case_files.capture_current_preset('bad-bo-air')
        bad_bo_preset['optimization_conditions'] = [bo_row]
        with pytest.raises(ValueError, match=r'空气.*10 MPa'):
            win.case_files.validate_preset(bad_bo_preset)

        # Sensitivity dialog rejects 10 MPa air with Chinese error text.
        win.le_PinA.setText(str(int(air_max_pressure_pa())))
        dialog = SensitivityDialog(win)
        try:
            with pytest.raises(ValueError, match=r'空气.*10 MPa'):
                dialog._collect_fixed_params(('L_cell', 't'))
        finally:
            dialog.close()
            dialog.deleteLater()

        # sCO2 at 12 MPa remains valid in form, BO import, and preset validation.
        win.combo_fluidA.setCurrentIndex(2)
        win.le_PinA.setText('12000000')
        win._field_validators['le_PinA']()
        assert win.le_PinA.property('inpError') == 'false'
        sco2_row = dict(bo_row, P_in_A_Pa=12_000_000.0)
        sco2_file = tmp_path / 'bo_sco2_12mpa.json'
        sco2_file.write_text(json.dumps({'conditions': [sco2_row]}), encoding='utf-8')
        monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a, **k: (str(sco2_file), 'JSON (*.json)'))
        win.optimization.import_conditions()
        assert win.optimization.conditions is not None and len(win.optimization.conditions) == 1
        win.case_files.validate_preset(win.case_files.capture_current_preset('valid-sco2'))
    finally:
        win.case_files.apply_user_preset(saved_preset, show_notice=False)
