"""Actual Qt Compute entry, numerical modules, rendering and CSV export."""
import csv
import json
from dataclasses import asdict
from pathlib import Path
from operator import attrgetter

import numpy as np
import pytest
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox, QPlainTextEdit
from PySide6.QtCore import QTimer

from tests.python.gui_io_support import win as win
from tests.python.gui_worker_support import _fill_inlets, _wait_for
from tests.python.integration_tm1.integration_support import baseline_config, AIR_PUBLIC_METRICS
from tests.python.cases_3d import small_air_config
from tm1.applications.gui.ui.window_config import LINE_EDITS
from tm1.data_types.compute_config import bc_to_dict


def apply_config(window, config):
    edits = {widget: str(value) for widget, spec in LINE_EDITS.items()
             if (value := attrgetter(spec.path)(config)) is not None}
    for side in ('A', 'B'):
        port = getattr(config, 'bc_' + side)
        cross = config.geometry.H_dom_m if port.dir in (0, 1) else config.geometry.L_dom_m
        normalized = bc_to_dict(port, config.geometry.L_dom_m, config.geometry.H_dom_m, with_z=True)
        for end in ('in', 'out'):
            for suffix, default in (('ctr', cross / 2), ('w', cross),
                                    ('z_ctr', (config.geometry.Lz_m or .042) / 2),
                                    ('z_w', config.geometry.Lz_m or .042)):
                value = normalized.get(end + '_' + suffix)
                edits[f'le_pipe{side}_{end}_{suffix}'] = str(default if value is None else value)
    window.case_files.apply_user_preset(dict(
        temp_unit='K', line_edits=edits, sco2_nu_parameters=asdict(config.sco2_nu),
        combos={'combo_shape': 0, 'combo_dim': int(config.is_3d),
                'combo_grid': int(config.flags.port_wall_refine),
                'combo_tpms': window.combo_tpms.findText(config.geometry.tpms),
                'combo_fluidA': ('air', 'water', 'sco2', 'co2').index(config.fluid_A.type),
                'combo_fluidB': ('air', 'water', 'sco2', 'co2').index(config.fluid_B.type),
                'combo_inlet_modeA': int(config.fluid_A.mass_flow_kg_s is not None),
                'combo_inlet_modeB': int(config.fluid_B.mass_flow_kg_s is not None),
                'combo_df_mode': window.combo_df_mode.findData(config.df_mode),
                'combo_sco2_nu_mode': window.combo_sco2_nu_mode.findData(config.sco2_nu.mode),
                'combo_dirA': config.bc_A.dir, 'combo_dirB': config.bc_B.dir},
        checks={'chk_zones': False, **window.case_files.FIXED_SOLVER_CHECKS,
                'chk_allow_extrap': config.extrap.allow}))
    _fill_inlets(window)


def test_shanghai_uniform_inlet_is_explicit_and_preserved_by_preset(win):
    from tm1.applications.gui.ui.window_config import config_from_window
    win._apply_shanghai_defaults()
    win.combo_dim.setCurrentIndex(0)
    cfg = config_from_window(win)
    assert cfg.bc_B.uniform_inlet_2d and cfg.bc_A.uniform_inlet_2d
    preset = win.case_files.capture_current_preset('Shanghai uniform inlet')
    win.case_files.apply_user_preset(preset)
    assert config_from_window(win).bc_B.uniform_inlet_2d


def test_shanghai_recommended_grid_and_manual_preset_roundtrip(win):
    from tm1.physical_models.grid import SHANGHAI_GRID_2D, SHANGHAI_GRID_3D
    from tm1.applications.gui.ui.window_config import config_from_window
    for name, counts in (('Shanghai (2D Gyroid)', SHANGHAI_GRID_2D),
                         ('Shanghai (3D Gyroid)', SHANGHAI_GRID_3D)):
        win.case_files.load_named_preset(name)
        cfg = config_from_window(win)
        assert (cfg.solver.Nx, cfg.solver.Ny, cfg.solver.Nz) == counts
        assert cfg.flags.port_wall_refine
    win.le_Nx.setText('100')
    completed = []
    win.compute_tpms(on_ready=lambda: completed.append(True))
    _wait_for(lambda: completed)
    assert win.le_Nx.text() == '100'
    saved = win.case_files.capture_current_preset('manual grid')
    win.case_files.load_named_preset('Shanghai (2D Gyroid)')
    win.case_files.apply_user_preset(saved)
    assert win.le_Nx.text() == '100' and win.combo_grid.currentData() is True
    saved['combos'].pop('combo_grid')
    win.case_files.apply_user_preset(saved)
    assert win.combo_grid.currentData() is False  # files without port refinement keep their mesh


@pytest.mark.parametrize('shape', [1, 2], ids=['hexagon', 'octagon'])
@pytest.mark.parametrize('dimension', [2, 3])
def test_saved_polygon_cannot_replace_the_current_compute_case(win, monkeypatch, shape, dimension):
    from tm1.applications.gui.ui.window_config import config_from_window, DOMAIN_SHAPE_NOTICE

    apply_config(win, baseline_config() if dimension == 2 else small_air_config())
    assert not hasattr(win, 'combo_shape')
    assert win.lbl_domain_shape.text() == ('矩形' if dimension == 2 else '长方体')
    before = asdict(config_from_window(win))
    def forbidden(*args, **kwargs):
        pytest.fail('polygon configuration reached grid preparation or numerical execution')
    monkeypatch.setattr(win.single_run, 'preflight_grid', forbidden)
    monkeypatch.setattr(win.worker_link, 'submit_job', forbidden)
    with pytest.raises(ValueError) as error:
        win.case_files.apply_user_preset({'combos': {'combo_shape': shape},
                                'line_edits': {'le_L': '0.333'}})
    assert str(error.value) == DOMAIN_SHAPE_NOTICE
    assert asdict(config_from_window(win)) == before
    assert win.single_run.is_idle()


@pytest.mark.slow
@pytest.mark.parametrize('dimension', [2, 3])
def test_real_gui_compute_drafts_units_and_export(win, monkeypatch, tmp_path, dimension):
    monkeypatch.setenv('TPMSHX_DISABLE_3D_PANEL', '1')
    errors = []
    dialogs = []
    original_exec = QMessageBox.exec
    def accept_grid_warning(dialog):
        assert 'Grid preflight' in dialog.text(), dialog.text()
        assert dialog.icon() == QMessageBox.Icon.Warning, dialog.text()
        dialogs.append(dialog.text())
        QTimer.singleShot(0, lambda: dialog.button(QMessageBox.StandardButton.Yes).click())
        return original_exec(dialog)
    monkeypatch.setattr(QMessageBox, 'exec', accept_grid_warning)
    monkeypatch.setattr(QMessageBox, 'critical', lambda *args: errors.append(args[1:]))
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: errors.append(args[1:]))
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: pytest.fail(f'unexpected preflight prompt: {args[1:3]}'))
    config = baseline_config() if dimension == 2 else small_air_config()
    apply_config(win, config)
    finished, started = [], []
    def record_completed():
        if win.single_run.is_idle() and win.cache.get_result() is not None:
            finished.append(win.cache.get_result())
    win.single_run.activity_changed.connect(record_completed)
    def record_start():
        if not win.single_run.is_idle():
            started.append(True)
    win.single_run.activity_changed.connect(record_start)
    try:
        win.single_run.submit()
        _wait_for(lambda: started or errors)
        assert started, errors
        # Edit a new draft while the actual accepted run is in its worker.
        win.combo_dim.setCurrentIndex(0 if dimension == 3 else 1)
        win.combo_dirA.setCurrentIndex(1)
        win.le_Nx.setText('99')
        win._toggle_temp_unit()
        _wait_for(win.single_run.is_idle, timeout=180)
    finally:
        win.single_run.activity_changed.disconnect(record_completed)
        win.single_run.activity_changed.disconnect(record_start)
        if not win.single_run.is_idle():
            win.single_run.cancel()
            _wait_for(win.single_run.is_idle, timeout=30)
    assert not errors
    assert len(finished) == 1
    result = finished[0]
    assert win.results.summary()['warnings'] == result.warnings
    if result.warnings:
        assert win._run_status_card.state == ('warning' if result.converged else 'unconverged')
        assert '诊断' in win._run_status_card.note.text()
    unit = 'W/m' if dimension == 2 else 'W'
    assert result.metadata['source_result_id']
    assert result.metadata['units']['Q'] == win.results.summary()['Q_unit'] == unit
    items = win.readout_strip.items()
    assert items[0].unit == unit
    assert (win.cache.get_result().T_out_A_K, win.cache.get_result().T_out_B_K) == (result.T_out_A_K, result.T_out_B_K)
    assert float(items[3].value) == pytest.approx(result.T_out_A_K - 273.15, abs=.051)
    assert result.fields['dir_A'] == config.bc_A.dir
    assert win.cache.read_field('Ta').shape[0] != 99
    np.testing.assert_allclose(
        [result.Q_W, result.dP_A_Pa, result.dP_B_Pa, result.T_out_A_K, result.T_out_B_K],
        (AIR_PUBLIC_METRICS
         if dimension == 2 else
         # Physical inlet-pressure reference; previous values and native
         # evidence: docs/history/README.md.
         [338.32597986464316, 1944.171058451597, 3038.3756313666836, 359.2254054660597, 344.9327746483012]),
        rtol=1e-10, atol=1e-10)
    output = tmp_path / 'results.csv'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *args: (str(output), 'CSV'))
    win.result_export.export_results()
    assert not errors
    with output.open(encoding='utf-8', newline='') as stream:
        rows = dict(list(csv.reader(stream))[1:])
    assert float(rows[f'Q [{unit}]']) == pytest.approx(result.Q_W, abs=.0001)
    assert json.loads(rows['metadata'])['metric_definitions']['Q']['definition_version'] == 'native_boundary_v1'
    assert '主网格 A 侧' in win.results.diagnostic_text()
    assert unit in win.results.diagnostic_text()
    win.show()
    assert win.workbench.canvas_tab_availability()['temp']
    win.workbench.switch_tab('temp')
    from PySide6.QtWidgets import QApplication
    QApplication.processEvents()
    # Solver notices now live in the status card and the user-opened
    # diagnostics dialog, rather than a blocking "Solver Warnings" popup.
    diagnostic_views = []
    original_dialog_exec = QDialog.exec
    def inspect_diagnostics(dialog):
        def read_and_close():
            try:
                view = dialog.findChild(QPlainTextEdit)
                diagnostic_views.append((dialog.isVisible(), dialog.windowTitle(),
                                         view.toPlainText() if view is not None else ''))
            finally:
                dialog.accept()
        QTimer.singleShot(0, read_and_close)
        return original_dialog_exec(dialog)
    monkeypatch.setattr(QDialog, 'exec', inspect_diagnostics)
    from PySide6.QtWidgets import QLabel, QPushButton
    assert win.btn_run_info.isVisible()
    win.btn_run_info.click()
    QApplication.processEvents()
    pop = win._run_info_popover
    pop_texts = [lbl.text() for lbl in pop.findChildren(QLabel)]
    assert '维度' in pop_texts
    assert f'{dimension}D' in pop_texts
    diag_btn = next(
        b for b in pop.findChildren(QPushButton)
        if any(lbl.text() == '诊断详情…' for lbl in b.findChildren(QLabel))
    )
    diag_btn.click()
    pop.close()
    assert len(diagnostic_views) == 1
    visible, title, diagnostic_text = diagnostic_views[0]
    assert visible and title == '诊断详情'
    assert diagnostic_text == win.results.diagnostic_text()
    assert all(f'⚠ {warning}' in diagnostic_text for warning in result.warnings)
    assert win.workbench.active_tab == 'temp'
    items = win.readout_strip.items()
    assert items[0].unit == unit
    assert items[3].unit == '°C' and items[4].unit == '°C'
    for width in (900, 1440):
        win.resize(width, 720 if width == 900 else 900)
        _wait_for(lambda: win._canvas_scroll.verticalScrollBar().maximum() == 0,
                  timeout=2)
        QApplication.processEvents()
        canvas = win.canvas_temp
        canvas.draw()
        axis = canvas.axes[0][0]
        assert axis.xaxis.label.get_window_extent(canvas.renderer).y0 >= 0
        assert axis.title.get_window_extent(canvas.renderer).y1 <= canvas.fig.bbox.height
    screenshot = Path(f'.cache/tm1-apps/gui-{dimension}d.png')
    screenshot.parent.mkdir(parents=True, exist_ok=True)
    assert win.grab().save(str(screenshot))
    Path(f'.cache/tm1-apps/gui-{dimension}d-preflight.txt').write_text(
        '\n'.join(dialogs), encoding='utf-8')
    Path(f'.cache/tm1-apps/gui-{dimension}d-warnings.txt').write_text(
        diagnostic_text, encoding='utf-8')
